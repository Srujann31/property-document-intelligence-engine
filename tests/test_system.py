import json
import sqlite3

import pymupdf
import pytest
from fastapi.testclient import TestClient

from intelligence.api import create_app
from evaluate import LABELS, assert_isolation, build_pairs
from intelligence.extraction import ROOT, read_pdf
from intelligence.matching import baseline, make_features
from layout_pipeline import aligned_labels, decode

DEMO = ROOT / "data/demo"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "test.db")) as session:
        yield session


def state(client):
    return client.get("/api/case").json()


def featured(case):
    survey = next(doc for doc in case["documents"] if doc["featured"])
    tax = next(doc for doc in case["documents"] if doc["comparison"])
    pair = next(p for p in case["pairs"] if {p["left"], p["right"]} == {survey["id"], tax["id"]})
    plot = next(f for page in survey["pages"] for f in page["fields"] if f["field"] == "plot")
    return survey, tax, pair, plot


def test_property_split_and_pair_groups():
    records = json.loads(LABELS.read_text(encoding="utf-8"))["records"]
    assert_isolation(records)
    assert {row["split"] for row in records} == {"train", "validation", "test"}
    assert all(a["source_id"] != b["source_id"] and a["split"] == b["split"]
               for a, b, _ in build_pairs(records))
    duplicate = {**records[0], "split": "other"}
    with pytest.raises(AssertionError):
        assert_isolation(records + [duplicate])


def test_empty_pairs_do_not_get_agreement():
    features = make_features({}, {})
    assert not any(features[key] for key in ("id_exact", "id_similarity", "address_similarity", "plot_exact", "pin_exact"))
    assert all(value == 1 for key, value in features.items() if key.startswith("missing_"))
    assert baseline(features) == "review"


def test_plot_formatting_preserves_subdivision_boundaries():
    left = {"plot": "17 / 2", "property_id": "NL-17/2"}
    formatted = {"plot": "17/2", "property_id": "nl 17 / 2"}
    different = {"plot": "1/72", "property_id": "NL-1/72"}
    assert make_features(left, formatted)["plot_exact"] == 1
    assert make_features(left, different)["plot_exact"] == 0
    assert baseline(make_features(left, formatted)) == "link"
    assert baseline(make_features(left, different)) == "different"


def test_original_person_has_no_property_id_or_assigned_role():
    pages = [read_pdf(ROOT / "data/pdfs" / name, "reference")[0]
             for name in ("S01_digital.pdf", "S01_scan.pdf")]
    assert [page["method"] for page in pages] == ["embedded", "ocr"]
    for page in pages:
        fields = {f["field"]: f["original"] for f in page["fields"]}
        assert fields == {"person": "Mira Dev", "organization": "Fern Plot Society",
                          "document_date": "14 March 2025", "address": "12 Fern Road, Nila Town"}


def test_page_evidence_and_routing(client):
    survey, tax, _, plot = featured(state(client))
    assert [p["method"] for p in survey["pages"]] == ["embedded", "ocr"]
    assert survey["page"] == plot["page"] == 2
    assert plot["document_id"] == survey["id"] and plot["boxes"]
    page = survey["pages"][1]
    assert all(0 <= x0 < x1 <= page["width"] and 0 <= y0 < y1 <= page["height"]
               for x0, y0, x1, y1 in plot["boxes"])
    assert client.get(f"/api/documents/{survey['id']}/page/2").headers["content-type"] == "image/png"
    assert client.get(f"/api/documents/{survey['id']}/page/3").status_code == 404
    assert tax["pages"][0]["method"] == "embedded"


def test_correction_and_review_persist_after_restart(tmp_path):
    db = tmp_path / "review.db"
    with TestClient(create_app(db)) as first:
        survey, _, old_pair, plot = featured(state(first))
        expected = json.loads((DEMO / "scan-settings.json").read_text(encoding="utf-8"))
        assert plot["original"] == expected["expected_observed"] != "17/2"
        assert old_pair["review"] == "open" and old_pair["current"]["decision"] == "different"
        save = first.post(f"/api/documents/{survey['id']}/corrections", json={"field_id": plot["id"], "value": "17/2"})
        assert save.status_code == 200
        assert state(first)["dirty"]
        assert first.post("/api/match-runs").status_code == 200
    with TestClient(create_app(db)) as second:
        case = state(second)
        _, _, pair, source = featured(case)
        assert source == plot and case["corrections"][0]["value"] == "17/2"
        assert pair["current"]["decision"] == "link" and pair["previous"] == old_pair["current"]
        assert pair["current"]["features"]["plot_exact"] == 1
        assert pair["current"]["features"]["pin_exact"] == old_pair["current"]["features"]["pin_exact"]
        assert pair["review"] == "open" and not case["dirty"]
        assert second.post("/api/review", json={**{key: pair[key] for key in ("left", "right")},
                                                "status": "deferred"}).status_code == 200
        assert featured(state(second))[2]["review"] == "deferred"


def test_upload_is_idempotent_and_blank_page_gets_no_candidate(client):
    with pymupdf.open() as pdf:
        pdf.new_page(width=230, height=230)
        data = pdf.tobytes()
    first = client.post("/api/uploads", files={"file": ("Empty fixture.pdf", data, "application/pdf")}).json()
    again = client.post("/api/uploads", files={"file": ("Copy.pdf", data, "application/pdf")}).json()
    assert first["added"] and not again["added"] and first["id"] == again["id"]
    case = state(client)
    found = [d for d in case["documents"] if d["id"] == first["id"]]
    assert len(found) == 1 and found[0]["date"] is None and found[0]["pages"][0]["issue"]
    assert not any(first["id"] in (pair["left"], pair["right"]) for pair in case["pairs"])


def test_bio_spans_roundtrip_to_source_words():
    rows = json.loads(LABELS.read_text(encoding="utf-8"))["records"]
    record = next(row for row in rows if row["pages"][0]["route"] == "embedded" and row["pages"][0]["fields"])
    page = read_pdf(ROOT / "data/corpus" / record["file"], "sample")[0]
    labels, alignments = aligned_labels(page["words"], record["pages"][0]["fields"])
    assert all(alignments)
    decoded = decode(page, labels)
    assert {f["field"]: f["original"] for f in decoded} == {f["field"]: f["value"] for f in record["pages"][0]["fields"]}


def test_printed_placeholder_is_missing():
    page = read_pdf(ROOT / "data/corpus/G8R8YX9Y7I.pdf", "placeholder")[0]
    assert all(f["field"] != "person" for f in page["fields"])


def test_empty_case_upload_and_remove_persist(tmp_path):
    db_path = tmp_path / "cases.db"
    filenames = ("deed.pdf", "tax.pdf", "neighbor.pdf")
    with TestClient(create_app(db_path)) as session:
        demo = state(session)
        created = session.post("/api/cases")
        assert created.status_code == 201
        scope = {"case_id": created.json()["id"]}

        def case():
            return session.get("/api/case", params=scope).json()

        assert case()["documents"] == case()["pairs"] == []
        keys = []
        for filename in filenames:
            upload = session.post("/api/uploads", params=scope,
                                  files={"file": (filename, (DEMO / filename).read_bytes(), "application/pdf")})
            assert upload.status_code == 200 and upload.json()["added"]
            keys.append(upload.json()["id"])
        assert {doc["source_name"] for doc in case()["documents"]} == set(filenames)
        assert {doc["id"] for doc in demo["documents"]}.isdisjoint(keys)
        assert len(case()["pairs"]) == 3
        assert all({p["left"], p["right"]} <= set(keys) for p in case()["pairs"])
        assert state(session) == demo
        removed = "/api/documents/" + keys[2]
        assert session.delete(removed).status_code == 404
        assert session.get(removed + "/page/1").status_code == 404
        pair = next(p for p in case()["pairs"] if keys[2] in (p["left"], p["right"]))
        review = {**{key: pair[key] for key in ("left", "right")}, "status": "deferred"}
        assert session.post("/api/review", json=review).status_code == 404
        assert session.post("/api/review", params=scope, json=review).status_code == 200
        document = next(doc for doc in case()["documents"] if doc["id"] == keys[2])
        field = next(f for f in document["pages"][0]["fields"] if f["field"] == "plot")
        correction = {"field_id": field["id"], "value": "17/77"}
        assert session.post(removed + "/corrections", params=scope, json=correction).status_code == 200
        assert session.post("/api/match-runs", params=scope).status_code == 200
        assert session.delete(removed, params=scope).status_code == 200
        assert session.get(removed + "/page/1", params=scope).status_code == 404

    with TestClient(create_app(db_path)) as reopened:
        saved = reopened.get("/api/case", params=scope).json()
        assert {doc["id"] for doc in saved["documents"]} == set(keys[:2])
        assert len(saved["pairs"]) == 1
        assert {saved["pairs"][0][key] for key in ("left", "right")} == set(keys[:2])
        assert not saved["corrections"]
        assert state(reopened) == demo
        survivor = saved["documents"][0]
        field = next(f for f in survivor["pages"][0]["fields"] if f["field"] == "plot")
        saved_correction = reopened.post(f"/api/documents/{survivor['id']}/corrections",
                                         params=scope, json={"field_id": field["id"], "value": "17/23"})
        assert saved_correction.status_code == 200
        assert reopened.get("/api/case", params=scope).json()["dirty"]

    with sqlite3.connect(db_path) as db:
        for table in ("suggestions", "review_actions"):
            assert not db.execute(f"SELECT 1 FROM {table} WHERE left_id=? OR right_id=?",
                                  (keys[2], keys[2])).fetchone()
        assert not db.execute("SELECT 1 FROM timeline WHERE document_id=?", (keys[2],)).fetchone()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_existing_database_migration_preserves_review(tmp_path):
    db_path = tmp_path / "legacy.db"
    with TestClient(create_app(db_path)) as session:
        survey, _, pair, field = featured(state(session))
        assert session.post(f"/api/documents/{survey['id']}/corrections",
                            json={"field_id": field["id"], "value": "17/2"}).status_code == 200
        assert session.post("/api/review", json={**{key: pair[key] for key in ("left", "right")},
                                                "status": "deferred"}).status_code == 200
        previous = state(session)
    # Reproduce the prior single-case schema while retaining real review data.
    with sqlite3.connect(db_path) as db:
        for table in ("documents", "runs"):
            db.execute(f"DROP INDEX {table}_case_id")
            db.execute(f"ALTER TABLE {table} DROP COLUMN case_id")
        db.execute("DROP TABLE cases")
    with TestClient(create_app(db_path)) as session:
        migrated = state(session)
        for key in ("documents", "corrections", "pairs", "dirty"):
            assert migrated[key] == previous[key]
        assert session.get("/api/cases").json() == [{"id": "fern-road", "title": "Fern Road parcel review"}]


def test_explicit_check_compares_every_unique_pair(client):
    case_id = client.post("/api/cases").json()["id"]
    scope = {"case_id": case_id}
    ids = []
    for name in ("S01_digital.pdf", "S02_digital.pdf", "S03_digital.pdf"):
        response = client.post("/api/uploads", params=scope, files={
            "file": (name, (ROOT / "data/pdfs" / name).read_bytes(), "application/pdf")})
        assert response.status_code == 200
        ids.append(response.json()["id"])
    assert client.get("/api/case", params=scope).json()["pairs"] == []
    assert client.post("/api/match-runs", params={**scope, "include_all": "true"}).status_code == 200
    compared = client.get("/api/case", params=scope).json()["pairs"]
    assert {frozenset((item["left"], item["right"])) for item in compared} == {
        frozenset((ids[0], ids[1])), frozenset((ids[0], ids[2])), frozenset((ids[1], ids[2])),
    }
    assert [item["current"]["decision"] for item in compared] == ["review"] * 3
    assert client.delete(f"/api/documents/{ids[1]}", params=scope).status_code == 200
    remaining = client.get("/api/case", params=scope).json()
    assert len(remaining["pairs"]) == 1
    assert {remaining["pairs"][0][key] for key in ("left", "right")} == {ids[0], ids[2]}

