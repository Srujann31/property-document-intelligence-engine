import json

import pytest
from fastapi.testclient import TestClient

from generate_engine_data import FOLDER, MANIFEST
from intelligence.api import create_app
from intelligence.extraction import ROOT, read_pdf
from intelligence.features import pair_features, record_values
from intelligence.inference import load_engine, outcome
from intelligence.normalization import area_square_metres
from intelligence.store import suggested_groups
from train_engine import audit_split


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "engine.db")) as connection:
        yield connection


def test_group_split_and_distinct_source_pairs():
    corpus = json.loads(MANIFEST.read_text(encoding="utf-8"))
    audit_split(corpus)
    assert len(corpus["records"]) == 180
    with pytest.raises(AssertionError):
        bad = {**corpus, "records": [*corpus["records"], {**corpus["records"][0], "split": "other"}]}
        audit_split(bad)


def test_new_fields_and_evidence_on_digital_and_scanned_records():
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))["records"]
    for method in ("embedded", "ocr"):
        record = next(item for item in records if item["pages"][-1]["route"] == method and
                      {"survey", "plot", "area"} <= {field["field"] for field in item["pages"][-1]["fields"]})
        pages = read_pdf(FOLDER / record["file"], "fixture")
        page = pages[-1]
        assert page["method"] == method
        assert page["raw_text"] and page["normalized_text"]
        observations = {row["field"]: row for row in page["fields"]}
        assert {"survey", "plot", "area", "registration_date", "document_type"} <= observations.keys()
        for item in observations.values():
            assert item["page"] == page["page"] and item["document_id"] == "fixture"
            assert item["boxes"] and item["source_line"]


def test_features_and_abstention():
    assert area_square_metres("1076 sq ft") == pytest.approx(100, abs=.1)
    left = {"plot": "41/2", "survey": "17/2", "owner": "Ravi Kumar", "property_address": "12 Fern Rd",
            "pin": "628120", "area": "100 sq m"}
    other = {**left, "plot": "41/7", "owner": "R. Kumar", "area": "1076 sq ft"}
    features = pair_features(left, other)
    assert features["plot_conflict"] and features["survey_exact"] and features["pin_exact"]
    assert features["name_exact"] == 0 and features["name_similarity"] == .9
    assert features["area_relative_difference"] < .002
    assert features["address_semantic"] == pytest.approx(1., abs=.001)
    assert outcome(.99, .2, .8, features)[0] == "review"
    empty = pair_features({}, {})
    assert empty["missing_name"] and not empty["name_exact"] and not empty["survey_exact"]
    assert outcome(.01, .2, .8, empty)[0] == "review"


def test_api_search_all_modes_uses_case_scope_and_real_pages(client):
    created = client.post("/api/cases").json()
    scope = {"case_id": created["id"]}
    response = client.post("/api/uploads", params=scope,
                           files={"file": ("private-fixture.pdf", (ROOT / "data/demo/survey.pdf").read_bytes(),
                                           "application/pdf")})
    assert response.status_code == 200
    key = response.json()["id"]
    for method in ("keyword", "semantic", "hybrid"):
        result = client.get("/api/case/search", params={**scope, "q": "Fern Road", "method": method})
        assert result.status_code == 200
        hits = result.json()["results"]
        assert hits and all(hit["document_id"] == key for hit in hits)
        assert any(hit["page"] == 2 and "Fern Road" in hit["excerpt"] for hit in hits)
    assert client.delete(f"/api/documents/{key}", params=scope).status_code == 200
    assert client.get("/api/case/search", params={**scope, "q": "Fern Road"}).json()["results"] == []


def test_model_report_exists_and_grouping_does_not_chain():
    policy, _ = load_engine()
    assert policy["algorithm"] in ("Logistic Regression", "Random Forest")
    assert 0 <= policy["lower"] <= policy["upper"] <= 1
    report = json.loads((ROOT / "reports/engine-evaluation.json").read_text(encoding="utf-8"))
    assert report["search"]["query_count"] >= 12
    assert set(report["search"]["methods"]) == {"keyword", "semantic", "hybrid"}
    docs = [{"id": key} for key in ("a", "b", "c")]
    rows = [{"left": a, "right": b, "current": {"decision": "link"}} for a, b in (("a", "b"), ("b", "c"))]
    assert suggested_groups(docs, rows) == [["a", "b"]]

