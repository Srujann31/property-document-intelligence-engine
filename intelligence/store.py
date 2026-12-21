"""SQLite storage and case-scoped review operations."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from itertools import combinations
from uuid import uuid4

from .extraction import ROOT, clean, match_values, read_pdf
from .features import record_values
from .inference import compare_records
from .matching import compare, load_model

DEMO_CASE = "fern-road"
SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY, title TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, source_name TEXT NOT NULL, pdf BLOB NOT NULL,
  featured INTEGER NOT NULL, comparison INTEGER NOT NULL, case_id TEXT NOT NULL REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS pages (
  document_id TEXT NOT NULL REFERENCES documents(id), number INTEGER NOT NULL, evidence TEXT NOT NULL,
  PRIMARY KEY(document_id, number)
);
CREATE TABLE IF NOT EXISTS timeline (
  document_id TEXT PRIMARY KEY REFERENCES documents(id), date_field TEXT, page INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
  id INTEGER PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
  field_id TEXT NOT NULL, value TEXT NOT NULL, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, correction_id INTEGER NOT NULL, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  case_id TEXT NOT NULL REFERENCES cases(id), all_pairs INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS suggestions (
  run INTEGER NOT NULL REFERENCES runs(id), left_id TEXT NOT NULL REFERENCES documents(id),
  right_id TEXT NOT NULL REFERENCES documents(id), result TEXT NOT NULL,
  PRIMARY KEY(run, left_id, right_id)
);
CREATE TABLE IF NOT EXISTS review_actions (
  id INTEGER PRIMARY KEY, left_id TEXT NOT NULL REFERENCES documents(id),
  right_id TEXT NOT NULL REFERENCES documents(id), status TEXT NOT NULL,
  run INTEGER NOT NULL REFERENCES runs(id), created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class MissingRecord(LookupError):
    """A case, document, evidence field, or comparison is absent."""


@contextmanager
def connect(path, write=False):
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    finally:
        db.close()


def list_cases(db):
    return [dict(row) for row in db.execute("SELECT id,title FROM cases ORDER BY rowid")]


def get_case(db, case_id):
    row = db.execute("SELECT id,title FROM cases WHERE id=?", (case_id,)).fetchone()
    if row is None:
        raise MissingRecord("Case not found.")
    return dict(row)


def create_case(db):
    number = db.execute("SELECT count(*) FROM cases WHERE id<>?", (DEMO_CASE,)).fetchone()[0] + 1
    case_id = uuid4().hex
    db.execute("INSERT INTO cases(id,title) VALUES (?,?)", (case_id, f"Case {number}"))
    return get_case(db, case_id)


def document_id(raw, case_id):
    digest = hashlib.sha256(raw).hexdigest()
    # Keep existing Fern Road source links valid after the database upgrade.
    return digest if case_id == DEMO_CASE else f"{case_id}-{digest}"


def document_exists(db, case_id, key):
    return db.execute("SELECT 1 FROM documents WHERE id=? AND case_id=?", (key, case_id)).fetchone() is not None


def document_pages(db, key):
    return [json.loads(row[0]) for row in db.execute(
        "SELECT evidence FROM pages WHERE document_id=? ORDER BY number", (key,))]


def insert_document(db, case_id, raw, pages, title, filename, featured=False, comparison=False):
    key = document_id(raw, case_id)
    if document_exists(db, case_id, key):
        return key, False
    db.execute("""INSERT INTO documents(id,title,source_name,pdf,featured,comparison,case_id)
                  VALUES (?,?,?,?,?,?,?)""", (key, title, filename, raw, featured, comparison, case_id))
    for page in pages:
        db.execute("INSERT INTO pages VALUES (?,?,?)", (key, page["page"], json.dumps(page)))
    date = next((field for page in pages for field in page["fields"]
                 if field["field"] in ("registration_date", "document_date")), None)
    event_page = date["page"] if date else next((page["page"] for page in pages if page["fields"]), 1)
    db.execute("INSERT INTO timeline VALUES (?,?,?)", (key, date["id"] if date else None, event_page))
    return key, True


def correction_history(db, case_id):
    return [dict(row) for row in db.execute("""SELECT c.* FROM corrections c
        JOIN documents d ON d.id=c.document_id WHERE d.case_id=? ORDER BY c.id""", (case_id,))]


def latest_values(history):
    return {row["field_id"]: row["value"] for row in history}


def rerun(db, case_id, include_all=None):
    get_case(db, case_id)
    if include_all is None:
        latest = db.execute("SELECT all_pairs FROM runs WHERE case_id=? ORDER BY id DESC LIMIT 1",
                            (case_id,)).fetchone()
        include_all = bool(latest and latest["all_pairs"])
    keys = [row[0] for row in db.execute("SELECT id FROM documents WHERE case_id=? ORDER BY id", (case_id,))]
    history = correction_history(db, case_id)
    values = latest_values(history)
    pages = {key: document_pages(db, key) for key in keys}
    run = db.execute("INSERT INTO runs(correction_id,case_id,all_pairs) VALUES (?,?,?)",
                     (history[-1]["id"] if history else 0, case_id, int(include_all))).lastrowid
    pairs = list(combinations(keys, 2))
    if include_all:
        records = {key: record_values(source, values) for key, source in pages.items()}
        results = compare_records(records, pairs)
        db.executemany("INSERT INTO suggestions VALUES (?,?,?,?)",
                       [(run, left, right, json.dumps(result)) for (left, right), result in zip(pairs, results)])
        return run
    documents = {key: match_values(source, values) for key, source in pages.items()}
    model = load_model()
    for left, right in pairs:
        result = compare(model, documents[left], documents[right])
        features = result["features"]
        if not (features["pin_exact"] or features["plot_exact"] or features["id_exact"] or
                features["address_similarity"] >= .7):
            continue
        result["values"] = {left: documents[left], right: documents[right]}
        db.execute("INSERT INTO suggestions VALUES (?,?,?,?)", (run, left, right, json.dumps(result)))
    return run


def initialize(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with connect(path, write=True) as db:
        db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
        demo_created = db.execute("INSERT OR IGNORE INTO cases(id,title) VALUES (?,?)",
                                  (DEMO_CASE, "Fern Road parcel review")).rowcount
        for table in ("documents", "runs"):
            if "case_id" not in {column["name"] for column in db.execute(f"PRAGMA table_info({table})")}:
                db.execute(f"ALTER TABLE {table} ADD COLUMN case_id TEXT REFERENCES cases(id)")
                db.execute(f"UPDATE {table} SET case_id=?", (DEMO_CASE,))
            db.execute(f"CREATE INDEX IF NOT EXISTS {table}_case_id ON {table}(case_id)")
        if "all_pairs" not in {column["name"] for column in db.execute("PRAGMA table_info(runs)")}:
            db.execute("ALTER TABLE runs ADD COLUMN all_pairs INTEGER NOT NULL DEFAULT 0")
        if not demo_created:
            return
        if db.execute("SELECT 1 FROM documents LIMIT 1").fetchone():
            return
        demo = ROOT / "data/demo"
        for item in json.loads((demo / "case.json").read_text(encoding="utf-8")):
            filename = demo / item["file"]
            raw = filename.read_bytes()
            pages = read_pdf(filename, document_id(raw, DEMO_CASE))
            insert_document(db, DEMO_CASE, raw, pages, item["title"], item["file"], item["featured"], item["comparison"])
        rerun(db, DEMO_CASE)


def remove_document(db, case_id, key):
    if not document_exists(db, case_id, key):
        raise MissingRecord("Document not found in this case.")
    db.execute("DELETE FROM review_actions WHERE left_id=? OR right_id=?", (key, key))
    db.execute("DELETE FROM suggestions WHERE left_id=? OR right_id=?", (key, key))
    db.execute("DELETE FROM corrections WHERE document_id=?", (key,))
    db.execute("DELETE FROM timeline WHERE document_id=?", (key,))
    db.execute("DELETE FROM pages WHERE document_id=?", (key,))
    db.execute("DELETE FROM documents WHERE id=? AND case_id=?", (key, case_id))


def save_correction(db, case_id, key, field_id, value):
    if not document_exists(db, case_id, key):
        raise MissingRecord("Document not found in this case.")
    field = next((f for p in document_pages(db, key) for f in p["fields"] if f["id"] == field_id), None)
    if field is None:
        raise MissingRecord("Evidence field not found.")
    if field["field"] in ("document_date", "registration_date"):
        from datetime import date
        try:
            date.fromisoformat(clean("document_date", value))
        except ValueError:
            raise ValueError("Enter a date such as 2025-03-14 or 14 March 2025.") from None
    # Deleting a document can remove the latest correction. Keep run watermarks monotonic.
    db.execute("""INSERT INTO corrections(id,document_id,field_id,value)
        VALUES (max(coalesce((SELECT max(id) FROM corrections),0),
                    coalesce((SELECT max(correction_id) FROM runs),0)) + 1,?,?,?)""",
        (key, field_id, value))


def pair_rows(db, run):
    return {(row["left_id"], row["right_id"]): json.loads(row["result"]) for row in db.execute(
        "SELECT * FROM suggestions WHERE run=?", (run,))}


def conflicting(pair):
    fields = pair["features"]
    return (pair["decision"] == "review" or
            (pair["decision"] == "link" and any(signal["status"] == "differs" and
             signal["field"] in ("owner", "property_address") for signal in pair.get("signals", []))) or
            (fields["address_similarity"] >= .8 and fields["pin_exact"] and
             ((not fields["missing_plot"] and not fields["plot_exact"]) or
              (not fields["missing_id"] and not fields["id_exact"]))))


def case_state(db, case_id):
    case = get_case(db, case_id)
    history = correction_history(db, case_id)
    corrections = latest_values(history)
    runs = [dict(row) for row in db.execute(
        "SELECT * FROM runs WHERE case_id=? ORDER BY id DESC LIMIT 2", (case_id,))]
    current = runs[0] if runs else None
    previous = pair_rows(db, runs[1]["id"]) if len(runs) > 1 else {}
    current_pairs = pair_rows(db, current["id"]) if current else {}
    # Once flagged, a pair retains its review state across any number of runs.
    ever_flagged = set()
    for row in db.execute("""SELECT s.left_id,s.right_id,s.result FROM suggestions s
        JOIN runs r ON r.id=s.run WHERE r.case_id=?""", (case_id,)):
        if conflicting(json.loads(row["result"])):
            ever_flagged.add((row["left_id"], row["right_id"]))
    actions = {(row["left_id"], row["right_id"]): dict(row) for row in db.execute(
        """SELECT a.* FROM review_actions a JOIN runs r ON r.id=a.run
           WHERE r.case_id=? ORDER BY a.id""", (case_id,))}
    pairs = []
    for keys, pair in current_pairs.items():
        action = actions.get(keys)
        pairs.append({"left": keys[0], "right": keys[1], "current": pair, "previous": previous.get(keys),
                      "review": action["status"] if action else "open" if keys in ever_flagged else None})
    documents = []
    for row in db.execute("""SELECT d.id,d.title,d.source_name,d.featured,d.comparison,t.date_field,t.page
                             FROM documents d JOIN timeline t ON d.id=t.document_id
                             WHERE d.case_id=?""", (case_id,)):
        doc = dict(row)
        pages = document_pages(db, doc["id"])
        for page in pages:
            page.pop("words")
        date_field = next((f for p in pages for f in p["fields"] if f["id"] == doc["date_field"]), None)
        date = clean(date_field["field"], corrections.get(date_field["id"], date_field["original"])) if date_field else None
        doc["date"] = date if date and len(date) == 10 and date[4] == "-" and date[7] == "-" else None
        doc["pages"] = pages
        documents.append(doc)
    documents.sort(key=lambda doc: (doc["date"] is None, doc["date"] or "", doc["title"]))
    return {**case, "documents": documents, "groups": suggested_groups(documents, pairs),
            "pairs": pairs, "corrections": history, "run": current, "previous_run": runs[1] if len(runs) > 1 else None,
            "dirty": bool(history and (not current or current["correction_id"] < history[-1]["id"]))}


def suggested_groups(documents, pairs):
    """A group requires all pairwise links, never a transitive leap through one document."""
    links = {frozenset((row["left"], row["right"])) for row in pairs
             if row["current"]["decision"] == "link"}
    groups = []
    for document in documents:
        key = document["id"]
        group = next((members for members in groups if all(frozenset((key, other)) in links for other in members)), None)
        if group is None:
            groups.append([key])
        else:
            group.append(key)
    return [group for group in groups if len(group) > 1]


def search_sources(db, case_id):
    get_case(db, case_id)
    documents = [(row["id"], row["source_name"], document_pages(db, row["id"])) for row in db.execute(
        "SELECT id,source_name FROM documents WHERE case_id=? ORDER BY id", (case_id,))]
    history = correction_history(db, case_id)
    run = db.execute("SELECT max(id) FROM runs WHERE case_id=?", (case_id,)).fetchone()[0]
    flags = set()
    for (left, right), pair in pair_rows(db, run).items():
        if pair["decision"] != "different" and any(signal["field"] == "owner" and
                signal["status"] == "differs" for signal in pair.get("signals", [])):
            flags.update((left, right))
    version = (tuple(key for key, _, _ in documents), tuple(row["id"] for row in history), run)
    return version, documents, latest_values(history), flags


def save_review(db, case_id, first, second, status):
    left, right = sorted((first, second))
    run = db.execute("SELECT max(id) FROM runs WHERE case_id=?", (case_id,)).fetchone()[0]
    if (left, right) not in pair_rows(db, run):
        raise MissingRecord("Comparison not found.")
    db.execute("INSERT INTO review_actions(left_id,right_id,status,run) VALUES (?,?,?,?)",
               (left, right, status, run))

