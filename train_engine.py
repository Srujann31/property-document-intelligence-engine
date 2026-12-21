"""Train on grouped OCR records, select on validation, and measure on frozen holdout."""
import argparse
import json
from collections import Counter
from time import perf_counter

import joblib
import numpy as np

# Initialize the ONNX CPU runtime before scikit-learn's native DLLs on Windows.
from intelligence.features import FEATURES, pair_features, record_values
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from evaluate import assert_isolation, write_json
from generate_engine_data import FOLDER, MANIFEST, OWNERS, SEED, STREETS, TYPES
from intelligence.extraction import ROOT, read_pdf
from intelligence.inference import MODEL_DIR, outcome
from intelligence.matching import baseline as exact_id, load_model as legacy_weights
from intelligence.matching import make_features as legacy_features, score as legacy_score
from intelligence.normalization import normalize
from intelligence.search import SearchIndex, passages

REPORT = ROOT / "reports/engine-evaluation.json"
QUERY_LABELS = MANIFEST.parent / "engine-queries.json"
CACHE = ROOT / ".local/engine-pages.json"


def audit_split(corpus):
    rows = corpus["records"]
    assert_isolation(rows)
    indexed = {doc["file"]: doc for doc in rows}
    assert len(indexed) == len(rows)
    assert all(row["split"] == "test" for row in rows if row["layout"] == "certificate register")
    for split, pairs in corpus["pairs"].items():
        keys = set()
        for pair in pairs:
            a, b = (indexed[pair[key]] for key in ("left", "right"))
            identity = frozenset((a["file"], b["file"]))
            assert len(identity) == 2 and identity not in keys
            assert a["split"] == b["split"] == split
            assert pair["match"] == int(a["property"] == b["property"])
            keys.add(identity)


def get_pages(records, refresh):
    if not refresh and CACHE.exists():
        pages = json.loads(CACHE.read_text(encoding="utf-8"))
        if set(pages) == {row["file"] for row in records}:
            return pages
    pages = {}
    for i, row in enumerate(records, 1):
        name = row["file"]
        pages[name] = read_pdf(FOLDER / name, name)
        if i % 30 == 0:
            print(f"Read {i}/{len(records)} PDFs", flush=True)
    write_json(CACHE, pages)
    return pages


def matrix(pairs, values):
    features = [pair_features(values[pair["left"]], values[pair["right"]]) for pair in pairs]
    x = np.asarray([[row[f] for f in FEATURES] for row in features])
    return x, np.asarray([pair["match"] for pair in pairs]), features


def measures(y, prediction):
    precision, recall, f1, _ = precision_recall_fscore_support(y, prediction, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(y, prediction)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1),
            "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def policy_stats(y, scores, features, lower, upper):
    decisions = [outcome(score, lower, upper, row)[0] for score, row in zip(scores, features)]
    counts = {f"{truth}_{decision}": 0 for truth in ("same", "different")
              for decision in ("link", "review", "different")}
    for actual, decision in zip(y, decisions):
        counts[f"{'same' if actual else 'different'}_{decision}"] += 1
    reviews = counts["same_review"] + counts["different_review"]
    cost = 8 * counts["different_link"] + 3 * counts["same_different"] + reviews
    return {"counts": counts, "cost": cost, "coverage": 1 - reviews / len(y)}


def thresholds(y, scores, features):
    # Freeze the review cost before seeing test predictions. Break ties toward fewer false joins.
    sweep = []
    for lower in (value / 100 for value in range(5, 50, 5)):
        for upper in (value / 100 for value in range(50, 100, 5)):
            stats = policy_stats(y, scores, features, lower, upper)
            key = (stats["cost"], stats["counts"]["different_link"], -stats["coverage"], lower, upper)
            sweep.append((key, round(float(lower), 3), round(float(upper), 3)))
    _, lower, upper = min(sweep)
    return lower, upper, policy_stats(y, scores, features, lower, upper)


def examples(pairs, prediction, scores=None, features=None):
    groups = {"false_positive": [], "false_negative": []}
    for index, (pair, guess) in enumerate(zip(pairs, prediction)):
        if pair["match"] == guess:
            continue
        failure = "false_positive" if guess else "false_negative"
        if len(groups[failure]) >= 5:
            continue
        groups[failure].append({**pair,
                                "score": float(scores[index]) if scores is not None else None,
                                "features": features[index] if features is not None else None})
    return groups


def timed(function):
    start = perf_counter()
    result = function()
    return result, (perf_counter() - start) * 1000


def extraction_report(records, pages):
    counts = {}
    errors = []
    for record in records:
        for truth, page in zip(record["pages"], pages[record["file"]], strict=True):
            for route in ("all", truth["route"]):
                bucket = counts.setdefault(route, {})
                fields = {row["field"] for row in truth["fields"]} | {row["field"] for row in page["fields"]}
                for field in fields:
                    gold = [entry["value"] for entry in truth["fields"] if entry["field"] == field]
                    actual = [entry["original"] for entry in page["fields"] if entry["field"] == field]
                    expectation = Counter(normalize(field, value) for value in gold)
                    observation = Counter(normalize(field, value) for value in actual)
                    observed = bucket.setdefault(field, Counter())
                    observed.update(gold=len(gold), extracted=len(actual),
                                    correct=sum((expectation & observation).values()),
                                    raw_exact=sum((Counter(gold) & Counter(actual)).values()))
                    if route == "all" and expectation != observation and len(errors) < 20:
                        errors.append({"file": record["file"], "page": page["page"],
                                       "method": page["method"], "field": field, "gold": gold, "observed": actual})
    for fields in counts.values():
        for key, stats in fields.items():
            correct, gold, found = (stats[k] for k in ("correct", "gold", "extracted"))
            fields[key] = {**stats, "precision": correct / found if found else None,
                           "recall": correct / gold if gold else None, "f1": 2 * correct / (gold + found)}
    return {"fields": counts, "errors": errors}


def labelled_queries(records):
    """Relevance is defined using printed gold fields and predeclared document categories."""
    def value(row, key):
        return next((field["value"] for page in row["pages"] for field in page["fields"]
                     if field["field"] == key or (key == "owner" and field["field"] == "assessed_party")), "")
    queries = []

    def add(text, kind, criterion):
        files = [{"file": row["file"], "page": row["pages"][-1]["page"]} for row in records if criterion(row)]
        if files:
            queries.append({"query": text, "kind": kind, "relevant": files})

    for block in sorted({row["block"] for row in records}):
        add(f"Show properties near {STREETS[block]} Road", "street", lambda row: row["block"] == block)
        survey = f"{17 + block}/2"
        add(f"Find documents mentioning survey number {survey}", "identifier",
            lambda row: value(row, "survey") == survey)
    for person in OWNERS:
        add(f"Find documents associated with {person}", "person",
            lambda row: value(row, "owner").casefold() == person.casefold() or (
                value(row, "owner").casefold() == (person.split()[0][0] + ". " + person.split()[-1]).casefold()))
        if sum(item["kind"] == "person" for item in queries) == 4:
            break
    add("Find evidence of conflicting property ownership details", "conflict",
        lambda row: "ownership discrepancy" in row["remark"])
    add("Two parcel reference numbers recorded for one entry", "conflict",
        lambda row: "conflicting identifiers" in row["remark"])
    for text, kind in zip(("Evidence of a property transaction", "Find the municipal assessment for a parcel",
                          "Find the parcel subdivision and cadastral plan", "Find a recorded charge or release"), TYPES):
        add(text, "document type paraphrase", lambda row: row["type"] == kind)
    return queries


def retrieval_report(records, pages):
    queries = labelled_queries(records)
    write_json(QUERY_LABELS, queries)
    entries = passages([(row["file"], row["file"], pages[row["file"]]) for row in records])
    index, cold = timed(lambda: SearchIndex(entries))
    methods = {}
    for mode in ("keyword", "semantic", "hybrid"):
        rows = []
        for item in queries:
            hits, elapsed = timed(lambda: index.query(item["query"], mode, limit=len(entries) + 1))
            wanted = {(entry["file"], entry["page"]) for entry in item["relevant"]}
            order = [(hit["document_id"], hit["page"]) for hit in hits]
            first = next((i for i, key in enumerate(order, 1) if key in wanted), None)
            rows.append({"query": item["query"], "first_relevant_rank": first,
                         "rr": 1 / first if first else 0., "ms": elapsed,
                         **{f"recall_at_{k}": len(set(order[:k]) & wanted) / len(wanted) for k in (1, 5, 10)},
                         "top5": order[:5]})
        methods[mode] = {key: float(np.mean([row[key] for row in rows])) for key in
                         ("recall_at_1", "recall_at_5", "recall_at_10", "rr", "ms")}
        methods[mode]["queries"] = rows
    return {"query_count": len(queries), "passages": len(entries), "index_ms": cold, "methods": methods}


def run(refresh=False):
    corpus = json.loads(MANIFEST.read_text(encoding="utf-8"))
    audit_split(corpus)
    rows = corpus["records"]
    pages = get_pages(rows, refresh)
    values = {name: record_values(result) for name, result in pages.items()}
    train = matrix(corpus["pairs"]["train"], values)
    val = matrix(corpus["pairs"]["validation"], values)
    estimators = {
        "Logistic Regression": (LogisticRegression(max_iter=500, random_state=SEED), "logistic.joblib"),
        "Random Forest": (RandomForestClassifier(n_estimators=200, min_samples_leaf=4, max_depth=10,
                                                  random_state=SEED, n_jobs=1), "forest.joblib"),
    }
    validation = {}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (model, artifact) in estimators.items():
        model.fit(train[0], train[1])
        scores = model.predict_proba(val[0])[:, 1]
        lower, upper, metrics = thresholds(val[1], scores, val[2])
        validation[name] = {"lower": lower, "upper": upper, **metrics, "at_half": measures(val[1], scores >= .5)}
        joblib.dump(model, MODEL_DIR / artifact, compress=3)
    winner = min(validation, key=lambda name: (validation[name]["cost"], -validation[name]["at_half"]["f1"]))
    policy = {"algorithm": winner, "artifact": estimators[winner][1], "features": FEATURES,
              "lower": validation[winner]["lower"], "upper": validation[winner]["upper"], "seed": SEED}
    write_json(MODEL_DIR / "policy.json", policy)
    print(f"Validation selected {winner} at {policy['lower']} and {policy['upper']}", flush=True)

    # No test features or labels are used until the decision policy has been written.
    pairs = corpus["pairs"]["test"]
    test = matrix(pairs, values)
    results = {}
    legacy = legacy_weights()
    baselines = {
        "Majority class": lambda: [int(np.mean(train[1]) >= .5)] * len(pairs),
        "Exact matching": lambda: [int(row["id_exact"] or (row["plot_exact"] and row["survey_exact"])) for row in test[2]],
        "Existing candidate rule": lambda: [int(row["pin_exact"] or row["plot_exact"] or row["id_exact"] or
                                                row["address_similarity"] >= .7) for row in test[2]],
        "Existing exact-ID baseline": lambda: [int(exact_id(row) == "link") for row in test[2]],
        "Previous logistic model": lambda: [int(legacy_score(legacy, legacy_features(
            values[pair["left"]], values[pair["right"]])) >= .5) for pair in pairs],
    }
    for name, fn in baselines.items():
        predicted, elapsed = timed(fn)
        results[name] = {**measures(test[1], predicted), "inference_ms_per_pair": elapsed / len(pairs),
                         "errors": examples(pairs, predicted)}
    for name, (model, _) in estimators.items():
        scores, elapsed = timed(lambda: model.predict_proba(test[0])[:, 1])
        predicted = scores >= .5
        limits = validation[name]
        results[name] = {**measures(test[1], predicted), "inference_ms_per_pair": elapsed / len(pairs),
                         "review_policy": policy_stats(test[1], scores, test[2], limits["lower"], limits["upper"]),
                         "errors": examples(pairs, predicted, scores, test[2])}
    selected = results[winner]
    _, feature_ms = timed(lambda: matrix(pairs, values))
    test_records = [row for row in rows if row["split"] == "test"]
    inventory = {}
    for split, folded in corpus["pairs"].items():
        same = sum(row["match"] for row in folded)
        current = [row for row in rows if row["split"] == split]
        inventory[split] = {"documents": len(current), "properties": len({row["property"] for row in current}),
                            "pages": sum(len(row["pages"]) for row in current), "positives": same,
                            "negatives": len(folded) - same,
                            "hard_negatives": sum(not row["match"] and row["nearby"] for row in folded)}
    report = {"inventory": inventory, "validation": validation, "model": policy, "matching": results,
              "warm_features_ms_per_pair": feature_ms / len(pairs), "search": retrieval_report(test_records, pages),
              "extraction": extraction_report(test_records, pages),
              "ocr_routing": {method: sum(page["method"] == method for name in pages for page in pages[name])
                              for method in ("embedded", "ocr")}}
    write_json(REPORT, report)
    print(f"Held-out {winner} F1 {selected['f1']:.3f}; review policy {selected['review_policy']}")
    for name, result in report["search"]["methods"].items():
        print(f"{name}: Recall@5 {result['recall_at_5']:.3f} / MRR {result['rr']:.3f}")
    print(REPORT.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Re-extract the PDFs instead of using the local OCR cache.")
    run(parser.parse_args().refresh)

