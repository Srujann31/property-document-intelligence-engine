"""Train the CPU matcher and evaluate extraction and matching on grouped holdouts."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from generate_corpus import FOLDER, LABELS
from intelligence.extraction import FIELDS, ROOT, clean, match_values, read_pdf
from intelligence.matching import FEATURES, baseline, decision, make_features, score

REPORTS = ROOT / "reports"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def assert_isolation(records):
    for key in ("source_id", "property", "block", "file"):
        seen = {}
        for item in records:
            identity = item[key]
            assert seen.setdefault(identity, item["split"]) == item["split"], (key, identity)
    assert all(row["split"] == "test" for row in records if row["layout"] == "unseen register")


def build_pairs(records):
    """All distinct sources from each block. Different properties in a block share street and PIN."""
    groups = defaultdict(list)
    for item in records:
        groups[item["block"]].append(item)
    result = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            assert a["split"] == b["split"]
            if a["source_id"] == b["source_id"]:
                continue
            result.append((a, b, int(a["property"] == b["property"])))
    return result


def gold_values(item):
    values = {}
    for page in item["pages"]:
        for field in page["fields"]:
            values.setdefault(field["field"], field["value"])
    return values


def page_link(item, page=None):
    if page is None:
        page = next((p["page"] for p in item["pages"] if p["fields"]), 1)
    return f"data/corpus/{item['file']}#page={page}"


def inventory(records):
    return {
        "properties": len({r["property"] for r in records}),
        "sources": len({r["source_id"] for r in records}), "renderings": len(records),
        "layouts": dict(Counter(r["layout"] for r in records)),
        "pages": dict(Counter(p["route"] for r in records for p in r["pages"])),
        "positive_pairs": sum(y for _, _, y in build_pairs(records)),
        "hard_negative_pairs": sum(not y for _, _, y in build_pairs(records)),
    }


def pairs_for(records, values):
    return [(a, b, y, make_features(values[a["source_id"]], values[b["source_id"]]))
            for a, b, y in build_pairs(records)]


def choose_thresholds(model, validation):
    predictions = [(y, score(model, features)) for _, _, y, features in validation]
    # Validation policy: false merge 12, missed link 4, either referral 1.
    costs = {("link", 0): 12, ("different", 1): 4, ("review", 0): 1, ("review", 1): 1}
    best = None
    for i, j in combinations(range(5, 100, 5), 2):
        lower, upper = i / 100, j / 100
        results = [(decision(p, lower, upper), y) for y, p in predictions]
        trial = (sum(costs.get(result, 0) for result in results), results.count(("link", 0)),
                 results.count(("different", 1)), -j, i)
        if best is None or trial < best[0]:
            best = (trial, lower, upper)
    return best[1:]


def match_report(model, pairs, approach):
    keys = {
        ("link", 1): "correct_links", ("link", 0): "false_merges",
        ("different", 1): "missed_links", ("different", 0): "correct_rejections",
        ("review", 1): "review_positive", ("review", 0): "review_negative",
    }
    counts = dict.fromkeys(keys.values(), 0)
    examples = defaultdict(list)
    for a, b, y, features in pairs:
        probability = score(model, features) if approach == "logistic" else None
        status = decision(probability, model["lower"], model["upper"]) if probability is not None else baseline(features)
        key = keys[(status, y)]
        counts[key] += 1
        if len(examples[key]) < 4:
            examples[key].append({"left": page_link(a), "right": page_link(b), "score": probability,
                                  "features": features, "truth": y, "decision": status})
    decisions = len(pairs) - counts["review_positive"] - counts["review_negative"]
    return {"counts": counts, "pairs": len(pairs), "positive": sum(y for _, _, y, _ in pairs),
            "negative": sum(not y for _, _, y, _ in pairs), "decisions": decisions,
            "coverage": decisions / len(pairs), "examples": dict(examples)}


def field_report(records, pages_by_id):
    counts = defaultdict(Counter)
    examples = defaultdict(list)
    for item in records:
        pages = pages_by_id[item["source_id"]]
        for gold, page in zip(item["pages"], pages, strict=True):
            for category in FIELDS:
                expected = [f["value"] for f in gold["fields"] if f["field"] == category]
                found = [f["original"] for f in page["fields"] if f["field"] == category]
                normalized_expected = Counter(clean(category, value) for value in expected)
                normalized_found = Counter(clean(category, value) for value in found)
                overlap = normalized_expected & normalized_found
                tally = counts[category]
                tally["correct"] += sum(overlap.values())
                tally["gold"] += len(expected)
                tally["predicted"] += len(found)
                tally["raw_exact"] += sum((Counter(expected) & Counter(found)).values())
                tally["applicable_slots"] += bool(expected or found)
                tally["exact_slots"] += bool(expected or found) and normalized_expected == normalized_found
                missing = list((normalized_expected - overlap).elements())
                excess = list((normalized_found - overlap).elements())
                for label, values in (("incorrect", list(zip(missing, excess))),
                                      ("missed", missing[len(excess):]),
                                      ("spurious", excess[len(missing):])):
                    if values and len(examples[label]) < 30:
                        examples[label].append({"page": page_link(item, page["page"]), "field": category,
                                                "differences": values, "expected": expected,
                                                "observed": found, "method": page["method"]})
    metrics = {}
    for field, tally in counts.items():
        tp, gold, found = tally["correct"], tally["gold"], tally["predicted"]
        if not (gold or found):
            continue
        metrics[field] = {**tally, "precision": tp / found if found else None,
                          "recall": tp / gold if gold else None,
                          "f1": 2 * tp / (gold + found),
                          "exact_value_agreement": tally["exact_slots"] / tally["applicable_slots"]}
    return {"metrics": metrics, "examples": examples, "pages": sum(len(i["pages"]) for i in records)}


def run(checkpoint, refresh):
    corpus = json.loads(LABELS.read_text(encoding="utf-8"))
    records = corpus["records"]
    stress = json.loads((LABELS.parent / "stress.json").read_text(encoding="utf-8"))["records"]
    assert_isolation(records + stress)
    splits = {name: [r for r in records if r["split"] == name] for name in ("train", "validation", "test")}
    manifest = {key: inventory(rows) for key, rows in {**splits, "all": records}.items()}
    manifest["stress"] = inventory(stress)
    write_json(REPORTS / "split.json", {"seed": corpus["seed"], "stress_seed": corpus["seed"] + 1,
        "inventory": manifest, "assignments": [
        {key: r[key] for key in ("file", "source_id", "property", "block", "split", "layout")} for r in records + stress]})

    cache = ROOT / ".local/rules-pages.json"
    all_records = records + stress
    if refresh or not cache.exists() or len(json.loads(cache.read_text(encoding="utf-8"))) != len(all_records):
        pages = {}
        for i, item in enumerate(all_records):
            source = item["source_id"]
            pages[source] = read_pdf(FOLDER / item["file"], source)
            if (i + 1) % 24 == 0:
                print(f"Extracted {i + 1}/{len(all_records)} documents", flush=True)
        write_json(cache, pages)
    pages = json.loads(cache.read_text(encoding="utf-8"))
    by_split = {name: {r["source_id"]: pages[r["source_id"]] for r in rows} for name, rows in splits.items()}
    gold = {r["source_id"]: gold_values(r) for r in all_records}
    actual = {source: match_values(value) for source, value in pages.items()}
    train = pairs_for(splits["train"], gold)
    estimator = LogisticRegression(C=1, random_state=corpus["seed"]).fit(
        [[f[key] for key in FEATURES] for _, _, _, f in train], [y for _, _, y, _ in train])
    model = {"id": "logistic-property-v1", "intercept": float(estimator.intercept_[0]),
             "weights": dict(zip(FEATURES, map(float, estimator.coef_[0])))}
    validation = pairs_for(splits["validation"], actual)
    model["lower"], model["upper"] = choose_thresholds(model, validation)
    write_json(ROOT / "models/matcher.json", model)
    heldout = splits["test"]
    test = {label: pairs_for(heldout, values) for label, values in
            (("generator_reference", gold), ("rules_extraction", actual))}
    unseen = [r for r in heldout if r["layout"] == "unseen register"]
    extraction = {"rules": field_report(heldout, by_split["test"]),
                  "rules_unseen_layout": field_report(unseen, by_split["test"]),
                  "rules_stress": field_report(stress, pages),
                  "model": {"status": "Awaiting training", "metrics": {}}}
    if checkpoint:
        from layout_pipeline import predict_pages
        predicted = predict_pages(checkpoint, heldout, by_split["test"])
        extraction["model"] = {"status": "Evaluated", **field_report(heldout, predicted)}
        extraction["model_unseen_layout"] = field_report(unseen, predicted)
        extraction["model_stress"] = field_report(stress, predict_pages(checkpoint, stress, pages))
    matching = {input_name: {approach: match_report(model, pairs, approach) for approach in ("baseline", "logistic")}
                for input_name, pairs in test.items()}
    stress_matching = {label: {approach: match_report(model, pairs_for(stress, values), approach)
                              for approach in ("baseline", "logistic")} for label, values in
                       (("generator_reference", gold), ("rules_extraction", actual))}
    engine = "Tesseract 5.5.0 (bundled with MuPDF 1.26.11 / PyMuPDF 1.26.6)"
    report = {"ocr_version": engine, "extractor": "Label and wrapped-value rules (intelligence/extraction.py)",
              "inventory": manifest, "model": model, "extraction": extraction,
              "matching": matching, "matching_stress": stress_matching}
    write_json(REPORTS / "evaluation.json", report)
    print(f"Test: {manifest['test']} | {engine}")
    for label, evaluations in matching.items():
        for approach, result in evaluations.items():
            print(f"{label} {approach}: {result['counts']} coverage={result['coverage']:.1%}")
    print("Extraction:", ", ".join(f"{key}={value['f1']:.3f}" for key, value in extraction["rules"]["metrics"].items()))
    for label, evaluations in stress_matching.items():
        for approach, result in evaluations.items():
            print(f"Stress {label} {approach}: {result['counts']} coverage={result['coverage']:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Optional trained LayoutLMv3 directory")
    parser.add_argument("--refresh", action="store_true", help="Reread all PDF pages even if a cache exists")
    args = parser.parse_args()
    run(args.checkpoint, args.refresh)

