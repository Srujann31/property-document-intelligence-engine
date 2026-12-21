"""Load the validation-selected model and apply a separate abstention policy."""
import json
from functools import lru_cache

import joblib

from .extraction import ROOT
from .features import FEATURES, field_signals, pair_features

MODEL_DIR = ROOT / "models/engine"


def review_reason(features):
    if all(features[key] for key in ("missing_id", "missing_plot", "missing_survey")) and (
        features["missing_address"] or features["missing_pin"]
    ):
        return "Too little parcel evidence to make a confident suggestion."
    disagreement = any(features[key] for key in ("id_conflict", "plot_conflict", "survey_conflict"))
    support = features["id_exact"] or features["plot_exact"] or (
        features["survey_exact"] and features["address_similarity"] >= .95)
    if disagreement and support:
        return "Parcel identifiers conflict with other matching parcel evidence."
    return None


def outcome(probability, lower, upper, features):
    reason = review_reason(features)
    if reason or lower <= probability <= upper:
        return "review", reason or "The model score falls within the review band."
    return ("link" if probability > upper else "different"), None


@lru_cache(maxsize=1)
def load_engine():
    setup = json.loads((MODEL_DIR / "policy.json").read_text(encoding="utf-8"))
    if tuple(setup["features"]) != FEATURES:
        raise ValueError("Mismatch between matching model and feature order.")
    return setup, joblib.load(MODEL_DIR / setup["artifact"])


def compare_records(records, pairs):
    if not pairs:
        return []
    setup, estimator = load_engine()
    features = [pair_features(records[a], records[b]) for a, b in pairs]
    scores = estimator.predict_proba([[row[key] for key in FEATURES] for row in features])[:, 1]
    results = []
    for (left, right), row, score in zip(pairs, features, scores):
        decision, reason = outcome(score, setup["lower"], setup["upper"], row)
        results.append({"score": float(score), "decision": decision, "features": row,
                        "lower": setup["lower"], "upper": setup["upper"], "model_id": setup["algorithm"],
                        "review_reason": reason,
                        "signals": field_signals(records[left], records[right], row),
                        "values": {left: records[left], right: records[right]}})
    return results

