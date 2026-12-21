"""Runtime inference uses only extracted or reviewer-supplied field values."""
import json
import math
from difflib import SequenceMatcher
from pathlib import Path

from .extraction import MATCH_FIELDS, clean

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("id_similarity", "id_exact", "address_similarity", "plot_exact", "pin_exact",
            "missing_id", "missing_plot", "missing_address", "missing_pin")


def make_features(left, right):
    values = {
        field: tuple(clean(field, record.get(field, "")) for record in (left, right))
        for field in MATCH_FIELDS
    }
    parcel, plot, address, pin = (values[key] for key in MATCH_FIELDS)

    def agreement(pair):
        return int(all(pair) and pair[0] == pair[1])

    def similarity(pair):
        if not all(pair):
            return 0.0
        first, second = sorted(pair)
        return SequenceMatcher(None, first, second, autojunk=False).ratio()

    return dict(zip(FEATURES, (similarity(parcel), agreement(parcel), similarity(address),
                              agreement(plot), agreement(pin), int(not all(parcel)),
                              int(not all(plot)), int(not all(address)), int(not all(pin)))))


def baseline(features):
    if features["missing_id"]:
        return "review"
    return "link" if features["id_exact"] else "different"


def load_model():
    return json.loads((ROOT / "models/matcher.json").read_text(encoding="utf-8"))


def score(model, features):
    logit = model["intercept"] + sum(model["weights"][key] * features[key] for key in FEATURES)
    return 1 / (1 + math.exp(-logit))


def decision(probability, lower, upper):
    if probability > upper:
        return "link"
    if probability < lower:
        return "different"
    return "review"


def compare(model, left, right):
    features = make_features(left, right)
    probability = score(model, features)
    return {"score": probability, "decision": decision(probability, model["lower"], model["upper"]),
            "features": features, "lower": model["lower"], "upper": model["upper"],
            "baseline": baseline(features), "model_id": model["id"]}

