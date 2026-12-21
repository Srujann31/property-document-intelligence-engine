"""Pair features use only values that have source evidence."""
from difflib import SequenceMatcher

import numpy as np

from .embeddings import address_vector
from .extraction import MATCH_FIELDS
from .normalization import area_square_metres, normalize, tokens

KEYS = (*MATCH_FIELDS, "owner", "assessed_party", "survey", "area")
FEATURES = ("id_exact", "id_similarity", "plot_exact", "survey_exact", "pin_exact", "address_similarity",
            "address_semantic", "name_exact", "name_similarity", "area_relative_difference",
            "id_conflict", "plot_conflict", "survey_conflict",
            "missing_id", "missing_plot", "missing_survey", "missing_pin", "missing_address", "missing_name", "missing_area")
FIELD_NAMES = {"property_id": "Property ID", "plot": "Plot number", "survey": "Survey number",
               "pin": "PIN", "property_address": "Property address", "owner": "Recorded owner",
               "assessed_party": "Assessed party", "area": "Property area"}


def record_values(pages, corrections=None):
    corrections = corrections or {}
    values = {}
    for page in pages:
        for item in page["fields"]:
            key = item["field"]
            if key in KEYS and key not in values:
                values[key] = corrections.get(item["id"], item["original"])
    return values


def similarity(values):
    return SequenceMatcher(None, *sorted(values), autojunk=False).ratio() if all(values) else 0.


def name_similarity(values):
    if not all(values):
        return 0.
    left, right = [tokens(value) for value in values]
    if not left or not right:
        return 0.
    if len(left) == len(right) and left[-1] == right[-1] and all(
        a == b or min(len(a), len(b)) == 1 and a[0] == b[0] for a, b in zip(left[:-1], right[:-1])
    ):
        return .9 if values[0] != values[1] else 1.
    return similarity(values)


def pair_features(left, right):
    values = {field: tuple(normalize(field, record.get(field, "")) for record in (left, right)) for field in KEYS}
    plot, survey, pin = (values[key] for key in ("plot", "survey", "pin"))
    identity, address = (values[key] for key in ("property_id", "property_address"))
    owner = tuple(record.get("owner") or record.get("assessed_party") or "" for record in (left, right))
    owner = tuple(normalize("owner", value) for value in owner)
    area = tuple(area_square_metres(record.get("area", "")) for record in (left, right))

    def same(pair):
        return int(all(pair) and pair[0] == pair[1])

    def conflict(pair):
        return int(all(pair) and pair[0] != pair[1])

    semantic = float(np.clip(address_vector(address[0]) @ address_vector(address[1]), -1, 1)) if all(address) else 0.
    area_difference = min(1., abs(area[0] - area[1]) / max(area)) if all(area) else 0.
    return dict(zip(FEATURES, (same(identity), similarity(identity), same(plot), same(survey), same(pin),
                              similarity(address), semantic, same(owner), name_similarity(owner), area_difference,
                              conflict(identity), conflict(plot), conflict(survey), int(not all(identity)),
                              int(not all(plot)), int(not all(survey)), int(not all(pin)), int(not all(address)),
                              int(not all(owner)), int(not all(area)))))


def field_signals(left, right, features):
    signals = []
    for field, caption in FIELD_NAMES.items():
        a, b = left.get(field), right.get(field)
        if not (a and b):
            status = "missing"
        elif field == "area":
            status = "unparsed" if features["missing_area"] else (
                "agrees" if features["area_relative_difference"] <= .02 else "differs")
        else:
            status = "agrees" if normalize(field, a) == normalize(field, b) else "differs"
        signals.append({"field": field, "label": caption, "status": status, "values": [a, b]})
    return signals

