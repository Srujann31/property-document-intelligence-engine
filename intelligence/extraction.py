"""Page words are the shared input for extraction and token classification."""
import os
from pathlib import Path

import pymupdf

from .normalization import normalize as clean

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "buyer": "buyer", "purchaser": "purchaser", "owner": "owner",
    "recorded owner": "owner", "person": "person", "organization": "organization",
    "property id": "property_id", "parcel reference": "property_id",
    "plot no": "plot", "plot number": "plot", "lot number": "plot",
    "survey no": "survey", "survey number": "survey", "cadastral survey": "survey", "survey ref": "survey",
    "property area": "area", "parcel area": "area", "area": "area", "extent": "area",
    "registration date": "registration_date", "registered on": "registration_date",
    "document type": "document_type", "record type": "document_type",
    "name of owner": "owner", "assessed party": "assessed_party",
    "property address": "property_address", "site address": "property_address",
    "parcel location": "property_address", "residential address": "party_address",
    "party address": "party_address", "address": "address",
    "pin": "pin", "pin code": "pin", "postal pin": "pin",
    "date": "document_date", "document date": "document_date", "recorded on": "document_date",
}
FIELDS = tuple(dict.fromkeys(LABELS.values()))
MATCH_FIELDS = ("property_id", "plot", "property_address", "pin")
PLACEHOLDERS = {"awaiting entry", "not recorded", "pending", "n/a", "none", "nil"}


def page_words(page):
    # The OCR text layer uses unrotated page coordinates, like embedded words.
    text = page.get_textpage()
    method = "embedded"
    if not text.extractText().strip():
        method = "ocr"
        try:
            bundled = ROOT / "data/tessdata"
            folder = os.environ.get("TESSDATA_PREFIX") or (str(bundled) if bundled.exists() else None)
            text = page.get_textpage_ocr(language="eng", dpi=240, full=True, tessdata=folder)
            if not text.extractWORDS() and page.get_images():
                text = page.get_textpage_ocr(language="eng", dpi=300, full=True, tessdata=folder)
        except (RuntimeError, ValueError, OSError) as error:
            return method, [], f"OCR failed: {error}"
    words = [
        {"text": w[4], "bbox": list(w[:4]), "line": list(w[5:7])}
        for w in text.extractWORDS()
    ]
    return method, words, None if words else "No readable text on this page."


def bounds(words):
    boxes = [word["bbox"] for word in words]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def observation(field, label, original, excerpt, indices, words):
    selected = [words[i] for i in indices]
    return {
        "field": field, "label": label, "original": original,
        "cleaned": clean(field, original), "source_line": excerpt,
        "bbox": bounds(selected), "boxes": [word["bbox"] for word in selected],
        "word_indices": indices,
    }


def extract_rules(words):
    lines = {}
    for index, word in enumerate(words):
        lines.setdefault(tuple(word["line"]), []).append(index)
    rows = [(indices, " ".join(words[i]["text"] for i in indices)) for indices in lines.values()]
    fields = []
    legacy_sheet = "FICTIONAL RECORD FOR ANALYST" in " ".join(line.upper() for _, line in rows)
    for position, (indices, line) in enumerate(rows):
        label, separator, value = line.partition(":")
        field = LABELS.get(" ".join(label.lower().replace(".", "").split()))
        if legacy_sheet and field == "survey":
            field = "plot"  # The original synthetic fixtures used survey labels for their plot.
        entered = value.strip().strip("[]()_—- ").casefold()
        if not separator or not field or not entered or entered in PLACEHOLDERS:
            continue
        first_value = len(line[:line.index(":") + 1].split())
        if line[line.index(":") + 1:line.index(":") + 2] not in ("", " "):
            first_value -= 1
        value_indices = indices[first_value:]
        excerpt = line
        if field in ("property_address", "party_address", "address") and value.rstrip().endswith(",") and position + 1 < len(rows):
            next_indices, continuation = rows[position + 1]
            box = words[next_indices[0]]["bbox"]
            previous = words[indices[0]]["bbox"]
            if ":" not in continuation and 0 < box[1] - previous[1] < 26 and box[0] >= previous[0] - 3:
                value += " " + continuation
                value_indices += next_indices
                excerpt += "\n" + continuation
        if value_indices:
            fields.append(observation(field, label, value.strip(), excerpt, value_indices, words))
    return fields


def read_pdf(path, document_id):
    results = []
    with pymupdf.open(path) as pdf:
        if not pdf.is_pdf or pdf.needs_pass or not 0 < len(pdf) <= 80:
            raise ValueError("Choose an unlocked PDF with 1–80 pages.")
        for page in pdf:
            if max(page.rect.width, page.rect.height) > 2400:
                raise ValueError("PDF pages must be at most 2400 points on each side.")
            method, words, issue = page_words(page)
            fields = extract_rules(words)
            for number, field in enumerate(fields):
                field.update(id=f"{document_id}:{page.number + 1}:{number}", document_id=document_id,
                             page=page.number + 1, method=method)
            # Rotation is applied at display time using the same matrix as the rendered page.
            lines = {}
            for word in words:
                lines.setdefault(tuple(word["line"]), []).append(word["text"])
            raw = "\n".join(" ".join(line) for line in lines.values())
            results.append({"document_id": document_id, "page": page.number + 1, "method": method,
                            "width": page.rect.width, "height": page.rect.height,
                            "rotation": list(page.rotation_matrix), "words": words, "fields": fields,
                            "raw_text": raw, "normalized_text": clean("text", raw),
                            "ocr_confidence": None, "issue": issue})
    return results


def match_values(pages, corrections=None):
    corrections = corrections or {}
    values = {}
    for page in pages:
        for field in page["fields"]:
            key = field["field"]
            if key in MATCH_FIELDS and key not in values:
                values[key] = corrections.get(field["id"], field["original"])
    return values

