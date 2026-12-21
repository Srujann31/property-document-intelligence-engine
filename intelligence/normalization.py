"""Normalize observed text without changing the evidence stored beside it."""
import re
import unicodedata
from datetime import datetime

from extract_fields import clean as starter_clean

ADDRESS_WORDS = {"rd": "road", "st": "street", "ln": "lane", "crossrd": "crossroad"}
AREA_SCALE = {"sqm": 1., "m2": 1., "square metres": 1., "sq m": 1.,
              "sqft": .09290304, "sq ft": .09290304, "ft2": .09290304,
              "hectare": 10000., "hectares": 10000., "ha": 10000., "acre": 4046.8564224}


def plain(value):
    text = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in text if not unicodedata.combining(char))


def tokens(value):
    return re.findall(r"\d+(?:/\d+)+|[^\W_]+", plain(value), re.UNICODE)


def area_square_metres(value):
    match = re.fullmatch(r"([\d,]+(?:\.\d+)?)\s*(.+)", plain(value).strip())
    if not match:
        return None
    quantity, unit = match.groups()
    scale = AREA_SCALE.get(" ".join(unit.split()))
    if not scale:
        return None
    try:
        amount = float(quantity.replace(",", "")) * scale
    except ValueError:
        return None
    return amount if 0 < amount < 1e10 else None


def normalize(field, value):
    text = " ".join(plain(value).split())
    if field in ("property_id", "plot", "survey"):
        return re.sub(r"[^a-z0-9/]", "", text)
    if field in ("property_address", "party_address"):
        return " ".join(ADDRESS_WORDS.get(word, word) for word in tokens(text))
    if field in ("owner", "assessed_party", "buyer", "purchaser", "person"):
        return " ".join(word for word in tokens(text) if word not in {"mr", "mrs", "ms", "shri", "smt"})
    if field == "pin":
        return re.sub(r"\s+", "", text) if re.fullmatch(r"[\d\s]+", text) else text
    if field == "area":
        metres = area_square_metres(text)
        return str(round(metres, 1)) + " m2" if metres is not None else text
    if field in ("document_date", "registration_date"):
        for fmt in ("%d %b %Y", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(text, fmt).date().isoformat()
            except ValueError:
                continue
        return starter_clean("document_date", text)
    return text

