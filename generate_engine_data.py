"""Generate the labelled, fictional evaluation corpus. No input PDF uses a real record."""
import json
import random
from itertools import combinations

import pymupdf

from generate_corpus import SIZE, line, put, scan_image
from intelligence.extraction import ROOT

SEED = 420315
FOLDER = ROOT / "data/engine"
MANIFEST = ROOT / "data/labels/engine.json"
TYPES = ("Sale deed", "Property tax assessment", "Survey record", "Encumbrance certificate")
STREETS = ("Fern", "Cedar", "Ibis", "Saffron", "Banyan", "Pine", "Linden", "Indigo",
           "Fig", "Willow", "Maple", "Aster", "Hazel", "Teak", "Mango")
OWNERS = ("Ravi Kumar", "Anika Rao", "Anil Mehta", "Shalini Nair", "Sia Das", "Dev Roy",
          "Mira Dev", "S. N. Iyer", "Mohan Sen", "Neha Shah", "Leena Bose", "Arun Singh")
TOWNS = ("Nila Town", "Tara Ward", "Asha Borough", "Saral Nagar", "Veda Hills")
LAYOUTS = ("registrar", "assessment roll", "survey sheet", "certificate register")
LABELS = (
    {"owner":"Name of owner", "property_address":"Site address", "survey":"Survey number", "plot":"Plot number",
     "pin":"PIN code", "area":"Property area", "registration_date":"Registration date", "property_id":"Property ID", "document_type":"Document type"},
    {"owner":"Assessed party", "property_address":"Property address", "survey":"Survey ref.", "plot":"Plot no.",
     "pin":"Postal PIN", "area":"Parcel area", "registration_date":"Registered on", "property_id":"Parcel reference", "document_type":"Record type"},
    {"owner":"Recorded owner", "property_address":"Parcel location", "survey":"Cadastral survey", "plot":"Lot number",
     "pin":"PIN", "area":"Extent", "registration_date":"Registration date", "property_id":"Parcel reference", "document_type":"Document type"},
)


def source_fields(block, lot, kind, rng):
    street, town = STREETS[block], TOWNS[block % len(TOWNS)]
    owner = OWNERS[(block * 3 + (lot == 2)) % len(OWNERS)]
    # Neighboring lots can share the base survey, address, PIN and recorded owner.
    survey = f"{17 + block}/{2 if lot != 2 else 7}"
    plot = f"{41 + block}/{(2, 7, 12)[lot]}"
    identifier = f"FP-{73 + block}-{lot + 1}"
    extent = 132 + block * 7 + lot * (3 if block % 3 else 0)
    address = f"{12 + (lot == 2)} {street} Road, {town}"
    note = ("This deed records a transaction and identifies the recorded party.",
            "The entry describes the parcel carried in the current assessment roll.",
            "The plan describes a subdivision within the cadastral survey.",
            "An entry for a registered charge or release appears in the period examined.")[kind]
    data = {
        "document_type": TYPES[kind], "owner": owner, "property_address": address,
        "survey": survey, "plot": plot, "pin": f"628{120 + block:03d}", "property_id": identifier,
        "area": f"{extent} sq m" if kind in (0, 2) else f"{round(extent / .09290304)} sq ft",
        "registration_date": f"{10 + lot + kind} {('March', 'April', 'July', 'November')[kind]} {2020 + kind}",
    }
    if kind == 1:
        data["property_address"] = f"{12 + (lot == 2)}, {street} Rd, {town}"
        data["owner"] = owner.split()[0][0] + ". " + owner.split()[-1]
    if kind == 2 and (block + lot) % 3 == 1:
        data["property_address"] = address.replace("Road", "Rood")
    if kind == 3 and (block + lot) % 4 == 1:
        data["owner"] = OWNERS[(block * 3 + 2) % len(OWNERS)]
        note = "The index names a different recorded party from the accompanying deed. Review the ownership discrepancy."
    if kind in (1, 3) and rng.random() < .45:
        data.pop("property_id")
    if kind in (2, 3) and rng.random() < .35:
        data.pop("plot")
    if kind in (0, 3) and rng.random() < .27:
        data.pop("survey")
    if kind in (1, 3) and rng.random() < .23:
        data.pop("area")
    if kind == 2 and rng.random() < .22:
        data.pop("owner")
    if kind == 3 and (block + lot) % 7 == 0:
        data["property_id"] = f"FP-{73 + block}-{((lot + 1) % 3) + 1}"
        note = "Two property reference numbers are reported for the same entry. Verify the conflicting identifiers."
    if kind == 2 and (block * 3 + lot) % 11 == 2:
        data["plot"] = f"{41 + block}/{(7, 12, 2)[lot]}"
    if (block + 2 * lot + kind) % 11 == 0:
        data.pop("pin")
    if kind == 3 and (block + lot) % 6 == 0:
        data.pop("registration_date")
    return data, note


def render(filename, fields, kind, layout, route, rng, note):
    with pymupdf.open() as original, pymupdf.open() as result:
        pages = []
        if route == "mixed":
            cover = result.new_page(width=SIZE[0], height=SIZE[1])
            put(cover, 50, 63, "FICTIONAL TRAINING DOCUMENT", 12, "hebo")
            put(cover, 50, 113, "File jacket", 30, "tibo")
            put(cover, 50, 152, "The attached page contains the parcel and party particulars.", 13)
            pages.append({"page": 1, "route": "embedded", "fields": []})
        page = original.new_page(width=SIZE[0], height=SIZE[1])
        left = (38, 58, 47, 65)[layout]
        put(page, left, 49, "FICTIONAL RECORD  /  SYNTHETIC BENCHMARK", 10, "hebo")
        line(page, left, 66, 490)
        put(page, left, 107, TYPES[kind], 27, "tibo")
        order = list(fields)
        if layout == 1:
            order = order[2:] + order[:2]
        elif layout == 2:
            order = order[::-1]
        elif layout == 3:
            order = sorted(order, key=lambda key: (key not in {"owner", "registration_date"}, key))
        spans = []
        y = 146
        for index, key in enumerate(order):
            value = fields[key]
            label = LABELS[layout % len(LABELS)][key] + ": "
            x = left + (14 if layout == 3 and index % 2 else 0)
            size = 13 if layout in (0, 2) else 12
            if layout == 1:
                line(page, left, y + 6, 481)
            parts = [value]
            if layout in (2, 3) and key == "property_address" and ", " in value:
                split = value.rsplit(", ", 1)
                parts = [split[0] + ",", split[1]]
            boxes = []
            for segment, part in enumerate(parts):
                prefix = label if not segment else ""
                start = x + pymupdf.get_text_length(label if segment else prefix, fontsize=size)
                put(page, x if not segment else start, y, prefix + part, size)
                width = pymupdf.get_text_length(part, fontsize=size)
                boxes.append([start, y - size, start + width, y + size * .3])
                y += 18 if len(parts) > 1 else 25
            field = "assessed_party" if label == "Assessed party: " else key
            spans.append({"field": field, "value": value, "boxes": boxes})
        line(page, left, 417, 480)
        put(page, left, 443, "REMARKS", 10, "hebo")
        page.insert_textbox(pymupdf.Rect(left, 456, 480, 526), note, fontsize=13, fontname="tiro")
        put(page, left, 590, "SYNTHETIC. NO LEGAL OR GOVERNMENT AUTHORITY.", 10, "hebo")
        if route == "digital":
            result.insert_pdf(original)
        else:
            dpi = rng.choice((78, 91, 108, 127))
            damage = next((span["boxes"][0] for span in spans if span["field"] == "plot"), None)
            if rng.random() > .16:
                damage = None
            jpg = scan_image(page, dpi, rng.randint(29, 65), rng.uniform(.18, .54),
                             rng.uniform(-1.1, 1.1), damage, .48)
            target = result.new_page(width=SIZE[0], height=SIZE[1])
            target.insert_image(target.rect, stream=jpg)
        pages.append({"page": len(result), "route": "embedded" if route == "digital" else "ocr",
                      "fields": spans})
        result.save(filename, no_new_id=True, deflate=True)
    return pages


def split_pairs(records):
    """Use all within-block pairs and a deterministic cross-block negative sample."""
    for name in ("train", "validation", "test"):
        subset = [row for row in records if row["split"] == name]
        hard = [(left, right) for left, right in combinations(subset, 2) if left["block"] == right["block"]]
        easy = [(left, right) for left, right in combinations(subset, 2) if left["block"] != right["block"]]
        random.Random(f"{SEED}-{name}").shuffle(easy)
        yield name, [{"left": a["file"], "right": b["file"],
                      "match": int(a["property"] == b["property"]), "nearby": a["block"] == b["block"]}
                     for a, b in hard + easy[:len(subset)]]


def generate():
    FOLDER.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    blocks = list(range(15))
    rng.shuffle(blocks)
    allocation = {block: "train" if i < 8 else "validation" if i < 11 else "test"
                  for i, block in enumerate(blocks)}
    records = []
    for block in range(15):
        for lot in range(3):
            for kind in range(4):
                filename = f"{rng.getrandbits(56):014x}.pdf"
                layout = (block + lot + kind) % 3
                if allocation[block] == "test" and kind == 3:
                    layout = 3
                route = ("digital", "scan", "mixed", "digital")[(block + lot + kind) % 4]
                data, note = source_fields(block, lot, kind, rng)
                pages = render(FOLDER / filename, data, kind, layout, route, rng, note)
                records.append({"file": filename, "source_id": filename,
                                "property": f"{block}-{lot}", "block": block, "split": allocation[block],
                                "layout": LAYOUTS[layout], "type": TYPES[kind], "remark": note, "pages": pages})
    pairs = dict(split_pairs(records))
    MANIFEST.write_text(json.dumps({"synthetic": True, "seed": SEED, "records": records, "pairs": pairs},
                                   indent=2), encoding="utf-8")
    print(f"Generated {len(records)} PDFs from 45 fictional properties")
    print("Pairs:", {key: len(value) for key, value in pairs.items()})


if __name__ == "__main__":
    generate()

