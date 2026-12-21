"""Generate fictional records and a separate answer key. Run from the project root."""
import argparse
import io
import json
import random
import string

import pymupdf
from PIL import Image, ImageFilter

from intelligence.extraction import ROOT

SEED = 6825
FOLDER = ROOT / "data/corpus"
LABELS = ROOT / "data/labels/corpus.json"
LAYOUTS = ("registry", "assessment", "annexure", "unseen register")
SIZE = (530, 670)
INK = (0.13, 0.17, 0.15)
GREEN = (0.15, 0.32, 0.25)
MUTED = (0.33, 0.38, 0.35)
HAIRLINE = (0.76, 0.79, 0.76)
KINDS = ("Transfer deed", "Tax assessment", "Survey annexure")
PARTIES = ("Arun Sen", "Nila Rao", "Dev Malik", "Isha Das", "Ravi Shah", "Mina Bose")
VARIANTS = {
    "buyer": ("Buyer", "Buyer", "Buyer", "Buyer"),
    "purchaser": ("Purchaser",) * 4,
    "owner": ("Recorded owner", "Owner", "Recorded owner", "Owner"),
    "person": ("Person",) * 4,
    "property_id": ("Property ID", "Parcel reference", "Property ID", "Parcel reference"),
    "plot": ("Plot number", "Survey no.", "Survey number", "Plot no."),
    "property_address": ("Property address", "Site address", "Parcel location", "Property address"),
    "party_address": ("Residential address", "Party address", "Residential address", "Party address"),
    "pin": ("PIN", "PIN code", "Postal PIN", "PIN"),
    "document_date": ("Document date", "Recorded on", "Date", "Recorded on"),
}


def put(page, x, y, text, size=12, font="helv", color=INK):
    page.insert_text((x, y), text, fontsize=size, fontname=font, color=color)


def line(page, x1, y, x2):
    page.draw_line((x1, y), (x2, y), color=HAIRLINE, width=0.8)


def draw_sheet(page, name, layout, fields, serial, small_plot=14, placeholder=False):
    annotations = []
    left = 45 if layout in (0, 2) else 58
    end = SIZE[0] - left
    top = 124 if layout != 3 else 139
    put(page, left, 49, "NILA DISTRICT  /  RECORDS OFFICE", 10, "hebo", GREEN)
    put(page, end - 128, 49, f"REF. {serial}  |  SYNTHETIC", 8, "cour", MUTED)
    line(page, left, 65, end)
    put(page, left, 100, name, 27, "tibo")
    sections = [
        ("RECORD PARTICULARS", ("document_date", "property_id", "plot", "property_address", "pin")),
        ("PARTIES NAMED IN THE RECORD", ("buyer", "purchaser", "owner", "person", "party_address")),
    ]
    if layout in (1, 3):
        sections.reverse()
    y = top
    for title, keys in sections:
        if not any(key in fields for key in keys):
            continue
        put(page, left, y, title, 10, "hebo", GREEN)
        y += 9
        line(page, left, y, end)
        y += 22
        for key in keys:
            if key not in fields:
                continue
            label = VARIANTS[key][layout] + ": "
            value = fields[key]
            size = small_plot if key == "plot" else 14
            parts = [value]
            if key == "property_address" and layout in (2, 3) and ", " in value:
                first, second = value.split(", ", 1)
                parts = [first + ",", second]
            boxes = []
            for index, part in enumerate(parts):
                prefix = label if index == 0 else ""
                x = left + pymupdf.get_text_length(label, fontname="helv", fontsize=size) if index else left
                put(page, x, y, prefix + part, size)
                start = x + pymupdf.get_text_length(prefix, fontname="helv", fontsize=size)
                width = pymupdf.get_text_length(part, fontname="helv", fontsize=size)
                boxes.append([start, y - size, start + width, y + size * .28])
                y += 18 if len(parts) > 1 else 22
            annotations.append({"field": key, "value": value, "boxes": boxes})
        y += 17
    footer = max(477, y + 10)
    put(page, left, footer, "RECORD NOTE", 10, "hebo", GREEN)
    line(page, left, footer + 10, end)
    put(page, left, footer + 32, "This sheet records the entries received by the office.", 12, "tiro")
    put(page, left, footer + 51, "Review this entry with the accompanying records.", 12, "tiro")
    if placeholder:
        put(page, left, footer + 72, "Person: [awaiting entry]", 12)
    line(page, left, 615, end)
    put(page, left, 636, "FICTIONAL RECORD FOR ANALYST TRAINING", 9, "cour", MUTED)
    return annotations


def scan_image(page, dpi, quality, blur, skew, damaged_box=None, damage=0):
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    if damaged_box:
        x0, y0, x1, y1 = [round(v * dpi / 72) for v in damaged_box]
        area = (x0, y0, x1 + 1, y1 + 1)
        crop = image.crop(area)
        reduced = crop.resize((max(2, round(crop.width * damage)),
                               max(2, round(crop.height * damage))), Image.Resampling.BILINEAR)
        image.paste(reduced.resize(crop.size, Image.Resampling.BILINEAR), area)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    if skew:
        image = image.rotate(skew, resample=Image.Resampling.BICUBIC, fillcolor=255)
    dest = io.BytesIO()
    image.save(dest, format="JPEG", quality=quality)
    return dest.getvalue()


def render(path, title, layout, fields, serial, route, noise=(102, 42, .27, .35), damage=0, placeholder=False):
    gold = []
    with pymupdf.open() as original, pymupdf.open() as result:
        if route == "mixed":
            cover = result.new_page(width=SIZE[0], height=SIZE[1])
            put(cover, 45, 68, "NILA DISTRICT  /  RECORDS OFFICE", 10, "hebo", GREEN)
            put(cover, 45, 117, "Annexure cover sheet", 26, "tibo")
            put(cover, 45, 155, "The surveyed parcel particulars appear on the next page.")
            put(cover, 45, 180, "Fictional record for analyst training.", 11)
            gold.append({"page": 1, "route": "embedded", "fields": []})
        sheet = original.new_page(width=SIZE[0], height=SIZE[1])
        spans = draw_sheet(sheet, title, layout, fields, serial, placeholder=placeholder)
        if route == "digital":
            result.insert_pdf(original)
        else:
            damaged = next((f["boxes"][0] for f in spans if f["field"] == "plot"), None) if damage else None
            scan = result.new_page(width=SIZE[0], height=SIZE[1])
            scan.insert_image(scan.rect, stream=scan_image(sheet, *noise, damaged, damage))
        gold.append({"page": len(result), "route": "embedded" if route == "digital" else "ocr",
                     "fields": spans})
        result.save(path, no_new_id=True, deflate=True)
    return gold


def generate():
    FOLDER.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    block_order = list(range(12))
    rng.shuffle(block_order)
    blocks = {block: "train" if n < 7 else "validation" if n < 9 else "test"
              for n, block in enumerate(block_order)}
    records = []
    street_names = ("Fern", "Willow", "Ochre", "Sable", "Linden", "Cedar",
                    "Aster", "Birch", "Maple", "Alder", "Iris", "Hazel")
    for block, split in sorted(blocks.items()):
        for lot, suffix in enumerate((2, 7, 12, 17)):
            plot = f"{20 + block}/{suffix}"
            property_id = f"NL-{plot}"
            street = street_names[block]
            for kind, title in enumerate(KINDS):
                serial = "".join(rng.choices(string.ascii_uppercase + string.digits, k=10))
                filename = f"{serial}.pdf"
                layout = (lot + kind + block) % 3
                if split == "test" and kind == 2 and lot % 2 == 0:
                    layout = 3
                route = ("digital", "scan", "mixed")[(kind + block + lot) % 3]
                role = ("purchaser" if lot % 3 == 0 else "buyer", "owner", "person")[kind]
                fields = {
                    role: PARTIES[(block + kind) % len(PARTIES)],
                    "party_address": f"{19 + kind} Lotus Street, Nila Town",
                    "document_date": f"{kind + 11} {('March', 'August', 'November')[kind]} {2022 + kind}",
                    "pin": f"618{block + 30:03d}",
                    "property_address": f"{4 + lot // 2} {street} {'Rd' if kind == 1 else 'Road'}, Nila Town",
                    "plot": plot.replace("/", " / ") if kind == 1 else plot,
                    "property_id": property_id.lower().replace("-", " ") if kind == 1 else property_id,
                }
                if (kind == 2 and lot % 3 != 0) or (kind == 1 and (block + lot) % 6 == 0):
                    fields.pop("property_id")
                if kind == 2 and (block + lot) % 5 == 0:
                    fields.pop("plot")
                if kind == 1 and (block + lot) % 7 == 0:
                    fields[role] = PARTIES[(block + 2) % len(PARTIES)]
                noise = (84 if block % 4 == 0 else 108, 32 if lot % 2 else 48, .35, -.6 if lot % 2 else .4)
                pages = render(FOLDER / filename, title, layout, fields, serial, route, noise)
                records.append({"source_id": serial, "file": filename, "split": split,
                                "property": f"synthetic-{block}-{lot}", "block": block,
                                "type": title, "layout": LAYOUTS[layout], "pages": pages})
    LABELS.write_text(json.dumps({"seed": SEED, "synthetic": True, "records": records}, indent=2),
                      encoding="utf-8")
    return len(records)


def generate_stress():
    """A separate low-quality transfer set. It never participates in fitting or thresholds."""
    rng = random.Random(SEED + 1)
    records = []
    for block, street in enumerate(("Azalea", "Briar", "Juniper"), start=100):
        for lot, suffix in enumerate((2, 7, 12, 17)):
            plot = f"{block - 68}/{suffix}"
            for kind, title in enumerate(KINDS):
                serial = "".join(rng.choices(string.ascii_uppercase + string.digits, k=10))
                filename = f"{serial}.pdf"
                fields = {"plot": plot, "property_address": f"{4 + lot // 2} {street} Road, Tara Town",
                          "pin": f"627{block:03d}", "document_date": f"{kind + 10} March {2023 + kind}",
                          ("buyer", "owner", "person")[kind]: PARTIES[(lot + kind) % len(PARTIES)]}
                if kind == 0 or kind == 1 and lot % 2 == 0:
                    fields["property_id"] = f"TL-{plot}"
                route = ("digital", "scan", "mixed")[kind]
                noise = (72 + lot * 3, 28, .47, (lot - 1.5) * .7)
                pages = render(FOLDER / filename, title, 3, fields, serial, route, noise,
                               (.42, .34, .32, .37)[lot] if kind else 0, placeholder=kind == 0)
                records.append({"source_id": serial, "file": filename, "split": "test",
                                "property": f"stress-{block}-{lot}", "block": block,
                                "layout": "unseen register", "type": title, "pages": pages})
    (LABELS.parent / "stress.json").write_text(json.dumps({"seed": SEED + 1, "synthetic": True,
                                                          "records": records}, indent=2), encoding="utf-8")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(f"Generated {generate()} independent source documents in {FOLDER.relative_to(ROOT)}")
    print(f"Generated {generate_stress()} independent stress holdout documents")

