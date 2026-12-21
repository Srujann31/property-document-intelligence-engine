import json
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent
records = json.loads((ROOT / "data/labels/records.json").read_text())
folder = ROOT / "data/pdfs"
folder.mkdir(parents=True, exist_ok=True)

for record in records:
    source = record["source_id"]
    lines = ["FICTIONAL PROPERTY RECORD", ""]
    for field in ["person", "organization", "date", "address"]:
        if record[field] is not None:
            lines.append(f"{field.title()}: {record[field]}")

    with pymupdf.open() as digital:
        page = digital.new_page()
        page.insert_text((55, 75), "\n".join(lines), fontsize=14)
        digital.save(folder / f"{source}_digital.pdf")

        if source == "S01":
            # Low-resolution grayscale JPEG simulates a compressed scan.
            pixels = page.get_pixmap(dpi=85, colorspace=pymupdf.csGRAY)
            with pymupdf.open() as scan:
                sheet = scan.new_page(width=page.rect.width, height=page.rect.height)
                sheet.insert_image(sheet.rect, stream=pixels.tobytes("jpeg", jpg_quality=35))
                scan.save(folder / f"{source}_scan.pdf")
