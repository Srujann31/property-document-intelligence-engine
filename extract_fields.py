"""Read field evidence from PDFs. Run without arguments for the S01 checkpoint."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
LABELS = {
    "buyer": "buyer", "purchaser": "buyer", "owner": "owner",
    "person": "person", "organization": "organization",
    "property id": "property_id", "address": "address",
    "property address": "address", "date": "document_date",
    "document date": "document_date",
}


def clean(field, value):
    if field == "document_date":
        for date_format in ("%d %B %Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(value.strip(), date_format).date().isoformat()
            except ValueError:
                continue
    return " ".join(value.casefold().split())


def read_page(page, document_id):
    method = "embedded"
    textpage = page.get_textpage()
    if not textpage.extractText().strip():
        method = "ocr"
        bundled = ROOT / "data/tessdata"
        folder = os.environ.get("TESSDATA_PREFIX") or (str(bundled) if bundled.exists() else None)
        textpage = page.get_textpage_ocr(language="eng", dpi=300, full=True, tessdata=folder)

    fields = []
    for block in textpage.extractDICT()["blocks"]:
        for line in block.get("lines", []):
            spans = line["spans"]
            observed = "".join(span["text"] for span in spans)
            label, separator, value = observed.partition(":")
            field = LABELS.get(" ".join(label.lower().split()))
            if not (separator and field and value.strip()):
                continue
            fields.append(dict(field=field, label=label, original=value.strip(),
                               cleaned=clean(field, value), source_line=observed,
                               line_bbox=list(line["bbox"])))
    return dict(document_id=document_id, page=page.number + 1, method=method,
                raw_text=textpage.extractText(), fields=fields,
                words=[dict(text=w[4], bbox=list(w[:4])) for w in textpage.extractWORDS()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evidence.json")
    args = parser.parse_args()
    paths = args.pdfs or [ROOT / f"data/pdfs/S01_{kind}.pdf" for kind in ("digital", "scan")]
    if len({path.stem for path in paths}) != len(paths):
        parser.error("Document filenames must have unique stems.")
    pages = []
    for path in paths:
        with pymupdf.open(path) as pdf:
            for page in pdf:
                record = read_page(page, path.stem)
                pages.append(record)
                print(f"{path.stem} | page {record['page']} | {record['method']}")
                for field in record["fields"]:
                    print(f"  {field['field']}: {field['original']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
