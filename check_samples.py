import json
from pathlib import Path
import pymupdf

root = Path(__file__).resolve().parent
records = json.loads((root / "data/labels/records.json").read_text())
for record in records:
    source = record["source_id"]
    variants = ["digital", "scan"] if source == "S01" else ["digital"]
    for variant in variants:
        path = root / "data/pdfs" / f"{source}_{variant}.pdf"
        with pymupdf.open(path) as doc:
            assert len(doc) == 1, path
            page = doc[0]
            lines = page.get_text().splitlines()
            if variant == "scan":
                assert not lines and page.get_images(), path
                status = "image only"
            else:
                for key in ["person", "organization", "date", "address"]:
                    prefix = key.title() + ": "
                    actual = [line[len(prefix):] for line in lines if line.startswith(prefix)]
                    expected = [] if record[key] is None else [record[key]]
                    assert actual == expected, (path, key, actual, expected)
                status = "embedded text"
            print(f"{path.stem} | page 1 | {status}")
