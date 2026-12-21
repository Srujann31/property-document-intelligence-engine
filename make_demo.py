"""Reproduce the frozen case or search scans for an observed plot-number error."""
import argparse
import json
import re
import tempfile
from pathlib import Path

from generate_corpus import render
from intelligence.extraction import ROOT, clean, read_pdf

DEMO = ROOT / "data/demo"
SPECS = [
    ("deed.pdf", "Transfer deed", 0, "digital", "12 March 2023",
     {"buyer": "Mira Dev", "party_address": "8 Lotus Lane, Nila Town", "property_id": "NL-17/2"}),
    ("tax.pdf", "Tax assessment", 1, "digital", "18 June 2024",
     {"owner": "Nila Rao", "party_address": "27 Alder Street, Nila Town", "property_id": "NL 17/2"}),
    ("survey.pdf", "Survey annexure", 2, "mixed", "14 March 2025",
     {"person": "Mira Dev", "party_address": "8 Lotus Lane, Nila Town"}),
    ("neighbor.pdf", "Neighboring tax assessment", 0, "digital", "20 March 2025",
     {"owner": "Mira Dev", "property_id": "NL-17/7", "plot": "17/7"}),
    ("index.pdf", "Undated parcel index", 3, "digital", None, {"plot": "17/7"}),
]


def fields(date, extra):
    values = {"plot": "17/2", "property_address": "12 Fern Road, Nila Town", "pin": "618042", **extra}
    if date:
        values["document_date"] = date
    return values


def find_scan():
    args = SPECS[2]
    source = fields(args[4], args[5])
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "candidate.pdf"
        for dpi, quality, blur in [(92, 39, .23), (77, 36, .42), (110, 42, .25), (67, 35, .45)]:
            for damage in (0, .70, .55, .48, .41, .37, .32, .27, .24):
                noise = (dpi, quality, blur, 0)
                render(file, args[1], args[2], source, "NX3", args[3], noise, damage)
                page = read_pdf(file, "candidate")[1]
                got = {field["field"]: field["original"] for field in page["fields"]}
                raw = got.get("plot", "")
                print(f"{noise} damage={damage} plot={raw!r} fields={len(got)}", flush=True)
                digits = re.sub(r"\D", "", raw)
                if (digits and digits != re.sub(r"\D", "", source["plot"]) and
                        clean("property_address", got.get("property_address", "")) ==
                        clean("property_address", source["property_address"]) and got.get("pin") == source["pin"]):
                    results.append((noise, damage, raw))
                    if raw == "17/7":
                        return results[-1]
    if not results:
        raise RuntimeError("No recorded plot error preserved the address and PIN.")
    return results[0]


def build(search=False):
    if search:
        noise, damage, observed = find_scan()
        config = {"noise": noise, "damage": damage, "expected_observed": observed}
        (DEMO / "scan-settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    else:
        config = json.loads((DEMO / "scan-settings.json").read_text(encoding="utf-8"))
    rows = []
    for index, (filename, title, layout, route, date, extra) in enumerate(SPECS):
        fixture = DEMO / filename
        gold = render(fixture, title, layout, fields(date, extra), f"NX{index + 1}", route,
                      config["noise"], config["damage"] if route == "mixed" else 0)
        rows.append({"file": filename, "title": title, "featured": filename == "survey.pdf",
                     "comparison": filename == "tax.pdf"})
        if route == "mixed":
            actual = read_pdf(fixture, "survey")[1]
            print("Fixture plot:", [f["original"] for f in actual["fields"] if f["field"] == "plot"])
            print("Source page:", gold[1]["page"])
    (DEMO / "case.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Frozen scan configuration:", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    DEMO.mkdir(parents=True, exist_ok=True)
    build(args.search)

