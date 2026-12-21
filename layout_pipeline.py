"""Prepare BIO examples, audit labels, and optionally fine-tune LayoutLMv3."""
import argparse
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from evaluate import REPORTS, assert_isolation, write_json
from generate_corpus import FOLDER, LABELS
from intelligence.extraction import FIELDS, ROOT, observation

TAGS = ["O"] + [f"{prefix}-{field}" for field in FIELDS for prefix in ("B", "I")]
TAG_IDS = {tag: index for index, tag in enumerate(TAGS)}
BASE = "microsoft/layoutlmv3-base"


def center_in(word, span):
    x0, y0, x1, y1 = word["bbox"]
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    return span[0] <= center[0] <= span[2] and span[1] <= center[1] <= span[3]


def aligned_labels(words, spans):
    labels = ["O"] * len(words)
    matches = []
    for span in spans:
        indices = [i for i, word in enumerate(words) if any(center_in(word, box) for box in span["boxes"])]
        if any(labels[i] != "O" for i in indices):
            raise ValueError("Annotation boxes overlap.")
        for position, index in enumerate(indices):
            labels[index] = ("I-" if position else "B-") + span["field"]
        matches.append(indices)
    return labels, matches


def corpus_inputs():
    records = json.loads(LABELS.read_text(encoding="utf-8"))["records"]
    assert_isolation(records)
    cache = ROOT / ".local/rules-pages.json"
    if not cache.exists():
        raise SystemExit("Run python evaluate.py first to cache the shared PDF words.")
    return records, json.loads(cache.read_text(encoding="utf-8"))


def items_for(records, pages):
    for record in records:
        for reference, page in zip(record["pages"], pages[record["source_id"]], strict=True):
            yield record, reference, page


def page_image(record, page, dpi=120):
    with pymupdf.open(FOLDER / record["file"]) as pdf:
        png = pdf[page["page"] - 1].get_pixmap(dpi=dpi, alpha=False).tobytes("png")
    return Image.open(io.BytesIO(png)).convert("RGB")


def audit(records, pages):
    counts = defaultdict(Counter)
    properties = defaultdict(set)
    issues = []
    checked = []
    for row, gold, page in items_for(records, pages):
        labels, matches = aligned_labels(page["words"], gold["fields"])
        group = (row["split"], row["layout"], page["method"])
        if gold["fields"] and group not in [item[0] for item in checked]:
            checked.append((group, row, gold, page, labels))
        for span, indices in zip(gold["fields"], matches, strict=True):
            key = (row["split"], span["field"], row["layout"])
            counts[key]["spans"] += 1
            properties[key].add(row["property"])
            counts[key]["aligned"] += bool(indices)
            reading = " ".join(page["words"][i]["text"] for i in indices)
            if reading != span["value"]:
                counts[key]["reading_differs"] += 1
                issues.append({"page": f"data/corpus/{row['file']}#page={page['page']}",
                               "field": span["field"], "printed": span["value"], "aligned_text": reading})
    rows = [{"split": key[0], "field": key[1], "layout": key[2], **value,
             "independent_properties": len(properties[key]), "property_ids": sorted(properties[key])}
            for key, value in sorted(counts.items())]
    split_fields = []
    for split in ("train", "validation", "test"):
        for field in FIELDS:
            matching = [key for key in counts if key[:2] == (split, field)]
            union = set().union(*(properties[key] for key in matching))
            split_fields.append({"split": split, "field": field, "properties": len(union),
                                 "spans": sum(counts[key]["spans"] for key in matching)})
    write_json(REPORTS / "label-audit.json", {"by_split_field_layout": rows, "by_split_field": split_fields,
                                           "alignment_differences": issues, "provenance": "Generator spans with geometric alignment; sample overlays for visual review."})
    width, cell_height = 410, 325
    canvas = Image.new("RGB", (width * 3, cell_height * ((len(checked) + 2) // 3)), "white")
    for index, (group, row, gold, page, labels) in enumerate(checked):
        image = page_image(row, page)
        overlay = ImageDraw.Draw(image)
        sx, sy = image.width / page["width"], image.height / page["height"]
        for item in gold["fields"]:
            for x0, y0, x1, y1 in item["boxes"]:
                overlay.rectangle((x0 * sx, y0 * sy, x1 * sx, y1 * sy), outline="#ab6100", width=2)
        for word, label in zip(page["words"], labels, strict=True):
            if label != "O":
                x0, y0, x1, y1 = word["bbox"]
                overlay.rectangle((x0 * sx, y0 * sy, x1 * sx, y1 * sy), outline="#277046", width=2)
        image.thumbnail((width - 8, cell_height - 35))
        x, y = index % 3 * width, index // 3 * cell_height
        canvas.paste(image, (x + (width - image.width) // 2, y + 25))
        ImageDraw.Draw(canvas).text((x + 5, y + 5), f"{' / '.join(group)}  {row['file']} p{page['page']}", fill="#26392d")
    canvas.save(REPORTS / "annotation-alignment.png")
    print(f"Audit: {sum(r['spans'] for r in rows)} spans; {sum(r['aligned'] for r in rows)} aligned; "
          f"{len(issues)} raw differences; {len(checked)} visual samples")
    for row in split_fields:
        print(f"{row['split']:10} {row['field']:18} {row['properties']:2} properties / {row['spans']:2} spans")


def normalized_boxes(page):
    return [[max(0, min(1000, round(coordinate * 1000 / (page["width"] if i % 2 == 0 else page["height"]))))
             for i, coordinate in enumerate(word["bbox"])] for word in page["words"]]


def processor_from(source):
    from transformers import LayoutLMv3ImageProcessor, LayoutLMv3Processor, LayoutLMv3TokenizerFast
    tokenizer = LayoutLMv3TokenizerFast.from_pretrained(source)
    image = LayoutLMv3ImageProcessor.from_pretrained(source, apply_ocr=False)
    return LayoutLMv3Processor(image, tokenizer)


def encode(processor, row, page, tags=None):
    words = [w["text"] for w in page["words"]]
    extra = {"word_labels": [TAG_IDS[tag] for tag in tags]} if tags is not None else {}
    output = processor(page_image(row, page), words, boxes=normalized_boxes(page),
                       max_length=512, truncation=True, padding="max_length", return_tensors="pt", **extra)
    represented = {i for i in output.word_ids() if i is not None}
    if len(represented) != len(words):
        raise ValueError(f"Tokenizer dropped words on {row['file']} page {page['page']}.")
    return output


def decode(page, tags):
    findings = []
    indices = []
    field = None
    words = page["words"]

    def finish():
        if indices:
            value = " ".join(words[i]["text"] for i in indices)
            result = observation(field, "LayoutLMv3", value, value, indices.copy(), words)
            result.update({"id": f"{page['document_id']}:{page['page']}:layout:{len(findings)}",
                           "document_id": page["document_id"], "page": page["page"],
                           "method": page["method"], "extractor": "LayoutLMv3"})
            findings.append(result)

    for idx, tag in enumerate(tags + ["O"]):
        prefix, _, next_field = tag.partition("-")
        if prefix != "I" or field != next_field:
            finish()
            indices.clear()
            field = next_field
        if prefix in ("B", "I"):
            indices.append(idx)
    return findings


def predict_pages(checkpoint, records, pages):
    import torch
    from transformers import LayoutLMv3ForTokenClassification
    processor = processor_from(checkpoint)
    model = LayoutLMv3ForTokenClassification.from_pretrained(checkpoint).eval()
    prediction = defaultdict(list)
    with torch.inference_mode():
        for row, _, page in items_for(records, pages):
            inputs = encode(processor, row, page)
            ids = model(**inputs).logits.argmax(-1)[0].tolist()
            first = {}
            for word, label in zip(inputs.word_ids(), ids, strict=True):
                if word is not None:
                    first.setdefault(word, model.config.id2label[label])
            tags = [first.get(index, "O") for index in range(len(page["words"]))]
            prediction[row["source_id"]].append({**page, "fields": decode(page, tags)})
    return prediction


def smoke(source, records, pages):
    import torch
    from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification
    torch.manual_seed(6825)
    torch.set_num_threads(2)
    processor = processor_from(source)
    model = LayoutLMv3ForTokenClassification(LayoutLMv3Config(
        hidden_size=48, coordinate_size=8, shape_size=8, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=64, num_labels=len(TAGS),
    ))
    passed = []
    for method in ("embedded", "ocr"):
        row, gold, page = next(item for item in items_for(records, pages)
                               if item[0]["split"] == "train" and item[1]["fields"] and item[2]["method"] == method)
        tags, _ = aligned_labels(page["words"], gold["fields"])
        inputs = encode(processor, row, page, tags)
        model.zero_grad()
        output = model(**inputs)
        assert torch.isfinite(output.loss)
        output.loss.backward()
        result = {"source": f"data/corpus/{row['file']}#page={page['page']}", "method": method,
                  "words": len(tags), "bio_value_words": sum(t != "O" for t in tags),
                  "shapes": {key: list(value.shape) for key, value in inputs.items()},
                  "logits": list(output.logits.shape)}
        print(json.dumps(result))
        passed.append(result)
    write_json(REPORTS / "layout-smoke.json", {"tiny_random_model": True, "forward_backward": passed})


def train(args, records, pages):
    import torch
    from transformers import LayoutLMv3ForTokenClassification
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the approved full training command. Use smoke for CPU checks.")
    if args.output.exists():
        raise SystemExit("Choose a new output directory for this training run.")
    torch.manual_seed(6825)
    processor = processor_from(args.pretrained)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.pretrained, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id=TAG_IDS,
    ).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    inputs = {}
    for split in ("train", "validation"):
        subset = [row for row in records if row["split"] == split]
        inputs[split] = [encode(processor, row, page, aligned_labels(page["words"], gold["fields"])[0])
                         for row, gold, page in items_for(subset, pages)]
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(inputs["train"])).tolist():
            batch = {key: tensor.to("cuda") for key, tensor in inputs["train"][idx].items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach())
        model.eval()
        with torch.inference_mode():
            validation_losses = []
            for batch in inputs["validation"]:
                tensors = {key: tensor.to("cuda") for key, tensor in batch.items()}
                validation_losses.append(float(model(**tensors).loss))
            validation = sum(validation_losses) / len(validation_losses)
        history.append({"epoch": epoch + 1, "train_loss": total / len(inputs["train"]), "validation_loss": validation})
        print(history[-1], flush=True)
        if validation < best:
            best = validation
            model.save_pretrained(args.output)
            processor.save_pretrained(args.output)
        write_json(args.output / "losses.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "smoke", "train"))
    parser.add_argument("--pretrained", default=BASE)
    parser.add_argument("--output", type=Path, default=ROOT / ".local/layoutlmv3")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--approved", action="store_true", help="Use only after explicit approval for the full GPU run.")
    args = parser.parse_args()
    if args.command == "train" and not args.approved:
        parser.error("Full GPU fine-tuning requires explicit approval.")
    records, pages = corpus_inputs()
    if args.command == "audit":
        audit(records, pages)
    elif args.command == "smoke":
        smoke(args.pretrained, records, pages)
    else:
        train(args, records, pages)

