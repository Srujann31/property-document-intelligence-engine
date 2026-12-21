# Synthetic property-document benchmark

The engine benchmark contains **180 generated PDFs from 45 fictional properties** in 15 street blocks. It is generated locally from seed `420315`. Every substantive page identifies itself as synthetic. Names are illustrative, and the renderer uses fictional places and omits government seals and signatures. The PDFs convey no claim about any real property or person.

Run `python generate_engine_data.py` from the project root. The script writes PDFs to `data/engine/` and a separate labelled manifest to `data/labels/engine.json`. The manifest stores page-level observed value targets, source-coordinate rectangles, document type and layout, the synthetic property identity, and explicit document-pair labels. It labels the text actually printed, including intentionally contradictory records. A document can print the wrong parcel reference and still belong to the same underlying synthetic property. Opaque filenames are addresses for files and labels and never enter the feature vector.

| Fold | Street blocks | Properties | Documents | Positive pairs | Negatives | Hard negatives |
|---|---:|---:|---:|---:|---:|---:|
| Train | 8 | 24 | 96 | 144 | 480 | 384 |
| Validation | 3 | 9 | 36 | 54 | 180 | 144 |
| Test | 4 | 12 | 48 | 72 | 240 | 192 |

Each property has a sale deed, tax assessment, survey record and encumbrance certificate-style document. The forms vary field order, labels, indentation, and line wrapping. A certificate register layout appears only in the test fold. Some PDFs have selectable text, others are image-only, and mixed PDFs have a digital jacket followed by a scanned substantive page.

The generator includes shared street addresses and survey numbers, neighboring subdivision numbers, the same owner across different properties, changes in recorded party, abbreviated names, alternate area units, address typos, omitted identifiers, and conflicting plotted or recorded IDs. JPEG compression, skew, blur, and localized damage vary across scanned records. These are interventions on the source documents, so OCR runs on real PDF pixels.

The split is assigned by street block before any pair is sampled. Each property and its documents remain in one fold. All within-block combinations are included. A fixed seeded cross-block negative sample adds easy negatives. An audit checks unique files, consistent property labels, split isolation and pair uniqueness. Test data never selects an estimator, threshold, or ranking weight.

The retrieval labels in `data/labels/engine-queries.json` reference the held-out substantive pages. The query set combines names and initials, road names, slash-form survey identifiers, contradiction keywords and document-type paraphrases. Relevance follows the printed reference fields, the synthetic remarks, or the document category. This benchmark tests known synthetic cases. It does not provide production-level estimates for handwritten, multilingual, or unseen jurisdiction-specific documents.

The older starter PDFs, Fern Road sample, and baseline corpus remain separate. They support the original demonstrations and historical evaluation.

