# Property Document Intelligence Engine · measured results

These results came from the fictional benchmark in [DATASET.md](../DATASET.md). The selected model and both trained artifacts are under `models/engine/`. [Machine-readable report](engine-evaluation.json)

## Matching

Both estimators trained on the same **624 training pairs** using values from the live extraction path. Validation scored 234 pairs from completely separate street blocks. For the review policy, a false link costs 8, a missed link costs 3 and a deferred pair costs 1. Both models had zero decided false links on validation. Random Forest had one decided missed link and Logistic Regression had two. Random Forest won on **validation cost 51 versus 54**, even though Logistic Regression had higher validation binary F1 (0.923 versus 0.895). The selected lower and upper thresholds are **0.45 and 0.75**.

The table measures the same **312 test pairs** from 48 PDFs and 12 properties. There are 72 positive, 240 negative and 192 nearby negative pairs. Binary outcomes use 0.50 for scored models. Exact rules count non-links and missing required evidence as negative for this binary comparison.

| Method | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | .769 | .000 | .000 | .000 | 240 | 0 | 72 | 0 |
| Exact ID or exact plot plus survey | .897 | .885 | .639 | .742 | 234 | 6 | 26 | 46 |
| Existing candidate gate as a classifier | .353 | .263 | 1.000 | .416 | 38 | 202 | 0 | 72 |
| Existing exact-ID baseline | .875 | .867 | .542 | .667 | 234 | 6 | 33 | 39 |
| Previous logistic model | .920 | .927 | .708 | .803 | 236 | 4 | 21 | 51 |
| Logistic Regression | .920 | .841 | .806 | .823 | 229 | 11 | 14 | 58 |
| **Random Forest** | **.958** | .873 | **.958** | **.914** | 230 | 10 | 3 | 69 |

The candidate gate was designed to pick *pairs worth comparing*. Scoring every candidate as positive measures precisely why that gate needs a classifier. The old logistic model trades recall for precision on this corpus.

With the deployed review policy, Random Forest made 50 correct links, zero false links, 196 correct rejections, three missed links, and 63 referrals (19 true matches and 44 non-matches). Coverage was **249/312, or 79.8%**. The original binary 10 false positives and the zero false links among reviewed-policy decisions are different operating points. Neither measures real-world risk.

Model-only latency is recorded as ms per pair in a warmed, in-memory batch. The report separately measures warm feature construction with cached MiniLM address vectors. It excludes OCR, model initialization, SQLite and browser rendering.

## Search

Rankings use the same extracted passages from the **60 held-out pages** and 18 labelled queries. Recall numbers are macro averages over query relevance sets. MRR is the mean inverse rank of the first relevant page over the full returned ranking. Each result page can count once. The keyword scorer returns only pages with a positive term match. MiniLM and hybrid can return lower-ranked pages with weak relevance.

| Retrieval | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| Keyword cosine | .144 | **.592** | **.843** | .914 |
| MiniLM sentence cosine | .113 | .392 | .595 | .836 |
| Hybrid reciprocal-rank fusion | **.160** | .514 | .745 | **.972** |

Keyword did best for broader top-five and top-ten coverage on this test. Hybrid produced the highest first-relevant rank metric. The UI offers all three methods. The JSON records initial index build time and warm per-query time. The hybrid rank constant and equal weights were set before testing.

## Extraction and error analysis

The corpus contained 135 embedded pages and 90 OCR pages, including mixed-document jackets. Field evaluation compares exact normalized values as multisets on the correct page and logs raw exact counts separately. This is field-level evaluation. The dataset has no full-transcription gold for page-wide word-error rate.

| OCR test field | Correct / gold | F1 |
|---|---:|---:|
| Recorded owner | 18 / 20 | .900 |
| Assessed party | 1 / 1 | 1.000 |
| Property address | 24 / 24 | 1.000 |
| Survey number | 19 / 19 | 1.000 |
| Plot number | 16 / 18 | .889 |
| PIN | 22 / 23 | .957 |
| Property area | 20 / 20 | 1.000 |
| Registration date | 22 / 23 | .978 |
| Document type | 24 / 24 | 1.000 |

- **Binary false link.** [Tax assessment p. 1](../data/engine/03581d31a551a2.pdf#page=1) and [certificate p. 2](../data/engine/afa6bb254a8e9d.pdf#page=2) share address, survey and PIN, and have no comparable plot or property ID. The score was .729. The deployment policy referred it to review.
- **Missed link.** [Survey p. 1](../data/engine/b1b6b7ad03dba9.pdf#page=1) and [certificate p. 2](../data/engine/b9868e4ba1cf60.pdf#page=2) refer to the same underlying fictional parcel, but the printed property IDs disagree and plot and survey values are unavailable on at least one side. Similar addresses and areas did not lift the score above .144. The deployment policy suggested different properties.
- **OCR value error.** The plot printed as 43/7 was read as 407. [Original scan p. 1](../data/engine/136a0f75a6fb73.pdf#page=1)
- **Semantic retrieval miss.** For survey number 19/2, MiniLM ranked the first relevant page eighth. Exact numeric references remain a strong use case for keyword matching.

The benchmark is synthetic and modest. It has templated English layouts, correlated nearby pairs, and one deliberately held-out type layout. The name feature can use a named assessed party when a recorded owner is unavailable, while evidence and evaluation keep the roles separate. The assessed-party OCR denominator is only one observation. Most extraction depends on labelled or wrapped field values. Free prose, handwriting and other languages need separate testing. PyMuPDF’s Tesseract interface used here does not surface word confidence, so it is recorded as unavailable. The MiniLM encoder is pretrained. The earlier optional LayoutLMv3 project remains awaiting fine-tuning, with no claimed held-out LayoutLMv3 metrics.

