# Property Document Intelligence Engine · Interview guide

## Two-minute explanation

I built a local tool that helps an analyst compare property documents and check original evidence. It reads text from digital PDFs with PyMuPDF and uses Tesseract for scanned pages. Each extracted field retains its page, original reading and coordinates, so a reviewer can see what the system read and correct it.

The matching problem is harder than comparing names. Two neighbors can share a street address and someone can appear on several parcels. I use observed features such as plot and survey agreement, fuzzy names, address similarity, postal code, area in square metres, and signals for missing or contradictory evidence. I trained Logistic Regression and Random Forest on fictional records with real OCR noise. I grouped the data by property and street block before pairing, and used validation to choose the model and review thresholds.

The analyst can search the selected check using TF-IDF, MiniLM embeddings or a hybrid of the two. Search returns actual excerpts and source pages. The timeline groups documents only where every pair has a link suggestion. Both OCR errors and ambiguous references can lead to human review. The system is decision support for document relationships, and a score has no legal authority.

## Five-minute walkthrough

| Time | What to show |
|---|---|
| 0:00–0:45 | Open **Try sample documents**, compare them and show that the neighboring assessments share an address while their plot numbers differ. |
| 0:45–1:35 | Open **See why** for the survey and tax record. Follow the plot value to the scanned page, inspect the highlight and save a corrected reading. Show how the features or suggestion change. |
| 1:35–2:20 | Open **Search documents**, try Fern Road, and compare keyword, semantic and hybrid ranks. Open a source result and return to the result list. |
| 2:20–3:35 | Open **How it works → View engine evaluation**. Explain the common test set, both models, threshold policy, the review count, and one test failure. |
| 3:35–4:30 | Open `intelligence/features.py`, `train_engine.py` and `intelligence/search.py`. Trace one pair from source values to a feature row and one query from a vector to a source passage. |
| 4:30–5:00 | Discuss the limits of synthetic labels, English OCR, and the tradeoff between false links and manual review. |

## Implementation map

| Component | What it does |
|---|---|
| FastAPI and SQLite | Receive PDFs, scope them to a saved check, and persist page evidence, corrections, match runs and review decisions. |
| PyMuPDF and Tesseract | Extract embedded words or read a scan while keeping the word geometry needed by the browser. |
| Normalization and feature modules | Standardize written variations, convert area units and compare only sourced data. |
| scikit-learn | Fit Logistic Regression and Random Forest and construct TF-IDF vectors. |
| MiniLM and ONNX Runtime | Compute 384-dimensional sentence vectors locally on CPU. |
| React and TypeScript | Keep upload, comparison, evidence, search and timeline in the existing checklist flow. |

## Interview questions and answers

1. **What problem does the app solve?** It helps people decide which documents to inspect together when property records disagree or have missing text.
2. **What does the label “same property” mean?** In training it means two synthetic PDFs were generated for the same parcel. The system never treats that label or prediction as proof of ownership.
3. **Why use property identity instead of owner identity?** Owners change, and one person can own multiple properties. The constructed hard negatives include shared owners.
4. **What is an encumbrance certificate-style record here?** A fictional registry-style page with parcel and entry remarks. It supports extraction and search testing and carries no official authority.
5. **Why use a synthetic corpus?** It gives reproducible labels and allows leakage audits without releasing private documents. Its limited variation is a major testing constraint.
6. **How is the dataset generated?** `generate_engine_data.py` assigns street blocks to folds, then renders four record types per fictional property in multiple layouts.
7. **What is a hard negative?** Two documents that refer to different nearby plots even though text such as the street, PIN or recorded owner agrees.
8. **Why split before pairing?** Otherwise a property can appear in both train and test through different pairs or scan versions, making the test easier than real use.
9. **What is the role of validation?** It chooses the estimator and the lower and upper review thresholds. Its labels never fit the model coefficients or trees.
10. **What is the role of the test set?** It measures a frozen estimator and decision policy against previously unused property groups.
11. **What is leakage in this pipeline?** A feature that contains the answer indirectly, such as a synthetic property key, or a parcel split across folds. The pair feature function receives only extracted field values.
12. **How do you audit leakage?** The audit checks property, street block, file and source membership, pair uniqueness, and whether the held-out layout appears outside the test split.
13. **How are digital PDFs read?** PyMuPDF extracts text and bounding boxes from the embedded PDF text layer.
14. **When is OCR used?** Pages without usable embedded text use Tesseract through PyMuPDF. A mixed PDF can contain both kinds of pages.
15. **Which OCR confidence values are available?** The bundled PyMuPDF OCR path returns positions and text but no calibrated word confidence. The API records unavailable as null. The matcher score measures a different task.
16. **How are OCR errors tested?** The generator actually rasterizes pages with varying JPEG compression, skew and blur. The benchmark compares OCR output to printed field values.
17. **How does a source highlight work?** The extractor retains word rectangles with the document ID and page. The viewer scales the rectangle using the source page dimensions and rotation.
18. **Why keep original and normalized values?** The original is what someone can inspect. The normalized version lets the matcher treat punctuation and abbreviations consistently.
19. **Why separate plot and survey numbers?** A common survey can contain several plots. Sharing a survey is therefore weaker than agreeing on the plot and supporting fields.
20. **How is a correction stored?** It is appended to a correction history. A requested new comparison run uses the corrected value and retains the prior result for review.
21. **What does feature engineering mean here?** It turns two sets of recorded fields into comparable numbers that an estimator can learn from, such as area difference and survey agreement.
22. **How does exact name matching work?** It compares normalized recorded names, preferring an explicit owner and falling back to a named assessed party. Missing names give no agreement. The evidence retains the printed role.
23. **How does fuzzy name matching work?** It uses character-sequence similarity and explicitly recognizes matching last names plus compatible initials across the other name tokens.
24. **How are addresses compared?** The feature vector includes normalized character-sequence similarity and cosine similarity between MiniLM address embeddings.
25. **What is the area feature?** Parse recognized units, convert both areas to square metres, and divide their absolute difference by the larger area. An unparseable value gets a missing indicator.
26. **What is a contradiction feature?** Both identifiers exist and differ. That is different from an absent identifier and is especially important when other fields agree.
27. **Why keep missing-value indicators?** A zero similarity can mean a disagreement or no comparison at all. A missing flag lets the model distinguish those situations.
28. **How does Logistic Regression work?** It weights each feature, sums them with an intercept, and applies a sigmoid. Increasing plot agreement can raise the score by a learned amount.
29. **How does Random Forest work?** It fits many decision trees on randomized data and feature choices. Their class probabilities are averaged, allowing cases such as “same survey but conflicting plot” to be scored differently from simple agreement.
30. **Why fit both models?** The simpler model is a strong baseline. We choose using held-out validation behavior rather than model complexity.
31. **What comparison baselines are included?** The training majority, an exact identifier rule, the existing candidate gate treated as a classifier, the older exact-ID baseline, and the previous logistic model.
32. **What does a threshold do?** It maps a numeric model score into an action. Scores in the review band and cases with certain sparse or contradictory signals are deferred to an analyst.
33. **Why penalize false links more heavily?** A false link can associate two parcels and confuse review. The validation cost counts false links eight times, missed links three times and referrals once.
34. **What is accuracy?** Correct decisions divided by all measured pairs. It can look good when most pairs are negatives, which is why the report includes precision and recall.
35. **What is precision?** Of predicted links, the fraction really linking the same synthetic property.
36. **What is recall?** Of ground-truth same-property pairs, the fraction the model links.
37. **What is F1?** The harmonic mean of precision and recall. It penalizes a model that does well on one but poorly on the other.
38. **How do you read the confusion matrix?** With classes ordered negative then positive, the rows are actual class and columns are predicted class. It lists true negatives, false positives, false negatives and true positives.
39. **What is coverage?** The fraction of pairs receiving a link or non-link suggestion. The remainder went to review under the evaluated policy.
40. **Are model scores calibrated probabilities?** The project reports estimator scores and validation thresholds. It does not establish that a score of 0.8 corresponds to an 80% real-world chance.
41. **What does TF-IDF do?** It boosts terms characteristic of a passage and discounts terms shared across many passages. It is effective for IDs like 17/2 and names printed verbatim.
42. **What is cosine similarity?** The normalized dot product between vectors. On unit vectors it measures how closely their directions align.
43. **How do sentence embeddings work here?** A pinned MiniLM model produces contextual token vectors. The app averages the unpadded tokens and normalizes the resulting 384-dimensional vector.
44. **How does hybrid search combine results?** Reciprocal-rank fusion rewards a passage for high positions in either keyword or semantic rankings. It does not assume the raw score scales match.
45. **What do Recall@K and MRR measure?** Recall@K is the fraction of all relevant pages recovered in the first K results. MRR averages the inverse position of the first relevant page, with a missed query contributing zero.
46. **Why might keyword search beat semantic search on Recall@5?** Parcel identifiers are precise strings. A general-language embedding can rank similarly worded, unrelated passages ahead of another exact occurrence.
47. **How does grouping avoid overclaiming?** A group requires a positive suggestion for every internal pair. A link from A to B and B to C alone is insufficient.
48. **How is user data isolated?** Search and comparisons take a case ID, load only the PDFs in that case, and keep uploaded content in the local database.
49. **Where does the engine still make mistakes?** Neighboring parcels with similar identifiers and missing plot numbers can look alike, and OCR can damage the exact signal. The measured report includes false positives and false negatives with source references.
50. **What would you improve first for deployment?** Gather representative consented records, validate extraction and calibration by jurisdiction and language, and re-estimate the review policy on real review outcomes.

## Reproducible references

[Dataset and split documentation](DATASET.md) · [Measured report](reports/ENGINE_RESULTS.md) · [Machine-readable results](reports/engine-evaluation.json)

