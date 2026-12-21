# Measured evaluation

## Data and split

Seed 6825 assigned 12 street blocks before constructing pairs. Each block has four independent properties with neighboring plot numbers and a shared street and PIN. Pairs use distinct source records within the same block. No property, source, or block crosses a split. An independent stress set uses seed 6826 and three additional blocks. The development case and original PDFs are outside both benchmarks.

| Set | Properties | Source documents | Pages (embedded / OCR) | Positive pairs | Hard negatives |
|---|---:|---:|---:|---:|---:|
| Train | 28 | 84 | 56 / 56 | 84 | 378 |
| Validation | 8 | 24 | 16 / 16 | 24 | 108 |
| Standard test | 12 | 36 | 24 / 24 | 36 | 162 |
| Stress test | 12 | 36 | 24 / 24 | 36 | 162 |

The main corpus has registry, assessment, and annexure layouts. Six standard test documents use a fourth layout called unseen register. The stress set also uses that held-out layout and adds compression, skew, blur, and localized loss of plot-number detail. A mixed PDF contains a digital cover and a scan of the substantive record, so it contributes two pages and one source document. Property and source IDs are in the [split manifest](split.json) and separate labels. Inference receives the PDF text or image and a stable document ID used only for evidence links.

The reference values and pair classes come from the generator. I visually inspected sampled page overlays and the demonstration pages. The remaining benchmark references were generated and aligned programmatically.

## Field extraction

The rules find printed labels, take the value after the delimiter, and join visibly aligned wrapped address lines. The same PyMuPDF word streams feed the rules and the LayoutLMv3 pipeline. Tesseract 5.5.0 is bundled in the tested MuPDF 1.26.11 build. [OCR source revision](https://github.com/ArtifexSoftware/thirdparty-tesseract/tree/a3a7bfaba8b1b575142f9752dba7540ac204f437)

A true positive is one exact normalized value for a field on the gold page. A wrong value counts as one false positive and one false negative. Repeated occurrences are matched as a multiset and each expected occurrence can count once. A missing field gets no credit when both sides are empty. Exact value agreement uses nonempty page–field slots and requires the entire predicted multiset to equal the reference multiset. Raw string agreement is recorded separately as a count.

The 48-page standard test had P/R/F1 and exact value agreement of **1.000** for each of the ten observed fields. The unseen-register subset of that test has nine pages from six documents. Consult the [JSON report](evaluation.json) for field denominators and raw agreement in both groups. This synthetic standard set is highly regular. The independent stress run shows the measured difference a lower-quality scan can make.

| Stress field | Reference / predicted | Precision | Recall | F1 | Exact value agreement |
|---|---:|---:|---:|---:|---:|
| Buyer, recorded owner, person (each) | 12 / 12 | 1.000 | 1.000 | 1.000 | 1.000 |
| Property ID | 18 / 17 | 1.000 | .944 | .971 | .944 |
| Plot number | 36 / 29 | .414 | .333 | .369 | .333 |
| Property address | 36 / 36 | .944 | .944 | .944 | .944 |
| PIN and date (each) | 36 / 36 | 1.000 | 1.000 | 1.000 | 1.000 |

- The rules missed **32/2** on [P96RRA4HTS, page 1](../data/corpus/P96RRA4HTS.pdf#page=1).
- OCR read **32/2** as **229** on [FGCNGHW3Q8, page 2](../data/corpus/FGCNGHW3Q8.pdf#page=2).
- The first stress pass extracted the literal placeholder **[awaiting entry]** as a person on [G8R8YX9Y7I, page 1](../data/corpus/G8R8YX9Y7I.pdf#page=1) and 11 similar pages. A placeholder guard and a regression test fixed this. The final stress run had zero spurious standalone observations in the report, and the matcher counts stayed the same. Stress person F1 rose from .667 to 1.000 on the rerun.

## Property matching

The exact-ID baseline suggests a link for identical nonempty normalized IDs, suggests different properties for conflicting IDs, and refers missing IDs to review. Logistic regression sees character similarity and exact agreement on the property ID, character similarity on the normalized property address, exact plot and PIN agreement, and four missing indicators. For example, a blank ID on both pages gives zero ID agreement. The property ID often includes the plot number, so those two features share information. The address and PIN can agree for neighbors. Neither a party name nor party address is a feature.

The CPU model fit 462 training pairs using generator reference fields. It selected strict cutoffs of **.15** and **.55** on 132 validation pairs using rules extraction. The search assigned cost 12 to a false merge, 4 to a missed link, and 1 to either review referral. Scores below the lower cutoff suggest different properties. Scores above the upper cutoff suggest a link. The endpoints go to review. The score ranks these synthetic examples and has no external calibration.

Each row below uses 198 pairs, comprising 36 positives and 162 hard negatives. Coverage is links and rejections divided by 198. The generator-reference and rules-output comparisons use identical pairs, weights, and cutoffs within each holdout.

| Holdout and inputs | Method | Correct links | False merges | Missed links | Correct rejections | Review + | Review − | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard, either input | Exact ID | 19 | 0 | 0 | 89 | 17 | 73 | 54.5% |
| Standard, either input | Logistic | 30 | 0 | 6 | 162 | 0 | 0 | 100.0% |
| Stress, generator reference | Exact ID | 6 | 0 | 0 | 39 | 30 | 123 | 22.7% |
| Stress, generator reference | Logistic | 36 | 0 | 0 | 162 | 0 | 0 | 100.0% |
| Stress, rules output | Exact ID | 5 | 0 | 0 | 35 | 31 | 127 | 20.2% |
| Stress, rules output | Logistic | 1 | 0 | 31 | 162 | 4 | 0 | 98.0% |

The logistic model made 11 more correct links and 73 more correct rejections on the standard test, and it rejected six true pairs that the exact-ID baseline would have sent to review. On severe OCR, the baseline made more correct links and retained 31 positives for review. Logistic coverage stayed high because it rejected aggressively. Zero false merges on these sampled negatives is an observed count. On the matched pair [G8R8YX9Y7I p. 1](../data/corpus/G8R8YX9Y7I.pdf#page=1) and [FGCNGHW3Q8 p. 2](../data/corpus/FGCNGHW3Q8.pdf#page=2), OCR breaks plot agreement even though PIN and property address agree. The logistic score falls to .030 and suggests different properties. The detailed JSON includes paired page references for each outcome with observed examples.

The UI scores explicit pairs and keeps review decisions in their own history. It does not merge chains. The demonstration correction on [Survey annexure, page 2](../data/demo/survey.pdf#page=2) changes plot agreement from 0 to 1 and the displayed score from 3.0% to 85.0% against [Tax assessment, page 1](../data/demo/tax.pdf#page=1).

## LayoutLMv3 preparation and label sufficiency

Page placement provides context when similar-looking values occur in different sections. The pipeline uses a rendered RGB page, the shared words, coordinates normalized to 0–1000, and BIO target labels projected from separately stored field spans. The first subtoken gets the word label. Special, padding, and subsequent subtokens are ignored in the loss. At prediction, the first subtoken supplies the word tag. Consecutive B/I spans become values and retain the source word boxes. [LayoutLMv3 documentation](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/layoutlmv3)

The [label audit](label-audit.json) has counts by split, field, layout, and independent property. All 967 generator spans aligned to at least one word, with 22 raw differences. Examples include changed space around slashes, an OCR-added colon at the end of a PIN, and `nl` read as `ni`. I inspected the [11 rendered overlay samples](annotation-alignment.png) for value coverage, including a wrapped property address in the held-out layout. Orange marks the intended value span and green marks the selected words. [The CPU smoke test](layout-smoke.json) recorded forward and backward passes on a digital page and an OCR page with a small randomly initialized LayoutLMv3. Input shapes included boxes `[1,512,4]` and images `[1,3,224,224]`.

Buyer and purchaser each have 14 independent train properties, four validation properties, and six standard test properties. The train examples all come from three related templates. Organization and generic address have zero examples in the property corpus. The property-versus-party addresses have 28 train properties each, but their language and section order are template-generated. Only six standard test sources use the unseen register. Use the current labels for a controlled learning-curve experiment. Before the full run, add a first tranche of 12 independent properties spread across at least two independently designed layouts. Collect both buyer and purchaser role examples, unlabeled or wrapped address contexts, and a degraded scan that an annotator can verify for each property. Assign these properties to their splits before fitting and inspect whether validation field errors change. Add organization and generic-address spans if the learned model is expected to support those fields. Review the 22 raw differences and record unreadable tokens separately before treating them as training targets. The tranche size reflects the gaps in this audit and provides another point on a learning curve.

**Full college-GPU fine-tuning is pending explicit approval.** LayoutLMv3 remains **Awaiting training** and its metrics are empty. After approval, install the compatible CUDA PyTorch build for the college system and `requirements-layout.txt`, run the evaluation once to cache shared words, then use the training entry point below. The saved checkpoint can be evaluated on the same held-out pages and word stream afterward.

~~~powershell
python layout_pipeline.py train --approved --output .local/layoutlmv3
python evaluate.py --checkpoint .local/layoutlmv3
~~~

