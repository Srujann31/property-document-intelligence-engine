# AI Document Intelligence System

## Property Document Intelligence Engine

A local research application for comparing property records and finding the original evidence behind a suggestion. It combines embedded PDF extraction, scanned-page OCR, supervised property matching and passage retrieval. The project includes a reproducible synthetic benchmark and an evaluation screen driven by the measured results.

**Choose PDFs → Compare documents → See why.** Upload a batch or open the Fern Road sample. Select a field to view its original page, correct a reading, compare the previous and current model output, and review the property timeline. **Search documents** offers keyword, semantic and hybrid ranking inside the current check. **How it works → View engine evaluation** opens the separate metrics view.

[Dataset](DATASET.md) · [Measured results](reports/ENGINE_RESULTS.md) · [Interview guide](INTERVIEW_GUIDE.md) · [Evaluation data](reports/engine-evaluation.json)

## Run on Windows

Open PowerShell in the `property-demo` folder. The project was verified with 64-bit Python 3.12 and the included MiniLM AVX2 ONNX checkpoint. The browser production build, trained estimators, and embedding files are bundled.

For a fresh environment, install requirements once.

~~~powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
~~~

For the existing `.venv312` environment, run the install line once to add the local embedding runtime. Start the server and open [the local application](http://127.0.0.1:8000).

~~~powershell
.\.venv312\Scripts\python.exe -m uvicorn intelligence.api:app --host 127.0.0.1 --port 8000
~~~

Saved cases remain in `.local/case.sqlite3`. In an older saved case, click **Compare documents** to make a new run with the current engine while retaining the prior run and corrections. After dependencies are installed, the app uses local files and requires no paid services. The application compares document statements and does not determine legal ownership or legal validity.

## Reproduce the benchmark

~~~powershell
.\.venv312\Scripts\python.exe generate_engine_data.py
.\.venv312\Scripts\python.exe train_engine.py --refresh
.\.venv312\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv312\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
~~~

The first command produces 180 PDFs from 45 fictional properties. `train_engine.py` reads the PDFs, checks property and street-block isolation, fits both CPU estimators, selects the estimator and thresholds on validation, and then evaluates the test groups. `--refresh` ignores the local OCR cache. Both estimators and the JSON decision policy are persisted, with the feature order included. The server reloads model artifacts on restart.

The older evaluation shown under **How it works** remains available as a historical benchmark. The LayoutLMv3 alignment and smoke-test pipeline is a separate optional experiment with no evaluated trained checkpoint.

Browser verification scripts live in `tests/browser.cjs` and `tests/engine-browser.cjs`. They use Playwright with Chrome or Chromium. Start a fresh test server using an isolated `DOCUMENT_DB` path, set `REVIEW_URL` to its URL, and run the scripts from the project root with Playwright available on `NODE_PATH`. Set `REVIEW_CHROME` to a local Chrome executable if Playwright browsers are not installed.

## Architecture

~~~mermaid
flowchart LR
    UI["React check, search and evidence"] --> API["FastAPI routes"]
    API --> OCR["PyMuPDF embedded text or Tesseract OCR"]
    OCR --> E["Page words, extracted fields and boxes"]
    E --> DB["Case-scoped SQLite"]
    API --> DB
    DB --> FE["Pair features from source values and corrections"]
    FE --> MODEL["Validation-selected estimator and review policy"]
    MODEL --> DB
    DB --> IDX["TF-IDF and MiniLM passage index"]
    IDX --> UI
    DB --> UI
    SYN["Synthetic PDFs and separate labels"] --> TRAIN["Grouped train, validation and test"]
    TRAIN --> MODEL
    TRAIN --> MET["Measured evaluation report"]
    MET --> UI
~~~

| Module | Responsibility |
|---|---|
| `intelligence/extraction.py` and `normalization.py` | Read PDFs page by page, extract labelled fields, preserve original text and normalize values. |
| `intelligence/features.py` and `inference.py` | Build symmetric features and apply the saved estimator and review policy. |
| `intelligence/embeddings.py` and `search.py` | Run MiniLM locally, build page passages and rank keyword, semantic and hybrid search. |
| `intelligence/store.py` and `api.py` | Keep case data and review history local and expose scoped endpoints. |
| `generate_engine_data.py` and `train_engine.py` | Generate labels, prevent leakage, train, select and evaluate. |
| `frontend/src` | Preserve the upload and comparison flow and present search, evidence, conflict review and metrics. |

## Results at a glance

On **312 held-out pairs**, the validation-selected Random Forest achieved **0.914 F1** at the binary 0.50 cutoff. Logistic Regression reached **0.823** and the previous logistic model **0.803**. The deployed review policy covered **79.8%** of pairs and referred 63. Zero false links among decided pairs is a result on this benchmark. Three true pairs were still classified as different.

On **18 held-out queries**, keyword search achieved the highest Recall@5 (**0.592**) and hybrid the highest MRR (**0.972**). MiniLM alone had Recall@5 **0.392** and MRR **0.836**. [Metrics, limitations and page-linked failure examples](reports/ENGINE_RESULTS.md)

## Application screenshots

[Comparisons](reports/engine-ui/comparison.png) · [Evidence and confidence](reports/engine-ui/evidence.png) · [Highlighted source](reports/engine-ui/highlight.png) · [Search](reports/engine-ui/search.png) · [Mobile search](reports/engine-ui/search-mobile.png) · [Evaluation](reports/engine-ui/evaluation.png)

All committed fixture documents are fictional. Store private uploads only in the local database or outside the project. The bundled encoder is pinned in [models/minilm/NOTICE.md](models/minilm/NOTICE.md). Its model card describes the English sentence encoder and pooling method. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

