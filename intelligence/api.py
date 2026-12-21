"""Local FastAPI entry point and production frontend host."""
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pymupdf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .extraction import ROOT, read_pdf
from .store import (DEMO_CASE, MissingRecord, case_state, connect, create_case, document_exists,
                    document_id, get_case, initialize, insert_document, list_cases, remove_document,
                    rerun, save_correction, save_review, search_sources)
from .search import case_index

MAX_BYTES = 20 * 1024 * 1024


class Correction(BaseModel):
    field_id: str
    value: str = Field(min_length=1, max_length=300)
    rerun: bool = False


class Review(BaseModel):
    left: str
    right: str
    status: Literal["open", "resolved", "deferred"]


def create_app(location=None):
    path = Path(location or os.environ.get("DOCUMENT_DB", ROOT / ".local/case.sqlite3"))
    ocr_folder = ROOT / "data/tessdata"
    if (ocr_folder / "eng.traineddata").exists():
        os.environ.setdefault("TESSDATA_PREFIX", str(ocr_folder))

    @asynccontextmanager
    async def lifespan(_app):
        initialize(path)
        yield

    app = FastAPI(title="AI Document Intelligence System", lifespan=lifespan)

    @app.exception_handler(MissingRecord)
    async def missing_record(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.get("/api/cases")
    def cases():
        with connect(path) as db:
            return list_cases(db)

    @app.post("/api/cases", status_code=201)
    def new_case():
        with connect(path, write=True) as db:
            return create_case(db)

    @app.get("/api/case")
    def case(case_id: str = DEMO_CASE):
        with connect(path) as db:
            return case_state(db, case_id)

    @app.get("/api/evaluation")
    def evaluation():
        return json.loads((ROOT / "reports/evaluation.json").read_text(encoding="utf-8"))

    @app.get("/api/engine-evaluation")
    def engine_evaluation():
        return json.loads((ROOT / "reports/engine-evaluation.json").read_text(encoding="utf-8"))

    @app.get("/api/case/search")
    def search(q: str = Query(min_length=1, max_length=300), case_id: str = DEMO_CASE,
               method: Literal["keyword", "semantic", "hybrid"] = "hybrid"):
        if not q.strip():
            raise HTTPException(422, "Enter a search query.")
        with connect(path) as db:
            version, documents, corrections, flags = search_sources(db, case_id)
        index = case_index((path.resolve(), case_id, version), documents, corrections, flags)
        return {"method": method, "results": index.query(q.strip(), method)}

    @app.post("/api/uploads")
    def upload(file: UploadFile = File(...), case_id: str = DEMO_CASE):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Use a PDF no larger than 20 MB.")
        if b"%PDF-" not in data[:1024]:
            raise HTTPException(422, "Choose a PDF file.")
        filename = (file.filename or "Untitled.pdf").replace("\\", "/").rsplit("/", 1)[-1][:180]
        key = document_id(data, case_id)
        with connect(path) as db:
            get_case(db, case_id)
            if document_exists(db, case_id, key):
                return {"id": key, "added": False}
        try:
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "document.pdf"
                source.write_bytes(data)
                pages = read_pdf(source, key)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(422, f"Unable to read this PDF. {error}") from None
        with connect(path, write=True) as db:
            key, added = insert_document(db, case_id, data, pages, Path(filename).stem or "Uploaded record", filename)
            if added:
                rerun(db, case_id)
        return {"id": key, "added": added}

    @app.get("/api/documents/{key}/page/{number}")
    def page_png(key: str, number: int, case_id: str = DEMO_CASE):
        with connect(path) as db:
            row = db.execute("SELECT pdf FROM documents WHERE id=? AND case_id=?", (key, case_id)).fetchone()
        if row is None:
            raise HTTPException(404, "Document not found.")
        with pymupdf.open(stream=row[0], filetype="pdf") as pdf:
            if not 1 <= number <= len(pdf):
                raise HTTPException(404, "Page not found.")
            image = pdf[number - 1].get_pixmap(dpi=160, alpha=False).tobytes("png")
        return Response(image, media_type="image/png", headers={"Cache-Control": "private, no-cache"})

    @app.delete("/api/documents/{key}")
    def delete_document(key: str, case_id: str = DEMO_CASE):
        with connect(path, write=True) as db:
            remove_document(db, case_id, key)
        return {"removed": True}

    @app.post("/api/documents/{key}/corrections")
    def correct(key: str, change: Correction, case_id: str = DEMO_CASE):
        value = change.value.strip()
        if not value:
            raise HTTPException(422, "Enter a corrected value.")
        try:
            with connect(path, write=True) as db:
                save_correction(db, case_id, key, change.field_id, value)
                if change.rerun:
                    rerun(db, case_id, include_all=True)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return {"saved": True}

    @app.post("/api/match-runs")
    def match(case_id: str = DEMO_CASE, include_all: bool | None = None):
        with connect(path, write=True) as db:
            run = rerun(db, case_id, include_all=include_all)
        return {"run": run}

    @app.post("/api/review")
    def review(change: Review, case_id: str = DEMO_CASE):
        with connect(path, write=True) as db:
            save_review(db, case_id, change.left, change.right, change.status)
        return {"saved": True}

    web = ROOT / "frontend/dist"
    if (web / "assets").exists():
        app.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

    @app.get("/")
    def index():
        if not (web / "index.html").exists():
            raise HTTPException(503, "Build the frontend using the setup instructions in README.md.")
        return FileResponse(web / "index.html")

    return app


app = create_app()

