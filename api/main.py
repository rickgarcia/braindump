"""FastAPI app — serves UI and exposes /query and /ingest endpoints."""

import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from crew import load_config, run_query
from ingest import ingest

app = FastAPI(title="arxiv-rag")
config = load_config()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class IngestRequest(BaseModel):
    pdf_dir: str | None = None


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest):
    result = run_query(req.question, config=config)
    return result


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(req: IngestRequest | None = None):
    chunks = ingest()
    return {"status": "ok", "chunks_indexed": chunks}


# Serve static UI — mount AFTER API routes so /query and /ingest take priority
static_path = Path(__file__).resolve().parent.parent / "static"
if static_path.exists():
    app.mount("/", StaticFiles(directory=str(static_path), html=True), name="static")