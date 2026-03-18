# arxiv-rag

Local RAG tool for querying a personal collection of research PDFs.

## Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com) installed and running

## Setup

1. **Pull the required Ollama models:**

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

2. **Create a virtual environment and install dependencies:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. **Add PDFs to the `pdfs/` directory.**

4. **Run ingestion:**

```bash
python ingest.py
```

5. **Start the server:**

```bash
uvicorn api.main:app --reload
```

6. **Open `http://localhost:8000`** in your browser.

## API

- `POST /query` — `{"question": "..."}` → `{"answer": "...", "sources": [...]}`
- `POST /ingest` — re-index PDFs from the `pdfs/` directory

## Configuration

All model and path settings live in `config.yaml`.