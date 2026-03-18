"""Ingest PDFs into ChromaDB: parse → chunk → embed → store."""

import os
from pathlib import Path

import chromadb
import fitz  # pymupdf
import ollama
import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# --- Document parsing (swap/extend here for HTML support) ---


def parse_pdf(pdf_path: Path) -> list[dict]:
    """Extract text from a PDF, returning a list of {text, source, page} dicts."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            pages.append({
                "text": text,
                "source": pdf_path.name,
                "page": page_num,
            })
    doc.close()
    return pages


def load_documents(pdf_dir: str) -> list[dict]:
    """Load all PDFs from a directory. Returns list of {text, source, page}."""
    pdf_path = Path(pdf_dir)
    documents = []
    for pdf_file in sorted(pdf_path.glob("*.pdf")):
        print(f"  Parsing {pdf_file.name}...")
        documents.extend(parse_pdf(pdf_file))
    return documents


# --- Chunking (format-agnostic) ---


def chunk_documents(
    documents: list[dict],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict]:
    """Split documents into chunks, preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["text"])
        for i, text in enumerate(splits):
            chunks.append({
                "text": text,
                "metadata": {
                    "source": doc["source"],
                    "page": doc["page"],
                    "chunk_index": i,
                },
            })
    return chunks


# --- Embedding + storage ---


def embed_and_store(
    chunks: list[dict],
    embed_model: str,
    embed_base_url: str,
    persist_path: str,
    collection_name: str,
) -> int:
    """Embed chunks and store in ChromaDB. Returns number of chunks indexed."""
    client = chromadb.PersistentClient(path=persist_path)
    collection = client.get_or_create_collection(name=collection_name)

    batch_size = 64
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c["text"] for c in batch]

        # Embed via Ollama
        response = ollama.embed(model=embed_model, input=texts)
        embeddings = response["embeddings"]

        ids = [f"chunk_{start + i}" for i in range(len(batch))]
        metadatas = [c["metadata"] for c in batch]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        print(f"  Indexed {min(start + batch_size, total)}/{total} chunks")

    return total


# --- Main ---


def ingest(config_path: str = "config.yaml") -> int:
    """Run the full ingestion pipeline. Returns number of chunks indexed."""
    config = load_config(config_path)

    pdf_dir = config["ingestion"]["pdf_dir"]
    chunk_size = config["ingestion"]["chunk_size"]
    chunk_overlap = config["ingestion"]["chunk_overlap"]
    embed_model = config["embeddings"]["model"]
    embed_base_url = config["embeddings"]["base_url"]
    persist_path = config["vector_db"]["persist_path"]
    collection_name = config["vector_db"]["collection_name"]

    print("Parsing PDFs...")
    documents = load_documents(pdf_dir)
    print(f"  {len(documents)} pages extracted\n")

    print("Chunking...")
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    print(f"  {len(chunks)} chunks created\n")

    print("Embedding and storing...")
    count = embed_and_store(
        chunks, embed_model, embed_base_url, persist_path, collection_name
    )
    print(f"\nDone. {count} chunks indexed in '{collection_name}'.")
    return count


if __name__ == "__main__":
    ingest()
