"""CrewAI Tool wrapping ChromaDB similarity search."""

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

import chromadb
import ollama
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class RetrievalToolInput(BaseModel):
    query: str = Field(description="The search query to find relevant paper chunks")


class RetrievalTool(BaseTool):
    name: str = "semantic_search"
    description: str = (
        "Search the research paper database for chunks relevant to a query. "
        "Returns the most relevant text passages with source file and page number."
    )
    args_schema: type[BaseModel] = RetrievalToolInput

    config: dict = Field(default_factory=load_config)

    def _run(self, query: str) -> str:
        client = chromadb.PersistentClient(
            path=self.config["vector_db"]["persist_path"]
        )
        collection = client.get_collection(
            self.config["vector_db"]["collection_name"]
        )

        response = ollama.embed(
            model=self.config["embeddings"]["model"],
            input=[query],
        )
        query_embedding = response["embeddings"][0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=self.config["retrieval"]["top_k"],
            include=["documents", "metadatas"],
        )

        # Format results for the agent
        chunks = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            chunks.append(
                f"[Source: {meta['source']}, Page {meta['page']}]\n{doc}"
            )

        return "\n\n---\n\n".join(chunks)