"""CrewAI Tool wrapping ChromaDB similarity search."""

import math
import re
from collections import Counter, defaultdict

import chromadb
import ollama
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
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

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _bm25_rank(
        self,
        query: str,
        ids: list[str],
        documents: list[str],
        k1: float,
        b: float,
    ) -> list[str]:
        """Return document ids ranked by BM25 score."""
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        tokenized_query = self._tokenize(query)
        if not tokenized_docs or not tokenized_query:
            return []

        doc_count = len(tokenized_docs)
        avg_doc_len = sum(len(doc) for doc in tokenized_docs) / doc_count

        doc_freq: dict[str, int] = defaultdict(int)
        term_freq_per_doc: list[Counter] = []
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            term_freq_per_doc.append(tf)
            for term in tf:
                doc_freq[term] += 1

        scores: dict[str, float] = {doc_id: 0.0 for doc_id in ids}
        query_term_freq = Counter(tokenized_query)

        for term, query_tf in query_term_freq.items():
            freq_docs = doc_freq.get(term, 0)
            if freq_docs == 0:
                continue
            idf = math.log(1 + (doc_count - freq_docs + 0.5) / (freq_docs + 0.5))

            for doc_id, doc_tokens, tf in zip(ids, tokenized_docs, term_freq_per_doc):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                doc_len = len(doc_tokens)
                numerator = f * (k1 + 1)
                denominator = f + k1 * (1 - b + b * (doc_len / avg_doc_len))
                scores[doc_id] += query_tf * idf * (numerator / denominator)

        return [
            doc_id
            for doc_id, _ in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    @staticmethod
    def _rrf_fuse(rankings: list[list[str]], rrf_k: int) -> list[str]:
        scores: dict[str, float] = defaultdict(float)
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking, start=1):
                scores[doc_id] += 1.0 / (rrf_k + rank)
        return [
            doc_id
            for doc_id, _ in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    def _run(self, query: str) -> str:
        client = chromadb.PersistentClient(
            path=self.config["vector_db"]["persist_path"]
        )
        collection = client.get_collection(
            self.config["vector_db"]["collection_name"]
        )
        retrieval_config = self.config.get("retrieval", {})
        top_k = retrieval_config.get("top_k", 5)
        vector_candidate_k = retrieval_config.get("vector_candidate_k", top_k * 4)
        rrf_k = retrieval_config.get("rrf_k", 60)
        bm25_k1 = retrieval_config.get("bm25_k1", 1.5)
        bm25_b = retrieval_config.get("bm25_b", 0.75)

        response = ollama.embed(
            model=self.config["embeddings"]["model"],
            input=[query],
        )
        query_embedding = response["embeddings"][0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=vector_candidate_k,
            include=["documents", "metadatas"],
        )

        all_docs = collection.get(include=["documents", "metadatas"])
        all_ids = all_docs["ids"]
        all_documents = all_docs["documents"]
        all_metadatas = all_docs["metadatas"]
        if not all_ids:
            return ""

        bm25_ranking = self._bm25_rank(
            query=query,
            ids=all_ids,
            documents=all_documents,
            k1=bm25_k1,
            b=bm25_b,
        )
        vector_ranking = results["ids"][0]

        fused_ranking = self._rrf_fuse(
            rankings=[vector_ranking, bm25_ranking],
            rrf_k=rrf_k,
        )[:top_k]

        doc_lookup = {
            doc_id: (doc, metadata)
            for doc_id, doc, metadata in zip(all_ids, all_documents, all_metadatas)
        }

        # Format results for the agent
        chunks = []
        for doc_id in fused_ranking:
            doc, meta = doc_lookup[doc_id]
            chunks.append(
                f"[Source: {meta['source']}, Page {meta['page']}]\n{doc}"
            )

        return "\n\n---\n\n".join(chunks)
