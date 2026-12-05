"""
Local hybrid retriever over the skin-disease knowledge chunks.

Four retrieval strategies, so they can be compared head to head:
  - dense:          all-mpnet-base-v2 cosine similarity (same model as the Pinecone index)
  - bm25:           keyword ranking with BM25
  - hybrid:         reciprocal rank fusion (RRF) of dense + bm25
  - hybrid_rerank:  hybrid top-20 re-scored by a cross-encoder, keep top-k
  - dense_medcpt:   dense top-20 re-scored by MedCPT, a biomedical cross-encoder
"""

import glob
import json
import os
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

RAG_DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "rag_docs")
EMBED_MODEL = "all-mpnet-base-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # general web search
MEDCPT_MODEL = "ncbi/MedCPT-Cross-Encoder"  # trained on PubMed search logs
RRF_K = 60
RERANK_POOL = 20

METHODS = ["dense", "bm25", "hybrid", "hybrid_rerank", "dense_medcpt"]


def _tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(docs_dir: str = RAG_DOCS_DIR) -> list:
    chunks = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "*.json"))):
        with open(path) as f:
            chunks.extend(json.load(f))
    return chunks


class HybridRetriever:
    def __init__(self, chunks: list = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        texts = [c["content"] for c in self.chunks]

        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.doc_emb = self.embedder.encode(texts, batch_size=32, normalize_embeddings=True)

        self.bm25 = BM25Okapi([_tokenize(t) for t in texts])
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.medcpt = CrossEncoder(MEDCPT_MODEL)

    def _dense_rank(self, query: str) -> list:
        q = self.embedder.encode([query], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.doc_emb @ q)))

    def _bm25_rank(self, query: str) -> list:
        return list(np.argsort(-self.bm25.get_scores(_tokenize(query))))

    def _hybrid_rank(self, query: str) -> list:
        scores = {}
        for ranking in (self._dense_rank(query), self._bm25_rank(query)):
            for rank, idx in enumerate(ranking):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)

    def _rerank(self, query: str, candidates: list, model: CrossEncoder) -> list:
        pairs = [(query, self.chunks[i]["content"]) for i in candidates]
        scores = model.predict(pairs)
        order = np.argsort(-np.asarray(scores))
        return [candidates[i] for i in order]

    def rank(self, query: str, method: str = "hybrid_rerank") -> list:
        """Return chunk indices, best first."""
        if method == "dense":
            return self._dense_rank(query)
        if method == "bm25":
            return self._bm25_rank(query)
        if method == "hybrid":
            return self._hybrid_rank(query)
        if method == "hybrid_rerank":
            ranked = self._hybrid_rank(query)
            return self._rerank(query, ranked[:RERANK_POOL], self.reranker) + ranked[RERANK_POOL:]
        if method == "dense_medcpt":
            ranked = self._dense_rank(query)
            return self._rerank(query, ranked[:RERANK_POOL], self.medcpt) + ranked[RERANK_POOL:]
        raise ValueError(f"unknown method: {method}")

    def retrieve(self, query: str, top_k: int = 5, method: str = "hybrid_rerank") -> list:
        return [
            {k: self.chunks[i][k] for k in ("content", "url", "disease")}
            for i in self.rank(query, method)[:top_k]
        ]
