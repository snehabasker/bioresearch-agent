"""Literature search: biomed-rag's champion retriever over the SciFact abstracts.

The configuration is the one biomed-rag's registry promoted (all-MiniLM-L6-v2 dense retrieval,
then ncbi/MedCPT-Cross-Encoder re-ranking of the top 20; test nDCG@10 0.742). It is imported
from that package, not re-implemented, so a retrieval fix there reaches the agent with a version bump.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from biomedrag.data import Doc
from biomedrag.retrieve import DenseRetriever, SearchConfig, Searcher

CHAMPION = SearchConfig(encoder="sentence-transformers/all-MiniLM-L6-v2",
                        reranker="ncbi/MedCPT-Cross-Encoder", rerank_k=20, top_k=10)


def load_scifact_corpus(raw: Path) -> list[Doc]:
    docs = []
    with open(raw / "data" / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs.append(Doc(str(r["doc_id"]), r["title"], " ".join(s.strip() for s in r["abstract"])))
    return docs


@dataclass(frozen=True)
class Paper:
    doc_id: str
    title: str
    text: str
    score: float


class Literature:
    def __init__(self, docs: list[Doc], cfg: SearchConfig = CHAMPION, cache: Path | None = None):
        self.docs = {d.id: d for d in docs}
        emb = None
        if cache is not None and cache.exists():
            emb = np.load(cache)
            if emb.shape[0] != len(docs):
                emb = None
        retriever = DenseRetriever(cfg.encoder, docs, embeddings=emb)
        if cache is not None and emb is None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, retriever.embeddings)
        self.searcher = Searcher(cfg, retriever)

    def search(self, query: str, k: int = 5) -> list[Paper]:
        hits = self.searcher.search(query)[:k]
        return [Paper(h.doc.id, h.doc.title, h.doc.text, h.score) for h in hits]

    def get(self, doc_id: str) -> Doc | None:
        return self.docs.get(str(doc_id))
