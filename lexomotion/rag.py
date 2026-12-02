"""Think stage: document search (retrieval-augmented generation).

The knowledge base ``knowledge_base/*.md`` is split into chunks of 128 tokens
with an overlap of 20 (tokenizer of the encoder itself), embedded with
all-MiniLM-L6-v2 (a distilled BERT from sentence-transformers) and indexed in
FAISS; the k = 2 most similar chunks are retrieved by cosine similarity (inner
product of normalised vectors).

Query: the state x_t is not text, so it is turned into a description (compact
:func:`lexomotion.state.to_text`) plus situation tags (proximity alarm, no
progress, straight line blocked, close to the goal), which is what is compared
with the documents.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .paths import KNOWLEDGE_BASE, MODELS

EMB = MODELS / "all-MiniLM-L6-v2"
CHUNK, OVERLAP, TOPK = 128, 20, 2


class RAG:
    def __init__(self, docs_dir=KNOWLEDGE_BASE, device="cuda"):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(EMB), device=device)
        tok = self.model.tokenizer
        self.chunks, self.sources = [], []
        for f in sorted(Path(docs_dir).glob("*.md")):
            ids = tok(f.read_text(), add_special_tokens=False)["input_ids"]
            step = CHUNK - OVERLAP
            for s in range(0, max(len(ids) - OVERLAP, 1), step):
                self.chunks.append(tok.decode(ids[s:s + CHUNK]))
                self.sources.append(f.name)
        E = self.model.encode(self.chunks, normalize_embeddings=True, convert_to_numpy=True)
        self.index = faiss.IndexFlatIP(E.shape[1])
        self.index.add(E.astype(np.float32))
        self.last_ms = 0.0

    @staticmethod
    def query_from_obs(o) -> str:
        from .state import to_text
        tags = []
        if o.flags.any():
            tags.append("proximity alarm, obstacle very close to the chassis")
        if o.progress <= 0.05 and o.t > 5:
            tags.append("no progress towards the goal, possible trap or oscillation")
        if o.straight_blocked:
            tags.append("straight line to the goal blocked, dead end, follow route")
        if o.revisits >= 2:
            tags.append("same spot visited repeatedly, local minimum")
        if o.rho < 1.0:
            tags.append("final approach near the goal, slow down")
        front = o.sectors[0]
        if o.visible[0] and np.isfinite(front) and front < 0.8:
            tags.append("obstacle ahead, narrow passage")
        return "; ".join(tags + [to_text(o, compact=True)])

    def query(self, text, k=TOPK):
        t = time.perf_counter()
        q = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        D, I = self.index.search(q, k)
        self.last_ms = (time.perf_counter() - t) * 1e3
        return [(self.chunks[i], self.sources[i], float(d)) for d, i in zip(D[0], I[0])]
