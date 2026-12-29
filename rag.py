"""Hybrid RAG: BM25 + TF-IDF cosine, score fusion, reranking, citations.

Offline and dependency-free. The dense side uses TF-IDF vectors (a real
vector-space model, not a neural embedding); swap `embed` for a neural
encoder in production without changing the fusion/rerank/citation layers.
"""
from __future__ import annotations
import math, re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in is are for on with as by at from".split())

def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]

@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    title: str = ""
    @property
    def citation(self) -> str:
        return f"[{self.doc_id}:{self.chunk_id}]"

def chunk_text(doc_id: str, text: str, title: str = "", size: int = 60, overlap: int = 15) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [Chunk(doc_id, i, " ".join(words[s:s+size]), title)
            for i, s in enumerate(range(0, len(words), step)) if words[s:s+size]]

class HybridIndex:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokens(c.text)) for c in chunks]
        self.lengths = [sum(t.values()) or 1 for t in self.tf]
        self.avg_len = sum(self.lengths) / max(1, len(chunks))
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.vectors = [self._tfidf(t) for t in self.tf]

    def _tfidf(self, tf: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v*v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def bm25(self, query: str) -> list[float]:
        scores = [0.0] * len(self.chunks)
        for term in tokens(query):
            idf = self.idf.get(term, 0.0)
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    scores[i] += idf * f * (self.k1 + 1) / denom
        return scores

    def dense(self, query: str) -> list[float]:
        qv = self._tfidf(Counter(tokens(query)))
        return [sum(qv.get(t, 0.0) * v for t, v in vec.items()) for vec in self.vectors]

    @staticmethod
    def _norm(scores: list[float]) -> list[float]:
        hi = max(scores, default=0.0)
        return [s / hi if hi > 0 else 0.0 for s in scores]

    def search(self, query: str, top_k: int = 5, alpha: float = 0.5, pool: int = 20) -> list[dict]:
        """alpha weights BM25; 1-alpha weights dense. Then rerank the pool."""
        bm, de = self._norm(self.bm25(query)), self._norm(self.dense(query))
        fused = sorted(range(len(self.chunks)),
                       key=lambda i: alpha * bm[i] + (1 - alpha) * de[i], reverse=True)[:pool]
        q_terms = set(tokens(query))
        results = []
        for i in fused:
            c = self.chunks[i]
            # Reranker: exact-phrase + term-coverage bonus on top of fusion.
            coverage = len(q_terms & set(tokens(c.text))) / max(1, len(q_terms))
            phrase = 0.25 if query.lower() in c.text.lower() and len(query) > 3 else 0.0
            score = alpha * bm[i] + (1 - alpha) * de[i] + 0.3 * coverage + phrase
            results.append({"chunk": c, "score": round(score, 4),
                            "bm25": round(bm[i], 4), "dense": round(de[i], 4),
                            "citation": c.citation})
        return sorted(results, key=lambda r: r["score"], reverse=True)[:top_k]

def answer(index: HybridIndex, query: str, top_k: int = 3, min_score: float = 0.15) -> dict:
    """Extractive grounded answer: every sentence carries its citation.
    Abstains instead of hallucinating when retrieval is weak."""
    hits = [h for h in index.search(query, top_k=top_k) if h["score"] >= min_score]
    if not hits:
        return {"answer": "I don't have enough evidence in the documents to answer that.",
                "citations": [], "abstained": True}
    parts, cites = [], []
    for h in hits:
        sentence = h["chunk"].text.split(".")[0].strip()
        parts.append(f"{sentence} {h['citation']}")
        cites.append(h["citation"])
    return {"answer": ". ".join(parts) + ".", "citations": cites, "abstained": False}

SAMPLE_DOCS = [
    ("refund-policy", "Refunds are issued within 7 working days after approval. "
     "A refund request needs the order id and payment reference."),
    ("shipping", "Orders ship within 2 days from Pune. Delivery takes 3 to 5 days "
     "across Maharashtra and tracking is shared on WhatsApp."),
    ("warranty", "Every device carries a 1 year warranty covering manufacturing "
     "defects. Accidental damage is not covered by warranty."),
]

def demo() -> None:
    chunks = [c for doc_id, text in SAMPLE_DOCS for c in chunk_text(doc_id, text)]
    index = HybridIndex(chunks)
    for q in ["how long does a refund take?", "warranty accidental damage", "stock price today"]:
        print(q, "->", answer(index, q))

if __name__ == "__main__":
    demo()
