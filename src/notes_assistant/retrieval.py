"""Finding the chunks most likely to answer a question.

Three retrievers share one interface, `search(query, k) -> [(chunk, score)]`:

- BM25Retriever: keyword search, written from scratch. Fast, needs no model,
  and very good when the question uses the same words as the notes.
- DenseRetriever: semantic search with an embedding model. Finds passages
  that mean the same thing in different words ("speed up" vs "optimise").
- HybridRetriever: runs both and merges the rankings with reciprocal rank
  fusion, so it gets the strengths of each.
"""
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from .documents import Chunk

_TOKEN = re.compile(r"[a-z0-9_]+")
# Very common words carry almost no information about what a chunk is about.
STOP_WORDS = frozenset(
    "a an and are as at be but by do does for from has have how i if in is it its of on or "
    "should so than that the their there these this to was what when where which who why will "
    "with you your can".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP_WORDS]


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]: ...


class BM25Retriever:
    """Okapi BM25, the ranking function behind most keyword search engines.

    For each query word that appears in a chunk, BM25 adds
        idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))
    - idf (inverse document frequency) makes rare words count more than common ones.
    - tf (term frequency) rewards repeats, but with diminishing returns set by k1.
    - b scales down long chunks, which contain more words just by being long.
    """

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(c.text)) for c in self.chunks]
        self.lengths = np.array([sum(tc.values()) for tc in self.term_counts], dtype=float)
        self.average_length = self.lengths.mean() if len(self.chunks) else 0.0
        # Inverted index: word -> list of (chunk position, count in that chunk)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, counts in enumerate(self.term_counts):
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((i, count))
        n = len(self.chunks)
        self.idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, []):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average_length)
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        top = [i for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]
        return [(self.chunks[i], float(scores[i])) for i in top]


Embedder = Callable[[list[str]], np.ndarray]


def fastembed_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    """A small local embedding model (about 130 MB, runs on CPU).

    Needs `pip install fastembed`; the model downloads on first use.
    """
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)
    return lambda texts: np.array(list(model.embed(texts)))


class DenseRetriever:
    """Semantic search: embed every chunk once, then compare the query's
    embedding with all of them by cosine similarity."""

    def __init__(self, chunks: Sequence[Chunk], embed: Embedder):
        self.chunks = list(chunks)
        self.embed = embed
        vectors = embed([c.text for c in self.chunks]) if self.chunks else np.zeros((0, 1))
        self.vectors = self._normalise(vectors)

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        query_vector = self._normalise(self.embed([query]))[0]
        scores = self.vectors @ query_vector  # cosine similarity, as vectors are unit length
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


class HybridRetriever:
    """Merge rankings with reciprocal rank fusion (RRF).

    Each retriever's scores are on different scales (BM25 is unbounded,
    cosine is -1..1), so they can't be added directly. RRF ignores the scores
    and uses only positions: a chunk earns 1 / (c + rank) from each list it
    appears in. c = 60 is the value from the original paper (Cormack et al., 2009).
    """

    def __init__(self, retrievers: Sequence[Retriever], c: int = 60, depth: int = 50):
        self.retrievers = list(retrievers)
        self.c = c
        self.depth = depth

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for rank, (chunk, _) in enumerate(retriever.search(query, self.depth), start=1):
                fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.c + rank)
                by_id[chunk.chunk_id] = chunk
        ranked = sorted(fused.items(), key=lambda item: -item[1])[:k]
        return [(by_id[chunk_id], score) for chunk_id, score in ranked]
