import numpy as np
import pytest

from notes_assistant.documents import Chunk
from notes_assistant.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, tokenize


def chunk(i, text):
    return Chunk(f"c{i}", "notes.md", f"section {i}", text)


CHUNKS = [
    chunk(0, "Merge sort splits the list in half, sorts each half and merges them."),
    chunk(1, "A hash table maps keys to values using a hash function."),
    chunk(2, "Quick sort picks a pivot and partitions the list around it."),
    chunk(3, "Hash collisions happen when two keys hash to the same bucket. Hash hash hash."),
]


def test_tokenize_lowercases_and_drops_stop_words():
    assert tokenize("What is THE Hash-Table?") == ["hash", "table"]


def test_bm25_ranks_matching_chunk_first():
    results = BM25Retriever(CHUNKS).search("how does quick sort choose a pivot", k=2)
    assert results[0][0].chunk_id == "c2"


def test_bm25_returns_nothing_for_unknown_words():
    assert BM25Retriever(CHUNKS).search("photosynthesis", k=3) == []


def test_bm25_rare_words_outweigh_common_ones():
    # "pivot" appears in one chunk, "list" in two, so "pivot" decides the ranking.
    results = BM25Retriever(CHUNKS).search("list pivot", k=3)
    assert results[0][0].chunk_id == "c2"


def test_bm25_term_frequency_saturates():
    scores = BM25Retriever(CHUNKS).scores("hash")
    # chunk 3 says "hash" five times and chunk 1 twice, but 5x the repeats is far from 5x the score
    assert scores[3] > scores[1]
    assert scores[3] < 2.5 * scores[1]


def fake_embedder(texts):
    """2-d 'embedding': (mentions sorting, mentions hashing)."""
    return np.array([[("sort" in t.lower()) + 0.0, ("hash" in t.lower()) + 0.0] for t in texts])


def test_dense_retriever_uses_cosine_similarity():
    results = DenseRetriever(CHUNKS, fake_embedder).search("hash maps", k=2)
    assert {c.chunk_id for c, _ in results} == {"c1", "c3"}
    assert results[0][1] == pytest.approx(1.0)


class FixedRetriever:
    def __init__(self, order):
        self.order = order

    def search(self, query, k=5):
        return [(CHUNKS[i], 1.0) for i in self.order[:k]]


def test_hybrid_prefers_chunks_ranked_well_by_both():
    hybrid = HybridRetriever([FixedRetriever([0, 1, 2]), FixedRetriever([1, 3, 0])])
    ranked = [c.chunk_id for c, _ in hybrid.search("anything", k=4)]
    assert ranked[0] == "c1"  # 2nd and 1st beats 1st and 3rd
    assert set(ranked) == {"c0", "c1", "c2", "c3"}


def test_hybrid_score_is_reciprocal_rank_sum():
    hybrid = HybridRetriever([FixedRetriever([0]), FixedRetriever([0])], c=60)
    (_, score), = hybrid.search("q", k=1)
    assert score == pytest.approx(2 / 61)
