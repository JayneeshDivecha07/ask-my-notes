from notes_assistant.cli import main
from notes_assistant.documents import Chunk
from notes_assistant.evaluate import evaluate


class FixedRetriever:
    def __init__(self, sources):
        self.sources = sources

    def search(self, query, k=10):
        return [(Chunk(f"{s}#{i}", s, "page 1", "text"), 1.0) for i, s in enumerate(self.sources[:k])]


def test_evaluate_uses_first_chunk_from_the_right_document():
    questions = [{"question": "q1", "source": "b.md"}, {"question": "q2", "source": "z.md"}]
    result = evaluate(FixedRetriever(["a.md", "b.md", "b.md"]), questions)
    assert result == {"hit@1": 0.0, "hit@5": 0.5, "MRR": 0.25}  # rank 2 -> 1/2, missing -> 0


def test_cli_search_prints_citations(tmp_path, capsys):
    (tmp_path / "algorithms.md").write_text("# Sorting\nMerge sort is stable.\n\n# Graphs\nDijkstra finds shortest paths.\n")
    main(["search", str(tmp_path), "shortest path algorithm", "-k", "1"])
    output = capsys.readouterr().out
    assert "1. algorithms.md, section 'Graphs'" in output
