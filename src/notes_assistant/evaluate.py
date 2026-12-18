"""Measure how often retrieval finds the right document.

    python -m notes_assistant.evaluate                       # BM25 only, no downloads
    python -m notes_assistant.evaluate --retrievers bm25 dense hybrid   # needs fastembed

Each question in evaluation/questions.jsonl names the document that answers
it. For each question we look at where the first chunk from that document
appears in the ranking:

- hit@1: it is the very first result
- hit@5: it is somewhere in the top 5 (what gets passed to the LLM)
- MRR (mean reciprocal rank): average of 1/rank, 0 if not in the top 10
"""
import argparse
import json
from pathlib import Path

from .documents import load_folder
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, fastembed_embedder

ROOT = Path(__file__).resolve().parents[2]


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(retriever, questions: list[dict], depth: int = 10) -> dict[str, float]:
    hit1 = hit5 = reciprocal = 0.0
    for q in questions:
        sources = [chunk.source for chunk, _ in retriever.search(q["question"], depth)]
        rank = sources.index(q["source"]) + 1 if q["source"] in sources else None
        if rank:
            hit1 += rank == 1
            hit5 += rank <= 5
            reciprocal += 1 / rank
    n = len(questions)
    return {"hit@1": hit1 / n, "hit@5": hit5 / n, "MRR": reciprocal / n}


def build(names: list[str], chunks) -> dict:
    retrievers = {}
    if "bm25" in names or "hybrid" in names:
        retrievers["bm25"] = BM25Retriever(chunks)
    if "dense" in names or "hybrid" in names:
        retrievers["dense"] = DenseRetriever(chunks, fastembed_embedder())
    if "hybrid" in names:
        retrievers["hybrid"] = HybridRetriever([retrievers["bm25"], retrievers["dense"]])
    return {name: retrievers[name] for name in names}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on a question set.")
    parser.add_argument("--corpus", type=Path, default=ROOT / "sample_corpus")
    parser.add_argument("--questions", type=Path, default=ROOT / "evaluation" / "questions.jsonl")
    parser.add_argument("--retrievers", nargs="+", default=["bm25"], choices=["bm25", "dense", "hybrid"])
    args = parser.parse_args()

    chunks = load_folder(args.corpus)
    questions = load_questions(args.questions)
    print(f"{len(chunks)} chunks from {args.corpus.name}, {len(questions)} questions\n")
    print(f"| Retriever | hit@1 | hit@5 | MRR |\n|:--|--:|--:|--:|")
    for name, retriever in build(args.retrievers, chunks).items():
        r = evaluate(retriever, questions)
        print(f"| {name} | {r['hit@1']:.2f} | {r['hit@5']:.2f} | {r['MRR']:.2f} |")


if __name__ == "__main__":
    main()
