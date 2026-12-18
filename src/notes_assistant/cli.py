"""Command line interface.

    notes search ./my-notes "what is a hash table?"     # show the best passages
    notes ask    ./my-notes "what is a hash table?"     # answer with citations (needs Claude API access)

Add --dense to use hybrid keyword + semantic search (needs `pip install -e ".[dense]"`).
"""
import argparse
from pathlib import Path

from .answer import DEFAULT_MODEL, answer_question
from .documents import load_folder
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, fastembed_embedder


def make_retriever(chunks, dense: bool):
    bm25 = BM25Retriever(chunks)
    if not dense:
        return bm25
    return HybridRetriever([bm25, DenseRetriever(chunks, fastembed_embedder())])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="notes", description="Ask questions about your notes.")
    parser.add_argument("command", choices=["search", "ask"])
    parser.add_argument("folder", type=Path, help="folder of .pdf, .md, .txt or .rst files")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="number of passages to retrieve")
    parser.add_argument("--dense", action="store_true", help="hybrid keyword + semantic search")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    chunks = load_folder(args.folder)
    if not chunks:
        parser.error(f"no supported files found in {args.folder}")
    results = make_retriever(chunks, args.dense).search(args.question, args.k)

    if args.command == "search":
        for rank, (chunk, score) in enumerate(results, start=1):
            print(f"{rank}. {chunk.citation()}  (score {score:.3f})")
            print(f"   {chunk.text[:300]}{'...' if len(chunk.text) > 300 else ''}\n")
        return

    answer = answer_question(args.question, [chunk for chunk, _ in results], model=args.model)
    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for chunk in answer.sources:
            print(f"  - {chunk.citation()}")


if __name__ == "__main__":
    main()
