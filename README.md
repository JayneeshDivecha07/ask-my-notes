# Ask my notes

Ask questions about your own lecture notes and PDFs, and get short answers
that cite the exact page or section they came from. This is
retrieval-augmented generation (RAG): first find the few passages most likely
to contain the answer, then have a language model (Claude) answer *only* from
those passages, with citations.

```
$ notes ask ./algorithms-notes "What is the worst-case time of quicksort?"
Quicksort is O(n²) in the worst case, when the pivot is always the smallest or largest element.

Sources:
  - week4-sorting.pdf, page 12
```
*(Illustrative output: the answer step needs Claude API access, see "Status" below.)*

## What's built

| Part | How | File |
|:--|:--|:--|
| Loading | PDFs page by page (pypdf), Markdown / reStructuredText / text section by section | `documents.py` |
| Chunking | ~180-word windows with 40-word overlap, each tagged with file + page or section | `documents.py` |
| Keyword search | **BM25 written from scratch** with an inverted index | `retrieval.py` |
| Semantic search | Embeddings (`bge-small-en-v1.5` via fastembed) + cosine similarity | `retrieval.py` |
| Hybrid search | Reciprocal rank fusion of the two rankings | `retrieval.py` |
| Answering | Claude Messages API with **document citations**: each claim is linked to the passage it came from | `answer.py` |
| Evaluation | 42 questions, each with the document that answers it; hit@1, hit@5, MRR | `evaluate.py` |
| Interface | `notes search` and `notes ask` commands | `cli.py` |

[WALKTHROUGH.md](WALKTHROUGH.md) explains each part and why it was built that way.

## Retrieval results

Evaluated on a sample corpus of 20 Python Enhancement Proposals (public
domain, 927 chunks) with 42 hand-written questions. Several questions
deliberately avoid the document's own wording.

| Retriever | hit@1 | hit@5 | MRR |
|:--|--:|--:|--:|
| BM25 (keyword) | 0.81 | 0.95 | 0.86 |
| Semantic (bge-small embeddings) | 0.79 | 0.98 | 0.86 |
| **Hybrid (reciprocal rank fusion)** | **0.86** | **0.98** | **0.90** |

Neither keyword nor semantic search wins outright: semantic search finds
more right documents somewhere in the top 5, keyword search ranks more of
them first. Fusing the two beats both on every measure, putting the right
document first for 86% of questions and in the top 5 (what Claude sees) for
98%. The BM25 misses show why the two complement each other:

- *"Should I compare to None using == or is?"* fails because `is` is a stop
  word and `==` isn't a word at all, so the question's key terms vanish.
- *"How do I check that a value has a particular shape and pull out its parts
  in one statement?"* describes pattern matching without using the words
  "pattern" or "match", so keyword search has nothing to go on.

Reproduce with `python -m notes_assistant.evaluate --retrievers bm25 dense hybrid`.
CI runs the BM25 evaluation on every push, and the
[embedding evaluation workflow](.github/workflows/embedding-eval.yml) runs all
three whenever retrieval code changes.

## Status

- **Working and tested:** loading, chunking, BM25, semantic and hybrid
  search (measured above with the real embedding model in GitHub Actions),
  the evaluation, `notes search`.
- **Built and tested against the real Anthropic SDK with a mocked network
  layer:** `notes ask`. Running it for real needs Claude API access
  (`ant auth login` or `ANTHROPIC_API_KEY`), which is billed per use.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,dense for semantic search: pip install -e ".[dev,dense]"
pytest                           # 21 tests, no API key or downloads needed

notes search sample_corpus "how long can a line of code be"
notes search ~/my-notes "what is a hash table" --dense
notes ask ~/my-notes "what is a hash table"          # needs Claude API access
```

## Design decisions

- **Citations from the API, not from the prompt.** Each passage is sent as a
  separate document with citations enabled, so Claude returns structured
  citations (document index + quoted text). The alternative, asking for "[1]"
  markers and parsing them, breaks when the model formats them differently.
- **Grounding.** The system prompt tells Claude to say when the notes don't
  cover a question rather than answer from general knowledge, because a
  confident answer that isn't in your notes is the failure that matters most
  for revision.
- **Evaluate retrieval separately.** If the right passage isn't retrieved,
  no model can answer correctly, and retrieval can be measured cheaply and
  repeatably without calling an LLM.

## Limitations and next steps

- The index is rebuilt on every command. Fine for a module's notes (under a
  second for BM25), but embeddings should be cached for larger folders.
- Scanned PDFs without a text layer need OCR first.
- The evaluation checks the right *document*, not the right *passage*, and
  the questions were written by the same person who built the system.
- No evaluation of answer quality yet (e.g. checking that every sentence is
  supported by a citation).
