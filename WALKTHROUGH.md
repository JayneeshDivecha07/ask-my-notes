# Walkthrough: how "Ask my notes" works

## The big picture

A language model on its own doesn't know what's in your notes, and if you
paste a whole module's PDFs into every question it's slow and expensive. RAG
splits the job in two:

1. **Retrieve**: find the 5 passages most likely to contain the answer.
2. **Generate**: give only those passages to Claude and ask it to answer from
   them, citing which passage each claim came from.

```
notes folder → chunks → index ──┐
                                 ├→ top 5 chunks → Claude (with citations) → answer + sources
           question ─────────────┘
```

## 1. Chunking (`documents.py`)

- **PDFs** are read page by page with pypdf, so every chunk knows its page.
- **Markdown / RST** are split at headings first (`split_into_sections`),
  so a chunk never mixes two topics, and the heading is prefixed to the chunk
  text ("Hashing: ...") so a chunk makes sense out of context.
- Long sections are cut into **~180-word windows with 40 words of overlap**.
  Small chunks match questions more precisely; the overlap stops a sentence
  that crosses a boundary from being lost.

Every `Chunk` has a `citation()` like `lecture3.pdf, page 4`.

## 2. BM25 keyword search (`retrieval.py`)

Written from scratch rather than using a library. Steps:

1. **Tokenise**: lowercase, split into words, drop stop words ("the", "is").
2. **Inverted index**: for each word, the list of chunks containing it and
   how many times. At query time we only touch chunks that share a word with
   the question, not all of them.
3. **Score** each chunk by summing, over the question's words:

       idf(word) × tf × (k1 + 1) / (tf + k1 × (1 − b + b × length / avg_length))

   - **idf**: words in few chunks (like "pivot") count far more than words
     in many (like "list"). `log(1 + (N − n + 0.5) / (n + 0.5))`.
   - **tf saturation (k1 = 1.5)**: a chunk saying "hash" 5 times beats one
     saying it twice, but not by 2.5 times. Repetition has diminishing
     returns. (`test_bm25_term_frequency_saturates` checks this.)
   - **length normalisation (b = 0.75)**: long chunks contain more words by
     chance, so their scores are scaled down.

## 3. Semantic search (`DenseRetriever`)

An embedding model turns text into a vector (384 numbers for
bge-small) so that passages with similar *meaning* get vectors pointing in
similar directions, even with no words in common. Every chunk is embedded
once; a question is embedded and compared with all of them using cosine
similarity (a dot product, since the vectors are normalised to length 1).

The model is passed in as a function (`Embedder`), so tests use a tiny fake
embedder and run instantly without downloading anything.

## 4. Hybrid search (`HybridRetriever`)

Keyword search is precise for exact terms (function names, "O(n log n)");
semantic search handles paraphrases. To combine them we can't add the
scores: BM25 scores are unbounded, cosine is between -1 and 1. **Reciprocal
rank fusion** ignores the scores and uses positions: each chunk gets
`1 / (60 + rank)` from each list. A chunk ranked 2nd by both beats one ranked
1st by one and absent from the other.

## 5. Answering with citations (`answer.py`)

`build_request` sends each retrieved chunk as a separate `document` block
with `citations: {enabled: true}`, followed by the question. Claude's reply
comes back as several text blocks, and blocks that rely on a document carry a
`citations` list with the document's index and the exact quoted text.
`parse_response` joins the text and maps each index back to our `Chunk`, so
the answer lists the real files and pages.

Other choices:
- The system prompt says to admit when the notes don't cover the question.
- `effort: low`, because short factual answers don't need deep reasoning,
  which keeps it fast and cheap.
- `fallbacks: "default"`: if the model declines a request on safety grounds,
  the API retries on a fallback model, and `parse_response` handles a final
  refusal explicitly.

The most valuable test (`test_end_to_end_through_the_real_sdk...`) runs the
real Anthropic SDK but swaps its HTTP layer for a fake that returns a
canned response. It proves the request is valid for the SDK and the
citations are parsed correctly, with no API key or cost.

## 6. Evaluation (`evaluate.py`)

Each of the 42 questions names the document that answers it. For each
question, find the rank of the first chunk from that document:

- **hit@1**: right document ranked first.
- **hit@5**: right document in the top 5, i.e. Claude will see it.
- **MRR**: mean of 1/rank (1.0 = always first; 0.5 = always second).

Retrieval is evaluated on its own because it's the bottleneck: if the right
passage isn't retrieved, the answer can't be right, and retrieval can be
measured for free and identically every run, unlike LLM output.

## Likely interview questions

- *Why not just give the whole PDF to the model?* Cost and speed grow with
  input length, every question would resend everything, and models can miss
  details buried in long inputs. Retrieval sends only what's relevant.
- *How do you stop it making things up?* Answer only from the provided
  passages, admit gaps, and attach citations so every claim can be checked.
  Next step: automatically flag sentences without a citation.
- *Why did BM25 miss "== or is"?* Stop-word removal and tokenisation drop
  exactly the symbols the question is about; semantic or hybrid search, or a
  smarter tokeniser for code, would fix it.
- *How would you scale this to millions of documents?* Store vectors in an
  approximate nearest-neighbour index (HNSW, e.g. FAISS or a vector
  database) instead of comparing with every chunk, cache embeddings, and
  add a re-ranking step on the top 50.
- *How would you choose the chunk size?* Treat it as a parameter and
  measure hit@5 on the evaluation set for several sizes, the same way the
  movie recommender tunes its settings on a validation set.
