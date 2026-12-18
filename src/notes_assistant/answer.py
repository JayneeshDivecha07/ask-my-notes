"""Answering a question with Claude, grounded in the retrieved chunks.

Each retrieved chunk is sent as a separate "document" with citations
switched on. Claude's reply then comes back split into text blocks, and any
block that relies on a document carries a citation pointing at it (which
document, and the exact text quoted). We map those back to our chunks, so
every claim in the answer links to a file and page or section, and nothing
depends on parsing "[1]"-style markers out of free text.
"""
from dataclasses import dataclass, field

from .documents import Chunk

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = (
    "You answer questions using only the documents provided, which are excerpts "
    "from the user's own notes. If the documents do not contain the answer, say "
    "that the notes don't cover it instead of answering from general knowledge. "
    "Keep answers short: a few sentences."
)


@dataclass
class Answer:
    text: str
    sources: list[Chunk] = field(default_factory=list)  # chunks actually cited, in order
    quotes: list[tuple[Chunk, str]] = field(default_factory=list)  # (chunk, quoted text)


def build_request(question: str, chunks: list[Chunk], model: str = DEFAULT_MODEL) -> dict:
    """The Messages API request: one cited document per chunk, then the question."""
    documents = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": chunk.text},
            "title": chunk.citation(),
            "citations": {"enabled": True},
        }
        for chunk in chunks
    ]
    return {
        "model": model,
        "max_tokens": 2000,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": [*documents, {"type": "text", "text": question}]}],
        # Short factual answers don't need deep reasoning.
        "output_config": {"effort": "low"},
        # If the model declines on safety grounds, let the API retry on a fallback model.
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }


def parse_response(response, chunks: list[Chunk]) -> Answer:
    """Join the text blocks and collect the chunks Claude cited."""
    if response.stop_reason == "refusal":
        return Answer(text="Claude declined to answer this question.")
    parts, sources, quotes = [], [], []
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for citation in getattr(block, "citations", None) or []:
            chunk = chunks[citation.document_index]
            quotes.append((chunk, citation.cited_text))
            if chunk not in sources:
                sources.append(chunk)
    return Answer(text="".join(parts).strip(), sources=sources, quotes=quotes)


def answer_question(question: str, chunks: list[Chunk], client=None, model: str = DEFAULT_MODEL) -> Answer:
    """Ask Claude. `client` defaults to anthropic.Anthropic(), which reads
    ANTHROPIC_API_KEY or an `ant auth login` profile."""
    if not chunks:
        return Answer(text="Nothing in your notes matched this question.")
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    response = client.beta.messages.create(**build_request(question, chunks, model))
    return parse_response(response, chunks)
