import json
from types import SimpleNamespace

import anthropic
import httpx2

from notes_assistant.answer import answer_question, build_request, parse_response
from notes_assistant.documents import Chunk

CHUNKS = [
    Chunk("a#p1-0", "lecture1.pdf", "page 1", "Merge sort runs in O(n log n) time."),
    Chunk("b#p3-0", "lecture2.pdf", "page 3", "Bubble sort runs in O(n^2) time."),
]


def test_request_sends_one_cited_document_per_chunk_then_the_question():
    request = build_request("How fast is merge sort?", CHUNKS)
    content = request["messages"][0]["content"]
    assert [block["type"] for block in content] == ["document", "document", "text"]
    assert content[0]["title"] == "lecture1.pdf, page 1"
    assert content[0]["citations"] == {"enabled": True}
    assert content[-1]["text"] == "How fast is merge sort?"


def response_with_citations():
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="text", text="Merge sort is ", citations=None),
            SimpleNamespace(
                type="text",
                text="O(n log n).",
                citations=[SimpleNamespace(document_index=0, cited_text="Merge sort runs in O(n log n) time.")],
            ),
        ],
    )


def test_parse_joins_text_and_maps_citations_to_chunks():
    answer = parse_response(response_with_citations(), CHUNKS)
    assert answer.text == "Merge sort is O(n log n)."
    assert answer.sources == [CHUNKS[0]]
    assert answer.quotes == [(CHUNKS[0], "Merge sort runs in O(n log n) time.")]


def test_refusal_is_reported_plainly():
    answer = parse_response(SimpleNamespace(stop_reason="refusal", content=[]), CHUNKS)
    assert "declined" in answer.text and answer.sources == []


def test_no_chunks_means_no_api_call():
    class ExplodingClient:
        @property
        def beta(self):
            raise AssertionError("should not call the API")

    assert "Nothing in your notes" in answer_question("q", [], client=ExplodingClient()).text


def test_end_to_end_through_the_real_sdk_with_a_mocked_http_layer():
    """Runs the real Anthropic SDK, but intercepts the HTTP request, so the
    test checks the SDK accepts our parameters and parses a citations
    response, without needing an API key or network."""
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta")
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "content": [{
                "type": "text", "text": "Bubble sort is quadratic.",
                "citations": [{
                    "type": "char_location", "document_index": 1, "document_title": "lecture2.pdf, page 3",
                    "cited_text": "Bubble sort runs in O(n^2) time.", "start_char_index": 0, "end_char_index": 32,
                }],
            }],
        })

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    answer = answer_question("How fast is bubble sort?", CHUNKS, client=client)

    assert answer.text == "Bubble sort is quadratic."
    assert answer.sources == [CHUNKS[1]]
    assert seen["body"]["model"] == "claude-opus-5-5"
    assert seen["body"]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
