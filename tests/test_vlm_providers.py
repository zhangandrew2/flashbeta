"""The Claude and GPT adapters, run through the real SDKs against a local stand-in server.

Nothing here reaches the internet or spends money: each SDK is pointed at a server on
127.0.0.1 that records the request and answers with a canned response.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import openai
import pytest

from flashbeta.errors import FlashbetaError
from flashbeta.vlm import claude, gpt
from flashbeta.vlm.task import SCHEMA, parse_answer

ANSWER = json.dumps(
    {
        "lit_holds": [{"hold": "D5", "role": "start"}, {"hold": "F13", "role": "finish"}],
        "left_start": "D5",
        "right_start": "D5",
        "moves": [{"hand": "R", "hold": "F13"}],
    }
)


@pytest.fixture
def stand_in():
    """A local server that records requests and replies with whatever the test sets."""
    seen = {"requests": [], "reply": {}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen["requests"].append(
                {"path": self.path, "headers": dict(self.headers), "body": json.loads(body)}
            )
            payload = json.dumps(seen["reply"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    yield seen
    server.shutdown()
    server.server_close()


def claude_reply(text=ANSWER, stop="end_turn", model="claude-opus-5-5", iterations=None):
    usage = {"input_tokens": 1500, "output_tokens": 300}
    if iterations is not None:
        usage["iterations"] = iterations
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": text},
        ],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": usage,
    }


def test_claude_sends_the_photo_schema_effort_and_fallbacks(stand_in):
    stand_in["reply"] = claude_reply()
    api = anthropic.Anthropic(api_key="test-key", base_url=stand_in["url"], max_retries=0)
    reply = claude.ask(api, "claude-opus-5-5", "medium", b"\xff\xd8jpeg", "the question")
    request = stand_in["requests"][0]
    body = request["body"]
    assert request["path"].startswith("/v1/messages")
    assert claude.FALLBACK_BETA in request["headers"].get("anthropic-beta", "")
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert body["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    image, text = body["messages"][0]["content"]
    assert image["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "/9hqcGVn"}
    assert text == {"type": "text", "text": "the question"}
    assert (reply.input_tokens, reply.output_tokens, reply.stop) == (1500, 300, "")
    assert parse_answer(reply.text).moves[0].hold == "F13"


@pytest.mark.parametrize(
    ("response", "stop"),
    [
        (claude_reply(text="", stop="refusal"), "refusal"),
        (claude_reply(stop="max_tokens"), "max_tokens"),
        (claude_reply(model="claude-opus-4-8"), "fallback"),
        (
            claude_reply(
                iterations=[{"type": "fallback_message", "input_tokens": 1, "output_tokens": 1}]
            ),
            "fallback",
        ),
    ],
)
def test_claude_marks_answers_that_are_not_the_models_own(stand_in, response, stop):
    stand_in["reply"] = response
    api = anthropic.Anthropic(api_key="test-key", base_url=stand_in["url"], max_retries=0)
    assert claude.ask(api, "claude-opus-5-5", "medium", b"jpeg", "q").stop == stop


def gpt_reply(text=ANSWER, status="completed"):
    content = [{"type": "output_text", "text": text, "annotations": []}] if text else []
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "gpt-6.2-astra",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": content,
            }
        ],
        "usage": {
            "input_tokens": 1200,
            "output_tokens": 250,
            "total_tokens": 1450,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 100},
        },
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def test_gpt_sends_the_photo_schema_and_effort(stand_in):
    stand_in["reply"] = gpt_reply()
    api = openai.OpenAI(api_key="test-key", base_url=stand_in["url"] + "/v1", max_retries=0)
    reply = gpt.ask(api, "gpt-6.2-astra", "medium", b"\xff\xd8jpeg", "the question")
    body = stand_in["requests"][0]["body"]
    assert stand_in["requests"][0]["path"] == "/v1/responses"
    assert body["model"] == "gpt-6.2-astra"
    assert body["reasoning"] == {"effort": "medium"}
    assert body["text"]["format"] == {
        "type": "json_schema",
        "name": "beta",
        "schema": SCHEMA,
        "strict": True,
    }
    image, text = body["input"][0]["content"]
    assert image == {"type": "input_image", "image_url": "data:image/jpeg;base64,/9hqcGVn"}
    assert text == {"type": "input_text", "text": "the question"}
    assert (reply.input_tokens, reply.output_tokens, reply.stop) == (1200, 250, "")
    assert parse_answer(reply.text).moves[0].hold == "F13"


@pytest.mark.parametrize(
    ("response", "stop"),
    [(gpt_reply(status="incomplete"), "max_tokens"), (gpt_reply(text=""), "refusal")],
)
def test_gpt_marks_unusable_answers(stand_in, response, stop):
    stand_in["reply"] = response
    api = openai.OpenAI(api_key="test-key", base_url=stand_in["url"] + "/v1", max_retries=0)
    assert gpt.ask(api, "gpt-6.2-astra", "medium", b"jpeg", "q").stop == stop


@pytest.mark.parametrize(
    ("provider", "variable"), [(claude, "ANTHROPIC_API_KEY"), (gpt, "OPENAI_API_KEY")]
)
def test_a_missing_key_is_explained_and_no_other_login_is_used(monkeypatch, provider, variable):
    monkeypatch.delenv(variable, raising=False)
    with pytest.raises(FlashbetaError, match=f"Set {variable}"):
        provider.client()
