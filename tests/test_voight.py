import contextlib
import functools
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
import openai
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.voight import VOIGHT_DEFAULT_BASE_URL, ChatVoight


MODEL = "qwen/qwen3.8-27b"


class Answer(BaseModel):
    value: str


class FakeVoight:
    """httpx transport standing in for gateway.voight.xyz (no network)."""

    def __init__(self, reject_format=False, text_answer="plain"):
        self.reject_format = reject_format
        self.text_answer = text_answer
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        body = json.loads(request.content)
        if body.get("response_format") and self.reject_format:
            return httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
        content = json.dumps({"value": "v"}) if body.get("response_format") else self.text_answer
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })


@contextlib.contextmanager
def voight_env(**env):
    """``env`` set, and no ``VOIGHT_API_BASE`` from the caller's shell."""
    with patch.dict(os.environ, {"VOIGHT_API_KEY": "k", **env}):
        if "VOIGHT_API_BASE" not in env:
            os.environ.pop("VOIGHT_API_BASE", None)
        yield


def engine(server, **kwargs):
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    sdk = functools.partial(openai.OpenAI, http_client=server.client())
    with voight_env(OPENAI_ORG_ID="org-x", OPENAI_PROJECT_ID="proj-x"), patch(
        "octotools.engine.voight.OpenAI", sdk
    ):
        return ChatVoight(f"voight/{MODEL}", **kwargs)


class VoightEngineTests(unittest.TestCase):
    def test_factory_routes_voight_prefix(self):
        # The vendor part of the id must not send the model to another engine.
        for model_id in (MODEL, "openai/gpt-oss-20b", "z-ai/glm-5.3-flash"):
            with self.subTest(model_id=model_id), voight_env():
                llm = create_llm_engine(f"voight/{model_id}")
                self.assertIsInstance(llm, ChatVoight)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, VOIGHT_DEFAULT_BASE_URL)

    def test_missing_or_blank_key_is_reported(self):
        for key in ("", "  "):
            with self.subTest(key=key), voight_env(VOIGHT_API_KEY=key):
                with self.assertRaisesRegex(ValueError, "VOIGHT_API_KEY"):
                    ChatVoight(f"voight/{MODEL}")

    def test_base_url_override(self):
        with voight_env(VOIGHT_API_BASE="http://localhost:9/v1"):
            self.assertEqual(ChatVoight(f"voight/{MODEL}").base_url, "http://localhost:9/v1")

    def test_plain_request(self):
        server = FakeVoight()
        self.assertEqual(engine(server).generate("q"), "plain")
        (request,) = server.requests
        self.assertEqual(str(request.url), "https://gateway.voight.xyz/v1/chat/completions")
        self.assertEqual(json.loads(request.content)["model"], MODEL)
        self.assertEqual(request.headers["authorization"], "Bearer k")
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)

    def test_structured_output(self):
        self.assertEqual(engine(FakeVoight()).generate("q", response_format=Answer), Answer(value="v"))

    def test_text_fallback_when_the_format_is_rejected(self):
        server = FakeVoight(text_answer='{"value": "v"}')
        llm = engine(server)
        llm._structured_unsupported = True
        self.assertEqual(llm.generate("q", response_format=Answer), Answer(value="v"))
        self.assertNotIn("response_format", json.loads(server.requests[-1].content))

    def test_cache_answers_the_second_call(self):
        server = FakeVoight()
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.voight.platformdirs.user_cache_dir", return_value=root
        ):
            llm = engine(server, use_cache=True)
            self.assertEqual([llm.generate("q"), llm.generate("q")], ["plain", "plain"])
            llm.cache.close()
        self.assertEqual(len(server.requests), 1)


if __name__ == "__main__":
    unittest.main()
