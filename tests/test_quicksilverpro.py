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
from octotools.engine.quicksilverpro import QUICKSILVERPRO_DEFAULT_BASE_URL, ChatQuickSilverPro


MODEL = "deepseek-v4.1-flash-1214"


class Answer(BaseModel):
    value: str


class FakeQuickSilverPro:
    """httpx transport standing in for api.quicksilverpro.io (no network)."""

    def __init__(self, format_error=None, text_answer="plain"):
        self.format_error = format_error
        self.text_answer = text_answer
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        body = json.loads(request.content)
        if body.get("response_format") and self.format_error:
            return httpx.Response(400, json={"error": {"message": self.format_error, "type": "invalid_request_error"}})
        content = json.dumps({"value": "v"}) if body.get("response_format") else self.text_answer
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })


@contextlib.contextmanager
def quicksilverpro_env(**env):
    """``env`` set, and no ``QUICKSILVERPRO_API_BASE`` from the caller's shell."""
    with patch.dict(os.environ, {"QUICKSILVERPRO_API_KEY": "k", **env}):
        if "QUICKSILVERPRO_API_BASE" not in env:
            os.environ.pop("QUICKSILVERPRO_API_BASE", None)
        yield


def engine(server, **kwargs):
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    sdk = functools.partial(openai.OpenAI, http_client=server.client())
    with quicksilverpro_env(OPENAI_ORG_ID="org-x", OPENAI_PROJECT_ID="proj-x"), patch(
        "octotools.engine.quicksilverpro.OpenAI", sdk
    ):
        return ChatQuickSilverPro(f"quicksilverpro/{MODEL}", **kwargs)


class QuickSilverProEngineTests(unittest.TestCase):
    def test_factory_routes_quicksilverpro_prefix(self):
        # A model id such as gpt-* must not send the model to another engine.
        for model_id in (MODEL, "gpt-6.2-sol", "qwen4-max"):
            with self.subTest(model_id=model_id), quicksilverpro_env():
                llm = create_llm_engine(f"quicksilverpro/{model_id}")
                self.assertIsInstance(llm, ChatQuickSilverPro)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, QUICKSILVERPRO_DEFAULT_BASE_URL)

    def test_missing_or_blank_key_is_reported(self):
        for key in ("", "  "):
            with self.subTest(key=key), quicksilverpro_env(QUICKSILVERPRO_API_KEY=key):
                with self.assertRaisesRegex(ValueError, "QUICKSILVERPRO_API_KEY"):
                    ChatQuickSilverPro(f"quicksilverpro/{MODEL}")

    def test_base_url_override(self):
        with quicksilverpro_env(QUICKSILVERPRO_API_BASE="http://localhost:9/v1"):
            self.assertEqual(ChatQuickSilverPro(f"quicksilverpro/{MODEL}").base_url, "http://localhost:9/v1")

    def test_plain_request(self):
        server = FakeQuickSilverPro()
        self.assertEqual(engine(server).generate("q"), "plain")
        (request,) = server.requests
        self.assertEqual(str(request.url), "https://api.quicksilverpro.io/v1/chat/completions")
        self.assertEqual(json.loads(request.content)["model"], MODEL)
        self.assertEqual(request.headers["authorization"], "Bearer k")
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)

    def test_structured_output(self):
        self.assertEqual(engine(FakeQuickSilverPro()).generate("q", response_format=Answer), Answer(value="v"))

    def test_text_fallback_when_the_format_is_rejected(self):
        server = FakeQuickSilverPro(format_error="response_format is not supported", text_answer='{"value": "v"}')
        llm = engine(server)
        self.assertEqual(llm.generate("q", response_format=Answer), Answer(value="v"))
        self.assertEqual(llm.generate("q2", response_format=Answer), Answer(value="v"))
        # The schema is tried once; the fallback and the next prompt go out as plain text.
        sent = ["response_format" in json.loads(request.content) for request in server.requests]
        self.assertEqual(sent, [True, False, False])

    def test_other_errors_are_raised_without_a_second_request(self):
        server = FakeQuickSilverPro(format_error="bad request")
        with self.assertRaises(openai.BadRequestError):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.requests), 1)

    def test_cache_answers_the_second_call(self):
        server = FakeQuickSilverPro()
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.quicksilverpro.platformdirs.user_cache_dir", return_value=root
        ):
            llm = engine(server, use_cache=True)
            self.assertEqual([llm.generate("q"), llm.generate("q")], ["plain", "plain"])
            llm.cache.close()
        self.assertEqual(len(server.requests), 1)


if __name__ == "__main__":
    unittest.main()
