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
from octotools.engine.aiapi_network import AIAPI_NETWORK_DEFAULT_BASE_URL, ChatAIAPINetwork


MODEL = "deepseek-v4.1-flash"


class Answer(BaseModel):
    value: str


class FakeAIAPINetwork:
    """httpx transport standing in for api.aiapi.network (no network)."""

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
def aiapi_network_env(**env):
    """``env`` set, and no ``AIAPI_NETWORK_API_BASE`` from the caller's shell."""
    with patch.dict(os.environ, {"AI_API_KEY": "k", **env}):
        if "AIAPI_NETWORK_API_BASE" not in env:
            os.environ.pop("AIAPI_NETWORK_API_BASE", None)
        yield


def engine(server, **kwargs):
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    sdk = functools.partial(openai.OpenAI, http_client=server.client())
    with aiapi_network_env(OPENAI_ORG_ID="org-x", OPENAI_PROJECT_ID="proj-x"), patch(
        "octotools.engine.aiapi_network.OpenAI", sdk
    ):
        return ChatAIAPINetwork(f"aiapi-network/{MODEL}", **kwargs)


class AIAPINetworkEngineTests(unittest.TestCase):
    def test_factory_routes_aiapi_network_prefix(self):
        # A model id such as gpt-* must not send the model to another engine.
        for model_id in (MODEL, "gpt-6.1-terra", "glm-5.3-flash"):
            with self.subTest(model_id=model_id), aiapi_network_env():
                llm = create_llm_engine(f"aiapi-network/{model_id}")
                self.assertIsInstance(llm, ChatAIAPINetwork)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, AIAPI_NETWORK_DEFAULT_BASE_URL)

    def test_missing_or_blank_key_is_reported(self):
        for key in ("", "  "):
            with self.subTest(key=key), aiapi_network_env(AI_API_KEY=key):
                with self.assertRaisesRegex(ValueError, "AI_API_KEY"):
                    ChatAIAPINetwork(f"aiapi-network/{MODEL}")

    def test_base_url_override(self):
        with aiapi_network_env(AIAPI_NETWORK_API_BASE="http://localhost:9/v1"):
            self.assertEqual(ChatAIAPINetwork(f"aiapi-network/{MODEL}").base_url, "http://localhost:9/v1")

    def test_plain_request(self):
        server = FakeAIAPINetwork()
        self.assertEqual(engine(server).generate("q"), "plain")
        (request,) = server.requests
        self.assertEqual(str(request.url), "https://api.aiapi.network/v1/chat/completions")
        self.assertEqual(json.loads(request.content)["model"], MODEL)
        self.assertEqual(request.headers["authorization"], "Bearer k")
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)

    def test_structured_output(self):
        self.assertEqual(engine(FakeAIAPINetwork()).generate("q", response_format=Answer), Answer(value="v"))

    def test_text_fallback_when_the_format_is_rejected(self):
        server = FakeAIAPINetwork(text_answer='{"value": "v"}')
        llm = engine(server)
        llm._structured_unsupported = True
        self.assertEqual(llm.generate("q", response_format=Answer), Answer(value="v"))
        self.assertNotIn("response_format", json.loads(server.requests[-1].content))

    def test_cache_answers_the_second_call(self):
        server = FakeAIAPINetwork()
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aiapi_network.platformdirs.user_cache_dir", return_value=root
        ):
            llm = engine(server, use_cache=True)
            self.assertEqual([llm.generate("q"), llm.generate("q")], ["plain", "plain"])
            llm.cache.close()
        self.assertEqual(len(server.requests), 1)


if __name__ == "__main__":
    unittest.main()
