import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.martllm import MARTLLM_DEFAULT_BASE_URL, ChatMartLLM


class Answer(BaseModel):
    value: str


class FakeMartLLM:
    """httpx transport standing in for api.martllm.com (no network)."""

    def __init__(self, supported_parameters=None, reject_format=False):
        self.supported_parameters = supported_parameters
        self.reject_format = reject_format
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            entry = {"id": "deepseek/deepseek-v3.1", "object": "model"}
            if self.supported_parameters is not None:
                entry["supported_parameters"] = self.supported_parameters
            return httpx.Response(200, json={"object": "list", "data": [entry]})
        body = json.loads(request.content)
        if body.get("response_format") and self.reject_format:
            return httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
        content = json.dumps({"value": "v"}) if body.get("response_format") else "plain"
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })

    def chat_bodies(self):
        return [json.loads(r.content) for r in self.requests if r.method == "POST"]


def engine(server, **kwargs):
    with patch.dict(os.environ, {"MARTLLM_API_KEY": "k"}):
        return ChatMartLLM("martllm/deepseek/deepseek-v3.1", http_client=server.client(), **kwargs)


class MartLLMEngineTests(unittest.TestCase):
    def test_factory_routes_martllm_prefix(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "k"}):
            llm = create_llm_engine("martllm/deepseek/deepseek-v3.1")
        self.assertIsInstance(llm, ChatMartLLM)
        self.assertEqual(llm.model_string, "deepseek/deepseek-v3.1")
        self.assertEqual(llm.base_url, MARTLLM_DEFAULT_BASE_URL)
        self.assertEqual(llm.client.max_retries, 0)

    def test_missing_key_is_reported(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MARTLLM_API_KEY"):
                ChatMartLLM("martllm/deepseek/deepseek-v3.1")

    def test_base_url_override(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "k", "MARTLLM_API_BASE": "http://localhost:9/v1"}):
            llm = ChatMartLLM("martllm/deepseek/deepseek-v3.1")
        self.assertEqual(llm.base_url, "http://localhost:9/v1")

    def test_plain_request_sends_model_without_prefix_once(self):
        server = FakeMartLLM()
        self.assertEqual(engine(server).generate("q"), "plain")
        bodies = server.chat_bodies()
        self.assertEqual(len(bodies), 1)
        self.assertEqual(bodies[0]["model"], "deepseek/deepseek-v3.1")

    def test_structured_output(self):
        server = FakeMartLLM()
        self.assertEqual(engine(server).generate("q", response_format=Answer), Answer(value="v"))

    def test_generic_400_falls_back_when_catalog_lacks_structured_outputs(self):
        server = FakeMartLLM(supported_parameters=["max_tokens", "temperature"], reject_format=True)
        self.assertEqual(engine(server).generate("q", response_format=Answer), "plain")

    def test_generic_400_is_raised_when_catalog_lists_structured_outputs(self):
        server = FakeMartLLM(supported_parameters=["response_format", "structured_outputs"], reject_format=True)
        with self.assertRaises(Exception):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.chat_bodies()), 1)

    def test_cache_file_is_named_for_martllm(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.martllm.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            llm = engine(FakeMartLLM(), use_cache=True)
        self.assertTrue(llm.cache_path.endswith("cache_martllm_deepseek_deepseek-v3.1.db"))


if __name__ == "__main__":
    unittest.main()
