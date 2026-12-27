import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
import openai
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.trustedrouter import TRUSTEDROUTER_DEFAULT_BASE_URL, ChatTrustedRouter


MODEL = "deepseek/deepseek-v4-flash"


class Answer(BaseModel):
    value: str


class FakeTrustedRouter:
    """httpx transport standing in for api.trustedrouter.com (no network)."""

    def __init__(self, supported_parameters=None, reject_format=False, text_answer="plain",
                 finish_reason="stop"):
        self.supported_parameters = supported_parameters
        self.reject_format = reject_format
        self.text_answer = text_answer
        self.finish_reason = finish_reason
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            # The fields this engine reads, plus neighbours, as in the live catalog.
            entry = {
                "id": MODEL,
                "name": "DeepSeek: DeepSeek V4 Flash 0423",
                "created": 0,
                "context_length": 1048576,
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            }
            if self.supported_parameters is not None:
                entry["supported_parameters"] = self.supported_parameters
            return httpx.Response(200, json={"data": [entry]})
        body = json.loads(request.content)
        if body.get("response_format") and self.reject_format:
            return httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
        content = json.dumps({"value": "v"}) if body.get("response_format") else self.text_answer
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": self.finish_reason,
                         "message": {"role": "assistant", "content": content}}],
        })

    def chat_requests(self):
        return [r for r in self.requests if r.method == "POST"]


def engine(server, env=None, **kwargs):
    with patch.dict(os.environ, {"TRUSTEDROUTER_API_KEY": "k", **(env or {})}):
        return ChatTrustedRouter(f"trustedrouter/{MODEL}", http_client=server.client(), **kwargs)


class TrustedRouterEngineTests(unittest.TestCase):
    def test_factory_routes_trustedrouter_prefix(self):
        # The vendor part of the id must not send the model to another engine.
        for model_id in (MODEL, "openai/gpt-4o", "anthropic/claude-sonnet-4.6"):
            with self.subTest(model_id=model_id), patch.dict(os.environ, {"TRUSTEDROUTER_API_KEY": "k"}):
                llm = create_llm_engine(f"trustedrouter/{model_id}")
                self.assertIsInstance(llm, ChatTrustedRouter)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, TRUSTEDROUTER_DEFAULT_BASE_URL)
                self.assertEqual(llm.client.max_retries, 0)

    def test_trustedrouter_own_ids_keep_their_vendor(self):
        with patch.dict(os.environ, {"TRUSTEDROUTER_API_KEY": "k"}):
            for model_string in ("trustedrouter/auto", "trustedrouter/trustedrouter/auto"):
                with self.subTest(model_string=model_string):
                    self.assertEqual(create_llm_engine(model_string).model_string, "trustedrouter/auto")

    def test_missing_key_is_reported(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "other"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TRUSTEDROUTER_API_KEY"):
                ChatTrustedRouter(f"trustedrouter/{MODEL}")

    def test_base_url_override(self):
        with patch.dict(os.environ, {"TRUSTEDROUTER_API_KEY": "k",
                                     "TRUSTEDROUTER_API_BASE": "http://localhost:9/v1"}):
            llm = ChatTrustedRouter(f"trustedrouter/{MODEL}")
        self.assertEqual(llm.base_url, "http://localhost:9/v1")

    def test_plain_request(self):
        server = FakeTrustedRouter()
        llm = engine(server, env={"OPENAI_ORG_ID": "org-x", "OPENAI_PROJECT_ID": "proj-x"},
                     default_headers={"X-Extra": "1"})
        self.assertEqual(llm.generate("q"), "plain")
        (request,) = server.chat_requests()
        self.assertEqual(str(request.url), "https://api.trustedrouter.com/v1/chat/completions")
        self.assertEqual(json.loads(request.content)["model"], MODEL)
        self.assertEqual(request.headers["authorization"], "Bearer k")
        self.assertEqual(request.headers["x-title"], "OctoTools")
        self.assertEqual(request.headers["x-extra"], "1")
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)

    def test_explicit_organization_is_kept(self):
        llm = engine(FakeTrustedRouter(), organization="org-explicit")
        self.assertEqual(llm.client.organization, "org-explicit")

    def test_structured_output(self):
        server = FakeTrustedRouter()
        self.assertEqual(engine(server).generate("q", response_format=Answer), Answer(value="v"))

    def test_generic_400_falls_back_when_catalog_lacks_structured_outputs(self):
        server = FakeTrustedRouter(supported_parameters=["max_tokens", "temperature"], reject_format=True,
                                   text_answer='{"value": "v"}')
        self.assertEqual(engine(server).generate("q", response_format=Answer), Answer(value="v"))

    def test_generic_400_is_raised_when_catalog_lists_structured_outputs(self):
        server = FakeTrustedRouter(supported_parameters=["structured_outputs", "response_format"],
                                   reject_format=True)
        with self.assertRaises(openai.BadRequestError):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.chat_requests()), 1)

    def test_cut_reply_raises_and_only_whole_replies_are_cached(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.trustedrouter.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeTrustedRouter(finish_reason="length")
            llm = engine(server, use_cache=True)
            self.assertTrue(llm.cache_path.endswith("cache_trustedrouter_deepseek_deepseek-v4-flash.db"))
            with self.assertRaises(openai.LengthFinishReasonError):
                llm.generate("q")
            self.assertEqual(list(llm.cache.iterkeys()), [])
            server.finish_reason = "stop"
            self.assertEqual(llm.generate("q"), "plain")
            self.assertEqual(llm.generate("q"), "plain")  # cache hit
            self.assertEqual(len(server.chat_requests()), 2)
            llm.cache.close()


if __name__ == "__main__":
    unittest.main()
