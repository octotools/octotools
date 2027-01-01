import contextlib
import functools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import openai
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.infer import INFER_DEFAULT_BASE_URL, ChatInfer


MODEL = "infer/grok-4.7:low-cost"


class Answer(BaseModel):
    value: str


class FakeInfer:
    """httpx transport standing in for infer.flow7.org (no network)."""

    def __init__(self, reject_format=False, text_answer="plain", finish_reason="stop"):
        self.reject_format = reject_format
        self.text_answer = text_answer
        self.finish_reason = finish_reason
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            # Infer's /models lists ids without supported_parameters.
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "infer"},
            ]})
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


@contextlib.contextmanager
def default_env(env):
    """``env`` set, and no ``INFER_API_BASE`` from the caller's shell."""
    with patch.dict(os.environ, env):
        os.environ.pop("INFER_API_BASE", None)
        if "INFER_API_BASE" in env:
            os.environ["INFER_API_BASE"] = env["INFER_API_BASE"]
        yield


def engine(server, env=None, **kwargs):
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    sdk = functools.partial(openai.OpenAI, http_client=server.client())
    with default_env({"INFER_API_KEY": "k", **(env or {})}), patch(
        "octotools.engine.infer.OpenAI", sdk if "http_client" not in kwargs else openai.OpenAI
    ):
        return ChatInfer(MODEL, **kwargs)


class InferEngineTests(unittest.TestCase):
    def test_factory_routes_infer_prefix(self):
        # Model names inside the id must not send it to the OpenAI, Anthropic or Grok engines.
        for model_id in (MODEL, "infer/gpt-6.3-astra:low-cost", "infer/claude-sonnet-5-6:official",
                         "infer/gemini-3.8-flash:balanced"):
            with self.subTest(model_id=model_id), default_env({"INFER_API_KEY": "k"}):
                llm = create_llm_engine(model_id)
                self.assertIsInstance(llm, ChatInfer)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, INFER_DEFAULT_BASE_URL)
                self.assertEqual(llm.client.max_retries, 0)

    def test_missing_key_is_reported(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "other"}, clear=True):
            with self.assertRaisesRegex(ValueError, "INFER_API_KEY"):
                ChatInfer(MODEL)

    def test_blank_key_is_reported(self):
        for key in ("", "   ", "\n"):
            with self.subTest(key=key), patch.dict(os.environ, {"INFER_API_KEY": key}):
                with self.assertRaisesRegex(ValueError, "INFER_API_KEY"):
                    ChatInfer(MODEL)

    def test_key_is_stripped(self):
        server = FakeInfer()
        engine(server, env={"INFER_API_KEY": "  k\n"}).generate("q")
        (request,) = server.chat_requests()
        self.assertEqual(request.headers.get_list("authorization"), ["Bearer k"])

    def test_base_url_override(self):
        with patch.dict(os.environ, {"INFER_API_KEY": "k", "INFER_API_BASE": "http://localhost:9/v1"}):
            llm = ChatInfer(MODEL)
        self.assertEqual(llm.base_url, "http://localhost:9/v1")

    def test_plain_request(self):
        server = FakeInfer()
        llm = engine(server, env={"OPENAI_ORG_ID": "org-x", "OPENAI_PROJECT_ID": "proj-x"},
                     default_headers={"X-Extra": "1"})
        self.assertEqual(llm.generate("q"), "plain")
        (request,) = server.chat_requests()
        self.assertEqual(str(request.url), "https://infer.flow7.org/v1/chat/completions")
        self.assertEqual(json.loads(request.content)["model"], MODEL)
        self.assertEqual(request.headers.get_list("authorization"), ["Bearer k"])
        self.assertEqual(request.headers["x-extra"], "1")
        self.assertNotIn("x-title", request.headers)
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)

    def test_one_authorization_reaches_the_server(self):
        server = FakeInfer()
        engine(server, default_headers={"authorization": "Bearer mine"}).generate("q")
        (request,) = server.chat_requests()
        self.assertEqual(request.headers.get_list("authorization"), ["Bearer mine"])

    def test_structured_output(self):
        server = FakeInfer()
        self.assertEqual(engine(server).generate("q", response_format=Answer), Answer(value="v"))

    def test_generic_400_is_raised_without_catalog_metadata(self):
        # /models has no supported_parameters, so a generic 400 is not read as
        # "no structured output" and no second generation request is sent.
        server = FakeInfer(reject_format=True)
        with self.assertRaises(openai.BadRequestError):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.chat_requests()), 1)

    def test_cache_file_name_and_whole_replies_only(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.infer.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeInfer(finish_reason="length")
            llm = engine(server, use_cache=True)
            self.assertEqual(os.path.basename(llm.cache_path), "cache_infer_infer_grok-4.7_low-cost.db")
            with self.assertRaises(openai.LengthFinishReasonError):
                llm.generate("q")
            self.assertEqual(list(llm.cache.iterkeys()), [])
            server.finish_reason = "stop"
            self.assertEqual(llm.generate("q"), "plain")
            self.assertEqual(llm.generate("q"), "plain")  # cache hit
            self.assertEqual(len(server.chat_requests()), 2)
            llm.cache.close()

    def test_another_key_does_not_get_the_cached_answer_and_no_key_is_stored(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            counts = []
            for key in ("secret-1", "secret-2", "secret-1"):
                server = FakeInfer()
                with patch("octotools.engine.infer.platformdirs.user_cache_dir", return_value=cache_dir):
                    llm = engine(server, env={"INFER_API_KEY": key}, use_cache=True)
                self.assertEqual(llm.generate("q"), "plain")
                counts.append(len(server.chat_requests()))
                llm.cache.close()
            self.assertEqual(counts, [1, 1, 0])
            for file in Path(cache_dir).rglob("*"):
                if file.is_file():
                    self.assertNotIn(b"secret", file.read_bytes())

    def test_no_cache_for_a_caller_http_client(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.infer.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeInfer()
            llm = engine(server, use_cache=True, http_client=httpx.Client(transport=httpx.MockTransport(server)))
            llm.generate("q")
            llm.generate("q")
            self.assertEqual(list(llm.cache.iterkeys()), [])
            self.assertEqual(len(server.chat_requests()), 2)
            llm.cache.close()


if __name__ == "__main__":
    unittest.main()
