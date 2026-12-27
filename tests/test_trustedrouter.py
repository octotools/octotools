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
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    sdk = functools.partial(openai.OpenAI, http_client=server.client())
    with patch.dict(os.environ, {"TRUSTEDROUTER_API_KEY": "k", **(env or {})}), patch(
        "octotools.engine.trustedrouter.OpenAI", sdk if "http_client" not in kwargs else openai.OpenAI
    ):
        return ChatTrustedRouter(f"trustedrouter/{MODEL}", **kwargs)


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

    def cached_answers(self, cache_dir, *configurations):
        """How many requests each configuration made, all on one cache directory."""
        counts = []
        for configuration in configurations:
            server = FakeTrustedRouter()
            with patch("octotools.engine.trustedrouter.platformdirs.user_cache_dir", return_value=cache_dir):
                llm = engine(server, use_cache=True, **configuration)
            self.assertEqual(llm.generate("q"), "plain")
            counts.append(len(server.chat_requests()))
            llm.cache.close()
        for file in Path(cache_dir).rglob("*"):
            if file.is_file():
                self.assertNotIn(b"secret", file.read_bytes())
        return counts

    def test_same_configuration_shares_the_cache(self):
        same = {"env": {"TRUSTEDROUTER_API_KEY": "secret-1"}, "organization": "secret-org",
                "project": "secret-proj", "default_headers": {"X-Route": "secret-a"}}
        with tempfile.TemporaryDirectory() as cache_dir:
            self.assertEqual(self.cached_answers(cache_dir, same, dict(same)), [1, 0])

    def test_header_order_and_case_do_not_split_the_cache(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            self.assertEqual(self.cached_answers(
                cache_dir,
                {"default_headers": {"X-Route": "a", "X-Extra": "1"}},
                {"default_headers": {"x-extra": "1", "x-route": "a"}},
            ), [1, 0])

    def test_another_client_does_not_get_the_cached_answer(self):
        others = {
            "api key": {"env": {"TRUSTEDROUTER_API_KEY": "secret-2"}},
            "organization": {"organization": "secret-org"},
            "project": {"project": "secret-proj"},
            "routing header": {"default_headers": {"X-Route": "secret-b"}},
            "title": {"default_headers": {"x-title": "custom-app"}},
            "query": {"default_query": {"route": "secret-b"}},
            "address": {"env": {"TRUSTEDROUTER_API_BASE": "https://user:secret@example.test/v1"}},
            "user agent": {"default_headers": {"User-Agent": "secret-agent"}},
        }
        for name, other in others.items():
            with self.subTest(changed=name), tempfile.TemporaryDirectory() as cache_dir:
                self.assertEqual(self.cached_answers(cache_dir, {}, other, {}, other), [1, 1, 0, 0])

    def test_a_changed_client_is_noticed_after_construction(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.trustedrouter.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeTrustedRouter()
            llm = engine(server, use_cache=True)
            llm.generate("q")
            llm.client.api_key = "another"
            llm.generate("q")
            self.assertEqual(len(server.chat_requests()), 2)
            llm.cache.close()

    def test_no_cache_for_a_client_that_cannot_be_read(self):
        # Credentials, cookies and hooks of a caller's httpx client, or a client put in later.
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.trustedrouter.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeTrustedRouter()
            for user in ("a", "b"):
                llm = engine(server, use_cache=True, http_client=httpx.Client(
                    transport=httpx.MockTransport(server), auth=(user, "secret")))
                self.assertEqual(llm.generate("q"), "plain")
                self.assertEqual(list(llm.cache.iterkeys()), [])
                llm.cache.close()
            self.assertEqual(len(server.chat_requests()), 2)
            llm = engine(server, use_cache=True)
            llm.generate("q")
            llm.client = llm.client.with_options(http_client=server.client())
            llm.generate("q")
            self.assertEqual(len(server.chat_requests()), 4)
            llm.cache.close()

    def test_values_are_told_apart_as_they_are_sent(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            self.assertEqual(self.cached_answers(
                cache_dir, {"default_query": {"route": True}}, {"default_query": {"route": "True"}},
                {"default_headers": {"X-Route": b"a"}}, {"default_headers": {"X-Route": b"b"}}), [1, 1, 1, 1])

    def test_query_of_one_call_is_kept_apart_and_off_the_disk(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.trustedrouter.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeTrustedRouter()
            llm = engine(server, use_cache=True)
            for token in ("secret-1", "secret-2", "secret-1"):
                llm.generate("q", extra_query={"token": token})
            self.assertEqual(len(server.chat_requests()), 2)
            llm.cache.close()
            for file in Path(cache_dir).rglob("*"):
                if file.is_file():
                    self.assertNotIn(b"secret", file.read_bytes())

    def test_one_title_reaches_the_server(self):
        for default, extra, want in (
            (None, None, "OctoTools"),
            ({"x-title": "custom-app"}, None, "custom-app"),
            ({"X-TITLE": "custom-app"}, None, "custom-app"),
            (None, {"x-title": "one-call"}, "one-call"),
            ({"x-title": "custom-app"}, {"X-Title": "one-call"}, "one-call"),
            ({"X-Title": "first", "x-title": "second"}, None, "second"),
            (None, {"X-Title": "first", "x-title": "second"}, "second"),
        ):
            with self.subTest(default=default, extra=extra):
                server = FakeTrustedRouter()
                llm = engine(server, default_headers=default)
                llm.generate("q", **({"extra_headers": extra} if extra else {}))
                (request,) = server.chat_requests()
                self.assertEqual(request.headers.get_list("x-title"), [want])

    def test_one_authorization_reaches_the_server(self):
        server = FakeTrustedRouter()
        engine(server, default_headers={"authorization": "Bearer mine"}).generate("q")
        (request,) = server.chat_requests()
        self.assertEqual(request.headers.get_list("authorization"), ["Bearer mine"])

    def test_every_header_of_the_sdk_can_be_replaced_in_lowercase(self):
        for name in engine(FakeTrustedRouter()).client.default_headers:
            with self.subTest(name):
                server = FakeTrustedRouter()
                engine(server, default_headers={name.lower(): "mine"}).generate("q")
                (request,) = server.chat_requests()
                self.assertEqual(request.headers.get_list(name), ["mine"])


if __name__ == "__main__":
    unittest.main()
