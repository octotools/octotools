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

from octotools.engine.bf16 import BF16_DEFAULT_BASE_URL, ChatBF16
from octotools.engine.factory import create_llm_engine

MODEL = "deepseek/deepseek-v4.1-flash-uncensored"

LIVE_CONCRETE_MODELS = (
    "deepseek/deepseek-v4.1-flash-uncensored",
    "deepseek/deepseek-v4.1-flash-uncensored-fast",
    "moonshotai/kimi-k3.1-pro-uncensored",
    "qwen/qwen4-35b-a3b-uncensored",
    "zai-org/glm-5.3-flash-uncensored",
    "zai-org/glm-5.3-uncensored",
    "zai-org/glm-5.4-uncensored",
)

LIVE_AUTO_MODELS = (
    "bf16/auto",
    "bf16/auto:fast",
    "bf16/auto:coding",
    "bf16/auto:reasoning",
)


class Answer(BaseModel):
    value: str


class FakeBF16:
    """httpx transport standing in for api.bf16.ai (no network)."""

    def __init__(
        self,
        supported_parameters=None,
        reject_format=False,
        reject_message="bad request",
        reject_status=400,
        text_answer="plain",
        finish_reason="stop",
    ):
        self.supported_parameters = supported_parameters
        self.reject_format = reject_format
        self.reject_message = reject_message
        self.reject_status = reject_status
        self.text_answer = text_answer
        self.finish_reason = finish_reason
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            entry = {
                "id": MODEL,
                "name": "DeepSeek V4.1 Flash 1214 (Uncensored)",
                "created": 0,
                "context_length": 1048576,
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text"],
                },
            }
            if self.supported_parameters is not None:
                entry["supported_parameters"] = self.supported_parameters
            return httpx.Response(200, json={"data": [entry]})
        body = json.loads(request.content)
        if body.get("response_format") and self.reject_format:
            return httpx.Response(
                self.reject_status,
                json={
                    "error": {
                        "message": self.reject_message,
                        "type": "invalid_request_error",
                    }
                },
            )
        content = (
            json.dumps({"value": "v"})
            if body.get("response_format")
            else self.text_answer
        )
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": self.finish_reason,
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            },
        )

    def chat_requests(self):
        return [r for r in self.requests if r.method == "POST"]


@contextlib.contextmanager
def bf16_env(**env):
    """``env`` set, and no ``BF16_API_BASE`` inherited from the caller's shell."""
    with patch.dict(os.environ, {"BF16_API_KEY": "k", **env}):
        if "BF16_API_BASE" not in env:
            os.environ.pop("BF16_API_BASE", None)
        yield


def engine(server, env=None, model_string=f"bf16/{MODEL}", **kwargs):
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    sdk = functools.partial(openai.OpenAI, http_client=server.client())
    with bf16_env(**(env or {})), patch(
        "octotools.engine.bf16.OpenAI",
        sdk if "http_client" not in kwargs else openai.OpenAI,
    ):
        return ChatBF16(model_string, **kwargs)


class BF16EngineTests(unittest.TestCase):
    def test_factory_routes_bf16_prefix(self):
        # Neither vendor names nor substrings like gpt/deepseek-chat may hijack bf16/.
        for model_id in (
            *LIVE_CONCRETE_MODELS,
            "openai/gpt-4o",
            "deepseek/deepseek-chat",
        ):
            with self.subTest(model_id=model_id), bf16_env():
                llm = create_llm_engine(f"bf16/{model_id}")
                self.assertIsInstance(llm, ChatBF16)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, BF16_DEFAULT_BASE_URL)
                self.assertEqual(llm.client.max_retries, 0)

    def test_bf16_auto_routing_ids_keep_their_vendor(self):
        with bf16_env():
            for canonical in LIVE_AUTO_MODELS:
                for model_string in (canonical, f"bf16/{canonical}"):
                    with self.subTest(model_string=model_string):
                        llm = create_llm_engine(model_string)
                        self.assertIsInstance(llm, ChatBF16)
                        self.assertEqual(llm.model_string, canonical)

    def test_auto_route_cache_path_is_windows_safe(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.bf16.platformdirs.user_cache_dir",
            return_value=cache_dir,
        ):
            llm = engine(FakeBF16(), model_string="bf16/auto:coding", use_cache=True)
            self.addCleanup(llm.cache.close)
            self.assertEqual(llm.model_string, "bf16/auto:coding")
            self.assertTrue(llm.cache_path.endswith("cache_bf16_bf16_auto_coding.db"))
            self.assertNotIn(":", Path(llm.cache_path).name)

    def test_missing_or_blank_key_is_reported(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "other"}, clear=True):
            with self.assertRaisesRegex(ValueError, "BF16_API_KEY"):
                ChatBF16(f"bf16/{MODEL}")
        for key in ("", "   "):
            with self.subTest(key=key), bf16_env(BF16_API_KEY=key):
                with self.assertRaisesRegex(ValueError, "BF16_API_KEY"):
                    ChatBF16(f"bf16/{MODEL}")

    def test_empty_or_malformed_model_id_is_rejected(self):
        for bad in ("bf16/", "bf16/   ", "bf16//model", "bf16/vendor/"):
            with self.subTest(model_string=bad), bf16_env():
                with self.assertRaises(ValueError):
                    ChatBF16(bad)

    def test_base_url_override(self):
        with bf16_env(BF16_API_BASE="http://localhost:9/v1"):
            self.assertEqual(
                ChatBF16(f"bf16/{MODEL}").base_url, "http://localhost:9/v1"
            )
        with bf16_env(BF16_API_BASE="   "):
            self.assertEqual(ChatBF16(f"bf16/{MODEL}").base_url, BF16_DEFAULT_BASE_URL)

    def test_max_retries_forced_to_zero(self):
        llm = engine(FakeBF16(), max_retries=3)
        self.assertEqual(llm.client.max_retries, 0)

    def test_plain_request(self):
        server = FakeBF16()
        llm = engine(
            server,
            env={"OPENAI_ORG_ID": "org-x", "OPENAI_PROJECT_ID": "proj-x"},
            default_headers={"X-Extra": "1"},
        )
        self.assertEqual(llm.generate("q"), "plain")
        (request,) = server.chat_requests()
        self.assertEqual(str(request.url), "https://api.bf16.ai/v1/chat/completions")
        self.assertEqual(json.loads(request.content)["model"], MODEL)
        self.assertEqual(request.headers["authorization"], "Bearer k")
        self.assertEqual(request.headers["x-title"], "OctoTools")
        self.assertEqual(request.headers["x-extra"], "1")
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)

    def test_explicit_organization_and_project_are_kept(self):
        llm = engine(
            FakeBF16(), organization="org-explicit", project="proj-explicit"
        )
        self.assertEqual(llm.client.organization, "org-explicit")
        self.assertEqual(llm.client.project, "proj-explicit")

    def test_multimodal_guard_and_image_media_types(self):
        with self.assertRaises(NotImplementedError):
            engine(FakeBF16(), is_multimodal=False).generate(
                [b"\x89PNG\r\n\x1a\npayload", "describe"]
            )

        samples = (
            (b"\x89PNG\r\n\x1a\npayload", "data:image/png;base64,"),
            (b"\xff\xd8\xff\xe0payload", "data:image/jpeg;base64,"),
            (b"RIFF\x00\x00\x00\x00WEBPpayload", "data:image/webp;base64,"),
        )
        for image_bytes, prefix in samples:
            with self.subTest(prefix=prefix):
                server = FakeBF16()
                llm = engine(server, is_multimodal=True)
                self.assertEqual(llm.generate([image_bytes, "describe"]), "plain")
                (request,) = server.chat_requests()
                parts = json.loads(request.content)["messages"][1]["content"]
                self.assertTrue(parts[0]["image_url"]["url"].startswith(prefix))
                self.assertEqual(parts[1], {"type": "text", "text": "describe"})

    def test_structured_output(self):
        server = FakeBF16()
        self.assertEqual(
            engine(server).generate("q", response_format=Answer), Answer(value="v")
        )
        self.assertEqual(len(server.chat_requests()), 1)

    def test_explicit_response_format_rejection_falls_back_and_remembers(self):
        for status in (400, 422):
            with self.subTest(status=status):
                server = FakeBF16(
                    reject_format=True,
                    reject_status=status,
                    reject_message="response_format json_schema is not supported",
                    text_answer='{"value": "v"}',
                )
                llm = engine(server)
                self.assertEqual(
                    llm.generate("q1", response_format=Answer), Answer(value="v")
                )
                first_two = server.chat_requests()
                self.assertEqual(len(first_two), 2)
                self.assertIn("response_format", json.loads(first_two[0].content))
                self.assertNotIn("response_format", json.loads(first_two[1].content))

                # Subsequent prompt goes straight to plain text without probing schema again.
                self.assertEqual(
                    llm.generate("q2", response_format=Answer), Answer(value="v")
                )
                all_requests = server.chat_requests()
                self.assertEqual(len(all_requests), 3)
                self.assertNotIn("response_format", json.loads(all_requests[2].content))

    def test_generic_400_falls_back_when_catalog_lacks_structured_outputs(self):
        server = FakeBF16(
            supported_parameters=["max_tokens", "temperature"],
            reject_format=True,
            text_answer='{"value": "v"}',
        )
        self.assertEqual(
            engine(server).generate("q", response_format=Answer), Answer(value="v")
        )

    def test_generic_400_is_raised_when_catalog_lists_structured_outputs(self):
        server = FakeBF16(
            supported_parameters=["structured_outputs", "response_format"],
            reject_format=True,
        )
        with self.assertRaises(openai.BadRequestError):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.chat_requests()), 1)

    def test_unfinished_replies_raise_and_only_whole_replies_are_cached(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.bf16.platformdirs.user_cache_dir",
            return_value=cache_dir,
        ):
            server = FakeBF16(finish_reason="length")
            llm = engine(server, use_cache=True)
            self.addCleanup(llm.cache.close)
            self.assertTrue(
                llm.cache_path.endswith(
                    "cache_bf16_deepseek_deepseek-v4.1-flash-uncensored.db"
                )
            )
            with self.assertRaises(openai.LengthFinishReasonError):
                llm.generate("q")
            self.assertEqual(list(llm.cache.iterkeys()), [])

            server.finish_reason = "content_filter"
            with self.assertRaises(openai.ContentFilterFinishReasonError):
                llm.generate("q")
            self.assertEqual(list(llm.cache.iterkeys()), [])

            server.finish_reason = "tool_calls"
            with self.assertRaises(ValueError):
                llm.generate("q")
            self.assertEqual(list(llm.cache.iterkeys()), [])

            server.finish_reason = "stop"
            self.assertEqual(llm.generate("q"), "plain")
            self.assertEqual(llm.generate("q"), "plain")  # cache hit
            self.assertEqual(len(server.chat_requests()), 4)

    def cached_answers(self, cache_dir, *configurations):
        """How many requests each configuration made, all on one cache directory."""
        counts = []
        for configuration in configurations:
            server = FakeBF16()
            with patch(
                "octotools.engine.bf16.platformdirs.user_cache_dir",
                return_value=cache_dir,
            ):
                llm = engine(server, use_cache=True, **configuration)
            self.assertEqual(llm.generate("q"), "plain")
            counts.append(len(server.chat_requests()))
            llm.cache.close()
        for file in Path(cache_dir).rglob("*"):
            if file.is_file():
                self.assertNotIn(b"secret", file.read_bytes())
        return counts

    def test_same_configuration_shares_the_cache(self):
        same = {
            "env": {"BF16_API_KEY": "secret-1"},
            "organization": "secret-org",
            "project": "secret-proj",
            "default_headers": {"X-Route": "secret-a"},
        }
        with tempfile.TemporaryDirectory() as cache_dir:
            self.assertEqual(self.cached_answers(cache_dir, same, dict(same)), [1, 0])

    def test_header_order_and_case_do_not_split_the_cache(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            self.assertEqual(
                self.cached_answers(
                    cache_dir,
                    {"default_headers": {"X-Route": "a", "X-Extra": "1"}},
                    {"default_headers": {"x-extra": "1", "x-route": "a"}},
                ),
                [1, 0],
            )

    def test_another_client_does_not_get_the_cached_answer(self):
        others = {
            "api key": {"env": {"BF16_API_KEY": "secret-2"}},
            "organization": {"organization": "secret-org"},
            "project": {"project": "secret-proj"},
            "routing header": {"default_headers": {"X-Route": "secret-b"}},
            "title": {"default_headers": {"x-title": "custom-app"}},
            "query": {"default_query": {"route": "secret-b"}},
            "address": {
                "env": {"BF16_API_BASE": "https://user:secret@example.test/v1"}
            },
            "user agent": {"default_headers": {"User-Agent": "secret-agent"}},
        }
        for name, other in others.items():
            with self.subTest(changed=name), tempfile.TemporaryDirectory() as cache_dir:
                self.assertEqual(
                    self.cached_answers(cache_dir, {}, other, {}, other), [1, 1, 0, 0]
                )

    def test_a_changed_client_is_noticed_after_construction(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.bf16.platformdirs.user_cache_dir",
            return_value=cache_dir,
        ):
            server = FakeBF16()
            llm = engine(server, use_cache=True)
            llm.generate("q")
            llm.client.api_key = "another"
            llm.generate("q")
            self.assertEqual(len(server.chat_requests()), 2)
            llm.cache.close()

    def test_no_cache_for_a_client_that_cannot_be_read(self):
        # Credentials, cookies and hooks of a caller's httpx client, or a client put in later.
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.bf16.platformdirs.user_cache_dir",
            return_value=cache_dir,
        ):
            server = FakeBF16()
            for user in ("a", "b"):
                llm = engine(
                    server,
                    use_cache=True,
                    http_client=httpx.Client(
                        transport=httpx.MockTransport(server), auth=(user, "secret")
                    ),
                )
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
            self.assertEqual(
                self.cached_answers(
                    cache_dir,
                    {"default_query": {"route": True}},
                    {"default_query": {"route": "True"}},
                    {"default_headers": {"X-Route": b"a"}},
                    {"default_headers": {"X-Route": b"b"}},
                ),
                [1, 1, 1, 1],
            )

    def test_query_of_one_call_is_kept_apart_and_off_the_disk(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.bf16.platformdirs.user_cache_dir",
            return_value=cache_dir,
        ):
            server = FakeBF16()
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
                server = FakeBF16()
                llm = engine(server, default_headers=default)
                llm.generate("q", **({"extra_headers": extra} if extra else {}))
                (request,) = server.chat_requests()
                self.assertEqual(request.headers.get_list("x-title"), [want])

    def test_one_authorization_reaches_the_server(self):
        server = FakeBF16()
        engine(server, default_headers={"authorization": "Bearer mine"}).generate("q")
        (request,) = server.chat_requests()
        self.assertEqual(request.headers.get_list("authorization"), ["Bearer mine"])

    def test_every_header_of_the_sdk_can_be_replaced_in_lowercase(self):
        for name in engine(FakeBF16()).client.default_headers:
            with self.subTest(name):
                server = FakeBF16()
                engine(server, default_headers={name.lower(): "mine"}).generate("q")
                (request,) = server.chat_requests()
                self.assertEqual(request.headers.get_list(name), ["mine"])


if __name__ == "__main__":
    unittest.main()
