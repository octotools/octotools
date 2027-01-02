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
from octotools.engine.gmicloud import GMICLOUD_DEFAULT_BASE_URL, ChatGMICloud
from octotools.models.formatters import NextStep

MODEL = "deepseek-ai/DeepSeek-V4-Flash"
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


class Answer(BaseModel):
    value: str


class FakeGMICloud:
    """httpx transport standing in for api.gmi-serving.com (no network)."""

    def __init__(self, content="plain", finish_reason="stop", status=200):
        self.content = content
        self.finish_reason = finish_reason
        self.status = status
        self.requests = []
        self.bodies = []

    def sdk(self):
        client = httpx.Client(transport=httpx.MockTransport(self))
        return functools.partial(openai.OpenAI, http_client=client)

    def __call__(self, request):
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "no"}})
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": self.finish_reason,
                        "message": {"role": "assistant", "content": self.content},
                    }
                ],
            },
        )


@contextlib.contextmanager
def gmicloud_env(**env):
    """``env`` set, and no ``GMI_API_BASE`` from the caller's shell."""
    with patch.dict(os.environ, {"GMI_API_KEY": "k", **env}):
        if "GMI_API_BASE" not in env:
            os.environ.pop("GMI_API_BASE", None)
        yield


def engine(server, model=MODEL, **kwargs):
    """An engine whose SDK client talks to ``server``, as if it had made its own httpx client."""
    with (
        gmicloud_env(OPENAI_ORG_ID="org-x", OPENAI_PROJECT_ID="proj-x"),
        patch("octotools.engine.gmicloud.OpenAI", server.sdk()),
    ):
        return create_llm_engine(
            f"gmicloud/{model}", **{"is_multimodal": False, **kwargs}
        )


class GMICloudEngineTests(unittest.TestCase):
    def test_factory_routes_gmicloud_prefix(self):
        # Ids containing gpt, claude or gemini must not go to another engine.
        for model_id in (
            MODEL,
            "openai/gpt-6-sol",
            "anthropic/claude-sonnet-4.6",
            "google/gemini-3.5-flash",
        ):
            with self.subTest(model_id=model_id), gmicloud_env():
                llm = create_llm_engine(f"gmicloud/{model_id}")
                self.assertIsInstance(llm, ChatGMICloud)
                self.assertEqual(llm.model_string, model_id)
                self.assertEqual(llm.base_url, GMICLOUD_DEFAULT_BASE_URL)

    def test_missing_or_blank_key_is_reported(self):
        for key in ("", "  "):
            with self.subTest(key=key), gmicloud_env(GMI_API_KEY=key):
                with self.assertRaisesRegex(ValueError, "GMI_API_KEY"):
                    create_llm_engine(f"gmicloud/{MODEL}")

    def test_malformed_model_id_is_refused(self):
        for model_id in ("", "  ", "/x", "x/", "deepseek-ai//x"):
            with self.subTest(model_id=model_id), gmicloud_env():
                with self.assertRaisesRegex(ValueError, "model id"):
                    create_llm_engine(f"gmicloud/{model_id}")

    def test_model_id_and_base_url_are_trimmed(self):
        for base, expected in (
            ("  http://localhost:9/v1 ", "http://localhost:9/v1"),
            ("   ", GMICLOUD_DEFAULT_BASE_URL),
        ):
            with self.subTest(base=base), gmicloud_env(GMI_API_BASE=base):
                llm = create_llm_engine(f"gmicloud/ {MODEL} ")
                self.assertEqual((llm.model_string, llm.base_url), (MODEL, expected))

    def test_plain_request(self):
        server = FakeGMICloud()
        self.assertEqual(engine(server).generate("q"), "plain")
        (request,) = server.requests
        self.assertEqual(
            str(request.url), "https://api.gmi-serving.com/v1/chat/completions"
        )
        self.assertEqual(request.headers["authorization"], "Bearer k")
        self.assertNotIn("openai-organization", request.headers)
        self.assertNotIn("openai-project", request.headers)
        (body,) = server.bodies
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["max_tokens"], 4000)
        self.assertNotIn("response_format", body)

    def test_image_keeps_its_media_type(self):
        server = FakeGMICloud()
        engine(server, model="Qwen/Qwen3.8-27B", is_multimodal=True).generate(
            ["what is it", PNG]
        )
        url = server.bodies[0]["messages"][-1]["content"][1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"), url)

    def test_image_is_refused_when_not_multimodal(self):
        server = FakeGMICloud()
        with self.assertRaises(NotImplementedError):
            engine(server).generate(["what is it", PNG])
        self.assertEqual(server.requests, [])

    def test_tool_format_is_validated_locally(self):
        server = FakeGMICloud(content='{"value": "v"}')
        self.assertEqual(
            engine(server).generate("q", response_format=Answer), Answer(value="v")
        )
        (body,) = server.bodies
        self.assertNotIn("response_format", body)
        self.assertIn(
            json.dumps(Answer.model_json_schema()), body["messages"][-1]["content"]
        )

    def test_reply_that_misses_the_tool_format_raises(self):
        server = FakeGMICloud(content="Ordinary prose.")
        with self.assertRaisesRegex(RuntimeError, "not a valid Answer"):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.requests), 1)

    def test_solver_formats_stay_plain_text(self):
        server = FakeGMICloud()
        self.assertEqual(
            engine(server).generate("q", response_format=NextStep), "plain"
        )
        self.assertEqual(server.bodies[0]["messages"][-1]["content"], "q")

    def test_unfinished_reply_is_not_returned(self):
        for reason, error in (
            ("length", openai.LengthFinishReasonError),
            ("content_filter", openai.ContentFilterFinishReasonError),
            ("tool_calls", ValueError),
        ):
            with self.subTest(reason=reason), self.assertRaises(error):
                engine(FakeGMICloud(finish_reason=reason)).generate("q")

    def test_a_503_is_one_request_whatever_max_retries_says(self):
        for max_retries in (0, 2):
            with self.subTest(max_retries=max_retries):
                server = FakeGMICloud(status=503)
                with self.assertRaises(openai.InternalServerError):
                    engine(server, max_retries=max_retries).generate("q")
                self.assertEqual(len(server.requests), 1)

    def test_cache_is_used_and_holds_no_key(self):
        server = FakeGMICloud()
        with (
            tempfile.TemporaryDirectory() as root,
            patch(
                "octotools.engine.gmicloud.platformdirs.user_cache_dir",
                return_value=root,
            ),
        ):
            llm = engine(server, use_cache=True)
            self.assertEqual([llm.generate("q"), llm.generate("q")], ["plain", "plain"])
            self.assertEqual(len(server.requests), 1)
            llm.client.api_key = "another-secret"
            llm.generate("q")
            self.assertEqual(len(server.requests), 2)
            llm.cache.close()
            data = b"".join(
                p.read_bytes() for p in Path(root).rglob("*") if p.is_file()
            )
        self.assertNotIn(b"another-secret", data)


if __name__ == "__main__":
    unittest.main()
