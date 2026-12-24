import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import openai
from PIL import Image
from pydantic import BaseModel

from octotools.engine.aigrow import ChatAigrow
from octotools.engine.factory import create_llm_engine
from octotools.solver import construct_solver
from octotools.tools.keenable_search import tool as search_tool

MODEL = "aigrow/claude-haiku-5.5"
TOOL = "Keenable_Search_Tool"
COMMAND = json.dumps([{"query": "capital of France", "num_results": 1}])

# Prompt marker -> the plain text that the planner and the executor parse.
REPLIES = {
    "Task: Prepare arguments": "Analysis: Look it up.\nCommand Explanation: Search once.\n"
    f"Generated Command:\n```json\n{COMMAND}\n```\nSearches the fact.",
    "Task: Determine the optimal next step": "Context: The country is France.\n"
    f"Sub-Goal: Find the capital.\nTool Name: {TOOL}",
    "Task: Thoroughly evaluate": "Explanation: The search answered it.\n\nConclusion: STOP",
    "Task: Analyze the given query": "Concise Summary: Find the capital.\nRequired Skills: lookup\n"
    f"Relevant Tools: {TOOL}\nAdditional Considerations: None",
}


class FakeServer:
    """httpx transport standing in for aigrow.gg (no network).

    ``override`` replaces fields of the choice for prompts that contain ``marker``.
    """

    def __init__(self, marker=None, status=200, **override):
        self.requests = []
        self.marker = marker
        self.status = status
        self.override = override

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request):
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "unavailable"}})
        body = json.loads(request.content)
        prompt = json.dumps(body["messages"][-1]["content"])
        text = next((reply for marker, reply in REPLIES.items() if marker in prompt), "Paris")
        choice = {"index": 0, "finish_reason": "stop",
                  "message": {"role": "assistant", "content": text}}
        if self.override and (self.marker is None or self.marker in prompt):
            choice.update(self.override)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [choice],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def engine(self, model_string=MODEL, **kwargs):
        with patch.dict(os.environ, {"AIGROW_API_KEY": "test-key"}):
            return ChatAigrow(
                model_string=model_string,
                http_client=httpx.Client(transport=httpx.MockTransport(self)),
                **kwargs,
            )


class Answer(BaseModel):
    value: str


INCOMPLETE = {
    "length": ({"finish_reason": "length"}, "max_tokens"),
    "content filter": ({"finish_reason": "content_filter"}, "content_filter"),
    "refusal": ({"message": {"role": "assistant", "content": None, "refusal": "I can't help."}},
                "I can't help."),
    "null content": ({"message": {"role": "assistant", "content": None}}, "empty"),
    "empty content": ({"message": {"role": "assistant", "content": ""}}, "empty"),
}


class AigrowEngineTests(unittest.TestCase):
    def test_factory_routes_aigrow_prefix(self):
        with patch.dict(os.environ, {"AIGROW_API_KEY": "k"}):
            for name in ("claude-haiku-5.5", "gpt-6.2-sol", "gemini-3.8-flash"):
                engine = create_llm_engine(f"aigrow/{name}", is_multimodal=False)
                self.assertIsInstance(engine, ChatAigrow)
                self.assertEqual(engine.model_string, name)

    def test_missing_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "AIGROW_API_KEY"):
                ChatAigrow(model_string=MODEL)

    def test_text_request(self):
        server = FakeServer()
        self.assertEqual(server.engine().generate("hi", max_tokens=17), "Paris")
        request = server.requests[0]
        self.assertEqual(str(request.url), "https://aigrow.gg/v1/chat/completions")
        self.assertEqual(request.headers["Authorization"], "Bearer test-key")
        body = server.bodies[0]
        self.assertEqual(body["model"], "claude-haiku-5.5")
        self.assertEqual(body["max_tokens"], 17)

    def test_sampling_is_sent_only_when_set(self):
        server = FakeServer()
        engine = server.engine()
        engine.generate("hi")
        engine.generate("hi", temperature=0)
        engine.generate("hi", top_p=0.5)
        sent = [{k: body[k] for k in ("temperature", "top_p") if k in body} for body in server.bodies]
        self.assertEqual(sent, [{}, {"temperature": 0}, {"top_p": 0.5}])

    def test_response_format_is_not_forwarded(self):
        server = FakeServer()
        self.assertEqual(server.engine().generate("hi", response_format=Answer), "Paris")
        self.assertNotIn("response_format", server.bodies[0])

    def test_incomplete_replies_raise_after_one_request_and_are_not_cached(self):
        for name, (override, message) in INCOMPLETE.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as root, patch(
                "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
            ):
                server = FakeServer(**override)
                engine = server.engine(use_cache=True)
                with self.assertRaisesRegex(RuntimeError, message):
                    engine.generate("hi")
                self.assertEqual(len(server.requests), 1)
                server.override = {}
                self.assertEqual(engine.generate("hi"), "Paris")
                self.assertEqual(len(server.requests), 2)
                engine.cache.close()

    def test_server_error_is_not_retried(self):
        server = FakeServer(status=503)
        with self.assertRaises(openai.InternalServerError):
            server.engine().generate("hi")
        self.assertEqual(len(server.requests), 1)

    def test_cache_key_covers_the_request(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
        ):
            server = FakeServer()
            engine = server.engine(use_cache=True)
            calls = ({}, {"max_tokens": 5}, {"temperature": 0}, {"system_prompt": "Be brief."}, {"stop": "x"})
            for _ in range(2):
                for kwargs in calls:
                    engine.generate("hi", **kwargs)
            self.assertEqual(len(server.requests), len(calls))
            engine.cache.close()

    def test_images_keep_their_bytes_and_media_type(self):
        server = FakeServer()
        engine = server.engine(is_multimodal=True)
        for image_format in ("PNG", "JPEG", "GIF", "WEBP"):
            with self.subTest(image_format):
                buffer = io.BytesIO()
                Image.new("RGB", (2, 2), "red").save(buffer, format=image_format)
                engine.generate(["describe", buffer.getvalue()])
                text, image = server.bodies[-1]["messages"][1]["content"]
                self.assertEqual(text, {"type": "text", "text": "describe"})
                header, data = image["image_url"]["url"].split(",")
                self.assertEqual(header, f"data:image/{image_format.lower()};base64")
                self.assertEqual(base64.b64decode(data), buffer.getvalue())

    def test_unknown_image_raises_before_any_request(self):
        server = FakeServer()
        with self.assertRaisesRegex(ValueError, "image format"):
            server.engine(is_multimodal=True).generate(["describe", b"BM not supported"])
        self.assertEqual(server.requests, [])


class AigrowSolverTests(unittest.TestCase):
    def solve(self, server):
        def make_engine(model_string, **kwargs):
            return server.engine(model_string, is_multimodal=kwargs.get("is_multimodal", False))

        tool_dir = str(Path(search_tool.__file__).parent)
        http_response = Mock(status_code=200)
        http_response.json.return_value = {"results": [{
            "title": "France", "url": "https://example.com/france",
            "snippet": "The capital of France is Paris."}]}
        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"AIGROW_API_KEY": "test-key"}
        ), patch.object(sys, "path", sys.path.copy()), patch.dict(
            sys.modules, {"tools.keenable_search.tool": search_tool}
        ), patch(
            "octotools.models.initializer.os.walk", return_value=[(tool_dir, [], ["tool.py"])]
        ), patch("octotools.models.planner.create_llm_engine", side_effect=make_engine), patch(
            "octotools.models.executor.create_llm_engine", side_effect=make_engine
        ), patch.object(search_tool.requests, "post", return_value=http_response) as post:
            os.environ.pop("KEENABLE_API_KEY", None)
            solver = construct_solver(
                llm_engine_name=MODEL, enabled_tools=[TOOL],
                root_cache_dir=cache_dir, max_steps=2, verbose=False,
            )
            return solver.solve("What is the capital of France?"), post

    def test_solver_plans_and_runs_tool_with_text_replies(self):
        server = FakeServer()
        result, post = self.solve(server)
        post.assert_called_once()
        self.assertEqual(result["memory"]["Action Step 1"]["tool_name"], TOOL)
        self.assertEqual(result["memory"]["Action Step 1"]["command"], COMMAND)
        self.assertEqual(result["final_output"], "Paris")
        self.assertTrue(all("response_format" not in body for body in server.bodies))

    def test_solver_reports_a_refusal_or_a_cut_reply(self):
        for marker in ("Task: Prepare arguments", "Task: Thoroughly evaluate"):
            for name in ("refusal", "length"):
                override, message = INCOMPLETE[name]
                with self.subTest(marker=marker, reply=name):
                    server = FakeServer(marker=marker, **override)
                    with self.assertRaisesRegex(RuntimeError, message):
                        self.solve(server)
                    self.assertEqual(sum(marker in json.dumps(b) for b in server.bodies), 1)


if __name__ == "__main__":
    unittest.main()
