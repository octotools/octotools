import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.hopscotch import ChatHopscotch
from octotools.solver import construct_solver
from octotools.tools.keenable_search import tool as search_tool

TOOL = "Keenable_Search_Tool"
COMMAND = json.dumps([{"query": "capital of France", "num_results": 1}])

# Plain-text replies the planner and executor parse when the engine returns a string.
REPLIES = {
    "QueryAnalysis": "Concise Summary: Find the capital.\nRequired Skills: lookup\n"
    f"Relevant Tools: {TOOL}\nAdditional Considerations: None",
    "NextStep": f"Context: The country is France.\nSub-Goal: Find the capital.\nTool Name: {TOOL}",
    "ToolCommand": "Analysis: Look it up.\nCommand Explanation: Search once.\n"
    f"Generated Command:\n```json\n{COMMAND}\n```\nSearches the fact.",
    "MemoryVerification": "Explanation: The search answered it.\n\nConclusion: STOP",
}


def classify(body):
    prompt = body["messages"][-1]["content"]
    if not isinstance(prompt, str):
        prompt = json.dumps(prompt)
    for marker, kind in (
        ("Task: Prepare arguments", "ToolCommand"),
        ("Task: Determine the optimal next step", "NextStep"),
        ("Task: Thoroughly evaluate", "MemoryVerification"),
        ("Task: Analyze the given query", "QueryAnalysis"),
    ):
        if marker in prompt:
            return kind
    return "final"


class FakeHopscotchServer:
    """httpx transport standing in for api.hopscotchlabs.ai (no network)."""

    def __init__(self):
        self.requests = []

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request):
        self.requests.append(request)
        body = json.loads(request.content)
        kind = classify(body)
        content = "Paris" if kind == "final" else REPLIES[kind]
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


class Answer(BaseModel):
    value: str


class HopscotchEngineTests(unittest.TestCase):
    def engine(self, server, **env):
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "test-key", **env}):
            return ChatHopscotch(model_string="hopscotch/z-ai/glm-5.3", http_client=server.client())

    def test_factory_routes_hopscotch_prefix(self):
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "k"}):
            engine = create_llm_engine("hopscotch/z-ai/glm-5.3", is_multimodal=False)
        self.assertIsInstance(engine, ChatHopscotch)
        self.assertEqual(engine.model_string, "z-ai/glm-5.3")

    def test_missing_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                ChatHopscotch(model_string="hopscotch/z-ai/glm-5.3")

    def test_text_request_uses_pinned_model_and_max_tokens(self):
        server = FakeHopscotchServer()
        engine = self.engine(server)
        self.assertEqual(engine.generate("hi", max_tokens=17), "Paris")
        request = server.requests[0]
        self.assertEqual(str(request.url), "https://api.hopscotchlabs.ai/v1/chat/completions")
        self.assertEqual(request.headers["Authorization"], "Bearer test-key")
        body = server.bodies[0]
        self.assertEqual(body["model"], "z-ai/glm-5.3")
        self.assertEqual(body["max_tokens"], 17)
        self.assertNotIn("max_completion_tokens", body)

    def test_response_format_is_not_forwarded(self):
        server = FakeHopscotchServer()
        engine = self.engine(server)
        self.assertEqual(engine.generate("hi", response_format=Answer), "Paris")
        self.assertNotIn("response_format", server.bodies[0])

    def test_base_url_override(self):
        server = FakeHopscotchServer()
        engine = self.engine(server, HOPSCOTCH_API_BASE="https://example.test/v1")
        engine.generate("hi")
        self.assertEqual(str(server.requests[0].url), "https://example.test/v1/chat/completions")

    def test_multimodal_content_is_sent_as_image_parts(self):
        server = FakeHopscotchServer()
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "k"}):
            engine = ChatHopscotch(
                model_string="hopscotch/google-aistudio/gemini-4-neon",
                is_multimodal=True,
                http_client=server.client(),
            )
        engine.generate(["describe", b"\x89PNG"])
        parts = server.bodies[0]["messages"][1]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "describe"})
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))


class HopscotchSolverTests(unittest.TestCase):
    def test_solver_plans_and_runs_tool_with_text_replies(self):
        server = FakeHopscotchServer()

        def make_engine(model_string, **kwargs):
            return ChatHopscotch(
                model_string=model_string, http_client=server.client(),
                is_multimodal=kwargs.get("is_multimodal", False),
            )

        tool_dir = str(Path(search_tool.__file__).parent)
        http_response = Mock(status_code=200)
        http_response.json.return_value = {"results": [{
            "title": "France", "url": "https://example.com/france",
            "snippet": "The capital of France is Paris."}]}
        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"HOPSCOTCH_API_KEY": "test-key"}
        ), patch.object(sys, "path", sys.path.copy()), patch.dict(
            sys.modules, {"tools.keenable_search.tool": search_tool}
        ), patch(
            "octotools.models.initializer.os.walk", return_value=[(tool_dir, [], ["tool.py"])]
        ), patch("octotools.models.planner.create_llm_engine", side_effect=make_engine), patch(
            "octotools.models.executor.create_llm_engine", side_effect=make_engine
        ), patch.object(search_tool.requests, "post", return_value=http_response) as post:
            os.environ.pop("KEENABLE_API_KEY", None)
            solver = construct_solver(
                llm_engine_name="hopscotch/z-ai/glm-5.3", enabled_tools=[TOOL],
                root_cache_dir=cache_dir, max_steps=2, verbose=False,
            )
            result = solver.solve("What is the capital of France?")
        post.assert_called_once()
        self.assertEqual(result["memory"]["Action Step 1"]["command"], COMMAND)
        self.assertEqual(result["memory"]["Action Step 1"]["tool_name"], TOOL)
        self.assertEqual(result["final_output"], "Paris")
        self.assertTrue(all("response_format" not in body for body in server.bodies))
        self.assertTrue(all(body["model"] == "z-ai/glm-5.3" for body in server.bodies))


if __name__ == "__main__":
    unittest.main()
