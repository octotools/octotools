import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import openai
from pydantic import BaseModel

from octotools.engine.atlascloud import ChatAtlasCloud
from octotools.engine.factory import create_llm_engine
from octotools.solver import construct_solver
from octotools.tools.keenable_search import tool as search_tool

TOOL = "Keenable_Search_Tool"
COMMAND = json.dumps([{"query": "capital of France", "num_results": 1}])
SEARCH_RESULT = {
    "title": "France",
    "link": "https://example.com/france",
    "snippet": "The capital of France is Paris.",
}

# kind -> (JSON content for structured calls, plain text for the fallback)
REPLIES = {
    "QueryAnalysis": (
        {"concise_summary": "Find the capital of France.", "required_skills": "Fact lookup",
         "relevant_tools": TOOL, "additional_considerations": "None"},
        "Concise Summary: Find the capital.\nRequired Skills: lookup\n"
        f"Relevant Tools: {TOOL}\nAdditional Considerations: None",
    ),
    "NextStep": (
        {"justification": "Search.", "context": "The country is France.",
         "sub_goal": "Find the capital.", "tool_name": TOOL},
        f"Context: The country is France.\nSub-Goal: Find the capital.\nTool Name: {TOOL}",
    ),
    "ToolCommand": (
        {"analysis": "Look it up.", "explanation": "Search once.", "command": COMMAND},
        "Analysis: Look it up.\nCommand Explanation: Search once.\n"
        f"Generated Command:\n```json\n{COMMAND}\n```\nSearches the fact.",
    ),
    "Answer": ({"value": "v"}, "v"),
    "MemoryVerification": (
        {"analysis": "Answered.", "stop_signal": True},
        "Explanation: The search answered it.\n\nConclusion: STOP",
    ),
}


def classify(body):
    fmt = body.get("response_format")
    if fmt:
        return fmt["json_schema"]["name"]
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


class FakeAtlasServer:
    """httpx transport standing in for api.atlascloud.ai (no network)."""

    def __init__(self, structured=True):
        self.structured = structured
        self.bodies = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.bodies.append(body)
        if body.get("response_format") and not self.structured:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        kind = classify(body)
        if kind == "final":
            content = "Paris"
        elif body.get("response_format"):
            content = json.dumps(REPLIES[kind][0])
        else:
            content = REPLIES[kind][1]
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


class AtlasSolverTests(unittest.TestCase):
    def run_solver(self, server):
        def make_engine(model_string, **kwargs):
            return ChatAtlasCloud(
                model_string=model_string, http_client=server.client(),
                is_multimodal=kwargs.get("is_multimodal", False),
            )

        tool_dir = str(Path(search_tool.__file__).parent)
        http_response = Mock(status_code=200)
        http_response.json.return_value = {"results": [{
            "title": SEARCH_RESULT["title"], "url": SEARCH_RESULT["link"],
            "snippet": SEARCH_RESULT["snippet"]}]}
        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(
            os.environ, {"ATLASCLOUD_API_KEY": "test-key"}
        ), patch.object(sys, "path", sys.path.copy()), patch.dict(
            sys.modules, {"tools.keenable_search.tool": search_tool}
        ), patch(
            "octotools.models.initializer.os.walk", return_value=[(tool_dir, [], ["tool.py"])]
        ), patch("octotools.models.planner.create_llm_engine", side_effect=make_engine), patch(
            "octotools.models.executor.create_llm_engine", side_effect=make_engine
        ), patch.object(search_tool.requests, "post", return_value=http_response) as post:
            os.environ.pop("KEENABLE_API_KEY", None)
            solver = construct_solver(
                llm_engine_name="atlascloud/test-model", enabled_tools=[TOOL],
                root_cache_dir=cache_dir, max_steps=2, verbose=False,
            )
            result = solver.solve("What is the capital of France?")
        post.assert_called_once()
        self.assertEqual(post.call_args.kwargs["json"], {"query": "capital of France", "max_results": 1})
        self.assertEqual(result["memory"]["Action Step 1"]["command"], COMMAND)
        self.assertEqual(result["memory"]["Action Step 1"]["tool_name"], TOOL)
        self.assertEqual(result["final_output"], "Paris")

    def test_solver_plans_and_runs_tool_with_structured_output(self):
        server = FakeAtlasServer(structured=True)
        self.run_solver(server)
        kinds = [b["response_format"]["json_schema"]["name"]
                 for b in server.bodies if b.get("response_format")]
        self.assertEqual(kinds, ["QueryAnalysis", "NextStep", "ToolCommand", "MemoryVerification"])

    def test_solver_falls_back_to_text_when_endpoint_rejects_response_format(self):
        server = FakeAtlasServer(structured=False)
        self.run_solver(server)
        # Each of the 3 engine instances probes once (4th structured call, MemoryVerification,
        # reuses the planner engine that already learned the endpoint rejects it).
        self.assertTrue(any(not b.get("response_format") for b in server.bodies))
        self.assertEqual(sum(1 for b in server.bodies if b.get("response_format")), 3)


class AtlasCacheTests(unittest.TestCase):
    def engine(self, server, cache_dir, **env):
        with patch.dict(os.environ, {"ATLASCLOUD_API_KEY": "k", **env}), patch(
            "platformdirs.user_cache_dir", return_value=cache_dir
        ):
            return ChatAtlasCloud(
                model_string="atlascloud/m", use_cache=True, http_client=server.client()
            )

    def test_cache_key_separates_max_tokens_schema_and_base_url(self):
        server = FakeAtlasServer()
        with tempfile.TemporaryDirectory() as cache_dir:
            engine = self.engine(server, cache_dir)
            engine.generate("hi", max_tokens=10)
            engine.generate("hi", max_tokens=10)
            self.assertEqual(len(server.bodies), 1)  # identical call hits the cache
            engine.generate("hi", max_tokens=20)
            self.assertEqual(len(server.bodies), 2)  # max_tokens separates
            engine.generate("hi", max_tokens=20, response_format=Answer)
            self.assertEqual(len(server.bodies), 3)  # schema separates
            other = self.engine(server, cache_dir, ATLASCLOUD_API_BASE="https://example.test/v1")
            other.generate("hi", max_tokens=20)
            self.assertEqual(len(server.bodies), 4)  # base URL separates

    def test_structured_result_round_trips_through_cache(self):
        server = FakeAtlasServer()
        with tempfile.TemporaryDirectory() as cache_dir:
            engine = self.engine(server, cache_dir)
            first = engine.generate("q", response_format=Answer)
            second = engine.generate("q", response_format=Answer)
            self.assertEqual(first, Answer(value="v"))
            self.assertEqual(second, Answer(value="v"))
            self.assertEqual(len(server.bodies), 1)

    def test_factory_routes_atlascloud_prefix(self):
        with patch.dict(os.environ, {"ATLASCLOUD_API_KEY": "k"}):
            self.assertIsInstance(create_llm_engine("atlascloud/x/y"), ChatAtlasCloud)



class ScriptedAtlasServer:
    """Replies from a fixed script and serves a /models catalog entry."""

    def __init__(self, replies, structured_in_catalog=True):
        self.replies = list(replies)
        self.structured_in_catalog = structured_in_catalog
        self.bodies = []
        self.catalog_requests = 0

    def __call__(self, request):
        if request.method == "GET" and request.url.path.endswith("/models"):
            self.catalog_requests += 1
            params = {"max_tokens": {"type": "integer"}}
            if self.structured_in_catalog:
                params["structured_outputs"] = {"type": "boolean"}
            return httpx.Response(200, json={"object": "list", "data": [{
                "id": "m", "object": "model", "created": 0, "owned_by": "atlas",
                "output_modalities": [{"type": "text", "supported_parameters": params}],
            }]})
        self.bodies.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            # Atlas Cloud's real body for both a bad max_tokens and an
            # unsupported response_format.
            return httpx.Response(reply, json={"code": reply, "msg": "invalid request params"})
        finish_reason, message = reply
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", **message}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


OK_JSON = ("stop", {"content": json.dumps({"value": "v"})})


class AtlasStructuredFallbackTests(unittest.TestCase):
    def engine(self, server):
        with patch.dict(os.environ, {"ATLASCLOUD_API_KEY": "k"}):
            return ChatAtlasCloud(model_string="atlascloud/m",
                                  http_client=httpx.Client(transport=httpx.MockTransport(server)))

    def test_invalid_max_tokens_is_raised_once_and_keeps_structured_output(self):
        server = ScriptedAtlasServer([400, OK_JSON], structured_in_catalog=True)
        engine = self.engine(server)
        with self.assertRaises(openai.BadRequestError):
            engine.generate("q", max_tokens=10**9, response_format=Answer)
        self.assertEqual(len(server.bodies), 1)  # the invalid request is not resent
        self.assertEqual(engine.generate("q", response_format=Answer), Answer(value="v"))
        self.assertIn("response_format", server.bodies[-1])  # structured output still on

    def test_generic_400_falls_back_when_catalog_has_no_structured_output(self):
        server = ScriptedAtlasServer([400, ("stop", {"content": "v"}), ("stop", {"content": "w"})],
                                     structured_in_catalog=False)
        engine = self.engine(server)
        self.assertEqual(engine.generate("q", response_format=Answer), "v")
        self.assertEqual(engine.generate("q2", response_format=Answer), "w")
        self.assertEqual(["response_format" in b for b in server.bodies], [True, False, False])
        self.assertEqual(server.catalog_requests, 1)

    def test_explicit_response_format_error_falls_back_without_catalog(self):
        server = FakeAtlasServer(structured=False)
        engine = self.engine(server)
        self.assertEqual(engine.generate("x", response_format=Answer), "Paris")
        self.assertEqual(["response_format" in b for b in server.bodies], [True, False])

    def test_length_stop_is_raised_without_second_request(self):
        server = ScriptedAtlasServer([("length", {"content": '{"val'})])
        engine = self.engine(server)
        with self.assertRaises(openai.LengthFinishReasonError):
            engine.generate("q", response_format=Answer)
        self.assertEqual(len(server.bodies), 1)

    def test_content_filter_stop_is_raised_without_second_request(self):
        server = ScriptedAtlasServer([("content_filter", {"content": ""})])
        engine = self.engine(server)
        with self.assertRaises(openai.ContentFilterFinishReasonError):
            engine.generate("q", response_format=Answer)
        self.assertEqual(len(server.bodies), 1)

    def test_refusal_is_returned_without_second_request(self):
        server = ScriptedAtlasServer([("stop", {"content": None, "refusal": "I can't help with that."})])
        engine = self.engine(server)
        self.assertEqual(engine.generate("q", response_format=Answer), "I can't help with that.")
        self.assertEqual(len(server.bodies), 1)


if __name__ == "__main__":
    unittest.main()
