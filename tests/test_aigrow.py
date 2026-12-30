import base64
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import openai
from PIL import Image
from pydantic import BaseModel

from octotools.engine.aigrow import ChatAigrow
from octotools.engine.factory import create_llm_engine
from octotools.models.formatters import NextStep
from octotools.solver import construct_solver
from octotools.tools.keenable_search import tool as search_tool
from octotools.tools.relevant_patch_zoomer import tool as zoomer_tool

MODEL = "aigrow/claude-haiku-5.5"
TOOL = "Keenable_Search_Tool"
MISSING = object()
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
    A field set to ``MISSING`` is left out.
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
            choice = {name: value for name, value in choice.items() if value is not MISSING}
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [choice],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def engine(self, model_string=MODEL, api_key="test-key", **kwargs):
        # Stub the SDK's transport so normal cache tests use the default client path.
        def sdk(**options):
            if options.get("http_client") is None:
                options["http_client"] = httpx.Client(transport=httpx.MockTransport(self))
            return openai.OpenAI(**options)

        with patch.dict(os.environ, {"AIGROW_API_KEY": api_key}), patch(
            "octotools.engine.aigrow.OpenAI", sdk
        ):
            return ChatAigrow(model_string=model_string, **kwargs)


class Answer(BaseModel):
    value: str


def reply(text):
    return {"message": {"role": "assistant", "content": text}}


INCOMPLETE = {
    "length": ({"finish_reason": "length"}, "max_tokens"),
    "content filter": ({"finish_reason": "content_filter"}, "content_filter"),
    "refusal": ({"message": {"role": "assistant", "content": None, "refusal": "I can't help."}},
                "I can't help."),
    "null content": ({"message": {"role": "assistant", "content": None}}, "empty"),
    "empty content": ({"message": {"role": "assistant", "content": ""}}, "empty"),
    "null message": ({"message": None}, "without a message"),
    "missing message": ({"message": MISSING}, "without a message"),
    "missing finish_reason": ({"finish_reason": MISSING}, "incomplete"),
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

    def test_openai_account_headers_are_sent_only_when_passed(self):
        server = FakeServer()
        account = {"OPENAI_ORG_ID": "org-env", "OPENAI_PROJECT_ID": "proj-env"}
        with patch.dict(os.environ, account):
            server.engine().generate("hi")
            server.engine(organization=None, project=None).generate("hi")
            server.engine(organization="org-arg", project="proj-arg").generate("hi")
        sent = [
            tuple(request.headers.get(name) for name in ("OpenAI-Organization", "OpenAI-Project"))
            for request in server.requests
        ]
        self.assertEqual(sent, [(None, None), (None, None), ("org-arg", "proj-arg")])

    def test_planner_and_executor_formats_stay_text(self):
        server = FakeServer()
        self.assertEqual(server.engine().generate("hi", response_format=NextStep), "Paris")
        self.assertNotIn("response_format", server.bodies[0])
        self.assertEqual(server.bodies[0]["messages"][1]["content"], "hi")

    def test_typed_reply_is_validated_and_cached(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
        ):
            for text in ('{"value": "v"}', '```json\n{"value": "v"}\n```'):
                with self.subTest(text):
                    server = FakeServer(**reply(text))
                    engine = server.engine(use_cache=True)
                    for _ in range(2):
                        self.assertEqual(engine.generate(text, response_format=Answer), Answer(value="v"))
                    self.assertEqual(len(server.requests), 1)
                    self.assertNotIn("response_format", server.bodies[0])
                    self.assertIn(
                        json.dumps(Answer.model_json_schema()), server.bodies[0]["messages"][1]["content"]
                    )
                    engine.cache.close()

    def test_typed_reply_that_does_not_match_raises_and_is_not_cached(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
        ):
            server = FakeServer()
            engine = server.engine(use_cache=True)
            for text in ("Paris", '{"other": "v"}', '{"value": 1}'):
                with self.subTest(text):
                    server.override = reply(text)
                    with self.assertRaisesRegex(RuntimeError, "Answer"):
                        engine.generate("hi", response_format=Answer)
            self.assertEqual(len(server.requests), 3)
            engine.cache.close()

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

    def test_cache_is_shared_only_within_the_same_account_and_route(self):
        settings = {
            "API key": lambda value: {"api_key": value},
            "organization": lambda value: {"organization": value},
            "project": lambda value: {"project": value},
            "header": lambda value: {"default_headers": {"X-Route": value}},
            "query": lambda value: {"default_query": {"route": value}},
        }
        for name, options in settings.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as root, patch(
                "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
            ):
                server = FakeServer()
                for account in "ABAB":
                    server.override = reply(account)
                    engine = server.engine(use_cache=True, **options("secret-" + account))
                    with closing(engine.cache), closing(engine.client):
                        self.assertEqual(engine.generate("same question"), account)
                self.assertEqual(len(server.requests), 2)

    def test_cache_tracks_key_changes_after_construction(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
        ):
            server = FakeServer()
            engine = server.engine(use_cache=True)
            with closing(engine.cache), closing(engine.client):
                self.assertEqual(engine.generate("hi"), "Paris")
                engine.client.api_key = "another-key"
                server.override = reply("London")
                self.assertEqual(engine.generate("hi"), "London")
                engine.client.api_key = "test-key"
                self.assertEqual(engine.generate("hi"), "Paris")
            self.assertEqual(len(server.requests), 2)

    def test_custom_http_client_neither_reads_nor_writes_the_shared_cache(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
        ):
            server = FakeServer()
            engine = server.engine(use_cache=True)
            with closing(engine.cache), closing(engine.client):
                self.assertEqual(engine.generate("hi"), "Paris")
            with httpx.Client(transport=httpx.MockTransport(server)) as client:
                engine = server.engine(use_cache=True, http_client=client)
                with closing(engine.cache):
                    server.override = reply("Tokyo")
                    self.assertEqual(engine.generate("hi"), "Tokyo")
                    engine.generate("new question")
                    self.assertEqual(len(engine.cache), 1)
            self.assertEqual(len(server.requests), 3)

    def test_per_call_header_overrides_the_default_regardless_of_case(self):
        server = FakeServer()
        engine = server.engine(default_headers={"X-Route": "first"})
        with closing(engine.client):
            engine.generate("hi", extra_headers={"x-route": "second"})
        self.assertEqual(server.requests[0].headers.get_list("X-Route"), ["second"])

    def test_cache_file_holds_no_request_text(self):
        with tempfile.TemporaryDirectory() as root, patch(
            "octotools.engine.aigrow.platformdirs.user_cache_dir", return_value=root
        ):
            server = FakeServer()
            engine = server.engine(
                use_cache=True, api_key="secret-key", organization="secret-org",
                project="secret-project", default_headers={"X-Route": "secret-header"},
                default_query={"route": "secret-query"},
            )
            for _ in range(2):
                for token in ("token-one", "token-two"):
                    engine.generate("a private question", extra_headers={"X-Token": token})
            self.assertEqual(len(server.requests), 2)
            engine.cache.close()
            stored = b"".join(path.read_bytes() for path in Path(root).rglob("*") if path.is_file())
            self.assertTrue(b"Paris" in stored)
            for text in (
                b"secret-", b"X-Route", b"token-one", b"token-two", b"X-Token", b"a private question"
            ):
                self.assertFalse(text in stored, text)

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


class AigrowPatchZoomerTests(unittest.TestCase):
    def zoom(self, server, root):
        image = Path(root) / "car.png"
        Image.new("RGB", (40, 40), "red").save(image)
        with patch.object(zoomer_tool, "create_llm_engine", side_effect=server.engine):
            tool = zoomer_tool.Relevant_Patch_Zoomer_Tool(model_string=MODEL)
        tool.set_custom_output_dir(root)
        return tool.execute(image=str(image), question="What colour is the car?")

    def test_json_reply_produces_the_zoomed_patches(self):
        server = FakeServer(**reply('{"analysis": "It is red.", "patch": ["A", "E"]}'))
        with tempfile.TemporaryDirectory() as root:
            result = self.zoom(server, root)
            self.assertEqual(result["analysis"], "It is red.")
            self.assertEqual(
                [Path(item["path"]).name for item in result["patches"]],
                ["car_top-left_zoomed_2x.png", "car_center_zoomed_2x.png"],
            )
            self.assertTrue(all(Path(item["path"]).is_file() for item in result["patches"]))
        self.assertEqual(len(server.requests), 1)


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
