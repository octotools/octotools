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
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.hopscotch import ChatHopscotch
from octotools.models.formatters import NextStep
from octotools.solver import construct_solver
from octotools.tools.keenable_search import tool as search_tool
from octotools.tools.relevant_patch_zoomer.tool import Relevant_Patch_Zoomer_Tool

MODEL = "hopscotch/z-ai/glm-5.3"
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

    def __init__(self, reply=None, status=200):
        self.requests = []
        self.status = status
        # reply(kind) -> (finish_reason, message dict); None keeps the normal replies.
        self.reply = reply

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request):
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "request failed"}})
        body = json.loads(request.content)
        kind = classify(body)
        content = "Paris" if kind == "final" else REPLIES[kind]
        finish_reason, message = "stop", {"role": "assistant", "content": content}
        if self.reply is not None:
            finish_reason, message = self.reply(kind) or (finish_reason, message)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def sdk(self, **options):
        # Mock the transport inside the SDK so the engine can exercise its normal cache.
        if options.get("http_client") is None:
            options["http_client"] = self.client()
        return openai.OpenAI(**options)


class Answer(BaseModel):
    value: str


class HopscotchEngineTests(unittest.TestCase):
    def engine(self, server, **env):
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "test-key", **env}):
            return ChatHopscotch(model_string=MODEL, http_client=server.client())

    def test_factory_routes_hopscotch_prefix(self):
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "k"}):
            engine = create_llm_engine(MODEL, is_multimodal=False)
        self.assertIsInstance(engine, ChatHopscotch)
        self.assertEqual(engine.model_string, "z-ai/glm-5.3")

    def test_missing_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                ChatHopscotch(model_string=MODEL)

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

    def test_planner_uses_plain_text_without_a_schema(self):
        server = FakeHopscotchServer()
        engine = self.engine(server)
        self.assertEqual(engine.generate("hi", response_format=NextStep), "Paris")
        self.assertNotIn("response_format", server.bodies[0])
        self.assertEqual(server.bodies[0]["messages"][-1]["content"], "hi")

    def test_base_url_override(self):
        server = FakeHopscotchServer()
        engine = self.engine(server, HOPSCOTCH_API_BASE="https://example.test/v1")
        engine.generate("hi")
        self.assertEqual(str(server.requests[0].url), "https://example.test/v1/chat/completions")

    def multimodal_engine(self, server):
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": "k"}):
            return ChatHopscotch(
                model_string="hopscotch/google-aistudio/gemini-4-neon",
                is_multimodal=True,
                http_client=server.client(),
            )

    def test_images_keep_their_real_media_type(self):
        images = {
            "image/png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 8,
            "image/jpeg": b"\xff\xd8\xff\xe0" + b"\x00" * 8,
            "image/webp": b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 4,
            "image/gif": b"GIF89a" + b"\x00" * 8,
        }
        for mime, data in images.items():
            with self.subTest(mime=mime):
                server = FakeHopscotchServer()
                self.multimodal_engine(server).generate(["describe", data])
                parts = server.bodies[0]["messages"][1]["content"]
                self.assertEqual(parts[0], {"type": "text", "text": "describe"})
                expected = f"data:{mime};base64,{base64.b64encode(data).decode()}"
                self.assertEqual(parts[1]["image_url"]["url"], expected)

    def test_unrecognised_image_is_converted_to_jpeg(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(buffer, format="BMP")
        server = FakeHopscotchServer()
        self.multimodal_engine(server).generate(["describe", buffer.getvalue()])
        url = server.bodies[0]["messages"][1]["content"][1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        self.assertTrue(base64.b64decode(url.split(",", 1)[1]).startswith(b"\xff\xd8\xff"))


def reply_with(finish_reason, **message):
    return lambda kind: (finish_reason, {"role": "assistant", **message})


class HopscotchReplyCheckTests(unittest.TestCase):
    def engine(self, server, cache_dir=None, api_key="test-key", **options):
        with patch.dict(os.environ, {"HOPSCOTCH_API_KEY": api_key}), patch(
            "octotools.engine.hopscotch.OpenAI", server.sdk
        ), patch("platformdirs.user_cache_dir", return_value=cache_dir):
            engine = ChatHopscotch(MODEL, use_cache=cache_dir is not None, **options)
        self.addCleanup(engine.client.close)
        if engine.use_cache:
            self.addCleanup(engine.cache.close)
        return engine

    def test_account_headers_are_explicit_only(self):
        server = FakeHopscotchServer()
        with patch.dict(os.environ, OPENAI_ORG_ID="unrelated", OPENAI_PROJECT_ID="unrelated"):
            self.engine(server).generate("hi")
            self.engine(server, organization=None, project="project").generate("hi")
            self.engine(server, organization="org", project=None).generate("hi")
        headers = [
            (r.headers.get("OpenAI-Organization"), r.headers.get("OpenAI-Project"))
            for r in server.requests
        ]
        self.assertEqual(headers, [(None, None), (None, "project"), ("org", None)])

    def test_cache_isolates_clients_and_routes(self):
        for field in ("api_key", "organization", "project", "default_headers", "default_query"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as root:
                server = FakeHopscotchServer()
                for value in "ABAB":
                    server.reply = reply_with("stop", content=value)
                    setting = {"route": value} if field.startswith("default_") else value
                    engine = self.engine(server, root, **{field: setting})
                    self.assertEqual(engine.generate("same prompt"), value)
                    engine.cache.close()
                self.assertEqual(len(server.requests), 2)

    def test_cache_keys_hide_request_data(self):
        with tempfile.TemporaryDirectory() as root:
            server = FakeHopscotchServer()
            engine = self.engine(server, root, api_key="private-key")
            for token in ("private-one", "private-two", "private-one"):
                engine.generate("private-prompt", extra_headers={"X-Client-Token": token})
            self.assertEqual(len(server.requests), 2)
            engine.cache.close()
            data = b"".join(p.read_bytes() for p in Path(root).rglob("*") if p.is_file())
            self.assertTrue(b"Paris" in data)
            for marker in (b"private-", b"X-Client-Token"):
                self.assertFalse(marker in data, marker)

    def test_custom_client_bypasses_cache(self):
        server = FakeHopscotchServer()
        with tempfile.TemporaryDirectory() as root, server.client() as client:
            self.engine(server, root).generate("hi")
            custom = self.engine(server, root, http_client=client)
            custom.generate("hi")
            custom.generate("hi")
            self.assertEqual(len(server.requests), 3)

    def test_no_sdk_retries(self):
        for status in (400, 422, 429, 500, 503):
            with self.subTest(status=status):
                server = FakeHopscotchServer(status=status)
                options = {"max_retries": 2} if status == 503 else {}
                with self.assertRaises(openai.APIStatusError):
                    self.engine(server, **options).generate("hi", response_format=Answer)
                self.assertEqual(len(server.requests), 1)
                self.assertNotIn("response_format", server.bodies[0])

    def test_unfinished_replies_raise_and_are_not_cached(self):
        for reason in ("tool_calls", None):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as root:
                server = FakeHopscotchServer(reply_with(reason, content="partial"))
                engine = self.engine(server, root)
                with self.assertRaises(ValueError):
                    engine.generate("hi")
                server.reply = None
                self.assertEqual(engine.generate("hi"), "Paris")
                self.assertEqual(len(server.requests), 2)

    def test_tool_schema_is_validated_before_caching(self):
        server = FakeHopscotchServer()
        with tempfile.TemporaryDirectory() as root:
            engine = self.engine(server, root)
            for content in ("Paris", '{"other": "Paris"}'):
                server.reply = reply_with("stop", content=content)
                with self.assertRaisesRegex(RuntimeError, "Answer"):
                    engine.generate("hi", response_format=Answer)
            server.reply = reply_with("stop", content='{"value": "Paris"}')
            for _ in range(2):
                self.assertEqual(engine.generate("hi", response_format=Answer), Answer(value="Paris"))
            self.assertEqual(len(server.requests), 3)
            for body in server.bodies:
                self.assertNotIn("response_format", body)
                self.assertIn(json.dumps(Answer.model_json_schema()), body["messages"][-1]["content"])

    def test_patch_zoomer_saves_the_selected_regions(self):
        from PIL import Image

        server = FakeHopscotchServer(reply_with("stop", content='{"analysis":"red","patch":["A","E"]}'))
        with tempfile.TemporaryDirectory() as root, patch.dict(
            os.environ, HOPSCOTCH_API_KEY="test-key"
        ), patch("octotools.engine.hopscotch.OpenAI", server.sdk):
            image = Path(root) / "car.png"
            Image.new("RGB", (40, 40), "red").save(image)
            tool = Relevant_Patch_Zoomer_Tool(model_string=MODEL)
            tool.set_custom_output_dir(root)
            result = tool.execute(image=str(image), question="What color is the car?")
            self.assertIsNotNone(result)
            self.assertEqual(result["analysis"], "red")
            paths = [Path(item["path"]) for item in result["patches"]]
            self.assertEqual(
                [p.name for p in paths],
                ["car_top-left_zoomed_2x.png", "car_center_zoomed_2x.png"],
            )
            for path in paths:
                with Image.open(path) as crop:
                    crop.verify()
        self.assertEqual(len(server.requests), 1)
        self.assertNotIn("response_format", server.bodies[0])
        parts = server.bodies[0]["messages"][-1]["content"]
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertIn("PatchZoomerResponse", parts[-1]["text"])

    def test_refusal_with_null_content_returns_refusal_text(self):
        server = FakeHopscotchServer(reply_with("stop", content=None, refusal="I can't help with that."))
        self.assertEqual(self.engine(server).generate("hi"), "I can't help with that.")
        self.assertEqual(len(server.requests), 1)

    def test_null_content_without_refusal_returns_empty_string(self):
        server = FakeHopscotchServer(reply_with("stop", content=None))
        self.assertEqual(self.engine(server).generate("hi"), "")

    def test_length_and_content_filter_raise(self):
        for finish_reason, error in (
            ("length", openai.LengthFinishReasonError),
            ("content_filter", openai.ContentFilterFinishReasonError),
        ):
            with self.subTest(finish_reason=finish_reason):
                server = FakeHopscotchServer(reply_with(finish_reason, content="The capital of"))
                with self.assertRaises(error):
                    self.engine(server).generate("hi")
                self.assertEqual(len(server.requests), 1)

    def test_only_complete_nonempty_replies_are_cached(self):
        unusable = (
            reply_with("length", content="The capital of"),
            reply_with("content_filter", content="The capital of"),
            reply_with("stop", content=""),
            reply_with("stop", content="   "),
            reply_with("stop", content=None, refusal="No."),
        )
        for reply in unusable:
            with self.subTest(reply=reply("final")), tempfile.TemporaryDirectory() as cache_dir:
                first = FakeHopscotchServer(reply)
                try:
                    self.engine(first, cache_dir).generate("hi")
                except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError):
                    pass
                second = FakeHopscotchServer()
                engine = self.engine(second, cache_dir)
                self.assertEqual(engine.generate("hi"), "Paris")
                self.assertEqual(len(second.requests), 1)

        with tempfile.TemporaryDirectory() as cache_dir:
            first = FakeHopscotchServer()
            self.assertEqual(self.engine(first, cache_dir).generate("hi"), "Paris")
            second = FakeHopscotchServer()
            engine = self.engine(second, cache_dir)
            self.assertEqual(engine.generate("hi"), "Paris")
            self.assertEqual(second.requests, [])


class HopscotchSolverTests(unittest.TestCase):
    def solve(self, server):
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
        ), patch("octotools.engine.hopscotch.OpenAI", server.sdk), patch.object(
            search_tool.requests, "post", return_value=http_response
        ) as post:
            os.environ.pop("KEENABLE_API_KEY", None)
            solver = construct_solver(
                llm_engine_name=MODEL, enabled_tools=[TOOL],
                root_cache_dir=cache_dir, max_steps=2, verbose=False,
            )
            return solver.solve("What is the capital of France?"), post

    def test_solver_plans_and_runs_tool_with_text_replies(self):
        server = FakeHopscotchServer()
        result, post = self.solve(server)
        post.assert_called_once()
        self.assertEqual(result["memory"]["Action Step 1"]["command"], COMMAND)
        self.assertEqual(result["memory"]["Action Step 1"]["tool_name"], TOOL)
        self.assertEqual(result["final_output"], "Paris")
        self.assertTrue(all("response_format" not in body for body in server.bodies))
        self.assertTrue(all(body["model"] == "z-ai/glm-5.3" for body in server.bodies))

    def test_solver_completes_when_a_step_is_refused(self):
        for refused in ("ToolCommand", "MemoryVerification"):
            with self.subTest(refused=refused):
                def reply(kind):
                    if kind == refused:
                        return "stop", {"role": "assistant", "content": None,
                                        "refusal": "I can't help with that."}
                    return None

                result, _ = self.solve(FakeHopscotchServer(reply))
                self.assertEqual(result["final_output"], "Paris")

    def test_solver_does_not_answer_with_a_truncated_reply(self):
        def reply(kind):
            if kind == "final":
                return "length", {"role": "assistant", "content": "The capital of"}
            return None

        with self.assertRaises(openai.LengthFinishReasonError):
            self.solve(FakeHopscotchServer(reply))


if __name__ == "__main__":
    unittest.main()
