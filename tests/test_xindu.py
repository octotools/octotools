import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from openai import BadRequestError, OpenAI, UnprocessableEntityError
from pydantic import BaseModel, Field, ValidationError

from octotools.engine.factory import create_llm_engine
from octotools.models.formatters import MemoryVerification
from octotools.solver import construct_solver
from octotools.tools.keenable_search import tool as search_tool

GPT = "xindu/gpt-6.3-astra"
CLAUDE = "xindu/claude-opus-5-6"


class Answer(BaseModel):
    value: str


class City(BaseModel):
    city: str = Field(min_length=2)


class XinduTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.replies = {"Answer": {"value": "Paris"}}
        self.text = "Paris"
        self.refusal = None
        self.format_error = None
        self.plain_replies = iter(())
        self.status = "completed"
        self.message_status = "completed"
        self.split_format = None
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XINDU_API_KEY": "test-xindu",
                    "OPENAI_API_KEY": "test-openai",
                    "OPENAI_BASE_URL": "https://openai.example.test/v1",
                    "OPENAI_ORG_ID": "other-org",
                    "OPENAI_PROJECT_ID": "other-project",
                },
                clear=True,
            )
        )
        self.enterContext(patch("octotools.engine.xindu.OpenAI", self.client))

    def client(self, **kwargs):
        if "http_client" not in kwargs:
            kwargs["http_client"] = httpx.Client(
                transport=httpx.MockTransport(self.reply)
            )
        client = OpenAI(**kwargs)
        self.addCleanup(client.close)
        return client

    def reply(self, request):
        self.requests.append(request)
        body = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            fmt = body.get("text", {}).get("format")
            if fmt and self.format_error:
                status, error = self.format_error
                return httpx.Response(status, json={"error": error})
            text = (
                json.dumps(self.replies[fmt["name"]])
                if fmt
                else next(self.plain_replies, self.text)
            )
            parts = [text]
            if fmt and fmt["name"] == self.split_format:
                parts = [text[:5], text[5:]]
            content = [
                {"type": "output_text", "text": part, "annotations": []}
                for part in parts
            ]
            if self.refusal:
                content = [{"type": "refusal", "refusal": self.refusal}]
            return httpx.Response(
                200,
                json={
                    "id": "resp_1",
                    "object": "response",
                    "status": self.status,
                    "model": body["model"],
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "status": self.message_status,
                            "content": content,
                        }
                    ],
                },
            )
        if "response_format" in body:
            return httpx.Response(
                400, json={"error": {"message": "response_format unsupported"}}
            )
        return httpx.Response(
            200,
            json={
                "id": "chat_1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": self.text},
                    }
                ],
            },
        )

    def test_requires_its_own_key(self):
        del os.environ["XINDU_API_KEY"]
        with self.assertRaisesRegex(ValueError, "XINDU_API_KEY"):
            create_llm_engine(GPT)
        self.assertEqual(self.requests, [])

    def test_routes_without_forwarding_openai_account_settings(self):
        for model, endpoint in (
            (GPT, "responses"),
            ("xindu/gpt-5.4", "chat/completions"),
            ("xindu/gpt-5.4-mini", "chat/completions"),
            (CLAUDE, "chat/completions"),
            ("xindu/gemini-4-argon", "chat/completions"),
        ):
            with self.subTest(model=model):
                engine = create_llm_engine(model)
                self.assertEqual(engine.generate("Capital?", max_tokens=75), "Paris")
                request = self.requests[-1]
                self.assertEqual(str(request.url), f"https://xindu.xyz/v1/{endpoint}")
                self.assertEqual(request.headers["authorization"], "Bearer test-xindu")
                for header in ("openai-organization", "openai-project", "x-title"):
                    self.assertNotIn(header, request.headers)
                body = json.loads(request.content)
                self.assertEqual(body["model"], model.removeprefix("xindu/"))
                if model == GPT:
                    self.assertEqual(body["input"], "Capital?")
                    self.assertEqual(body["instructions"], engine.system_prompt)
                    self.assertEqual(body["max_output_tokens"], 75)
                else:
                    self.assertEqual(body["max_tokens"], 75)
        self.assertEqual(len(self.requests), 5)

    def test_cached_responses_are_typed_and_scoped_to_credentials(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("platformdirs.user_cache_dir", return_value=root))
        for key, city in (("secret-1", "Paris"), ("secret-2", "Rome")):
            os.environ["XINDU_API_KEY"] = key
            self.replies["Answer"] = {"value": city}
            for _ in range(2):
                engine = create_llm_engine(GPT, use_cache=True)
                with engine.cache:
                    result = engine.generate("Capital?", response_format=Answer)
                    self.assertEqual(result, Answer(value=city))
                    for cache_key in engine.cache.iterkeys():
                        self.assertNotIn("secret", cache_key)
        self.assertEqual(len(self.requests), 2)

    def test_chat_falls_back_to_typed_json_on_explicit_format_rejection(self):
        self.text = '{"value": "Paris"}'
        engine = create_llm_engine(CLAUDE)
        self.assertEqual(
            engine.generate("q", response_format=Answer), Answer(value="Paris")
        )
        self.assertEqual(
            [r.url.path for r in self.requests], ["/v1/chat/completions"] * 2
        )

    def test_incomplete_empty_and_refused_replies_are_not_cached_or_retried(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("platformdirs.user_cache_dir", return_value=root))
        engine = create_llm_engine(GPT, use_cache=True)
        with engine.cache:
            self.status = "incomplete"
            with self.assertRaisesRegex(ValueError, "incomplete"):
                engine.generate("q")
            self.status = "completed"
            self.text = ""
            self.assertEqual(engine.generate("q"), "")
            self.refusal = "Cannot answer."
            self.assertEqual(engine.generate("q", response_format=Answer), self.refusal)
            self.assertEqual(list(engine.cache.iterkeys()), [])
        self.assertEqual(len(self.requests), 3)

    def test_responses_rejects_invalid_schema_and_unrelated_errors_once(self):
        engine = create_llm_engine(GPT)
        for error in (
            {
                "param": "text.format",
                "code": "invalid_json_schema",
                "message": "Invalid schema",
            },
            {"param": "max_output_tokens", "message": "Too low for text.format"},
            {"message": "Invalid request"},
            {
                "message": "Unsupported parameter: max_output_tokens when using text.format"
            },
        ):
            with self.subTest(error=error):
                self.format_error = (400, error)
                with self.assertRaises(BadRequestError):
                    engine.generate("q", response_format=Answer)
        self.format_error = None
        self.assertEqual(
            engine.generate("q", response_format=Answer), Answer(value="Paris")
        )
        self.assertEqual(len(self.requests), 5)

    def test_invalid_structured_reply_does_not_trigger_another_generation(self):
        engine = create_llm_engine(GPT)
        self.replies["Answer"] = {"wrong_field": "Paris"}
        with self.assertRaises(ValidationError):
            engine.generate("q", response_format=Answer)
        self.assertEqual(len(self.requests), 1)

    def test_nested_format_error_does_not_disable_other_schemas(self):
        for status, exception in (
            (400, BadRequestError),
            (422, UnprocessableEntityError),
        ):
            with self.subTest(status=status):
                engine = create_llm_engine(GPT)
                self.requests.clear()
                self.format_error = (
                    status,
                    {
                        "message": "Unsupported parameter: 'text.format.schema.properties.city.minLength'"
                    },
                )
                with self.assertRaises(exception):
                    engine.generate("q", response_format=City)
                self.format_error = None
                self.assertEqual(
                    engine.generate("q", response_format=Answer), Answer(value="Paris")
                )
                self.assertEqual(
                    [
                        json.loads(r.content)["text"]["format"]["name"]
                        for r in self.requests
                    ],
                    ["City", "Answer"],
                )

    def test_unfinished_message_cannot_supply_text_or_a_stop_signal(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("platformdirs.user_cache_dir", return_value=root))
        self.text = "Par"
        self.message_status = "incomplete"
        self.replies["MemoryVerification"] = {
            "analysis": "partial",
            "stop_signal": True,
        }
        engine = create_llm_engine(GPT, use_cache=True)
        with engine.cache:
            for fmt in (None, MemoryVerification):
                with (
                    self.subTest(fmt=fmt),
                    self.assertRaisesRegex(ValueError, "incomplete"),
                ):
                    engine.generate("q", response_format=fmt)
            self.assertEqual(list(engine.cache.iterkeys()), [])
        self.message_status = "completed"
        self.text = "Paris"
        fresh = create_llm_engine(GPT, use_cache=True)
        with fresh.cache:
            self.assertEqual(fresh.generate("q"), "Paris")
        self.assertEqual(len(self.requests), 3)

    def test_responses_solver_plans_calls_a_tool_and_verifies(self):
        self.run_solver()

    def test_solver_handles_split_tool_command(self):
        self.split_format = "ToolCommand"
        self.run_solver()

    def test_solver_handles_split_verification(self):
        self.split_format = "MemoryVerification"
        self.run_solver()

    def test_responses_solver_continues_after_explicit_format_rejection(self):
        self.format_error = (
            400,
            {"param": "text.format", "message": "Unsupported parameter: text.format"},
        )
        self.run_solver()
        self.assertEqual(sum("text" in json.loads(r.content) for r in self.requests), 3)

    def test_422_rejecting_text_format_uses_typed_fallback(self):
        self.format_error = (
            422,
            {"message": "This model does not support text.format"},
        )
        self.text = '{"value": "Paris"}'
        engine = create_llm_engine(GPT)
        self.assertEqual(
            engine.generate("q", response_format=Answer), Answer(value="Paris")
        )
        self.assertEqual(len(self.requests), 2)

    def run_solver(self):
        tool = "Keenable_Search_Tool"
        command = json.dumps([{"query": "capital of France", "num_results": 1}])
        self.replies = {
            "QueryAnalysis": {
                "concise_summary": "Capital of France?",
                "required_skills": "Lookup",
                "relevant_tools": tool,
                "additional_considerations": "None",
            },
            "NextStep": {
                "justification": "Check the capital.",
                "context": "France",
                "sub_goal": "Find the capital.",
                "tool_name": tool,
            },
            "ToolCommand": {
                "analysis": "Search",
                "explanation": "Look up the capital.",
                "command": command,
            },
            "MemoryVerification": {"analysis": "Found Paris.", "stop_signal": True},
        }
        if self.format_error:
            self.plain_replies = map(json.dumps, self.replies.values())
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(
            patch.dict(sys.modules, {"tools.keenable_search.tool": search_tool})
        )
        tool_dir = str(Path(search_tool.__file__).parent)
        self.enterContext(
            patch(
                "octotools.models.initializer.os.walk",
                return_value=[(tool_dir, [], ["tool.py"])],
            )
        )
        response = Mock(status_code=200)
        response.json.return_value = {
            "results": [
                {"title": "France", "url": "https://example.test", "snippet": "Paris"}
            ]
        }
        post = self.enterContext(
            patch.object(search_tool.requests, "post", return_value=response)
        )
        solver = construct_solver(
            llm_engine_name=GPT,
            enabled_tools=[tool],
            root_cache_dir=root,
            max_steps=2,
            verbose=False,
        )
        result = solver.solve("What is the capital of France?")
        post.assert_called_once()
        self.assertEqual(result["memory"]["Action Step 1"]["command"], command)
        self.assertEqual(result["final_output"], "Paris")
        self.assertEqual(result["step_count"], 1)
        self.assertTrue(all(r.url.path == "/v1/responses" for r in self.requests))
        if self.split_format:
            formats = [
                json.loads(r.content)["text"]["format"]
                for r in self.requests
                if "text" in json.loads(r.content)
            ]
            self.assertEqual([fmt["name"] for fmt in formats], list(self.replies))
            for fmt in formats:
                self.assertTrue(fmt["strict"])
                self.assertFalse(fmt["schema"]["additionalProperties"])
