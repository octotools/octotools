import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
import openai
from pydantic import BaseModel

from octotools.engine.factory import create_llm_engine
from octotools.engine.martllm import MARTLLM_DEFAULT_BASE_URL, ChatMartLLM


class Answer(BaseModel):
    value: str


class FakeMartLLM:
    """httpx transport standing in for api.martllm.com (no network)."""

    def __init__(self, supported_parameters=None, reject_format=False, text_answer="plain",
                 finish_reason="stop", refusal=None):
        self.supported_parameters = supported_parameters
        self.reject_format = reject_format
        self.text_answer = text_answer
        self.finish_reason = finish_reason
        self.refusal = refusal
        self.requests = []

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def __call__(self, request):
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            entry = {"id": "deepseek/deepseek-v3.1", "object": "model"}
            if self.supported_parameters is not None:
                entry["supported_parameters"] = self.supported_parameters
            return httpx.Response(200, json={"object": "list", "data": [entry]})
        body = json.loads(request.content)
        if body.get("response_format") and self.reject_format:
            return httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
        content = json.dumps({"value": "v"}) if body.get("response_format") else self.text_answer
        message = {"role": "assistant", "content": content}
        if self.refusal is not None:
            message = {"role": "assistant", "content": None, "refusal": self.refusal}
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": self.finish_reason, "message": message}],
        })

    def chat_bodies(self):
        return [json.loads(r.content) for r in self.requests if r.method == "POST"]


def engine(server, env=None, **kwargs):
    with patch.dict(os.environ, {"MARTLLM_API_KEY": "k", **(env or {})}):
        return ChatMartLLM("martllm/deepseek/deepseek-v3.1", http_client=server.client(), **kwargs)


class MartLLMEngineTests(unittest.TestCase):
    def test_factory_routes_martllm_prefix(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "k"}):
            llm = create_llm_engine("martllm/deepseek/deepseek-v3.1")
        self.assertIsInstance(llm, ChatMartLLM)
        self.assertEqual(llm.model_string, "deepseek/deepseek-v3.1")
        self.assertEqual(llm.base_url, MARTLLM_DEFAULT_BASE_URL)
        self.assertEqual(llm.client.max_retries, 0)

    def test_missing_key_is_reported(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MARTLLM_API_KEY"):
                ChatMartLLM("martllm/deepseek/deepseek-v3.1")

    def test_base_url_override(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "k", "MARTLLM_API_BASE": "http://localhost:9/v1"}):
            llm = ChatMartLLM("martllm/deepseek/deepseek-v3.1")
        self.assertEqual(llm.base_url, "http://localhost:9/v1")

    def test_plain_request_sends_model_without_prefix_once(self):
        server = FakeMartLLM()
        self.assertEqual(engine(server).generate("q"), "plain")
        bodies = server.chat_bodies()
        self.assertEqual(len(bodies), 1)
        self.assertEqual(bodies[0]["model"], "deepseek/deepseek-v3.1")

    def test_structured_output(self):
        server = FakeMartLLM()
        self.assertEqual(engine(server).generate("q", response_format=Answer), Answer(value="v"))

    def test_generic_400_falls_back_when_catalog_lacks_structured_outputs(self):
        server = FakeMartLLM(supported_parameters=["max_tokens", "temperature"], reject_format=True)
        self.assertEqual(engine(server).generate("q", response_format=Answer), "plain")

    def test_generic_400_is_raised_when_catalog_lists_structured_outputs(self):
        server = FakeMartLLM(supported_parameters=["response_format", "structured_outputs"], reject_format=True)
        with self.assertRaises(Exception):
            engine(server).generate("q", response_format=Answer)
        self.assertEqual(len(server.chat_bodies()), 1)

    def test_text_fallback_returns_the_pydantic_model_when_the_text_is_matching_json(self):
        # Relevant_Patch_Zoomer_Tool reads response.patch: a model without
        # JSON-schema support must still hand it a PatchZoomerResponse.
        server = FakeMartLLM(supported_parameters=["max_tokens"], reject_format=True,
                             text_answer='```json\n{"value": "v"}\n```')
        llm = engine(server)
        self.assertEqual(llm.generate("q", response_format=Answer), Answer(value="v"))
        # Later calls go straight to the text path: one request each.
        self.assertEqual(llm.generate("q2", response_format=Answer), Answer(value="v"))
        self.assertEqual(len(server.chat_bodies()), 3)
        self.assertNotIn("response_format", server.chat_bodies()[-1])

    def test_text_fallback_keeps_text_that_does_not_match_the_schema(self):
        server = FakeMartLLM(supported_parameters=["max_tokens"], reject_format=True,
                             text_answer='{"other": 1}')
        self.assertEqual(engine(server).generate("q", response_format=Answer), '{"other": 1}')

    def test_openai_org_and_project_from_the_environment_are_not_sent(self):
        server = FakeMartLLM()
        llm = engine(server, env={"OPENAI_ORG_ID": "org-x", "OPENAI_PROJECT_ID": "proj-x"})
        llm.generate("q")
        llm.generate("q", response_format=Answer)
        self.assertTrue(server.requests)
        for request in server.requests:
            self.assertNotIn("openai-organization", request.headers)
            self.assertNotIn("openai-project", request.headers)

    def test_explicit_organization_is_kept(self):
        llm = engine(FakeMartLLM(), organization="org-explicit")
        self.assertEqual(llm.client.organization, "org-explicit")

    def test_header_values_never_reach_the_disk_cache(self):
        secret = "Bearer sk-secret-value"
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.martllm.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeMartLLM()
            llm = engine(server, use_cache=True)
            self.assertEqual(llm.generate("q", extra_headers={"Authorization": secret}), "plain")
            # Same call again is a cache hit, a different header is not.
            llm.generate("q", extra_headers={"Authorization": secret})
            llm.generate("q", extra_headers={"Authorization": "Bearer other"})
            self.assertEqual(len(server.chat_bodies()), 2)
            keys = list(llm.cache.iterkeys())
            self.assertEqual(len(keys), 2)
            for key in keys:
                self.assertNotIn("sk-secret-value", str(key))
                self.assertNotIn("Bearer other", str(key))
            llm.cache.close()

    def test_cache_file_is_named_for_martllm(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.martllm.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            llm = engine(FakeMartLLM(), use_cache=True)
        self.assertTrue(llm.cache_path.endswith("cache_martllm_deepseek_deepseek-v3.1.db"))


class MartLLMReviewRegressions(unittest.TestCase):
    """The four cases from the maintainer review of 2026-12-25."""

    def test_prose_quoting_an_earlier_verdict_is_not_structured(self):
        text = 'Earlier the model said {"value": "old"}. Conclusion: CONTINUE'
        self.assertIsNone(ChatMartLLM._parse_json_text(text, Answer))

    def test_a_wholly_json_reply_still_parses(self):
        self.assertEqual(ChatMartLLM._parse_json_text('{"value": "v"}', Answer), Answer(value="v"))

    def test_a_fence_still_parses_but_prose_after_it_does_not(self):
        self.assertEqual(ChatMartLLM._parse_json_text('```json\n{"value": "v"}\n```', Answer), Answer(value="v"))
        self.assertIsNone(ChatMartLLM._parse_json_text('```json\n{"value": "v"}\n```\nmore prose', Answer))

    def test_explicit_none_organization_is_treated_as_omitted(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "k", "OPENAI_ORG_ID": "org-x",
                                     "OPENAI_PROJECT_ID": "proj-x"}):
            llm = ChatMartLLM("martllm/deepseek/deepseek-v3.1", organization=None, project=None)
        self.assertIsNone(llm.client.organization)
        self.assertIsNone(llm.client.project)

    def test_explicit_organization_is_kept(self):
        with patch.dict(os.environ, {"MARTLLM_API_KEY": "k"}):
            llm = ChatMartLLM("martllm/deepseek/deepseek-v3.1", organization="org-y")
        self.assertEqual(llm.client.organization, "org-y")

    def test_blank_reply_is_not_cached_and_returns_a_string(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.martllm.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeMartLLM(text_answer="   ")
            llm = engine(server, use_cache=True)
            llm.generate("q")
            llm.generate("q")
            # A blank must not have been written, so both calls hit the server.
            self.assertEqual(len(server.chat_bodies()), 2)
            llm.cache.close()

    def test_null_content_refusal_does_not_raise_later(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "octotools.engine.martllm.platformdirs.user_cache_dir", return_value=cache_dir
        ):
            server = FakeMartLLM(refusal="I can't help with that.")
            llm = engine(server, use_cache=True)
            for _ in range(2):
                result = llm.generate("q")
                self.assertEqual(result, "I can't help with that.")
                result.strip()  # what the executor does with the reply
            # The refusal was not cached: both calls reached the server.
            self.assertEqual(len(server.chat_bodies()), 2)
            self.assertEqual(list(llm.cache.iterkeys()), [])
            llm.cache.close()

    def test_png_and_webp_keep_their_media_type(self):
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 8
        webp = b"RIFF" + b"\x00" * 4 + b"WEBP" + b"0" * 8
        jpeg = b"\xff\xd8\xff" + b"0" * 8
        self.assertEqual(ChatMartLLM._sniff_image_mime(png), "image/png")
        self.assertEqual(ChatMartLLM._sniff_image_mime(webp), "image/webp")
        self.assertEqual(ChatMartLLM._sniff_image_mime(jpeg), "image/jpeg")
        formatted = ChatMartLLM._format_content([png])
        self.assertTrue(formatted[0]["image_url"]["url"].startswith("data:image/png;base64,"))


class MartLLMSecondReviewRegressions(unittest.TestCase):
    """The two cases from the maintainer review of 2026-12-26."""

    def _cached_engine(self, cache_dir, server):
        with patch("octotools.engine.martllm.platformdirs.user_cache_dir", return_value=cache_dir):
            return engine(server, use_cache=True)

    def test_length_and_content_filter_raise_once_and_are_not_cached(self):
        for reason, error in (("length", openai.LengthFinishReasonError),
                              ("content_filter", openai.ContentFilterFinishReasonError)):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as cache_dir:
                server = FakeMartLLM(text_answer="partial ans", finish_reason=reason)
                llm = self._cached_engine(cache_dir, server)
                with self.assertRaises(error):
                    llm.generate("q")
                # One request only, and nothing written for the next run.
                self.assertEqual(len(server.chat_bodies()), 1)
                self.assertEqual(list(llm.cache.iterkeys()), [])
                llm.cache.close()

    def test_length_on_the_structured_text_fallback_raises(self):
        server = FakeMartLLM(supported_parameters=["max_tokens"], reject_format=True,
                             text_answer='{"value": "v', finish_reason="length")
        with self.assertRaises(openai.LengthFinishReasonError):
            engine(server).generate("q", response_format=Answer)

    def test_cached_structured_fallback_keeps_its_type(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            server = FakeMartLLM(supported_parameters=["max_tokens"], reject_format=True,
                                 text_answer='```json\n{"value": "v"}\n```')
            llm = self._cached_engine(cache_dir, server)
            first = llm.generate("q", response_format=Answer)
            requests = len(server.chat_bodies())
            second = llm.generate("q", response_format=Answer)
            self.assertEqual(first, Answer(value="v"))
            self.assertEqual(second, Answer(value="v"))
            self.assertEqual(len(server.chat_bodies()), requests)  # second was a cache hit
            llm.cache.close()

    def test_cached_text_is_parsed_on_a_hit(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            server = FakeMartLLM()
            llm = self._cached_engine(cache_dir, server)
            key = llm._cache_key(llm.system_prompt, "q", 0, 4000, 0.99, Answer, {})
            llm._save_cache(key, {"text": '```json\n{"value": "old"}\n```'})
            self.assertEqual(llm.generate("q", response_format=Answer), Answer(value="old"))
            self.assertEqual(server.chat_bodies(), [])
            llm.cache.close()


class MartLLMFinishTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("platformdirs.user_cache_dir", return_value=root))

    def test_unfinished_reply_is_not_returned_or_cached(self):
        for reason in ("tool_calls", None):
            for fmt in (None, Answer):
                with self.subTest(reason=reason, fmt=fmt):
                    server = FakeMartLLM(finish_reason=reason)
                    llm = engine(server, use_cache=True)
                    prompt = f"question {reason}"
                    with llm.cache:
                        before = len(llm.cache)
                        with self.assertRaisesRegex(ValueError, "finish_reason"):
                            llm.generate(prompt, response_format=fmt)
                        self.assertEqual(len(server.chat_bodies()), 1)
                        self.assertEqual(len(llm.cache), before)
                        server.finish_reason = "stop"
                        expected = Answer(value="v") if fmt else "plain"
                        for _ in range(2):
                            self.assertEqual(llm.generate(prompt, response_format=fmt), expected)
                        self.assertEqual(len(server.chat_bodies()), 2)

    def test_schema_fallback_cannot_turn_intermediate_json_into_an_answer(self):
        server = FakeMartLLM(supported_parameters=["max_tokens"], reject_format=True,
                             text_answer='{"value":"partial"}', finish_reason="tool_calls")
        llm = engine(server, use_cache=True)
        with llm.cache:
            with self.assertRaisesRegex(ValueError, "finish_reason"):
                llm.generate("q", response_format=Answer)
            self.assertEqual(["response_format" in body for body in server.chat_bodies()], [True, False])
            self.assertEqual(len(llm.cache), 0)

    def test_cache_from_before_finish_checks_is_not_reused(self):
        server = FakeMartLLM()
        llm = engine(server, use_cache=True)
        with llm.cache:
            key = json.loads(llm._cache_key(llm.system_prompt, "q", 0, 4000, 0.99, None, {}))
            key.pop("cache_version", None)
            old_key = json.dumps(key, sort_keys=True)
            llm._save_cache(old_key, {"text": "partial"})
            self.assertEqual(llm.generate("q"), "plain")
            self.assertEqual(llm.generate("q"), "plain")
            self.assertEqual(len(server.chat_bodies()), 1)
            self.assertIn(old_key, llm.cache)


if __name__ == "__main__":
    unittest.main()
