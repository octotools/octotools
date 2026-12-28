import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.specstream_search.tool import SpecStream_Search_Tool


def fake_response(status_code=200, payload=None, reason="OK"):
    response = MagicMock()
    response.status_code = status_code
    response.reason = reason
    response.json.return_value = payload if payload is not None else {}
    return response


class SpecStreamSearchTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict("os.environ", {"SPECSTREAM_API_KEY": "test-key"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tool = SpecStream_Search_Tool()

    def test_missing_key_returns_error(self):
        with patch.dict("os.environ", {}, clear=True):
            tool = SpecStream_Search_Tool()
        with patch("requests.get") as get:
            result = tool.execute(query="python")
        get.assert_not_called()
        self.assertIn("SPECSTREAM_API_KEY", result[0]["error"])

    def test_malformed_keys_are_rejected_before_request(self):
        for key in ("<your-specstream-api-key>", "bad key", "secret\r\nvalue", "kéy"):
            with self.subTest(key=key), patch.dict(os.environ, {"SPECSTREAM_API_KEY": key}):
                with patch("requests.get") as get:
                    result = SpecStream_Search_Tool().execute(query="python")
                get.assert_not_called()
                self.assertIn("SPECSTREAM_API_KEY", result[0]["error"])
                self.assertNotIn(key, result[0]["error"])

    def test_errors_do_not_echo_credentials(self):
        secret = self.tool.api_key
        for source, failure in (
            ("exception", requests.exceptions.InvalidHeader(f"Invalid header: Bearer {secret}")),
            ("message", fake_response(401, {"error": {"message": f"Invalid key: {secret}"}})),
            ("reason", fake_response(503, reason=secret)),
        ):
            with self.subTest(source=source), patch("requests.get", side_effect=[failure]) as get:
                result = self.tool.execute(query="python")
                get.assert_called_once()
                self.assertIn("error", result[0])
                self.assertNotIn(secret, result[0]["error"])

    def test_invalid_arguments_do_not_call_provider(self):
        for arguments in (
            {"query": None},
            {"query": "  "},
            {"query": "python", "num_results": True},
            {"query": "python", "num_results": 1.5},
            {"query": "python", "num_results": "invalid"},
        ):
            with self.subTest(arguments=arguments), patch("requests.get") as get:
                result = self.tool.execute(**arguments)
                get.assert_not_called()
                self.assertIn("error", result[0])

    def test_executor_preserves_results_around_null_count(self):
        name = "SpecStream_Search_Tool"
        selected = Initializer(enabled_tools=[name], model_string="gpt-4o")
        executor = Executor("gpt-4o", available_tools=selected.available_tools)
        calls = [
            {"query": "first"},
            {"query": "invalid", "num_results": None},
            {"query": "last"},
        ]
        responses = [
            fake_response(payload={"data": {"sources": [{"url": url}]}})
            for url in ("https://first.example", "https://last.example")
        ]
        with tempfile.TemporaryDirectory() as cache, patch("requests.get", side_effect=responses) as get:
            executor.set_query_cache_dir(cache)
            results = executor.execute_tool_command(name, json.dumps(calls))
        sent = [call.kwargs["params"]["q"] for call in get.call_args_list]
        self.assertEqual(sent, ["first", "last"])
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0][0]["link"], "https://first.example")
        self.assertIn("num_results", results[1][0]["error"])
        self.assertEqual(results[2][0]["link"], "https://last.example")

    def test_sends_query_and_bearer_key(self):
        with patch("requests.get", return_value=fake_response(payload={"ok": True, "data": {"sources": []}})) as get:
            self.tool.execute(query="python", num_results=3)
        self.assertEqual(get.call_args.args[0], "https://api.specstream.ai/v1/web-search")
        kwargs = get.call_args.kwargs
        self.assertEqual(kwargs["params"], {"q": "python", "num": 3, "speed": "fast"})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertNotIn("test-key", str(kwargs["params"]))

    def test_maps_sources_inside_data(self):
        payload = {"ok": True, "data": {"sources": [
            {"url": "https://www.python.org/", "title": "Python", "snippet": "Official site.",
             "published": "2025-01-02"},
            {"url": "", "title": "No URL", "snippet": "Skipped."},
            {"url": "https://docs.python.org/3/", "title": "Docs", "snippet": "",
             "highlights": ["Python 3", "documentation."], "published": None},
            {"url": "https://example.org/", "title": "Extra", "snippet": "Over the limit."},
        ]}}
        with patch("requests.get", return_value=fake_response(payload=payload)):
            result = self.tool.execute(query="python", num_results=2)

        self.assertEqual(result, [
            {"title": "Python", "link": "https://www.python.org/", "snippet": "Official site.",
             "published_date": "2025-01-02"},
            {"title": "Docs", "link": "https://docs.python.org/3/", "snippet": "Python 3 documentation."},
        ])

    def test_top_level_sources_are_not_read(self):
        payload = {"sources": [{"url": "https://www.python.org/", "title": "Python", "snippet": "Official site."}]}
        with patch("requests.get", return_value=fake_response(payload=payload)):
            result = self.tool.execute(query="python")
        self.assertEqual(result, [{"error": "No results found."}])

    def test_num_results_is_capped_at_twenty(self):
        with patch("requests.get", return_value=fake_response(payload={"ok": True, "data": {"sources": []}})) as get:
            result = self.tool.execute(query="python", num_results=100)
        self.assertEqual(get.call_args.kwargs["params"]["num"], 20)
        self.assertEqual(result, [{"error": "No results found."}])

    def test_api_error_message_is_reported(self):
        payload = {"error": {"code": "insufficient_credit", "message": "Out of credit", "details": {}}}
        with patch("requests.get", return_value=fake_response(402, payload, "Payment Required")):
            result = self.tool.execute(query="python")
        self.assertEqual(result, [{"error": "SpecStream API error (HTTP 402): Out of credit"}])

    def test_loaded_only_when_named_in_enabled_tools(self):
        # Isolate discovery from unrelated tools and their dependencies.
        tool_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "octotools", "tools", "specstream_search",
        )
        with patch(
            "octotools.models.initializer.os.walk",
            return_value=[(tool_dir, [], ["tool.py"])],
        ), patch("requests.get") as get:
            for enabled_tools, loaded in ((["all"], False), (["SpecStream_Search_Tool"], True)):
                with self.subTest(enabled_tools=enabled_tools):
                    selected = Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")
                    self.assertEqual("SpecStream_Search_Tool" in selected.available_tools, loaded)
                    self.assertEqual("SpecStream_Search_Tool" in selected.toolbox_metadata, loaded)
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
