import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.firecrawl_search.tool import Firecrawl_Search_Tool

KEY_ERROR = [{"error": "Set a valid FIRECRAWL_API_KEY environment variable, or unset it."}]
NUM_RESULTS_ERROR = [{"error": "num_results must be an integer between 1 and 20."}]
QUERY_LENGTH_ERROR = [{"error": "query must be at most 500 characters."}]
TOOL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "octotools", "tools", "firecrawl_search",
)


def fake_response(status_code=200, payload=None, reason="OK"):
    response = MagicMock()
    response.status_code = status_code
    response.reason = reason
    response.json.return_value = payload if payload is not None else {}
    return response


def web_payload():
    return {"success": True, "data": {"web": [
        {"url": "https://www.python.org/", "title": "Python", "description": "Official site.", "position": 1},
        {"url": "not-a-url", "title": "Broken", "description": "Not a URL.", "position": 2},
        {"url": "https://docs.python.org/3/", "title": "Docs", "description": "Documentation.", "position": 3},
        {"url": "https://example.org/", "title": "Extra", "description": "Over the limit.", "position": 4},
    ]}, "creditsUsed": 2}


class FirecrawlSearchTests(unittest.TestCase):
    def setUp(self):
        self.secret = "synthetic-firecrawl-credential"
        patcher = patch.dict("os.environ", {"FIRECRAWL_API_KEY": self.secret})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tool = Firecrawl_Search_Tool()

    def discover(self, enabled_tools):
        # Isolate discovery from unrelated tools and their dependencies.
        with patch(
            "octotools.models.initializer.os.walk",
            return_value=[(TOOL_DIR, [], ["tool.py"])],
        ), contextlib.redirect_stdout(io.StringIO()):
            return Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")

    def test_default_discovery_excludes_tool_with_and_without_key(self):
        self.assertFalse(Firecrawl_Search_Tool.load_with_all)
        for env in ({"FIRECRAWL_API_KEY": self.secret}, {}):
            with self.subTest(has_key=bool(env)), patch.dict("os.environ", env, clear=True), \
                    patch("requests.post") as post:
                selected = self.discover(["all"])
                self.assertNotIn("Firecrawl_Search_Tool", selected.available_tools)
                self.assertNotIn("Firecrawl_Search_Tool", selected.toolbox_metadata)
                post.assert_not_called()

    def test_explicit_selection_includes_tool_without_network_or_key_metadata(self):
        with patch("requests.post") as post:
            selected = self.discover(["Firecrawl_Search_Tool"])
        self.assertEqual(selected.available_tools, ["Firecrawl_Search_Tool"])
        self.assertIn("Firecrawl_Search_Tool", selected.toolbox_metadata)
        self.assertNotIn(self.secret, json.dumps(selected.toolbox_metadata))
        post.assert_not_called()

    def test_malformed_key_returns_fixed_error_without_request(self):
        for key in ("<your-firecrawl-api-key>", "bad key", "bad-key\r\nX-Injected: 1", "kéy"):
            with self.subTest(key=key):
                with patch.dict("os.environ", {"FIRECRAWL_API_KEY": key}, clear=True):
                    tool = Firecrawl_Search_Tool()
                with patch("requests.post") as post:
                    result = tool.execute(query="python")
                post.assert_not_called()
                self.assertEqual(result, KEY_ERROR)
                self.assertNotIn(key, json.dumps(result))

    def test_missing_key_sends_request_without_authorization(self):
        for env in ({}, {"FIRECRAWL_API_KEY": ""}):
            with self.subTest(env=env):
                with patch.dict("os.environ", env, clear=True):
                    tool = Firecrawl_Search_Tool()
                with patch("requests.post", return_value=fake_response(payload=web_payload())) as post:
                    result = tool.execute(query="python", num_results=2)
                self.assertEqual([item["link"] for item in result],
                                 ["https://www.python.org/", "https://docs.python.org/3/"])
                self.assertNotIn("Authorization", post.call_args.kwargs["headers"])

    def test_invalid_inputs_return_fixed_errors_without_request(self):
        for arguments, error in (
            ({"query": ""}, "query must be a nonempty string."),
            ({"query": " "}, "query must be a nonempty string."),
            ({"query": None}, "query must be a nonempty string."),
            ({"query": "python", "num_results": None}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": 0}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": 21}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": "5"}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": 2.5}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": True}, NUM_RESULTS_ERROR[0]["error"]),
        ):
            with self.subTest(arguments=arguments), patch("requests.post") as post:
                self.assertEqual(self.tool.execute(**arguments), [{"error": error}])
                post.assert_not_called()

    def test_query_length_boundary(self):
        with patch("requests.post", return_value=fake_response(payload=web_payload())) as post:
            result = self.tool.execute(query="a" * 500, num_results=2)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.kwargs["json"]["query"], "a" * 500)
        self.assertEqual(len(result), 2)
        with patch("requests.post") as post:
            self.assertEqual(self.tool.execute(query="a" * 501), QUERY_LENGTH_ERROR)
        post.assert_not_called()

    def transport_headers(self, env):
        """Run the real Requests stack with a .netrc present and return the headers it would send."""
        sent = []

        def send(adapter, request, **kwargs):
            sent.append(request)
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps(web_payload()).encode()
            response.headers["Content-Type"] = "application/json"
            response.request = request
            response.url = request.url
            return response

        with tempfile.TemporaryDirectory() as home:
            netrc_path = os.path.join(home, ".netrc")
            with open(netrc_path, "w") as netrc_file:
                netrc_file.write(
                    "machine api.firecrawl.dev login netrc-user password netrc-password\n"
                    "default login default-user password default-password\n"
                )
            os.chmod(netrc_path, 0o600)
            with patch.dict("os.environ", {"HOME": home, "NETRC": netrc_path, **env}, clear=True):
                tool = Firecrawl_Search_Tool()
                with patch("requests.adapters.HTTPAdapter.send", autospec=True, side_effect=send):
                    control = requests.post("https://api.firecrawl.dev/v2/search", json={})
                    result = tool.execute(query="python", num_results=2)
        self.assertTrue(control.request.headers["Authorization"].startswith("Basic "))
        self.assertEqual(len(result), 2)
        self.assertEqual(len(sent), 2)
        return sent[1].headers

    def test_netrc_does_not_override_bearer_key_at_transport(self):
        headers = self.transport_headers({"FIRECRAWL_API_KEY": self.secret})
        self.assertEqual(headers["Authorization"], "Bearer " + self.secret)

    def test_netrc_not_used_without_key_at_transport(self):
        for env in ({}, {"FIRECRAWL_API_KEY": ""}):
            with self.subTest(env=env):
                self.assertNotIn("Authorization", self.transport_headers(env))

    def test_maps_results_and_sends_bearer_key(self):
        with patch("requests.post", return_value=fake_response(payload=web_payload())) as post:
            result = self.tool.execute(query="python", num_results=2)

        self.assertEqual(result, [
            {"title": "Python", "link": "https://www.python.org/", "snippet": "Official site."},
            {"title": "Docs", "link": "https://docs.python.org/3/", "snippet": "Documentation."},
        ])
        self.assertEqual(post.call_args.args[0], "https://api.firecrawl.dev/v2/search")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["json"], {"query": "python", "limit": 2, "sources": ["web"]})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + self.secret)
        self.assertFalse(kwargs["allow_redirects"])
        self.assertNotIn(self.secret, str(kwargs["json"]))

    def test_empty_results(self):
        for payload in ({"data": {"web": []}}, {"data": {"web": None}}, {"data": {}}, {"data": None}, {}):
            with self.subTest(payload=payload), \
                    patch("requests.post", return_value=fake_response(payload=payload)):
                self.assertEqual(self.tool.execute(query="python"), [{"error": "No results found."}])

    def test_provider_errors_use_fixed_messages_without_credentials(self):
        for status, guidance in (
            (401, " Check your Firecrawl API key."),
            (402, " Check your Firecrawl credits."),
            (429, " Try again later after the rate limit resets."),
            (500, ""),
        ):
            with self.subTest(status=status):
                response = fake_response(status, {"error": "Invalid key " + self.secret}, "Bearer " + self.secret)
                with patch("requests.post", return_value=response):
                    result = self.tool.execute(query="python")
                self.assertEqual(result, [{"error": f"Firecrawl search failed (HTTP {status}).{guidance}"}])
                self.assertNotIn(self.secret, json.dumps(result))

    def test_exceptions_and_malformed_data_use_fixed_message_without_credentials(self):
        fixed = [{"error": "Firecrawl search failed or returned invalid data."}]
        with patch("requests.post", side_effect=ValueError("Invalid header value b'Bearer " + self.secret + "'")):
            result = self.tool.execute(query="python")
        self.assertEqual(result, fixed)
        self.assertNotIn(self.secret, json.dumps(result))
        bad_json = fake_response()
        bad_json.json.side_effect = ValueError("not json")
        for response in (
            bad_json,
            fake_response(payload=[]),
            fake_response(payload={"data": []}),
            fake_response(payload={"data": {"web": {"url": "https://example.org/"}}}),
            fake_response(payload={"data": {"web": ["https://example.org/"]}}),
            fake_response(payload={"data": {"web": [{"url": "https://example.org/", "title": 1}]}}),
        ):
            with self.subTest(response=response), patch("requests.post", return_value=response):
                self.assertEqual(self.tool.execute(query="python"), fixed)

    def test_bad_num_results_does_not_abort_executor_batch(self):
        self.discover(["Firecrawl_Search_Tool"])  # puts the toolbox on the import path
        executor = Executor("gpt-4o", available_tools=["Firecrawl_Search_Tool"])
        with tempfile.TemporaryDirectory() as cache_dir:
            executor.set_query_cache_dir(cache_dir)
            command = json.dumps([
                {"query": "python", "num_results": None},
                {"query": "python", "num_results": 2},
            ])
            with patch("requests.post", return_value=fake_response(payload=web_payload())) as post:
                results = executor.execute_tool_command("Firecrawl_Search_Tool", command)
        self.assertIsInstance(results, list, results)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], NUM_RESULTS_ERROR)
        self.assertEqual([item["link"] for item in results[1]],
                         ["https://www.python.org/", "https://docs.python.org/3/"])
        self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
