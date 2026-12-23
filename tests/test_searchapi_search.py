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
from octotools.tools.searchapi_search.tool import SearchApi_Search_Tool

KEY_ERROR = [{"error": "Set a valid SEARCHAPI_API_KEY environment variable."}]
NUM_RESULTS_ERROR = [{"error": "num_results must be an integer between 1 and 10."}]
QUERY_LENGTH_ERROR = [{"error": "query must be at most 500 characters."}]
NO_RESULTS = [{"error": "No results found."}]
FIXED_ERROR = [{"error": "SearchApi search failed or returned invalid data."}]
TOOL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "octotools", "tools", "searchapi_search",
)


def fake_response(status_code=200, payload=None, reason="OK"):
    response = MagicMock()
    response.status_code = status_code
    response.reason = reason
    response.json.return_value = payload if payload is not None else {}
    return response


def google_payload():
    return {
        "search_metadata": {"status": "Success"},
        "organic_results": [
            {"position": 1, "title": "Python", "link": "https://www.python.org/",
             "domain": "www.python.org", "snippet": "Official site."},
            {"position": 2, "title": "Broken", "link": "not-a-url", "snippet": "Not a URL."},
            {"position": 3, "title": "Docs", "link": "https://www.google.com/goto?url=CAESabc",
             "domain": "docs.python.org", "snippet": "Documentation."},
            {"position": 4, "title": "Extra", "link": "https://example.org/", "snippet": "Over the limit."},
        ],
    }


class SearchApiSearchTests(unittest.TestCase):
    def setUp(self):
        self.secret = "synthetic-searchapi-credential"
        patcher = patch.dict("os.environ", {"SEARCHAPI_API_KEY": self.secret})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tool = SearchApi_Search_Tool()

    def discover(self, enabled_tools):
        # Isolate discovery from unrelated tools and their dependencies.
        with patch(
            "octotools.models.initializer.os.walk",
            return_value=[(TOOL_DIR, [], ["tool.py"])],
        ), contextlib.redirect_stdout(io.StringIO()):
            return Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")

    def test_default_discovery_excludes_tool_with_and_without_key(self):
        self.assertFalse(SearchApi_Search_Tool.load_with_all)
        for env in ({"SEARCHAPI_API_KEY": self.secret}, {}):
            with self.subTest(has_key=bool(env)), patch.dict("os.environ", env, clear=True), \
                    patch("requests.get") as get:
                selected = self.discover(["all"])
                self.assertNotIn("SearchApi_Search_Tool", selected.available_tools)
                self.assertNotIn("SearchApi_Search_Tool", selected.toolbox_metadata)
                get.assert_not_called()

    def test_explicit_selection_includes_tool_without_network_or_key_metadata(self):
        with patch("requests.get") as get:
            selected = self.discover(["SearchApi_Search_Tool"])
        self.assertEqual(selected.available_tools, ["SearchApi_Search_Tool"])
        self.assertIn("SearchApi_Search_Tool", selected.toolbox_metadata)
        self.assertNotIn(self.secret, json.dumps(selected.toolbox_metadata))
        get.assert_not_called()

    def test_missing_or_malformed_key_returns_fixed_error_without_request(self):
        for key in (None, "", "<your-searchapi-api-key>", "bad key", "bad-key\r\nX-Injected: 1", "kéy"):
            with self.subTest(key=key):
                env = {} if key is None else {"SEARCHAPI_API_KEY": key}
                with patch.dict("os.environ", env, clear=True):
                    tool = SearchApi_Search_Tool()
                with patch("requests.get") as get:
                    result = tool.execute(query="python")
                get.assert_not_called()
                self.assertEqual(result, KEY_ERROR)
                if key:
                    self.assertNotIn(key, json.dumps(result))

    def test_invalid_inputs_return_fixed_errors_without_request(self):
        for arguments, error in (
            ({"query": ""}, "query must be a nonempty string."),
            ({"query": " "}, "query must be a nonempty string."),
            ({"query": None}, "query must be a nonempty string."),
            ({"query": "python", "num_results": None}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": 0}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": 11}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": "5"}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": 2.5}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "num_results": True}, NUM_RESULTS_ERROR[0]["error"]),
            ({"query": "python", "gl": "usa"}, "gl must be a two-letter country code, e.g. 'us'."),
            ({"query": "python", "gl": "u1"}, "gl must be a two-letter country code, e.g. 'us'."),
            ({"query": "python", "time_range": "hour"}, "time_range must be one of: day, week, month, year."),
        ):
            with self.subTest(arguments=arguments), patch("requests.get") as get:
                self.assertEqual(self.tool.execute(**arguments), [{"error": error}])
                get.assert_not_called()

    def test_query_length_boundary(self):
        with patch("requests.get", return_value=fake_response(payload=google_payload())) as get:
            result = self.tool.execute(query="a" * 500, num_results=2)
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.kwargs["params"]["q"], "a" * 500)
        self.assertEqual(len(result), 2)
        with patch("requests.get") as get:
            self.assertEqual(self.tool.execute(query="a" * 501), QUERY_LENGTH_ERROR)
        get.assert_not_called()

    def test_maps_results_and_sends_bearer_key(self):
        with patch("requests.get", return_value=fake_response(payload=google_payload())) as get:
            result = self.tool.execute(query="python", num_results=2)

        self.assertEqual(result, [
            {"title": "Python", "link": "https://www.python.org/", "snippet": "Official site.",
             "domain": "www.python.org"},
            {"title": "Docs", "link": "https://www.google.com/goto?url=CAESabc", "snippet": "Documentation.",
             "domain": "docs.python.org"},
        ])
        self.assertEqual(get.call_args.args[0], "https://www.searchapi.io/api/v1/search")
        kwargs = get.call_args.kwargs
        self.assertEqual(kwargs["params"], {"engine": "google", "q": "python"})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + self.secret)
        self.assertEqual(kwargs["headers"]["User-Agent"], "octotools")
        self.assertFalse(kwargs["allow_redirects"])
        self.assertNotIn(self.secret, str(kwargs["params"]))

    def test_result_without_domain_omits_the_field(self):
        with patch("requests.get", return_value=fake_response(payload=google_payload())):
            result = self.tool.execute(query="python", num_results=3)
        self.assertEqual(result[2], {"title": "Extra", "link": "https://example.org/", "snippet": "Over the limit."})

    def test_results_without_a_valid_hostname_are_skipped(self):
        for link in (
            "https://", "https:///path", "https://:443/", "https://[", "https://exa mple.org/",
            "https://example.org/\n", "ftp://example.org/", "", None, 7,
        ):
            payload = {"organic_results": [
                {"title": "Malformed", "link": link, "snippet": "Skipped."},
                {"title": "Valid", "link": "https://example.org/", "snippet": "Kept."},
            ]}
            with self.subTest(link=link), \
                    patch("requests.get", return_value=fake_response(payload=payload)):
                result = self.tool.execute(query="python")
                self.assertEqual([item["title"] for item in result], ["Valid"])

    def test_invalid_ports_do_not_take_the_only_slot(self):
        for link in ("https://example.org:bad/page", "https://example.org:99999/"):
            payload = google_payload()
            payload["organic_results"].insert(0, {"title": "Malformed", "link": link})
            with self.subTest(link=link), patch("requests.get", return_value=fake_response(payload=payload)):
                result = self.tool.execute(query="python", num_results=1)
                self.assertEqual([item["link"] for item in result], ["https://www.python.org/"])

    def test_country_and_time_range_are_sent(self):
        with patch("requests.get", return_value=fake_response(payload=google_payload())) as get:
            self.tool.execute(query="python", gl="GB", time_range="week")
        self.assertEqual(get.call_args.kwargs["params"],
                         {"engine": "google", "q": "python", "gl": "gb", "time_period": "last_week"})

    def transport_headers(self):
        """Run the real Requests stack with a .netrc present and return the headers it would send."""
        sent = []

        def send(adapter, request, **kwargs):
            sent.append(request)
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps(google_payload()).encode()
            response.headers["Content-Type"] = "application/json"
            response.request = request
            response.url = request.url
            return response

        with tempfile.TemporaryDirectory() as home:
            netrc_path = os.path.join(home, ".netrc")
            with open(netrc_path, "w") as netrc_file:
                netrc_file.write(
                    "machine www.searchapi.io login netrc-user password netrc-password\n"
                    "default login default-user password default-password\n"
                )
            os.chmod(netrc_path, 0o600)
            env = {"HOME": home, "NETRC": netrc_path, "SEARCHAPI_API_KEY": self.secret}
            with patch.dict("os.environ", env, clear=True):
                tool = SearchApi_Search_Tool()
                with patch("requests.adapters.HTTPAdapter.send", autospec=True, side_effect=send):
                    control = requests.get("https://www.searchapi.io/api/v1/search")
                    result = tool.execute(query="python", num_results=2)
        self.assertTrue(control.request.headers["Authorization"].startswith("Basic "))
        self.assertEqual(len(result), 2)
        self.assertEqual(len(sent), 2)
        return sent[1].headers

    def test_netrc_does_not_override_bearer_key_at_transport(self):
        self.assertEqual(self.transport_headers()["Authorization"], "Bearer " + self.secret)

    def test_empty_results(self):
        for payload in (
            {"search_metadata": {"status": "Success"}, "error": "Google didn't return any results."},
            {"error": "Google didn't return any results."},
            {"search_metadata": {"status": "Success"}},
            {"search_metadata": {"status": "Success"}, "organic_results": []},
            {"organic_results": [{"title": "No link", "snippet": "Skipped."}]},
        ):
            with self.subTest(payload=payload), \
                    patch("requests.get", return_value=fake_response(payload=payload)):
                self.assertEqual(self.tool.execute(query="python"), NO_RESULTS)

    def test_provider_errors_use_fixed_messages_without_credentials(self):
        for status, guidance in (
            (401, " Check your SearchApi API key."),
            (429, " Try again later after the rate limit resets."),
            (500, ""),
        ):
            with self.subTest(status=status):
                response = fake_response(status, {"error": "Invalid key " + self.secret}, "Bearer " + self.secret)
                with patch("requests.get", return_value=response):
                    result = self.tool.execute(query="python")
                self.assertEqual(result, [{"error": f"SearchApi search failed (HTTP {status}).{guidance}"}])
                self.assertNotIn(self.secret, json.dumps(result))

    def test_exceptions_and_malformed_data_use_fixed_message_without_credentials(self):
        with patch("requests.get", side_effect=ValueError("Invalid header value b'Bearer " + self.secret + "'")):
            result = self.tool.execute(query="python")
        self.assertEqual(result, FIXED_ERROR)
        self.assertNotIn(self.secret, json.dumps(result))
        bad_json = fake_response()
        bad_json.json.side_effect = ValueError("not json")
        for response in (
            bad_json,
            fake_response(payload=[]),
            fake_response(payload={"search_metadata": {"status": "Processing"}}),
            fake_response(payload={"error": "Something else went wrong " + self.secret}),
            fake_response(payload={"error": "Quota reached", "organic_results": []}),
            fake_response(payload={"organic_results": {"link": "https://example.org/"}}),
            fake_response(payload={"organic_results": ["https://example.org/"]}),
            fake_response(payload={"organic_results": [{"link": "https://example.org/", "title": 1}]}),
        ):
            with self.subTest(response=response), patch("requests.get", return_value=response):
                result = self.tool.execute(query="python")
                self.assertEqual(result, FIXED_ERROR)
                self.assertNotIn(self.secret, json.dumps(result))

    def test_bad_num_results_does_not_abort_executor_batch(self):
        self.discover(["SearchApi_Search_Tool"])  # puts the toolbox on the import path
        executor = Executor("gpt-4o", available_tools=["SearchApi_Search_Tool"])
        with tempfile.TemporaryDirectory() as cache_dir:
            executor.set_query_cache_dir(cache_dir)
            command = json.dumps([
                {"query": "python", "num_results": None},
                {"query": "python", "num_results": 2},
            ])
            with patch("requests.get", return_value=fake_response(payload=google_payload())) as get:
                results = executor.execute_tool_command("SearchApi_Search_Tool", command)
        self.assertIsInstance(results, list, results)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], NUM_RESULTS_ERROR)
        self.assertEqual([item["link"] for item in results[1]],
                         ["https://www.python.org/", "https://www.google.com/goto?url=CAESabc"])
        self.assertEqual(get.call_count, 1)


if __name__ == "__main__":
    unittest.main()
