import contextlib
import importlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlencode, urlsplit

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer

TOOL_NAME = "SerpApi_Search_Tool"
TOOL_DIR = Path(__file__).resolve().parents[1] / "octotools/tools/serpapi_search"
KEY = "synthetic+serpapi&credential"
KEY_ERROR = [{"error": "Set a valid SERPAPI_API_KEY environment variable."}]
INVALID_RESPONSE = [{"error": "SerpApi search failed or returned invalid data."}]
NO_RESULTS = [{"error": "No results found."}]


def row(position):
    return {
        "position": position,
        "title": f"Python {position}",
        "link": f"https://www.python.org/{position}",
        "snippet": "Official site.",
    }


class SerpApiSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                cls.requests.append(self.path)
                if urlsplit(self.path).path == "/next":
                    status, headers, body = 200, {}, {"organic_results": [row(1)]}
                else:
                    status, headers, body = cls.response
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(worker.join)
        cls.addClassCleanup(server.shutdown)
        cls.url = f"http://127.0.0.1:{server.server_port}"

    def setUp(self):
        type(self).requests = []
        type(self).response = (200, {}, {"organic_results": [row(1)]})
        self.enterContext(
            patch.dict(os.environ, {"SERPAPI_API_KEY": KEY, "no_proxy": "127.0.0.1"})
        )
        self.logs = io.StringIO()
        with contextlib.redirect_stdout(self.logs):
            self.initializer = Initializer(
                enabled_tools=[TOOL_NAME], model_string="gpt-4o"
            )
        native = importlib.import_module("tools.serpapi_search.tool")
        self.enterContext(
            patch.object(native, "_SEARCH_URL", self.url + "/search.json")
        )
        self.opener = native._OPENER
        self.executor = Executor(
            "gpt-4o", available_tools=self.initializer.available_tools
        )
        self.executor.set_query_cache_dir(
            self.enterContext(tempfile.TemporaryDirectory())
        )

    def call(self, **args):
        return self.executor.execute_tool_command(TOOL_NAME, json.dumps([args]))[0]

    def test_explicit_opt_in_and_default_exclusion(self):
        self.assertIn(TOOL_NAME, self.initializer.available_tools)
        self.assertIn(TOOL_NAME, self.initializer.toolbox_metadata)
        self.assertNotIn(KEY, self.logs.getvalue())
        with (
            patch(
                "octotools.models.initializer.os.walk",
                return_value=[(str(TOOL_DIR), [], ["tool.py"])],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            default = Initializer(enabled_tools=["all"], model_string="gpt-4o")
        self.assertNotIn(TOOL_NAME, default.available_tools)
        self.assertNotIn(TOOL_NAME, default.toolbox_metadata)
        self.assertEqual(self.requests, [])

    def test_missing_or_invalid_key_does_not_make_a_request(self):
        for key in (None, "", "<your-serpapi-api-key>", "bad key"):
            with self.subTest(key=key), patch.dict(os.environ):
                if key is None:
                    os.environ.pop("SERPAPI_API_KEY", None)
                else:
                    os.environ["SERPAPI_API_KEY"] = key
                self.assertEqual(self.call(query="python"), KEY_ERROR)
        self.assertEqual(self.requests, [])

    def test_maps_organic_results_and_limits_count(self):
        first = dict(row(1), date="Dec 23, 2026")
        second = row(2)
        del second["snippet"]
        type(self).response = (200, {}, {"organic_results": [first, second, row(3)]})
        query = "Python & asyncio"
        with self.assertNoLogs(level="DEBUG"):
            result = self.call(query=query, num_results=2, gl="GB")
        self.assertEqual(result, [first, dict(second, snippet="")])
        (request,) = self.requests
        parts = urlsplit(request)
        self.assertEqual(parts.path, "/search.json")
        self.assertEqual(
            parse_qs(parts.query),
            {"engine": ["google_light"], "q": [query], "api_key": [KEY], "gl": ["gb"]},
        )

    def test_invalid_links_do_not_take_the_only_slot(self):
        invalid = ["https://", "https://example.com:bad/", "https://example.com:99999/"]
        rows = [dict(row(1), link=link) for link in invalid] + [row(2)]
        type(self).response = (200, {}, {"organic_results": rows})
        self.assertEqual(self.call(query="python", num_results=1), [row(2)])

    def test_no_results_use_the_standard_message(self):
        for body in (
            {"error": "Google Light hasn't returned any results for this query."},
            {"error": "Google hasn't returned any results for this query."},
            {"search_metadata": {"status": "Success"}},
            {"organic_results": []},
            {"organic_results": [dict(row(1), link="not a URL")]},
        ):
            with self.subTest(body=body):
                type(self).response = (200, {}, body)
                self.assertEqual(self.call(query="python"), NO_RESULTS)

    def test_provider_errors_do_not_echo_the_response(self):
        payload = {"error": f"Rejected {self.url}?{urlencode({'api_key': KEY})}"}
        for status, hint in (
            (401, " Check your SerpApi API key."),
            (403, " Check whether your SerpApi account is allowed to search."),
            (429, " Check your SerpApi search quota or try again later."),
        ):
            with self.subTest(status=status):
                type(self).response = (status, {}, payload)
                self.assertEqual(
                    self.call(query="python"),
                    [{"error": f"SerpApi search failed (HTTP {status}).{hint}"}],
                )
        type(self).response = (200, {}, payload)
        self.assertEqual(self.call(query="python"), INVALID_RESPONSE)

    def test_malformed_data_returns_fixed_error(self):
        for body in (b"not json", [], {}, {"organic_results": "not a list"}):
            with self.subTest(body=body):
                type(self).response = (200, {}, body)
                self.assertEqual(self.call(query="python"), INVALID_RESPONSE)

    def test_redirect_is_not_followed(self):
        target = f"{self.url}/next?{urlencode({'api_key': KEY})}"
        type(self).response = (307, {"Location": target}, {})
        result = self.call(query="python")
        self.assertEqual(
            [urlsplit(request).path for request in self.requests], ["/search.json"]
        )
        self.assertEqual(result, [{"error": "SerpApi search failed (HTTP 307)."}])

    def test_request_url_is_not_exposed_in_errors_or_logs(self):
        url = f"{self.url}/search.json?{urlencode({'api_key': KEY})}"
        output = io.StringIO()
        with (
            patch.object(
                self.opener, "open", side_effect=URLError(f"error opening {url}")
            ),
            self.assertNoLogs(level="DEBUG"),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            result = self.call(query="python")
        self.assertEqual(result, INVALID_RESPONSE)
        self.assertNotIn("api_key=", output.getvalue())
        self.assertNotIn(KEY, output.getvalue())

    def test_invalid_call_does_not_abort_executor_batch(self):
        command = json.dumps(
            [{"query": "python", "num_results": None}, {"query": "python"}]
        )
        self.assertEqual(
            self.executor.execute_tool_command(TOOL_NAME, command),
            [[{"error": "num_results must be an integer between 1 and 10."}], [row(1)]],
        )
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
