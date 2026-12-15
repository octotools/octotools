import contextlib
import importlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import requests

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.tapline_search import tool as tapline_search


def start_server(state):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append((dict(self.headers), parse_qs(urlsplit(self.path).query)))
            data = state["payload"] if isinstance(state["payload"], bytes) else json.dumps(state["payload"]).encode()
            self.send_response(state["status"])
            for name, header_value in state["headers"].items():
                self.send_header(name, header_value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def fresh_state():
    return {"requests": [], "status": 200, "payload": {"results": []}, "headers": {}}


class TaplineSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tapline = fresh_state()
        cls.other_host = fresh_state()
        cls.servers = [start_server(cls.tapline), start_server(cls.other_host)]

    @classmethod
    def tearDownClass(cls):
        for server, thread in cls.servers:
            server.shutdown()
            server.server_close()
            thread.join()

    def setUp(self):
        for state in (self.tapline, self.other_host):
            state.update(fresh_state())
        self.secret = 'synthetic-"\\-credential'
        self.env = patch.dict(os.environ, {"TAPLINE_API_KEY": self.secret})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.logs = io.StringIO()
        with contextlib.redirect_stdout(self.logs):
            self.initializer = Initializer(enabled_tools=["Tapline_Search_Tool"], model_string="gpt-4o")
        self.assertEqual(self.initializer.available_tools, ["Tapline_Search_Tool"])
        self.native = importlib.import_module("tools.tapline_search.tool")
        tapline_port = self.servers[0][0].server_port
        self.other_host_url = f"http://localhost:{self.servers[1][0].server_port}/v1/brave-search/search"
        url = f"http://127.0.0.1:{tapline_port}/v1/brave-search/search"
        for module in (tapline_search, self.native):
            endpoint = patch.object(module, "_SEARCH_URL", url)
            endpoint.start()
            self.addCleanup(endpoint.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.executor = Executor("gpt-4o", available_tools=self.initializer.available_tools)
        self.executor.set_query_cache_dir(self.temp.name)

    def call_batch(self, *calls):
        return self.executor.execute_tool_command("Tapline_Search_Tool", json.dumps(list(calls)))

    def call(self, **arguments):
        return self.call_batch(arguments)[0]

    @staticmethod
    def row(index=0):
        return {"title": f"Python {index}", "url": f"https://www.python.org/{index}", "description": "Official site."}

    def test_loaded_only_when_named_in_enabled_tools(self):
        self.assertFalse(tapline_search.Tapline_Search_Tool.load_with_all)
        tool_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "octotools", "tools", "tapline_search")
        with patch("octotools.models.initializer.os.walk", return_value=[(tool_dir, [], ["tool.py"])]):
            for enabled_tools, loaded in ((["all"], False), (["Tapline_Search_Tool"], True)):
                with self.subTest(enabled_tools=enabled_tools), contextlib.redirect_stdout(io.StringIO()):
                    selected = Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")
                    self.assertEqual("Tapline_Search_Tool" in selected.available_tools, loaded)
                    self.assertEqual("Tapline_Search_Tool" in selected.toolbox_metadata, loaded)
        self.assertEqual(self.tapline["requests"], [])
        self.assertNotIn(self.secret, json.dumps(self.initializer.toolbox_metadata) + self.logs.getvalue())

    def test_maps_results_and_sends_key_header(self):
        first = dict(self.row(0), published_at="2025-01-02T00:00:00Z")
        second = dict(self.row(1), published_at=None)
        self.tapline["payload"] = {"results": [first, second, self.row(2)]}
        result = self.call(query="python", num_results=2, country="GB", time_range="week")
        self.assertEqual(result, [
            {"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site.",
             "published_date": "2025-01-02T00:00:00Z"},
            {"title": "Python 1", "link": "https://www.python.org/1", "snippet": "Official site."},
        ])
        headers, params = self.tapline["requests"][0]
        self.assertEqual(headers["X-API-Key"], self.secret)
        self.assertEqual(headers["User-Agent"], "octotools-tapline-search")
        self.assertEqual(params, {"query": ["python"], "country": ["gb"], "freshness": ["past_week"]})

    def test_netrc_credentials_are_not_sent_at_transport(self):
        self.tapline["payload"] = {"results": [self.row()]}
        with tempfile.TemporaryDirectory() as home:
            netrc_path = os.path.join(home, ".netrc")
            with open(netrc_path, "w") as netrc_file:
                netrc_file.write(
                    "machine 127.0.0.1 login netrc-user password netrc-password\n"
                    "default login default-user password default-password\n"
                )
            os.chmod(netrc_path, 0o600)
            with patch.dict(os.environ, {"HOME": home, "NETRC": netrc_path}):
                requests.get(self.native._SEARCH_URL, timeout=5)
                result = self.call(query="python")
        control_headers, _ = self.tapline["requests"][0]
        tool_headers, _ = self.tapline["requests"][1]
        self.assertTrue(control_headers["Authorization"].startswith("Basic "))
        self.assertEqual(result, [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}])
        self.assertEqual(len(self.tapline["requests"]), 2)
        self.assertNotIn("Authorization", tool_headers)
        self.assertEqual(tool_headers["X-API-Key"], self.secret)

    def test_cross_origin_redirect_is_not_followed(self):
        self.tapline["status"] = 307
        self.tapline["headers"] = {"Location": self.other_host_url}
        self.other_host["payload"] = {"results": [self.row()]}
        result = self.call(query="python")
        self.assertEqual(result, [{"error": "Tapline search failed (HTTP 307)."}])
        self.assertEqual(len(self.tapline["requests"]), 1)
        self.assertEqual(self.other_host["requests"], [])

    def test_invalid_call_keeps_other_results_in_batch(self):
        self.tapline["payload"] = {"results": [self.row()]}
        results = self.call_batch({"query": "python"}, {"query": "python", "num_results": None})
        self.assertEqual(results[0], [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}])
        self.assertEqual(results[1], [{"error": "num_results must be an integer between 1 and 20."}])
        self.assertEqual(len(self.tapline["requests"]), 1)

    def test_non_string_time_range_keeps_first_and_third_results(self):
        self.tapline["payload"] = {"results": [self.row()]}
        expected = [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}]
        for bad_time_range in (["week"], {"week": True}):
            with self.subTest(time_range=bad_time_range):
                self.tapline["requests"].clear()
                results = self.call_batch(
                    {"query": "python"}, {"query": "python", "time_range": bad_time_range}, {"query": "python"}
                )
                self.assertEqual(len(results), 3)
                self.assertEqual(results[0], expected)
                self.assertEqual(results[1], [{"error": "time_range must be one of: day, week, month, year."}])
                self.assertEqual(results[2], expected)
                self.assertEqual(len(self.tapline["requests"]), 2)

    def test_invalid_inputs_do_not_call_provider(self):
        for arguments in (
            {"query": ""},
            {"query": " "},
            {"query": "x" * 401},
            {"query": None},
            {"query": "valid", "num_results": 0},
            {"query": "valid", "num_results": 21},
            {"query": "valid", "num_results": True},
            {"query": "valid", "num_results": 1.5},
            {"query": "valid", "num_results": "5"},
            {"query": "valid", "country": "gbr"},
            {"query": "valid", "country": 1},
            {"query": "valid", "time_range": "decade"},
            {"query": "valid", "time_range": ["week"]},
            {"query": "valid", "time_range": {"week": True}},
            {"query": "valid", "time_range": 1},
            {"query": "valid", "country": ["gb"]},
            {"query": ["valid"]},
            {"query": {"q": "valid"}},
            {"query": "valid", "num_results": [5]},
        ):
            with self.subTest(arguments=arguments):
                self.assertIn("error", self.call(**arguments)[0])
        self.assertEqual(self.tapline["requests"], [])

    def test_invalid_keys_are_rejected_without_request_or_echo(self):
        for key in ("", "<your-tapline-api-key>", "bad key", "bad-key\n", "ключ"):
            with self.subTest(key=key), patch.dict(os.environ, {"TAPLINE_API_KEY": key}):
                result = self.call(query="valid")
                self.assertEqual(result, [{"error": "Set a valid TAPLINE_API_KEY environment variable."}])
        self.assertEqual(self.tapline["requests"], [])

    def test_provider_failures_do_not_reflect_credentials(self):
        for status in (301, 400, 401, 402, 403, 422, 429, 500, 503):
            with self.subTest(status=status):
                self.tapline["status"] = status
                self.tapline["payload"] = {"message": self.secret}
                result = self.call(query="valid")
                text = json.dumps(result)
                self.assertEqual(len(result), 1)
                self.assertTrue(result[0]["error"].startswith(f"Tapline search failed (HTTP {status})."))
                self.assertNotIn(self.secret, text)
                self.assertNotIn(json.dumps(self.secret)[1:-1], text)
        self.tapline["status"] = 401
        self.assertEqual(self.call(query="valid"), [{"error": "Tapline search failed (HTTP 401). Check your Tapline API key."}])

    def test_malformed_and_oversize_responses_fail_safely(self):
        bad_rows = [
            {"title": 1, "url": "https://example.com"},
            {"title": "x", "url": "ftp://example.com"},
            {"title": "x", "url": "https://example.com/a b"},
            {"title": "x", "url": None},
            {"title": "x", "url": "https://example.com", "description": 1},
        ]
        for payload in (None, [], {}, {"results": None}, b"not json", *({"results": [row]} for row in bad_rows)):
            with self.subTest(payload=payload):
                self.tapline["payload"] = payload
                self.assertEqual(self.call(query="valid"), [{"error": "Tapline search failed or returned invalid data."}])
        self.tapline["payload"] = b'{"results":[]}' + b" " * (2 * 1024 * 1024)
        self.assertEqual(self.call(query="valid"), [{"error": "Tapline search response exceeded 2 MiB."}])

    def test_empty_results_return_error(self):
        self.assertEqual(self.call(query="valid"), [{"error": "No results found."}])


if __name__ == "__main__":
    unittest.main()
