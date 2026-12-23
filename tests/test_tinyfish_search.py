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
from octotools.tools.tinyfish_search import tool as tinyfish_search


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


class TinyFishSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tinyfish = fresh_state()
        cls.other_host = fresh_state()
        cls.servers = [start_server(cls.tinyfish), start_server(cls.other_host)]

    @classmethod
    def tearDownClass(cls):
        for server, thread in cls.servers:
            server.shutdown()
            server.server_close()
            thread.join()

    def setUp(self):
        for state in (self.tinyfish, self.other_host):
            state.update(fresh_state())
        self.secret = 'synthetic-"\\-credential'
        self.env = patch.dict(os.environ, {"TINYFISH_API_KEY": self.secret})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.logs = io.StringIO()
        with contextlib.redirect_stdout(self.logs):
            self.initializer = Initializer(enabled_tools=["TinyFish_Search_Tool"], model_string="gpt-4o")
        self.assertEqual(self.initializer.available_tools, ["TinyFish_Search_Tool"])
        self.native = importlib.import_module("tools.tinyfish_search.tool")
        tinyfish_port = self.servers[0][0].server_port
        self.other_host_url = f"http://localhost:{self.servers[1][0].server_port}/"
        url = f"http://127.0.0.1:{tinyfish_port}/"
        for module in (tinyfish_search, self.native):
            endpoint = patch.object(module, "_SEARCH_URL", url)
            endpoint.start()
            self.addCleanup(endpoint.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.executor = Executor("gpt-4o", available_tools=self.initializer.available_tools)
        self.executor.set_query_cache_dir(self.temp.name)

    def call_batch(self, *calls):
        return self.executor.execute_tool_command("TinyFish_Search_Tool", json.dumps(list(calls)))

    def call(self, **arguments):
        return self.call_batch(arguments)[0]

    @staticmethod
    def row(index=0):
        return {"position": index + 1, "site_name": "Python", "title": f"Python {index}",
                "url": f"https://www.python.org/{index}", "snippet": "Official site."}

    def test_loaded_only_when_named_in_enabled_tools(self):
        self.assertFalse(tinyfish_search.TinyFish_Search_Tool.load_with_all)
        tool_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "octotools", "tools", "tinyfish_search")
        with patch("octotools.models.initializer.os.walk", return_value=[(tool_dir, [], ["tool.py"])]):
            for enabled_tools, loaded in ((["all"], False), (["TinyFish_Search_Tool"], True)):
                with self.subTest(enabled_tools=enabled_tools), contextlib.redirect_stdout(io.StringIO()):
                    selected = Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")
                    self.assertEqual("TinyFish_Search_Tool" in selected.available_tools, loaded)
                    self.assertEqual("TinyFish_Search_Tool" in selected.toolbox_metadata, loaded)
        self.assertEqual(self.tinyfish["requests"], [])
        self.assertNotIn(self.secret, json.dumps(self.initializer.toolbox_metadata) + self.logs.getvalue())

    def test_maps_results_and_sends_key_header(self):
        first = dict(self.row(0), date="2025-01-02")
        second = dict(self.row(1), date=None)
        self.tinyfish["payload"] = {"results": [first, second, self.row(2)]}
        result = self.call(query="python", num_results=2, country="gb", time_range="week")
        self.assertEqual(result, [
            {"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site.",
             "published_date": "2025-01-02"},
            {"title": "Python 1", "link": "https://www.python.org/1", "snippet": "Official site."},
        ])
        headers, params = self.tinyfish["requests"][0]
        self.assertEqual(headers["X-API-Key"], self.secret)
        self.assertEqual(headers["User-Agent"], "octotools-tinyfish-search")
        self.assertNotIn("X-TF-Client-Name", headers)
        self.assertEqual(params, {"query": ["python"], "location": ["GB"], "recency_minutes": ["10080"]})

    def test_netrc_credentials_are_not_sent_at_transport(self):
        self.tinyfish["payload"] = {"results": [self.row()]}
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
        control_headers, _ = self.tinyfish["requests"][0]
        tool_headers, _ = self.tinyfish["requests"][1]
        self.assertTrue(control_headers["Authorization"].startswith("Basic "))
        self.assertEqual(result, [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}])
        self.assertEqual(len(self.tinyfish["requests"]), 2)
        self.assertNotIn("Authorization", tool_headers)
        self.assertEqual(tool_headers["X-API-Key"], self.secret)

    def test_cross_origin_redirect_is_not_followed(self):
        self.tinyfish["status"] = 307
        self.tinyfish["headers"] = {"Location": self.other_host_url}
        self.other_host["payload"] = {"results": [self.row()]}
        result = self.call(query="python")
        self.assertEqual(result, [{"error": "TinyFish search failed (HTTP 307)."}])
        self.assertEqual(len(self.tinyfish["requests"]), 1)
        self.assertEqual(self.other_host["requests"], [])

    def test_invalid_call_keeps_other_results_in_batch(self):
        self.tinyfish["payload"] = {"results": [self.row()]}
        results = self.call_batch({"query": "python"}, {"query": "python", "num_results": None})
        self.assertEqual(results[0], [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}])
        self.assertEqual(results[1], [{"error": "num_results must be an integer between 1 and 10."}])
        self.assertEqual(len(self.tinyfish["requests"]), 1)

    def test_non_string_time_range_keeps_first_and_third_results(self):
        self.tinyfish["payload"] = {"results": [self.row()]}
        expected = [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}]
        for bad_time_range in (["week"], {"week": True}):
            with self.subTest(time_range=bad_time_range):
                self.tinyfish["requests"].clear()
                results = self.call_batch(
                    {"query": "python"}, {"query": "python", "time_range": bad_time_range}, {"query": "python"}
                )
                self.assertEqual(len(results), 3)
                self.assertEqual(results[0], expected)
                self.assertEqual(results[1], [{"error": "time_range must be one of: day, week, month, year."}])
                self.assertEqual(results[2], expected)
                self.assertEqual(len(self.tinyfish["requests"]), 2)

    def test_invalid_inputs_do_not_call_provider(self):
        for arguments in (
            {"query": ""},
            {"query": " "},
            {"query": "x" * 2001},
            {"query": None},
            {"query": "valid", "num_results": 0},
            {"query": "valid", "num_results": 11},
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
        self.assertEqual(self.tinyfish["requests"], [])

    def test_invalid_keys_are_rejected_without_request_or_echo(self):
        for key in ("", "<your-tinyfish-api-key>", "bad key", "bad-key\n", "ключ"):
            with self.subTest(key=key), patch.dict(os.environ, {"TINYFISH_API_KEY": key}):
                result = self.call(query="valid")
                self.assertEqual(result, [{"error": "Set a valid TINYFISH_API_KEY environment variable."}])
        self.assertEqual(self.tinyfish["requests"], [])

    def test_provider_failures_do_not_reflect_credentials(self):
        for status in (301, 400, 401, 402, 403, 422, 429, 500, 503):
            with self.subTest(status=status):
                self.tinyfish["status"] = status
                self.tinyfish["payload"] = {"message": self.secret}
                result = self.call(query="valid")
                text = json.dumps(result)
                self.assertEqual(len(result), 1)
                self.assertTrue(result[0]["error"].startswith(f"TinyFish search failed (HTTP {status})."))
                self.assertNotIn(self.secret, text)
                self.assertNotIn(json.dumps(self.secret)[1:-1], text)
        self.tinyfish["status"] = 401
        self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search failed (HTTP 401). Check your TinyFish API key."}])
        self.tinyfish["status"] = 429
        self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search failed (HTTP 429). Try again later after the rate limit resets."}])
        self.tinyfish["status"] = 402
        self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search failed (HTTP 402). Add credits to your TinyFish account."}])
        self.tinyfish["status"] = 403
        self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search failed (HTTP 403). TinyFish's upstream search service refused the request."}])

    def test_malformed_bodies_fail_safely(self):
        for payload in (None, [], {}, {"results": None}, b"not json"):
            with self.subTest(payload=payload):
                self.tinyfish["payload"] = payload
                self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search failed or returned invalid data."}])
        self.tinyfish["payload"] = b'{"results":[]}' + b" " * (2 * 1024 * 1024)
        self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search response exceeded 2 MiB."}])

    def test_malformed_rows_are_skipped(self):
        bad_rows = [
            "not a row",
            {"title": "x", "url": "ftp://example.com"},
            {"title": "x", "url": "https://example.com/a b"},
            {"title": "x", "url": None},
            {"title": "x", "url": "javascript:alert(1)"},
            {"title": "x", "url": "https://[bad/x"},
        ]
        odd = {"title": " \n", "url": "https://example.com/odd", "snippet": {"x": 1}, "date": 5}
        self.tinyfish["payload"] = {"results": [*bad_rows, odd, self.row(0), self.row(1)]}
        result = self.call(query="valid", num_results=2)
        self.assertEqual(result, [
            {"title": "https://example.com/odd", "link": "https://example.com/odd", "snippet": ""},
            {"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."},
        ])
        self.tinyfish["payload"] = {"results": bad_rows}
        self.assertEqual(self.call(query="valid"), [{"error": "TinyFish search failed or returned invalid data."}])

    def test_invalid_ports_do_not_take_the_only_slot(self):
        for url in ("https://example.org:bad/page", "https://example.org:99999/"):
            self.tinyfish["payload"] = {"results": [{"title": "x", "url": url}, self.row(0)]}
            self.assertEqual(
                self.call(query="valid", num_results=1),
                [{"title": "Python 0", "link": "https://www.python.org/0", "snippet": "Official site."}],
            )

    def test_time_ranges_map_to_recency_minutes(self):
        self.tinyfish["payload"] = {"results": [self.row()]}
        for time_range, minutes in (("day", "1440"), ("week", "10080"), ("month", "43200"), ("year", "525600")):
            with self.subTest(time_range=time_range):
                self.tinyfish["requests"].clear()
                self.call(query="python", time_range=time_range)
                _, params = self.tinyfish["requests"][0]
                self.assertEqual(params["recency_minutes"], [minutes])

    def test_empty_results_return_error(self):
        self.assertEqual(self.call(query="valid"), [{"error": "No results found."}])


if __name__ == "__main__":
    unittest.main()
