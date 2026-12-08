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

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.context_search import tool as context_search


class ContextSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = []
        cls.status = 200
        cls.payload = {"results": []}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                cls.requests.append((dict(self.headers), json.loads(body)))
                data = (
                    cls.payload
                    if isinstance(cls.payload, bytes)
                    else json.dumps(cls.payload).encode()
                )
                self.send_response(cls.status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        type(self).status = 200
        type(self).payload = {"results": []}
        self.requests.clear()
        self.secret = 'synthetic-"\\-credential'
        self.env = patch.dict(os.environ, {"CONTEXT_DEV_API_KEY": self.secret})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.logs = io.StringIO()
        with contextlib.redirect_stdout(self.logs):
            self.initializer = Initializer(
                enabled_tools=["Context_Search_Tool"], model_string="gpt-4o"
            )
        self.assertEqual(self.initializer.available_tools, ["Context_Search_Tool"])
        self.native = importlib.import_module("tools.context_search.tool")
        url = f"http://127.0.0.1:{self.server.server_port}/v1/web/search"
        for module in (context_search, self.native):
            endpoint = patch.object(module, "_SEARCH_URL", url)
            endpoint.start()
            self.addCleanup(endpoint.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.executor = Executor(
            "gpt-4o", available_tools=self.initializer.available_tools
        )
        self.executor.set_query_cache_dir(self.temp.name)

    def call(self, **arguments):
        return self.executor.execute_tool_command(
            "Context_Search_Tool", json.dumps([arguments])
        )[0]

    @staticmethod
    def row():
        return {
            "title": "Python documentation",
            "url": "https://docs.python.org/3/",
            "description": "Search snippet",
            "highlights": {"code": "SUCCESS", "highlights": ["Relevant passage"]},
        }

    def test_native_discovery_is_optional_and_has_no_network_or_key_metadata(self):
        self.assertFalse(context_search.Context_Search_Tool.load_with_all)
        self.assertEqual(self.requests, [])
        metadata = json.dumps(self.initializer.toolbox_metadata)
        self.assertNotIn(self.secret, metadata + self.logs.getvalue())
        self.assertIn("Highlights", metadata)

    def test_native_executor_returns_cited_highlights_and_caps_results(self):
        type(self).payload = {"results": [self.row(), self.row()]}
        result = self.call(query="Python docs", num_results=1)
        self.assertEqual(
            result,
            [
                {
                    "title": "Python documentation",
                    "link": "https://docs.python.org/3/",
                    "snippet": "Relevant passage",
                }
            ],
        )
        headers, body = self.requests[0]
        self.assertEqual(headers["Authorization"], "Bearer " + self.secret)
        self.assertEqual(
            body,
            {
                "query": "Python docs",
                "numResults": 1,
                "highlightsOptions": {"enabled": True},
            },
        )

    def test_empty_results_and_unavailable_highlights_are_honest(self):
        self.assertEqual(self.call(query="Python docs"), [])
        for highlights in (None, {"code": "FAILED"}, {"code": "FUTURE"}):
            with self.subTest(highlights=highlights):
                row = self.row()
                row["highlights"] = highlights
                type(self).payload = {"results": [row]}
                self.assertEqual(
                    self.call(query="Python docs")[0]["snippet"],
                    "Search description: Search snippet",
                )

    def test_invalid_inputs_do_not_call_provider(self):
        for arguments in (
            {"query": ""},
            {"query": " "},
            {"query": "x" * 501},
            {"query": 1},
            {"query": "valid", "num_results": 0},
            {"query": "valid", "num_results": 101},
            {"query": "valid", "num_results": True},
            {"query": "valid", "num_results": 1.5},
        ):
            with self.subTest(arguments=arguments):
                self.assertIn("error", self.call(**arguments)[0])
        with patch.dict(os.environ, {"CONTEXT_DEV_API_KEY": ""}):
            self.assertIn("CONTEXT_DEV_API_KEY", self.call(query="valid")[0]["error"])
        self.assertEqual(self.requests, [])

    def test_malformed_partial_and_invalid_citations_fail(self):
        rows = []
        for url in (
            "ftp://example.com",
            "https://user:password@example.com",
            "https://example.com/a b",
            "https://example.com/\x7f",
            "https://example.com:0",
            "https://exa%20mple.com",
        ):
            row = self.row()
            row["url"] = url
            rows.append({"results": [row]})
        for highlights in ([], {}, {"code": 1}, {"code": "SUCCESS", "highlights": [1]}):
            row = self.row()
            row["highlights"] = highlights
            rows.append({"results": [row]})
        for payload in (
            None,
            [],
            {},
            {"results": None},
            {"results": [], "partial": True},
            {"results": [], "partial": None},
            b"not json",
            *rows,
        ):
            with self.subTest(payload=payload):
                type(self).payload = payload
                self.assertIn("error", self.call(query="valid")[0])

    def test_provider_failures_and_oversize_do_not_reflect_credentials(self):
        for status in (301, 400, 401, 403, 429, 500, 503):
            with self.subTest(status=status):
                type(self).status = status
                type(self).payload = {"error": self.secret}
                result = self.call(query="valid")
                text = json.dumps(result)
                self.assertIn("error", result[0])
                self.assertNotIn(self.secret, text)
                self.assertNotIn(json.dumps(self.secret)[1:-1], text)
        type(self).status = 200
        type(self).payload = b'{"results":[]}' + b" " * (2 * 1024 * 1024)
        self.assertIn("error", self.call(query="valid")[0])


if __name__ == "__main__":
    unittest.main()
