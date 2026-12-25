import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.claude_mem.tool import (
    HOSTED_MCP_URL,
    LOCAL_MCP_COMMAND,
    USER_AGENT,
    Claude_Mem_Tool,
    redact_metadata,
    redact_sensitive,
)

TOOL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "octotools",
    "tools",
    "claude_mem",
)


class _LoopbackWorkerState:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.search_response: dict = {
            "observations": [],
            "sessions": [],
            "prompts": [],
            "totalResults": 0,
            "query": "",
        }
        self.semantic_response: dict = {"context": "", "count": 0}
        self.timeline_response: dict = {"content": [{"type": "text", "text": ""}]}
        self.batch_response: object = []
        self.save_response: dict = {"ok": True, "id": 101}
        self.health_status: int = 200
        self.search_status: int = 200


class _MockWorkerHandler(BaseHTTPRequestHandler):
    state: _LoopbackWorkerState

    def log_message(self, format: str, *args) -> None:
        return

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, status: int, payload: object) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _record(self, method: str, body: object = None) -> tuple[str, dict[str, list[str]]]:
        parsed = urlsplit(self.path)
        headers = {k.lower(): v for k, v in self.headers.items()}
        self.state.requests.append(
            {
                "method": method,
                "path": parsed.path,
                "query": parse_qs(parsed.query),
                "headers": headers,
                "body": body,
            }
        )
        return parsed.path, parse_qs(parsed.query)

    def do_GET(self) -> None:
        path, _ = self._record("GET")
        if path == "/api/health":
            self._send_json(self.state.health_status, {"status": "ok"})
            return
        if path == "/api/search":
            self._send_json(self.state.search_status, self.state.search_response)
            return
        if path == "/api/timeline":
            self._send_json(200, self.state.timeline_response)
            return
        self._send_json(404, {"error": "unexpected route"})

    def do_POST(self) -> None:
        body = self._read_json_body()
        path, _ = self._record("POST", body=body)
        if path == "/api/context/semantic":
            self._send_json(200, self.state.semantic_response)
            return
        if path == "/api/observations/batch":
            self._send_json(200, self.state.batch_response)
            return
        if path == "/api/memory/save":
            self._send_json(200, self.state.save_response)
            return
        self._send_json(404, {"error": "unexpected route"})


@contextlib.contextmanager
def start_loopback_worker():
    state = _LoopbackWorkerState()

    class Handler(_MockWorkerHandler):
        pass

    Handler.state = state
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()


class ClaudeMemToolTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict("os.environ", {}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def discover(self, enabled_tools):
        with (
            patch(
                "octotools.models.initializer.os.walk",
                return_value=[(TOOL_DIR, [], ["tool.py"])],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")

    def test_opt_in_discovery_excludes_all_and_includes_explicit(self):
        self.assertFalse(Claude_Mem_Tool.load_with_all)
        all_selected = self.discover(["all"])
        self.assertNotIn("Claude_Mem_Tool", all_selected.available_tools)
        self.assertNotIn("Claude_Mem_Tool", all_selected.toolbox_metadata)

        explicit = self.discover(["Claude_Mem_Tool"])
        self.assertEqual(explicit.available_tools, ["Claude_Mem_Tool"])
        self.assertIn("Claude_Mem_Tool", explicit.toolbox_metadata)
        self.assertEqual(LOCAL_MCP_COMMAND, ("npx", "-y", "claude-mem@17.18.1", "mcp"))
        self.assertEqual(HOSTED_MCP_URL, "https://cmem.ai/api/mcp")

    def test_fails_closed_when_project_is_missing_or_blank(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url)
            for action in ("search", "timeline", "get_observations", "recall", "save"):
                for bad_project in (None, "", "   \t\n"):
                    with self.subTest(action=action, project=bad_project):
                        result = tool.execute(
                            action=action,
                            project=bad_project,
                            query="auth",
                            ids=[1],
                            text="remember",
                        )
                        self.assertIn("error", result[0])
            self.assertEqual(state.requests, [])

    def test_loopback_headers_auth_and_no_browser_origin_headers(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, token="local-secret-token")
            res = tool.execute(action="health")

        self.assertEqual(res[0]["offline"], False)
        self.assertEqual(len(state.requests), 1)
        req = state.requests[0]
        self.assertEqual(req["method"], "GET")
        self.assertEqual(req["path"], "/api/health")
        self.assertEqual(req["headers"]["user-agent"], USER_AGENT)
        self.assertEqual(req["headers"]["x-claude-mem-token"], "local-secret-token")
        self.assertEqual(req["headers"]["authorization"], "Bearer local-secret-token")
        for forbidden in ("origin", "referer", "sec-fetch-site", "sec-fetch-mode", "sec-fetch-dest"):
            self.assertNotIn(forbidden, req["headers"])

    def test_netrc_does_not_leak_credentials(self):
        with start_loopback_worker() as (base_url, state), tempfile.TemporaryDirectory() as home:
            netrc_path = os.path.join(home, ".netrc")
            with open(netrc_path, "w") as handle:
                handle.write("default login netrc-user password netrc-password\n")
            os.chmod(netrc_path, 0o600)
            with patch.dict("os.environ", {"HOME": home, "NETRC": netrc_path}, clear=True):
                tool = Claude_Mem_Tool(base_url=base_url)
                res = tool.execute(action="health")
        self.assertEqual(res[0]["offline"], False)
        self.assertNotIn("authorization", state.requests[0]["headers"])

    def test_rejects_malformed_token_and_bool_integers(self):
        with start_loopback_worker() as (base_url, state):
            for bad_token in ("bad token", "bad\r\ntoken", "<your-token>"):
                with self.subTest(token=bad_token):
                    tool = Claude_Mem_Tool(base_url=base_url, token=bad_token)
                    res = tool.execute(action="health")
                    self.assertIn("error", res[0])
            tool = Claude_Mem_Tool(base_url=base_url)
            self.assertIn("error", tool.execute(action="search", project="alpha", query="auth", limit=True)[0])
            self.assertIn("error", tool.execute(action="timeline", project="alpha", anchor=True)[0])
            self.assertIn("error", tool.execute(action="get_observations", project="alpha", ids=[True])[0])
            self.assertEqual(state.requests, [])

    def test_rejects_non_loopback_worker_url(self):
        tool = Claude_Mem_Tool(base_url="https://example.com:37777")
        res = tool.execute(action="health")
        self.assertIn("error", res[0])

    def test_search_defensive_project_filter_and_semantic_fallback_threshold(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url)

            # 1) Short query (<3 chars) must NOT invoke POST /api/context/semantic on empty hits
            res_short = tool.execute(action="search", project="alpha", query="ab")
            self.assertEqual(res_short[0]["totalResults"], 0)
            self.assertEqual([r["path"] for r in state.requests], ["/api/search"])
            self.assertEqual(state.requests[0]["query"]["format"], ["json"])
            self.assertEqual(state.requests[0]["query"]["project"], ["alpha"])

            # 2) Query >= 3 chars falls back to POST /api/context/semantic and parses #<id>
            state.requests.clear()
            state.semantic_response = {
                "context": "## Relevant Past Work\n- #17 Fix auth middleware\n- #23 Rotate keys",
                "count": 2,
            }
            res_sem = tool.execute(action="search", project="alpha", query="auth", limit=5)
            self.assertEqual([r["path"] for r in state.requests], ["/api/search", "/api/context/semantic"])
            self.assertEqual(
                state.requests[1]["body"],
                {"q": "auth", "project": "alpha", "limit": 5, "format": "index"},
            )
            self.assertEqual(res_sem[0]["source"], "semantic")
            self.assertEqual(res_sem[0]["observation_ids"], [17, 23])

            # 3) Direct hits filter out observations from other projects
            state.requests.clear()
            state.search_response = {
                "observations": [
                    {"id": 10, "project": "alpha", "title": "Keep"},
                    {"id": 11, "project": "beta", "title": "Cross-project leak"},
                ],
                "sessions": [{"id": 1, "project": "beta"}],
                "prompts": [],
                "totalResults": 2,
                "query": "auth",
            }
            res_direct = tool.execute(action="search", project="alpha", query="auth")
            self.assertEqual([o["id"] for o in res_direct[0]["observations"]], [10])
            self.assertEqual(res_direct[0]["sessions"], [])

    def test_timeline_requires_mutually_exclusive_anchor_or_query(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url)

            both = tool.execute(action="timeline", project="alpha", anchor=10, query="auth")
            neither = tool.execute(action="timeline", project="alpha")
            self.assertIn("error", both[0])
            self.assertIn("error", neither[0])
            self.assertEqual(state.requests, [])

            state.timeline_response = {
                "content": [{"type": "text", "text": "- #9 before\n- #10 target\n- #11 after"}]
            }
            ok = tool.execute(
                action="timeline",
                project="alpha",
                anchor=10,
                depth_before=2,
                depth_after=2,
            )
            self.assertEqual(ok[0]["observation_ids"], [9, 10, 11])
            self.assertEqual(state.requests[0]["query"]["anchor"], ["10"])
            self.assertNotIn("query", state.requests[0]["query"])

    def test_observations_batch_enforces_count_access_false_and_both_shapes(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url)

            # Shape 1: JSON array
            state.batch_response = [
                {"id": 10, "project": "alpha", "text": "Alpha note"},
                {"id": 11, "project": "beta", "text": "Leak"},
            ]
            res_list = tool.execute(action="get_observations", project="alpha", ids=[10, 11], limit=5)
            self.assertEqual([o["id"] for o in res_list[0]["observations"]], [10])
            self.assertIs(state.requests[0]["body"]["countAccess"], False)

            # Shape 2: {"observations": [...]}
            state.batch_response = {"observations": [{"id": 12, "project": "alpha", "text": "Wrapped"}]}
            res_dict = tool.execute(action="get_observations", project="alpha", ids=[12], limit=5)
            self.assertEqual([o["id"] for o in res_dict[0]["observations"]], [12])
            self.assertIs(state.requests[1]["body"]["countAccess"], False)

    def test_recall_executes_three_step_progressive_disclosure(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url)
            state.semantic_response = {"context": "- #42 JWT rotation decision", "count": 1}
            state.timeline_response = {"content": [{"type": "text", "text": "#41 ctx\n#42 JWT"}]}
            state.batch_response = {"observations": [{"id": 42, "project": "alpha", "text": "Rotate JWTs"}]}

            res = tool.execute(action="recall", project="alpha", query="JWT rotation", limit=5)
            self.assertEqual(
                [r["path"] for r in state.requests],
                ["/api/search", "/api/context/semantic", "/api/timeline", "/api/observations/batch"],
            )
            self.assertEqual(res[0]["source"], "recall")
            self.assertEqual(res[0]["observations"][0]["id"], 42)
            self.assertIs(state.requests[3]["body"]["countAccess"], False)

    def test_save_redacts_nested_private_and_case_insensitive_secrets(self):
        nested_text = (
            "Keep A <private>outer <private>inner</private> OUTER_LEAK</private> "
            "<pri<private>x</private>vate>RECONSTRUCTED_LEAK</private> "
            "bearer AbCdEfGh123456 sk-proj-supersecretkey123456 "
            "ghp_1234567890abcdefghij1234567890 Keep B"
        )
        nested_title = (
            "Title <private>TOP_SECRET <private>NESTED</private></private> "
            "BEARER ZzYyXxWwVvUu123456"
        )
        nested_metadata = {
            "secret_<private>KEY_LEAK</private>": "ok",
            "note": "<private>a <private>b</private> META_LEAK</private>",
            "auth": "bEaReR mixedCaseSecret9999",
            "tags": ["safe", "AIzaSyDummyKeyValue1234567890"],
        }

        cleaned_text, _ = redact_sensitive(nested_text)
        self.assertNotIn("OUTER_LEAK", cleaned_text)
        self.assertNotIn("RECONSTRUCTED_LEAK", cleaned_text)
        self.assertNotIn("AbCdEfGh123456", cleaned_text)
        self.assertNotIn("sk-proj-supersecretkey123456", cleaned_text)
        self.assertNotIn("ghp_1234567890abcdefghij1234567890", cleaned_text)
        self.assertIn("Keep A", cleaned_text)
        self.assertIn("Keep B", cleaned_text)

        cleaned_meta, _ = redact_metadata(nested_metadata)
        dumped_meta = json.dumps(cleaned_meta)
        self.assertNotIn("KEY_LEAK", dumped_meta)
        self.assertNotIn("META_LEAK", dumped_meta)
        self.assertNotIn("mixedCaseSecret9999", dumped_meta)
        self.assertNotIn("AIzaSyDummyKeyValue1234567890", dumped_meta)

        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url)
            res = tool.execute(
                action="save",
                project="alpha",
                text=nested_text,
                title=nested_title,
                metadata=nested_metadata,
            )
            self.assertTrue(res[0]["saved"])
            sent_body = state.requests[0]["body"]
            serialized = json.dumps(sent_body)
            for secret in (
                "OUTER_LEAK",
                "RECONSTRUCTED_LEAK",
                "AbCdEfGh123456",
                "sk-proj-supersecretkey123456",
                "ghp_1234567890abcdefghij1234567890",
                "TOP_SECRET",
                "NESTED",
                "ZzYyXxWwVvUu123456",
                "KEY_LEAK",
                "META_LEAK",
                "mixedCaseSecret9999",
                "AIzaSyDummyKeyValue1234567890",
            ):
                self.assertNotIn(secret, serialized)

            # All-private text skips HTTP call cleanly
            state.requests.clear()
            skipped = tool.execute(action="save", project="alpha", text="<private>only secret</private>")
            self.assertFalse(skipped[0]["saved"])
            self.assertTrue(skipped[0]["skipped"])
            self.assertEqual(state.requests, [])

    def test_offline_worker_degrades_gracefully(self):
        with start_loopback_worker() as (base_url, _):
            pass  # server immediately shut down -> closed port on 127.0.0.1
        tool = Claude_Mem_Tool(base_url=base_url)
        for kwargs in (
            {"action": "health"},
            {"action": "search", "project": "alpha", "query": "auth"},
            {"action": "timeline", "project": "alpha", "anchor": 1},
            {"action": "get_observations", "project": "alpha", "ids": [1]},
            {"action": "save", "project": "alpha", "text": "note"},
        ):
            with self.subTest(kwargs=kwargs):
                res = tool.execute(**kwargs)
                self.assertTrue(res[0]["offline"])
                self.assertIn("error", res[0])

    def test_executor_batch_runs_valid_and_invalid_calls(self):
        self.discover(["Claude_Mem_Tool"])
        executor = Executor("gpt-4o", available_tools=["Claude_Mem_Tool"])
        with start_loopback_worker() as (base_url, _), tempfile.TemporaryDirectory() as cache_dir:
            executor.set_query_cache_dir(cache_dir)
            with patch.dict("os.environ", {"CLAUDE_MEM_URL": base_url}, clear=True):
                command = json.dumps(
                    [
                        {"action": "search", "project": "", "query": "auth"},
                        {"action": "health"},
                    ]
                )
                results = executor.execute_tool_command("Claude_Mem_Tool", command)
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 2)
        self.assertIn("error", results[0][0])
        self.assertEqual(results[1][0]["offline"], False)


if __name__ == "__main__":
    unittest.main()
