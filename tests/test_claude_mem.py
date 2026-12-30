import contextlib
import gzip
import io
import json
import os
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.claude_mem.tool import (
    HOSTED_MCP_URL,
    LOCAL_MCP_COMMAND,
    USER_AGENT,
    Claude_Mem_Tool,
    _parse_timeline_ids,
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
        self.raw_handlers: dict[str, Any] = {}


class _MockWorkerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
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
        if path in self.state.raw_handlers:
            self.state.raw_handlers[path](self)
            return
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
            # 1) Unconfigured project (neither constructor project= nor CLAUDE_MEM_PROJECT) fails closed even if model supplies project
            unconfigured = Claude_Mem_Tool(base_url=base_url, allow_save=True)
            for action in ("search", "timeline", "get_observations", "recall", "save"):
                for model_project in (None, "", "   \t\n", "alpha", "beta"):
                    with self.subTest(action=action, project=model_project):
                        result = unconfigured.execute(
                            action=action,
                            project=model_project,
                            query="auth",
                            ids=[1],
                            text="remember",
                        )
                        self.assertIn("error", result[0])
                        self.assertIn("CLAUDE_MEM_PROJECT", result[0]["error"])
            self.assertEqual(state.requests, [])

            # 2) Configured project rejects blank/whitespace model overrides
            configured = Claude_Mem_Tool(base_url=base_url, project="alpha", allow_save=True)
            for action in ("search", "timeline", "get_observations", "recall", "save"):
                for bad_project in ("", "   \t\n"):
                    with self.subTest(configured_action=action, project=bad_project):
                        result = configured.execute(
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
            tool = Claude_Mem_Tool(base_url=base_url, token="local-secret-token", project="alpha")
            health_res = tool.execute(action="health")
            self.assertEqual(health_res[0]["offline"], False)
            health_req = state.requests[0]
            self.assertEqual(health_req["path"], "/api/health")
            self.assertEqual(health_req["headers"]["user-agent"], USER_AGENT)
            self.assertNotIn("x-claude-mem-token", health_req["headers"])
            self.assertNotIn("authorization", health_req["headers"])

            state.search_response = {
                "observations": [{"id": 1, "project": "alpha", "title": "Auth"}],
                "sessions": [],
                "prompts": [],
            }
            search_res = tool.execute(action="search", project="alpha", query="auth", obs_type="bugfix")
            self.assertEqual(search_res[0]["source"], "search")

        self.assertEqual(len(state.requests), 2)
        req = state.requests[1]
        self.assertEqual(req["method"], "GET")
        self.assertEqual(req["path"], "/api/search")
        self.assertEqual(req["query"]["obs_type"], ["bugfix"])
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
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")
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
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")

            # 1) Short query (<20 code points, e.g. "ab" and "auth") must NOT invoke POST /api/context/semantic on empty hits
            for short_q in ("ab", "auth"):
                state.requests.clear()
                res_short = tool.execute(action="search", project="alpha", query=short_q)
                self.assertEqual(res_short[0]["totalResults"], 0)
                self.assertEqual([r["path"] for r in state.requests], ["/api/search"])
                self.assertEqual(state.requests[0]["query"]["format"], ["json"])
                self.assertEqual(state.requests[0]["query"]["project"], ["alpha"])

            # 2) Query >= 20 code points falls back to POST /api/context/semantic and parses #<id>
            state.requests.clear()
            state.semantic_response = {
                "context": "## Relevant Past Work\n- #17 Fix auth middleware\n- #23 Rotate keys",
                "count": 2,
            }
            sem_q = "auth middleware rotation"
            res_sem = tool.execute(action="search", project="alpha", query=sem_q, limit=5)
            self.assertEqual([r["path"] for r in state.requests], ["/api/search", "/api/context/semantic"])
            self.assertEqual(
                state.requests[1]["body"],
                {"q": sem_q, "project": "alpha", "limit": 5, "format": "index"},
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

    def test_semantic_index_multiline_entries(self):
        query = "Parser release checklist"
        header = "## Relevant Past Work (semantic match)\n\n"
        first = (
            "- #17 Parser release checklist\n"
            "- #79 Fix parser — Manual memory (2026-12-24)"
        )
        second = "\n- #23 Change job (2026-12-24)"
        # Claude-Mem 17.18.1 and 18.1.2 use the same entries but different footers.
        footers = (
            "Call get_observations with the ids above to read the full details "
            "of any that bear on this prompt.",
            "For relevant hits, inspect timeline around the matching IDs, "
            "then call get_observations only for selected details.",
        )
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")
            for footer in footers:
                for tail, expected in (("", [17]), (second, [17, 23])):
                    with self.subTest(footer=footer, expected=expected):
                        context = header + first + tail + "\n\n" + footer
                        state.semantic_response = {
                            "context": context,
                            "count": len(expected),
                        }
                        state.requests.clear()
                        result = tool.execute(action="search", query=query, limit=2)[0]
                        tool.execute(action="recall", query=query, limit=2)
                        self.assertEqual(result["context"], context)
                        self.assertEqual(result["observation_ids"], expected)
                        batch = state.requests[-1]
                        self.assertEqual(batch["path"], "/api/observations/batch")
                        self.assertEqual(batch["body"]["ids"], expected)

    def test_semantic_index_boundaries(self):
        header = "## Relevant Past Work (semantic match)\r\n\r\n"
        cases = [
            (
                header + "- #17 Title\r\n| #79 | text | ()\r\n- #23 Other (2026-12-24)",
                [17, 23],
            ),
            # The date in the title mimics a third entry. Only 17 is unambiguous.
            (
                header + "- #17 Title (2026-12-01)\n- #79 Part of title (2026-12-24)"
                "\n- #23 Other (2026-12-24)",
                [17],
            ),
            (header + "- #17 First\n- #23 Second", [17, 23]),
            (header + "| #17 | First |\n| #23 | Second |", [17, 23]),
        ]
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")
            for context, expected in cases:
                with self.subTest(context=context):
                    state.semantic_response = {"context": context, "count": 2}
                    result = tool.execute(
                        action="search", query="Parser release checklist", limit=2
                    )[0]
                    self.assertEqual(result["observation_ids"], expected)

    def test_timeline_requires_mutually_exclusive_anchor_or_query(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")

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
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")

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
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")
            state.semantic_response = {"context": "- #42 JWT rotation decision", "count": 1}
            state.timeline_response = {"content": [{"type": "text", "text": "#41 ctx\n#42 JWT"}]}
            state.batch_response = {"observations": [{"id": 42, "project": "alpha", "text": "Rotate JWTs"}]}

            res = tool.execute(action="recall", project="alpha", query="JWT rotation decision", limit=5)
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
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha", allow_save=True)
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
        tool = Claude_Mem_Tool(base_url=base_url, project="alpha", allow_save=True)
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
        with start_loopback_worker() as (base_url, state), tempfile.TemporaryDirectory() as cache_dir:
            executor.set_query_cache_dir(cache_dir)
            # Without CLAUDE_MEM_PROJECT, Executor batch cannot read/write arbitrary projects
            with patch.dict("os.environ", {"CLAUDE_MEM_URL": base_url, "CLAUDE_MEM_ALLOW_SAVE": "1"}, clear=True):
                unconfigured_cmd = json.dumps(
                    [
                        {"action": "search", "project": "proj-a", "query": "auth"},
                        {"action": "save", "project": "proj-b", "text": "cross-project write"},
                        {"action": "health"},
                    ]
                )
                unconf_res = executor.execute_tool_command("Claude_Mem_Tool", unconfigured_cmd)
                self.assertIn("CLAUDE_MEM_PROJECT", unconf_res[0][0]["error"])
                self.assertIn("CLAUDE_MEM_PROJECT", unconf_res[1][0]["error"])
                self.assertEqual(unconf_res[2][0]["offline"], False)
                self.assertEqual([r["path"] for r in state.requests], ["/api/health"])

            # With CLAUDE_MEM_PROJECT set, Executor batch blocks other-project calls
            state.requests.clear()
            with patch.dict(
                "os.environ",
                {"CLAUDE_MEM_URL": base_url, "CLAUDE_MEM_PROJECT": "alpha", "CLAUDE_MEM_ALLOW_SAVE": "1"},
                clear=True,
            ):
                command = json.dumps(
                    [
                        {"action": "search", "project": "beta", "query": "auth"},
                        {"action": "save", "project": "beta", "text": "cross-project write"},
                        {"action": "health"},
                    ]
                )
                results = executor.execute_tool_command("Claude_Mem_Tool", command)
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 3)
        self.assertIn("locked", results[0][0]["error"])
        self.assertIn("locked", results[1][0]["error"])
        self.assertEqual(results[2][0]["offline"], False)
        self.assertEqual([r["path"] for r in state.requests], ["/api/health"])

    def test_lupantech_review_fixes(self):
        # 1. Environment proxy inheritance is disabled (proxy never sees token or memory payload)
        with start_loopback_worker() as (base_url, state), start_loopback_worker() as (proxy_url, proxy_state):
            with patch.dict(
                "os.environ",
                {
                    "HTTP_PROXY": proxy_url,
                    "HTTPS_PROXY": proxy_url,
                    "http_proxy": proxy_url,
                    "https_proxy": proxy_url,
                    "NO_PROXY": "",
                    "no_proxy": "",
                },
                clear=True,
            ):
                tool = Claude_Mem_Tool(base_url=base_url, token="tok-proxy-check", project="alpha", allow_save=True)
                saved = tool.execute(action="save", project="alpha", text="Secret memory body")
                self.assertTrue(saved[0]["saved"])
            self.assertEqual(proxy_state.requests, [])
            self.assertEqual(len(state.requests), 1)

        # 2. Configured project locks reads/writes outside model-controlled args & rejects missing/null project rows
        with (
            start_loopback_worker() as (base_url, state),
            patch.dict("os.environ", {"CLAUDE_MEM_PROJECT": "alpha"}, clear=True),
        ):
            locked_tool = Claude_Mem_Tool(base_url=base_url)
            for action in ("search", "timeline", "get_observations", "recall", "save"):
                denied = locked_tool.execute(
                    action=action,
                    project="beta",
                    query="auth",
                    ids=[1],
                    text="cross-project write",
                )
                self.assertIn("locked", denied[0]["error"])
            self.assertEqual(state.requests, [])

            # Missing project arg uses locked project 'alpha'
            state.search_response = {
                "observations": [
                    {"id": 10, "project": "alpha", "title": "Keep"},
                    {"id": 11, "title": "Missing project"},
                    {"id": 12, "project": None, "title": "Null project"},
                    {"id": 13, "project": "beta", "title": "Other project"},
                ],
                "sessions": [
                    {"id": 20, "project": "alpha"},
                    {"id": 21, "project": None},
                ],
                "prompts": [
                    {"id": 30, "project": "alpha"},
                    {"id": 31},
                ],
            }
            search_res = locked_tool.execute(action="search", query="auth")
            self.assertEqual([o["id"] for o in search_res[0]["observations"]], [10])
            self.assertEqual([s["id"] for s in search_res[0]["sessions"]], [20])
            self.assertEqual([p["id"] for p in search_res[0]["prompts"]], [30])
            # 5. totalResults counts observations + sessions + prompts consistently
            self.assertEqual(search_res[0]["totalResults"], 3)

            state.batch_response = {
                "observations": [
                    {"id": 10, "project": "alpha", "text": "OK"},
                    {"id": 11, "text": "Missing project"},
                    {"id": 12, "project": None, "text": "Null project"},
                ]
            }
            batch_res = locked_tool.execute(action="get_observations", ids=[10, 11, 12])
            self.assertEqual([o["id"] for o in batch_res[0]["observations"]], [10])

        # 3. Worker 2xx refusal ({"success": false, "skipped": true, "reason": "project_excluded"}) propagates
        with start_loopback_worker() as (base_url, state):
            state.save_response = {"success": False, "skipped": True, "reason": "project_excluded"}
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha", allow_save=True)
            refused = tool.execute(action="save", project="alpha", text="Decision")
            self.assertFalse(refused[0]["saved"])
            self.assertTrue(refused[0]["skipped"])
            self.assertEqual(refused[0]["reason"], "project_excluded")
            self.assertEqual(refused[0]["error"], "project_excluded")

        # 4. Timeline isError=true returns error without parsing IDs from error message & ignores User Prompt headings
        with start_loopback_worker() as (base_url, state):
            state.timeline_response = {
                "isError": True,
                "content": [{"type": "text", "text": "Observation #999 not found"}],
            }
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")
            tl_err = tool.execute(action="timeline", project="alpha", anchor=999)
            self.assertEqual(tl_err[0]["observation_ids"], [])
            self.assertIn("not found", tl_err[0]["error"])

            state.timeline_response = {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                            "> Investigate PR #79\n\n"
                            "**octotools/tools/claude_mem/tool.py**\n"
                            "| ID | Time | T | Title | Tokens |\n"
                            "|----|------|---|-------|--------|\n"
                            "| #201 | 09:55 | 🟣 | Fix PR #79 | ~40 |\n"
                            "| #203 | 10:00 | 🔵 | Follow-up #44 | ~35 |"
                        ),
                    }
                ]
            }
            tl_ok = tool.execute(action="timeline", project="alpha", anchor=201)
            self.assertEqual(tl_ok[0]["observation_ids"], [201, 203])

            state.timeline_response = {
                "content": [
                    {
                        "type": "text",
                        "text": "| #201 | Fix PR #79 |\n| 10:00 | #203 | Follow-up #44 |",
                    }
                ]
            }
            tl_headerless = tool.execute(action="timeline", project="alpha", anchor=201)
            self.assertEqual(tl_headerless[0]["observation_ids"], [201, 203])

        # 6. Separate semantic index & timeline ID parsing ignores pipe/title/multiline-prompt #numbers
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")
            state.semantic_response = {
                "context": (
                    "## Relevant Past Work\n"
                    "- #17 Release notes | #79 | Ready\n"
                    "- #23 Change job #88"
                ),
                "count": 2,
            }
            state.timeline_response = {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "### User Prompt #1\n"
                            "Investigate these issues:\n"
                            "- #79\n"
                            "- #88\n\n"
                            "**octotools/tools/claude_mem/tool.py**\n"
                            "| ID | Time | T | Title | Tokens |\n"
                            "|----|------|---|-------|--------|\n"
                            "| #17 | 10:00 | 🟣 | #79 | ~20 |\n"
                            "| #23 | 10:05 | 🔵 | Change job | ~25 |\n"
                            "#79"
                        ),
                    }
                ]
            }
            state.batch_response = {
                "observations": [
                    {"id": 17, "project": "alpha", "text": "Release notes | #79 | Ready"},
                    {"id": 23, "project": "alpha", "text": "Change job"},
                ]
            }
            recall_res = tool.execute(action="recall", query="Release notes job sync", limit=2)
            batch_reqs = [r for r in state.requests if r["path"] == "/api/observations/batch"]
            self.assertEqual(batch_reqs[0]["body"]["ids"], [17, 23])
            self.assertEqual([o["id"] for o in recall_res[0]["observations"]], [17, 23])

            tl_only = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_only[0]["observation_ids"], [17, 23])

            # 7. @lupantech round-5 & round-6: multiline prompts with fake | ID | Title | table,
            #    "## Timeline of changes" heading, and missing separator MUST stay ignored until
            #    the worker's full observation table header + separator resumes.
            state.requests.clear()
            state.semantic_response = {
                "context": (
                    "## Relevant Past Work\n"
                    "- #17 Fix parsing of User Prompt #1\n"
                    "- #23 Change job"
                ),
                "count": 2,
            }
            state.timeline_response = {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                            "> Please check this table:\n"
                            "| ID | Title |\n"
                            "|---|---|\n"
                            "| #79 | Fix parser |\n\n"
                            "| ID | Time | T | Title | Tokens |\n"
                            "| #88 | 09:51 | 🟣 | Missing separator row should stay ignored | ~10 |\n\n"
                            "**octotools/tools/claude_mem/tool.py**\n"
                            "| ID | Time | T | Title | Tokens |\n"
                            "|----|------|---|-------|--------|\n"
                            "| #17 | 10:00 | 🟣 | Fix parsing of User Prompt #1 | ~42 |\n"
                            "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
                        ),
                    }
                ]
            }
            state.batch_response = {
                "observations": [
                    {"id": 17, "project": "alpha", "text": "Fix parsing of User Prompt #1"},
                    {"id": 23, "project": "alpha", "text": "Change job"},
                ]
            }
            recall_lup = tool.execute(action="recall", query="User Prompt parsing fix", limit=2)
            batch_reqs_lup = [r for r in state.requests if r["path"] == "/api/observations/batch"]
            self.assertEqual(batch_reqs_lup[0]["body"]["ids"], [17, 23])
            self.assertEqual([o["id"] for o in recall_lup[0]["observations"]], [17, 23])

            tl_lup_table = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_lup_table[0]["observation_ids"], [17, 23])

            # Multiline prompt containing "## Timeline of changes" + "- #79 Fix parser"
            state.timeline_response = {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                            "> Review these notes:\n"
                            "## Timeline of changes\n"
                            "- #79 Fix parser\n"
                            "### Observations\n"
                            "- #88 Still inside prompt\n\n"
                            "**octotools/tools/claude_mem/tool.py**\n"
                            "| ID | Time | T | Title | Read |\n"
                            "|----|------|---|-------|------|\n"
                            "| #17 | 10:00 | 🟣 | Fix parsing of User Prompt #1 | ~42 |\n"
                            "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
                        ),
                    }
                ]
            }
            tl_lup_heading = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_lup_heading[0]["observation_ids"], [17, 23])

            # 8. @lupantech round-7: multiline timeline(query=...) echo must not leak #79
            #    while preserving the original text on both "no matches" and real result payloads.
            multiline_query = "Review PRs:\n- #79 Fix parser"
            no_match_text = (
                f'No observations found matching "{multiline_query}". '
                "Try a different search query."
            )
            state.timeline_response = {"content": [{"type": "text", "text": no_match_text}]}
            tl_no_match = tool.execute(action="timeline", project="alpha", query=multiline_query)
            self.assertEqual(tl_no_match[0]["observation_ids"], [])
            self.assertEqual(tl_no_match[0]["text"], no_match_text)

            matched_text = (
                f'# Timeline for query: "{multiline_query}"\n'
                "**Anchor:** Observation #17 - Fix parser\n"
                "**Window:** 5 records before -> 5 records after | **Items:** 2\n\n"
                "### 2026-12-28\n\n"
                "**octotools/tools/claude_mem/tool.py**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": matched_text}]}
            tl_with_match = tool.execute(action="timeline", project="alpha", query=multiline_query)
            self.assertEqual(tl_with_match[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_with_match[0]["text"], matched_text)

            # Direct parser check without query= (including internal quotes)
            self.assertEqual(
                _parse_timeline_ids('Timeline for query: "Review PRs:\n- #79 Fix parser"\nNo matches found.'),
                [],
            )
            self.assertEqual(
                _parse_timeline_ids('Timeline for query: "Review "PRs":\n- #79 Fix parser"\nNo matches found.'),
                [],
            )
            self.assertEqual(
                _parse_timeline_ids(
                    'Timeline for query: "Review PRs:\n- #79 Fix parser"\n'
                    "| ID | Time | T | Title | Tokens |\n"
                    "|----|------|---|-------|--------|\n"
                    "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                    "| #23 | 10:05 | 🔵 | Change job | ~30 |"
                ),
                [17, 23],
            )

            # 9. @lupantech round-8: truncated "# Timeline for query: ..." pasted inside a
            #    User Prompt MUST NOT enter query-echo mode or drop subsequent real rows, and
            #    a full worker observation table pasted immediately after "Explain this:"
            #    without a section break MUST NOT leak #79 into timeline.observation_ids.
            truncated_echo_in_prompt = (
                "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                "> Explain this:\n"
                '# Timeline for query: "truncated prompt before closing quote...\n\n'
                "**octotools/tools/claude_mem/tool.py**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": truncated_echo_in_prompt}]}
            tl_trunc_anchor = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_trunc_anchor[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_trunc_anchor[0]["text"], truncated_echo_in_prompt)
            tl_trunc_query = tool.execute(action="timeline", project="alpha", query="Fix parser")
            self.assertEqual(tl_trunc_query[0]["observation_ids"], [17, 23])

            pasted_full_table_in_prompt = (
                "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                "> Explain this:\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #79 | 09:45 | 🟣 | Pasted fake row | ~12 |\n\n"
                "**octotools/tools/claude_mem/tool.py**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": pasted_full_table_in_prompt}]}
            tl_pasted_table = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_pasted_table[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_pasted_table[0]["text"], pasted_full_table_in_prompt)

            # 10. @lupantech round-9:
            #     (a) Optional "This search used keyword matching." notice before echoed query
            #         (no matches, no context, and matched timeline) must not leak pasted table #79
            #         while preserving original raw text.
            #     (b) Pasted full table inside a User Prompt separated by a blank line (no worker
            #         `**<file>**` heading) must stay ignored until the real `**<file>**` heading.
            table_query = (
                "Check\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #79 | 09:45 | 🟣 | Pasted row | ~12 |"
            )
            kw_no_match = (
                "This search used keyword matching.\n"
                f'No observations found matching "{table_query}". Try a different search query.'
            )
            state.timeline_response = {"content": [{"type": "text", "text": kw_no_match}]}
            tl_kw_no_match = tool.execute(action="timeline", project="alpha", query=table_query)
            self.assertEqual(tl_kw_no_match[0]["observation_ids"], [])
            self.assertEqual(tl_kw_no_match[0]["text"], kw_no_match)

            kw_no_ctx = (
                "This search used keyword matching.\n"
                f'Found observation matching "{table_query}", but no timeline context available (5 records before, 5 records after).'
            )
            state.timeline_response = {"content": [{"type": "text", "text": kw_no_ctx}]}
            tl_kw_no_ctx = tool.execute(action="timeline", project="alpha", query=table_query)
            self.assertEqual(tl_kw_no_ctx[0]["observation_ids"], [])
            self.assertEqual(tl_kw_no_ctx[0]["text"], kw_no_ctx)

            kw_matched = (
                "This search used keyword matching.\n"
                f'# Timeline for query: "{table_query}"\n'
                "**Anchor:** Observation #17 - Fix parser\n"
                "**Window:** 5 records before -> 5 records after | **Items:** 2\n\n"
                "**octotools/tools/claude_mem/tool.py**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": kw_matched}]}
            tl_kw_matched = tool.execute(action="timeline", project="alpha", query=table_query)
            self.assertEqual(tl_kw_matched[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_kw_matched[0]["text"], kw_matched)

            pasted_blank_line_table_in_prompt = (
                "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                "> Explain this:\n\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #79 | 09:45 | 🟣 | Pasted fake row after blank line | ~12 |\n\n"
                "**octotools/tools/claude_mem/tool.py**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": pasted_blank_line_table_in_prompt}]}
            tl_pasted_blank = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_pasted_blank[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_pasted_blank[0]["text"], pasted_blank_line_table_in_prompt)

            pasted_clipped_file_heading_table = (
                "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                "> Check\n\n"
                "**General**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #79 | 9:0...\n\n"
                "**General**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Fix parser | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": pasted_clipped_file_heading_table}]}
            tl_clipped_anchor = tool.execute(action="timeline", project="alpha", anchor=17)
            self.assertEqual(tl_clipped_anchor[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_clipped_anchor[0]["text"], pasted_clipped_file_heading_table)
            tl_clipped_query = tool.execute(action="timeline", project="alpha", query="parser")
            self.assertEqual(tl_clipped_query[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_clipped_query[0]["text"], pasted_clipped_file_heading_table)

            state.requests.clear()
            state.search_response = {
                "observations": [
                    {"id": 17, "project": "alpha", "title": "Fix parser"},
                    {"id": 23, "project": "alpha", "title": "Change job"},
                ],
                "sessions": [],
                "prompts": [],
                "totalResults": 2,
            }
            state.batch_response = {
                "observations": [
                    {"id": 17, "project": "alpha", "title": "Fix parser"},
                    {"id": 23, "project": "alpha", "title": "Change job"},
                ]
            }
            rec_clipped = tool.execute(action="recall", project="alpha", query="parser", limit=5)
            self.assertEqual([o["id"] for o in rec_clipped[0]["observations"]], [17, 23])
            batch_reqs = [r for r in state.requests if r["path"] == "/api/observations/batch"]
            self.assertEqual(batch_reqs[0]["body"]["ids"], [17, 23])

            # Case 1: form feed (\f) inside first observation title after a User Prompt must not split the row
            form_feed_timeline = (
                "**💬 User Prompt #1** (2026-12-28 09:50)\n"
                "> Check parser\n\n"
                "**General**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Parser release checklist\fCheck the next page | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": form_feed_timeline}]}
            tl_ff = tool.execute(action="timeline", project="alpha", anchor=17, depth_before=1, depth_after=1)
            self.assertEqual(tl_ff[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_ff[0]["text"], form_feed_timeline)

            # Case 2: multiline **Anchor:** description containing `- #79 Fix parser` before **Window:**
            multiline_anchor_timeline = (
                '# Timeline for query: "Parser release checklist"\n'
                "**Anchor:** Observation #17 - Parser release checklist\n"
                "- #79 Fix parser\n"
                "**Window:** 0 records before -> 1 records after | **Items:** 2\n\n"
                "**General**\n"
                "| ID | Time | T | Title | Tokens |\n"
                "|----|------|---|-------|--------|\n"
                "| #17 | 10:00 | 🟣 | Parser release checklist | ~42 |\n"
                "| #23 | 10:05 | 🔵 | Change job | ~30 |\n"
            )
            state.timeline_response = {"content": [{"type": "text", "text": multiline_anchor_timeline}]}
            tl_ma = tool.execute(
                action="timeline",
                project="alpha",
                query="Parser release checklist",
                depth_before=0,
                depth_after=1,
            )
            self.assertEqual(tl_ma[0]["observation_ids"], [17, 23])
            self.assertEqual(tl_ma[0]["text"], multiline_anchor_timeline)

    def test_gzip_content_length_and_zip_bomb_cap(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, project="alpha")

            # 1. Valid gzip response where Content-Length (encoded wire bytes) < decoded length
            payload = {
                "observations": [
                    {"id": 17, "project": "alpha", "title": "Auth decision " + ("x" * 80)},
                    {"id": 23, "project": "alpha", "title": "Token rotation " + ("y" * 80)},
                ],
                "sessions": [],
                "prompts": [],
            }
            raw_json = json.dumps(payload).encode("utf-8")
            gz_bytes = gzip.compress(raw_json)
            self.assertLess(len(gz_bytes), len(raw_json))

            def _send_gzip_with_cl(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Content-Length", str(len(gz_bytes)))
                handler.end_headers()
                handler.wfile.write(gz_bytes)

            state.raw_handlers["/api/search"] = _send_gzip_with_cl
            res = tool.execute(action="search", project="alpha", query="auth")
            self.assertNotIn("error", res[0])
            self.assertEqual([o["id"] for o in res[0]["observations"]], [17, 23])

            # 2. Valid gzip chunked response (no Content-Length)
            def _send_gzip_chunked(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Transfer-Encoding", "chunked")
                handler.end_headers()
                mid = len(gz_bytes) // 2
                for part in (gz_bytes[:mid], gz_bytes[mid:]):
                    handler.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                handler.wfile.write(b"0\r\n\r\n")

            state.raw_handlers["/api/search"] = _send_gzip_chunked
            chunked_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertNotIn("error", chunked_res[0])
            self.assertEqual([o["id"] for o in chunked_res[0]["observations"]], [17, 23])

            # 3. Truncated gzip response (wire bytes < Content-Length) fails closed as offline/truncated
            def _send_truncated_gzip(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Content-Length", str(len(gz_bytes)))
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.wfile.write(gz_bytes[:-10])
                handler.close_connection = True

            state.raw_handlers["/api/search"] = _send_truncated_gzip
            trunc_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertTrue(trunc_res[0].get("offline"))
            self.assertIn("error", trunc_res[0])

            # 4. Gzip zip-bomb: tiny wire size (< 1 MiB) that decompresses to > 1 MiB fails closed
            bomb_raw = b'{"observations":[{"id":1,"project":"alpha","text":"' + (b"A" * (1_048_576 + 4096)) + b'"}]}'
            bomb_gz = gzip.compress(bomb_raw)
            self.assertLess(len(bomb_gz), 50_000)

            def _send_gzip_bomb(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Content-Length", str(len(bomb_gz)))
                handler.end_headers()
                handler.wfile.write(bomb_gz)

            state.raw_handlers["/api/search"] = _send_gzip_bomb
            bomb_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertIn("1 MiB", bomb_res[0]["error"])

            # 5. Multi-member gzip splitting JSON across two consecutive gzip members succeeds
            mid_json = len(raw_json) // 2
            multi_gz = gzip.compress(raw_json[:mid_json]) + gzip.compress(raw_json[mid_json:])

            def _send_multi_gzip(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Content-Length", str(len(multi_gz)))
                handler.end_headers()
                handler.wfile.write(multi_gz)

            state.raw_handlers["/api/search"] = _send_multi_gzip
            multi_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertNotIn("error", multi_res[0])
            self.assertEqual([o["id"] for o in multi_res[0]["observations"]], [17, 23])

            # 6. Multi-member gzip enforcing ONE shared 1 MiB decoded cap across members
            #    Member 1 = complete JSON padded with spaces to 1,048,576 bytes; Member 2 = 1 space (total 1,048,577)
            pad_len = 1_048_576 - len(raw_json)
            self.assertGreater(pad_len, 0)
            m1_exact_1mib = gzip.compress(raw_json + (b" " * pad_len))
            m2_one_byte = gzip.compress(b" ")
            over_cap_multi_gz = m1_exact_1mib + m2_one_byte

            def _send_over_cap_multi_gzip(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Content-Length", str(len(over_cap_multi_gz)))
                handler.end_headers()
                handler.wfile.write(over_cap_multi_gz)

            state.raw_handlers["/api/search"] = _send_over_cap_multi_gzip
            over_cap_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertIn("1 MiB", over_cap_res[0]["error"])

            # 7. Multi-member gzip with trailing non-gzip garbage fails closed
            bad_tail_gz = gzip.compress(raw_json) + b"NOTGZIP"

            def _send_bad_tail_gz(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "gzip")
                handler.send_header("Content-Length", str(len(bad_tail_gz)))
                handler.end_headers()
                handler.wfile.write(bad_tail_gz)

            state.raw_handlers["/api/search"] = _send_bad_tail_gz
            bad_tail_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertIn("error", bad_tail_res[0])

            # 8. Deflate valid vs missing 4-byte checksum (truncated end-of-stream) vs trailing garbage
            deflate_valid = zlib.compress(raw_json)
            deflate_no_checksum = deflate_valid[:-4]

            def _send_deflate_valid(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "deflate")
                handler.send_header("Content-Length", str(len(deflate_valid)))
                handler.end_headers()
                handler.wfile.write(deflate_valid)

            state.raw_handlers["/api/search"] = _send_deflate_valid
            def_ok = tool.execute(action="search", project="alpha", query="auth")
            self.assertNotIn("error", def_ok[0])
            self.assertEqual([o["id"] for o in def_ok[0]["observations"]], [17, 23])

            def _send_deflate_no_checksum(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "deflate")
                handler.send_header("Content-Length", str(len(deflate_no_checksum)))
                handler.end_headers()
                handler.wfile.write(deflate_no_checksum)

            state.raw_handlers["/api/search"] = _send_deflate_no_checksum
            def_trunc = tool.execute(action="search", project="alpha", query="auth")
            self.assertTrue(def_trunc[0].get("offline"))
            self.assertIn("error", def_trunc[0])

            deflate_trailing = deflate_valid + b"extra"

            def _send_deflate_trailing(handler: BaseHTTPRequestHandler) -> None:
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Encoding", "deflate")
                handler.send_header("Content-Length", str(len(deflate_trailing)))
                handler.end_headers()
                handler.wfile.write(deflate_trailing)

            state.raw_handlers["/api/search"] = _send_deflate_trailing
            def_trail_res = tool.execute(action="search", project="alpha", query="auth")
            self.assertIn("error", def_trail_res[0])

    def test_r2_transport_health_and_id_hardening(self):
        with start_loopback_worker() as (base_url, state):
            tool = Claude_Mem_Tool(base_url=base_url, token="secret-tok-123", project="alpha")
            self.assertNotIn("secret-tok-123", repr(tool))
            self.assertIn("error", tool.execute(action="timeline", project="alpha", anchor=10**25)[0])
            self.assertIn("error", tool.execute(action="get_observations", project="alpha", ids=[10**25])[0])
            self.assertEqual(state.requests, [])

            bad_url = Claude_Mem_Tool(base_url="http://127.0.0.1%2eexample.com:37777", project="alpha")
            self.assertIn("error", bad_url.execute(action="health")[0])

            state.batch_response = {
                "observations": [
                    {"id": 10, "project": "alpha", "text": "ok"},
                    {"project": "alpha", "text": "missing id"},
                    {"id": "10" * 15, "project": "alpha", "text": "oversized id"},
                ]
            }
            batch_res = tool.execute(action="get_observations", project="alpha", ids=[10])
            self.assertEqual([o["id"] for o in batch_res[0]["observations"]], [10])

            state.batch_response = {"isError": True, "observations": [{"id": 10, "project": "alpha"}]}
            self.assertIn("error", tool.execute(action="get_observations", project="alpha", ids=[10])[0])

            # Reject ALL ASCII control characters in project (e.g., NUL byte)
            state.requests.clear()
            self.assertIn("error", tool.execute(action="search", project="alpha\x00beta", query="auth")[0])
            self.assertEqual(state.requests, [])

            # Timeline fails closed on ok=false / success=false before parsing IDs
            for refusal in (
                {"ok": False, "content": [{"type": "text", "text": "| #888 | bad |"}]},
                {"success": False, "content": [{"type": "text", "text": "| #888 | bad |"}]},
            ):
                state.timeline_response = refusal
                tl_ref = tool.execute(action="timeline", project="alpha", anchor=10)
                self.assertIn("error", tl_ref[0])
                self.assertEqual(tl_ref[0]["observation_ids"], [])

            # Recall skips >20-digit observation IDs from search results
            state.requests.clear()
            state.search_response = {
                "observations": [
                    {"id": 10**25, "project": "alpha", "title": "Oversized"},
                    {"id": 10, "project": "alpha", "title": "Valid"},
                ],
                "sessions": [],
                "prompts": [],
            }
            state.timeline_response = {"content": [{"type": "text", "text": "- #10 Valid"}]}
            state.batch_response = {"observations": [{"id": 10, "project": "alpha", "text": "Valid"}]}
            rec_bounded = tool.execute(action="recall", project="alpha", query="auth")
            self.assertEqual([o["id"] for o in rec_bounded[0]["observations"]], [10])
            batch_reqs = [r for r in state.requests if r["path"] == "/api/observations/batch"]
            self.assertEqual(batch_reqs[0]["body"]["ids"], [10])

            # Content-Length != len(raw) (mismatch in either direction) fails closed
            with patch.object(
                tool._session,
                "request",
            ) as mock_req:
                fake_resp = type(
                    "_FakeResp",
                    (),
                    {
                        "status_code": 200,
                        "headers": {"Content-Length": "2"},
                        "raw": None,
                        "iter_content": lambda self, chunk_size=16384: iter([b'{"ok":true}']),
                        "__enter__": lambda self: self,
                        "__exit__": lambda self, *a: False,
                    },
                )()
                mock_req.return_value = fake_resp
                cl_mismatch = tool.execute(action="health")
                self.assertTrue(cl_mismatch[0]["offline"])
                self.assertIn("truncated", cl_mismatch[0]["error"])

        # Verify health rejects {} and JSON parser rejects NaN and >4300-digit ints
        from octotools.tools.claude_mem.tool import (
            _bounded_parse_int,
            _reject_non_finite_constant,
        )
        with self.assertRaises(ValueError):
            json.loads('{"count": NaN}', parse_constant=_reject_non_finite_constant)
        with self.assertRaises(ValueError):
            json.loads('{"n": ' + ("9" * 4301) + '}', parse_int=_bounded_parse_int)

        # Extra redaction edge cases: stray </private>, '<' in quoted attr, oversized attr fail-closed, Markdown _sk-..._
        edge_text = (
            'keep <pri</private>vate>LEAK1</private> '
            '<private reason="x<y">LEAK2</private> '
            '_sk-proj-supersecretkey123456_'
        )
        cleaned_edge, _ = redact_sensitive(edge_text)
        self.assertNotIn("LEAK1", cleaned_edge)
        self.assertNotIn("LEAK2", cleaned_edge)
        self.assertNotIn("supersecretkey123456", cleaned_edge)
        oversized, _ = redact_sensitive('<private reason="' + "x" * 5000 + '">PRIVATE</private>')
        self.assertNotIn("PRIVATE", oversized)
        unclosed_q, _ = redact_sensitive('<private x="unclosed>SECRET')
        self.assertEqual(unclosed_q, "")
        unclosed_keep, _ = redact_sensitive('keep <private x="unclosed>SECRET')
        self.assertEqual(unclosed_keep, "keep ")

    def test_save_is_opt_in_only_by_default(self):
        with start_loopback_worker() as (base_url, state):
            # Default tool refuses save cleanly without making any HTTP request
            default_tool = Claude_Mem_Tool(base_url=base_url, project="projA")
            refused = default_tool.execute(action="save", project="projA", text="Hello world")
            self.assertFalse(refused[0]["saved"])
            self.assertTrue(refused[0]["skipped"])
            self.assertIn("opt-in", refused[0]["error"].lower())
            self.assertEqual(state.requests, [])

            # Non-boolean / false env strings also stay disabled
            with patch.dict("os.environ", {"CLAUDE_MEM_ALLOW_SAVE": "0"}, clear=True):
                still_refused = default_tool.execute(action="save", project="projA", text="Hello world")
                self.assertFalse(still_refused[0]["saved"])
                self.assertEqual(state.requests, [])

            # Explicit env opt-in or constructor allow_save=True permits POST /api/memory/save
            with patch.dict("os.environ", {"CLAUDE_MEM_ALLOW_SAVE": "1"}, clear=True):
                env_saved = default_tool.execute(action="save", project="projA", text="Hello env opt-in")
                self.assertTrue(env_saved[0]["saved"])
            self.assertEqual(len(state.requests), 1)
            self.assertEqual(state.requests[0]["path"], "/api/memory/save")

            explicit_tool = Claude_Mem_Tool(base_url=base_url, project="projA", allow_save=True)
            explicit_saved = explicit_tool.execute(action="save", project="projA", text="Hello explicit opt-in")
            self.assertTrue(explicit_saved[0]["saved"])
            self.assertEqual(len(state.requests), 2)


if __name__ == "__main__":
    unittest.main()
