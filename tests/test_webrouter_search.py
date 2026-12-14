import json
import os
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from octotools.models.executor import Executor
from octotools.models.initializer import Initializer
from octotools.tools.webrouter_search.tool import WebRouter_Search_Tool


def fake_router(search_results=(), documents=(), failures=()):
    router = MagicMock()
    router.__enter__.return_value = router
    router.search.return_value = SimpleNamespace(results=list(search_results))
    router.extract.return_value = SimpleNamespace(
        documents=list(documents), failures=list(failures)
    )
    router_class = MagicMock(return_value=router)
    return router_class, router


def result(title, url, description="", content="", published_date=None):
    return SimpleNamespace(
        title=title, url=url, description=description, content=content,
        published_date=published_date,
    )


def fake_sdk():
    # Stands in for the optional SDK, so these tests run whether or not it is installed.
    module = ModuleType("web_router")
    module.WebRouter = MagicMock(name="WebRouter")
    return module


class WebRouterSearchTests(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, {"web_router": fake_sdk()})
        modules.start()
        self.addCleanup(modules.stop)
        self.tool = WebRouter_Search_Tool(timeout=12)

    def test_router_ignores_environment_keys(self):
        router_class, _ = fake_router([result("Python", "https://www.python.org/", "Official site.")])
        self.tool.router_class = router_class
        with patch.dict("os.environ", {"EXA_API_KEY": "test-key", "TAVILY_API_KEY": "test-key"}):
            self.tool.execute(query="python")
        router_class.assert_called_once_with(use_environment=False)

    def test_maps_results_and_sends_filters(self):
        router_class, router = fake_router([
            result("Python", "https://www.python.org/", "Official site.", published_date="2025-01-02"),
            result("Docs", "https://docs.python.org/3/", "", "Documentation."),
            result("Extra", "https://example.org/", "Over the limit."),
        ])
        self.tool.router_class = router_class
        output = self.tool.execute(query="python", num_results=2, site="python.org")

        self.assertEqual(output, [
            {"title": "Python", "link": "https://www.python.org/", "snippet": "Official site.",
             "published_date": "2025-01-02"},
            {"title": "Docs", "link": "https://docs.python.org/3/", "snippet": "Documentation."},
        ])
        router.search.assert_called_once_with(
            "python", max_results=2, include_domains=["python.org"], timeout=12
        )

    def test_num_results_is_capped_and_long_snippets_are_truncated(self):
        router_class, router = fake_router([result("Long", "https://example.org/", "x" * 5000)])
        self.tool.router_class = router_class
        output = self.tool.execute(query="python", num_results=100)
        self.assertEqual(router.search.call_args.kwargs["max_results"], 20)
        self.assertIsNone(router.search.call_args.kwargs["include_domains"])
        self.assertEqual(len(output[0]["snippet"]), 2000)

    def test_no_results(self):
        self.tool.router_class, _ = fake_router()
        self.assertEqual(self.tool.execute(query="python"), [{"error": "No results found."}])

    def test_reads_pages_and_reports_failures(self):
        router_class, router = fake_router(
            documents=[SimpleNamespace(title="Docs", url="https://docs.python.org/3/", content="y" * 20000)],
            failures=[SimpleNamespace(url="https://example.invalid/", error="DNS lookup failed")],
        )
        self.tool.router_class = router_class
        output = self.tool.execute(urls="https://docs.python.org/3/#indices")
        router.extract.assert_called_once_with(["https://docs.python.org/3/"], timeout=12)
        self.assertEqual(output[0]["title"], "Docs")
        self.assertEqual(len(output[0]["content"]), 10000)
        self.assertEqual(output[1], {"link": "https://example.invalid/", "error": "DNS lookup failed"})

    def test_rejects_invalid_arguments(self):
        router_class, _ = fake_router()
        self.tool.router_class = router_class
        for kwargs in ({}, {"query": "python", "urls": ["https://example.org/"]}):
            with self.subTest(kwargs=kwargs):
                self.assertIn("error", self.tool.execute(**kwargs)[0])
        too_many = [f"https://example.org/{i}" for i in range(11)]
        self.assertEqual(self.tool.execute(urls=too_many), [{"error": "Supply at most 10 urls."}])
        router_class.assert_not_called()

    def test_router_errors_are_reported(self):
        router_class, router = fake_router()
        router.search.side_effect = RuntimeError("all providers failed")
        self.tool.router_class = router_class
        self.assertEqual(
            self.tool.execute(query="python"),
            [{"error": "An error occurred: all providers failed"}],
        )

    def test_strips_fragments_and_keeps_query(self):
        router_class, router = fake_router()
        self.tool.router_class = router_class
        self.tool.execute(urls=["https://example.org/a?q=1#part", "HTTP://Example.org./b"])
        router.extract.assert_called_once_with(
            ["https://example.org/a?q=1", "http://Example.org./b"], timeout=12
        )

    def test_rejects_unsafe_urls_before_any_call(self):
        router_class, _ = fake_router()
        self.tool.router_class = router_class
        unsafe = [
            "https://user:secret@example.org/",
            "https://token@example.org/",
            "ftp://example.org/file",
            "file:///etc/passwd",
            "https:///path-only",
            "https://example.org:99999/",
            "http://localhost:8000/",
            "http://app.localhost/",
            "http://127.0.0.1/",
            "http://127.1/",
            "http://2130706433/",
            "http://0x7f.0.0.1/",
            "http://10.0.0.5/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://0.0.0.0/",
            "http://[::1]/",
            "http://[fe80::1]/",
            "http://[fd00::1]/",
            "http://[::ffff:127.0.0.1]/",
            None,
        ]
        for url in unsafe:
            with self.subTest(url=url):
                output = self.tool.execute(urls=["https://example.org/", url])
                self.assertEqual(len(output), 1)
                self.assertIn("error", output[0])
        router_class.assert_not_called()
        output = self.tool.execute(urls=["https://user:secret@example.org/"])
        self.assertNotIn("secret", output[0]["error"])

    def test_public_address_literals_are_allowed(self):
        router_class, router = fake_router()
        self.tool.router_class = router_class
        self.tool.execute(urls=["http://93.184.215.14/", "http://[2606:4700::1111]/"])
        router.extract.assert_called_once_with(
            ["http://93.184.215.14/", "http://[2606:4700::1111]/"], timeout=12
        )

    def test_url_parse_error_omits_input_and_exception_details(self):
        router_class, _ = fake_router()
        self.tool.router_class = router_class
        with patch(
            "octotools.tools.webrouter_search.tool.urlsplit",
            side_effect=ValueError("dummy parser detail"),
        ):
            output = self.tool.execute(urls=["https://example.org/dummy-input"])

        self.assertEqual(output, [{"error": "Invalid URL."}])
        router_class.assert_not_called()

    def test_invalid_url_containers_leave_adjacent_batch_calls_intact(self):
        before = "https://example.org/before"
        after = "https://example.org/after"
        router_class, router = fake_router()
        router.extract.side_effect = [
            SimpleNamespace(documents=[result("Page", url, content="Text")], failures=[])
            for url in (before, after)
        ]
        sys.modules["web_router"].WebRouter = router_class
        tool_name = "WebRouter_Search_Tool"
        executor = Executor("gpt-4o", available_tools=[tool_name])
        calls = [
            {"urls": [before]},
            {"urls": True},
            {"urls": 2},
            {"urls": {}},
            {"urls": after},
        ]
        with tempfile.TemporaryDirectory() as cache_dir, patch.dict(sys.modules, {
            "tools.webrouter_search.tool": sys.modules[WebRouter_Search_Tool.__module__],
        }):
            executor.set_query_cache_dir(cache_dir)
            output = executor.execute_tool_command(tool_name, json.dumps(calls))

        error = [{"error": "urls must be a URL string or a list of URL strings."}]
        self.assertEqual(output, [
            [{"title": "Page", "link": before, "content": "Text"}],
            error,
            error,
            error,
            [{"title": "Page", "link": after, "content": "Text"}],
        ])
        self.assertEqual(router.extract.call_count, 2)

    def test_loaded_only_when_named_in_enabled_tools(self):
        # Isolate discovery from unrelated tools and their dependencies.
        tool_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "octotools", "tools", "webrouter_search",
        )
        with patch(
            "octotools.models.initializer.os.walk",
            return_value=[(tool_dir, [], ["tool.py"])],
        ), patch.dict(sys.modules, {"web_router": fake_sdk()}):
            router = sys.modules["web_router"].WebRouter
            for enabled_tools, loaded in ((["all"], False), (["WebRouter_Search_Tool"], True)):
                with self.subTest(enabled_tools=enabled_tools):
                    selected = Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")
                    self.assertEqual("WebRouter_Search_Tool" in selected.available_tools, loaded)
                    self.assertEqual("WebRouter_Search_Tool" in selected.toolbox_metadata, loaded)
        router.assert_not_called()


class MissingSdkTests(unittest.TestCase):
    def test_missing_sdk_names_the_extra(self):
        # A None entry makes the import fail as if the extra were not installed.
        with patch.dict(sys.modules, {"web_router": None}):
            with self.assertRaisesRegex(ImportError, "webrouter-search"):
                WebRouter_Search_Tool()


if __name__ == "__main__":
    unittest.main()
