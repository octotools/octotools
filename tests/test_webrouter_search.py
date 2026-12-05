import builtins
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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


class WebRouterSearchTests(unittest.TestCase):
    def setUp(self):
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
        output = self.tool.execute(urls="https://docs.python.org/3/")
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

    def test_missing_sdk_names_the_extra(self):
        original = builtins.__import__

        def without_webrouter(name, *args, **kwargs):
            if name == "web_router":
                raise ImportError("webrouter not installed")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_webrouter):
            with self.assertRaisesRegex(ImportError, "webrouter-search"):
                WebRouter_Search_Tool()

    def test_loaded_only_when_named_in_enabled_tools(self):
        # Isolate discovery from unrelated tools and their dependencies.
        tool_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "octotools", "tools", "webrouter_search",
        )
        with patch(
            "octotools.models.initializer.os.walk",
            return_value=[(tool_dir, [], ["tool.py"])],
        ), patch("web_router.WebRouter") as router:
            for enabled_tools, loaded in ((["all"], False), (["WebRouter_Search_Tool"], True)):
                with self.subTest(enabled_tools=enabled_tools):
                    selected = Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")
                    self.assertEqual("WebRouter_Search_Tool" in selected.available_tools, loaded)
                    self.assertEqual("WebRouter_Search_Tool" in selected.toolbox_metadata, loaded)
        router.assert_not_called()


if __name__ == "__main__":
    unittest.main()
