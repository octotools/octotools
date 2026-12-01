import os
import unittest
from unittest.mock import MagicMock, patch

from octotools.models.initializer import Initializer
from octotools.tools.tapline_search.tool import Tapline_Search_Tool


def fake_response(status_code=200, payload=None, reason="OK"):
    response = MagicMock()
    response.status_code = status_code
    response.reason = reason
    response.json.return_value = payload if payload is not None else {}
    return response


class TaplineSearchTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict("os.environ", {"TAPLINE_API_KEY": "test-key"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tool = Tapline_Search_Tool()

    def test_missing_key_returns_error(self):
        with patch.dict("os.environ", {}, clear=True):
            tool = Tapline_Search_Tool()
        with patch("requests.get") as get:
            result = tool.execute(query="python")
        get.assert_not_called()
        self.assertIn("TAPLINE_API_KEY", result[0]["error"])

    def test_maps_results_and_sends_key_header(self):
        payload = {"results": [
            {"title": "Python", "url": "https://www.python.org/", "description": "Official site.",
             "published_at": "2025-01-02T00:00:00Z"},
            {"title": "Docs", "url": "https://docs.python.org/3/", "description": "Documentation.", "published_at": None},
            {"title": "Extra", "url": "https://example.org/", "description": "Over the limit."},
        ]}
        with patch("requests.get", return_value=fake_response(payload=payload)) as get:
            result = self.tool.execute(query="python", num_results=2, country="GB", time_range="week")

        self.assertEqual(result, [
            {"title": "Python", "link": "https://www.python.org/", "snippet": "Official site.",
             "published_date": "2025-01-02T00:00:00Z"},
            {"title": "Docs", "link": "https://docs.python.org/3/", "snippet": "Documentation."},
        ])
        self.assertEqual(get.call_args.args[0], "https://api.tapline.sh/v1/brave-search/search")
        kwargs = get.call_args.kwargs
        self.assertEqual(kwargs["params"], {"query": "python", "country": "gb", "freshness": "past_week"})
        self.assertEqual(kwargs["headers"]["X-API-Key"], "test-key")
        self.assertEqual(kwargs["headers"]["User-Agent"], "octotools-tapline-search")
        self.assertNotIn("test-key", str(kwargs["params"]))

    def test_num_results_is_capped_at_twenty(self):
        payload = {"results": [{"title": str(i), "url": f"https://example.org/{i}", "description": ""} for i in range(25)]}
        with patch("requests.get", return_value=fake_response(payload=payload)):
            result = self.tool.execute(query="python", num_results=50)
        self.assertEqual(len(result), 20)

    def test_empty_results_return_error(self):
        with patch("requests.get", return_value=fake_response(payload={"results": []})):
            result = self.tool.execute(query="python")
        self.assertEqual(result, [{"error": "No results found."}])

    def test_api_error_message_is_reported(self):
        response = fake_response(401, {"code": "unauthenticated", "message": "API key is invalid."}, "Unauthorized")
        with patch("requests.get", return_value=response):
            result = self.tool.execute(query="python")
        self.assertEqual(result, [{"error": "Tapline API error (HTTP 401): API key is invalid."}])

    def test_invalid_time_range_is_rejected(self):
        with patch("requests.get") as get:
            result = self.tool.execute(query="python", time_range="decade")
        get.assert_not_called()
        self.assertIn("Invalid time_range", result[0]["error"])

    def test_loaded_only_when_named_in_enabled_tools(self):
        tool_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "octotools", "tools", "tapline_search",
        )
        with patch(
            "octotools.models.initializer.os.walk",
            return_value=[(tool_dir, [], ["tool.py"])],
        ), patch("requests.get") as get:
            for enabled_tools, loaded in ((["all"], False), (["Tapline_Search_Tool"], True)):
                with self.subTest(enabled_tools=enabled_tools):
                    selected = Initializer(enabled_tools=enabled_tools, model_string="gpt-4o")
                    self.assertEqual("Tapline_Search_Tool" in selected.available_tools, loaded)
                    self.assertEqual("Tapline_Search_Tool" in selected.toolbox_metadata, loaded)
        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
