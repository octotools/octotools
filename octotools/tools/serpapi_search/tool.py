import json
import os
import ssl
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPErrorProcessor, HTTPSHandler, Request, build_opener

import certifi
from dotenv import load_dotenv

from octotools.tools.base import BaseTool

load_dotenv()

_SEARCH_URL = "https://serpapi.com/search.json"
_MAX_RESULTS = 10
_MAX_QUERY_LENGTH = 500
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_NO_RESULTS_MARKER = "hasn't returned any results"
_NO_RESULTS = "No results found."
_INVALID_RESPONSE = "SerpApi search failed or returned invalid data."


class _ReturnHTTPStatus(HTTPErrorProcessor):
    # Return 3xx as-is, before urllib can follow a redirect with the key in the URL.
    def http_response(self, request, response):
        return response

    https_response = http_response


_TLS_CONTEXT = ssl.create_default_context()
_TLS_CONTEXT.load_verify_locations(cafile=certifi.where())
# Unlike Requests/urllib3, urllib.request does not log the request URL at DEBUG.
_OPENER = build_opener(HTTPSHandler(context=_TLS_CONTEXT), _ReturnHTTPStatus())


def _is_web_url(link):
    if not isinstance(link, str) or any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in link
    ):
        return False
    try:
        parts = urlsplit(link)
        _ = parts.port  # Raises ValueError for an invalid port.
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


class SerpApi_Search_Tool(BaseTool):
    """Optional Google search through SerpApi, enabled by name only."""

    load_with_all = False

    def __init__(self):
        super().__init__(
            tool_name="SerpApi_Search_Tool",
            tool_description=(
                "Searches Google through SerpApi and returns organic results. "
                "Supports country targeting. Requires SERPAPI_API_KEY."
            ),
            tool_version="1.0.0",
            input_types={
                "query": f"str - Nonempty search query, at most {_MAX_QUERY_LENGTH} characters.",
                "num_results": f"int - Number of results, 1 to {_MAX_RESULTS} (default: 10).",
                "gl": "str - Optional two-letter country code, e.g. 'us' or 'gb'.",
            },
            output_type=(
                "list - Search results with title, link, snippet, and position and date "
                "when available; failures have an error field."
            ),
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Search Google for Python programming.",
                },
                {
                    "command": 'execution = tool.execute(query="AI regulation news", num_results=5, gl="gb")',
                    "description": "Return up to five results localized to the UK.",
                },
            ],
        )
        self.api_key = os.getenv("SERPAPI_API_KEY")

    def execute(
        self, query: str, num_results: int = _MAX_RESULTS, gl: str | None = None
    ) -> list[dict]:
        """Return organic results or a list containing a single error dictionary."""
        if (
            not self.api_key
            or (self.api_key.startswith("<") and self.api_key.endswith(">"))
            or any(not 33 <= ord(char) <= 126 for char in self.api_key)
        ):
            return [{"error": "Set a valid SERPAPI_API_KEY environment variable."}]
        if not isinstance(query, str) or not query.strip():
            return [{"error": "query must be a nonempty string."}]
        if len(query) > _MAX_QUERY_LENGTH:
            return [{"error": f"query must be at most {_MAX_QUERY_LENGTH} characters."}]
        if type(num_results) is not int or not 1 <= num_results <= _MAX_RESULTS:
            message = f"num_results must be an integer between 1 and {_MAX_RESULTS}."
            return [{"error": message}]
        if gl is not None and (
            not isinstance(gl, str)
            or len(gl) != 2
            or not gl.isascii()
            or not gl.isalpha()
        ):
            return [{"error": "gl must be a two-letter country code, e.g. 'us'."}]

        params = {"engine": "google_light", "q": query, "api_key": self.api_key}
        if gl is not None:
            params["gl"] = gl.lower()
        try:
            request = Request(
                f"{_SEARCH_URL}?{urlencode(params)}",
                headers={"User-Agent": "octotools"},
            )
            with _OPENER.open(request, timeout=30) as response:
                status = response.status
                if status != 200:
                    guidance = {
                        401: " Check your SerpApi API key.",
                        403: " Check whether your SerpApi account is allowed to search.",
                        429: " Check your SerpApi search quota or try again later.",
                    }.get(status, "")
                    return [
                        {"error": f"SerpApi search failed (HTTP {status}).{guidance}"}
                    ]
                body = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(body) <= _MAX_RESPONSE_BYTES:
                return self._results(json.loads(body), num_results)
        except Exception:
            # Errors can contain the request URL or response data, including the key.
            pass
        return [{"error": _INVALID_RESPONSE}]

    @staticmethod
    def _results(data, limit):
        if not isinstance(data, dict):
            raise ValueError("Invalid SerpApi response")
        error = data.get("error")
        if isinstance(error, str) and _NO_RESULTS_MARKER in error:
            return [{"error": _NO_RESULTS}]
        if error is not None:
            raise ValueError("SerpApi returned an error")

        organic = data.get("organic_results")
        if "organic_results" not in data:
            metadata = data.get("search_metadata")
            if isinstance(metadata, dict) and metadata.get("status") == "Success":
                return [{"error": _NO_RESULTS}]
        if not isinstance(organic, list):
            raise ValueError("Invalid SerpApi results")
        results = []
        for item in organic:
            if not isinstance(item, dict):
                raise ValueError("Invalid SerpApi result")
            link = item.get("link")
            if not _is_web_url(link):
                continue
            title = item.get("title") or ""
            snippet = item.get("snippet") or ""
            if not isinstance(title, str) or not isinstance(snippet, str):
                raise ValueError("Invalid SerpApi result")
            result = {"title": title, "link": link, "snippet": snippet}
            if type(item.get("position")) is int:
                result["position"] = item["position"]
            if isinstance(item.get("date"), str) and item["date"]:
                result["date"] = item["date"]
            results.append(result)
            if len(results) == limit:
                break
        return results or [{"error": _NO_RESULTS}]
