import os
import requests
from typing import List, Dict, Any, Optional
from urllib.parse import urlsplit

from octotools.tools.base import BaseTool

from dotenv import load_dotenv
load_dotenv()

_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
_MAX_RESULTS = 10
_MAX_QUERY_LENGTH = 500
_NO_RESULTS = "Google didn't return any results."


def _no_netrc_auth(request):
    """Explicit no-op auth, so Requests never adds .netrc credentials to the request."""
    return request


def _is_web_url(link):
    """Whether link is an http(s) URL with a hostname and no whitespace or control characters."""
    if not isinstance(link, str) or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in link):
        return False
    try:
        parts = urlsplit(link)
        _ = parts.port  # Raises ValueError for an invalid port.
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


class SearchApi_Search_Tool(BaseTool):
    """Optional Google search through SearchApi. Loaded only when named in enabled_tools."""

    # Needs SEARCHAPI_API_KEY, so load it only when it is named in enabled_tools, not via ["all"].
    load_with_all = False
    TIME_RANGES = {"day": "last_day", "week": "last_week", "month": "last_month", "year": "last_year"}

    def __init__(self):
        super().__init__(
            tool_name="SearchApi_Search_Tool",
            tool_description="A tool that performs Google searches through the SearchApi API and returns the title, link, snippet, and domain of each result. Supports country targeting and recency filtering.",
            tool_version="1.0.0",
            input_types={
                "query": f"str - Nonempty search query, at most {_MAX_QUERY_LENGTH} characters.",
                "num_results": f"int - Number of results, 1 to {_MAX_RESULTS} (default: 10).",
                "gl": "str - Optional two-letter country code for localized results, e.g. 'us', 'gb', 'de' (default: None).",
                "time_range": "str - Optional recency filter: 'day', 'week', 'month', or 'year' (default: None).",
            },
            output_type="list - Search results with title, link, snippet and domain; failures have an error field.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Perform a Google search for 'Python programming' and return the default number of results."
                },
                {
                    "command": 'execution = tool.execute(query="AI regulation news", num_results=5, time_range="week")',
                    "description": "Search for 'AI regulation news' published in the past week and return 5 results."
                },
            ],
        )
        self.api_key = os.getenv("SEARCHAPI_API_KEY")  # Ref: https://www.searchapi.io/docs/google

    def execute(
        self,
        query: str,
        num_results: int = 10,
        gl: Optional[str] = None,
        time_range: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes a Google search through SearchApi based on the provided query.

        Inputs are validated on every call before any request is made. Failures
        return a fixed error dictionary and never raise, so later calls in the
        same batch still run.

        Parameters:
            query (str): The search query (at most 500 characters).
            num_results (int): The number of search results to return (1 to 10, default: 10).
            gl (str): Optional two-letter country code for localized results.
            time_range (str): Optional recency filter: 'day', 'week', 'month', or 'year'.

        Returns:
            List[Dict[str, Any]]: Search results, or a single dictionary with an error field.
        """
        if (
            not isinstance(self.api_key, str)
            or not self.api_key
            or (self.api_key.startswith("<") and self.api_key.endswith(">"))
            or any(not 33 <= ord(char) <= 126 for char in self.api_key)
        ):
            return [{"error": "Set a valid SEARCHAPI_API_KEY environment variable."}]
        if not isinstance(query, str) or not query.strip():
            return [{"error": "query must be a nonempty string."}]
        if len(query) > _MAX_QUERY_LENGTH:
            return [{"error": f"query must be at most {_MAX_QUERY_LENGTH} characters."}]
        if type(num_results) is not int or not 1 <= num_results <= _MAX_RESULTS:
            return [{"error": f"num_results must be an integer between 1 and {_MAX_RESULTS}."}]
        if gl is not None and (
            not isinstance(gl, str) or len(gl) != 2 or not gl.isascii() or not gl.isalpha()
        ):
            return [{"error": "gl must be a two-letter country code, e.g. 'us'."}]
        if time_range is not None and (not isinstance(time_range, str) or time_range not in self.TIME_RANGES):
            return [{"error": f"time_range must be one of: {', '.join(self.TIME_RANGES)}."}]

        # Google always returns up to 10 results per page, so the count is trimmed here
        # instead of being sent as a parameter.
        params = {"engine": "google", "q": query}
        if gl:
            params["gl"] = gl.lower()
        if time_range:
            params["time_period"] = self.TIME_RANGES[time_range]
        headers = {"Authorization": "Bearer " + self.api_key, "User-Agent": "octotools"}

        try:
            response = requests.get(
                _SEARCH_URL,
                params=params,
                headers=headers,
                auth=_no_netrc_auth,
                timeout=30,
                allow_redirects=False,
            )
            if response.status_code != 200:
                guidance = {
                    401: " Check your SearchApi API key.",
                    429: " Try again later after the rate limit resets.",
                }.get(response.status_code, "")
                return [{"error": f"SearchApi search failed (HTTP {response.status_code}).{guidance}"}]
            return self._results(response.json(), num_results)
        except Exception:
            return [{"error": "SearchApi search failed or returned invalid data."}]

    @staticmethod
    def _results(data, limit):
        if not isinstance(data, dict):
            raise ValueError("Invalid SearchApi response")
        error = data.get("error")
        if error is not None and error != _NO_RESULTS:
            raise ValueError("SearchApi returned an error")
        organic = data.get("organic_results")
        if organic is None:
            # Zero results come back as HTTP 200 with the no-results error, or with a
            # successful status and no organic_results at all.
            metadata = data.get("search_metadata")
            if error == _NO_RESULTS or (isinstance(metadata, dict) and metadata.get("status") == "Success"):
                return [{"error": "No results found."}]
            raise ValueError("Invalid SearchApi response")
        if not isinstance(organic, list):
            raise ValueError("Invalid SearchApi response")
        output = []
        for item in organic:
            if not isinstance(item, dict):
                raise ValueError("Invalid SearchApi result")
            link = item.get("link")
            if not _is_web_url(link):
                continue
            title = item.get("title") or ""
            snippet = item.get("snippet") or ""
            domain = item.get("domain")
            if not isinstance(title, str) or not isinstance(snippet, str):
                raise ValueError("Invalid SearchApi result")
            result = {"title": title, "link": link, "snippet": snippet}
            # Some links are google.com/goto redirects to the page; domain names the real host.
            if isinstance(domain, str) and domain:
                result["domain"] = domain
            output.append(result)
            if len(output) >= limit:
                break
        if not output:
            return [{"error": "No results found."}]
        return output

    def get_metadata(self):
        """
        Returns the metadata for the SearchApi_Search_Tool.

        Returns:
            dict: A dictionary containing the tool's metadata.
        """
        metadata = super().get_metadata()
        return metadata


if __name__ == "__main__":
    # Test command:
    """
    Run the following commands in the terminal to test the script:

    export SEARCHAPI_API_KEY=your_api_key_here
    cd octotools/tools/searchapi_search
    python tool.py
    """

    # Example usage of the SearchApi_Search_Tool
    tool = SearchApi_Search_Tool()

    # Get tool metadata
    metadata = tool.get_metadata()
    print(metadata)

    # Execute the tool to perform a Google search
    query = "nobel prize winners in chemistry 2024"
    try:
        execution = tool.execute(query=query, num_results=5)
        print("\nExecution Result:")
        print(f"Search query: {query}")
        print(f"Number of results: {len(execution)}")
        print("\nSearch Results:")
        if "error" in execution[0]:
            print(f"Error: {execution[0]['error']}")
        else:
            for i, item in enumerate(execution, 1):
                print(f"\n{i}. Title: {item['title']}")
                print(f"   URL: {item['link']}")
                print(f"   Domain: {item.get('domain', '')}")
                print(f"   Snippet: {item['snippet']}")
    except Exception as e:
        print(f"Execution failed: {e}")

    print("Done!")
