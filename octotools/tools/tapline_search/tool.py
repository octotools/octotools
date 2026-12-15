import json
import os
import requests
from typing import List, Dict, Any, Optional
from urllib.parse import urlsplit

from octotools.tools.base import BaseTool

from dotenv import load_dotenv
load_dotenv()

_SEARCH_URL = "https://api.tapline.sh/v1/brave-search/search"
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def _no_netrc_auth(request):
    """Explicit no-op auth, so Requests never adds .netrc credentials to the request."""
    return request


class Tapline_Search_Tool(BaseTool):
    # Needs TAPLINE_API_KEY, so load it only when it is named in enabled_tools, not via ["all"].
    load_with_all = False
    TIME_RANGES = {"day": "past_day", "week": "past_week", "month": "past_month", "year": "past_year"}

    def __init__(self):
        super().__init__(
            tool_name="Tapline_Search_Tool",
            tool_description="A tool that performs web searches through the Tapline API (Brave Search results) and returns the title, link, and snippet of each result. Supports country targeting and recency filtering.",
            tool_version="1.0.0",
            input_types={
                "query": "str - Nonempty search query, at most 400 characters.",
                "num_results": "int - The number of search results to return, 1 to 20 (default: 10).",
                "country": "str - Optional two-letter country code for localized results, e.g. 'us', 'gb', 'de' (default: None).",
                "time_range": "str - Optional recency filter: 'day', 'week', 'month', or 'year' (default: None).",
            },
            output_type="list - A list of dictionaries containing search result information.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Perform a web search for 'Python programming' and return the default number of results."
                },
                {
                    "command": 'execution = tool.execute(query="AI regulation news", num_results=5, time_range="week")',
                    "description": "Search for 'AI regulation news' published in the past week and return 5 results."
                },
            ],
        )
        self.api_key = os.getenv("TAPLINE_API_KEY")  # Ref: https://tapline.sh

    def execute(
        self,
        query: str,
        num_results: int = 10,
        country: Optional[str] = None,
        time_range: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes a web search through Tapline based on the provided query.

        Parameters:
            query (str): The search query.
            num_results (int): The number of search results to return (default: 10, max: 20).
            country (str): Optional two-letter country code for localized results.
            time_range (str): Optional recency filter: 'day', 'week', 'month', or 'year'.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing search result information.
        """
        if (
            not isinstance(self.api_key, str)
            or not self.api_key
            or (self.api_key.startswith("<") and self.api_key.endswith(">"))
            or any(not 33 <= ord(char) <= 126 for char in self.api_key)
        ):
            return [{"error": "Set a valid TAPLINE_API_KEY environment variable."}]
        if not isinstance(query, str) or not query.strip() or len(query) > 400:
            return [{"error": "query must contain 1 to 400 characters."}]
        if type(num_results) is not int or not 1 <= num_results <= 20:
            return [{"error": "num_results must be an integer between 1 and 20."}]
        if country is not None and (
            not isinstance(country, str) or len(country) != 2 or not country.isascii() or not country.isalpha()
        ):
            return [{"error": "country must be a two-letter country code, e.g. 'us'."}]
        if time_range is not None and (not isinstance(time_range, str) or time_range not in self.TIME_RANGES):
            return [{"error": f"time_range must be one of: {', '.join(self.TIME_RANGES)}."}]

        params = {"query": query}
        if country:
            params["country"] = country.lower()
        if time_range:
            params["freshness"] = self.TIME_RANGES[time_range]
        headers = {"X-API-Key": self.api_key, "User-Agent": "octotools-tapline-search"}

        try:
            with requests.get(
                _SEARCH_URL,
                params=params,
                headers=headers,
                auth=_no_netrc_auth,
                timeout=30,
                allow_redirects=False,
                stream=True,
            ) as response:
                if response.status_code != 200:
                    guidance = {
                        401: " Check your Tapline API key.",
                        402: " Check your Tapline credits.",
                        403: " Check your Tapline account access.",
                        429: " Try again later after the rate limit resets.",
                    }.get(response.status_code, "")
                    return [{"error": f"Tapline search failed (HTTP {response.status_code}).{guidance}"}]
                body = bytearray()
                for chunk in response.iter_content(chunk_size=16384):
                    body.extend(chunk)
                    if len(body) > _MAX_RESPONSE_BYTES:
                        return [{"error": "Tapline search response exceeded 2 MiB."}]
                output = self._results(json.loads(body), num_results)
        except Exception:
            return [{"error": "Tapline search failed or returned invalid data."}]

        if not output:
            return [{"error": "No results found."}]
        return output

    @staticmethod
    def _results(data, limit):
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ValueError("Invalid Tapline response")
        output = []
        for item in data["results"][:limit]:
            if not isinstance(item, dict) or not isinstance(item.get("title"), str):
                raise ValueError("Invalid Tapline result")
            url = item.get("url")
            if (
                not isinstance(url, str)
                or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url)
                or urlsplit(url).scheme not in ("http", "https")
                or not urlsplit(url).hostname
            ):
                raise ValueError("Invalid Tapline URL")
            description = item.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError("Invalid Tapline description")
            result = {"title": item["title"], "link": url, "snippet": description or ""}
            if isinstance(item.get("published_at"), str):
                result["published_date"] = item["published_at"]
            output.append(result)
        return output

    def get_metadata(self):
        """
        Returns the metadata for the Tapline_Search_Tool.

        Returns:
            dict: A dictionary containing the tool's metadata.
        """
        metadata = super().get_metadata()
        return metadata


if __name__ == "__main__":
    # Test command:
    """
    Run the following commands in the terminal to test the script:

    export TAPLINE_API_KEY=your_api_key_here
    cd octotools/tools/tapline_search
    python tool.py
    """

    # Example usage of the Tapline_Search_Tool
    tool = Tapline_Search_Tool()

    # Get tool metadata
    metadata = tool.get_metadata()
    print(metadata)

    # Execute the tool to perform a web search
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
                print(f"   Snippet: {item['snippet']}")
    except Exception as e:
        print(f"Execution failed: {e}")

    print("Done!")
