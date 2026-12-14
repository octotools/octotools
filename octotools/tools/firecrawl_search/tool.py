import os
import requests
from typing import List, Dict, Any

from octotools.tools.base import BaseTool

from dotenv import load_dotenv
load_dotenv()

_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
_MAX_RESULTS = 20
_MAX_QUERY_LENGTH = 500


def _no_netrc_auth(request):
    """Explicit no-op auth, so Requests never adds .netrc credentials to the request."""
    return request


class Firecrawl_Search_Tool(BaseTool):
    """Optional web search through Firecrawl. Loaded only when named in enabled_tools."""

    load_with_all = False

    def __init__(self):
        super().__init__(
            tool_name="Firecrawl_Search_Tool",
            tool_description="A tool that performs web searches through the Firecrawl API and returns the title, link, and snippet of each result.",
            tool_version="1.0.0",
            input_types={
                "query": f"str - Nonempty search query, at most {_MAX_QUERY_LENGTH} characters.",
                "num_results": f"int - Number of results, 1 to {_MAX_RESULTS} (default: 10).",
            },
            output_type="list - Search results with title, link and snippet; failures have an error field.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Perform a web search for 'Python programming' and return the default number of results."
                },
                {
                    "command": 'execution = tool.execute(query="latest James Webb telescope discoveries", num_results=5)',
                    "description": "Search for 'latest James Webb telescope discoveries' and return 5 results."
                },
            ],
        )
        self.api_key = os.getenv("FIRECRAWL_API_KEY")  # Optional, raises rate limits (Ref: https://firecrawl.dev/?utm_source=octotools&utm_medium=integration)

    def execute(self, query: str, num_results: int = 10) -> List[Dict[str, Any]]:
        """
        Executes a web search through Firecrawl based on the provided query.

        Inputs are validated on every call before any request is made. Without
        FIRECRAWL_API_KEY the request is sent without credentials. Failures
        return a fixed error dictionary and never raise, so later calls in the
        same batch still run.

        Parameters:
            query (str): The search query (at most 500 characters).
            num_results (int): The number of search results to return (1 to 20, default: 10).

        Returns:
            List[Dict[str, Any]]: Search results, or a single dictionary with an error field.
        """
        if self.api_key is not None and (
            not isinstance(self.api_key, str)
            or (self.api_key and (
                (self.api_key.startswith("<") and self.api_key.endswith(">"))
                or any(not 33 <= ord(char) <= 126 for char in self.api_key)
            ))
        ):
            return [{"error": "Set a valid FIRECRAWL_API_KEY environment variable, or unset it."}]
        if not isinstance(query, str) or not query.strip():
            return [{"error": "query must be a nonempty string."}]
        if len(query) > _MAX_QUERY_LENGTH:
            return [{"error": f"query must be at most {_MAX_QUERY_LENGTH} characters."}]
        if type(num_results) is not int or not 1 <= num_results <= _MAX_RESULTS:
            return [{"error": f"num_results must be an integer between 1 and {_MAX_RESULTS}."}]

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "octotools",
        }
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key

        try:
            response = requests.post(
                _SEARCH_URL,
                json={"query": query, "limit": num_results, "sources": ["web"]},
                headers=headers,
                auth=_no_netrc_auth,
                timeout=30,
                allow_redirects=False,
            )
            if response.status_code != 200:
                guidance = {
                    401: " Check your Firecrawl API key.",
                    402: " Check your Firecrawl credits.",
                    403: " Check your Firecrawl account access.",
                    429: " Try again later after the rate limit resets.",
                }.get(response.status_code, "")
                return [{"error": f"Firecrawl search failed (HTTP {response.status_code}).{guidance}"}]
            return self._results(response.json(), num_results)
        except Exception:
            return [{"error": "Firecrawl search failed or returned invalid data."}]

    @staticmethod
    def _results(data, limit):
        if not isinstance(data, dict) or not isinstance(data.get("data", {}), (dict, type(None))):
            raise ValueError("Invalid Firecrawl response")
        web = (data.get("data") or {}).get("web") or []
        if not isinstance(web, list):
            raise ValueError("Invalid Firecrawl response")
        output = []
        for item in web:
            if not isinstance(item, dict):
                raise ValueError("Invalid Firecrawl result")
            link = item.get("url")
            if not isinstance(link, str) or not link.startswith(("http://", "https://")):
                continue
            title = item.get("title") or ""
            snippet = item.get("description") or ""
            if not isinstance(title, str) or not isinstance(snippet, str):
                raise ValueError("Invalid Firecrawl result")
            output.append({"title": title, "link": link, "snippet": snippet})
            if len(output) >= limit:
                break
        if not output:
            return [{"error": "No results found."}]
        return output

    def get_metadata(self):
        """
        Returns the metadata for the Firecrawl_Search_Tool.

        Returns:
            dict: A dictionary containing the tool's metadata.
        """
        metadata = super().get_metadata()
        return metadata


if __name__ == "__main__":
    # Test command:
    """
    Run the following commands in the terminal to test the script:

    export FIRECRAWL_API_KEY=your_api_key_here  # optional, raises rate limits
    cd octotools/tools/firecrawl_search
    python tool.py
    """

    # Example usage of the Firecrawl_Search_Tool
    tool = Firecrawl_Search_Tool()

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
