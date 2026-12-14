import json
import os
from urllib.parse import unquote, urlsplit

import requests

from octotools.tools.base import BaseTool

_SEARCH_URL = "https://api.context.dev/v1/web/search"
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class Context_Search_Tool(BaseTool):
    """Optional web search with query-relevant Highlights from Context.dev."""

    load_with_all = False

    def __init__(self):
        super().__init__(
            tool_name="Context_Search_Tool",
            tool_description=(
                "Search the web with Context.dev and return source URLs and "
                "query-relevant Highlights. When Highlights are unavailable, "
                "the snippet is labelled as a search description."
            ),
            tool_version="1.0.0",
            input_types={
                "query": "str - Nonempty search query, at most 500 characters.",
                "num_results": "int - Number of results, 1 to 100 (default: 10).",
            },
            output_type="list - Search results with title, link and snippet; failures have an error field.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python documentation", num_results=3)',
                    "description": "Find Python documentation and relevant passages.",
                }
            ],
        )
        self.api_key = os.getenv("CONTEXT_DEV_API_KEY")

    def execute(self, query: str, num_results: int = 10):
        """Return cited results, an empty list, or a fixed error dictionary.

        Requests have a 30-second socket inactivity timeout. The Executor's
        max_time additionally bounds the complete invocation.
        """
        if (
            not isinstance(self.api_key, str)
            or not self.api_key
            or (self.api_key.startswith("<") and self.api_key.endswith(">"))
            or any(not 33 <= ord(char) <= 126 for char in self.api_key)
        ):
            return [{"error": "Set a valid CONTEXT_DEV_API_KEY environment variable."}]
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            return [{"error": "query must contain 1 to 500 characters."}]
        if type(num_results) is not int or not 1 <= num_results <= 100:
            return [{"error": "num_results must be an integer between 1 and 100."}]

        try:
            with requests.post(
                _SEARCH_URL,
                headers={"Authorization": "Bearer " + self.api_key},
                json={
                    "query": query,
                    "numResults": num_results,
                    "highlightsOptions": {"enabled": True},
                },
                timeout=30,
                allow_redirects=False,
                stream=True,
            ) as response:
                if response.status_code != 200:
                    guidance = {
                        401: " Check your Context API key.",
                        402: " Check your Context API credits.",
                        403: " Check your Context account access.",
                        429: " Try again later after the rate limit resets.",
                    }.get(response.status_code, "")
                    return [
                        {
                            "error": f"Context search failed (HTTP {response.status_code}).{guidance}"
                        }
                    ]
                body = bytearray()
                for chunk in response.iter_content(chunk_size=16384):
                    body.extend(chunk)
                    if len(body) > _MAX_RESPONSE_BYTES:
                        return [{"error": "Context search response exceeded 2 MiB."}]
                return self._results(json.loads(body), num_results)
        except Exception:
            return [{"error": "Context search failed or returned invalid data."}]

    @staticmethod
    def _results(data, limit):
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("results"), list)
            or data.get("partial", False) is not False
        ):
            raise ValueError("Invalid Context response")
        output = []
        for item in data["results"]:
            if not isinstance(item, dict) or not isinstance(item.get("title"), str):
                raise ValueError("Invalid Context result")
            url = item.get("url")
            if (
                not isinstance(url, str)
                or any(
                    char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url
                )
                or "\\" in url
            ):
                raise ValueError("Invalid Context URL")
            parsed = urlsplit(url)
            host = unquote(parsed.hostname or "")
            if (
                parsed.scheme not in ("http", "https")
                or not host
                or parsed.username is not None
                or parsed.password is not None
                or (parsed.port is not None and not 1 <= parsed.port <= 65535)
                or any(
                    char.isspace()
                    or ord(char) < 32
                    or ord(char) == 127
                    or char in "/\\?#@"
                    for char in host
                )
            ):
                raise ValueError("Invalid Context URL")
            description = item.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError("Invalid Context description")
            passages = []
            highlights = item.get("highlights")
            if highlights is not None:
                if not isinstance(highlights, dict) or not isinstance(
                    highlights.get("code"), str
                ):
                    raise ValueError("Invalid Context Highlights")
                if highlights["code"] == "SUCCESS":
                    passages = highlights.get("highlights")
                    if not isinstance(passages, list) or any(
                        not isinstance(passage, str) for passage in passages
                    ):
                        raise ValueError("Invalid Context Highlights")
                    passages = [passage for passage in passages if passage.strip()]
            output.append(
                {
                    "title": item["title"],
                    "link": url,
                    "snippet": (
                        "\n".join(passages)
                        if passages
                        else "Search description: " + (description or "")
                    ),
                }
            )
        return output[:limit]
