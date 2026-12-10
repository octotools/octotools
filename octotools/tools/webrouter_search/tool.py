import ipaddress
import socket
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

from octotools.tools.base import BaseTool


def _address_literal(host):
    """Return the IP address a host literal names, or None for a domain name."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        # Also catch shorthand IPv4 forms such as 127.1, 0x7f.0.0.1 or 2130706433.
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def _public_url(url):
    """Return the URL without its fragment, or raise ValueError if it must not be sent."""
    if not isinstance(url, str):
        raise ValueError(f"URL must be a string: {url!r}")
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").rstrip(".").lower()
        parts.port  # Raises ValueError for an invalid port.
    except ValueError as exc:
        raise ValueError(f"Invalid URL {url!r}: {exc}") from None
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise ValueError(f"Only http(s) URLs with a host are supported: {url!r}")
    if parts.username is not None or parts.password is not None:
        # Leave the URL out of the message so the credentials are not repeated.
        raise ValueError(f"URLs with embedded credentials are not supported (host: {host}).")
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError(f"Local addresses are not supported: {url!r}")
    address = _address_literal(host)
    if address is not None:
        mapped = getattr(address, "ipv4_mapped", None)
        if not (mapped or address).is_global:
            raise ValueError(f"Local or private addresses are not supported: {url!r}")
    return urlunsplit(parts._replace(fragment=""))


class WebRouter_Search_Tool(BaseTool):
    # Works without an API key, so load it only when it is named in enabled_tools, not via ["all"].
    load_with_all = False

    def __init__(self, timeout=30):
        # The loader must skip this optional tool when its SDK is unavailable.
        try:
            from web_router import WebRouter
        except ImportError as exc:
            raise ImportError(
                "Install the webrouter-search extra: pip install '.[webrouter-search]'"
            ) from exc

        super().__init__(
            tool_name="WebRouter_Search_Tool",
            tool_description=(
                "Search the web or read the text of web pages through WebRouter. "
                "No account or API key needed; if one keyless backend fails, the next one is tried. "
                "Supply query to search, or urls to read pages, not both."
            ),
            tool_version="1.0.0",
            input_types={
                "query": "str - The search query. Omit when reading pages.",
                "num_results": "int - The number of search results to return (default: 10, max: 20).",
                "site": "str - Optional domain to restrict search results to, e.g. 'arxiv.org' (default: None).",
                "urls": "list[str] - Up to 10 public HTTP(S) page URLs to read, without credentials. Omit when searching.",
            },
            output_type="list - A list of dictionaries: title, link and snippet for search results; title, link and content for pages; or an error field.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Perform a web search for 'Python programming' and return the default number of results."
                },
                {
                    "command": 'execution = tool.execute(query="protein structure prediction", num_results=5, site="arxiv.org")',
                    "description": "Search arxiv.org for 'protein structure prediction' and return 5 results."
                },
                {
                    "command": 'execution = tool.execute(urls=["https://docs.python.org/3/"])',
                    "description": "Read the text of the Python documentation home page."
                },
            ],
        )
        self.timeout = timeout
        self.router_class = WebRouter

    def execute(
        self,
        query: Optional[str] = None,
        num_results: int = 10,
        site: Optional[str] = None,
        urls: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Searches the web, or reads web pages, through WebRouter.

        Parameters:
            query (str): The search query.
            num_results (int): The number of search results to return (default: 10, max: 20).
            site (str): Optional domain to restrict search results to.
            urls (list[str]): Up to 10 public HTTP(S) page URLs to read instead of searching.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing search results or page text.
        """
        if isinstance(urls, str):
            urls = [urls]
        if bool(query) == bool(urls):
            return [{"error": "Supply either query or urls, not both."}]
        if urls and len(urls) > 10:
            return [{"error": "Supply at most 10 urls."}]
        if urls:
            # Check every URL before any is sent: the remaining URL goes to external providers.
            try:
                urls = [_public_url(url) for url in urls]
            except ValueError as exc:
                return [{"error": str(exc)}]

        try:
            # use_environment=False: never pick up provider keys from the process environment or a .env file.
            with self.router_class(use_environment=False) as router:
                if urls:
                    return self._read(router, urls)
                return self._search(router, query, num_results, site)
        except Exception as e:
            return [{"error": f"An error occurred: {str(e)}"}]

    def _search(self, router, query, num_results, site):
        num_results = max(1, min(int(num_results), 20))
        response = router.search(
            query,
            max_results=num_results,
            include_domains=[site] if site else None,
            timeout=self.timeout,
        )
        output = []
        for item in response.results[:num_results]:
            result = {
                "title": item.title or "",
                "link": item.url,
                "snippet": (item.description or item.content or "")[:2000],  # Limit each snippet to 2000 characters
            }
            if item.published_date:
                result["published_date"] = str(item.published_date)
            output.append(result)
        if not output:
            return [{"error": "No results found."}]
        return output

    def _read(self, router, urls):
        response = router.extract(urls, timeout=self.timeout)
        output = [
            {
                "title": doc.title or "",
                "link": doc.url,
                "content": (doc.content or "")[:10000],  # Limit each page to 10000 characters
            }
            for doc in response.documents
        ]
        output += [
            {"link": failure.url, "error": failure.error}
            for failure in response.failures
        ]
        return output

    def get_metadata(self):
        """
        Returns the metadata for the WebRouter_Search_Tool.

        Returns:
            dict: A dictionary containing the tool's metadata.
        """
        metadata = super().get_metadata()
        return metadata


if __name__ == "__main__":
    # Test command:
    """
    Run the following commands in the terminal to test the script:

    pip install '.[webrouter-search]'
    cd octotools/tools/webrouter_search
    python tool.py
    """

    # Example usage of the WebRouter_Search_Tool
    tool = WebRouter_Search_Tool()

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
                print(f"   Snippet: {item['snippet'][:200]}...")

        # Read the first result's page
        if "error" not in execution[0]:
            page = tool.execute(urls=[execution[0]["link"]])
            print(f"\nPage: {page[0].get('title')} ({len(page[0].get('content', ''))} characters)")
    except Exception as e:
        print(f"Execution failed: {e}")

    print("Done!")
