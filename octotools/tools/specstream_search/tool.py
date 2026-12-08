import os
import requests
from typing import List, Dict, Any

from octotools.tools.base import BaseTool

from dotenv import load_dotenv
load_dotenv()


class SpecStream_Search_Tool(BaseTool):
    # Paid API, so load it only when it is named in enabled_tools, not via ["all"].
    load_with_all = False

    def __init__(self):
        super().__init__(
            tool_name="SpecStream_Search_Tool",
            tool_description="A tool that performs web searches through the SpecStream API and returns the title, link, and snippet of each result, with the publication date when known.",
            tool_version="1.0.0",
            input_types={
                "query": "str - The search query to be used for the web search.",
                "num_results": "int - The number of search results to return (default: 10, max: 20).",
            },
            output_type="list - A list of dictionaries containing search result information.",
            demo_commands=[
                {
                    "command": 'execution = tool.execute(query="Python programming")',
                    "description": "Perform a web search for 'Python programming' and return the default number of results."
                },
                {
                    "command": 'execution = tool.execute(query="protein structure prediction", num_results=5)',
                    "description": "Perform a web search for 'protein structure prediction' and return 5 results."
                },
            ],
        )
        self.api_key = os.getenv("SPECSTREAM_API_KEY")  # Ref: https://specstream.ai
        self.base_url = "https://api.specstream.ai/v1/web-search"

    def execute(self, query: str, num_results: int = 10) -> List[Dict[str, Any]]:
        """
        Executes a web search through SpecStream based on the provided query.

        Parameters:
            query (str): The search query.
            num_results (int): The number of search results to return (default: 10, max: 20).

        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing search result information.
        """
        if not self.api_key:
            return [{"error": "SpecStream API key is not set. Please set the SPECSTREAM_API_KEY environment variable."}]

        num_results = max(1, min(int(num_results), 20))
        params = {"q": query, "num": num_results, "speed": "fast"}
        headers = {"Authorization": f"Bearer {self.api_key}"}

        try:
            response = requests.get(self.base_url, params=params, headers=headers, timeout=30)
            data = response.json()
            if response.status_code != 200:
                error = data.get("error") if isinstance(data, dict) else None
                detail = error.get("message") if isinstance(error, dict) else error
                return [{"error": f"SpecStream API error (HTTP {response.status_code}): {detail or response.reason}"}]

            # Results are inside "data", not at the top level.
            sources = (data.get("data") or {}).get("sources") or []
            output = []
            for item in sources:
                link = item.get("url") or ""
                if not link:
                    continue
                snippet = item.get("snippet") or " ".join(item.get("highlights") or [])
                result = {
                    "title": item.get("title") or "",
                    "link": link,
                    "snippet": snippet,
                }
                if item.get("published"):
                    result["published_date"] = item["published"]
                output.append(result)
                if len(output) >= num_results:
                    break

            if not output:
                return [{"error": "No results found."}]
            return output

        except Exception as e:
            return [{"error": f"An error occurred: {str(e)}"}]

    def get_metadata(self):
        """
        Returns the metadata for the SpecStream_Search_Tool.

        Returns:
            dict: A dictionary containing the tool's metadata.
        """
        metadata = super().get_metadata()
        return metadata


if __name__ == "__main__":
    # Test command:
    """
    Run the following commands in the terminal to test the script:

    export SPECSTREAM_API_KEY=your_api_key_here
    cd octotools/tools/specstream_search
    python tool.py
    """

    # Example usage of the SpecStream_Search_Tool
    tool = SpecStream_Search_Tool()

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
    except Exception as e:
        print(f"Execution failed: {e}")

    print("Done!")
