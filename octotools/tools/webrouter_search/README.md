# WebRouter Search Tool

Search the web and read page text with [WebRouter](https://github.com/Nimbleway/webrouter)
([documentation](https://docs.webrouter.net/)). It needs no account or API key: WebRouter
runs the call on one of its keyless backends and, if that backend fails or times out,
tries the next one, so a single rate-limited service does not stop the agent.

For an existing OctoTools installation, install the optional dependency from the
repository root:

```sh
python -m pip install '.[webrouter-search]'
```

To try only this tool in a fresh environment, install its minimal dependencies
and the local package without the unrelated model and vision dependencies:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r octotools/tools/webrouter_search/requirements.txt
python -m pip install --no-deps -e .
python octotools/tools/webrouter_search/tool.py
```

Select the tool with `enabled_tools=["WebRouter_Search_Tool"]` in `Initializer`.
It is not loaded by `enabled_tools=["all"]`, and the loader skips it when
`webrouter` is not installed.

```python
from octotools.tools.webrouter_search.tool import WebRouter_Search_Tool

tool = WebRouter_Search_Tool(timeout=30)
results = tool.execute(query="protein structure prediction", num_results=5, site="arxiv.org")
pages = tool.execute(urls=["https://docs.python.org/3/"])
```

Supply either `query` (with optional `num_results`, up to 20, and `site`) or
`urls` (up to 10). Search results have `title`, `link` and `snippet` keys, like
`Google_Search_Tool`, plus `published_date` when the backend has one. Page
results have `title`, `link` and `content` (cut to 10,000 characters); a page
that could not be read comes back as `link` and `error`.

The tool builds its router with `use_environment=False`, so it never reads
provider keys from the process environment or a `.env` file and never sends a
billed request on your behalf. Keyless results may lack a publish date.

What is sent: the search query and site filter, or the page URLs, only when the
tool is enabled and called.

Run the offline tests from the repository root:

```sh
python -m unittest discover -s tests -p 'test_webrouter_search.py'
```
