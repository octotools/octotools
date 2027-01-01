import json
import os

import platformdirs
from openai import OpenAI

from octotools.models import formatters

from .base import CachedEngine
from .gateway import ChatGateway, _one_per_name

HOPSCOTCH_DEFAULT_BASE_URL = "https://api.hopscotchlabs.ai/v1"


class ChatHopscotch(ChatGateway):
    """Route hopscotch/<provider>/<model> through one plain chat completion.

    The planner and executor parse text. Tools that need a Pydantic object
    receive a locally validated reply, even on routes without schema support.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatGateway.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("HOPSCOTCH_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Please set HOPSCOTCH_API_KEY to use Hopscotch models.")

        self.model_string = model_string.removeprefix("hopscotch/")
        self.base_url = os.getenv("HOPSCOTCH_API_BASE") or HOPSCOTCH_DEFAULT_BASE_URL
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache
        self._structured_unsupported = False
        if use_cache:
            root = platformdirs.user_cache_dir("octotools")
            name = self.model_string.replace("/", "_")
            CachedEngine.__init__(self, os.path.join(root, f"cache_hopscotch_{name}.db"))

        # Enforce one request even when callers pass SDK retry options.
        kwargs["max_retries"] = 0
        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers=_one_per_name(kwargs.pop("default_headers", None)),
            **kwargs,
        )
        self._set_client(client, kwargs)

    def _is_pydantic_format(self, response_format):
        return (
            super()._is_pydantic_format(response_format)
            and response_format.__module__ != formatters.__name__
        )

    def _try_parse(self, params, response_format):
        # An SDK schema probe followed by a text fallback would send two requests.
        user = params["messages"][-1]
        schema = json.dumps(response_format.model_json_schema())
        instruction = f"Reply with only a JSON object matching this schema:\n{schema}"
        if isinstance(user["content"], str):
            user["content"] += "\n\n" + instruction
        else:
            user["content"].append({"type": "text", "text": instruction})

        text, usable = self._text_reply(params)
        parsed = self._parse_json_text(text, response_format) if usable else None
        if parsed is None:
            raise RuntimeError(
                f"The reply of {self.model_string} is not a valid {response_format.__name__}."
            )
        return parsed
