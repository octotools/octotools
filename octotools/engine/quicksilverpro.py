import os

import platformdirs
from openai import OpenAI

from .base import CachedEngine
from .gateway import ChatGateway, _one_per_name

QUICKSILVERPRO_DEFAULT_BASE_URL = "https://api.quicksilverpro.io/v1"


class ChatQuickSilverPro(ChatGateway):
    """QuickSilver Pro, a paid OpenAI-compatible API (https://quicksilverpro.io/docs/).

    Model strings use the ``quicksilverpro/`` prefix followed by a model id,
    e.g. ``quicksilverpro/deepseek-v4.1-flash-1214``. Request building, reply checks,
    structured output with its plain-text fallback and the cache rules are
    those of ``ChatGateway``; only the key, endpoint and cache file differ.

    Claude models there do not enforce a JSON schema: the request succeeds and
    the reply is ordinary prose (https://quicksilverpro.io/docs/models/). A call
    with a Pydantic ``response_format`` is refused for them before it is sent.
    The Solver makes such calls, so it does not support Claude models here.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatGateway.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("QUICKSILVERPRO_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Please set QUICKSILVERPRO_API_KEY to use QuickSilver Pro models.")

        self.model_string = model_string.strip().removeprefix("quicksilverpro/").strip()
        if not self.model_string:
            raise ValueError("Please give a model id after 'quicksilverpro/', e.g. 'quicksilverpro/glm-5.4'.")
        self.base_url = os.getenv("QUICKSILVERPRO_API_BASE", "").strip() or QUICKSILVERPRO_DEFAULT_BASE_URL
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache
        self._structured_unsupported = False
        if use_cache:
            root = platformdirs.user_cache_dir("octotools")
            name = self.model_string.replace("/", "_")
            CachedEngine.__init__(self, os.path.join(root, f"cache_quicksilverpro_{name}.db"))

        # A generation request is never sent twice by the SDK, whatever the caller passes.
        kwargs["max_retries"] = 0
        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers=_one_per_name(kwargs.pop("default_headers", None)),
            **kwargs,
        )
        self._set_client(client, kwargs)

    def generate(self, content, system_prompt=None, temperature=0, max_tokens=4000,
                 top_p=0.99, response_format=None, **kwargs):
        if self._is_pydantic_format(response_format) and self.model_string.lower().startswith("claude-"):
            raise ValueError(
                f"{self.model_string} does not enforce a JSON schema on QuickSilver Pro, so it cannot "
                f"answer a structured call ({response_format.__name__}), and the Solver needs those. "
                "Use a model with JSON Schema support, e.g. 'quicksilverpro/glm-5.4'. "
                "See https://quicksilverpro.io/docs/models/"
            )
        return super().generate(
            content, system_prompt=system_prompt, temperature=temperature,
            max_tokens=max_tokens, top_p=top_p, response_format=response_format, **kwargs,
        )

    def _catalog_structured_support(self):
        # The model list does not say which models accept a JSON schema.
        return None
