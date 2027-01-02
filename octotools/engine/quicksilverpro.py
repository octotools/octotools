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

        self.model_string = model_string.removeprefix("quicksilverpro/")
        self.base_url = os.getenv("QUICKSILVERPRO_API_BASE") or QUICKSILVERPRO_DEFAULT_BASE_URL
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache
        self._structured_unsupported = False
        if use_cache:
            root = platformdirs.user_cache_dir("octotools")
            name = self.model_string.replace("/", "_")
            CachedEngine.__init__(self, os.path.join(root, f"cache_quicksilverpro_{name}.db"))

        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            max_retries=0,
            default_headers=_one_per_name(kwargs.pop("default_headers", None)),
            **kwargs,
        )
        self._set_client(client, kwargs)

    def _catalog_structured_support(self):
        # The model list does not say which models accept a JSON schema.
        return None
