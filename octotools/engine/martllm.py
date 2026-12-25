import os

import platformdirs
from openai import OpenAI

from .atlascloud import ChatAtlasCloud
from .base import CachedEngine


MARTLLM_DEFAULT_BASE_URL = "https://api.martllm.com/v1"


class ChatMartLLM(ChatAtlasCloud):
    """MartLLM, an OpenAI-compatible API (https://martllm.com/docs?ref=agent:octotools).

    Model strings use the ``martllm/`` prefix followed by a MartLLM model id,
    e.g. ``martllm/deepseek/deepseek-v3.1``. Request building, structured
    output with its plain-text fallback and the cache are the same as the
    other OpenAI-compatible engine (``ChatAtlasCloud``); only the endpoint, the
    key and the model-catalog lookup differ.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatAtlasCloud.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("MARTLLM_API_KEY")
        if api_key is None:
            raise ValueError(
                "Please set the MARTLLM_API_KEY environment variable to use "
                "MartLLM models."
            )

        self.model_string = model_string.removeprefix("martllm/")
        self.base_url = os.getenv("MARTLLM_API_BASE") or MARTLLM_DEFAULT_BASE_URL
        self._structured_unsupported = False
        self._catalog_structured = None
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache

        if self.use_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_model_string = self.model_string.replace("/", "_")
            CachedEngine.__init__(
                self,
                cache_path=os.path.join(root, f"cache_martllm_{cache_model_string}.db"),
            )

        # max_retries=0: a generation request is never sent twice by the SDK.
        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            max_retries=0,
            **kwargs,
        )

    def _catalog_structured_support(self):
        """True/False from the model's ``supported_parameters`` in /models, None if unknown.

        MartLLM lists ``structured_outputs`` there for models that take a
        JSON-schema ``response_format``. Only a definitive answer is cached.
        """
        if self._catalog_structured is not None:
            return self._catalog_structured
        try:
            models = list(self.client.models.list())
        except Exception:
            return None
        for model in models:
            if model.id != self.model_string:
                continue
            supported = getattr(model, "supported_parameters", None)
            if isinstance(supported, list) and supported:
                self._catalog_structured = "structured_outputs" in supported
                return self._catalog_structured
            return None
        return None
