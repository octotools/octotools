import os

import platformdirs
from openai import OpenAI

from .base import CachedEngine
from .martllm import ChatMartLLM


TRUSTEDROUTER_DEFAULT_BASE_URL = "https://api.trustedrouter.com/v1"


class ChatTrustedRouter(ChatMartLLM):
    """TrustedRouter, an OpenAI-compatible API (https://trustedrouter.com/docs?utm_source=octotools).

    Model strings use the ``trustedrouter/`` prefix followed by a TrustedRouter
    model id, e.g. ``trustedrouter/deepseek/deepseek-v4-flash``. Request
    building, reply checks, structured output with its plain-text fallback and
    the cache rules are those of ``ChatMartLLM``; TrustedRouter's ``/models``
    also lists ``structured_outputs`` in ``supported_parameters``.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatMartLLM.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("TRUSTEDROUTER_API_KEY")
        if api_key is None:
            raise ValueError(
                "Please set the TRUSTEDROUTER_API_KEY environment variable to use "
                "TrustedRouter models."
            )

        model_id = model_string.removeprefix("trustedrouter/")
        # Every TrustedRouter id is vendor/name, and its own routing models use
        # the vendor "trustedrouter": "trustedrouter/auto" is already a full id.
        self.model_string = model_id if "/" in model_id else f"trustedrouter/{model_id}"
        self.base_url = os.getenv("TRUSTEDROUTER_API_BASE") or TRUSTEDROUTER_DEFAULT_BASE_URL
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
                cache_path=os.path.join(root, f"cache_trustedrouter_{cache_model_string}.db"),
            )

        default_headers = {"X-Title": "OctoTools", **(kwargs.pop("default_headers", None) or {})}
        # max_retries=0: a generation request is never sent twice by the SDK.
        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            max_retries=0,
            default_headers=default_headers,
            **kwargs,
        )
        # As in ChatMartLLM: OPENAI_ORG_ID and OPENAI_PROJECT_ID belong to an
        # OpenAI account, so they are sent only when passed explicitly.
        if kwargs.get("organization") is None:
            self.client.organization = None
        if kwargs.get("project") is None:
            self.client.project = None
