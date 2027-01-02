import os

import platformdirs
from openai import OpenAI

from .base import CachedEngine
from .gateway import ChatGateway, _one_per_name

BF16_DEFAULT_BASE_URL = "https://api.bf16.ai/v1"


class ChatBF16(ChatGateway):
    """BF16.ai, an OpenAI-compatible chat completions API (https://bf16.ai/docs).

    Model strings use the ``bf16/`` prefix followed by a BF16.ai model id,
    e.g. ``bf16/deepseek/deepseek-v4.1-flash-uncensored``,
    ``bf16/zai-org/glm-5.4-uncensored``, or ``bf16/auto``. Request building,
    reply checks, structured output with its plain-text fallback, image media
    types, and cache isolation are inherited from ``ChatGateway`` and
    ``ChatMartLLM``; BF16.ai's ``/models`` catalog lists ``structured_outputs``
    in ``supported_parameters``.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatGateway.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("BF16_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "Please set the BF16_API_KEY environment variable to use "
                "BF16.ai models (see https://bf16.ai/docs/api-keys)."
            )

        model_id = model_string.removeprefix("bf16/").strip()
        if not model_id or model_id.startswith("/") or model_id.endswith("/"):
            raise ValueError(
                "Please provide a BF16.ai model id after the 'bf16/' prefix, "
                "e.g. 'bf16/deepseek/deepseek-v4.1-flash-uncensored' or 'bf16/auto'."
            )
        # BF16.ai model ids are vendor/name, and its auto-routing aliases use
        # the vendor "bf16": "bf16/auto" and "bf16/auto:coding" are full ids.
        self.model_string = model_id if "/" in model_id else f"bf16/{model_id}"
        self.base_url = (
            os.getenv("BF16_API_BASE") or ""
        ).strip() or BF16_DEFAULT_BASE_URL
        self._structured_unsupported = False
        self._catalog_structured = None
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache

        if self.use_cache:
            root = platformdirs.user_cache_dir("octotools")
            # ":" appears in routing aliases like bf16/auto:coding and is not
            # allowed in Windows file names.
            cache_model_string = self.model_string.replace("/", "_").replace(":", "_")
            CachedEngine.__init__(
                self,
                cache_path=os.path.join(root, f"cache_bf16_{cache_model_string}.db"),
            )

        default_headers = _one_per_name(
            {"X-Title": "OctoTools"}, kwargs.pop("default_headers", None)
        )
        # Enforce max_retries=0 so a generation request is never sent twice by the SDK.
        kwargs["max_retries"] = 0
        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers=default_headers,
            **kwargs,
        )
        self._set_client(client, kwargs)
