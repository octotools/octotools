import os

import platformdirs
from openai import OpenAI

from .base import CachedEngine
from .trustedrouter import ChatTrustedRouter, _one_per_name


INFER_DEFAULT_BASE_URL = "https://infer.flow7.org/v1"


class ChatInfer(ChatTrustedRouter):
    """Infer, an OpenAI-compatible API (https://infer.flow7.org/docs).

    Model strings are Infer model ids, which already start with ``infer/``:
    ``infer/<model>:<route>``, e.g. ``infer/grok-4.7:low-cost``. The route is
    ``low-cost``, ``balanced``, ``stable`` or ``official``. The id is sent as
    written. Request building, reply checks, structured output with its
    plain-text fallback and the cache rules are those of ``ChatTrustedRouter``;
    only the key, endpoint and cache file name differ, and no title header is
    added.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatTrustedRouter.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        # A blank or whitespace-only key is refused here rather than failing
        # later as a connection error on the first request.
        api_key = (os.getenv("INFER_API_KEY") or "").strip()
        if not api_key:
            raise ValueError(
                "Please set the INFER_API_KEY environment variable to use "
                "Infer models."
            )

        self.model_string = model_string
        self.base_url = os.getenv("INFER_API_BASE") or INFER_DEFAULT_BASE_URL
        self._structured_unsupported = False
        self._catalog_structured = None
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache

        if self.use_cache:
            root = platformdirs.user_cache_dir("octotools")
            # ":" separates the route and is not allowed in Windows file names.
            cache_model_string = self.model_string.replace("/", "_").replace(":", "_")
            CachedEngine.__init__(
                self,
                cache_path=os.path.join(root, f"cache_infer_{cache_model_string}.db"),
            )

        default_headers = _one_per_name(kwargs.pop("default_headers", None))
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
        # As in ChatTrustedRouter: no caching with a caller's own httpx client.
        self._known_client = self.client if kwargs.get("http_client") is None else None
