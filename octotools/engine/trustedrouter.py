import hashlib
import json
import os

import openai
import platformdirs
from openai import OpenAI

from .base import CachedEngine
from .martllm import ChatMartLLM


TRUSTEDROUTER_DEFAULT_BASE_URL = "https://api.trustedrouter.com/v1"


# As the SDK spells them: it merges headers by exact name, so another spelling is sent twice.
SDK_HEADERS = (
    "Accept", "Content-Type", "User-Agent", "Authorization", "OpenAI-Organization", "OpenAI-Project",
    "X-Stainless-Lang", "X-Stainless-Package-Version", "X-Stainless-OS", "X-Stainless-Arch",
    "X-Stainless-Runtime", "X-Stainless-Runtime-Version", "X-Stainless-Async",
)


def _one_per_name(*sources, names=SDK_HEADERS):
    """The headers of all sources with one value per name, whatever its case. Later ones win."""
    spelling = {str(name).lower(): name for name in names}
    merged = {}
    for source in sources:
        for name, value in (source or {}).items():
            merged[spelling.setdefault(str(name).lower(), name)] = value
    return merged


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

        default_headers = _one_per_name({"X-Title": "OctoTools"}, kwargs.pop("default_headers", None))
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
        # A caller's own httpx client can add credentials, cookies or hooks that
        # cannot be read from here, and so can a client put in later: no caching then.
        self._known_client = self.client if kwargs.get("http_client") is None else None

    def _check_cache(self, prompt):
        return super()._check_cache(prompt) if self.client is self._known_client else None

    def _save_cache(self, prompt, response):
        if self.client is self._known_client:
            super()._save_cache(prompt, response)

    def _cache_key(self, *args, **kwargs):
        """The parent's inputs plus who asks and what steers the routing, as one SHA-256.

        The default headers hold the API key, organization and project as they are
        now. Only the digest reaches the disk, so no key, header or query does.
        """
        client = [
            str(self.client.base_url),
            sorted((name.lower(), repr(value)) for name, value in self.client.default_headers.items()
                   if not isinstance(value, openai.Omit)),
            self.client.qs.stringify(self.client.default_query),
        ]
        key = json.dumps([client, super()._cache_key(*args, **kwargs)], sort_keys=True, default=str)
        return hashlib.sha256(key.encode()).hexdigest()

    def generate(self, *args, **kwargs):
        """The parent's flow; a per-call header replaces a default one whatever its case."""
        if kwargs.get("extra_headers"):
            kwargs["extra_headers"] = _one_per_name(
                kwargs["extra_headers"], names=self.client.default_headers
            )
        return super().generate(*args, **kwargs)
