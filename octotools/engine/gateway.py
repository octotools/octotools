import hashlib
import json

import openai

from .martllm import ChatMartLLM

# As the SDK spells them: it merges headers by exact name, so another spelling is sent twice.
SDK_HEADERS = (
    "Accept",
    "Content-Type",
    "User-Agent",
    "Authorization",
    "OpenAI-Organization",
    "OpenAI-Project",
    "X-Stainless-Lang",
    "X-Stainless-Package-Version",
    "X-Stainless-OS",
    "X-Stainless-Arch",
    "X-Stainless-Runtime",
    "X-Stainless-Runtime-Version",
    "X-Stainless-Async",
)


def _one_per_name(*sources, names=SDK_HEADERS):
    """The headers of all sources with one value per name, whatever its case. Later ones win."""
    spelling = {str(name).lower(): name for name in names}
    merged = {}
    for source in sources:
        for name, value in (source or {}).items():
            merged[spelling.setdefault(str(name).lower(), name)] = value
    return merged


class ChatGateway(ChatMartLLM):
    """Share cache isolation and header handling across OpenAI-compatible gateways."""

    def _set_client(self, client, options):
        # The SDK reads OpenAI account settings from the environment even when
        # None is passed. Only explicit account settings belong on a gateway.
        self.client = client
        if options.get("organization") is None:
            self.client.organization = None
        if options.get("project") is None:
            self.client.project = None
        # A custom HTTP client may add its own credentials or routing hooks.
        self._known_client = client if options.get("http_client") is None else None

    def _check_cache(self, prompt):
        return (
            super()._check_cache(prompt) if self.client is self._known_client else None
        )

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
            sorted(
                (name.lower(), repr(value))
                for name, value in self.client.default_headers.items()
                if not isinstance(value, openai.Omit)
            ),
            self.client.qs.stringify(self.client.default_query),
        ]
        key = json.dumps(
            [client, super()._cache_key(*args, **kwargs)], sort_keys=True, default=str
        )
        return hashlib.sha256(key.encode()).hexdigest()

    def generate(self, *args, **kwargs):
        """The parent's flow; a per-call header replaces a default one whatever its case."""
        if kwargs.get("extra_headers"):
            kwargs["extra_headers"] = _one_per_name(
                kwargs["extra_headers"], names=self.client.default_headers
            )
        return super().generate(*args, **kwargs)
