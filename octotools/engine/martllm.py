import hashlib
import json
import os

import platformdirs
from openai import OpenAI
from pydantic import ValidationError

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
        # The OpenAI SDK fills organization/project from OPENAI_ORG_ID and
        # OPENAI_PROJECT_ID when they are not passed, and then sends them as
        # OpenAI-Organization / OpenAI-Project headers. Those belong to an
        # OpenAI account, not to MartLLM: keep them only when passed explicitly.
        if "organization" not in kwargs:
            self.client.organization = None
        if "project" not in kwargs:
            self.client.project = None

    def _cache_key(self, sys_prompt, content, temperature, max_tokens, top_p,
                   response_format, extra):
        """Same key as the parent, but header values never reach the disk cache.

        ``extra_headers`` can carry credentials, so each value is replaced by
        its SHA-256: different headers still give different keys, and no
        header value is stored in plain text.
        """
        headers = extra.get("extra_headers")
        if headers:
            extra = dict(extra, extra_headers={
                str(name).lower(): hashlib.sha256(str(value).encode()).hexdigest()
                for name, value in headers.items()
            })
        return super()._cache_key(sys_prompt, content, temperature, max_tokens,
                                  top_p, response_format, extra)

    def generate(self, content, system_prompt=None, temperature=0, max_tokens=4000,
                 top_p=0.99, response_format=None, **kwargs):
        result = super().generate(content, system_prompt=system_prompt,
                                  temperature=temperature, max_tokens=max_tokens,
                                  top_p=top_p, response_format=response_format, **kwargs)
        # A model without JSON-schema response_format answers on the plain-text
        # path. When that text is JSON matching the requested Pydantic model,
        # hand the caller the model it asked for (tools such as
        # Relevant_Patch_Zoomer_Tool read attributes off it). Any other text
        # (prose, a refusal) is returned unchanged, as callers that parse text
        # themselves (the planner) expect.
        if isinstance(result, str) and self._is_pydantic_format(response_format):
            parsed = self._parse_json_text(result, response_format)
            if parsed is not None:
                return parsed
        return result

    @staticmethod
    def _parse_json_text(text, response_format):
        """The Pydantic model from a JSON answer (bare or in a ``` fence), else None."""
        body = text.strip()
        if body.startswith("```"):
            body = body.split("\n", 1)[1] if "\n" in body else ""
            body = body.rsplit("```", 1)[0]
        candidates = [body.strip()]
        start, end = body.find("{"), body.rfind("}")
        if 0 <= start < end:
            candidates.append(body[start:end + 1])
        for candidate in candidates:
            try:
                return response_format.model_validate_json(candidate)
            except (ValidationError, ValueError, json.JSONDecodeError):
                continue
        return None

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
