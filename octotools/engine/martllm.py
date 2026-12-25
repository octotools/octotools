import base64
import hashlib
import json
import os

import platformdirs
from openai import OpenAI
from pydantic import ValidationError

from .atlascloud import ChatAtlasCloud
from .base import CachedEngine


MARTLLM_DEFAULT_BASE_URL = "https://api.martllm.com/v1"

# Sentinel: the cache was asked and had no usable answer.
_MISS = object()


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
        # An explicit None must behave like an omitted argument, because the SDK
        # reads None as "not configured" and inherits the variable again.
        if kwargs.get("organization") is None:
            self.client.organization = None
        if kwargs.get("project") is None:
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

    @staticmethod
    def _format_content(content):
        """Same as the parent, but an image keeps its real media type.

        The parent labels every byte string ``image/jpeg``, so a PNG or WebP
        reached the model under the wrong type. The media type is sniffed from
        the magic bytes; an unrecognised image is converted to JPEG with Pillow
        when it is importable, and otherwise still sent labelled JPEG with a
        note rather than silently mislabelled.
        """
        formatted = []
        for item in content:
            if isinstance(item, bytes):
                mime = ChatMartLLM._sniff_image_mime(item)
                if mime is None:
                    mime, item = ChatMartLLM._as_jpeg(item)
                encoded = base64.b64encode(item).decode("utf-8")
                formatted.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
                )
            elif isinstance(item, str):
                formatted.append({"type": "text", "text": item})
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted

    @staticmethod
    def _sniff_image_mime(data):
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        if data.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"
        return None

    @staticmethod
    def _as_jpeg(data):
        try:
            import io

            from PIL import Image
        except ImportError:
            return "image/jpeg", data
        with Image.open(io.BytesIO(data)) as image:
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG")
        return "image/jpeg", buffer.getvalue()

    @staticmethod
    def _usable_text(text):
        """False for text that is not worth returning or caching.

        Truncated, filtered and whitespace-only replies reach here as ""; a
        refusal may be None. They must not be cached and must not be handed back
        as the solver's answer, but the generation is already paid for, so no
        second request is made.
        """
        if not isinstance(text, str):
            return False
        return bool(text.strip())

    def generate(self, content, system_prompt=None, temperature=0, max_tokens=4000,
                 top_p=0.99, response_format=None, **kwargs):
        cached = self._cached_or_none(content, system_prompt, temperature,
                                      max_tokens, top_p, response_format, kwargs)
        if cached is not _MISS:
            return cached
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
        if self._usable_text(result) or not isinstance(result, str):
            return result
        # Nothing usable came back as text: a caller doing ``result.strip()``
        # would fail on None, so hand it an empty string. A parsed model never
        # reaches here because it is not a str.
        return result if result is not None else ""

    def _cached_or_none(self, content, system_prompt, temperature, max_tokens,
                        top_p, response_format, kwargs):
        """The cache lookup from the parent, run here to skip unusable hits.

        Doing it outside ``super().generate`` is what lets a cached blank or
        truncated reply be dropped instead of returned. Returns ``_MISS`` when
        the caller should generate.
        """
        if not self.use_cache:
            return _MISS
        prepared = content
        if isinstance(content, list):
            prepared = self._format_content(content)
        sys_prompt = system_prompt or self.system_prompt
        key = self._cache_key(sys_prompt, prepared, temperature, max_tokens,
                              top_p, response_format, kwargs)
        cached = self._check_cache(key)
        if cached is None:
            return _MISS
        if self._is_pydantic_format(response_format) and isinstance(cached, dict) and "parsed" in cached:
            try:
                return response_format.model_validate_json(cached["parsed"])
            except (ValidationError, ValueError):
                return _MISS
        text = cached["text"] if isinstance(cached, dict) else cached
        if self._usable_text(text):
            return text
        return _MISS

    def _save_cache(self, prompt, response):
        """Skip the write for a reply that is not worth keeping.

        ``{"text": None}`` for a refusal with null content is what gave the
        executor a ``TypeError`` on the second run of the same prompt.
        """
        if isinstance(response, dict) and "text" in response and not self._usable_text(response["text"]):
            return
        super()._save_cache(prompt, response)

    @staticmethod
    def _parse_json_text(text, response_format):
        """The Pydantic model from a wholly JSON answer or fence, else None.

        A complete reply that happens to contain JSON inside prose is prose, not
        a structured answer: parsing the first brace pair out of it made the
        solver read a quoted earlier verdict and stop a step early. So only a
        reply that *is* JSON counts, bare or in one fence -- and when prose
        follows the closing brace, the reply is prose again.
        """
        body = text.strip()
        if body.startswith("```"):
            head, sep, rest = body.partition("\n")
            if not sep or "```" not in rest:
                return None
            inner = rest.split("```", 1)[0]
            if rest.split("```", 1)[1].strip():
                return None  # prose after the fence: the reply is prose
            body = inner.strip()
        if not body or not (body.startswith("{") and body.endswith("}")):
            return None
        try:
            return response_format.model_validate_json(body)
        except (ValidationError, ValueError, json.JSONDecodeError):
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
