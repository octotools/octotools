import base64
import hashlib
import json
import os

import openai
import platformdirs
from openai import OpenAI
from pydantic import ValidationError

from .atlascloud import ChatAtlasCloud
from .base import CachedEngine


MARTLLM_DEFAULT_BASE_URL = "https://api.martllm.com/v1"

class ChatMartLLM(ChatAtlasCloud):
    """MartLLM, an OpenAI-compatible API (https://martllm.com/docs?ref=agent:octotools).

    Model strings use the ``martllm/`` prefix followed by a MartLLM model id,
    e.g. ``martllm/deepseek/deepseek-v3.1``. Structured output with its
    plain-text fallback follows the other OpenAI-compatible engine
    (``ChatAtlasCloud``); ``generate`` adds a check of every reply, fresh or
    cached, before it is returned or written to the cache.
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
        """False for None, a non-string or whitespace-only text: never cached."""
        if not isinstance(text, str):
            return False
        return bool(text.strip())

    def generate(self, content, system_prompt=None, temperature=0, max_tokens=4000,
                 top_p=0.99, response_format=None, **kwargs):
        """The parent's flow, with every reply checked before it is returned or cached.

        Fresh and cached replies go through the same steps: a text reply for a
        Pydantic format that is wholly JSON matching the model comes back as that
        model (and is cached as the model), anything else as text. Nothing that
        is unusable (a refusal, a null or blank content) is ever cached, and a
        reply cut at ``max_tokens`` or stopped by the content filter raises, so
        partial text never becomes the solver's answer. No call here sends a
        second generation request.
        """
        if isinstance(content, list):
            if not self.is_multimodal:
                raise NotImplementedError(
                    "Multimodal generation is only supported when is_multimodal=True."
                )
            content = self._format_content(content)
        elif not isinstance(content, str):
            raise ValueError(f"Unsupported input type: {type(content)}")

        sys_prompt = system_prompt or self.system_prompt
        pydantic_format = self._is_pydantic_format(response_format)
        cache_key = self._cache_key(
            sys_prompt, content, temperature, max_tokens, top_p, response_format, kwargs
        )
        if self.use_cache:
            cached = self._from_cache(self._check_cache(cache_key), response_format)
            if cached is not None:
                return cached

        params = dict(
            model=self.model_string,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            **kwargs,
        )

        if pydantic_format and not self._structured_unsupported:
            result = self._try_parse(params, response_format)
            if isinstance(result, str):
                return result  # refusal or empty stop: returned, never cached
            if result is not None:
                self._store(cache_key, {"parsed": result.model_dump_json()})
                return result

        # Text path: models without JSON-schema response_format, and
        # non-Pydantic formats, which callers parse themselves.
        text, usable = self._text_reply(params)
        if not usable:
            return text  # refusal text or "": returned, never cached
        if pydantic_format:
            # Tools such as Relevant_Patch_Zoomer_Tool read attributes off the
            # answer, so a JSON reply matching the schema is the model.
            parsed = self._parse_json_text(text, response_format)
            if parsed is not None:
                self._store(cache_key, {"parsed": parsed.model_dump_json()})
                return parsed
        self._store(cache_key, {"text": text})
        return text

    def _text_reply(self, params):
        """``(text, usable)`` from one plain completion, its choice checked first.

        ``finish_reason`` ``length`` and ``content_filter`` raise the same errors
        the SDK's ``parse`` raises on the structured path. A refusal gives its
        refusal text and a null or blank content gives "", both not usable: a
        caller doing ``result.strip()`` gets a string, and neither is cached.
        """
        completion = self.client.chat.completions.create(**params)
        choice = completion.choices[0]
        if choice.finish_reason == "length":
            raise openai.LengthFinishReasonError(completion=completion)
        if choice.finish_reason == "content_filter":
            raise openai.ContentFilterFinishReasonError()
        message = choice.message
        if getattr(message, "refusal", None):
            return message.refusal, False
        text = message.content or ""
        return text, self._usable_text(text)

    def _from_cache(self, cached, response_format):
        """A cache entry handled like a fresh reply, or None when the caller should generate.

        A text entry for a Pydantic format (as an earlier revision wrote it) is
        parsed again, so a cache hit returns the same type as the first call.
        """
        if cached is None:
            return None
        if isinstance(cached, dict) and "parsed" in cached:
            if not self._is_pydantic_format(response_format):
                return None
            try:
                return response_format.model_validate_json(cached["parsed"])
            except (ValidationError, ValueError):
                return None
        text = cached["text"] if isinstance(cached, dict) else cached
        if not self._usable_text(text):
            return None
        if self._is_pydantic_format(response_format):
            parsed = self._parse_json_text(text, response_format)
            if parsed is not None:
                return parsed
        return text

    def _store(self, key, entry):
        if self.use_cache:
            self._save_cache(key, entry)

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
