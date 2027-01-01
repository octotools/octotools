import base64
import json
import os
import re
from typing import List, Union

import openai
import platformdirs
from openai import OpenAI
from pydantic import BaseModel

from .base import CachedEngine, EngineLM


ATLASCLOUD_DEFAULT_BASE_URL = "https://api.atlascloud.ai/v1"


class ChatAtlasCloud(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("ATLASCLOUD_API_KEY")
        if api_key is None:
            raise ValueError(
                "Please set the ATLASCLOUD_API_KEY environment variable to use "
                "Atlas Cloud models."
            )

        self.model_string = model_string.removeprefix("atlascloud/")
        self.base_url = os.getenv("ATLASCLOUD_API_BASE") or ATLASCLOUD_DEFAULT_BASE_URL
        # Flipped to True the first time the endpoint rejects a JSON-schema
        # response_format for this model; later calls go straight to plain text.
        self._structured_unsupported = False
        # structured_outputs flag from the /models catalog; only definitive
        # answers (True/False) are stored, unknown stays None and is re-checked.
        self._catalog_structured = None
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache

        if self.use_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_model_string = self.model_string.replace("/", "_")
            super().__init__(
                cache_path=os.path.join(
                    root, f"cache_atlascloud_{cache_model_string}.db"
                )
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            max_retries=0,
            **kwargs,
        )

    @staticmethod
    def _is_pydantic_format(response_format) -> bool:
        return isinstance(response_format, type) and issubclass(response_format, BaseModel)

    def _cache_key(self, sys_prompt, content, temperature, max_tokens, top_p,
                   response_format, extra):
        """Every input that can change the answer must be part of the key."""
        if response_format is None:
            schema = None
        elif self._is_pydantic_format(response_format):
            schema = response_format.model_json_schema()
        else:
            schema = response_format
        return json.dumps(
            {
                # Older cache entries may contain unfinished replies with no finish reason.
                "cache_version": 2,
                "base_url": self.base_url,
                "model": self.model_string,
                "system": sys_prompt,
                "content": content,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "response_format": schema,
                "extra": extra,
            },
            sort_keys=True,
            default=str,
        )

    def generate(
        self,
        content: Union[str, List[Union[str, bytes]]],
        system_prompt=None,
        temperature=0,
        max_tokens=4000,
        top_p=0.99,
        response_format=None,
        **kwargs,
    ):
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
            cached = self._check_cache(cache_key)
            if cached is not None:
                if pydantic_format and isinstance(cached, dict) and "parsed" in cached:
                    return response_format.model_validate_json(cached["parsed"])
                return cached["text"] if isinstance(cached, dict) else cached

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

        result = None
        if pydantic_format and not self._structured_unsupported:
            result = self._try_parse(params, response_format)
        if isinstance(result, str):
            return result  # refusal: surface it as-is, do not generate again or cache
        if result is not None:
            to_cache = {"parsed": result.model_dump_json()}
        else:
            # Text fallback (also used for non-Pydantic formats, which callers
            # parse themselves): plain completion without response_format.
            completion = self.client.chat.completions.create(**params)
            result = self._completed_message(completion).content
            to_cache = {"text": result}

        if self.use_cache and result is not None:
            self._save_cache(cache_key, to_cache)
        return result

    @staticmethod
    def _completed_message(completion):
        """Only a normal stop can supply a final text or structured answer."""
        if not completion.choices:
            raise ValueError("Chat completion returned no choices.")
        choice = completion.choices[0]
        reason = getattr(choice, "finish_reason", None)
        if reason == "length":
            raise openai.LengthFinishReasonError(completion=completion)
        if reason == "content_filter":
            raise openai.ContentFilterFinishReasonError()
        if reason != "stop":
            raise ValueError(f"Incomplete chat completion (finish_reason={reason!r}).")
        return choice.message

    def _try_parse(self, params, response_format):
        """Structured output via ``parse``.

        Returns the parsed model, the refusal text, or None when the endpoint
        explicitly rejected ``response_format`` (the caller then uses the text
        path). Any other error -- an invalid ``max_tokens``, an invalid schema,
        a length or content-filter stop -- is raised unchanged so it is not
        hidden behind a second generation request.
        """
        try:
            response = self.client.beta.chat.completions.parse(
                response_format=response_format, **params
            )
        except (openai.BadRequestError, openai.UnprocessableEntityError) as err:
            if not self._rejects_response_format(err, params):
                raise
            self._structured_unsupported = True
            return None
        message = self._completed_message(response)
        if message.refusal:
            return message.refusal
        if message.parsed is None:
            # A successful stop with empty/null content: surface it instead of
            # paying for a second generation through the text path.
            return message.content or ""
        return message.parsed

    _FORMAT_WORDS = ("response_format", "json_schema", "structured output")

    def _rejects_response_format(self, err, params) -> bool:
        """True only if this 400/422 is the endpoint refusing response_format."""
        detail = " ".join(
            str(part)
            for part in (getattr(err, "param", None), getattr(err, "message", None), err.body)
            if part
        ).lower()
        code = str(getattr(err, "code", None) or "").lower()
        param = str(getattr(err, "param", None) or "").lower()

        # The schema itself is invalid: the caller has to fix it, and other
        # (valid) schemas must keep using structured output.
        if code == "invalid_json_schema" or "invalid_json_schema" in detail or "invalid schema" in detail:
            return False
        # The error names some other request parameter (e.g. max_tokens).
        if param and not param.startswith("response_format"):
            return False
        # An explicit complaint about another request parameter wins over the
        # format keywords: "max_tokens must be at least 16 for structured
        # output" is a bad max_tokens, not a rejected response_format.
        other_params = [name for name in params if name not in ("model", "response_format")]
        if any(re.search(r"\b%s\b" % re.escape(name.lower()), detail) for name in other_params):
            return False
        if any(word in detail for word in self._FORMAT_WORDS):
            return True
        # Generic error that names no parameter. Atlas Cloud answers both an
        # unsupported response_format and an invalid parameter with the same
        # "invalid request params" body, so ask the model catalog whether this
        # model supports structured output. Unknown means "do not fall back".
        return self._catalog_structured_support() is False

    def _catalog_structured_support(self):
        """``structured_outputs`` flag from /models: True, False or None (unknown).

        Only a definitive answer is cached; a failed /models request, a model
        missing from the catalog, or an entry without capability metadata is
        unknown and is looked up again on the next generic error.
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
            for output in getattr(model, "output_modalities", None) or []:
                if not isinstance(output, dict) or output.get("type", "text") != "text":
                    continue
                supported = output.get("supported_parameters")
                if isinstance(supported, dict) and supported:
                    self._catalog_structured = "structured_outputs" in supported
                    return self._catalog_structured
            return None
        return None

    @staticmethod
    def _format_content(content: List[Union[str, bytes]]) -> List[dict]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                encoded = base64.b64encode(item).decode("utf-8")
                formatted_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    }
                )
            elif isinstance(item, str):
                formatted_content.append({"type": "text", "text": item})
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
