import base64
import json
import os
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
        if result is not None:
            to_cache = {"parsed": result.model_dump_json()}
        else:
            # Text fallback (also used for non-Pydantic formats, which callers
            # parse themselves): plain completion without response_format.
            result = self.client.chat.completions.create(**params).choices[0].message.content
            to_cache = {"text": result}

        if self.use_cache and result is not None:
            self._save_cache(cache_key, to_cache)
        return result

    def _try_parse(self, params, response_format):
        """Structured output via ``parse``; None means use the text fallback."""
        try:
            response = self.client.beta.chat.completions.parse(
                response_format=response_format, **params
            )
        except (openai.BadRequestError, openai.UnprocessableEntityError):
            self._structured_unsupported = True
            return None
        except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError):
            return None
        return response.choices[0].message.parsed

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
