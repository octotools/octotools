import base64
import json
import os
from typing import List, Union

import platformdirs
from openai import OpenAI
from pydantic import BaseModel

from octotools.models import formatters

from .base import CachedEngine
from .gateway import ChatGateway, _one_per_name


AIGROW_BASE_URL = "https://aigrow.gg/v1"


class ChatAigrow(ChatGateway):
    """AIGROW, an OpenAI-compatible gateway.

    Model strings use the ``aigrow/`` prefix, e.g. ``aigrow/claude-haiku-5.5``.
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatGateway.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("AIGROW_API_KEY")
        if not api_key:
            raise ValueError(
                "Please set the AIGROW_API_KEY environment variable to use AIGROW models."
            )

        self.model_string = model_string.removeprefix("aigrow/")
        self.base_url = AIGROW_BASE_URL
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache

        if self.use_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_model_string = self.model_string.replace("/", "_")
            CachedEngine.__init__(
                self,
                cache_path=os.path.join(root, f"cache_aigrow_{cache_model_string}.db")
            )

        # No SDK retries: a generation request is sent once.
        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            max_retries=0,
            default_headers=_one_per_name(kwargs.pop("default_headers", None)),
            **kwargs,
        )
        self._set_client(client, kwargs)

    def generate(
        self,
        content: Union[str, List[Union[str, bytes]]],
        system_prompt=None,
        temperature=None,
        max_tokens=4000,
        top_p=None,
        response_format=None,
        **kwargs,
    ):
        """Plain chat completion that returns a complete reply.

        ``temperature`` and ``top_p`` are sent only when the caller sets them:
        some models behind the endpoint refuse them. ``response_format`` is not
        forwarded, because not every model supports it there. A Pydantic format
        is asked for in the prompt instead, and the reply is validated here and
        returned as that model. The planner and the executor parse text, so
        their formats return the text.
        """
        typed = self._needs_typed_reply(response_format)
        if isinstance(content, list):
            if not self.is_multimodal:
                raise NotImplementedError(
                    "Multimodal generation is only supported when is_multimodal=True."
                )
            content = self._format_content(content)
        elif not isinstance(content, str):
            raise ValueError(f"Unsupported input type: {type(content)}")
        if typed:
            content = self._ask_for_json(content, response_format)

        sys_prompt = system_prompt or self.system_prompt
        if kwargs.get("extra_headers"):
            kwargs["extra_headers"] = _one_per_name(
                kwargs["extra_headers"], names=self.client.default_headers
            )
        if self.use_cache:
            cache_key = self._cache_key(
                sys_prompt, content, temperature, max_tokens, top_p, response_format, kwargs
            )
            cached = self._check_cache(cache_key)
            if cached is not None:
                return self._validated(cached, response_format) if typed else cached

        params = {
            "model": self.model_string,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_tokens,
            **kwargs,
        }
        if temperature is not None:
            params["temperature"] = temperature
        if top_p is not None:
            params["top_p"] = top_p

        response = self.client.chat.completions.create(**params)
        text = self._complete_text(response)
        result = self._validated(text, response_format) if typed else text
        if self.use_cache:
            self._save_cache(cache_key, text)
        return result

    @staticmethod
    def _needs_typed_reply(response_format) -> bool:
        return (
            isinstance(response_format, type)
            and issubclass(response_format, BaseModel)
            and response_format.__module__ != formatters.__name__
        )

    @staticmethod
    def _ask_for_json(content, response_format):
        instruction = (
            "Reply with only a JSON object that matches this JSON schema:\n"
            + json.dumps(response_format.model_json_schema())
        )
        if isinstance(content, str):
            return f"{content}\n\n{instruction}"
        return [*content, {"type": "text", "text": instruction}]

    def _validated(self, text, response_format):
        parsed = self._parse_json_text(text, response_format)
        if parsed is None:
            raise RuntimeError(
                f"The reply of {self.model_string} is not a valid {response_format.__name__}."
            )
        return parsed

    def _complete_text(self, response) -> str:
        """Text of a finished reply. Anything else raises, so a partial answer
        is neither used as a final one nor cached."""
        if not response.choices:
            raise RuntimeError(f"AIGROW returned no choices for {self.model_string}.")
        choice = response.choices[0]
        # The SDK leaves out a required field that the reply lacks.
        message = getattr(choice, "message", None)
        finish_reason = getattr(choice, "finish_reason", None)
        if message is None:
            raise RuntimeError(
                f"AIGROW returned a choice without a message for {self.model_string}."
            )
        if message.refusal:
            raise RuntimeError(
                f"{self.model_string} refused the request: {message.refusal}"
            )
        if finish_reason == "length":
            raise RuntimeError(
                f"The reply of {self.model_string} was cut at the token limit. Raise max_tokens."
            )
        if finish_reason != "stop":
            raise RuntimeError(
                f"The reply of {self.model_string} is incomplete "
                f"(finish_reason: {finish_reason})."
            )
        if not (message.content or "").strip():
            raise RuntimeError(f"{self.model_string} returned an empty reply.")
        return message.content

    @staticmethod
    def _image_media_type(data: bytes) -> str:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        raise ValueError("Unsupported image format. Use PNG, JPEG, GIF or WebP.")

    @classmethod
    def _format_content(cls, content: List[Union[str, bytes]]) -> List[dict]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                encoded = base64.b64encode(item).decode("utf-8")
                url = f"data:{cls._image_media_type(item)};base64,{encoded}"
                formatted_content.append({"type": "image_url", "image_url": {"url": url}})
            elif isinstance(item, str):
                formatted_content.append({"type": "text", "text": item})
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
