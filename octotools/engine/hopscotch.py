import base64
import json
import os
from typing import List, Union

import openai
import platformdirs
from openai import OpenAI

from .base import CachedEngine, EngineLM


HOPSCOTCH_DEFAULT_BASE_URL = "https://api.hopscotchlabs.ai/v1"


class ChatHopscotch(EngineLM, CachedEngine):
    """Hopscotch, an OpenAI-compatible LLM router.

    Model strings use the ``hopscotch/`` prefix followed by a pinned
    ``provider/model`` id, e.g. ``hopscotch/z-ai/glm-5.3``.
    """

    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("HOPSCOTCH_API_KEY")
        if api_key is None:
            raise ValueError(
                "Please set the HOPSCOTCH_API_KEY environment variable to use "
                "Hopscotch models."
            )

        self.model_string = model_string.removeprefix("hopscotch/")
        self.base_url = os.getenv("HOPSCOTCH_API_BASE") or HOPSCOTCH_DEFAULT_BASE_URL
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache

        if self.use_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_model_string = self.model_string.replace("/", "_")
            super().__init__(
                cache_path=os.path.join(root, f"cache_hopscotch_{cache_model_string}.db")
            )

        self.client = OpenAI(api_key=api_key, base_url=self.base_url, **kwargs)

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
        """Plain chat completion, with the reply checked before it is returned or cached.

        ``response_format`` is not forwarded: the planner and executor parse
        the text reply when they get a string back, and structured output
        support differs between the models Hopscotch routes to.

        A reply cut at ``max_tokens`` (``finish_reason="length"``) or stopped by
        the content filter raises the SDK's ``LengthFinishReasonError`` or
        ``ContentFilterFinishReasonError``, so partial text never becomes an
        answer. A refusal returns its refusal text and a null or blank content
        returns "", so callers always get a string. Only a completed, nonempty
        reply is cached, and a cached entry that is not usable is ignored. Each
        call sends at most one generation request.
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
        cache_key = json.dumps(
            {
                "base_url": self.base_url,
                "model": self.model_string,
                "system": sys_prompt,
                "content": content,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "extra": kwargs,
            },
            sort_keys=True,
            default=str,
        )
        if self.use_cache:
            cached = self._check_cache(cache_key)
            if self._usable_text(cached):
                return cached

        completion = self.client.chat.completions.create(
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
        if not completion.choices:
            raise ValueError(f"Hopscotch returned no choices for {self.model_string}.")
        choice = completion.choices[0]
        if choice.finish_reason == "length":
            raise openai.LengthFinishReasonError(completion=completion)
        if choice.finish_reason == "content_filter":
            raise openai.ContentFilterFinishReasonError()

        message = choice.message
        refusal = getattr(message, "refusal", None)
        if refusal:
            return refusal  # returned so callers get text, never cached
        result = message.content or ""
        if self.use_cache and self._usable_text(result):
            self._save_cache(cache_key, result)
        return result

    @staticmethod
    def _usable_text(text) -> bool:
        """False for None, a non-string or whitespace-only text."""
        return isinstance(text, str) and bool(text.strip())

    @staticmethod
    def _sniff_image_mime(data: bytes):
        """The media type from the magic bytes, or None when unrecognised."""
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
    def _as_jpeg(data: bytes):
        """Convert an unrecognised image to JPEG with Pillow when it is importable."""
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
    def _format_content(content: List[Union[str, bytes]]) -> List[dict]:
        """Text parts as text, images labelled with their real media type.

        PNG, JPEG, WebP and GIF bytes keep their bytes and get their own type.
        Anything else is converted to JPEG when Pillow is available.
        """
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                mime = ChatHopscotch._sniff_image_mime(item)
                if mime is None:
                    mime, item = ChatHopscotch._as_jpeg(item)
                encoded = base64.b64encode(item).decode("utf-8")
                formatted_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{encoded}"},
                    }
                )
            elif isinstance(item, str):
                formatted_content.append({"type": "text", "text": item})
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
