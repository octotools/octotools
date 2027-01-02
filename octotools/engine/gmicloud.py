import os

import platformdirs
from openai import OpenAI

from .base import CachedEngine
from .gateway import ChatGateway, _one_per_name
from .hopscotch import ChatHopscotch

GMICLOUD_DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"


class ChatGMICloud(ChatHopscotch):
    """GMI Cloud's OpenAI-compatible chat completions API.

    Model strings use the ``gmicloud/`` prefix followed by a GMI Cloud model id,
    e.g. ``gmicloud/deepseek-ai/DeepSeek-V4-Flash``. Replies are handled as in
    ``ChatHopscotch``: ``response_format`` is not sent, and a tool's Pydantic
    format is described in the prompt and validated locally.
    See https://docs.gmicloud.ai/inference-engine/api-reference/llm-api-reference
    """

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatGateway.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("GMI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Please set GMI_API_KEY to use GMI Cloud models.")

        self.model_string = model_string.removeprefix("gmicloud/").strip()
        if not all(self.model_string.split("/")):
            raise ValueError(
                "Please give a GMI Cloud model id after 'gmicloud/', "
                "e.g. 'gmicloud/deepseek-ai/DeepSeek-V4-Flash'."
            )
        self.base_url = (
            os.getenv("GMI_API_BASE", "").strip() or GMICLOUD_DEFAULT_BASE_URL
        )
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache
        self._structured_unsupported = False
        if use_cache:
            root = platformdirs.user_cache_dir("octotools")
            name = self.model_string.replace("/", "_").replace(":", "_")
            CachedEngine.__init__(self, os.path.join(root, f"cache_gmicloud_{name}.db"))

        # A generation request is never sent twice by the SDK.
        kwargs["max_retries"] = 0
        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers=_one_per_name(kwargs.pop("default_headers", None)),
            **kwargs,
        )
        self._set_client(client, kwargs)
