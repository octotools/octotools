import os

import platformdirs
from openai import BadRequestError, OpenAI, UnprocessableEntityError

from .base import CachedEngine
from .gateway import ChatGateway, _one_per_name
from .responses import read_response_text, responses_input

XINDU_DEFAULT_BASE_URL = "https://xindu.xyz/v1"
RESPONSES_MODEL = "gpt-6.3-astra"


class ChatXindu(ChatGateway):
    """Route an explicit xindu/<model> through the account's Xindu endpoint."""

    def __init__(
        self,
        model_string: str,
        system_prompt: str = ChatGateway.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        api_key = os.getenv("XINDU_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Please set XINDU_API_KEY to use Xindu models.")

        self.model_string = model_string.removeprefix("xindu/")
        self.base_url = os.getenv("XINDU_API_BASE") or XINDU_DEFAULT_BASE_URL
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.use_cache = use_cache
        self._structured_unsupported = False
        if use_cache:
            root = platformdirs.user_cache_dir("octotools")
            name = self.model_string.replace("/", "_")
            CachedEngine.__init__(self, os.path.join(root, f"cache_xindu_{name}.db"))

        client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            max_retries=0,
            default_headers=_one_per_name(kwargs.pop("default_headers", None)),
            **kwargs,
        )
        self._set_client(client, kwargs)

    def _catalog_structured_support(self):
        # The model list identifies accessible models, not their schema support.
        return None

    @staticmethod
    def _responses_params(messages, max_tokens, **params):
        return {
            "input": responses_input(messages[1]["content"]),
            "instructions": messages[0]["content"],
            "max_output_tokens": max_tokens,
            **params,
        }

    def _try_parse(self, params, response_format):
        if self.model_string != RESPONSES_MODEL:
            return super()._try_parse(params, response_format)
        try:
            result = self.client.responses.parse(
                text_format=response_format, **self._responses_params(**params)
            )
        except (BadRequestError, UnprocessableEntityError) as err:
            if not self._rejects_text_format(err):
                raise
            # The parent retries without a schema and validates a JSON reply.
            self._structured_unsupported = True
            return None
        text, usable = read_response_text(result)
        if not usable or result.output_parsed is None:
            return text
        return result.output_parsed

    @staticmethod
    def _rejects_text_format(err):
        if err.param not in (None, "text.format") or err.code == "invalid_json_schema":
            return False
        if err.param == "text.format" and err.code == "unsupported_parameter":
            return True
        detail = err.message.lower().replace("'", "").replace('"', "")
        return any(
            phrase in detail
            for phrase in (
                "unsupported parameter: text.format",
                "does not support text.format",
                "text.format is not supported",
                "text.format unsupported",
            )
        )

    def _text_reply(self, params):
        if self.model_string != RESPONSES_MODEL:
            return super()._text_reply(params)
        result = self.client.responses.create(**self._responses_params(**params))
        return read_response_text(result)
