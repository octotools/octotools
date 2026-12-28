import base64
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI
from PIL import Image

from octotools.engine.factory import create_llm_engine


def message(*texts):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {"type": "output_text", "text": text, "annotations": []} for text in texts
        ],
    }


class OpenAIResponsesTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.output = [message("Paris")]
        self.status = "completed"

        def respond(request):
            self.requests.append(request)
            return httpx.Response(
                200,
                json={
                    "id": "resp_1",
                    "object": "response",
                    "status": self.status,
                    "output": self.output,
                },
            )

        root = self.enterContext(tempfile.TemporaryDirectory())
        with (
            patch("platformdirs.user_cache_dir", return_value=root),
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True),
            patch(
                "octotools.engine.openai.OpenAI",
                return_value=OpenAI(
                    api_key="test-key",
                    http_client=httpx.Client(transport=httpx.MockTransport(respond)),
                ),
            ),
        ):
            self.engine = create_llm_engine("o1-pro", use_cache=True)
        self.addCleanup(self.engine.cache.close)
        self.addCleanup(self.engine.client.close)

    def test_text_does_not_require_a_leading_reasoning_item(self):
        self.assertEqual(self.engine.generate("Capital of France?"), "Paris")
        (request,) = self.requests
        self.assertEqual(request.url.path, "/v1/responses")
        self.assertEqual(json.loads(request.content)["input"], "Capital of France?")

    def test_reads_all_text_parts_after_reasoning(self):
        self.output = [
            {"id": "rs_1", "type": "reasoning", "summary": []},
            message("Par", "is"),
        ]
        self.assertEqual(self.engine.generate("Capital of France?"), "Paris")

    def test_image_is_sent_as_an_image_in_the_original_position(self):
        self.output.insert(0, {"id": "rs_1", "type": "reasoning", "summary": []})
        png = io.BytesIO()
        Image.new("RGB", (1, 1)).save(png, "PNG")
        data = png.getvalue()
        self.assertEqual(self.engine.generate(["Where?", data, "City only."]), "Paris")
        (request,) = self.requests
        self.assertEqual(
            json.loads(request.content)["input"],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Where?"},
                        {
                            "type": "input_image",
                            "detail": "auto",
                            "image_url": "data:image/png;base64,"
                            + base64.b64encode(data).decode(),
                        },
                        {"type": "input_text", "text": "City only."},
                    ],
                }
            ],
        )

    def test_incomplete_answer_is_not_returned_or_cached(self):
        self.status = "incomplete"
        self.output = [message("Par")]
        result = self.engine.generate("Capital?")
        self.assertEqual(list(self.engine.cache.iterkeys()), [])
        self.assertIn("incomplete", result["message"])
        self.assertEqual(len(self.requests), 1)

    def test_completed_response_with_unfinished_message_is_not_cached(self):
        self.output = [message("P"), dict(message("ar"), status="incomplete")]
        result = self.engine.generate("Capital?")
        self.assertIn("incomplete", result["message"])
        self.assertEqual(list(self.engine.cache.iterkeys()), [])
        self.output = [message("Paris")]
        for _ in range(2):
            self.assertEqual(self.engine.generate("Capital?"), "Paris")
        self.assertEqual(len(self.requests), 2)

    def test_refusal_and_empty_messages_are_not_cached(self):
        refusal = message()
        refusal["content"] = [{"type": "refusal", "refusal": "Cannot answer."}]
        for output, expected in ((refusal, "Cannot answer."), (message(""), "")):
            with self.subTest(expected=expected):
                self.output = [output]
                result = self.engine.generate(["Capital?"])
                self.assertEqual(list(self.engine.cache.iterkeys()), [])
                self.assertEqual(result, expected)
        self.output = [message("Paris")]
        for _ in range(2):
            self.assertEqual(self.engine.generate(["Capital?"]), "Paris")
        self.assertEqual(len(self.requests), 3)
