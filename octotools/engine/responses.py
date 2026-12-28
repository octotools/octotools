"""Shared request and reply handling for the OpenAI Responses API."""


def responses_input(content):
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part["type"] == "text":
            parts.append({"type": "input_text", "text": part["text"]})
        else:
            parts.append(
                {
                    "type": "input_image",
                    "detail": "auto",
                    "image_url": part["image_url"]["url"],
                }
            )
    return [{"role": "user", "content": parts}]


def read_response_text(result):
    """Return the text and whether it is a complete, cacheable answer."""
    if result.status != "completed":
        raise ValueError(f"Response was {result.status}.")
    for item in result.output:
        if item.type == "message":
            if item.status != "completed":
                raise ValueError(f"Response message was {item.status}.")
            for part in item.content:
                if part.type == "refusal":
                    return part.refusal, False
    text = result.output_text
    return (text, True) if text.strip() else ("", False)
