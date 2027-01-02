from typing import Any

def create_llm_engine(model_string: str, use_cache: bool = False, is_multimodal: bool = True, **kwargs) -> Any:
    """
    Factory function to create appropriate LLM engine instance.
    """

    if model_string.startswith("atlascloud/"):
        from .atlascloud import ChatAtlasCloud

        return ChatAtlasCloud(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("martllm/"):
        from .martllm import ChatMartLLM

        return ChatMartLLM(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("trustedrouter/"):
        from .trustedrouter import ChatTrustedRouter

        return ChatTrustedRouter(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("infer/"):
        from .infer import ChatInfer

        return ChatInfer(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("aigrow/"):
        from .aigrow import ChatAigrow

        return ChatAigrow(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("aiapi-network/"):
        from .aiapi_network import ChatAIAPINetwork

        return ChatAIAPINetwork(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("xindu/"):
        from .xindu import ChatXindu

        return ChatXindu(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("voight/"):
        from .voight import ChatVoight

        return ChatVoight(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("hopscotch/"):
        from .hopscotch import ChatHopscotch

        return ChatHopscotch(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("bf16/"):
        from .bf16 import ChatBF16

        return ChatBF16(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("quicksilverpro/"):
        from .quicksilverpro import ChatQuickSilverPro

        return ChatQuickSilverPro(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("gmicloud/"):
        from .gmicloud import ChatGMICloud

        return ChatGMICloud(
            model_string=model_string,
            use_cache=use_cache,
            is_multimodal=is_multimodal,
            **kwargs,
        )

    if model_string.startswith("forge/"):
        from .openai import ChatOpenAI
        return ChatOpenAI(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    if "azure" in model_string:
        from .azure import ChatAzureOpenAI
        model_string = model_string.replace("azure-", "")
        return ChatAzureOpenAI(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif any(x in model_string for x in ["gpt", "o1", "o3", "o4"]):
        from .openai import ChatOpenAI
        return ChatOpenAI(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "claude" in model_string:
        from .anthropic import ChatAnthropic
        return ChatAnthropic(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif any(x in model_string for x in ["deepseek-chat", "deepseek-reasoner"]):
        from .deepseek import ChatDeepseek
        return ChatDeepseek(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "gemini" in model_string:
        from .gemini import ChatGemini
        return ChatGemini(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "grok" in model_string:
        from .xai import ChatGrok
        return ChatGrok(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "vllm" in model_string:
        from .vllm import ChatVLLM
        model_string = model_string.replace("vllm-", "")
        return ChatVLLM(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "litellm" in model_string:
        from .litellm import ChatLiteLLM
        model_string = model_string.replace("litellm-", "")
        return ChatLiteLLM(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "together" in model_string:
        from .together import ChatTogether
        model_string = model_string.replace("together-", "")
        return ChatTogether(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    elif "ollama" in model_string:
        from .ollama import ChatOllama
        model_string = model_string.replace("ollama-", "")
        return ChatOllama(model_string=model_string, use_cache=use_cache, is_multimodal=is_multimodal, **kwargs)

    else:
        raise ValueError(
            f"Engine {model_string} not supported. "
            "If you are using Azure OpenAI models, please ensure the model string has the prefix 'azure-'. "
            "For Atlas Cloud models, use 'atlascloud/'. For MartLLM models, use 'martllm/'. For TrustedRouter models, use 'trustedrouter/'. For Together models, use 'together-'. "
            "For Infer models, use 'infer/'. For AIGROW models, use 'aigrow/'. "
            "For Xindu models, use 'xindu/'. "
            "For Voight models, use 'voight/'. "
            "For AI API (aiapi.network) models, use 'aiapi-network/'. "
            "For Hopscotch models, use 'hopscotch/'. "
            "For BF16.ai models, use 'bf16/'. "
            "For QuickSilver Pro models, use 'quicksilverpro/'. "
            "For GMI Cloud models, use 'gmicloud/'. "
            "For VLLM models, use 'vllm-'. For LiteLLM models, use 'litellm-'. "
            "For Ollama models, use 'ollama-'. "
            "For other custom engines, you can edit the factory.py file and add its interface file. "
            "Your pull request will be warmly welcomed!"
        )
