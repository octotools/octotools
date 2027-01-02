
<a name="readme-top"></a>

<div align="center">
<img src="https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/octotools.svg" alt="OctoTools Logo" width="100">
</div>

# OctoTools: An Agentic Framework with Extensible Tools for Complex Reasoning


<!--- BADGES: START --->
[![GitHub license](https://img.shields.io/badge/License-MIT-green.svg?logo=github)](https://lbesson.mit-license.org/)
[![Arxiv](https://img.shields.io/badge/arXiv-2502.11271-B31B1B.svg?logo=arxiv)](https://arxiv.org/abs/2502.11271)
[![Huggingface Demo](https://img.shields.io/badge/Huggingface-Demo-FFD21E.svg?logo=huggingface)](https://huggingface.co/spaces/OctoTools/octotools)
[![PyPI](https://img.shields.io/badge/octotoolkit-0.3.7-2176BC?logo=python)](https://pypi.org/project/octotoolkit/)
[![YouTube](https://img.shields.io/badge/YouTube-Tutorial-FF0000?logo=youtube)](https://www.youtube.com/watch?v=4828sGfx7dk)
[![Website](https://img.shields.io/badge/Website-OctoTools-D41544?logo=octopusdeploy)](https://octotools.github.io/)
[![Tool Cards](https://img.shields.io/badge/Tool_Cards-OctoTools-2176BC?logo=octopusdeploy)](https://octotools.github.io/#tool-cards)
[![Visualization](https://img.shields.io/badge/Visualization-OctoTools-D41544?logo=octopusdeploy)](https://octotools.github.io/#visualization)
[![Coverage](https://img.shields.io/badge/Coverage-OctoTools-2176BC.svg?logo=x)](https://x.com/lupantech/status/1892260474320015861)
[![Slack](https://img.shields.io/badge/Slack-OctoTools-D41544.svg?logo=slack)](https://join.slack.com/t/octotools/shared_invite/zt-36giqfe7o-Ai8CuDOUsGN3EiLMyKzCrw)
<!-- [![Discord](https://img.shields.io/badge/Discord-OctoTools-D41544?logo=discord)](https://discord.gg/kgUXdZHgNG) -->
<!--- BADGES: END --->


## Updates


### News
- **2026-04-06**: Excited to have our paper on OctoTools accepted at [ACL 2026](https://2026.aclweb.org/)! See you in San Diego!
- **2025-07-22**: 📄 Added support for Ollama LLM. Now you can use any Ollama-supported models. Thanks [@yeahdongcn](https://github.com/yeahdongcn) for your contribution!
- **2025-07-03**: 📄 Added support for LiteLLM LLM. Now you can use any LiteLLM-supported models. Thanks [@axion66](https://github.com/axion66) for your contribution!
- **2025-06-25**: 📄 Added backend support for Azure OpenAI. Thanks [@sufiyan-ahmed](https://github.com/sufiyan-ahmed) for your contribution!
- **2025-05-21**: 📄 Added support for vLLM LLM. Now you can use any vLLM-supported models and your local checkpoint models. Check out the [example notebook](https://github.com/octotools/octotools/blob/main/examples/notebooks/baseball_query_local_model_qwen.ipynb) for more details.
- **2025-05-19**: 📄 A great re-implementation of the OctoTools framework is available [here](https://github.com/themtok/autogen-octotools)! Thank you [Maciek Tokarski](https://github.com/themtok) for your contribution!
- **2025-05-03**: 🏆 Excited to announce that OctoTools won the Best Paper Award at the [NAACL 2025 - KnowledgeNLP Workshop](https://knowledge-nlp.github.io/naacl2025/index.html)! Check out our oral presentation slides [here](https://lupantech.github.io/docs/KnowledgeNLP_2025.05.03.pdf).
- **2025-05-01**: 📚 A comprehensive tutorial on OctoTools is now available [here](https://github.com/octotools/octotools/tree/main/tutorials). Special thanks to [@fikird](https://github.com/fikird) for creating this detailed guide!
- **2025-04-19**: 📦 Released Python package on PyPI at [pypi.org/project/octotoolkit](https://pypi.org/project/octotoolkit)! Check out the [installation guide](https://github.com/octotools/octotools?tab=readme-ov-file#installation) for more details.
- **2025-04-17**: 🚀 Support for a broader range of LLM engines is available now! See the full list of supported LLM engines [here](https://github.com/octotools/octotools?tab=readme-ov-file#supported-llm-engines).
- **2025-03-08**: 📺 Thrilled to have OctoTools featured in a tutorial by [Discover AI](https://www.youtube.com/@code4AI) at YouTube! Watch the engaging video [here](https://www.youtube.com/watch?v=4828sGfx7dk).
- **2025-02-16**: 📄 Our paper is now available as a preprint on ArXiv! Read it [here](https://arxiv.org/abs/2502.11271)!


### TODO

Stay tuned, we're working on the following:

- [X] Add support for Anthropic LLM
- [X] Add support for Together AI LLM
- [X] Add support for DeepSeek LLM
- [X] Add support for Gemini LLM
- [X] Add support for Grok LLM
- [X] Release Python package on PyPI
- [X] Add support for vLLM LLM
- [X] Add support for Azure OpenAI
- [X] Add support for LiteLLM (to support API models)
- [X] Add support for Ollama (to support local models)
<!-- - [ ] Add support for [MCP tools](https://modelcontextprotocol.io/docs/concepts/tools) -->

**TBD**: We're excited to collaborate with the community to expand OctoTools to more tools, domains, and beyond! Join our [Slack](https://join.slack.com/t/octotools/shared_invite/zt-36giqfe7o-Ai8CuDOUsGN3EiLMyKzCrw) or reach out to [Pan Lu](https://lupantech.github.io/) to get started!

## Get Started

### Step-by-step Tutorial
Here is a detailed explanation and tutorial on octotools [here](https://github.com/octotools/octotools/tree/main/tutorials).

### YouTube Tutorial

Excited to have a tutorial video for OctoTools covered by [Discover AI](https://www.youtube.com/@code4AI) at YouTube!

<div align="center">
  <a href="https://www.youtube.com/watch?v=4828sGfx7dk">
    <img src="https://img.youtube.com/vi/4828sGfx7dk/maxresdefault.jpg" alt="OctoTools Tutorial" width="100%">
  </a>
</div>


### Introduction

We introduce **OctoTools**, a training-free, user-friendly, and easily extensible open-source agentic framework designed to tackle complex reasoning across diverse domains. **OctoTools** introduces standardized **tool cards** to encapsulate tool functionality, a **planner** for both high-level and low-level planning, and an **executor** to carry out tool usage.

**Tool cards** define tool-usage metadata and encapsulate heterogeneous tools, enabling training-free integration of new tools without additional training or framework refinement. (2) The **planner** governs both high-level and low-level planning to address the global objective and refine actions step by step. (3) The **executor** instantiates tool calls by generating executable commands and save structured results in the context. The final answer is summarized from the full trajectory in the context. Furthermore, the *task-specific toolset optimization algorithm* learns a beneficial subset of tools for downstream tasks.

![framework_overall](https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/models/framework_overall.png)
![framework_example](https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/models/framework_example.png)

We validate **OctoTools**' generality across 16 diverse tasks (including MathVista, MMLU-Pro, MedQA, and GAIA-Text), achieving substantial average accuracy gains of 9.3% over GPT-4o. Furthermore, **OctoTools** also outperforms AutoGen, GPT-Functions and LangChain by up to 10.6% when given the same set of tools.

<p align="center">
    <img src="https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/result/main_scores_bar_chart.png" width="50%">
    <!-- Text. -->
</p>


### Supported LLM Engines

We support a broad range of LLM engines, including GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro, and more.

| Model Family | Engines (Multi-modal) | Engines (Text-Only) | Official Model List |
|--------------|-------------------|--------------------| -------------------- |
| OpenAI | `gpt-4-turbo`, `gpt-4o`, `gpt-4o-mini`,  `gpt-4.1`,  `gpt-4.1-mini`, `gpt-4.1-nano`, `o1`, `o3`, `o1-pro`, `o4-mini` | `gpt-3.5-turbo`, `gpt-4`, `o1-mini`, `o3-mini` | [OpenAI Models](https://platform.openai.com/docs/models) |
| Azure OpenAI | `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano`, `o1`, `o3`, `o1-pro`, `o4-mini` | `gpt-3.5-turbo`, `gpt-4`, `o1-mini`, `o3-mini` | [Azure OpenAI Models](https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#models) |
| Anthropic | `claude-3-haiku-20240307`, `claude-3-sonnet-20240229`, `claude-3-opus-20240229`, `claude-3-5-sonnet-20240620`, `claude-3-5-sonnet-20241022`, `claude-3-5-haiku-20241022`, `claude-3-7-sonnet-20250219` | | [Anthropic Models](https://docs.anthropic.com/en/docs/about-claude/models/all-models) |
| TogetherAI | Most multi-modal models, including `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `Qwen/QwQ-32B`, `Qwen/Qwen2-VL-72B-Instruct` | Most text-only models, including `meta-llama/Llama-3-70b-chat-hf`, `Qwen/Qwen2-72B-Instruct` | [TogetherAI Models](https://api.together.ai/models) |
| DeepSeek |  | `deepseek-chat`, `deepseek-reasoner` | [DeepSeek Models](https://api-docs.deepseek.com/quick_start/pricing) |
| Gemini | `gemini-1.5-pro`, `gemini-1.5-flash-8b`, `gemini-1.5-flash`, `gemini-2.0-flash-lite`, `gemini-2.0-flash`, `gemini-2.5-pro-preview-03-25` |  |  [Gemini Models](https://ai.google.dev/gemini-api/docs/models) |
| Grok | `grok-2-vision-1212`, `grok-2-vision`, `grok-2-vision-latest` | `grok-3-mini-fast-beta`, `grok-3-mini-fast`, `grok-3-mini-fast-latest`, `grok-3-mini-beta`, `grok-3-mini`, `grok-3-mini-latest`, `grok-3-fast-beta`, `grok-3-fast`, `grok-3-fast-latest`, `grok-3-beta`, `grok-3`, `grok-3-latest` | [Grok Models](https://docs.x.ai/docs/models#models-and-pricing) |
| vLLM | Various vLLM-supported models, for example, `Qwen2.5-VL-3B-Instruct` and `Qwen2.5-VL-72B-Instruct`. You can also use local checkpoint models for customization and local inference. ([Example-1](https://github.com/octotools/octotools/blob/main/examples/notebooks/baseball_query_local_model_qwen.ipynb), [Example-2](https://github.com/octotools/octotools/blob/main/examples/notebooks/baseball_query_parallel_inference.ipynb))| Various vLLM-supported models, for example, `Qwen2.5-1.5B-Instruct`. You can also use local checkpoint models for customization and local inference. | [vLLM Models](https://docs.vllm.ai/en/latest/models/supported_models.html) |
| LiteLLM | Any model supported by LiteLLM, including models from OpenAI, Anthropic, Google, Mistral, Cohere, and more. | Any model supported by LiteLLM, including models from OpenAI, Anthropic, Gemini, Mistral, Cohere, and more. | [LiteLLM Models](https://docs.litellm.ai/docs/providers) |
| Forge | Any Forge-supported models via `forge/Provider/model-name` (e.g., `forge/OpenAI/gpt-4o-mini`). | Same as multi-modal column. | [Forge Models](https://forge.tensorblock.co) |
| Atlas Cloud | Any Atlas Cloud LLM via `atlascloud/provider/model-name` (e.g., `atlascloud/google/gemini-3.5-flash`). | Same as multi-modal column. | [Atlas Cloud Models](https://api.atlascloud.ai/api/v1/models) |
| MartLLM | Any MartLLM chat model via `martllm/provider/model-name` (e.g., `martllm/deepseek/deepseek-v3.1`). | Any MartLLM model that takes images (e.g., `martllm/google/gemini-3.7-flash`). | [MartLLM Models](https://martllm.com/models?ref=agent:octotools) |
| TrustedRouter | Any TrustedRouter chat model that takes images, via `trustedrouter/provider/model-name` (e.g., `trustedrouter/google/gemini-3.8-flash`). | Any TrustedRouter chat model (e.g., `trustedrouter/deepseek/deepseek-v4-flash`). | [TrustedRouter Models](https://trustedrouter.com/models?utm_source=octotools) |
| Infer | Infer routes that take images via `infer/<model>:<route>`: check that the route's `runtime.vision` is `true` in the [public catalog](https://infer.flow7.org/api/public/catalog) (e.g., `infer/grok-4.7:official`). | Any Infer chat model via `infer/<model>:<route>`, where the route is `low-cost`, `balanced`, `stable` or `official` (e.g., `infer/grok-4.7:low-cost`). | [Infer Models](https://infer.flow7.org/models) |
| AIGROW | Any AIGROW LLM via `aigrow/model-name` (e.g., `aigrow/claude-haiku-5.5`). | Same as multi-modal column. | [AIGROW Models](https://aigrow.gg/v1/models) |
| Xindu | Use an image-capable model with the `xindu/` prefix. | `xindu/gpt-6.3-astra`, `xindu/claude-opus-5-6` | [Get an API key](https://xindu.xyz) |
| Voight | Any Voight model that takes images, via `voight/provider/model-name` (e.g., `voight/qwen/qwen4-35b-a3b`). | Any Voight chat model (e.g., `voight/qwen/qwen3.8-27b`). | [Voight Models](https://voight.xyz/models) |
| AI API (aiapi.network) | Any AI API model that takes images, via `aiapi-network/model-name` (e.g., `aiapi-network/glm-5.3-flash`). | Any AI API chat model (e.g., `aiapi-network/deepseek-v4.1-flash`). | [AI API Models](https://aiapi.network/models) |
| Hopscotch | Any Hopscotch model that takes images, via `hopscotch/provider/model`. | Any Hopscotch chat model (e.g., `hopscotch/z-ai/glm-5.3`). | [Hopscotch Docs](https://docs.hopscotchlabs.ai/integrations/overview) |
| BF16.ai | Any vision-capable BF16.ai chat model via `bf16/provider/model-name` (e.g., `bf16/deepseek/deepseek-v4.1-flash-uncensored`, `bf16/zai-org/glm-5.4-uncensored`, or `bf16/auto`). | Any BF16.ai chat model, including text-only models (e.g., `bf16/zai-org/glm-5.3-uncensored`). | [BF16.ai Models](https://bf16.ai/models) |
| QuickSilver Pro | A QuickSilver Pro model that takes images and supports JSON Schema, via `quicksilverpro/model-name` (e.g., `quicksilverpro/qwen4-max`). Not Claude, see the note below. | A QuickSilver Pro chat model that supports JSON Schema (e.g., `quicksilverpro/glm-5.4`). Not Claude. | [QuickSilver Pro Models](https://quicksilverpro.io/models/) |
| GMI Cloud | A GMI Cloud model that takes images, via `gmicloud/<model-id>` (e.g., `gmicloud/Qwen/Qwen3.8-27B`). | A GMI Cloud chat model (e.g., `gmicloud/deepseek-ai/DeepSeek-V4-Flash`). | [GMI Cloud Models](https://docs.gmicloud.ai/model-quickstarts/text/overview) |
| Ollama | Any model supported by Ollama, such as `DeepSeek-R1`, `Qwen 3`, `Llama 3.3`, `Gemma 3`, and other models. | Any model supported by Ollama, such as `Qwen 2.5‑VL`. | [Ollama Models](https://ollama.ai/library) |


> Note: If you are using TogetherAI models, please ensure have the prefix 'together-' in the model string, for example, `together-meta-llama/Llama-4-Scout-17B-16E-Instruct`. For VLLM models, use the prefix 'vllm-', for example, `vllm-meta-llama/Llama-4-Scout-17B-16E-Instruct`. For LiteLLM, use the prefix 'litellm-', for example, `litellm-gpt-4o` or `litellm-claude-3-sonnet-20240229`. For Ollama, use the prefix 'ollama-', for example, `ollama-qwen3:latest`. For Forge, use the prefix 'forge/', for example, `forge/OpenAI/gpt-4o-mini`, and set `FORGE_API_KEY` (optional `FORGE_API_BASE`). For Atlas Cloud, use the prefix `atlascloud/`, for example, `atlascloud/google/gemini-3.5-flash`, and set `ATLASCLOUD_API_KEY` (optional `ATLASCLOUD_API_BASE`). For MartLLM, use the prefix `martllm/`, for example, `martllm/deepseek/deepseek-v3.1`, and set `MARTLLM_API_KEY` (optional `MARTLLM_API_BASE`). For TrustedRouter, use the prefix `trustedrouter/`, for example, `trustedrouter/deepseek/deepseek-v4-flash`, and set `TRUSTEDROUTER_API_KEY` (optional `TRUSTEDROUTER_API_BASE`). For AIGROW, use the prefix `aigrow/`, for example, `aigrow/claude-haiku-5.5`, and set `AIGROW_API_KEY`. For other custom engines, you can edit the [factory.py](https://github.com/OctoTools/OctoTools/blob/main/octotools/engine/factory.py) file and add its interface file to add support for your engine. Your pull request will be warmly welcomed!

> For Infer, use its model ids as written, for example `infer/grok-4.7:low-cost`, and set `INFER_API_KEY` (optional `INFER_API_BASE`).

> For Xindu, set `XINDU_API_KEY` and pass `xindu/<model-id>` as the engine name. To see the models available to your key, call `GET https://xindu.xyz/v1/models` with Bearer authentication. The engine uses the Responses API for `gpt-6.3-astra` and Chat Completions for other IDs.
>
> For Voight, set `VOIGHT_API_KEY` (optional `VOIGHT_API_BASE`) and use the prefix `voight/`, for example, `voight/qwen/qwen3.8-27b`. The model list is public at `https://gateway.voight.xyz/v1/models`.
>
> For AI API (aiapi.network), set `AI_API_KEY` (optional `AIAPI_NETWORK_API_BASE`) and use the prefix `aiapi-network/`, for example, `aiapi-network/deepseek-v4.1-flash`. Create a key at https://aiapi.network/keys.
>
> For Hopscotch, set `HOPSCOTCH_API_KEY` (optional `HOPSCOTCH_API_BASE`) and use `hopscotch/<provider>/<model>`. Create a key at https://platform.hopscotchlabs.ai/keys.
>
> For BF16.ai, set `BF16_API_KEY` (optional `BF16_API_BASE`) and use the prefix `bf16/`, for example, `bf16/deepseek/deepseek-v4.1-flash-uncensored` or `bf16/auto`. The public model list is at `https://api.bf16.ai/v1/models`, and API key setup is documented at https://bf16.ai/docs/api-keys.
>
> For QuickSilver Pro, a paid API, set `QUICKSILVERPRO_API_KEY` (optional `QUICKSILVERPRO_API_BASE`) and use the prefix `quicksilverpro/`, for example, `quicksilverpro/glm-5.4`. Create a key at https://quicksilverpro.io/dashboard/. The Solver needs JSON Schema output. The [model docs](https://quicksilverpro.io/docs/models/) state strict JSON Schema for `qwen4-max`, `glm-5.4`, `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra`. Claude models do not enforce a schema there, so the Solver does not support them through this engine: a structured call raises an error before any request is sent.
>
> For GMI Cloud, set `GMI_API_KEY` (optional `GMI_API_BASE`) and use the prefix `gmicloud/`, for example, `gmicloud/deepseek-ai/DeepSeek-V4-Flash`. Create a key at https://console.gmicloud.ai/user-setting/api-keys. The engine does not send `response_format`: a tool's Pydantic format is described in the prompt and the reply is validated locally, so a reply that does not match raises an error.

## Installation

Currently, there are two ways to install OctoTools. For most use cases, [standard installation](https://github.com/octotools/octotools?tab=readme-ov-file#1-standard-installation) would suffice. However, to replicate the [benchmarks](https://github.com/octotools/octotools/tree/main/tasks) mentioned in the original paper and to make your own edits to the code, you would need to several bash scripts from Github. An [editable installation](https://github.com/octotools/octotools?tab=readme-ov-file#2-editable-installation) is recommended.

### 1. Standard Installation

Create a conda environment and install the dependencies:

```sh
conda create -n octotools python=3.11
conda activate octotools
# Alternatively, you can use: `source activate octotools` if the above command does not work
pip install octotoolkit
```

Make `.env` file, and set `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_CX`, etc. For example:

```sh
# The content of the .env file

# Used for LLM-powered modules and tools
OPENAI_API_KEY=<your-api-key-here> # If you want to use OpenAI LLM
FORGE_API_KEY=<your-api-key-here> # If you want to use Forge LLM (OpenAI-compatible)
FORGE_API_BASE=https://api.forge.tensorblock.co/v1 # Optional custom Forge base URL
ATLASCLOUD_API_KEY=<your-api-key-here> # If you want to use Atlas Cloud LLMs
ATLASCLOUD_API_BASE=https://api.atlascloud.ai/v1 # Optional custom Atlas Cloud base URL
MARTLLM_API_KEY=<your-api-key-here> # If you want to use MartLLM LLMs
MARTLLM_API_BASE=https://api.martllm.com/v1 # Optional custom MartLLM base URL
TRUSTEDROUTER_API_KEY=<your-api-key-here> # If you want to use TrustedRouter LLMs
TRUSTEDROUTER_API_BASE=https://api.trustedrouter.com/v1 # Optional custom TrustedRouter base URL
INFER_API_KEY=<your-api-key-here> # If you want to use Infer LLMs
INFER_API_BASE=https://infer.flow7.org/v1 # Optional custom Infer base URL
AIGROW_API_KEY=<your-api-key-here> # If you want to use AIGROW LLMs
XINDU_API_KEY=<your-api-key-here> # If you want to use Xindu models
XINDU_API_BASE=https://xindu.xyz/v1 # Optional custom Xindu base URL
VOIGHT_API_KEY=<your-api-key-here> # If you want to use Voight models
VOIGHT_API_BASE=https://gateway.voight.xyz/v1 # Optional custom Voight base URL
AI_API_KEY=<your-api-key-here> # If you want to use AI API (aiapi.network) models
AIAPI_NETWORK_API_BASE=https://api.aiapi.network/v1 # Optional custom AI API (aiapi.network) base URL
HOPSCOTCH_API_KEY=<your-api-key-here> # If you want to use Hopscotch LLMs
HOPSCOTCH_API_BASE=https://api.hopscotchlabs.ai/v1 # Optional custom Hopscotch base URL
BF16_API_KEY=<your-api-key-here> # If you want to use BF16.ai LLMs
BF16_API_BASE=https://api.bf16.ai/v1 # Optional custom BF16.ai base URL
QUICKSILVERPRO_API_KEY=<your-api-key-here> # If you want to use QuickSilver Pro LLMs
QUICKSILVERPRO_API_BASE=https://api.quicksilverpro.io/v1 # Optional custom QuickSilver Pro base URL
GMI_API_KEY=<your-api-key-here> # If you want to use GMI Cloud LLMs
GMI_API_BASE=https://api.gmi-serving.com/v1 # Optional custom GMI Cloud base URL
ANTHROPIC_API_KEY=<your-api-key-here> # If you want to use Anthropic LLM
TOGETHER_API_KEY=<your-api-key-here> # If you want to use TogetherAI LLM
DEEPSEEK_API_KEY=<your-api-key-here> # If you want to use DeepSeek LLM
GOOGLE_API_KEY=<your-api-key-here> # If you want to use Gemini LLM
XAI_API_KEY=<your-api-key-here> # If you want to use Grok LLM

# Used for the Google Search tool
GOOGLE_API_KEY=<your-api-key-here>
GOOGLE_CX=<your-cx-here>

# Used for the Advanced Object Detector tool (Optional)
DINO_KEY=<your-dino-key-here>
```

Obtain a Google API Key and Google CX according to the [Google Custom Search API](https://developers.google.com/custom-search/v1/overview) documentation and [Programmable Search Engine Page](https://programmablesearchengine.google.com/controlpanel/all). More details are available in the [Google Search Tool](https://github.com/octotools/octotools/tree/main/octotools/tools/google_search/doc/readme.md) documentation.


### 2. Editable Installation

Start with a fresh new environment:
```sh
conda create -n octotools python=3.11
conda activate octotools
```

Clone the [github repo](https://github.com/octotools/octotools):
```sh
git clone https://github.com/octotools/octotools.git
```

In the root directory (the directory that contains ``pyproject.toml``), run the following command:
```sh
pip install -e .
```

(Optional) Install `parallel` for running benchmark experiments in parallel:

```sh
sudo apt-get update
sudo apt-get install parallel
```

### Optional vLLM server

vLLM is not installed with OctoTools. To use a local vLLM model, run the server in a separate environment on the same machine. vLLM 0.32.0 requires Python 3.11 through 3.14 and a newer OpenAI package than OctoTools currently pins. Follow the [vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/) for your hardware.

In a separate terminal, create the server environment and start a model:

```sh
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install "vllm==0.32.0"
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --host 127.0.0.1 --port 8888
```

Wait for the server to finish starting. In your OctoTools environment (or notebook kernel), connect without launching another server:

```python
from octotools.solver import construct_solver

solver = construct_solver(
    llm_engine_name="vllm-Qwen/Qwen2.5-VL-3B-Instruct",
    start_vllm_server=False,
)
```

The client uses `http://localhost:8888/v1`. The model name after `vllm-` must match the server's model identifier. For a local checkpoint, use `--served-model-name` to give it a stable name and use that same name in `llm_engine_name`.

Both `python -m octotools.solver` and `python tasks/solve.py` accept `--no-start-vllm-server`. For example:

```sh
python -m octotools.solver --llm_engine_name vllm-Qwen/Qwen2.5-VL-3B-Instruct --no-start-vllm-server
```

`start_vllm_server=True` remains the default for existing environments that can launch vLLM themselves. `vllm_config_path` only applies to that automatic startup. With an independently started server, pass the configuration to `vllm serve --config ...` instead.

Removing the default dependency does not uninstall or update an existing vLLM server. Existing users should migrate to a separate server running vLLM 0.32.0 or a later version containing the fix for [GHSA-h3rc-j82p-2c3h](https://github.com/vllm-project/vllm/security/advisories/GHSA-h3rc-j82p-2c3h).

## Quick Start

In a brand new folder, paste the following code to set the API keys:
```py
# Remember to put your API keys in .env
import dotenv
dotenv.load_dotenv()

# Or, you can set the API keys directly
import os
os.environ["OPENAI_API_KEY"] = "your_api_key"
```

Then, paste the following code to test the default solver:
```py
# Import the solver
from octotools.solver import construct_solver

# Set the LLM engine name
llm_engine_name = "gpt-4o"

# Construct the solver
solver = construct_solver(llm_engine_name=llm_engine_name)

# Solve the user query
output = solver.solve("What is the capital of France?")
print(output["direct_output"])

# Similarly, you could pass in a photo
output = solver.solve("What is the name of this item in French?", image_path="<PATH_TO_IMG>")
print(output["direct_output"])
```

You should be able to see the output at the end, along with all the intermediate content.

More detailed jupyter notebook examples are available in the [examples/notebooks](https://github.com/octotools/octotools/tree/main/examples/notebooks) folder.

## Test Tools in the Toolbox (Need Test Scripts from Github)

**Python execution is optional and is not sandboxed.** The
`Python_Code_Generator_Tool` is excluded from `enabled_tools=["all"]`. To use it,
name it explicitly along with any other desired tools:

```python
solver = construct_solver(
    enabled_tools=["Generalist_Solution_Generator_Tool", "Python_Code_Generator_Tool"]
)
```

This tool runs model-generated code with the permissions of the OctoTools process.
It can import modules, access files, and use the network. Explicit selection is
not isolation; use an appropriately isolated environment without sensitive files
or credentials. Directly instantiating the tool or running its demo also executes
unsandboxed code. Its timeout is not a security boundary, and the Windows timer
does not reliably stop executing code.

Using `Python_Code_Generator_Tool` as an example, test the availability of the tool by running the following:

```sh
cd octotools/tools/python_code_generator
python tool.py
```

Expected output:

```
Execution Result: {'printed_output': 'The sum of all the numbers in the list is: 15', 'variables': {'numbers': [1, 2, 3, 4, 5], 'total_sum': 15}}
```

You can also test all tools available in the toolbox by running the following:

```sh
cd octotools/tools
source test_all_tools.sh
```

Expected testing log:

```
Testing advanced_object_detector...
✅ advanced_object_detector passed

Testing arxiv_paper_searcher...
✅ arxiv_paper_searcher passed

...

Testing wikipedia_knowledge_searcher...
✅ wikipedia_knowledge_searcher passed

Done testing all tools
Failed: 0
```

## Run Inference on Benchmarks (Need Bash Scripts from Github)

Using [CLEVR-Math](https://huggingface.co/datasets/dali-does/clevr-math) as an example, run inference on a benchmark by:

```sh
cd octotools/tasks

# Run inference from clevr-math using GPT-4 only
source clevr-math/run_gpt4o.sh

# Run inference from clevr-math using the base tool
source clevr-math/run_octotool_base.sh

# Run inference from clevr-math using Octotools with an optimized toolset
source clevr-math/run_octotools.sh
```

More benchmarks are available in the [tasks](https://octotools.github.io/#tasks).


## Experiments


### Main results

To demonstrate the generality of our **OctoTools** framework, we conduct comprehensive evaluations on 16 diverse benchmarks spanning two modalities, five domains, and four reasoning types. These benchmarks encompass a wide range of complex reasoning tasks, including visual understanding, numerical calculation, knowledge retrieval, and multi-step reasoning.


<p align="center">
    <img src="https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/result/result_table_1.png" width="100%">
    <!-- Text. -->
</p>


More results are available in the [paper](https://arxiv.org/pdf/2502.11271) or at the [project page](https://octotools.github.io/).


### In-depth analysis

We provide a set of in-depth analyses to help you understand the framework. For instance, we visualize the tool usage of **OctoTools** and its baselines  from 16 tasks. It turns out that **OctoTools** takes advantage of different external tools to address task-specific challenges. Explore more findings at our [paper](https://arxiv.org/pdf/2502.11271) or the [project page](https://octotools.github.io/#analysis).

<a align="center">
    <img src="https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/result/tool_usage_ours_baselines.png" width="100%">
    <!-- Text. -->
</a>

### Example visualizations

We provide a set of example visualizations to help you understand the framework. Explore them at the [project page](https://octotools.github.io/#visualization).

<p align="center">
    <a href="https://octotools.github.io/#visualization">
        <img src="https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/result/example_visualization.png" width="80%">
    </a>
</p>


## Customize OctoTools

The design of each tool card is modular relative to the **OctoTools** framework, enabling users to integrate diverse tools without modifying the underlying framework or agent logic. New tool cards can be added, replaced, or updated with minimal effort, making **OctoTools** robust and extensible as tasks grow in complexity.

<p align="center">
    <a href="https://octotools.github.io/#tool_cards">
        <img src="https://raw.githubusercontent.com/octotools/octotools/refs/heads/main/assets/models/tool_cards.png" width="100%">
    </a>
</p>

To customize **OctoTools** for your own tasks:

1. **Add a new tool card**: Implement your tool following the structure in [existing tools](https://github.com/octotools/OctoTools/tree/main/octotools/tools).

   For free web search and page fetching without an API key, see the optional
   [Parallel Search Tool](octotools/tools/parallel_search/README.md).
   To search and read pages across several keyless backends with automatic fallback, see the optional
   [WebRouter Search Tool](octotools/tools/webrouter_search/README.md).

2. **Replace or update existing tools**: You can replace or update tools in the toolbox. For example, we provide the [`Object_Detector_Tool`](https://github.com/octotools/OctoTools/blob/main/octotools/tools/object_detector/tool.py) to detect objects in images using an open-source model. We also provide an alternative tool called the [`Advanced_Object_Detector_Tool`](https://github.com/OctoTools/OctoTools/blob/main/octotools/tools/advanced_object_detector/tool.py) to detect objects in images using API calls.

3. **Enable tools for your tasks**: Set `enabled_tools` in [tasks/solve.py](https://github.com/octotools/OctoTools/blob/main/tasks/solve.py). `["all"]` loads tools that allow default loading. Tools such as `Python_Code_Generator_Tool` must be named explicitly. To choose a custom set, list its tool names; `["all", "Python_Code_Generator_Tool"]` does not mean all tools plus Python.

### Executor command format

`ToolCommand.command` remains a string, but now contains a JSON list of argument
objects for the selected tool. For example:

```json
[{"query": "AI agents", "num_results": 5}]
```

Each object becomes one `tool.execute(**arguments)` call. Use `[{}]` for a call
without arguments. The executor validates the entire batch before calling the
tool, including parameter names and required arguments. Commands are limited to
65,536 characters, 16 calls, and a nesting depth of 16 (the outer list is depth 0).
Duplicate keys and non-finite numbers are rejected.

The executor accepts only tools in its `available_tools` list. The solver supplies
this list automatically; callers constructing `Executor` directly must pass it.
An executor without that list cannot dispatch tools.

Existing Python command strings, including commands in old logs, cannot be replayed
directly. Convert their arguments to JSON. Arbitrary Python preprocessing is no
longer supported by the dispatcher. Tool cards may retain Python API examples,
but the model must translate those examples into JSON arguments. Tool `execute()`
interfaces and the memory/log field names are unchanged.

This removes generated-code execution from tool dispatch, not from the optional
Python tool. It does not sandbox tool implementations or restrict their legitimate
file and network operations. Tools remain responsible for validating values and
resource access.


## Resources

### Inspiration

This project draws inspiration from several remarkable projects:

- 📕 [Chameleon](https://github.com/lupantech/chameleon-llm) – Chameleon is an early attempt that augments LLMs with tools, which is a major source of inspiration. A journey of a thousand miles begins with a single step.
- 📘 [TextGrad](https://github.com/mert-y/textgrad) – We admire and appreciate TextGrad for its innovative and elegant framework design.
- 📗 [AutoGen](https://github.com/microsoft/autogen) – A trending project that excels in building agentic systems.
- 📙 [LangChain](https://github.com/langchain-ai/langchain) – A powerful framework for constructing agentic systems, known for its rich functionalities.


### Citation
```bibtex
@proceedings{lu2026octotools,
    title={OctoTools: An Agentic Framework with Extensible Tools for Complex Reasoning},
    author={Lu, Pan and Chen, Bowen and Liu, Sheng and Thapa, Rahul and Boen, Joseph and Zou, James},
    booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
    year={2026}
}
```

### Our Codebase Contributors
<table>
	<tbody>
		<tr>
            <td align="center">
                <a href="https://lupantech.github.io/">
                    <img src="https://avatars.githubusercontent.com/u/17663606?v=4" width="100;" alt="lupantech"/>
                    <br />
                    <sub><b>Pan Lu</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://bowen118.github.io/">
                    <img src="https://bowen118.github.io/assets/img/prof_pic.jpg" width="100;" alt="bowen118"/>
                    <br />
                    <sub><b>Bowen Chen</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://shengliu66.github.io/">
                    <img src="https://shengliu66.github.io/profile.jpg" width="100;" alt="shengliu66"/>
                    <br />
                    <sub><b>Sheng Liu</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://rthapa84.github.io/">                    <img src="https://rthapa84.github.io/assets/img/prof_pic.jpg" width="100" alt="rthapa84"/>
                    <br />
                    <sub><b>Rahul Thapa</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://tonyxia2001.github.io/">                    <img src="https://tonyxia2001.github.io/img/photo.png" width="100" alt="tonyxia2001"/>
                    <br />
                    <sub><b>Tony Xia</b></sub>
                </a>
            </td>
            <!-- <td align="center">
                <a href="https://dbds.stanford.edu/people/joseph-boen/">
                    <img src="https://dbds.stanford.edu/wp-content/uploads/2023/08/joseph-boen.jpg)" width="100;" alt="josephboen"/>
                    <br />
                    <sub><b>Joseph Boen</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://www.james-zou.com/">
                    <img src="https://static.wixstatic.com/media/0f3e8f_cfa7e327b97745ddb8c4a66454b5eb3e~mv2.jpg/v1/fill/w_318,h_446,al_c,q_80,usm_0.66_1.00_0.01,enc_avif,quality_auto/46824428A5822_ForWeb.jpg" height="100;" alt="jameszou"/>
                    <br />
                    <sub><b>James Zou</b></sub>
                </a>
            </td> -->
		</tr>
	<tbody>
</table>


### Contributors

We are truly looking forward to open-source contributions to OctoTools! If you are interested in contributing, collaborating, or reporting issues, don't hesitate to contact us at [panlu@stanford.edu](mailto:panlu@stanford.edu) or join our Slack channel [OctoTools](https://join.slack.com/t/octotools/shared_invite/zt-36giqfe7o-Ai8CuDOUsGN3EiLMyKzCrw).

We are also looking forward to your feedback and suggestions!

### Star History

[![Star History Chart](https://api.star-history.com/svg?repos=octotools/octotools&type=Date)](https://www.star-history.com/#octotools/octotools&Date)

<p align="right" style="font-size: 14px; color: #2176bc; margin-top: 20px;">
  <a href="#readme-top" style="text-decoration: none; color: blue; font-weight: bold;">
    ↑ Back to Top ↑
  </a>
</p>
