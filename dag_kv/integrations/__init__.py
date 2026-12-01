"""Ecosystem integrations for Hugging Face Transformers, vLLM, LangChain, LlamaIndex, and MCP."""

from .huggingface import DAGKVModelWrapper, patch_hf_model
from .langchain import DAGKVDocumentCache, DAGKVLangChainRunnable
from .llamaindex import DAGKVNodeCache, DAGKVResponseSynthesizer
from .mcp_server import DAGKVMCPServer
from .vllm import (
    DAGKVvLLMAttentionAdapter,
    DAGKVvLLMBlockManagerPlugin,
    DAGKVvLLMKVConnector,
    VLLMBlockMapping,
)
from .vllm_plugin import DAGKVvLLMConnector

__all__ = [
    "DAGKVModelWrapper",
    "patch_hf_model",
    "DAGKVDocumentCache",
    "DAGKVLangChainRunnable",
    "DAGKVNodeCache",
    "DAGKVResponseSynthesizer",
    "DAGKVMCPServer",
    "DAGKVvLLMBlockManagerPlugin",
    "DAGKVvLLMAttentionAdapter",
    "DAGKVvLLMKVConnector",
    "DAGKVvLLMConnector",
    "VLLMBlockMapping",
]
