"""Automated Model Architecture Detector and Factory for DAG-KV Engines."""

from typing import Dict, Optional, Union
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from .base_engine import DAGKVEngine
from .deepseek_engine import DeepSeekDAGKVEngine
from .deepseek_mla_engine import DeepSeekMLADAGKVEngine
from .gemma_engine import Gemma2DAGKVEngine
from .llama_engine import LlamaDAGKVEngine
from .mistral_engine import MistralDAGKVEngine
from .qwen2_dag_patch import Qwen2DAGKVEngine
from .qwen3_engine import Qwen3DAGKVEngine
from .sharded_engine import ShardedDAGKVEngine


class AutoDAGKVEngine:
    """Factory creating architecture-optimized DAGKVEngines automatically."""

    @classmethod
    def from_model(
        cls,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        **kwargs,
    ) -> Union[DAGKVEngine, ShardedDAGKVEngine]:
        """Inspects model configuration and device layout and instantiates the matching engine."""
        # Detect multi-GPU pipeline-sharded models automatically
        try:
            layer_devs = {next(l.parameters()).device for l in model.model.layers}
            if len(layer_devs) > 1:
                return ShardedDAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)
        except Exception:
            pass

        model_type = getattr(model.config, "model_type", "").lower()
        class_name = model.__class__.__name__.lower()

        if "gemma" in model_type or "gemma" in class_name:
            return Gemma2DAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)
        elif "qwen3" in model_type or "qwen3" in class_name:
            return Qwen3DAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)
        elif "deepseek" in model_type or "deepseek" in class_name:
            # Automatically route true Multi-Head Latent Attention (MLA) models to DeepSeekMLADAGKVEngine
            kv_lora_rank = int(getattr(model.config, "kv_lora_rank", 0) or 0)
            has_mla_proj = (
                kv_lora_rank > 0
                and hasattr(model, "model")
                and hasattr(model.model, "layers")
                and len(model.model.layers) > 0
                and hasattr(model.model.layers[0].self_attn, "kv_a_proj_with_mqa")
            )
            if has_mla_proj:
                mla_kwargs = {k: v for k, v in kwargs.items() if k in ("block_size", "max_blocks", "device", "dtype")}
                if "max_num_blocks" in kwargs and "max_blocks" not in mla_kwargs:
                    mla_kwargs["max_blocks"] = kwargs["max_num_blocks"]
                return DeepSeekMLADAGKVEngine(model=model, tokenizer=tokenizer, **mla_kwargs)
            return DeepSeekDAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)
        elif "llama" in model_type or "llama" in class_name:
            return LlamaDAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)
        elif "mistral" in model_type or "mistral" in class_name or "mixtral" in model_type:
            return MistralDAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)
        else:
            return Qwen2DAGKVEngine(model=model, tokenizer=tokenizer, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        sharded: bool = False,
        max_memory: Optional[Dict] = None,
        **kwargs,
    ) -> Union[DAGKVEngine, ShardedDAGKVEngine]:
        """Loads model and tokenizer from Hugging Face and returns the appropriate DAGKVEngine."""
        if sharded or str(device) == "auto_sharded":
            target_dtype = dtype or (torch.float16 if torch.cuda.is_available() else torch.float32)
            return ShardedDAGKVEngine.from_pretrained(
                model_name_or_path=model_name_or_path,
                dtype=target_dtype,
                max_memory=max_memory,
                **kwargs,
            )

        target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        target_dtype = dtype or (torch.float16 if str(target_device).startswith("cuda") else torch.float32)

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=target_dtype,
            device_map=target_device if str(target_device) != "cpu" else None,
        )
        if str(target_device) == "cpu":
            model = model.to("cpu")
        model.eval()

        return cls.from_model(
            model=model,
            tokenizer=tokenizer,
            device=target_device,
            dtype=target_dtype,
            **kwargs,
        )
