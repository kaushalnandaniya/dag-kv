"""Automated Model Architecture Detector and Factory for DAG-KV Engines."""

from typing import Dict, Optional, Union
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from .base_engine import DAGKVEngine
from .deepseek_engine import DeepSeekDAGKVEngine
from .deepseek_mla_engine import DeepSeekMLADAGKVEngine
from .gemma_engine import Gemma2DAGKVEngine
from .hybrid_deltanet_engine import HybridDeltaNetDAGKVEngine
from .llama_engine import LlamaDAGKVEngine
from .mistral_engine import MistralDAGKVEngine
from .qwen2_dag_patch import Qwen2DAGKVEngine
from .qwen3_engine import Qwen3DAGKVEngine
from .sharded_engine import ShardedDAGKVEngine


def _select_default_dtype(target_device: Union[str, torch.device]) -> torch.dtype:
    """Selects BF16 on Ampere/Hopper/Blackwell GPUs (sm_80+), FP16 on Turing (sm_75), FP32 on CPU/MPS."""
    dev_str = str(target_device)
    if dev_str.startswith("cuda") and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8:
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _load_hf_model_and_tokenizer(
    model_name_or_path: str,
    target_device: Union[str, torch.device],
    target_dtype: torch.dtype,
    trust_remote_code: bool = False,
):
    """Loads standard CausalLM or frontier hybrid Qwen4MoeForConditionalGeneration cleanly."""
    cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    model_type = getattr(cfg, "model_type", "").lower()
    is_qwen4 = model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp")

    tok = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code or is_qwen4,
    )
    dev_map = target_device if str(target_device) != "cpu" else None

    if is_qwen4:
        import transformers
        q4_cls = getattr(transformers, "Qwen4MoeForConditionalGeneration", None)
        if q4_cls is not None:
            model = q4_cls.from_pretrained(
                model_name_or_path,
                dtype=target_dtype,
                device_map=dev_map,
            )
            if str(target_device) == "cpu":
                model = model.to("cpu")
            model.eval()
            return model, tok

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=target_dtype,
        device_map=dev_map,
        trust_remote_code=trust_remote_code,
    )
    if str(target_device) == "cpu":
        model = model.to("cpu")
    model.eval()
    return model, tok


class AutoDAGKVEngine:
    """Factory creating architecture-optimized DAGKVEngines automatically."""

    @classmethod
    def from_model(
        cls,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        **kwargs,
    ) -> Union[DAGKVEngine, ShardedDAGKVEngine, HybridDeltaNetDAGKVEngine]:
        """Inspects model configuration and device layout and instantiates the matching engine."""
        model_type = getattr(model.config, "model_type", "").lower()
        class_name = model.__class__.__name__.lower()

        # Check Hybrid Linear-Attention (Gated DeltaNet) + Full/QSA Attention models (Qwen4-35B-A3B, Qwen3.5/3.6)
        text_cfg = getattr(model.config, "text_config", model.config)
        text_model_type = getattr(text_cfg, "model_type", "").lower()
        layer_types = getattr(text_cfg, "layer_types", None) or []
        is_hybrid_linear = (
            any(lt == "linear_attention" for lt in layer_types)
            or model_type in ("qwen4_moe", "qwen4_moe_text", "qwen3_5_moe", "qwen3_5", "qwen4_exp")
            or text_model_type in ("qwen4_moe_text", "qwen3_5_moe_text", "qwen3_5_text", "qwen4_exp")
            or "qwen4" in class_name
        )
        if is_hybrid_linear:
            hyb_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k in ("device", "dtype", "store_state_on_cpu", "enable_conflict_replay", "conflict_max_replay_tokens")
            }
            return HybridDeltaNetDAGKVEngine(model=model, tokenizer=tokenizer, **hyb_kwargs)

        # Check DeepSeek MLA before parameter normalization (DeepSeekMLADAGKVEngine uses `max_blocks`)
        if "deepseek" in model_type or "deepseek" in class_name:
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

        # Normalize `max_blocks` alias -> `max_num_blocks` and drop hybrid-only kwargs for Transformer engines
        eng_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("store_state_on_cpu", "enable_conflict_replay", "conflict_max_replay_tokens")
        }
        if "max_blocks" in eng_kwargs and "max_num_blocks" not in eng_kwargs:
            eng_kwargs["max_num_blocks"] = eng_kwargs.pop("max_blocks")

        # Detect multi-GPU pipeline-sharded models automatically
        try:
            layer_devs = {next(l.parameters()).device for l in model.model.layers}
            if len(layer_devs) > 1:
                sc = eng_kwargs.get("shard_config")
                sharded_allowed = {
                    "max_num_blocks",
                    "block_size",
                    "quantization",
                    "bridge_top_k",
                    "bridge_strategy",
                    "pyramid_prune_ratio",
                    "dtype",
                    "enable_lru",
                }
                sh_kwargs = {k: v for k, v in eng_kwargs.items() if k in sharded_allowed}
                if sc is not None:
                    sh_kwargs.setdefault("max_num_blocks", sc.max_num_blocks)
                    sh_kwargs.setdefault("block_size", sc.block_size)
                    sh_kwargs.setdefault("quantization", sc.quantization.value)
                    sh_kwargs.setdefault("bridge_top_k", sc.bridge_top_k)
                    sh_kwargs.setdefault("dtype", sc.dtype)
                return ShardedDAGKVEngine(model=model, tokenizer=tokenizer, **sh_kwargs)
        except Exception:
            pass

        if "gemma" in model_type or "gemma" in class_name:
            return Gemma2DAGKVEngine(model=model, tokenizer=tokenizer, **eng_kwargs)
        elif "qwen3" in model_type or "qwen3" in class_name:
            return Qwen3DAGKVEngine(model=model, tokenizer=tokenizer, **eng_kwargs)
        elif "deepseek" in model_type or "deepseek" in class_name:
            return DeepSeekDAGKVEngine(model=model, tokenizer=tokenizer, **eng_kwargs)
        elif "llama" in model_type or "llama" in class_name:
            return LlamaDAGKVEngine(model=model, tokenizer=tokenizer, **eng_kwargs)
        elif "mistral" in model_type or "mistral" in class_name or "mixtral" in model_type:
            return MistralDAGKVEngine(model=model, tokenizer=tokenizer, **eng_kwargs)
        else:
            return Qwen2DAGKVEngine(model=model, tokenizer=tokenizer, **eng_kwargs)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        sharded: bool = False,
        max_memory: Optional[Dict] = None,
        trust_remote_code: bool = False,
        **kwargs,
    ) -> Union[DAGKVEngine, ShardedDAGKVEngine, HybridDeltaNetDAGKVEngine]:
        """Loads model and tokenizer from Hugging Face and returns the appropriate DAGKVEngine."""
        if sharded or str(device) == "auto_sharded":
            target_dtype = dtype or _select_default_dtype("cuda:0" if torch.cuda.is_available() else "cpu")
            return ShardedDAGKVEngine.from_pretrained(
                model_name_or_path=model_name_or_path,
                dtype=target_dtype,
                max_memory=max_memory,
                **kwargs,
            )

        target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        target_dtype = dtype or _select_default_dtype(target_device)

        model, tokenizer = _load_hf_model_and_tokenizer(
            model_name_or_path=model_name_or_path,
            target_device=target_device,
            target_dtype=target_dtype,
            trust_remote_code=trust_remote_code,
        )

        return cls.from_model(
            model=model,
            tokenizer=tokenizer,
            device=target_device,
            dtype=target_dtype,
            **kwargs,
        )
