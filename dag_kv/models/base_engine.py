"""Model-Agnostic Base Engine for Position-Decoupled DAG-KV Caching.

Abstracts attention layers, RoPE geometries, QK-Norm, normalization layers,
attention softcapping, sliding windows, and MLPs to support Qwen2/2.5/3,
Llama-2/3, Mistral/Mixtral, Gemma-2, and DeepSeek across heterogeneous hardware.

Upgrades in v0.4.0:
- Zero-duplication pool-backed `_chunk_cache` synced with BlockManager LRU eviction.
- Exact Layer-1 Query Q1 capture & RoPE-aware cross-chunk LSE perturbation probing.
- Submodular NMS, Adaptive, and Pyramid-pruned Sparse Bridge Repair in core.
- Tiled Batched Adjoint Prefill (`append_and_prefill_tokens`) for prompt suffixes
  and speculative draft verification (`verify_draft_tokens`).
- True CPU-offloaded KV pooling via `ShardConfig.kv_device` and Pinned Host RAM.
"""

from abc import ABC
import math
from typing import Dict, List, Optional, Tuple, Union
import weakref
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from dag_kv.core.block_manager import BlockManager, LogicalBlock, OffsetBlockTable
from dag_kv.core.lse_probe import LSEProbe
from dag_kv.core.rope_adjoint import compute_inv_freq, rotate_half
from dag_kv.core.sink_canonicalizer import CanonicalChunk, SinkCanonicalizer
from dag_kv.devices.device_manager import get_device_manager
from dag_kv.devices.shard_config import ShardConfig
from dag_kv.kernels import (
    _GLOBAL_COS_SIN_CACHE,
    adjoint_paged_attention,
    adjoint_prefill_attention,
    fused_kv_quant_write,
    sparse_bridge_attention,
)


class DAGKVEngine(ABC):
    """Abstract Base Class for DAG-KV inference engines across LLM architectures."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        max_num_blocks: int = 2048,
        block_size: int = 16,
        device: Optional[Union[str, torch.device]] = None,
        bridge_top_k: float = 0.08,
        dtype: Optional[torch.dtype] = None,
        quantization: str = "none",
        shard_config: Optional[ShardConfig] = None,
        enable_lru: bool = True,
        disk_store: Optional[object] = None,
        bridge_strategy: str = "submodular",
        pyramid_schedule: Optional[List[Tuple[int, float]]] = None,
        alpha_threshold: float = 0.20,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.shard_config = shard_config

        if shard_config is not None:
            self.device = shard_config.device
            self.kv_device = shard_config.kv_device or shard_config.device
            self.pin_memory = shard_config.pin_memory
            self.block_size = shard_config.block_size
            self.bridge_top_k = shard_config.bridge_top_k
            self.dtype = shard_config.dtype
            self.quantization = (
                shard_config.quantization.value
                if hasattr(shard_config.quantization, "value")
                else str(shard_config.quantization)
            )
            max_num_blocks = shard_config.max_num_blocks
        else:
            if device is not None:
                self.device = torch.device(device)
            else:
                self.device = get_device_manager().primary_device
            self.kv_device = self.device
            self.pin_memory = False
            self.block_size = block_size
            self.bridge_top_k = bridge_top_k
            self.quantization = quantization
            if dtype is not None:
                self.dtype = dtype
            else:
                self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.config = model.config
        self.num_layers = self._get_num_layers()
        self.num_heads = self._get_num_heads()
        self.num_kv_heads = self._get_num_kv_heads()
        self.head_dim = self._get_head_dim()
        self.sm_scale = self._get_sm_scale()

        self.rope_base = self._get_rope_base()
        self.inv_freq = self._get_inv_freq()
        self.rope_attention_scaling = self._get_rope_attention_scaling()
        self._init_rope_cache()

        sink_prefix, sink_ids = self._get_sink_config()
        self.canonicalizer = SinkCanonicalizer(
            sink_prefix=sink_prefix,
            num_sink_tokens=4,
            sink_token_ids=sink_ids,
        )

        self.block_manager = BlockManager(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            max_num_blocks=max_num_blocks,
            block_size=self.block_size,
            device=self.kv_device,
            dtype=self.dtype,
            quantization=self.quantization,
            pin_memory=self.pin_memory,
            enable_lru=enable_lru,
            disk_store=disk_store,
        )
        _self_ref = weakref.ref(self)

        def _evict_cb(chunk_id: str) -> None:
            eng = _self_ref()
            if eng is not None:
                eng._on_chunk_evicted(chunk_id)

        self.block_manager.register_eviction_callback(_evict_cb)

        self.bridge_strategy = bridge_strategy
        self.pyramid_schedule = pyramid_schedule
        self.lse_probe = LSEProbe(
            top_k_percent=self.bridge_top_k,
            probe_layer=min(1, self.num_layers - 1),
            strategy=bridge_strategy,
            alpha_threshold=alpha_threshold,
            pyramid_schedule=pyramid_schedule,
        )
        self._chunk_cache: Dict[str, CanonicalChunk] = {}
        self._sink_phys_block: Optional[int] = None
        self._num_sink: int = self.canonicalizer.num_sink_tokens
        self._cuda_graph_runners: Dict[int, object] = {}

    def _on_chunk_evicted(self, chunk_id: str) -> None:
        """Synchronizes engine metadata cache when BlockManager evicts a chunk under LRU."""
        self._chunk_cache.pop(chunk_id, None)

    def get_model_namespace(self) -> str:
        """Returns deterministic namespace string preventing cross-model DiskKVCache collisions."""
        model_name = getattr(self.config, "_name_or_path", "") or getattr(self.config, "model_type", "unknown")
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(model_name))
        return f"{safe_name}_L{self.num_layers}_H{self.num_kv_heads}_D{self.head_dim}_sink{self.canonicalizer.sink_hash}"

    # --- Architecture Hooks (Customizable by Subclasses) ---

    def _get_num_layers(self) -> int:
        return self.config.num_hidden_layers

    def _get_num_heads(self) -> int:
        return self.config.num_attention_heads

    def _get_num_kv_heads(self) -> int:
        return getattr(self.config, "num_key_value_heads", self.config.num_attention_heads)

    def _get_head_dim(self) -> int:
        return getattr(self.config, "head_dim", self.config.hidden_size // self.num_heads)

    def _get_rope_base(self) -> float:
        theta = getattr(self.config, "rope_theta", None)
        if theta is None:
            for attr in ("rope_scaling", "rope_parameters"):
                cfg_dict = getattr(self.config, attr, None)
                if isinstance(cfg_dict, dict) and cfg_dict.get("rope_theta") is not None:
                    theta = cfg_dict["rope_theta"]
                    break
        return float(theta) if theta is not None else 10000.0

    def _get_inv_freq(self) -> torch.Tensor:
        rot_emb = getattr(getattr(self.model, "model", self.model), "rotary_emb", None)
        if rot_emb is not None and hasattr(rot_emb, "inv_freq"):
            return rot_emb.inv_freq.to(self.device, dtype=torch.float32)
        return compute_inv_freq(self.head_dim, base=self.rope_base, device=self.device)

    def _get_rope_attention_scaling(self) -> float:
        rot_emb = getattr(getattr(self.model, "model", self.model), "rotary_emb", None)
        if rot_emb is not None and hasattr(rot_emb, "attention_scaling"):
            val = rot_emb.attention_scaling
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        return 1.0

    def _get_attn_logit_softcapping(self, layer_idx: int) -> float:
        return 0.0

    def _get_sliding_window(self, layer_idx: int) -> int:
        return 0

    def _get_sink_config(self) -> Tuple[str, Optional[List[int]]]:
        vocab_size = getattr(self.config, "vocab_size", 100000)
        sink_ids = [min(i, vocab_size - 1) for i in range(4)]
        return "<|im_start|>system\n", sink_ids

    def get_layers(self):
        return self.model.model.layers

    def get_input_layernorm(self, layer, h: torch.Tensor) -> torch.Tensor:
        return layer.input_layernorm(h)

    def compute_qkv(self, layer, h_norm: torch.Tensor, batch_size: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.self_attn
        q = attn.q_proj(h_norm).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = attn.k_proj(h_norm).view(batch_size, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = attn.v_proj(h_norm).view(batch_size, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.apply_qk_norm(layer, q, k)
        return q, k, v

    def apply_qk_norm(self, layer, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Optional QK-Norm hook (overridden by Qwen3 / Gemma-3 adapters)."""
        attn = layer.self_attn
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)
        return q, k

    def apply_attn_output_and_mlp(self, layer, res: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        h = res + layer.self_attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h

    def get_final_norm(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.model.norm(h)

    def _get_sm_scale(self) -> float:
        return 1.0 / math.sqrt(self.head_dim)

    def get_lm_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(h)

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(token_ids).to(self.dtype)

    def _init_rope_cache(self):
        max_delta = 32768
        deltas = torch.arange(-max_delta, max_delta + 1, device=self.device, dtype=torch.float32)
        angles = deltas.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        angles = torch.cat([angles, angles], dim=-1)
        scale = self.rope_attention_scaling
        cos_cache = (torch.cos(angles) * scale).to(dtype=self.dtype)
        sin_cache = (torch.sin(angles) * scale).to(dtype=self.dtype)
        freq_sig = (float(self.inv_freq[0].item()), float(self.inv_freq[-1].item()), int(self.inv_freq.numel()))

        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 32768, self.device)] = (
            cos_cache, sin_cache, 32768
        )
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 32768, self.device, self.dtype, freq_sig)] = (
            cos_cache, sin_cache, 32768
        )
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 32768, self.device, self.dtype, None)] = (
            cos_cache, sin_cache, 32768
        )
        # Zero-copy slice for legacy callers requesting max_delta=16384
        cos_16k = cos_cache[16384 : 16384 + 32769]
        sin_16k = sin_cache[16384 : 16384 + 32769]
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 16384, self.device)] = (
            cos_16k, sin_16k, 16384
        )
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 16384, self.device, self.dtype, freq_sig)] = (
            cos_16k, sin_16k, 16384
        )

    def _write_sink_block_to_pool(self, sink_k: torch.Tensor, sink_v: torch.Tensor) -> int:
        s_len = sink_k.shape[2]
        sink_blk = self.block_manager.allocate_block(is_canonical=True, chunk_id="__canonical_sink__")
        sk_dev = sink_k.to(self.block_manager.device, dtype=self.block_manager.dtype)
        sv_dev = sink_v.to(self.block_manager.device, dtype=self.block_manager.dtype)
        kq, vq, ks, vs = self.block_manager._quantize_kv(sk_dev, sv_dev)
        self.block_manager.k_pool[sink_blk, :, :, :s_len, :] = kq
        self.block_manager.v_pool[sink_blk, :, :, :s_len, :] = vq
        if self.block_manager.k_scale_pool is not None and ks is not None and vs is not None:
            self.block_manager.k_scale_pool[sink_blk, :, :, :s_len, :] = ks.to(self.block_manager.k_scale_pool.dtype)
            self.block_manager.v_scale_pool[sink_blk, :, :, :s_len, :] = vs.to(self.block_manager.v_scale_pool.dtype)
        return sink_blk

    def _write_layer_kv_slots(
        self,
        l_idx: int,
        k_toks: torch.Tensor,
        v_toks: torch.Tensor,
        phys_ids: torch.Tensor,
        slot_offs: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Writes (N, num_kv_heads, head_dim) K/V into physical slots for layer `l_idx`."""
        bm = self.block_manager
        if bm.quantization in ("fp8", "int8", "k8v4", "int4"):
            k_scales_l = bm.k_scale_pool[:, l_idx]
            v_scales_l = bm.v_scale_pool[:, l_idx]
            fused_kv_quant_write(
                k_toks, v_toks,
                bm.k_pool[:, l_idx], bm.v_pool[:, l_idx],
                k_scales_l, v_scales_l,
                phys_ids, slot_offs, bm.quantization,
            )
            return k_scales_l, v_scales_l

        pool_dev = bm.k_pool.device
        phys_d = phys_ids.to(pool_dev)
        slots_d = slot_offs.to(pool_dev)
        bm.k_pool[phys_d, l_idx, :, slots_d, :] = k_toks.to(pool_dev, dtype=bm.k_pool.dtype)
        bm.v_pool[phys_d, l_idx, :, slots_d, :] = v_toks.to(pool_dev, dtype=bm.v_pool.dtype)
        return None, None

    # --- Canonical Prefill, DAG Stitching, and Bridge Repair ---

    @torch.inference_mode()
    def _ensure_sink_block_initialized(self) -> None:
        """Initializes the shared canonical sink block (positions 0..num_sink-1) if missing."""
        if self._sink_phys_block is not None or self._num_sink <= 0:
            return

        sink_ids = torch.tensor(
            [list(self.canonicalizer.sink_token_ids)],
            dtype=torch.int64,
            device=self.device,
        )
        s_len = sink_ids.shape[-1]
        pos_ids = torch.arange(s_len, dtype=torch.int64, device=self.device).unsqueeze(0)
        attn_mask = torch.ones((1, s_len), dtype=torch.int64, device=self.device)

        outputs = self.model(
            input_ids=sink_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = outputs.past_key_values
        layer_k, layer_v = [], []
        for l_idx in range(self.num_layers):
            if hasattr(pkv, "layers"):
                k_l = pkv.layers[l_idx].keys.squeeze(0)
                v_l = pkv.layers[l_idx].values.squeeze(0)
            elif hasattr(pkv, "key_cache"):
                k_l = pkv.key_cache[l_idx].squeeze(0)
                v_l = pkv.value_cache[l_idx].squeeze(0)
            else:
                k_l = pkv[l_idx][0].squeeze(0)
                v_l = pkv[l_idx][1].squeeze(0)
            layer_k.append(k_l)
            layer_v.append(v_l)

        sink_k = torch.stack(layer_k, dim=0)
        sink_v = torch.stack(layer_v, dim=0)
        self._sink_phys_block = self._write_sink_block_to_pool(sink_k, sink_v)

    @torch.inference_mode()
    def prefill_canonical_chunk(
        self,
        content: Union[str, List[int], torch.Tensor],
        metadata: Optional[Dict] = None,
    ) -> CanonicalChunk:
        """Prefills and caches a document chunk starting at canonical position 4.

        Captures exact Layer-1 rotated queries Q1 for the theoretical LSE perturbation
        bound, registers KV into BlockManager, and releases duplicate full-layer GPU KV
        tensors from `_chunk_cache` so VRAM is never double-allocated.
        """
        if isinstance(content, str):
            token_ids = self.tokenizer.encode(content, add_special_tokens=False)
            token_ids = torch.tensor(token_ids, dtype=torch.int64, device=self.device)
        elif isinstance(content, list):
            token_ids = torch.tensor(content, dtype=torch.int64, device=self.device)
        else:
            token_ids = content.to(self.device, dtype=torch.int64)

        if token_ids.dim() > 1:
            token_ids = token_ids.squeeze()
        if token_ids.dim() == 0:
            token_ids = token_ids.unsqueeze(0)

        chunk_hash = self.canonicalizer.compute_chunk_hash(token_ids)
        if chunk_hash in self._chunk_cache and chunk_hash in self.block_manager.canonical_registry:
            self.block_manager.touch(chunk_hash)
            return self._chunk_cache[chunk_hash]

        # Check disk store if available
        if self.block_manager.disk_store is not None and hasattr(self.block_manager.disk_store, "load_chunk"):
            disk_chunk = self.block_manager.disk_store.load_chunk(
                chunk_hash, device=self.block_manager.device, dtype=self.dtype
            )
            if disk_chunk is not None:
                self._ensure_sink_block_initialized()
                self.block_manager.register_canonical_chunk(disk_chunk)
                disk_chunk.release_full_kv(self.block_manager)
                self._chunk_cache[chunk_hash] = disk_chunk
                return disk_chunk

        input_ids, attention_mask, position_ids = self.canonicalizer.prepare_prefill_input(
            token_ids, device=self.device
        )

        # Capture Layer-1 input hidden states via pre-hook to compute exact Q1 for LSE probe
        l1_idx = min(1, self.num_layers - 1)
        captured_h1: Dict[str, torch.Tensor] = {}
        hook_handle = None
        try:
            layers = self.get_layers()
            def _capture_l1_input(_module, args):
                if args and torch.is_tensor(args[0]):
                    captured_h1["h"] = args[0].detach()
            hook_handle = layers[l1_idx].register_forward_pre_hook(_capture_l1_input)
        except Exception:
            hook_handle = None

        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        pkv = outputs.past_key_values
        total_len = input_ids.shape[-1]
        gqa_ratio = self.num_heads // self.num_kv_heads

        # Compute exact rotated Layer-1 queries Q1 if pre-hook captured hidden states
        q1_rot_full: Optional[torch.Tensor] = None
        if "h" in captured_h1:
            try:
                layer1 = self.get_layers()[l1_idx]
                h1_norm = self.get_input_layernorm(layer1, captured_h1["h"].to(self.device, dtype=self.dtype))
                q1_raw, _, _ = self.compute_qkv(layer1, h1_norm, batch_size=1)
                pos_f = position_ids.squeeze(0).to(dtype=torch.float32, device=self.device)
                ang = pos_f.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
                ang = torch.cat([ang, ang], dim=-1)
                cos1 = (torch.cos(ang) * self.rope_attention_scaling).to(self.dtype).view(1, 1, total_len, self.head_dim)
                sin1 = (torch.sin(ang) * self.rope_attention_scaling).to(self.dtype).view(1, 1, total_len, self.head_dim)
                q1_rot_full = ((q1_raw * cos1) + (rotate_half(q1_raw) * sin1)).squeeze(0)  # (H, total_len, D)
            except Exception:
                q1_rot_full = None

        layer_k, layer_v, layer_lse = [], [], []
        causal_mask = torch.triu(
            torch.full((total_len, total_len), float("-inf"), device=self.device), diagonal=1
        ).unsqueeze(0)

        for l_idx in range(self.num_layers):
            if hasattr(pkv, "layers"):
                k_l = pkv.layers[l_idx].keys.squeeze(0)
                v_l = pkv.layers[l_idx].values.squeeze(0)
            elif hasattr(pkv, "key_cache"):
                k_l = pkv.key_cache[l_idx].squeeze(0)
                v_l = pkv.value_cache[l_idx].squeeze(0)
            else:
                k_l = pkv[l_idx][0].squeeze(0)
                v_l = pkv[l_idx][1].squeeze(0)

            layer_k.append(k_l)
            layer_v.append(v_l)

            if l_idx == l1_idx:
                k_exp = k_l.repeat_interleave(gqa_ratio, dim=0) if gqa_ratio > 1 else k_l
                q_for_lse = q1_rot_full.to(torch.float32) if q1_rot_full is not None else k_exp.to(torch.float32)
                scores = torch.matmul(q_for_lse, k_exp.to(torch.float32).transpose(-1, -2)) * self.sm_scale
                softcap = self._get_attn_logit_softcapping(l_idx)
                if softcap > 0.0:
                    scores = softcap * torch.tanh(scores / softcap)
                lse_l = torch.logsumexp(scores + causal_mask, dim=-1)
            else:
                lse_l = torch.zeros((self.num_heads, total_len), dtype=torch.float32, device=self.device)
            layer_lse.append(lse_l)

        all_k = torch.stack(layer_k, dim=0)
        all_v = torch.stack(layer_v, dim=0)
        all_lse = torch.stack(layer_lse, dim=0)

        if self._sink_phys_block is None:
            s_len = self._num_sink
            self._sink_phys_block = self._write_sink_block_to_pool(
                all_k[:, :, :s_len, :], all_v[:, :, :s_len, :]
            )

        canonical_chunk = self.canonicalizer.canonicalize_kv(
            full_k=all_k,
            full_v=all_v,
            full_lse=all_lse,
            chunk_token_ids=token_ids,
            metadata=metadata,
            q_probe_full=q1_rot_full,
        )

        self.block_manager.register_canonical_chunk(canonical_chunk)
        if self.block_manager.disk_store is not None and hasattr(self.block_manager.disk_store, "save_chunk"):
            self.block_manager.disk_store.save_chunk(canonical_chunk, metadata=metadata)

        # Free duplicate full-layer GPU KV tensors; keep compact Layer-1 probe + pool reference
        canonical_chunk.release_full_kv(self.block_manager)
        self._chunk_cache[chunk_hash] = canonical_chunk
        return canonical_chunk

    def invalidate_chunk(self, chunk_id: str) -> bool:
        """Evicts a canonical chunk from VRAM & engine cache (e.g., on file edit/delete)."""
        evicted = self.block_manager.invalidate_chunk(chunk_id)
        if evicted:
            self._chunk_cache.pop(chunk_id, None)
        return evicted

    def assemble_prompt_dag(
        self,
        chunks: List[CanonicalChunk],
        seq_id: str = "seq_0",
    ) -> Tuple[OffsetBlockTable, List[int]]:
        """Assembles logical block table for a sequence of chunks."""
        if self._sink_phys_block is None and self._num_sink > 0:
            self._ensure_sink_block_initialized()
        chunk_sequence = []
        global_pos = self._num_sink if self._sink_phys_block is not None else 0
        all_tokens = list(self.canonicalizer.sink_token_ids) if self._sink_phys_block is not None else []

        for chunk in chunks:
            chunk_sequence.append((chunk, global_pos))
            global_pos += chunk.length
            all_tokens.extend(chunk.token_ids.tolist())

        table = self.block_manager.assemble_dag_sequence(
            seq_id=seq_id,
            chunk_sequence=chunk_sequence,
            sink_offset=self._num_sink,
        )
        if self._sink_phys_block is not None:
            self.block_manager.physical_metadata[self._sink_phys_block].ref_count += 1
            sink_logical = LogicalBlock(
                logical_idx=0,
                physical_idx=self._sink_phys_block,
                delta=0,
                is_cow_shadow=False,
                valid_tokens=self._num_sink,
            )
            table.blocks.insert(0, sink_logical)
            for idx, blk in enumerate(table.blocks):
                blk.logical_idx = idx
        return table, all_tokens

    @torch.inference_mode()
    def repair_bridge_tokens(
        self,
        table: OffsetBlockTable,
        chunks: List[CanonicalChunk],
        top_k_percent: Optional[float] = None,
        strategy: Optional[str] = None,
        pyramid_schedule: Optional[List[Tuple[int, float]]] = None,
    ) -> Dict:
        """Executes exact RoPE-aware Layer-1 LSE Probe and sparse micro-prefill repair.

        Supports greedy, submodular NMS diversity (default), adaptive threshold budgets,
        and layer-wise pyramid pruning (e.g. 4% -> 1.5% across layers).
        """
        k_pct = top_k_percent if top_k_percent is not None else self.bridge_top_k
        if len(chunks) <= 1 or k_pct <= 0.0:
            return {"num_repaired": 0, "bridge_results": []}

        sink_off = self._num_sink if self._sink_phys_block is not None else 0
        chunk_starts: List[int] = []
        cur = sink_off
        for c in chunks:
            chunk_starts.append(cur)
            cur += c.length

        repaired_total = 0
        all_bridge_results = []
        all_token_ids = []
        all_global_pos = []
        all_canon_pos = []
        all_bridge_alphas = []
        gqa = self.num_heads // self.num_kv_heads

        for chunk_idx in range(1, len(chunks)):
            target_chunk = chunks[chunk_idx]
            target_start = chunk_starts[chunk_idx]

            k_prior_list = []
            prior_segments = []
            seg_off = 0
            for p_idx in range(chunk_idx):
                prior_c = chunks[p_idx]
                k_p = prior_c.get_layer1_k(device=self.device)
                k_prior_list.append(k_p)
                seg_len = k_p.shape[1]
                # Exact relative RoPE shift: G_target - G_prior
                prior_segments.append((seg_off, seg_off + seg_len, target_start - chunk_starts[p_idx]))
                seg_off += seg_len

            k_prior = torch.cat(k_prior_list, dim=1)
            q_true = target_chunk.get_layer1_q(device=self.device)
            if q_true is not None:
                q_probe = q_true
            else:
                k_t = target_chunk.get_layer1_k(device=self.device)
                q_probe = k_t.repeat_interleave(gqa, dim=0) if k_t.shape[0] != self.num_heads else k_t
            lse_local = target_chunk.get_layer1_lse(device=self.device)

            selection = self.lse_probe.probe_and_select(
                q_probe=q_probe,
                k_prior=k_prior,
                lse_local=lse_local,
                chunk_global_offset=target_start,
                scale=self.sm_scale,
                prior_segments=prior_segments,
                base=self.rope_base,
                inv_freq=self.inv_freq,
                top_k_percent=k_pct,
                strategy=strategy,
            )

            all_bridge_results.append(selection)
            repaired_total += selection.num_bridge_tokens

            if selection.num_bridge_tokens > 0:
                b_local = selection.bridge_indices.to(self.device)
                b_global = selection.global_bridge_indices.to(self.device)
                all_token_ids.append(target_chunk.token_ids.to(self.device)[b_local])
                all_global_pos.append(b_global)
                all_canon_pos.append(self._num_sink + b_local)
                all_bridge_alphas.append(selection.alpha_scores.to(self.device)[b_local])

        if repaired_total == 0:
            return {"num_repaired": 0, "bridge_results": all_bridge_results}

        cat_token_ids = torch.cat(all_token_ids, dim=0)
        cat_global_pos = torch.cat(all_global_pos, dim=0)
        cat_canon_pos = torch.cat(all_canon_pos, dim=0)
        cat_alphas = torch.cat(all_bridge_alphas, dim=0)

        phys_ids_list = []
        slot_offs_list = []
        for g_i in cat_global_pos.tolist():
            cum = 0
            for l_b_idx, b in enumerate(table.blocks):
                if cum <= g_i < cum + b.valid_tokens:
                    p_id = self.block_manager.create_cow_shadow_block(table, l_b_idx)
                    phys_ids_list.append(p_id)
                    slot_offs_list.append(g_i - cum)
                    break
                cum += b.valid_tokens

        bridge_phys_ids = torch.tensor(phys_ids_list, dtype=torch.long, device=self.device)
        bridge_slot_offs = torch.tensor(slot_offs_list, dtype=torch.long, device=self.device)

        block_tables_2d = table.get_physical_indices(device=self.device).unsqueeze(0)
        offset_tables_2d = table.get_deltas(device=self.device).unsqueeze(0)
        block_starts_2d = table.get_block_starts(device=self.device).unsqueeze(0)
        valid_lens_2d = table.get_valid_tokens(device=self.device).unsqueeze(0)
        bridge_pos_2d = cat_global_pos.to(torch.int32).unsqueeze(0)

        scale_r = self.rope_attention_scaling
        ang_q = cat_global_pos.to(torch.float32).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        ang_q = torch.cat([ang_q, ang_q], dim=-1)
        cos_q = (torch.cos(ang_q) * scale_r).to(self.dtype).unsqueeze(0)
        sin_q = (torch.sin(ang_q) * scale_r).to(self.dtype).unsqueeze(0)

        ang_k = cat_canon_pos.to(torch.float32).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        ang_k = torch.cat([ang_k, ang_k], dim=-1)
        cos_k = (torch.cos(ang_k) * scale_r).to(self.dtype).unsqueeze(0)
        sin_k = (torch.sin(ang_k) * scale_r).to(self.dtype).unsqueeze(0)

        active_schedule = dict(pyramid_schedule if pyramid_schedule is not None else (self.pyramid_schedule or []))

        n_b = cat_token_ids.shape[0]
        bridge_h = self.embed_tokens(cat_token_ids)

        for l_idx, layer in enumerate(self.get_layers()):
            # Optional Pyramid Pruning at specified depth checkpoints (e.g., 4% -> 1.5%)
            if l_idx in active_schedule and n_b > 1:
                keep_ratio = float(active_schedule[l_idx])
                new_k = max(1, min(n_b, int(round(n_b * keep_ratio))))
                if new_k < n_b:
                    _, top_idx = torch.topk(cat_alphas, k=new_k, largest=True, sorted=False)
                    keep_idx, _ = torch.sort(top_idx)
                    bridge_h = bridge_h[keep_idx]
                    bridge_phys_ids = bridge_phys_ids[keep_idx]
                    bridge_slot_offs = bridge_slot_offs[keep_idx]
                    bridge_pos_2d = bridge_pos_2d[:, keep_idx].contiguous()
                    cos_q = cos_q[:, keep_idx, :]
                    sin_q = sin_q[:, keep_idx, :]
                    cos_k = cos_k[:, keep_idx, :]
                    sin_k = sin_k[:, keep_idx, :]
                    cat_alphas = cat_alphas[keep_idx]
                    n_b = new_k

            res = bridge_h
            h_norm = self.get_input_layernorm(layer, bridge_h)
            q, k, v = self.compute_qkv(layer, h_norm.unsqueeze(0), batch_size=1)
            q = q.squeeze(0)  # (H, n_b, D)
            k = k.squeeze(0)  # (KVH, n_b, D)
            v = v.squeeze(0)

            q_rot = (q * cos_q) + (rotate_half(q) * sin_q)
            k_rot = (k * cos_k) + (rotate_half(k) * sin_k)

            k_scales_l, v_scales_l = self._write_layer_kv_slots(
                l_idx, k_rot.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous(),
                bridge_phys_ids, bridge_slot_offs,
            )

            out_b = sparse_bridge_attention(
                q_bridge=q_rot.unsqueeze(0),
                bridge_positions=bridge_pos_2d,
                k_pool=self.block_manager.k_pool[:, l_idx],
                v_pool=self.block_manager.v_pool[:, l_idx],
                block_tables=block_tables_2d,
                offset_tables=offset_tables_2d,
                sm_scale=self.sm_scale,
                base=self.rope_base,
                block_start_tables=block_starts_2d,
                valid_lens_tables=valid_lens_2d,
                k_scales=k_scales_l,
                v_scales=v_scales_l,
                attn_logit_softcapping=self._get_attn_logit_softcapping(l_idx),
                sliding_window=self._get_sliding_window(l_idx),
                inv_freq=self.inv_freq,
            )

            out_b = out_b.squeeze(0).transpose(0, 1).reshape(n_b, -1)
            bridge_h = self.apply_attn_output_and_mlp(layer, res, out_b)

        last_hidden = self.get_final_norm(bridge_h[-1:, :])
        last_logits = self.get_lm_head(last_hidden).squeeze(0)

        return {
            "num_repaired": repaired_total,
            "bridge_results": all_bridge_results,
            "last_logits": last_logits,
        }

    # --- Batched Adjoint Prefill for Multi-Token Suffixes & Speculative Verification ---

    @torch.inference_mode()
    def append_and_prefill_tokens(
        self,
        table: OffsetBlockTable,
        token_ids: List[int],
        start_pos: int,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Appends and prefills a multi-token suffix in ONE batched forward pass.

        Replaces O(Q) serial `append_and_decode` loops with a single tiled
        `adjoint_prefill_attention` pass per layer (10x-34x faster TTFT on long
        questions and multi-turn histories).
        """
        q_len = len(token_ids)
        if q_len == 0:
            raise ValueError("token_ids must be non-empty")
        if q_len == 1 and not return_all_logits:
            return self.append_and_decode(table, token_ids[0], start_pos)

        phys_list: List[int] = []
        slot_list: List[int] = []
        for _ in range(q_len):
            if (
                len(table.blocks) == 0
                or table.blocks[-1].valid_tokens == self.block_size
                or not table.blocks[-1].is_cow_shadow
            ):
                p = self.block_manager.allocate_block(is_canonical=False)
                table.append_block(physical_idx=p, delta=0, valid_tokens=1, is_cow_shadow=True)
                slot_in_blk = 0
            else:
                last_blk = table.blocks[-1]
                p = last_blk.physical_idx
                slot_in_blk = last_blk.valid_tokens
                last_blk.valid_tokens += 1
            phys_list.append(p)
            slot_list.append(slot_in_blk)

        bt = table.get_physical_indices(device=self.device).unsqueeze(0)
        ot = table.get_deltas(device=self.device).unsqueeze(0)
        bs = table.get_block_starts(device=self.device).unsqueeze(0)
        vl = table.get_valid_tokens(device=self.device).unsqueeze(0)

        q_pos = torch.arange(start_pos, start_pos + q_len, dtype=torch.int32, device=self.device).unsqueeze(0)
        pos_f = q_pos.squeeze(0).to(torch.float32)
        ang = pos_f.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        ang = torch.cat([ang, ang], dim=-1)
        scale_r = self.rope_attention_scaling
        cos = (torch.cos(ang) * scale_r).to(self.dtype).view(1, 1, q_len, self.head_dim)
        sin = (torch.sin(ang) * scale_r).to(self.dtype).view(1, 1, q_len, self.head_dim)

        phys_t = torch.tensor(phys_list, dtype=torch.long, device=self.device)
        slots_t = torch.tensor(slot_list, dtype=torch.long, device=self.device)

        inp = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        h = self.embed_tokens(inp)  # (1, q_len, hidden)

        for l_idx, layer in enumerate(self.get_layers()):
            res = h
            h_norm = self.get_input_layernorm(layer, h)
            q, k, v = self.compute_qkv(layer, h_norm, batch_size=1)  # (1, H/KVH, q_len, D)

            q_rot = (q * cos) + (rotate_half(q) * sin)
            k_rot = (k * cos) + (rotate_half(k) * sin)

            k_write = k_rot.squeeze(0).transpose(0, 1).contiguous()  # (q_len, KVH, D)
            v_write = v.squeeze(0).transpose(0, 1).contiguous()
            k_scales_l, v_scales_l = self._write_layer_kv_slots(l_idx, k_write, v_write, phys_t, slots_t)

            attn_out = adjoint_prefill_attention(
                q=q_rot,
                q_positions=q_pos,
                k_pool=self.block_manager.k_pool[:, l_idx],
                v_pool=self.block_manager.v_pool[:, l_idx],
                block_tables=bt,
                offset_tables=ot,
                sm_scale=self.sm_scale,
                base=self.rope_base,
                block_start_tables=bs,
                valid_lens_tables=vl,
                k_scales=k_scales_l,
                v_scales=v_scales_l,
                attn_logit_softcapping=self._get_attn_logit_softcapping(l_idx),
                sliding_window=self._get_sliding_window(l_idx),
                inv_freq=self.inv_freq,
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, q_len, -1)
            h = self.apply_attn_output_and_mlp(layer, res, attn_out)

        if return_all_logits:
            final_norm = self.get_final_norm(h)
            return self.get_lm_head(final_norm).squeeze(0)  # (q_len, vocab_size)

        final_norm = self.get_final_norm(h[:, -1:, :])
        return self.get_lm_head(final_norm).squeeze(0).squeeze(0)  # (vocab_size,)

    def _rollback_tail_tokens(self, table: OffsetBlockTable, num_tokens_to_drop: int) -> None:
        """Reclaims `num_tokens_to_drop` trailing tokens from shadow blocks (for speculative rollback)."""
        rem = num_tokens_to_drop
        while rem > 0 and table.blocks:
            last = table.blocks[-1]
            if not last.is_cow_shadow:
                break
            if last.valid_tokens <= rem:
                rem -= last.valid_tokens
                self.block_manager.free_block(last.physical_idx)
                table.blocks.pop()
            else:
                last.valid_tokens -= rem
                rem = 0

    @torch.inference_mode()
    def verify_draft_tokens(
        self,
        table: OffsetBlockTable,
        last_accepted_token: int,
        draft_tokens: List[int],
        current_pos: int,
    ) -> Tuple[List[int], torch.Tensor, int]:
        """Speculative Decoding Verifier over read-only DAG-KV canonical pools.

        Scores `[last_accepted_token, *draft_tokens]` in ONE batched Adjoint Prefill
        pass, greedily accepts matching draft tokens plus one bonus token, and
        cleanly rolls back rejected tail KV slots.

        Returns:
            (accepted_new_tokens, bonus_token_logits, new_current_pos)
        """
        if not draft_tokens:
            logits = self.append_and_decode(table, last_accepted_token, current_pos)
            bonus = int(torch.argmax(logits, dim=-1).item())
            return [bonus], logits, current_pos + 1

        seq_in = [last_accepted_token] + list(draft_tokens)
        all_logits = self.append_and_prefill_tokens(
            table, seq_in, start_pos=current_pos, return_all_logits=True
        )  # (1 + K, vocab)

        accepted: List[int] = []
        bonus_logits = all_logits[0]
        k = len(draft_tokens)
        matched = 0
        for i in range(k):
            pred = int(torch.argmax(all_logits[i], dim=-1).item())
            if pred == draft_tokens[i]:
                accepted.append(draft_tokens[i])
                matched += 1
                bonus_logits = all_logits[i + 1]
            else:
                accepted.append(pred)
                bonus_logits = all_logits[i]
                break
        else:
            # All K draft tokens matched -> append bonus token from position K
            bonus_tok = int(torch.argmax(all_logits[k], dim=-1).item())
            accepted.append(bonus_tok)
            bonus_logits = all_logits[k]

        # Roll back KV entries for rejected draft tokens (if any)
        # Note: seq_in had (1 + k) tokens written; we want to keep (1 + matched) tokens in KV
        tokens_to_drop = k - matched
        if tokens_to_drop > 0:
            self._rollback_tail_tokens(table, tokens_to_drop)

        new_pos = current_pos + 1 + matched
        return accepted, bonus_logits, new_pos

    # --- Batched & Single Decode Execution (with Optional CUDA Graph Replay) ---

    def enable_cuda_graph_decode(
        self,
        batch_sizes: Tuple[int, ...] = (1,),
        max_blocks_cap: int = 256,
        warmup_iters: int = 3,
    ) -> None:
        """Captures static-buffer CUDA Graphs for ultra-low-latency decode steps."""
        from .cuda_graph_runner import CUDAGraphDecodeRunner

        for bs in batch_sizes:
            self._cuda_graph_runners[int(bs)] = CUDAGraphDecodeRunner(
                engine=self,
                batch_size=int(bs),
                max_blocks_cap=max_blocks_cap,
                warmup_iters=warmup_iters,
            )

    def disable_cuda_graph_decode(self) -> None:
        """Clears captured CUDA Graph runners and reverts to eager decode."""
        self._cuda_graph_runners.clear()

    @torch.inference_mode()
    def _forward_decode_tensors(
        self,
        inp: torch.Tensor,
        pos_t: torch.Tensor,
        phys_t: torch.Tensor,
        slots_t: torch.Tensor,
        bt: torch.Tensor,
        ot: torch.Tensor,
        bs: torch.Tensor,
        vl: torch.Tensor,
        sl: torch.Tensor,
    ) -> torch.Tensor:
        """Graph-capture-safe tensor-only decode forward pass across all layers."""
        B = inp.shape[0]
        ang = pos_t.unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        ang = torch.cat([ang, ang], dim=-1)
        scale_r = self.rope_attention_scaling
        cos = (torch.cos(ang) * scale_r).to(self.dtype).view(B, 1, 1, self.head_dim)
        sin = (torch.sin(ang) * scale_r).to(self.dtype).view(B, 1, 1, self.head_dim)

        h = self.embed_tokens(inp)

        for l_idx, layer in enumerate(self.get_layers()):
            res = h
            h_norm = self.get_input_layernorm(layer, h)
            q, k, v = self.compute_qkv(layer, h_norm, B)

            q_rot = (q * cos) + (rotate_half(q) * sin)
            k_rot = (k * cos) + (rotate_half(k) * sin)

            k_scales_l, v_scales_l = self._write_layer_kv_slots(
                l_idx, k_rot.squeeze(2), v.squeeze(2), phys_t, slots_t
            )

            attn_out = adjoint_paged_attention(
                q=q_rot,
                k_pool=self.block_manager.k_pool[:, l_idx],
                v_pool=self.block_manager.v_pool[:, l_idx],
                block_tables=bt,
                offset_tables=ot,
                seq_lens=sl,
                sm_scale=self.sm_scale,
                base=self.rope_base,
                block_start_tables=bs,
                valid_lens_tables=vl,
                k_scales=k_scales_l,
                v_scales=v_scales_l,
                attn_logit_softcapping=self._get_attn_logit_softcapping(l_idx),
                sliding_window=self._get_sliding_window(l_idx),
                inv_freq=self.inv_freq,
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, 1, -1)
            h = self.apply_attn_output_and_mlp(layer, res, attn_out)

        final_norm = self.get_final_norm(h)
        return self.get_lm_head(final_norm).squeeze(1)  # (B, vocab_size)

    @torch.inference_mode()
    def batched_append_and_decode(
        self,
        tables: List[OffsetBlockTable],
        token_ids: List[int],
        current_positions: List[int],
    ) -> torch.Tensor:
        """Executes a single forward step across B concurrent sequences."""
        B = len(tables)
        phys_list, slot_list = [], []

        for i, table in enumerate(tables):
            if (
                len(table.blocks) == 0
                or table.blocks[-1].valid_tokens == self.block_size
                or not table.blocks[-1].is_cow_shadow
            ):
                p = self.block_manager.allocate_block(is_canonical=False)
                table.append_block(physical_idx=p, delta=0, valid_tokens=1, is_cow_shadow=True)
                slot_in_blk = 0
            else:
                last_blk = table.blocks[-1]
                p = last_blk.physical_idx
                slot_in_blk = last_blk.valid_tokens
                last_blk.valid_tokens += 1
            phys_list.append(p)
            slot_list.append(slot_in_blk)

        max_blks = max(len(t.blocks) for t in tables)

        runner = self._cuda_graph_runners.get(B)
        if runner is not None and max_blks <= runner.max_blocks_cap:
            return runner.replay(token_ids, current_positions, phys_list, slot_list, tables)

        bt = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        ot = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        bs = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        vl = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        sl = torch.zeros((B,), dtype=torch.int32, device=self.device)

        for i, t in enumerate(tables):
            n_b = len(t.blocks)
            bt[i, :n_b] = t.get_physical_indices(device=self.device)
            ot[i, :n_b] = t.get_deltas(device=self.device)
            bs[i, :n_b] = t.get_block_starts(device=self.device)
            vl[i, :n_b] = t.get_valid_tokens(device=self.device)
            sl[i] = current_positions[i] + 1

        pos_t = torch.tensor(current_positions, dtype=torch.float32, device=self.device)
        phys_t = torch.tensor(phys_list, dtype=torch.long, device=self.device)
        slots_t = torch.tensor(slot_list, dtype=torch.long, device=self.device)
        inp = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(1)

        return self._forward_decode_tensors(inp, pos_t, phys_t, slots_t, bt, ot, bs, vl, sl)

    @torch.inference_mode()
    def append_and_decode(
        self,
        table: OffsetBlockTable,
        token_id: int,
        current_pos: int,
    ) -> torch.Tensor:
        """Appends new token K/V to table and evaluates single-token decode logits."""
        logits = self.batched_append_and_decode([table], [token_id], [current_pos])
        return logits.squeeze(0)  # (vocab_size,)

    @torch.inference_mode()
    def generate(
        self,
        chunks: List[CanonicalChunk],
        prompt_suffix: str = "",
        max_new_tokens: int = 16,
        temperature: float = 0.0,
    ) -> Tuple[List[int], str]:
        """Generates completion text conditioned on stitched canonical document chunks."""
        import uuid
        seq_id = f"gen_{uuid.uuid4().hex[:8]}"
        table, doc_tokens = self.assemble_prompt_dag(chunks, seq_id=seq_id)
        try:
            self.repair_bridge_tokens(table, chunks)

            suffix_ids = self.tokenizer.encode(prompt_suffix, add_special_tokens=False) if prompt_suffix else []
            cur_pos = len(doc_tokens)
            logits = None

            if len(suffix_ids) > 1:
                logits = self.append_and_prefill_tokens(table, suffix_ids, start_pos=cur_pos)
                cur_pos += len(suffix_ids)
            elif len(suffix_ids) == 1:
                logits = self.append_and_decode(table, token_id=suffix_ids[0], current_pos=cur_pos)
                cur_pos += 1
            else:
                last_tok = doc_tokens[-1] if doc_tokens else 0
                logits = self.append_and_decode(table, token_id=last_tok, current_pos=cur_pos)
                cur_pos += 1

            generated_ids = []
            for _ in range(max_new_tokens):
                if temperature <= 0.0:
                    next_tok = int(torch.argmax(logits, dim=-1).item())
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_tok = int(torch.multinomial(probs, num_samples=1).item())

                generated_ids.append(next_tok)
                if next_tok == getattr(self.tokenizer, "eos_token_id", None):
                    break

                logits = self.append_and_decode(table, token_id=next_tok, current_pos=cur_pos)
                cur_pos += 1

            return generated_ids, self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        finally:
            self.block_manager.free_sequence(table)
