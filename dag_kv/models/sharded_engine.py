"""Multi-GPU Pipeline-Sharded DAG-KV Engine with Ping-Pong Micro-Batch Overlap.

Promotes the dual-GPU layer-sharded architecture and ping-pong pipeline overlap
from `benchmarks/` into a first-class, model-agnostic core engine supporting:
- Arbitrary HF CausalLMs sharded across 2+ GPUs via `device_map="auto"`
- Synchronized per-GPU paged BlockManagers (halving KV VRAM per GPU)
- FP16/BF16, FP8, INT8, K8V4, and INT4 KV cache quantization
- Exact RoPE-aware Layer-1 LSE Probe + Submodular NMS + Pyramid Bridge Repair
- Batched Adjoint Prefill for prompt suffixes
- Ping-Pong Micro-Batch Pipeline Overlap (`ping_pong_decode`) eliminating the
  50% inter-GPU pipeline bubble for multi-tenant serving.
"""

import math
import time
from typing import Dict, List, Optional, Set, Tuple, Union
import weakref
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from dag_kv.core.block_manager import BlockManager, OffsetBlockTable
from dag_kv.core.lse_probe import (
    CONFLICT_PRUNE_PROTECT_THRESHOLD,
    BridgeSelectionResult,
    LSEProbe,
    allocate_hybrid_query_guided_masks,
    compute_lse_perturbation,
    compute_query_relevance_scores,
    detect_conflicting_override_chunks,
)
from dag_kv.core.rope_adjoint import compute_inv_freq, rotate_half
from dag_kv.core.sink_canonicalizer import CanonicalChunk, SinkCanonicalizer
from dag_kv.kernels import (
    _GLOBAL_COS_SIN_CACHE,
    adjoint_paged_attention,
    adjoint_prefill_attention,
    fused_kv_quant_write,
    sparse_bridge_attention,
)


class ShardedDAGKVEngine:
    """Pipeline-Sharded Multi-GPU DAG-KV Engine supporting Ping-Pong Overlap."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        max_num_blocks: int = 1024,
        block_size: int = 16,
        quantization: str = "none",
        bridge_top_k: float = 0.04,
        bridge_strategy: str = "submodular",
        pyramid_prune_ratio: float = 0.375,
        dtype: Optional[torch.dtype] = None,
        enable_lru: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = model.config
        self.block_size = block_size
        self.quantization = quantization.lower()
        self.bridge_top_k = bridge_top_k
        self.bridge_strategy = bridge_strategy
        self.pyramid_prune_ratio = pyramid_prune_ratio

        self.num_layers = self.config.num_hidden_layers
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = getattr(self.config, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(self.config, "head_dim", None) or (self.config.hidden_size // self.num_heads)
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_base = float(getattr(self.config, "rope_theta", 1000000.0) or 1000000.0)

        first_param = next(model.parameters())
        self.dtype = dtype or first_param.dtype

        # Discover exact layer -> device mapping
        self.layer_devices: List[torch.device] = []
        self.stage_devices: List[torch.device] = []
        self.stage_layers: Dict[torch.device, List[int]] = {}
        self.local_layer_idx: Dict[int, int] = {}

        for l_idx, layer in enumerate(self.model.model.layers):
            dev = next(layer.parameters()).device
            self.layer_devices.append(dev)
            if dev not in self.stage_layers:
                self.stage_devices.append(dev)
                self.stage_layers[dev] = []
            self.local_layer_idx[l_idx] = len(self.stage_layers[dev])
            self.stage_layers[dev].append(l_idx)

        self.device = self.stage_devices[0]
        self.embed_device = next(self.model.get_input_embeddings().parameters()).device
        self.head_device = next(self.model.lm_head.parameters()).device

        # Per-device synchronized BlockManagers & RoPE caches
        self.block_managers: Dict[torch.device, BlockManager] = {}
        self.inv_freqs: Dict[torch.device, torch.Tensor] = {}

        rot_emb = getattr(getattr(self.model, "model", self.model), "rotary_emb", None)
        base_inv_freq = (
            rot_emb.inv_freq.detach().to(dtype=torch.float32)
            if (rot_emb is not None and hasattr(rot_emb, "inv_freq"))
            else compute_inv_freq(self.head_dim, base=self.rope_base)
        )

        for dev in self.stage_devices:
            bm = BlockManager(
                num_layers=len(self.stage_layers[dev]),
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                max_num_blocks=max_num_blocks,
                block_size=block_size,
                device=dev,
                dtype=self.dtype,
                quantization=self.quantization,
                enable_lru=enable_lru,
            )
            self.block_managers[dev] = bm
            inv_f = base_inv_freq.to(dev)
            self.inv_freqs[dev] = inv_f
            self._init_rope_cache(dev, inv_f)

        # Convenience aliases for 2-GPU pipelines and stats endpoints
        self.block_manager = self.block_managers[self.stage_devices[0]]
        if len(self.stage_devices) >= 1:
            self.bm_0 = self.block_managers[self.stage_devices[0]]
        if len(self.stage_devices) >= 2:
            self.bm_1 = self.block_managers[self.stage_devices[1]]

        vocab_size = getattr(self.config, "vocab_size", 160000)
        sink_ids = None if vocab_size > 151644 else [min(i, vocab_size - 1) for i in range(4)]
        self.canonicalizer = SinkCanonicalizer(num_sink_tokens=4, sink_token_ids=sink_ids)
        self._num_sink = self.canonicalizer.num_sink_tokens
        self._sink_phys_block: Optional[int] = None
        self._chunk_cache: Dict[str, CanonicalChunk] = {}

        _self_ref = weakref.ref(self)

        def _evict_cb(chunk_id: str) -> None:
            eng = _self_ref()
            if eng is not None:
                eng._chunk_cache.pop(chunk_id, None)

        self.block_manager.register_eviction_callback(_evict_cb)

        self.lse_probe = LSEProbe(
            top_k_percent=self.bridge_top_k,
            probe_layer=min(1, self.num_layers - 1),
            strategy=self.bridge_strategy,
        )
        self._special_token_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        self.enable_query_guided_bridge: bool = True

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        max_num_blocks: int = 1024,
        block_size: int = 16,
        quantization: str = "none",
        bridge_top_k: float = 0.04,
        dtype: torch.dtype = torch.float16,
        max_memory: Optional[Dict] = None,
        **kwargs,
    ) -> "ShardedDAGKVEngine":
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        load_kwargs = {"dtype": dtype, "device_map": "auto"}
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs).eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_num_blocks=max_num_blocks,
            block_size=block_size,
            quantization=quantization,
            bridge_top_k=bridge_top_k,
            dtype=dtype,
            **kwargs,
        )

    def _init_rope_cache(self, device: torch.device, inv_freq: torch.Tensor):
        max_delta = 32768
        deltas = torch.arange(-max_delta, max_delta + 1, device=device, dtype=torch.float32)
        angles = deltas.unsqueeze(-1) * inv_freq.unsqueeze(0)
        angles = torch.cat([angles, angles], dim=-1)
        cos_c = torch.cos(angles).to(self.dtype)
        sin_c = torch.sin(angles).to(self.dtype)
        freq_sig = (float(inv_freq[0].item()), float(inv_freq[-1].item()), int(inv_freq.numel()))
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 32768, device)] = (cos_c, sin_c, 32768)
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 32768, device, self.dtype, freq_sig)] = (cos_c, sin_c, 32768)
        _GLOBAL_COS_SIN_CACHE[(self.head_dim, float(self.rope_base), 32768, device, self.dtype, None)] = (cos_c, sin_c, 32768)

    def _alloc_synchronized_block(self, is_canonical: bool = False, chunk_id: Optional[str] = None) -> int:
        ids = [
            self.block_managers[dev].allocate_block(is_canonical=is_canonical, chunk_id=chunk_id)
            for dev in self.stage_devices
        ]
        assert all(pid == ids[0] for pid in ids), f"Synchronized multi-GPU block IDs diverged: {ids}"
        return ids[0]

    def _free_synchronized_block(self, block_id: int) -> None:
        for dev in self.stage_devices:
            self.block_managers[dev].free_block(block_id)

    def free_sequence(self, table: OffsetBlockTable) -> None:
        for blk in table.blocks:
            self._free_synchronized_block(blk.physical_idx)
        table.blocks.clear()

    def _create_synchronized_cow_shadow(self, table: OffsetBlockTable, logical_idx: int) -> int:
        log_blk = table.blocks[logical_idx]
        if log_blk.is_cow_shadow:
            return log_blk.physical_idx
        old_pid = log_blk.physical_idx
        new_pid = self._alloc_synchronized_block(is_canonical=False, chunk_id=None)
        for dev in self.stage_devices:
            bm = self.block_managers[dev]
            bm.k_pool[new_pid].copy_(bm.k_pool[old_pid])
            bm.v_pool[new_pid].copy_(bm.v_pool[old_pid])
            if bm.k_scale_pool is not None and bm.v_scale_pool is not None:
                bm.k_scale_pool[new_pid].copy_(bm.k_scale_pool[old_pid])
                bm.v_scale_pool[new_pid].copy_(bm.v_scale_pool[old_pid])
            bm.free_block(old_pid)
        log_blk.physical_idx = new_pid
        log_blk.is_cow_shadow = True
        return new_pid

    @torch.inference_mode()
    def prefill_canonical_chunk(
        self,
        content: Union[str, List[int], torch.Tensor],
        metadata: Optional[Dict] = None,
    ) -> CanonicalChunk:
        if isinstance(content, str):
            token_ids = torch.tensor(self.tokenizer.encode(content, add_special_tokens=False), dtype=torch.int64, device=self.embed_device)
        elif isinstance(content, list):
            token_ids = torch.tensor(content, dtype=torch.int64, device=self.embed_device)
        else:
            token_ids = content.to(self.embed_device, dtype=torch.int64)
        if token_ids.dim() > 1:
            token_ids = token_ids.squeeze()

        chunk_hash = self.canonicalizer.compute_chunk_hash(token_ids)
        if chunk_hash in self._chunk_cache and chunk_hash in self.block_manager.canonical_registry:
            for dev in self.stage_devices:
                self.block_managers[dev].touch(chunk_hash)
            return self._chunk_cache[chunk_hash]

        input_ids, _attention_mask, position_ids = self.canonicalizer.prepare_prefill_input(token_ids, device=self.embed_device)
        l1_idx = min(1, self.num_layers - 1)
        l1_dev = self.layer_devices[l1_idx]
        total_len = input_ids.shape[-1]
        s_len = self._num_sink
        payload_len = total_len - s_len
        num_blocks = (payload_len + self.block_size - 1) // self.block_size
        gqa = self.num_heads // self.num_kv_heads

        # Stage-aware explicit forward pass (works with both `device_map="auto"` and manual sharding)
        layer_k_dev: Dict[torch.device, List[torch.Tensor]] = {d: [] for d in self.stage_devices}
        layer_v_dev: Dict[torch.device, List[torch.Tensor]] = {d: [] for d in self.stage_devices}
        cos_sin_by_dev: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
        for dev in self.stage_devices:
            pos_f = torch.arange(total_len, dtype=torch.float32, device=dev)
            ang = torch.cat([pos_f.unsqueeze(-1) * self.inv_freqs[dev].unsqueeze(0)] * 2, dim=-1)
            cos_sin_by_dev[dev] = (
                torch.cos(ang).to(self.dtype).view(1, 1, total_len, self.head_dim),
                torch.sin(ang).to(self.dtype).view(1, 1, total_len, self.head_dim),
            )

        h = self.model.get_input_embeddings()(input_ids).to(self.dtype)
        k_l1_full = None
        q_l1_rot = None

        for l_idx, layer in enumerate(self.model.model.layers):
            dev = self.layer_devices[l_idx]
            if h.device != dev:
                h = h.to(dev, non_blocking=True)
            cos_d, sin_d = cos_sin_by_dev[dev]

            res = h
            h_norm = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_proj(h_norm).view(1, total_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                q = attn.q_norm(q)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k = attn.k_norm(k)

            q_rot = (q * cos_d) + (rotate_half(q) * sin_d)
            k_rot = (k * cos_d) + (rotate_half(k) * sin_d)

            layer_k_dev[dev].append(k_rot.squeeze(0).to(self.dtype))
            layer_v_dev[dev].append(v.squeeze(0).to(self.dtype))
            if l_idx == l1_idx:
                q_l1_rot = q_rot.squeeze(0).detach()
                k_l1_full = k_rot.squeeze(0).detach()

            k_attn = k_rot.repeat_interleave(gqa, dim=1) if gqa > 1 else k_rot
            v_attn = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
            attn_out = F.scaled_dot_product_attention(q_rot, k_attn, v_attn, is_causal=True, scale=self.sm_scale)
            attn_out = attn_out.transpose(1, 2).reshape(1, total_len, -1)
            h = res + attn.o_proj(attn_out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        # Initialize synchronized canonical sink block once
        if self._sink_phys_block is None:
            sink_pid = self._alloc_synchronized_block(is_canonical=True, chunk_id="__canonical_sink__")
            for dev in self.stage_devices:
                bm = self.block_managers[dev]
                sk = torch.stack([k[:, :s_len, :] for k in layer_k_dev[dev]], dim=0)
                sv = torch.stack([v[:, :s_len, :] for v in layer_v_dev[dev]], dim=0)
                kq, vq, ks, vs = bm._quantize_kv(sk, sv)
                bm.k_pool[sink_pid, :, :, :s_len, :] = kq
                bm.v_pool[sink_pid, :, :, :s_len, :] = vq
                if bm.k_scale_pool is not None and ks is not None and vs is not None:
                    bm.k_scale_pool[sink_pid, :, :, :s_len, :] = ks.to(bm.k_scale_pool.dtype)
                    bm.v_scale_pool[sink_pid, :, :, :s_len, :] = vs.to(bm.v_scale_pool.dtype)
            self._sink_phys_block = sink_pid

        # Allocate synchronized physical blocks and scatter per-stage KVs
        phys_ids = [self._alloc_synchronized_block(is_canonical=True, chunk_id=chunk_hash) for _ in range(num_blocks)]
        now_ts = time.time()
        for dev in self.stage_devices:
            bm = self.block_managers[dev]
            k_stage = torch.stack([k[:, s_len:, :] for k in layer_k_dev[dev]], dim=0)
            v_stage = torch.stack([v[:, s_len:, :] for v in layer_v_dev[dev]], dim=0)
            kq, vq, ks, vs = bm._quantize_kv(k_stage, v_stage)
            for b_idx, pid in enumerate(phys_ids):
                st = b_idx * self.block_size
                ed = min(st + self.block_size, payload_len)
                bl = ed - st
                bm.k_pool[pid, :, :, :bl, :] = kq[:, :, st:ed, :]
                bm.v_pool[pid, :, :, :bl, :] = vq[:, :, st:ed, :]
                if bm.k_scale_pool is not None and ks is not None and vs is not None:
                    bm.k_scale_pool[pid, :, :, :bl, :] = ks[:, :, st:ed, :].to(bm.k_scale_pool.dtype)
                    bm.v_scale_pool[pid, :, :, :bl, :] = vs[:, :, st:ed, :].to(bm.v_scale_pool.dtype)
            bm.canonical_registry[chunk_hash] = phys_ids
            bm.canonical_lengths[chunk_hash] = payload_len
            bm.canonical_lru[chunk_hash] = now_ts

        # Compute exact Layer-1 Q1 and local LSE
        causal_mask = torch.triu(torch.full((total_len, total_len), float("-inf"), device=l1_dev), diagonal=1).unsqueeze(0)
        k_exp = k_l1_full.repeat_interleave(gqa, dim=0) if gqa > 1 else k_l1_full
        scores = torch.matmul(q_l1_rot.float(), k_exp.float().transpose(-1, -2)) * self.sm_scale
        lse_l1 = torch.logsumexp(scores + causal_mask, dim=-1)[:, s_len:]
        q1_probe = q_l1_rot[:, s_len:, :].detach()

        chunk = CanonicalChunk(
            chunk_id=chunk_hash,
            token_ids=token_ids.detach().cpu(),
            k_cache=None,
            v_cache=None,
            lse_local=None,
            canonical_positions=torch.arange(s_len, s_len + payload_len, dtype=torch.long),
            length=payload_len,
            metadata=metadata or {},
            q_probe=q1_probe,
            k_probe=k_l1_full[:, s_len:, :].detach(),
            lse_layer1=lse_l1.detach(),
            _block_manager=self.block_manager,
            _device=self.device,
            _dtype=self.dtype,
        )
        self._chunk_cache[chunk_hash] = chunk
        return chunk

    def assemble_prompt_dag(
        self,
        chunks: List[CanonicalChunk],
        seq_id: str = "sharded_seq",
    ) -> Tuple[OffsetBlockTable, List[int]]:
        table = OffsetBlockTable(seq_id=seq_id, block_size=self.block_size)
        global_pos = self._num_sink if self._sink_phys_block is not None else 0
        all_tokens = list(self.canonicalizer.sink_token_ids) if self._sink_phys_block is not None else []

        if self._sink_phys_block is not None:
            for dev in self.stage_devices:
                self.block_managers[dev].physical_metadata[self._sink_phys_block].ref_count += 1
            table.append_block(self._sink_phys_block, delta=0, is_cow_shadow=False, valid_tokens=self._num_sink)

        for chunk in chunks:
            delta = global_pos - self._num_sink
            phys_ids = self.block_manager.canonical_registry[chunk.chunk_id]
            for dev in self.stage_devices:
                bm = self.block_managers[dev]
                bm.touch(chunk.chunk_id)
                for pid in phys_ids:
                    bm.physical_metadata[pid].ref_count += 1
            rem = chunk.length
            for pid in phys_ids:
                vt = min(rem, self.block_size)
                table.append_block(pid, delta=delta, is_cow_shadow=False, valid_tokens=vt)
                rem -= vt
            global_pos += chunk.length
            all_tokens.extend(chunk.token_ids.tolist())

        return table, all_tokens

    def _run_layer_step(
        self,
        l_idx: int,
        h: torch.Tensor,
        meta: Dict[str, torch.Tensor],
        is_prefill: bool = False,
    ) -> torch.Tensor:
        dev = self.layer_devices[l_idx]
        loc_l = self.local_layer_idx[l_idx]
        bm = self.block_managers[dev]
        layer = self.model.model.layers[l_idx]

        if h.device != dev:
            h = h.to(dev, non_blocking=True)

        B, q_len = h.shape[0], h.shape[1]
        res = h
        h_norm = layer.input_layernorm(h)
        attn = layer.self_attn
        q = attn.q_proj(h_norm).view(B, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = attn.k_proj(h_norm).view(B, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = attn.v_proj(h_norm).view(B, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)

        q_rot = (q * meta["cos"]) + (rotate_half(q) * meta["sin"])
        k_rot = (k * meta["cos"]) + (rotate_half(k) * meta["sin"])

        if is_prefill:
            k_w = k_rot.squeeze(0).transpose(0, 1).contiguous()
            v_w = v.squeeze(0).transpose(0, 1).contiguous()
        else:
            k_w = k_rot.squeeze(2).contiguous()
            v_w = v.squeeze(2).contiguous()

        if bm.quantization in ("fp8", "int8", "k8v4", "int4"):
            ks_l = bm.k_scale_pool[:, loc_l]
            vs_l = bm.v_scale_pool[:, loc_l]
            fused_kv_quant_write(
                k_w, v_w, bm.k_pool[:, loc_l], bm.v_pool[:, loc_l],
                ks_l, vs_l, meta["phys"], meta["slots"], bm.quantization,
            )
        else:
            bm.k_pool[meta["phys"], loc_l, :, meta["slots"], :] = k_w
            bm.v_pool[meta["phys"], loc_l, :, meta["slots"], :] = v_w
            ks_l, vs_l = None, None

        if is_prefill:
            attn_out = adjoint_prefill_attention(
                q=q_rot, q_positions=meta["q_pos"],
                k_pool=bm.k_pool[:, loc_l], v_pool=bm.v_pool[:, loc_l],
                block_tables=meta["bt"], offset_tables=meta["ot"],
                sm_scale=self.sm_scale, base=self.rope_base,
                block_start_tables=meta["bs"], valid_lens_tables=meta["vl"],
                k_scales=ks_l, v_scales=vs_l, inv_freq=self.inv_freqs[dev],
            )
        else:
            attn_out = adjoint_paged_attention(
                q=q_rot, k_pool=bm.k_pool[:, loc_l], v_pool=bm.v_pool[:, loc_l],
                block_tables=meta["bt"], offset_tables=meta["ot"], seq_lens=meta["sl"],
                sm_scale=self.sm_scale, base=self.rope_base,
                block_start_tables=meta["bs"], valid_lens_tables=meta["vl"],
                k_scales=ks_l, v_scales=vs_l, inv_freq=self.inv_freqs[dev],
            )
        attn_out = attn_out.transpose(1, 2).reshape(B, q_len, -1)
        h = res + attn.o_proj(attn_out)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def _prepare_decode_meta(
        self,
        tables: List[OffsetBlockTable],
        token_ids: List[int],
        current_positions: List[int],
    ) -> Tuple[torch.Tensor, Dict[torch.device, Dict[str, torch.Tensor]]]:
        B = len(tables)
        phys_list, slot_list = [], []
        for table in tables:
            if len(table.blocks) == 0 or table.blocks[-1].valid_tokens == self.block_size or not table.blocks[-1].is_cow_shadow or table.blocks[-1].delta != 0:
                pid = self._alloc_synchronized_block(is_canonical=False)
                table.append_block(physical_idx=pid, delta=0, valid_tokens=1, is_cow_shadow=True)
                slot_in_blk = 0
            else:
                last_blk = table.blocks[-1]
                pid = last_blk.physical_idx
                slot_in_blk = last_blk.valid_tokens
                last_blk.valid_tokens += 1
            phys_list.append(pid)
            slot_list.append(slot_in_blk)

        max_blks = max(len(t.blocks) for t in tables)
        meta_by_dev: Dict[torch.device, Dict[str, torch.Tensor]] = {}
        for dev in self.stage_devices:
            bt = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
            ot = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
            bs = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
            vl = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
            sl = torch.zeros((B,), dtype=torch.int32, device=dev)
            for i, t in enumerate(tables):
                nb = len(t.blocks)
                bt[i, :nb] = t.get_physical_indices(device=dev)
                ot[i, :nb] = t.get_deltas(device=dev)
                bs[i, :nb] = t.get_block_starts(device=dev)
                vl[i, :nb] = t.get_valid_tokens(device=dev)
                sl[i] = current_positions[i] + 1
            pos_t = torch.tensor(current_positions, dtype=torch.float32, device=dev)
            ang = torch.cat([pos_t.unsqueeze(-1) * self.inv_freqs[dev].unsqueeze(0)] * 2, dim=-1)
            meta_by_dev[dev] = {
                "phys": torch.tensor(phys_list, dtype=torch.long, device=dev),
                "slots": torch.tensor(slot_list, dtype=torch.long, device=dev),
                "bt": bt, "ot": ot, "bs": bs, "vl": vl, "sl": sl,
                "cos": torch.cos(ang).to(self.dtype).view(B, 1, 1, self.head_dim),
                "sin": torch.sin(ang).to(self.dtype).view(B, 1, 1, self.head_dim),
            }

        inp = torch.tensor(token_ids, dtype=torch.long, device=self.embed_device).unsqueeze(1)
        h0 = self.model.get_input_embeddings()(inp).to(self.dtype)
        return h0, meta_by_dev

    @torch.inference_mode()
    def batched_append_and_decode(
        self,
        tables: List[OffsetBlockTable],
        token_ids: List[int],
        current_positions: List[int],
    ) -> torch.Tensor:
        h, meta_by_dev = self._prepare_decode_meta(tables, token_ids, current_positions)
        for l_idx in range(self.num_layers):
            h = self._run_layer_step(l_idx, h, meta_by_dev[self.layer_devices[l_idx]], is_prefill=False)
        if h.device != self.head_device:
            h = h.to(self.head_device, non_blocking=True)
        h = self.model.model.norm(h)
        return self.model.lm_head(h).squeeze(1)

    @torch.inference_mode()
    def append_and_decode(self, table: OffsetBlockTable, token_id: int, current_pos: int) -> torch.Tensor:
        return self.batched_append_and_decode([table], [token_id], [current_pos]).squeeze(0)

    @torch.inference_mode()
    def ping_pong_decode_steps(
        self,
        tables_a: List[OffsetBlockTable],
        tokens_a: List[int],
        positions_a: List[int],
        tables_b: List[OffsetBlockTable],
        tokens_b: List[int],
        positions_b: List[int],
        num_steps: int = 1,
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """Executes `num_steps` of Dual-GPU Ping-Pong Micro-Batch Pipeline Overlap.

        Overlaps Stage 0 (GPU 0) for Micro-Batch B concurrently with Stage 1 (GPU 1)
        for Micro-Batch A in lockstep, eliminating the inter-GPU pipeline bubble.
        """
        if len(self.stage_devices) < 2:
            # Single-device fallback
            gen_a, gen_b = [], []
            pos_a, pos_b = list(positions_a), list(positions_b)
            tok_a, tok_b = list(tokens_a), list(tokens_b)
            for _ in range(num_steps):
                la = self.batched_append_and_decode(tables_a, tok_a, pos_a)
                tok_a = torch.argmax(la, dim=-1).tolist()
                gen_a.append(tok_a)
                pos_a = [p + 1 for p in pos_a]
                lb = self.batched_append_and_decode(tables_b, tok_b, pos_b)
                tok_b = torch.argmax(lb, dim=-1).tolist()
                gen_b.append(tok_b)
                pos_b = [p + 1 for p in pos_b]
            return gen_a, gen_b

        dev0, dev1 = self.stage_devices[0], self.stage_devices[1]
        s0_layers = self.stage_layers[dev0]
        s1_layers = self.stage_layers[dev1]
        max_stage_len = max(len(s0_layers), len(s1_layers))

        pos_a, pos_b = list(positions_a), list(positions_b)
        tok_a, tok_b = list(tokens_a), list(tokens_b)
        gen_a: List[List[int]] = []
        gen_b: List[List[int]] = []

        # Prologue: Stage 0 (dev0) for Micro-Batch A step 0
        h0_a, m_a = self._prepare_decode_meta(tables_a, tok_a, pos_a)
        pos_a = [p + 1 for p in pos_a]
        for l_idx in s0_layers:
            h0_a = self._run_layer_step(l_idx, h0_a, m_a[dev0], is_prefill=False)
        h1_a = h0_a.to(dev1, non_blocking=True)

        for step in range(num_steps):
            # Overlap Window A: MB_B on dev0 || MB_A on dev1
            h0_b, m_b = self._prepare_decode_meta(tables_b, tok_b, pos_b)
            pos_b = [p + 1 for p in pos_b]
            for k in range(max_stage_len):
                if k < len(s0_layers):
                    h0_b = self._run_layer_step(s0_layers[k], h0_b, m_b[dev0], is_prefill=False)
                if k < len(s1_layers):
                    h1_a = self._run_layer_step(s1_layers[k], h1_a, m_a[dev1], is_prefill=False)

            h1_a = self.model.model.norm(h1_a)
            logits_a = self.model.lm_head(h1_a)[:, -1, :]
            h1_b = h0_b.to(dev1, non_blocking=True)
            tok_a = torch.argmax(logits_a, dim=-1).tolist()
            gen_a.append(tok_a)

            if step < num_steps - 1:
                # Overlap Window B: MB_A (next step) on dev0 || MB_B on dev1
                h0_a, m_a = self._prepare_decode_meta(tables_a, tok_a, pos_a)
                pos_a = [p + 1 for p in pos_a]
                for k in range(max_stage_len):
                    if k < len(s0_layers):
                        h0_a = self._run_layer_step(s0_layers[k], h0_a, m_a[dev0], is_prefill=False)
                    if k < len(s1_layers):
                        h1_b = self._run_layer_step(s1_layers[k], h1_b, m_b[dev1], is_prefill=False)
                h1_b = self.model.model.norm(h1_b)
                logits_b = self.model.lm_head(h1_b)[:, -1, :]
                h1_a = h0_a.to(dev1, non_blocking=True)
                tok_b = torch.argmax(logits_b, dim=-1).tolist()
                gen_b.append(tok_b)
            else:
                # Epilogue: finish Stage 1 for MB_B
                for l_idx in s1_layers:
                    h1_b = self._run_layer_step(l_idx, h1_b, m_b[dev1], is_prefill=False)
                h1_b = self.model.model.norm(h1_b)
                logits_b = self.model.lm_head(h1_b)[:, -1, :]
                tok_b = torch.argmax(logits_b, dim=-1).tolist()
                gen_b.append(tok_b)

        return gen_a, gen_b

    @torch.inference_mode()
    def append_and_prefill_tokens(
        self,
        table: OffsetBlockTable,
        token_ids: List[int],
        start_pos: int,
    ) -> torch.Tensor:
        q_len = len(token_ids)
        if q_len == 1:
            return self.append_and_decode(table, token_ids[0], start_pos)

        phys_list, slot_list = [], []
        for _ in range(q_len):
            if len(table.blocks) == 0 or table.blocks[-1].valid_tokens == self.block_size or not table.blocks[-1].is_cow_shadow or table.blocks[-1].delta != 0:
                pid = self._alloc_synchronized_block(is_canonical=False)
                table.append_block(physical_idx=pid, delta=0, valid_tokens=1, is_cow_shadow=True)
                slot_in_blk = 0
            else:
                last_blk = table.blocks[-1]
                pid = last_blk.physical_idx
                slot_in_blk = last_blk.valid_tokens
                last_blk.valid_tokens += 1
            phys_list.append(pid)
            slot_list.append(slot_in_blk)

        meta_by_dev: Dict[torch.device, Dict[str, torch.Tensor]] = {}
        for dev in self.stage_devices:
            q_pos = torch.arange(start_pos, start_pos + q_len, dtype=torch.int32, device=dev).unsqueeze(0)
            pos_f = q_pos.squeeze(0).to(torch.float32)
            ang = torch.cat([pos_f.unsqueeze(-1) * self.inv_freqs[dev].unsqueeze(0)] * 2, dim=-1)
            meta_by_dev[dev] = {
                "phys": torch.tensor(phys_list, dtype=torch.long, device=dev),
                "slots": torch.tensor(slot_list, dtype=torch.long, device=dev),
                "bt": table.get_physical_indices(device=dev).unsqueeze(0),
                "ot": table.get_deltas(device=dev).unsqueeze(0),
                "bs": table.get_block_starts(device=dev).unsqueeze(0),
                "vl": table.get_valid_tokens(device=dev).unsqueeze(0),
                "q_pos": q_pos,
                "cos": torch.cos(ang).to(self.dtype).view(1, 1, q_len, self.head_dim),
                "sin": torch.sin(ang).to(self.dtype).view(1, 1, q_len, self.head_dim),
            }

        inp = torch.tensor(token_ids, dtype=torch.long, device=self.embed_device).unsqueeze(0)
        h = self.model.get_input_embeddings()(inp).to(self.dtype)
        for l_idx in range(self.num_layers):
            h = self._run_layer_step(l_idx, h, meta_by_dev[self.layer_devices[l_idx]], is_prefill=True)
        if h.device != self.head_device:
            h = h.to(self.head_device, non_blocking=True)
        h = self.model.model.norm(h[:, -1:, :])
        return self.model.lm_head(h).squeeze(0).squeeze(0)

    def _compute_suffix_query_relevance(
        self,
        chunks: List[CanonicalChunk],
        suffix_ids: Optional[List[int]],
    ) -> Optional[List[torch.Tensor]]:
        """Computes Neural-IDF suffix-to-chunk relevance for chunks[1:] on embed_device."""
        if not suffix_ids or len(chunks) <= 1:
            return None
        q_clean = [t for t in suffix_ids if t not in self._special_token_ids]
        if not q_clean:
            return None
        target_chunks = chunks[1:]
        lengths = [c.length for c in target_chunks]
        if sum(lengths) == 0:
            return None
        emb_layer = self.model.get_input_embeddings()
        q_t = torch.tensor(q_clean, dtype=torch.long, device=self.embed_device)
        all_c_ids = torch.cat([c.token_ids.to(self.embed_device) for c in target_chunks], dim=0)
        return compute_query_relevance_scores(emb_layer(all_c_ids), emb_layer(q_t), lengths)

    def _detect_conflict_chunks(
        self,
        chunks: List[CanonicalChunk],
        rels: List[torch.Tensor],
    ) -> Set[int]:
        """Decodes only high-Query-IDF candidate chunks to detect cross-chunk overrides."""
        if not rels or not hasattr(self.tokenizer, "decode"):
            return set()
        cand_texts: Dict[int, str] = {}
        for idx_rel, r in enumerate(rels):
            if r.numel() == 0:
                continue
            rmax = float(r.max().item())
            rdens = float((r > 0.35).float().mean().item())
            if rmax >= 0.45 and rdens >= 0.15:
                c = chunks[1 + idx_rel]
                try:
                    cand_texts[idx_rel] = self.tokenizer.decode(
                        c.token_ids.tolist(), skip_special_tokens=True
                    )
                except Exception:
                    continue
        if not cand_texts:
            return set()
        prior_texts: Optional[List[str]] = None
        if len(cand_texts) == 1 and chunks[0].length >= 16:
            try:
                prior_texts = [
                    self.tokenizer.decode(chunks[0].token_ids.tolist(), skip_special_tokens=True)
                ]
            except Exception:
                prior_texts = None
        return detect_conflicting_override_chunks(cand_texts, rels, prior_texts=prior_texts)

    @torch.inference_mode()
    def repair_bridge_tokens(
        self,
        table: OffsetBlockTable,
        chunks: List[CanonicalChunk],
        top_k_percent: Optional[float] = None,
        suffix_ids: Optional[List[int]] = None,
    ) -> Dict:
        k_pct = top_k_percent if top_k_percent is not None else self.bridge_top_k
        if len(chunks) <= 1 or k_pct <= 0.0:
            return {"num_repaired": 0, "bridge_results": []}

        sink_off = self._num_sink if self._sink_phys_block is not None else 0
        chunk_starts = []
        cur = sink_off
        for c in chunks:
            chunk_starts.append(cur)
            cur += c.length

        l1_dev = self.layer_devices[min(1, self.num_layers - 1)]
        gqa = self.num_heads // self.num_kv_heads
        layer1_ks = [c.get_layer1_k(device=l1_dev) for c in chunks]

        rels: Optional[List[torch.Tensor]] = None
        if self.enable_query_guided_bridge and 0.0 < k_pct < 1.0 and suffix_ids:
            rels = self._compute_suffix_query_relevance(chunks, suffix_ids)
            if rels is not None and not any(r.numel() > 0 and float(r.max().item()) > 1e-3 for r in rels):
                rels = None

        all_results, all_toks, all_gpos, all_cpos, all_alphas = [], [], [], [], []
        repaired_total = 0

        if rels is not None:
            chunk_alphas: List[torch.Tensor] = []
            for idx in range(1, len(chunks)):
                target_c = chunks[idx]
                target_start = chunk_starts[idx]
                k_priors, segs, seg_off = [], [], 0
                for p_idx in range(idx):
                    kp = layer1_ks[p_idx]
                    k_priors.append(kp)
                    segs.append((seg_off, seg_off + kp.shape[1], target_start - chunk_starts[p_idx]))
                    seg_off += kp.shape[1]
                k_prior = torch.cat(k_priors, dim=1)
                q_true = target_c.get_layer1_q(device=l1_dev)
                q_probe = q_true if q_true is not None else layer1_ks[idx].repeat_interleave(gqa, dim=0)
                lse_loc = target_c.get_layer1_lse(device=l1_dev)

                alpha = compute_lse_perturbation(
                    q_probe, k_prior, lse_loc, scale=self.sm_scale,
                    prior_segments=segs, base=self.rope_base, inv_freq=self.inv_freqs[l1_dev],
                )
                chunk_alphas.append(alpha)

            conflict_idxs = self._detect_conflict_chunks(chunks, rels)
            sel_masks, chunk_scores = allocate_hybrid_query_guided_masks(
                chunk_alphas,
                rels,
                top_k_percent=k_pct,
                repulsion_radius=self.lse_probe.repulsion_radius,
                conflict_chunk_indices=conflict_idxs,
            )
            for idx_rel, idx in enumerate(range(1, len(chunks))):
                target_c = chunks[idx]
                target_start = chunk_starts[idx]
                cmask = sel_masks[idx_rel]
                cscores = chunk_scores[idx_rel]
                bl = torch.nonzero(cmask, as_tuple=False).view(-1).to(self.embed_device)
                bg = bl + target_start
                n_sel = int(bl.numel())
                all_results.append(
                    BridgeSelectionResult(
                        bridge_indices=bl,
                        global_bridge_indices=bg,
                        alpha_scores=cscores,
                        top_k_percent=(n_sel / float(target_c.length)) if target_c.length > 0 else 0.0,
                        num_bridge_tokens=n_sel,
                        chunk_length=target_c.length,
                    )
                )
                repaired_total += n_sel
                if n_sel > 0:
                    all_toks.append(target_c.token_ids.to(self.embed_device)[bl])
                    all_gpos.append(bg)
                    all_cpos.append(self._num_sink + bl)
                    all_alphas.append(cscores.to(self.embed_device)[bl])
        else:
            for idx in range(1, len(chunks)):
                target_c = chunks[idx]
                target_start = chunk_starts[idx]
                k_priors, segs, seg_off = [], [], 0
                for p_idx in range(idx):
                    kp = layer1_ks[p_idx]
                    k_priors.append(kp)
                    segs.append((seg_off, seg_off + kp.shape[1], target_start - chunk_starts[p_idx]))
                    seg_off += kp.shape[1]
                k_prior = torch.cat(k_priors, dim=1)
                q_true = target_c.get_layer1_q(device=l1_dev)
                q_probe = q_true if q_true is not None else layer1_ks[idx].repeat_interleave(gqa, dim=0)
                lse_loc = target_c.get_layer1_lse(device=l1_dev)

                sel = self.lse_probe.probe_and_select(
                    q_probe=q_probe, k_prior=k_prior, lse_local=lse_loc,
                    chunk_global_offset=target_start, scale=self.sm_scale,
                    prior_segments=segs, base=self.rope_base, inv_freq=self.inv_freqs[l1_dev],
                    top_k_percent=k_pct,
                )
                all_results.append(sel)
                repaired_total += sel.num_bridge_tokens
                if sel.num_bridge_tokens > 0:
                    bl = sel.bridge_indices.to(self.embed_device)
                    bg = sel.global_bridge_indices.to(self.embed_device)
                    all_toks.append(target_c.token_ids.to(self.embed_device)[bl])
                    all_gpos.append(bg)
                    all_cpos.append(self._num_sink + bl)
                    all_alphas.append(sel.alpha_scores.to(self.embed_device)[bl])

        if repaired_total == 0:
            return {"num_repaired": 0, "bridge_results": all_results}

        cat_toks = torch.cat(all_toks, dim=0)
        cat_gpos = torch.cat(all_gpos, dim=0)
        cat_cpos = torch.cat(all_cpos, dim=0)
        cat_alphas = torch.cat(all_alphas, dim=0)

        phys_list, slot_list = [], []
        for g_i in cat_gpos.tolist():
            cum = 0
            for lb_idx, b in enumerate(table.blocks):
                if cum <= g_i < cum + b.valid_tokens:
                    pid = self._create_synchronized_cow_shadow(table, lb_idx)
                    phys_list.append(pid)
                    slot_list.append(g_i - cum)
                    break
                cum += b.valid_tokens

        phys_t = torch.tensor(phys_list, dtype=torch.long, device=self.embed_device)
        slots_t = torch.tensor(slot_list, dtype=torch.long, device=self.embed_device)
        bridge_h = self.model.get_input_embeddings()(cat_toks).to(self.dtype)

        prev_dev = self.embed_device
        for l_idx in range(self.num_layers):
            dev = self.layer_devices[l_idx]
            loc_l = self.local_layer_idx[l_idx]
            bm = self.block_managers[dev]
            layer = self.model.model.layers[l_idx]

            # Pyramid prune when crossing stage boundary (protecting conflict-escalated tokens)
            if dev != prev_dev:
                if self.pyramid_prune_ratio < 1.0 and bridge_h.shape[0] > 1:
                    protected_cnt = int((cat_alphas >= CONFLICT_PRUNE_PROTECT_THRESHOLD).sum().item())
                    new_k = max(
                        1,
                        min(
                            bridge_h.shape[0],
                            max(int(round(bridge_h.shape[0] * self.pyramid_prune_ratio)), protected_cnt),
                        ),
                    )
                    if new_k < bridge_h.shape[0]:
                        _, top_i = torch.topk(cat_alphas, k=new_k, largest=True, sorted=False)
                        keep, _ = torch.sort(top_i)
                        bridge_h = bridge_h[keep]
                        cat_gpos = cat_gpos[keep]
                        cat_cpos = cat_cpos[keep]
                        phys_t = phys_t[keep]
                        slots_t = slots_t[keep]
                        cat_alphas = cat_alphas[keep]
                bridge_h = bridge_h.to(dev, non_blocking=True)
                cat_gpos = cat_gpos.to(dev, non_blocking=True)
                cat_cpos = cat_cpos.to(dev, non_blocking=True)
                phys_t = phys_t.to(dev, non_blocking=True)
                slots_t = slots_t.to(dev, non_blocking=True)
                cat_alphas = cat_alphas.to(dev, non_blocking=True)
                prev_dev = dev

            n_b = bridge_h.shape[0]
            res = bridge_h
            h_norm = layer.input_layernorm(bridge_h)
            attn = layer.self_attn
            q = attn.q_proj(h_norm).view(n_b, self.num_heads, self.head_dim).transpose(0, 1)
            k = attn.k_proj(h_norm).view(n_b, self.num_kv_heads, self.head_dim).transpose(0, 1)
            v = attn.v_proj(h_norm).view(n_b, self.num_kv_heads, self.head_dim).transpose(0, 1)

            inv_f = self.inv_freqs[dev]
            ang_q = torch.cat([cat_gpos.float().unsqueeze(-1) * inv_f.unsqueeze(0)] * 2, dim=-1)
            cos_q, sin_q = torch.cos(ang_q).to(self.dtype).unsqueeze(0), torch.sin(ang_q).to(self.dtype).unsqueeze(0)
            ang_k = torch.cat([cat_cpos.float().unsqueeze(-1) * inv_f.unsqueeze(0)] * 2, dim=-1)
            cos_k, sin_k = torch.cos(ang_k).to(self.dtype).unsqueeze(0), torch.sin(ang_k).to(self.dtype).unsqueeze(0)

            q_rot = (q * cos_q) + (rotate_half(q) * sin_q)
            k_rot = (k * cos_k) + (rotate_half(k) * sin_k)

            if bm.quantization in ("fp8", "int8", "k8v4", "int4"):
                ks_l, vs_l = bm.k_scale_pool[:, loc_l], bm.v_scale_pool[:, loc_l]
                fused_kv_quant_write(
                    k_rot.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous(),
                    bm.k_pool[:, loc_l], bm.v_pool[:, loc_l], ks_l, vs_l, phys_t, slots_t, bm.quantization,
                )
            else:
                bm.k_pool[phys_t, loc_l, :, slots_t, :] = k_rot.transpose(0, 1)
                bm.v_pool[phys_t, loc_l, :, slots_t, :] = v.transpose(0, 1)
                ks_l, vs_l = None, None

            out_b = sparse_bridge_attention(
                q_bridge=q_rot.unsqueeze(0),
                bridge_positions=cat_gpos.to(torch.int32).unsqueeze(0),
                k_pool=bm.k_pool[:, loc_l], v_pool=bm.v_pool[:, loc_l],
                block_tables=table.get_physical_indices(device=dev).unsqueeze(0),
                offset_tables=table.get_deltas(device=dev).unsqueeze(0),
                sm_scale=self.sm_scale, base=self.rope_base,
                block_start_tables=table.get_block_starts(device=dev).unsqueeze(0),
                valid_lens_tables=table.get_valid_tokens(device=dev).unsqueeze(0),
                k_scales=ks_l, v_scales=vs_l, inv_freq=inv_f,
            )
            out_b = out_b.squeeze(0).transpose(0, 1).reshape(n_b, -1)
            h_mid = res + attn.o_proj(out_b)
            bridge_h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

        return {"num_repaired": repaired_total, "bridge_results": all_results}

    @torch.inference_mode()
    def generate(
        self,
        chunks: List[CanonicalChunk],
        prompt_suffix: str = "",
        max_new_tokens: int = 16,
        temperature: float = 0.0,
    ) -> Tuple[List[int], str]:
        import uuid
        table, doc_tokens = self.assemble_prompt_dag(chunks, seq_id=f"sgen_{uuid.uuid4().hex[:8]}")
        try:
            suffix_ids = self.tokenizer.encode(prompt_suffix, add_special_tokens=False) if prompt_suffix else []
            self.repair_bridge_tokens(table, chunks, suffix_ids=suffix_ids)
            cur_pos = len(doc_tokens)
            if suffix_ids:
                logits = self.append_and_prefill_tokens(table, suffix_ids, start_pos=cur_pos)
                cur_pos += len(suffix_ids)
            else:
                logits = self.append_and_decode(table, doc_tokens[-1] if doc_tokens else 0, cur_pos)
                cur_pos += 1

            gen_ids = []
            for _ in range(max_new_tokens):
                if temperature <= 0.0:
                    nxt = int(torch.argmax(logits, dim=-1).item())
                else:
                    nxt = int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).item())
                gen_ids.append(nxt)
                if nxt == getattr(self.tokenizer, "eos_token_id", None):
                    break
                logits = self.append_and_decode(table, nxt, cur_pos)
                cur_pos += 1
            return gen_ids, self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        finally:
            self.free_sequence(table)
