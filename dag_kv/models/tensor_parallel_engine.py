"""True Multi-GPU Megatron-Style Tensor Parallelism for DAG-KV.

Shards EVERY transformer layer horizontally across `TP` GPUs (`cuda:0..cuda:TP-1`):
- Attention Q/K/V projections: column-parallel (`H // TP` query heads, `KVH // TP` KV heads per GPU)
- Paged KV BlockManagers: sharded per rank (`1/TP` KV cache VRAM per GPU!)
- Attention `o_proj`: row-parallel + cross-GPU `all_reduce_sum`
- SwiGLU MLP (`gate_proj`, `up_proj`): column-parallel (`intermediate_size // TP` per GPU)
- MLP `down_proj`: row-parallel + cross-GPU `all_reduce_sum`

Unlike Pipeline Parallelism (which leaves 1 GPU idle during `B=1` decode), Tensor
Parallelism executes ALL `TP` GPUs simultaneously on every single token with zero
pipeline bubble, cutting BOTH weight VRAM and KV cache VRAM by `TP` per GPU.
"""

import math
import time
from typing import Dict, List, Optional, Tuple, Union
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer

from dag_kv.core.block_manager import BlockManager, OffsetBlockTable
from dag_kv.core.lse_probe import LSEProbe
from dag_kv.core.rope_adjoint import compute_inv_freq, rotate_half
from dag_kv.core.sink_canonicalizer import CanonicalChunk, SinkCanonicalizer
from dag_kv.kernels import (
    _GLOBAL_COS_SIN_CACHE,
    adjoint_paged_attention,
    adjoint_prefill_attention,
    fused_kv_quant_write,
    sparse_bridge_attention,
)


class _TPRankLayer:
    """Lightweight weight shard of a single Transformer decoder layer on one TP rank."""

    __slots__ = (
        "device", "in_norm", "post_norm",
        "q_w", "q_b", "k_w", "k_b", "v_w", "v_b",
        "o_w", "o_b", "gate_w", "up_w", "down_w",
        "q_norm", "k_norm", "act_fn",
    )

    def __init__(self, layer: nn.Module, rank: int, tp_size: int, num_heads: int, num_kv_heads: int, head_dim: int, device: torch.device, dtype: torch.dtype):
        self.device = device
        attn = layer.self_attn
        mlp = layer.mlp

        h_r = num_heads // tp_size
        kvh_r = num_kv_heads // tp_size
        q_st, q_ed = rank * h_r * head_dim, (rank + 1) * h_r * head_dim
        kv_st, kv_ed = rank * kvh_r * head_dim, (rank + 1) * kvh_r * head_dim

        # Clone norm modules onto rank device
        self.in_norm = _clone_module_to(layer.input_layernorm, device, dtype)
        self.post_norm = _clone_module_to(layer.post_attention_layernorm, device, dtype)
        self.q_norm = _clone_module_to(attn.q_norm, device, dtype) if getattr(attn, "q_norm", None) is not None else None
        self.k_norm = _clone_module_to(attn.k_norm, device, dtype) if getattr(attn, "k_norm", None) is not None else None

        self.q_w = attn.q_proj.weight.detach()[q_st:q_ed, :].to(device=device, dtype=dtype).contiguous()
        self.q_b = attn.q_proj.bias.detach()[q_st:q_ed].to(device=device, dtype=dtype).contiguous() if attn.q_proj.bias is not None else None
        self.k_w = attn.k_proj.weight.detach()[kv_st:kv_ed, :].to(device=device, dtype=dtype).contiguous()
        self.k_b = attn.k_proj.bias.detach()[kv_st:kv_ed].to(device=device, dtype=dtype).contiguous() if attn.k_proj.bias is not None else None
        self.v_w = attn.v_proj.weight.detach()[kv_st:kv_ed, :].to(device=device, dtype=dtype).contiguous()
        self.v_b = attn.v_proj.bias.detach()[kv_st:kv_ed].to(device=device, dtype=dtype).contiguous() if attn.v_proj.bias is not None else None

        # Row-parallel o_proj (bias added only on rank 0 before/after all-reduce)
        self.o_w = attn.o_proj.weight.detach()[:, q_st:q_ed].to(device=device, dtype=dtype).contiguous()
        self.o_b = (attn.o_proj.bias.detach().to(device=device, dtype=dtype).contiguous() if (rank == 0 and attn.o_proj.bias is not None) else None)

        # Column-parallel SwiGLU gate/up + Row-parallel down_proj
        inter = mlp.gate_proj.weight.shape[0]
        assert inter % tp_size == 0, f"intermediate_size={inter} not divisible by tp_size={tp_size}"
        i_r = inter // tp_size
        i_st, i_ed = rank * i_r, (rank + 1) * i_r
        self.gate_w = mlp.gate_proj.weight.detach()[i_st:i_ed, :].to(device=device, dtype=dtype).contiguous()
        self.up_w = mlp.up_proj.weight.detach()[i_st:i_ed, :].to(device=device, dtype=dtype).contiguous()
        self.down_w = mlp.down_proj.weight.detach()[:, i_st:i_ed].to(device=device, dtype=dtype).contiguous()
        self.act_fn = getattr(mlp, "act_fn", F.silu)


def _clone_module_to(mod: nn.Module, device: torch.device, dtype: torch.dtype) -> nn.Module:
    import copy
    m = copy.deepcopy(mod).to(device=device, dtype=dtype).eval()
    return m


class TensorParallelDAGKVEngine:
    """In-Process Multi-GPU Tensor-Parallel DAG-KV Engine (`TP = 2, 4, 8`).

    Executes all TP ranks concurrently across per-GPU CUDA streams with exact
    cross-GPU `all_reduce_sum` after `o_proj` and `down_proj`, sharing synchronized
    paged physical block IDs while splitting KV heads `1/TP` per GPU.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        devices: Optional[List[Union[str, torch.device]]] = None,
        max_num_blocks: int = 1024,
        block_size: int = 16,
        quantization: str = "none",
        bridge_top_k: float = 0.04,
        bridge_strategy: str = "submodular",
        dtype: Optional[torch.dtype] = None,
        enable_lru: bool = True,
    ):
        if devices is None:
            n_gpu = torch.cuda.device_count()
            devices = [f"cuda:{i}" for i in range(max(1, n_gpu))] if n_gpu >= 2 else ["cpu"]
        self.devices: List[torch.device] = [torch.device(d) for d in devices]
        self.tp_size: int = len(self.devices)
        self.device: torch.device = self.devices[0]
        self.tokenizer = tokenizer
        self.config = model.config
        self.block_size = block_size
        self.quantization = quantization.lower()
        self.bridge_top_k = bridge_top_k
        self.bridge_strategy = bridge_strategy

        self.num_layers = self.config.num_hidden_layers
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = getattr(self.config, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(self.config, "head_dim", None) or (self.config.hidden_size // self.num_heads)
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_base = float(getattr(self.config, "rope_theta", 1000000.0) or 1000000.0)

        if self.num_heads % self.tp_size != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by tp_size ({self.tp_size})")
        if self.num_kv_heads % self.tp_size != 0:
            raise ValueError(f"num_kv_heads ({self.num_kv_heads}) must be divisible by tp_size ({self.tp_size})")

        self.heads_per_rank = self.num_heads // self.tp_size
        self.kv_heads_per_rank = self.num_kv_heads // self.tp_size

        first_param = next(model.parameters())
        self.dtype = dtype or first_param.dtype

        # Embed / final norm / lm_head placed on rank 0
        self.embed_tokens = _clone_module_to(model.get_input_embeddings(), self.device, self.dtype)
        self.final_norm = _clone_module_to(model.model.norm, self.device, self.dtype)
        self.lm_head = _clone_module_to(model.lm_head, self.device, self.dtype)

        # Shard every transformer layer horizontally across TP ranks
        self.rank_layers: List[List[_TPRankLayer]] = [[] for _ in range(self.tp_size)]
        for layer in model.model.layers:
            for r, dev in enumerate(self.devices):
                self.rank_layers[r].append(
                    _TPRankLayer(layer, r, self.tp_size, self.num_heads, self.num_kv_heads, self.head_dim, dev, self.dtype)
                )

        # Synchronized per-rank BlockManagers (each holds only KVH // TP heads!)
        rot_emb = getattr(getattr(model, "model", model), "rotary_emb", None)
        base_inv_freq = (
            rot_emb.inv_freq.detach().to(dtype=torch.float32)
            if (rot_emb is not None and hasattr(rot_emb, "inv_freq"))
            else compute_inv_freq(self.head_dim, base=self.rope_base)
        )
        self.block_managers: List[BlockManager] = []
        self.inv_freqs: List[torch.Tensor] = []
        self.streams: List[Optional[torch.cuda.Stream]] = []

        for r, dev in enumerate(self.devices):
            bm = BlockManager(
                num_layers=self.num_layers,
                num_kv_heads=self.kv_heads_per_rank,
                head_dim=self.head_dim,
                max_num_blocks=max_num_blocks,
                block_size=block_size,
                device=dev,
                dtype=self.dtype,
                quantization=self.quantization,
                enable_lru=enable_lru,
            )
            self.block_managers.append(bm)
            inv_f = base_inv_freq.to(dev)
            self.inv_freqs.append(inv_f)
            self.streams.append(torch.cuda.Stream(device=dev) if dev.type == "cuda" else None)

            if dev.type == "cuda":
                from dag_kv.kernels.triton_adjoint_paged_attn import get_cos_sin_cache
                cos_dt = self.dtype if self.dtype in (torch.float16, torch.bfloat16) else torch.float16
                get_cos_sin_cache(head_dim=self.head_dim, base=self.rope_base, max_delta=32768, device=dev, dtype=cos_dt, inv_freq=inv_f)

        self.block_manager = self.block_managers[0]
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

    def _all_reduce_sum(self, partials: List[torch.Tensor]) -> List[torch.Tensor]:
        """Exact cross-GPU sum all-reduce returning replicated results on every TP rank."""
        if self.tp_size == 1:
            return partials
        acc = partials[0].clone()
        for r in range(1, self.tp_size):
            acc.add_(partials[r].to(self.device))
        out = [acc]
        for r in range(1, self.tp_size):
            out.append(acc.to(self.devices[r], non_blocking=True))
        return out

    def _alloc_sync_block(self, is_canonical: bool, chunk_id: Optional[str] = None) -> int:
        pids = [bm.allocate_block(is_canonical=is_canonical, chunk_id=chunk_id) for bm in self.block_managers]
        assert len(set(pids)) == 1, f"TP BlockManagers drifted out of sync: {pids}"
        return pids[0]

    def free_sequence(self, table: OffsetBlockTable) -> None:
        for bm in self.block_managers:
            bm.free_sequence(table)

    def _sync_streams(self) -> None:
        for s in self.streams:
            if s is not None:
                s.synchronize()

    @torch.inference_mode()
    def prefill_canonical_chunk(
        self,
        content: Union[str, List[int], torch.Tensor],
        metadata: Optional[Dict] = None,
    ) -> CanonicalChunk:
        """Tensor-parallel isolated prefill across all TP GPUs simultaneously."""
        if isinstance(content, str):
            token_ids = torch.tensor(self.tokenizer.encode(content, add_special_tokens=False), dtype=torch.int64, device=self.device)
        elif isinstance(content, list):
            token_ids = torch.tensor(content, dtype=torch.int64, device=self.device)
        else:
            token_ids = content.to(self.device, dtype=torch.int64)
        if token_ids.dim() > 1:
            token_ids = token_ids.squeeze()

        chunk_hash = self.canonicalizer.compute_chunk_hash(token_ids)
        if chunk_hash in self._chunk_cache and chunk_hash in self.block_manager.canonical_registry:
            for bm in self.block_managers:
                bm.touch(chunk_hash)
            return self._chunk_cache[chunk_hash]

        input_ids, _, _ = self.canonicalizer.prepare_prefill_input(token_ids, device=self.device)
        total_len = input_ids.shape[-1]
        s_len = self._num_sink
        payload_len = total_len - s_len
        num_blocks = (payload_len + self.block_size - 1) // self.block_size
        gqa = self.heads_per_rank // self.kv_heads_per_rank
        l1_idx = min(1, self.num_layers - 1)

        # Precompute RoPE cos/sin per rank
        cos_r, sin_r = [], []
        for r, dev in enumerate(self.devices):
            pos_f = torch.arange(total_len, dtype=torch.float32, device=dev)
            ang = torch.cat([pos_f.unsqueeze(-1) * self.inv_freqs[r].unsqueeze(0)] * 2, dim=-1)
            cos_r.append(torch.cos(ang).to(self.dtype).view(1, 1, total_len, self.head_dim))
            sin_r.append(torch.sin(ang).to(self.dtype).view(1, 1, total_len, self.head_dim))

        h0 = self.embed_tokens(input_ids).to(self.dtype)
        h_ranks = [h0 if r == 0 else h0.to(self.devices[r], non_blocking=True) for r in range(self.tp_size)]

        k_per_rank: List[List[torch.Tensor]] = [[] for _ in range(self.tp_size)]
        v_per_rank: List[List[torch.Tensor]] = [[] for _ in range(self.tp_size)]
        q1_parts: List[torch.Tensor] = []
        k1_parts: List[torch.Tensor] = []

        for l_idx in range(self.num_layers):
            attn_partials: List[torch.Tensor] = [None] * self.tp_size  # type: ignore[list-item]
            for r in range(self.tp_size):
                rl = self.rank_layers[r][l_idx]
                s = self.streams[r]
                ctx = torch.cuda.stream(s) if s is not None else _nullcontext()
                with ctx:
                    hn = rl.in_norm(h_ranks[r])
                    q = F.linear(hn, rl.q_w, rl.q_b).view(1, total_len, self.heads_per_rank, self.head_dim).transpose(1, 2)
                    k = F.linear(hn, rl.k_w, rl.k_b).view(1, total_len, self.kv_heads_per_rank, self.head_dim).transpose(1, 2)
                    v = F.linear(hn, rl.v_w, rl.v_b).view(1, total_len, self.kv_heads_per_rank, self.head_dim).transpose(1, 2)
                    if rl.q_norm is not None:
                        q = rl.q_norm(q)
                    if rl.k_norm is not None:
                        k = rl.k_norm(k)
                    q_rot = (q * cos_r[r]) + (rotate_half(q) * sin_r[r])
                    k_rot = (k * cos_r[r]) + (rotate_half(k) * sin_r[r])

                    k_per_rank[r].append(k_rot.squeeze(0))
                    v_per_rank[r].append(v.squeeze(0))
                    if l_idx == l1_idx:
                        q1_parts.append(q_rot.squeeze(0).to(self.device))
                        k1_parts.append(k_rot.squeeze(0).to(self.device))

                    k_e = k_rot.repeat_interleave(gqa, dim=1) if gqa > 1 else k_rot
                    v_e = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
                    a_out = F.scaled_dot_product_attention(q_rot, k_e, v_e, is_causal=True, scale=self.sm_scale)
                    a_out = a_out.transpose(1, 2).reshape(1, total_len, -1)
                    attn_partials[r] = F.linear(a_out, rl.o_w, rl.o_b)
            self._sync_streams()
            attn_summed = self._all_reduce_sum(attn_partials)
            h_mid = [h_ranks[r] + attn_summed[r] for r in range(self.tp_size)]

            mlp_partials: List[torch.Tensor] = [None] * self.tp_size  # type: ignore[list-item]
            for r in range(self.tp_size):
                rl = self.rank_layers[r][l_idx]
                s = self.streams[r]
                ctx = torch.cuda.stream(s) if s is not None else _nullcontext()
                with ctx:
                    hm = rl.post_norm(h_mid[r])
                    gate = rl.act_fn(F.linear(hm, rl.gate_w))
                    up = F.linear(hm, rl.up_w)
                    mlp_partials[r] = F.linear(gate * up, rl.down_w)
            self._sync_streams()
            mlp_summed = self._all_reduce_sum(mlp_partials)
            h_ranks = [h_mid[r] + mlp_summed[r] for r in range(self.tp_size)]

        # Initialize synchronized canonical sink block once across all TP ranks
        if self._sink_phys_block is None:
            sink_pid = self._alloc_sync_block(is_canonical=True, chunk_id="__canonical_sink__")
            for r, bm in enumerate(self.block_managers):
                sk = torch.stack([k[:, :s_len, :] for k in k_per_rank[r]], dim=0)
                sv = torch.stack([v[:, :s_len, :] for v in v_per_rank[r]], dim=0)
                kq, vq, ks, vs = bm._quantize_kv(sk, sv)
                bm.k_pool[sink_pid, :, :, :s_len, :] = kq
                bm.v_pool[sink_pid, :, :, :s_len, :] = vq
                if bm.k_scale_pool is not None and ks is not None and vs is not None:
                    bm.k_scale_pool[sink_pid, :, :, :s_len, :] = ks.to(bm.k_scale_pool.dtype)
                    bm.v_scale_pool[sink_pid, :, :, :s_len, :] = vs.to(bm.v_scale_pool.dtype)
            self._sink_phys_block = sink_pid

        # Scatter canonical KV shards into each rank's local BlockManager
        phys_ids = [self._alloc_sync_block(is_canonical=True, chunk_id=chunk_hash) for _ in range(num_blocks)]
        now_ts = time.time()
        for r, bm in enumerate(self.block_managers):
            k_all = torch.stack([k[:, s_len:, :] for k in k_per_rank[r]], dim=0)
            v_all = torch.stack([v[:, s_len:, :] for v in v_per_rank[r]], dim=0)
            kq, vq, ks, vs = bm._quantize_kv(k_all, v_all)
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

        # Reconstruct full Layer-1 Q1 & K1 on rank 0 for exact LSE probing
        q1_full = torch.cat(q1_parts, dim=0)
        k1_full = torch.cat(k1_parts, dim=0)
        k1_exp = k1_full.repeat_interleave(self.num_heads // self.num_kv_heads, dim=0) if self.num_heads != self.num_kv_heads else k1_full
        cmask = torch.triu(torch.full((total_len, total_len), float("-inf"), device=self.device), diagonal=1).unsqueeze(0)
        lse_l1 = torch.logsumexp(torch.matmul(q1_full.float(), k1_exp.float().transpose(-1, -2)) * self.sm_scale + cmask, dim=-1)[:, s_len:]

        chunk = CanonicalChunk(
            chunk_id=chunk_hash,
            token_ids=token_ids.detach().cpu(),
            k_cache=None,
            v_cache=None,
            lse_local=None,
            canonical_positions=torch.arange(s_len, s_len + payload_len, dtype=torch.long),
            length=payload_len,
            metadata=metadata or {},
            q_probe=q1_full[:, s_len:, :].detach(),
            k_probe=k1_full[:, s_len:, :].detach(),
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
        seq_id: str = "tp_seq",
    ) -> Tuple[OffsetBlockTable, List[int]]:
        table = OffsetBlockTable(seq_id=seq_id, block_size=self.block_size)
        global_pos = self._num_sink if self._sink_phys_block is not None else 0
        all_tokens = list(self.canonicalizer.sink_token_ids) if self._sink_phys_block is not None else []

        if self._sink_phys_block is not None:
            for bm in self.block_managers:
                bm.physical_metadata[self._sink_phys_block].ref_count += 1
            table.append_block(self._sink_phys_block, delta=0, is_cow_shadow=False, valid_tokens=self._num_sink)

        for chunk in chunks:
            delta = global_pos - self._num_sink
            phys_ids = self.block_manager.canonical_registry[chunk.chunk_id]
            for bm in self.block_managers:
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

    @torch.inference_mode()
    def batched_append_and_decode(
        self,
        tables: List[OffsetBlockTable],
        token_ids: List[int],
        current_positions: List[int],
    ) -> torch.Tensor:
        """Executes one Tensor-Parallel decode step simultaneously across all TP GPUs."""
        B = len(tables)
        phys_list, slot_list = [], []
        for table in tables:
            if len(table.blocks) == 0 or table.blocks[-1].valid_tokens == self.block_size or not table.blocks[-1].is_cow_shadow or table.blocks[-1].delta != 0:
                pid = self._alloc_sync_block(is_canonical=False)
                table.append_block(physical_idx=pid, delta=0, valid_tokens=1, is_cow_shadow=True)
                slot_list.append(0)
                phys_list.append(pid)
            else:
                last_blk = table.blocks[-1]
                phys_list.append(last_blk.physical_idx)
                slot_list.append(last_blk.valid_tokens)
                last_blk.valid_tokens += 1

        max_blks = max(len(t.blocks) for t in tables)
        bt0 = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        ot0 = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        bs0 = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        vl0 = torch.zeros((B, max_blks), dtype=torch.int32, device=self.device)
        sl0 = torch.zeros((B,), dtype=torch.int32, device=self.device)
        for i, t in enumerate(tables):
            nb = len(t.blocks)
            bt0[i, :nb] = t.get_physical_indices(device=self.device)
            ot0[i, :nb] = t.get_deltas(device=self.device)
            bs0[i, :nb] = t.get_block_starts(device=self.device)
            vl0[i, :nb] = t.get_valid_tokens(device=self.device)
            sl0[i] = current_positions[i] + 1

        phys0 = torch.tensor(phys_list, dtype=torch.long, device=self.device)
        slots0 = torch.tensor(slot_list, dtype=torch.long, device=self.device)
        pos0 = torch.tensor(current_positions, dtype=torch.float32, device=self.device)

        meta_r = []
        for r, dev in enumerate(self.devices):
            pos_d = pos0 if r == 0 else pos0.to(dev, non_blocking=True)
            ang = torch.cat([pos_d.unsqueeze(-1) * self.inv_freqs[r].unsqueeze(0)] * 2, dim=-1)
            meta_r.append({
                "bt": bt0 if r == 0 else bt0.to(dev, non_blocking=True),
                "ot": ot0 if r == 0 else ot0.to(dev, non_blocking=True),
                "bs": bs0 if r == 0 else bs0.to(dev, non_blocking=True),
                "vl": vl0 if r == 0 else vl0.to(dev, non_blocking=True),
                "sl": sl0 if r == 0 else sl0.to(dev, non_blocking=True),
                "phys": phys0 if r == 0 else phys0.to(dev, non_blocking=True),
                "slots": slots0 if r == 0 else slots0.to(dev, non_blocking=True),
                "cos": torch.cos(ang).to(self.dtype).view(B, 1, 1, self.head_dim),
                "sin": torch.sin(ang).to(self.dtype).view(B, 1, 1, self.head_dim),
            })

        inp0 = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(1)
        h0 = self.embed_tokens(inp0).to(self.dtype)
        h_ranks = [h0 if r == 0 else h0.to(self.devices[r], non_blocking=True) for r in range(self.tp_size)]

        for l_idx in range(self.num_layers):
            attn_partials: List[torch.Tensor] = [None] * self.tp_size  # type: ignore[list-item]
            for r in range(self.tp_size):
                rl = self.rank_layers[r][l_idx]
                bm = self.block_managers[r]
                mr = meta_r[r]
                s = self.streams[r]
                ctx = torch.cuda.stream(s) if s is not None else _nullcontext()
                with ctx:
                    hn = rl.in_norm(h_ranks[r])
                    q = F.linear(hn, rl.q_w, rl.q_b).view(B, 1, self.heads_per_rank, self.head_dim).transpose(1, 2)
                    k = F.linear(hn, rl.k_w, rl.k_b).view(B, 1, self.kv_heads_per_rank, self.head_dim).transpose(1, 2)
                    v = F.linear(hn, rl.v_w, rl.v_b).view(B, 1, self.kv_heads_per_rank, self.head_dim).transpose(1, 2)
                    if rl.q_norm is not None:
                        q = rl.q_norm(q)
                    if rl.k_norm is not None:
                        k = rl.k_norm(k)
                    q_rot = (q * mr["cos"]) + (rotate_half(q) * mr["sin"])
                    k_rot = (k * mr["cos"]) + (rotate_half(k) * mr["sin"])

                    k_w = k_rot.squeeze(2).contiguous()
                    v_w = v.squeeze(2).contiguous()
                    if bm.quantization in ("fp8", "int8", "k8v4", "int4"):
                        ks_l = bm.k_scale_pool[:, l_idx]
                        vs_l = bm.v_scale_pool[:, l_idx]
                        fused_kv_quant_write(k_w, v_w, bm.k_pool[:, l_idx], bm.v_pool[:, l_idx], ks_l, vs_l, mr["phys"], mr["slots"], bm.quantization)
                    else:
                        bm.k_pool[mr["phys"], l_idx, :, mr["slots"], :] = k_w
                        bm.v_pool[mr["phys"], l_idx, :, mr["slots"], :] = v_w
                        ks_l, vs_l = None, None

                    a_out = adjoint_paged_attention(
                        q=q_rot, k_pool=bm.k_pool[:, l_idx], v_pool=bm.v_pool[:, l_idx],
                        block_tables=mr["bt"], offset_tables=mr["ot"], seq_lens=mr["sl"],
                        sm_scale=self.sm_scale, base=self.rope_base,
                        block_start_tables=mr["bs"], valid_lens_tables=mr["vl"],
                        k_scales=ks_l, v_scales=vs_l, inv_freq=self.inv_freqs[r],
                    )
                    a_out = a_out.transpose(1, 2).reshape(B, 1, -1)
                    attn_partials[r] = F.linear(a_out, rl.o_w, rl.o_b)
            self._sync_streams()
            attn_summed = self._all_reduce_sum(attn_partials)
            h_mid = [h_ranks[r] + attn_summed[r] for r in range(self.tp_size)]

            mlp_partials: List[torch.Tensor] = [None] * self.tp_size  # type: ignore[list-item]
            for r in range(self.tp_size):
                rl = self.rank_layers[r][l_idx]
                s = self.streams[r]
                ctx = torch.cuda.stream(s) if s is not None else _nullcontext()
                with ctx:
                    hm = rl.post_norm(h_mid[r])
                    mlp_partials[r] = F.linear(rl.act_fn(F.linear(hm, rl.gate_w)) * F.linear(hm, rl.up_w), rl.down_w)
            self._sync_streams()
            mlp_summed = self._all_reduce_sum(mlp_partials)
            h_ranks = [h_mid[r] + mlp_summed[r] for r in range(self.tp_size)]

        return self.lm_head(self.final_norm(h_ranks[0])).squeeze(1)

    @torch.inference_mode()
    def append_and_decode(self, table: OffsetBlockTable, token_id: int, current_pos: int) -> torch.Tensor:
        return self.batched_append_and_decode([table], [token_id], [current_pos]).squeeze(0)

    @torch.inference_mode()
    def append_and_prefill_tokens(
        self, table: OffsetBlockTable, token_ids: List[int], start_pos: int
    ) -> torch.Tensor:
        """Appends a multi-token suffix across TP ranks and returns the final token's logits."""
        logits = None
        for idx, tid in enumerate(token_ids):
            logits = self.append_and_decode(table, int(tid), start_pos + idx)
        if logits is None:
            raise ValueError("token_ids must be non-empty")
        return logits


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
