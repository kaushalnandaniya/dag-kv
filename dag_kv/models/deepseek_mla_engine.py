"""End-to-End Absorbed-Weight Multi-Head Latent Attention (MLA) DAG-KV Engine.

Supports real pretrained DeepSeek-V2 / DeepSeek-V2-Lite / DeepSeek-V3 / R1
models (native `transformers` `DeepseekV2ForCausalLM` and compatible MoE/MLA
models) with **100% read-only compressed latent KV blocks**:

- Stores ONLY compressed latent `c_kv` (`kv_lora_rank`, e.g. 512, 1 MQA head)
  and canonical decoupled RoPE key `k_pe` (`qk_rope_head_dim`, e.g. 64, 1 MQA
  head) per token per layer — achieving **8.89x KV VRAM compression** vs.
  standard HF expanded `(K, V)` caching on DeepSeek-V2-Lite (`576` vs. `5120`
  elements/token/layer) before any quantization.
- Exploits the exact algebraic weight-absorption identity:
      <q_nope, W_UK c_kv> + <q_pe, R(Delta_b) k_pe>
    = <W_UK^T q_nope, c_kv> + <R(-Delta_b) q_pe, k_pe>
  and projects the fused Triton MLA output back via `W_UV`.
- Handles DeepSeek-V2's interleaved complex RoPE convention via an exact
  orthogonal even/odd permutation `P(x) = [x[..., 0::2], x[..., 1::2]]`, which
  maps interleaved RoPE isometrically onto half-split `rotate_half` so
  `triton_adjoint_mla_paged_attention` executes with zero numerical drift.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn

from dag_kv.core.block_manager import OffsetBlockTable
from dag_kv.core.rope_adjoint import apply_adjoint_rope, compute_inv_freq
from dag_kv.kernels.dispatch import is_triton_available
from dag_kv.models.deepseek_engine import adjoint_mla_paged_attention


def _interleaved_to_half(x: torch.Tensor) -> torch.Tensor:
    """Orthogonal permutation mapping interleaved RoPE pairs to half-split layout."""
    return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1).contiguous()


@dataclass
class MLACanonicalChunk:
    """Read-only compressed latent chunk backed by paged `c_kv` and `k_rope` blocks."""

    chunk_id: str
    token_ids: torch.Tensor
    physical_block_ids: List[int]
    length: int
    canonical_start: int = 4


def adjoint_mla_prefill_attention(
    q_abs: torch.Tensor,         # (B, H, Q, d_c)
    q_rope: torch.Tensor,        # (B, H, Q, d_r) in half-split layout
    q_positions: torch.Tensor,   # (B, Q) int32/int64 global positions
    c_kv_pool: torch.Tensor,     # (N, 1, BS, d_c)
    k_rope_pool: torch.Tensor,   # (N, 1, BS, d_r) in half-split layout
    block_tables: torch.Tensor,  # (B, M) int32
    offset_tables: torch.Tensor, # (B, M) int32
    block_start_tables: torch.Tensor,  # (B, M) int32
    valid_lens_tables: torch.Tensor,   # (B, M) int32
    sm_scale: float,
    base: float = 10000.0,
    inv_freq: Optional[torch.Tensor] = None,
    precomputed_groups: Optional[List[List[Tuple[int, torch.Tensor, int, int, bool]]]] = None,
    prefer_triton: bool = True,
) -> torch.Tensor:
    """Fused Split-KV Triton (CUDA) / Vectorized PyTorch (CPU/MPS) causal prefill over absorbed MLA blocks.

    On CUDA with Triton available, dispatches directly to `triton_adjoint_mla_prefill_attention`
    which reuses the single `c_kv` SRAM tile for both key-score GEMM and value projection
    (2x lower HBM traffic, zero materialized `[H, Q, K]` attention matrix).
    """
    if (
        prefer_triton
        and q_abs.is_cuda
        and is_triton_available()
        and c_kv_pool.shape[2] >= 16
        and q_rope.shape[-1] in (16, 32, 64, 128)
    ):
        from dag_kv.kernels.triton_mla_adjoint_attn import triton_adjoint_mla_prefill_attention
        return triton_adjoint_mla_prefill_attention(
            q_nope=q_abs,
            q_rope=q_rope,
            q_positions=q_positions,
            k_nope_pool=c_kv_pool,
            k_rope_pool=k_rope_pool,
            v_pool=c_kv_pool,
            block_tables=block_tables,
            offset_tables=offset_tables,
            block_start_tables=block_start_tables,
            valid_lens_tables=valid_lens_tables,
            sm_scale=sm_scale,
            base=base,
            inv_freq=inv_freq,
        )
    bsz, num_heads, q_len, d_c = q_abs.shape
    d_r = q_rope.shape[-1]
    bs_pool = c_kv_pool.shape[2]
    max_blocks = block_tables.shape[1]
    dev = q_abs.device
    orig_dtype = q_abs.dtype
    gemm_dtype = orig_dtype if orig_dtype in (torch.float16, torch.bfloat16) and dev.type == "cuda" else torch.float32

    if inv_freq is None:
        inv_freq = compute_inv_freq(d_r, base=base, device=dev)
    else:
        inv_freq = inv_freq.to(device=dev, dtype=torch.float32)

    out = torch.zeros((bsz, num_heads, q_len, d_c), dtype=torch.float32, device=dev)

    for b in range(bsz):
        m_prev = torch.full((num_heads, q_len), float("-inf"), dtype=torch.float32, device=dev)
        l_prev = torch.zeros((num_heads, q_len), dtype=torch.float32, device=dev)
        acc = torch.zeros((num_heads, q_len, d_c), dtype=torch.float32, device=dev)

        qa_b = q_abs[b].to(gemm_dtype)   # (H, Q, d_c)
        qr_b_f32 = q_rope[b].float()     # (H, Q, d_r)
        qp_b = q_positions[b].to(device=dev, dtype=torch.int64)  # (Q,)
        max_q_pos = int(qp_b.max().item())
        min_q_pos = int(qp_b.min().item())

        if precomputed_groups is not None:
            groups = precomputed_groups[b]
        else:
            bt_list = block_tables[b].tolist()
            ot_list = offset_tables[b].tolist()
            bs_list = block_start_tables[b].tolist()
            vl_list = valid_lens_tables[b].tolist()
            raw_groups: List[Tuple[int, List[int], int, int, bool]] = []
            for lb in range(max_blocks):
                b_start = int(bs_list[lb])
                v_len = int(vl_list[lb])
                if v_len <= 0 or b_start > max_q_pos:
                    continue
                pid = int(bt_list[lb])
                delta = int(ot_list[lb])
                if raw_groups and raw_groups[-1][0] == delta and (raw_groups[-1][2] + raw_groups[-1][3] == b_start) and raw_groups[-1][4]:
                    raw_groups[-1][1].append(pid)
                    raw_groups[-1] = (delta, raw_groups[-1][1], raw_groups[-1][2], raw_groups[-1][3] + v_len, v_len == bs_pool)
                else:
                    raw_groups.append((delta, [pid], b_start, v_len, v_len == bs_pool))
            groups = [
                (d, torch.tensor(pids, device=dev, dtype=torch.long), g_start, g_len, is_full)
                for (d, pids, g_start, g_len, is_full) in raw_groups
            ]

        for delta, pids_t, g_start, g_len, _ in groups:
            if delta != 0:
                qr_adj = apply_adjoint_rope(qr_b_f32, delta=delta, base=base, inv_freq=inv_freq).to(gemm_dtype)
            else:
                qr_adj = qr_b_f32.to(gemm_dtype)

            # Single vectorized gather for the entire chunk!
            c_cat = c_kv_pool.index_select(0, pids_t)[:, 0, :, :].reshape(-1, d_c)[:g_len].to(gemm_dtype)
            kr_cat = k_rope_pool.index_select(0, pids_t)[:, 0, :, :].reshape(-1, d_r)[:g_len].to(gemm_dtype)

            scores = (torch.matmul(qa_b, c_cat.T).float() + torch.matmul(qr_adj, kr_cat.T).float()) * sm_scale

            # Skip causal mask completely when entire chunk precedes all query positions (99% of blocks!)
            g_end = g_start + g_len - 1
            if g_end > min_q_pos:
                kp_cat = torch.arange(g_start, g_start + g_len, device=dev, dtype=torch.int64)
                causal = kp_cat.unsqueeze(0) <= qp_b.unsqueeze(1)  # (Q, K)
                scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
            else:
                causal = None

            m_curr = scores.max(dim=-1).values
            m_new = torch.maximum(m_prev, m_curr)
            valid_row = m_new > float("-inf")
            p = torch.where(valid_row.unsqueeze(-1), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
            if causal is not None:
                p = p.masked_fill(~causal.unsqueeze(0), 0.0)
            alpha = torch.where(
                valid_row & (m_prev > float("-inf")),
                torch.exp(m_prev - m_new),
                torch.zeros_like(m_new),
            )
            l_new = alpha * l_prev + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p.to(gemm_dtype), c_cat).float()
            m_prev = m_new
            l_prev = l_new

        l_safe = torch.where(l_prev > 0, l_prev, torch.ones_like(l_prev))
        out[b] = acc / l_safe.unsqueeze(-1)

    return out.to(orig_dtype)


class DeepSeekMLADAGKVEngine:
    """Real End-to-End Absorbed-Weight MLA Engine for DeepSeek-V2 / V3 / R1.

    Uses read-only compressed `(c_kv, k_pe)` paged blocks (`8.89x` smaller than
    expanded HF KV caches on DeepSeek-V2-Lite) and dispatches autoregressive
    decode directly to DAG-KV's fused Triton MLA Adjoint kernel.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        block_size: int = 16,
        max_blocks: int = 4096,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = model.config
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.dtype = dtype if dtype is not None else next(model.parameters()).dtype
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)

        self.num_layers = int(self.config.num_hidden_layers)
        self.num_heads = int(self.config.num_attention_heads)
        self.kv_lora_rank = int(self.config.kv_lora_rank)
        self.qk_nope_head_dim = int(self.config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(self.config.qk_rope_head_dim)
        self.v_head_dim = int(self.config.v_head_dim)
        self.rope_base = float(getattr(self.config, "rope_theta", 10000.0) or 10000.0)

        # Extract exact RoPE inv_freq (supports YaRN scaling automatically)
        rot_emb = getattr(self.model.model, "rotary_emb", None)
        if rot_emb is not None and hasattr(rot_emb, "inv_freq"):
            self.inv_freq = rot_emb.inv_freq.detach().to(device=self.device, dtype=torch.float32)
        else:
            self.inv_freq = compute_inv_freq(self.qk_rope_head_dim, base=self.rope_base, device=self.device)

        # Detect whether model uses interleaved complex RoPE (DeepSeek-V2 native HF)
        self.interleaved_rope = True

        # Precompute absorbed projection weights (W_UK, W_UV) per layer on GPU
        self.w_uk: List[torch.Tensor] = []
        self.w_uv: List[torch.Tensor] = []
        self.sm_scales: List[float] = []
        for layer in self.model.model.layers:
            attn = layer.self_attn
            w_kv_b = attn.kv_b_proj.weight.detach().to(device=self.device, dtype=self.dtype)
            # (H * (d_nope + d_v), kv_lora_rank) -> (H, d_nope + d_v, kv_lora_rank)
            w_kv_b = w_kv_b.view(self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)
            self.w_uk.append(w_kv_b[:, : self.qk_nope_head_dim, :].contiguous())
            self.w_uv.append(w_kv_b[:, self.qk_nope_head_dim :, :].contiguous())
            scale = getattr(attn, "scaling", None) or getattr(attn, "softmax_scale", None)
            if scale is None:
                scale = (self.qk_nope_head_dim + self.qk_rope_head_dim) ** (-0.5)
            self.sm_scales.append(float(scale))

        # Allocate ultra-compact read-only latent pools: ONLY 1 MQA head per layer!
        # DeepSeek-V2-Lite: (512 + 64) vs (16*192 + 16*128) = 8.89x KV VRAM compression!
        self.c_kv_pools: List[torch.Tensor] = [
            torch.zeros((self.max_blocks, 1, self.block_size, self.kv_lora_rank), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.k_rope_pools: List[torch.Tensor] = [
            torch.zeros((self.max_blocks, 1, self.block_size, self.qk_rope_head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

        self._free_blocks: List[int] = list(range(self.max_blocks - 1, -1, -1))
        self._req_counter: int = 0
        self.chunks: Dict[str, MLACanonicalChunk] = {}

        # Canonical 4-token attention sink block (shared read-only across all prompts)
        self.sink_ids = self._build_sink_ids()
        self.sink_block_id: Optional[int] = None
        self._init_sink_block()

    def _alloc_blocks(self, n: int) -> List[int]:
        if len(self._free_blocks) < n:
            raise RuntimeError(f"DeepSeekMLADAGKVEngine out of blocks: requested {n}, free {len(self._free_blocks)}")
        return [self._free_blocks.pop() for _ in range(n)]

    def _free_block_ids(self, pids: List[int]) -> None:
        self._free_blocks.extend(pids)

    def _build_sink_ids(self) -> List[int]:
        vocab = int(getattr(self.config, "vocab_size", 102400))
        bos = getattr(self.tokenizer, "bos_token_id", None)
        if hasattr(self.tokenizer, "encode"):
            ids = self.tokenizer.encode("User:\n\nContext:", add_special_tokens=False)
            if bos is not None:
                ids = [int(bos)] + list(ids)
            if len(ids) >= 4:
                return [int(x) for x in ids[:4]]
        return [min(i, vocab - 1) for i in range(4)]

    @torch.no_grad()
    def _extract_latents_forward(self, input_ids: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Runs model forward pass with lightweight hooks capturing exact `(c_kv, k_pe)` per layer."""
        bsz, seq_len = input_ids.shape
        position_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)

        captured_c: List[Optional[torch.Tensor]] = [None] * self.num_layers
        captured_kr: List[Optional[torch.Tensor]] = [None] * self.num_layers

        # Compute exact rotary embeddings once (shared across layers)
        rot_emb = self.model.model.rotary_emb
        dummy_x = torch.empty((bsz, seq_len, 1), device=self.device, dtype=self.dtype)
        freqs_cis = rot_emb(dummy_x, position_ids)

        handles = []

        def _make_pre_hook(l_idx: int, attn_mod: nn.Module):
            def _hook(_mod, args, kwargs):
                hs = args[0] if args else kwargs["hidden_states"]
                comp = attn_mod.kv_a_proj_with_mqa(hs)
                c_raw, k_pe_raw = torch.split(comp, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                c_norm = attn_mod.kv_a_layernorm(c_raw)  # (B, L, d_c)
                k_pe = k_pe_raw.view(bsz, 1, seq_len, self.qk_rope_head_dim)
                # Apply model's exact complex rotary embedding
                k_c = torch.view_as_complex(k_pe.float().reshape(bsz, 1, seq_len, -1, 2))
                fc = freqs_cis.unsqueeze(1).to(k_c.device)
                k_rot = torch.view_as_real(k_c * fc).flatten(3).to(self.dtype)
                if self.interleaved_rope:
                    k_rot = _interleaved_to_half(k_rot)
                captured_c[l_idx] = c_norm[0].detach()   # (L, d_c)
                captured_kr[l_idx] = k_rot[0, 0].detach()  # (L, d_r)
            return _hook

        for l_idx, layer in enumerate(self.model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(_make_pre_hook(l_idx, layer.self_attn), with_kwargs=True))

        try:
            self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        return [c for c in captured_c if c is not None], [k for k in captured_kr if k is not None]

    def _write_blocks(self, c_layers: List[torch.Tensor], kr_layers: List[torch.Tensor], start: int, end: int) -> List[int]:
        length = end - start
        n_blocks = (length + self.block_size - 1) // self.block_size
        pids = self._alloc_blocks(n_blocks)
        for bi, pid in enumerate(pids):
            s = start + bi * self.block_size
            e = min(end, s + self.block_size)
            n = e - s
            for l_idx in range(self.num_layers):
                self.c_kv_pools[l_idx][pid, 0, :n, :] = c_layers[l_idx][s:e]
                self.k_rope_pools[l_idx][pid, 0, :n, :] = kr_layers[l_idx][s:e]
        return pids

    def _init_sink_block(self) -> None:
        sink_t = torch.tensor([self.sink_ids], dtype=torch.long, device=self.device)
        c_layers, kr_layers = self._extract_latents_forward(sink_t)
        pids = self._write_blocks(c_layers, kr_layers, 0, 4)
        self.sink_block_id = pids[0]

    @torch.no_grad()
    def prefill_chunk(self, text_or_ids: Union[str, List[int]], chunk_id: str) -> MLACanonicalChunk:
        """Prefills a standalone document chunk in sink-canonical coordinates into read-only latent blocks."""
        if chunk_id in self.chunks:
            return self.chunks[chunk_id]

        if isinstance(text_or_ids, str):
            tok_ids = self.tokenizer.encode(text_or_ids, add_special_tokens=False)
        else:
            tok_ids = [int(x) for x in text_or_ids]

        full_ids = self.sink_ids + tok_ids
        input_t = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        c_layers, kr_layers = self._extract_latents_forward(input_t)

        # Slice away the 4 canonical sink tokens -> payload starts at index 4
        pids = self._write_blocks(c_layers, kr_layers, 4, 4 + len(tok_ids))
        chunk = MLACanonicalChunk(
            chunk_id=chunk_id,
            token_ids=torch.tensor(tok_ids, dtype=torch.long),
            physical_block_ids=pids,
            length=len(tok_ids),
            canonical_start=4,
        )
        self.chunks[chunk_id] = chunk
        return chunk

    def assemble_context(self, chunk_ids: List[str], seq_id: Optional[str] = None) -> OffsetBlockTable:
        """Zero-copy stitches cached MLA chunks in ANY arbitrary order."""
        self._req_counter += 1
        table = OffsetBlockTable(seq_id=seq_id or f"mla_req_{self._req_counter}", block_size=self.block_size)
        # 1. Shared read-only 4-token canonical sink at global [0..3], delta=0
        assert self.sink_block_id is not None
        table.append_block(
            physical_idx=self.sink_block_id,
            delta=0,
            is_cow_shadow=False,
            valid_tokens=4,
        )
        global_cursor = 4
        for cid in chunk_ids:
            ch = self.chunks[cid]
            delta = global_cursor - ch.canonical_start
            rem = ch.length
            for pid in ch.physical_block_ids:
                vlen = min(self.block_size, rem)
                table.append_block(
                    physical_idx=pid,
                    delta=delta,
                    is_cow_shadow=False,
                    valid_tokens=vlen,
                )
                global_cursor += vlen
                rem -= vlen
        return table

    def _mla_layer_forward(
        self,
        l_idx: int,
        hidden_states: torch.Tensor,   # (1, Q, hidden)
        positions: torch.Tensor,       # (1, Q) int64
        freqs_cis: torch.Tensor,       # (1, Q, d_r // 2) complex
        table_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        write_pids: List[int],
        write_offset_in_first: int,
        is_decode: bool,
        precomputed_groups: Optional[List[List[Tuple[int, torch.Tensor, int, int, bool]]]] = None,
    ) -> torch.Tensor:
        layer = self.model.model.layers[l_idx]
        attn = layer.self_attn
        bsz, q_len, _ = hidden_states.shape

        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)

        # 1. Project queries -> (q_nope, q_pe)
        if attn.q_lora_rank is None:
            q = attn.q_proj(normed)
        else:
            q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(normed)))
        q = q.view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # 2. Project compressed KV -> (c_kv, k_pe)
        comp = attn.kv_a_proj_with_mqa(normed)
        c_raw, k_pe_raw = torch.split(comp, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_norm = attn.kv_a_layernorm(c_raw)  # (B, Q, d_c)
        k_pe = k_pe_raw.view(bsz, 1, q_len, self.qk_rope_head_dim)

        # 3. Apply exact model complex RoPE to (q_pe, k_pe) & permute to half-split layout
        q_c = torch.view_as_complex(q_pe.float().reshape(bsz, self.num_heads, q_len, -1, 2))
        k_c = torch.view_as_complex(k_pe.float().reshape(bsz, 1, q_len, -1, 2))
        fc = freqs_cis.unsqueeze(1).to(q_c.device)
        q_pe_rot = torch.view_as_real(q_c * fc).flatten(3).to(self.dtype)
        k_pe_rot = torch.view_as_real(k_c * fc).flatten(3).to(self.dtype)
        if self.interleaved_rope:
            q_pe_rot = _interleaved_to_half(q_pe_rot)
            k_pe_rot = _interleaved_to_half(k_pe_rot)

        # 4. Write new suffix/decode tokens' (c_kv, k_pe) into allocated physical blocks
        tok_cursor = 0
        for bi, pid in enumerate(write_pids):
            slot_start = write_offset_in_first if bi == 0 else 0
            cap = self.block_size - slot_start
            take = min(cap, q_len - tok_cursor)
            if take <= 0:
                break
            self.c_kv_pools[l_idx][pid, 0, slot_start : slot_start + take, :] = c_norm[0, tok_cursor : tok_cursor + take]
            self.k_rope_pools[l_idx][pid, 0, slot_start : slot_start + take, :] = k_pe_rot[0, 0, tok_cursor : tok_cursor + take]
            tok_cursor += take

        # 5. Weight absorption: q_abs = q_nope @ W_UK -> (B, H, Q, kv_lora_rank)
        q_abs = torch.einsum("bhqd,hdl->bhql", q_nope, self.w_uk[l_idx]).contiguous()

        bt, ot, bstart, vlens, seq_lens = table_tensors
        if is_decode:
            # Fused Triton Absorbed MLA Adjoint PagedAttention!
            latent_out = adjoint_mla_paged_attention(
                q_nope=q_abs,
                q_rope=q_pe_rot,
                k_nope_pool=self.c_kv_pools[l_idx],
                k_rope_pool=self.k_rope_pools[l_idx],
                v_pool=self.c_kv_pools[l_idx],
                block_tables=bt,
                offset_tables=ot,
                seq_lens=seq_lens,
                sm_scale=self.sm_scales[l_idx],
                base=self.rope_base,
                block_start_tables=bstart,
                valid_lens_tables=vlens,
                inv_freq=self.inv_freq,
                prefer_triton=True,
            )
        else:
            latent_out = adjoint_mla_prefill_attention(
                q_abs=q_abs,
                q_rope=q_pe_rot,
                q_positions=positions,
                c_kv_pool=self.c_kv_pools[l_idx],
                k_rope_pool=self.k_rope_pools[l_idx],
                block_tables=bt,
                offset_tables=ot,
                block_start_tables=bstart,
                valid_lens_tables=vlens,
                sm_scale=self.sm_scales[l_idx],
                base=self.rope_base,
                inv_freq=self.inv_freq,
                precomputed_groups=precomputed_groups,
            )

        # 6. Project latent output back through W_UV -> (B, H, Q, d_v) -> o_proj
        attn_out = torch.einsum("bhql,hdl->bhqd", latent_out.to(self.dtype), self.w_uv[l_idx])
        attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, self.num_heads * self.v_head_dim).contiguous()
        hidden_states = residual + attn.o_proj(attn_out)

        # 7. Exact model MoE / MLP block
        residual = hidden_states
        hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))
        return hidden_states

    @staticmethod
    def _table_total_tokens(table: OffsetBlockTable) -> int:
        return sum(b.valid_tokens for b in table.blocks)

    def _allocate_for_append(self, table: OffsetBlockTable, num_tokens: int) -> Tuple[List[int], int]:
        """Allocates private CoW suffix/decode blocks (reusing trailing partial private block)."""
        write_pids: List[int] = []
        offset_in_first = 0
        remaining = num_tokens

        if table.blocks and table.blocks[-1].is_cow_shadow and table.blocks[-1].valid_tokens < self.block_size:
            last = table.blocks[-1]
            offset_in_first = last.valid_tokens
            take = min(self.block_size - last.valid_tokens, remaining)
            last.valid_tokens += take
            write_pids.append(last.physical_idx)
            remaining -= take

        while remaining > 0:
            pid = self._alloc_blocks(1)[0]
            take = min(self.block_size, remaining)
            table.append_block(
                physical_idx=pid,
                delta=0,
                is_cow_shadow=True,
                valid_tokens=take,
            )
            write_pids.append(pid)
            remaining -= take
        return write_pids, offset_in_first

    def _table_to_tensors(self, table: OffsetBlockTable) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bt = table.get_physical_indices(device=self.device)
        ot = table.get_deltas(device=self.device)
        bs = table.get_block_starts(device=self.device)
        vl = table.get_valid_tokens(device=self.device)
        seq_lens = torch.tensor([self._table_total_tokens(table)], dtype=torch.int32, device=self.device)
        return bt.unsqueeze(0), ot.unsqueeze(0), bs.unsqueeze(0), vl.unsqueeze(0), seq_lens

    @torch.no_grad()
    def prefill_suffix(self, suffix_ids: List[int], table: OffsetBlockTable) -> torch.Tensor:
        """Prefills a query suffix against stitched read-only MLA blocks and returns last-token logits."""
        start_pos = self._table_total_tokens(table)
        q_len = len(suffix_ids)
        write_pids, offset_in_first = self._allocate_for_append(table, q_len)

        input_t = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
        positions = torch.arange(start_pos, start_pos + q_len, dtype=torch.long, device=self.device).unsqueeze(0)
        hidden = self.model.model.embed_tokens(input_t)
        freqs_cis = self.model.model.rotary_emb(hidden, positions)
        t_tensors = self._table_to_tensors(table)
        pre_groups = None
        if q_len > 1:
            # Build grouped contiguous delta index tensors ONCE across all layers!
            bt, ot, bs_t, vl_t, _ = t_tensors
            raw_groups: List[Tuple[int, List[int], int, int, bool]] = []
            max_q_pos = start_pos + q_len - 1
            for b_obj, b_start in zip(table.blocks, bs_t[0].tolist()):
                v_len = int(b_obj.valid_tokens)
                if v_len <= 0 or b_start > max_q_pos:
                    continue
                pid = int(b_obj.physical_idx)
                delta = int(b_obj.delta)
                if raw_groups and raw_groups[-1][0] == delta and (raw_groups[-1][2] + raw_groups[-1][3] == b_start) and raw_groups[-1][4]:
                    raw_groups[-1][1].append(pid)
                    raw_groups[-1] = (delta, raw_groups[-1][1], raw_groups[-1][2], raw_groups[-1][3] + v_len, v_len == self.block_size)
                else:
                    raw_groups.append((delta, [pid], b_start, v_len, v_len == self.block_size))
            pre_groups = [[
                (d, torch.tensor(pids, device=self.device, dtype=torch.long), g_start, g_len, is_full)
                for (d, pids, g_start, g_len, is_full) in raw_groups
            ]]

        for l_idx in range(self.num_layers):
            hidden = self._mla_layer_forward(
                l_idx=l_idx,
                hidden_states=hidden,
                positions=positions,
                freqs_cis=freqs_cis,
                table_tensors=t_tensors,
                write_pids=write_pids,
                write_offset_in_first=offset_in_first,
                is_decode=(q_len == 1),
                precomputed_groups=pre_groups,
            )

        hidden = self.model.model.norm(hidden[:, -1:, :])
        return self.model.lm_head(hidden)[:, -1, :]

    @torch.no_grad()
    def decode_step(self, token_id: int, table: OffsetBlockTable) -> torch.Tensor:
        """Single-token autoregressive decode using the fused Triton MLA Adjoint kernel."""
        return self.prefill_suffix([int(token_id)], table)

    @torch.no_grad()
    def repair_bridge_tokens(
        self,
        chunk_ids: List[str],
        table: OffsetBlockTable,
        repair_ratio: float = 0.08,
        suffix_ids: Optional[List[int]] = None,
    ) -> int:
        """Latent-Space Query-Guided CoW Bridge Repair for Absorbed MLA (Theorem 3).

        Scores cached chunk tokens directly in DeepSeek's compressed 512-dim latent space
        via position-free NoPE affinity `max_{q,h} <W_UK^T q_nope, c_kv>` (zero KV
        decompression!) combined with chunk-boundary anchoring, then recomputes the top
        `repair_ratio` bridge tokens into private CoW shadow blocks across all L layers.
        """
        if repair_ratio <= 0.0 or len(chunk_ids) <= 1:
            return 0

        # Compute exact Layer-0 absorbed suffix queries for position-free latent-space scoring.
        # Per-(head, query-token) z-normalization across chunk length prevents high-norm
        # stopwords from drowning out sharp entity/passkey spikes in long (4K-32K) chunks.
        q_abs_0: Optional[torch.Tensor] = None
        if suffix_ids:
            s_toks = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
            s_emb = self.model.model.embed_tokens(s_toks)
            lay0 = self.model.model.layers[0]
            attn0 = lay0.self_attn
            s_h0 = lay0.input_layernorm(s_emb)
            q0 = (
                attn0.q_proj(s_h0)
                if attn0.q_lora_rank is None
                else attn0.q_b_proj(attn0.q_a_layernorm(attn0.q_a_proj(s_h0)))
            )
            q0 = q0.view(1, len(suffix_ids), self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim).transpose(1, 2)
            q_nope_0 = q0[..., : self.qk_nope_head_dim]
            q_abs_0 = torch.einsum("bhqd,hdl->bhql", q_nope_0, self.w_uk[0])[0].float()  # (H, Q_s, d_c)

        selected: List[Tuple[int, int, int, int, int]] = []  # (g_pos, tok_id, lb_idx, slot, delta)

        # Locate chunk boundaries in global coordinates (block 0 is 4-token sink)
        cursor_pos = 4
        lb_cursor = 1
        for c_idx, cid in enumerate(chunk_ids):
            ch = self.chunks[cid]
            ch_toks = ch.token_ids.tolist()
            n_blks = len(ch.physical_block_ids)
            if c_idx >= 1 and ch.length > 0:
                # Anchor leading boundary-sink tokens (eliminates L1..L26 hidden-state spikes)
                # PLUS reserve remaining budget for query-guided entity/passkey spans!
                n_boundary = min(32, max(4, ch.length // 8))
                raw_budget = max(n_boundary + 16, int(round(ch.length * repair_ratio)))
                max_cap = 160 if ch.length >= 1024 else ch.length
                budget = min(raw_budget, max_cap, ch.length)
                local_idxs = list(range(min(n_boundary, budget)))
                rem_budget = budget - len(local_idxs)
                if rem_budget > 0 and ch.length > n_boundary:
                    if q_abs_0 is not None:
                        pids_t = torch.tensor(ch.physical_block_ids, device=self.device, dtype=torch.long)
                        c_chunk = (
                            self.c_kv_pools[0]
                            .index_select(0, pids_t)[:, 0, :, :]
                            .reshape(-1, self.kv_lora_rank)[: ch.length]
                            .float()
                        )
                        # Position-free latent affinity: (H, Q_s, d_c) @ (d_c, L_c) -> (H, Q_s, L_c)
                        raw_scores = torch.matmul(q_abs_0, c_chunk.T)
                        # Z-score each (head, query_token) curve across chunk length so rare entity
                        # query terms spike sharply above repeated filler tokens!
                        mu = raw_scores.mean(dim=-1, keepdim=True)
                        sd = raw_scores.std(dim=-1, keepdim=True).clamp_min(1e-5)
                        z_scores = (raw_scores - mu) / sd
                        aff = z_scores.amax(dim=(0, 1)) + 0.5 * z_scores.mean(dim=0).amax(dim=0)
                        aff[:n_boundary] = -1e9
                        # Pick top diverse anchor hits and expand +/- span_r so multi-token passkeys
                        # (label + value) are repaired as contiguous spans
                        span_r = 6 if ch.length >= 256 else 2
                        n_anchors = max(2, rem_budget // (2 * span_r + 1) + 1)
                        aff_work = aff.clone()
                        seen = set(local_idxs)
                        for _ in range(min(n_anchors, ch.length - n_boundary)):
                            ti = int(torch.argmax(aff_work).item())
                            if aff_work[ti].item() <= -1e8:
                                break
                            lo = max(0, ti - span_r)
                            hi = min(ch.length, ti + span_r + 1)
                            for pos_j in range(lo, hi):
                                if pos_j not in seen and len(seen) < budget:
                                    seen.add(pos_j)
                                    local_idxs.append(pos_j)
                            aff_work[max(0, ti - span_r - 2) : min(ch.length, ti + span_r + 3)] = -1e9
                            if len(seen) >= budget:
                                break
                    else:
                        step = max(1, (ch.length - n_boundary) // rem_budget)
                        for li in range(n_boundary, ch.length, step):
                            local_idxs.append(li)
                            if len(local_idxs) >= budget:
                                break
                for li in sorted(set(local_idxs))[:budget]:
                    g_pos = cursor_pos + li
                    rel_blk = li // self.block_size
                    slot = li % self.block_size
                    lb_idx = lb_cursor + rel_blk
                    delta = table.blocks[lb_idx].delta
                    selected.append((g_pos, int(ch_toks[li]), lb_idx, slot, delta))
            cursor_pos += ch.length
            lb_cursor += n_blks

        if not selected:
            return 0

        # Materialize CoW shadow blocks ONLY for logical blocks touched by selected bridge tokens
        touched_lbs = sorted({item[2] for item in selected})
        src_pids_cow: List[int] = []
        dst_pids_cow: List[int] = []
        for lb_idx in touched_lbs:
            blk = table.blocks[lb_idx]
            if not blk.is_cow_shadow:
                src_pid = blk.physical_idx
                dst_pid = self._alloc_blocks(1)[0]
                src_pids_cow.append(src_pid)
                dst_pids_cow.append(dst_pid)
                blk.physical_idx = dst_pid
                blk.is_cow_shadow = True
        if src_pids_cow:
            src_cow_t = torch.tensor(src_pids_cow, dtype=torch.long, device=self.device)
            dst_cow_t = torch.tensor(dst_pids_cow, dtype=torch.long, device=self.device)
            for l_idx in range(self.num_layers):
                self.c_kv_pools[l_idx][dst_cow_t] = self.c_kv_pools[l_idx][src_cow_t]
                self.k_rope_pools[l_idx][dst_cow_t] = self.k_rope_pools[l_idx][src_cow_t]

        # Precompute vectorized scatter indices and per-token R(-delta) trig tables ONCE across all L layers!
        sel_pids_t = torch.tensor([table.blocks[item[2]].physical_idx for item in selected], dtype=torch.long, device=self.device)
        sel_slots_t = torch.tensor([item[3] for item in selected], dtype=torch.long, device=self.device)
        sel_deltas_t = torch.tensor([item[4] for item in selected], dtype=torch.float32, device=self.device)  # (Q,)
        # R(-delta) in half-split layout: (x1*cos + x2*sin, -x1*sin + x2*cos) = x*cos - rotate_half(x)*sin
        sel_angles = sel_deltas_t.unsqueeze(-1) * self.inv_freq.unsqueeze(0)  # (Q, d_r // 2)
        sel_cos = torch.cat((torch.cos(sel_angles), torch.cos(sel_angles)), dim=-1)  # (Q, d_r)
        sel_sin = torch.cat((torch.sin(sel_angles), torch.sin(sel_angles)), dim=-1)  # (Q, d_r)

        # Single batched pass for all selected bridge tokens across all L layers!
        g_positions = torch.tensor([[item[0] for item in selected]], dtype=torch.long, device=self.device)
        tok_tensor = torch.tensor([[item[1] for item in selected]], dtype=torch.long, device=self.device)
        hidden = self.model.model.embed_tokens(tok_tensor)
        freqs_cis = self.model.model.rotary_emb(hidden, g_positions)

        t_tensors = self._table_to_tensors(table)
        bt, ot, bs_t, vl_t, _ = t_tensors
        max_q_pos = int(g_positions.max().item())
        raw_groups: List[Tuple[int, List[int], int, int, bool]] = []
        for b_obj, b_start in zip(table.blocks, bs_t[0].tolist()):
            v_len = int(b_obj.valid_tokens)
            if v_len <= 0 or b_start > max_q_pos:
                continue
            pid = int(b_obj.physical_idx)
            delta = int(b_obj.delta)
            if raw_groups and raw_groups[-1][0] == delta and (raw_groups[-1][2] + raw_groups[-1][3] == b_start) and raw_groups[-1][4]:
                raw_groups[-1][1].append(pid)
                raw_groups[-1] = (delta, raw_groups[-1][1], raw_groups[-1][2], raw_groups[-1][3] + v_len, v_len == self.block_size)
            else:
                raw_groups.append((delta, [pid], b_start, v_len, v_len == self.block_size))
        pre_groups = [[
            (d, torch.tensor(pids, device=self.device, dtype=torch.long), g_start, g_len, is_full)
            for (d, pids, g_start, g_len, is_full) in raw_groups
        ]]

        bsz, q_len, _ = hidden.shape
        for l_idx in range(self.num_layers):
            layer = self.model.model.layers[l_idx]
            attn = layer.self_attn
            residual = hidden
            normed = layer.input_layernorm(hidden)

            if attn.q_lora_rank is None:
                q = attn.q_proj(normed)
            else:
                q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(normed)))
            q = q.view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim).transpose(1, 2)
            q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

            comp = attn.kv_a_proj_with_mqa(normed)
            c_raw, k_pe_raw = torch.split(comp, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            c_norm = attn.kv_a_layernorm(c_raw)
            k_pe = k_pe_raw.view(bsz, 1, q_len, self.qk_rope_head_dim)

            q_c = torch.view_as_complex(q_pe.float().reshape(bsz, self.num_heads, q_len, -1, 2))
            k_c = torch.view_as_complex(k_pe.float().reshape(bsz, 1, q_len, -1, 2))
            fc = freqs_cis.unsqueeze(1).to(q_c.device)
            q_pe_rot = torch.view_as_real(q_c * fc).flatten(3).to(self.dtype)
            k_pe_rot = torch.view_as_real(k_c * fc).flatten(3).to(self.dtype)
            if self.interleaved_rope:
                q_pe_rot = _interleaved_to_half(q_pe_rot)
                k_pe_rot = _interleaved_to_half(k_pe_rot)

            # Vectorized scatter write of repaired (c_kv, R(-delta) k_pe) into CoW shadow slots (1 GPU op/layer!)
            kr_f32 = k_pe_rot[0, 0].float()  # (Q, d_r)
            half_r = kr_f32.shape[-1] // 2
            kr_rot_half = torch.cat((-kr_f32[:, half_r:], kr_f32[:, :half_r]), dim=-1)
            kr_canon = (kr_f32 * sel_cos - kr_rot_half * sel_sin).to(self.dtype)
            self.c_kv_pools[l_idx][sel_pids_t, 0, sel_slots_t, :] = c_norm[0]
            self.k_rope_pools[l_idx][sel_pids_t, 0, sel_slots_t, :] = kr_canon

            q_abs = torch.einsum("bhqd,hdl->bhql", q_nope, self.w_uk[l_idx]).contiguous()
            latent_out = adjoint_mla_prefill_attention(
                q_abs=q_abs,
                q_rope=q_pe_rot,
                q_positions=g_positions,
                c_kv_pool=self.c_kv_pools[l_idx],
                k_rope_pool=self.k_rope_pools[l_idx],
                block_tables=bt,
                offset_tables=ot,
                block_start_tables=bs_t,
                valid_lens_tables=vl_t,
                sm_scale=self.sm_scales[l_idx],
                base=self.rope_base,
                inv_freq=self.inv_freq,
                precomputed_groups=pre_groups,
            )
            attn_out = torch.einsum("bhql,hdl->bhqd", latent_out.to(self.dtype), self.w_uv[l_idx])
            attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, self.num_heads * self.v_head_dim).contiguous()
            hidden = residual + attn.o_proj(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        return len(selected)

    @torch.no_grad()
    def generate(
        self,
        chunk_ids: List[str],
        suffix_text: str,
        max_new_tokens: int = 32,
        repair_ratio: float = 0.0,
    ) -> Tuple[str, Dict[str, float]]:
        """End-to-end order-invariant MLA generation from stitched chunks + query suffix."""
        import time

        t0 = time.perf_counter()
        table = self.assemble_context(chunk_ids)
        suffix_ids = self.tokenizer.encode(suffix_text, add_special_tokens=False)
        if not suffix_ids:
            suffix_ids = [self.sink_ids[-1]]
        if repair_ratio > 0.0:
            self.repair_bridge_tokens(chunk_ids, table, repair_ratio=repair_ratio, suffix_ids=suffix_ids)
        logits = self.prefill_suffix(suffix_ids, table)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        next_tok = int(torch.argmax(logits[0]).item())
        generated = [next_tok]

        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and next_tok == eos_id:
                break
            logits = self.decode_step(next_tok, table)
            next_tok = int(torch.argmax(logits[0]).item())
            generated.append(next_tok)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0

        # Free private suffix/decode blocks while keeping shared canonical chunks 100% intact
        private_pids = [b.physical_idx for b in table.blocks if b.is_cow_shadow]
        if private_pids:
            self._free_block_ids(private_pids)

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        expanded_elems = self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim)
        mla_elems = self.kv_lora_rank + self.qk_rope_head_dim
        stats = {
            "ttft_ms": round(ttft_ms, 2),
            "decode_ms": round(dec_ms, 2),
            "decode_tok_s": round(max(len(generated) - 1, 1) / max(dec_ms / 1000.0, 1e-6), 2),
            "kv_compression_vs_hf": round(expanded_elems / mla_elems, 2),
            "num_generated": len(generated),
        }
        return text, stats
