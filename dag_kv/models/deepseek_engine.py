"""DeepSeek-V2 / DeepSeek-V3 / R1 Architecture Adapter with True MLA Adjoint RoPE.

Supports both standard GQA DeepSeek models and Multi-Head Latent Attention (MLA),
where each head is split into a position-free NoPE subspace (`qk_nope_head_dim` or
compressed latent `c_kv` of rank `kv_lora_rank`) and a decoupled RoPE subspace
(`qk_rope_head_dim`, typically 64).

Under an arbitrary block offset shift `Delta_b`, the exact MLA attention score obeys:
    <q_nope, k_nope> + <q_rope, R(Delta_b) k_rope>
  = <q_nope, k_nope> + <R(-Delta_b) q_rope, k_rope>

Because `k_nope` / `c_kv` is inherently position-invariant, DAG-KV counter-rotates
ONLY the small decoupled `q_rope` slice while leaving both compressed latent blocks
and RoPE key blocks 100% read-only and globally shareable across permutations.
"""

import math
from typing import List, Optional, Tuple
import torch

from dag_kv.core.rope_adjoint import apply_adjoint_rope, compute_inv_freq
from .base_engine import DAGKVEngine


def adjoint_mla_paged_attention(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope_pool: torch.Tensor,
    k_rope_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    offset_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    base: float = 10000.0,
    block_start_tables: Optional[torch.Tensor] = None,
    valid_lens_tables: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    prefer_triton: bool = True,
) -> torch.Tensor:
    """Exact Query-Side Adjoint RoPE PagedAttention for DeepSeek MLA.

    Automatically dispatches to the fused Triton kernel (`triton_adjoint_mla_paged_attention`)
    on CUDA GPUs and falls back cleanly to vectorized PyTorch on CPU/MPS.

    Supports both:
    - Expanded MLA: `k_nope_pool` `(N, KVH, BS, d_nope)`, `v_pool` `(N, KVH, BS, d_v)`
    - Absorbed Latent MLA: `q_nope` `(B, H, 1, kv_lora_rank)`, `k_nope_pool` = `v_pool` = `c_kv_pool`
      `(N, 1, BS, kv_lora_rank)`, and shared MQA `k_rope_pool` `(N, 1, BS, d_rope)`.
    """
    if prefer_triton and q_nope.is_cuda and k_nope_pool.is_cuda and k_rope_pool.is_cuda:
        try:
            from dag_kv.kernels.triton_mla_adjoint_attn import triton_adjoint_mla_paged_attention
            return triton_adjoint_mla_paged_attention(
                q_nope=q_nope,
                q_rope=q_rope,
                k_nope_pool=k_nope_pool,
                k_rope_pool=k_rope_pool,
                v_pool=v_pool,
                block_tables=block_tables,
                offset_tables=offset_tables,
                seq_lens=seq_lens,
                sm_scale=sm_scale,
                base=base,
                block_start_tables=block_start_tables,
                valid_lens_tables=valid_lens_tables,
                inv_freq=inv_freq,
            )
        except Exception:
            pass
    bsz, num_heads, _, d_nope = q_nope.shape
    d_rope = q_rope.shape[-1]
    block_size = k_rope_pool.shape[2]
    d_v = v_pool.shape[-1]
    max_blocks = block_tables.shape[1]
    dev = q_nope.device
    orig_dtype = q_nope.dtype

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d_nope + d_rope)

    if inv_freq is None:
        inv_freq = compute_inv_freq(d_rope, base=base, device=dev)
    else:
        inv_freq = inv_freq.to(device=dev, dtype=torch.float32)

    kvh_nope = k_nope_pool.shape[1]
    kvh_rope = k_rope_pool.shape[1]
    kvh_v = v_pool.shape[1]

    out = torch.zeros((bsz, num_heads, 1, d_v), dtype=torch.float32, device=dev)

    for b in range(bsz):
        seq_len = int(seq_lens[b].item())
        if seq_len <= 0:
            continue

        m_prev = torch.full((num_heads,), float("-inf"), dtype=torch.float32, device=dev)
        l_prev = torch.zeros((num_heads,), dtype=torch.float32, device=dev)
        acc = torch.zeros((num_heads, d_v), dtype=torch.float32, device=dev)

        qn_b = q_nope[b, :, 0, :].float()  # (H, d_nope)
        qr_b = q_rope[b, :, 0, :].float()  # (H, d_rope)

        for lb in range(max_blocks):
            b_start = int(block_start_tables[b, lb].item()) if block_start_tables is not None else lb * block_size
            if b_start >= seq_len:
                continue
            v_len = int(valid_lens_tables[b, lb].item()) if valid_lens_tables is not None else block_size
            v_len = min(v_len, seq_len - b_start)
            if v_len <= 0:
                continue

            pid = int(block_tables[b, lb].item())
            delta = int(offset_tables[b, lb].item())

            # Counter-rotate ONLY the small decoupled RoPE slice q_rope by R(-delta)
            if delta != 0:
                qr_adj = apply_adjoint_rope(qr_b.unsqueeze(1), delta=delta, base=base, inv_freq=inv_freq).squeeze(1)
            else:
                qr_adj = qr_b

            kn_blk = k_nope_pool[pid, :, :v_len, :].to(dev, dtype=torch.float32)  # (kvh_n, v_len, d_nope)
            kr_blk = k_rope_pool[pid, :, :v_len, :].to(dev, dtype=torch.float32)  # (kvh_r, v_len, d_rope)
            v_blk = v_pool[pid, :, :v_len, :].to(dev, dtype=torch.float32)        # (kvh_v, v_len, d_v)

            if kvh_nope != num_heads:
                kn_blk = kn_blk.repeat_interleave(num_heads // kvh_nope, dim=0)
            if kvh_rope != num_heads:
                kr_blk = kr_blk.repeat_interleave(num_heads // kvh_rope, dim=0)
            if kvh_v != num_heads:
                v_blk = v_blk.repeat_interleave(num_heads // kvh_v, dim=0)

            # Exact decomposed MLA logits: <q_nope, k_nope> + <R(-delta) q_rope, k_rope>
            scores_nope = torch.einsum("hd,hnd->hn", qn_b, kn_blk)
            scores_rope = torch.einsum("hd,hnd->hn", qr_adj, kr_blk)
            scores = (scores_nope + scores_rope) * sm_scale

            m_curr = scores.max(dim=-1).values
            m_new = torch.maximum(m_prev, m_curr)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            alpha = torch.where(m_new > float("-inf"), torch.exp(m_prev - m_new), torch.zeros_like(m_new))
            l_new = alpha * l_prev + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.einsum("hn,hnd->hd", p, v_blk)
            m_prev = m_new
            l_prev = l_new

        l_safe = torch.where(l_prev > 0, l_prev, torch.ones_like(l_prev))
        out[b, :, 0, :] = acc / l_safe.unsqueeze(-1)

    return out.to(orig_dtype)


class DeepSeekDAGKVEngine(DAGKVEngine):
    """DAG-KV Engine tailored for DeepSeek / DeepSeek-V2 / DeepSeek-V3 / R1 architectures."""

    def _get_rope_base(self) -> float:
        return float(getattr(self.config, "rope_theta", 10000.0) or 10000.0)

    @property
    def qk_nope_head_dim(self) -> int:
        return int(getattr(self.config, "qk_nope_head_dim", 0) or 0)

    @property
    def qk_rope_head_dim(self) -> int:
        return int(getattr(self.config, "qk_rope_head_dim", 0) or 0)

    @property
    def kv_lora_rank(self) -> int:
        return int(getattr(self.config, "kv_lora_rank", 0) or 0)

    def _get_head_dim(self) -> int:
        if self.qk_nope_head_dim > 0 and self.qk_rope_head_dim > 0:
            return self.qk_nope_head_dim + self.qk_rope_head_dim
        return super()._get_head_dim()

    @property
    def is_mla(self) -> bool:
        return self.kv_lora_rank > 0 and self.qk_rope_head_dim > 0

    def _get_sink_config(self) -> Tuple[str, Optional[List[int]]]:
        vocab_size = getattr(self.config, "vocab_size", 102400)
        if hasattr(self.tokenizer, "encode"):
            try:
                ids = self.tokenizer.encode("<|begin_of_sentence|>System:\n", add_special_tokens=False)
                if len(ids) >= 4:
                    return "<|begin_of_sentence|>System:\n", ids[:4]
            except Exception:
                pass
        sink_ids = [min(i, vocab_size - 1) for i in range(4)]
        return "System:\n", sink_ids
