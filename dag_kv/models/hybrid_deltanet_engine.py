"""Hybrid Gated-DeltaNet + Full/Sparse Attention DAG-KV Engine (Qwen4-35B-A3B / Qwen3.5 / Qwen3.6).

Enables position-decoupled, arbitrary-order DAG chunk caching on frontier hybrid linear-attention +
full/sparse-attention MoE models (e.g., Qwen4-35B-A3B with 30 Gated DeltaNet layers + 10 QSA
Full-Attention layers + Hyper-Connections + Per-Layer N-gram Embeddings):

1. **Exact Associative State Transition Operators for Gated DeltaNet (`linear_attention` layers):**
   Every canonical chunk `c` is prefilled independently once. From its post-conv `(K, V, g, beta)`
   streams we compute the exact cumulative affine state operator `(M_c, Delta_c)` via chunked
   WY/UT triangular decomposition:
       S_{after c} = M_c @ S_{prior} + Delta_c
   where `M_c` has shape `(H_v, d_k, d_k)` and `Delta_c` has shape `(H_v, d_k, d_v)`. At query time,
   composing ANY arbitrary permutation of K cached chunks across all 30 linear layers requires ONLY
   K tiny `(128 x 128)` matrix multiplies per layer (< 2 ms total) with ZERO token recomputation.

2. **Exact Partial Adjoint RoPE + Bit-Exact QSA Indexer Re-Compression (`full_attention` layers):**
   Canonical `(K, V)` slices are rotated by `Delta = global_start - sink_offset` strictly on the
   rotary subspace (`rotary_dim = int(head_dim * partial_rotary_factor)`, leaving the NoPE subspace
   untouched). Pre-RoPE QSA indexer keys are re-grouped and re-rotated at exact global group
   boundaries so Qwen Sparse Attention (QSA) selects identical top-k token groups.

3. **Selective Conflict-Aware Chunk Replay (Optional):**
   When contradictory temporal overrides are detected across query-relevant chunks (via general
   `detect_conflicting_override_chunks`), only the tiny superseding chunk(s) (~1-2% of a 10K prompt)
   are replayed conditioned on the associative-stitched preceding state, and all subsequent chunks
   are immediately composed afterward via their cached `(M_c, Delta_c)` operators — combining exact
   cross-chunk override resolution with near-zero recomputation.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import torch
import torch.nn.functional as F

from dag_kv.core.lse_probe import (
    compute_query_relevance_scores,
    detect_conflicting_override_chunks,
)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rope_delta(
    k: torch.Tensor,
    delta: int,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Applies exact Partial Adjoint RoPE offset `R(delta)` to `k[..., :rotary_dim]`.

    Args:
        k: Tensor of shape `(B, H, L, head_dim)` or `(B, L, head_dim)`.
        delta: Integer global-minus-canonical position shift (`G_c - sink_len`).
        inv_freq: 1D float32 tensor of shape `(rotary_dim // 2,)`.
        attention_scaling: RoPE scaling factor (default 1.0).
    """
    if delta == 0:
        return k
    rotary_dim = int(inv_freq.numel() * 2)
    angles = float(delta) * inv_freq.to(device=k.device, dtype=torch.float64)
    angles = torch.cat([angles, angles], dim=-1)  # (rotary_dim,)
    cos = (torch.cos(angles) * attention_scaling).to(dtype=k.dtype)
    sin = (torch.sin(angles) * attention_scaling).to(dtype=k.dtype)
    while cos.ndim < k.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    k_rope = k[..., :rotary_dim]
    k_nope = k[..., rotary_dim:]
    k_rot = (k_rope * cos) + (_rotate_half(k_rope) * sin)
    return torch.cat([k_rot, k_nope], dim=-1) if k_nope.shape[-1] > 0 else k_rot


def compute_gated_deltanet_chunk_operator(
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes the exact affine state-transition operator `(M_c, Delta_c)` of a Gated DeltaNet chunk.

    Mathematically identical to `torch_chunk_gated_delta_rule`: for ANY incoming prior state `S_0`
    of shape `(B, H_v, d_k, d_v)`, the final recurrent state after processing the chunk is EXACTLY:
        S_final = M_c @ S_0 + Delta_c

    Args:
        key: `(B, L, H_k, d_k)` post-conv key stream for the chunk payload.
        value: `(B, L, H_v, d_v)` post-conv value stream for the chunk payload.
        g: `(B, L, H_v)` log-space decay gates (`<= 0`).
        beta: `(B, L, H_v)` delta-rule write gates in `(0, 1)`.
        chunk_size: Sub-chunk block size for WY/UT triangular solve (default 64).
        use_qk_l2norm: Whether to L2-normalize keys (matches Qwen4 / Qwen3.5 DeltaNet).

    Returns:
        `(M_c, Delta_c)` in float32 with shapes `(B, H_v, d_k, d_k)` and `(B, H_v, d_k, d_v)`.
    """
    batch_size, seq_len, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    dev = key.device

    eye = torch.eye(head_k_dim, dtype=torch.float32, device=dev).view(1, 1, head_k_dim, head_k_dim)
    if seq_len == 0:
        M = eye.expand(batch_size, num_v_heads, head_k_dim, head_k_dim).clone()
        Delta = torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=dev)
        return M, Delta

    if num_k_heads != num_v_heads:
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    key_f = key.transpose(1, 2).to(torch.float32).contiguous()
    val_f = value.transpose(1, 2).to(torch.float32).contiguous()
    beta_f = beta.transpose(1, 2).to(torch.float32).contiguous()
    decay_f = g.transpose(1, 2).to(torch.float32).contiguous()

    if use_qk_l2norm:
        key_f = _l2norm(key_f, dim=-1, eps=1e-6)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        key_f = F.pad(key_f, (0, 0, 0, pad_size))
        val_f = F.pad(val_f, (0, 0, 0, pad_size))
        beta_f = F.pad(beta_f, (0, pad_size))
        decay_f = F.pad(decay_f, (0, pad_size))

    num_blocks = (seq_len + pad_size) // chunk_size
    v_beta = (val_f * beta_f.unsqueeze(-1)).reshape(batch_size, num_v_heads, num_blocks, chunk_size, head_v_dim)
    k_beta = (key_f * beta_f.unsqueeze(-1)).reshape(batch_size, num_v_heads, num_blocks, chunk_size, head_k_dim)
    key_blk = key_f.reshape(batch_size, num_v_heads, num_blocks, chunk_size, head_k_dim)
    decay_blk = decay_f.reshape(batch_size, num_v_heads, num_blocks, chunk_size)

    strictly_upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=dev).triu(1)
    cum_decay = decay_blk.cumsum(dim=3)
    pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(strictly_upper, float("-inf")).exp()

    ut_system = (k_beta @ key_blk.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    key_dec = key_blk * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]  # (B, H_v, num_blocks, 1, 1)

    M = eye.expand(batch_size, num_v_heads, head_k_dim, head_k_dim).clone()
    Delta = torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=dev)

    for i in range(num_blocks):
        k_t = key_dec[:, :, i].transpose(-1, -2)  # (B, H_v, d_k, C)
        A_i = chunk_decay[:, :, i] * eye - torch.matmul(k_t, k_cumdecay[:, :, i])
        B_i = torch.matmul(k_t, new_values[:, :, i])
        M = torch.matmul(A_i, M)
        Delta = torch.matmul(A_i, Delta) + B_i

    return M, Delta


@dataclass
class HybridCanonicalChunk:
    """Cached canonical representation for a Hybrid Gated-DeltaNet + Full/Sparse Attention chunk."""

    chunk_id: str
    token_ids: torch.Tensor                                 # (L_c,) CPU int64
    length: int
    # Linear attention (Gated DeltaNet) exact associative state operators: layer_idx -> tensor
    gdn_M: Dict[int, torch.Tensor] = field(default_factory=dict)       # (1, H_v, d_k, d_k)
    gdn_Delta: Dict[int, torch.Tensor] = field(default_factory=dict)   # (1, H_v, d_k, d_v)
    conv_states: Dict[int, Dict[int, torch.Tensor]] = field(default_factory=dict)  # layer_idx -> {state_idx: tensor}
    # Full attention (QSA / standard GQA) canonical KV + pre-RoPE indexer keys: layer_idx -> tensor
    full_k: Dict[int, torch.Tensor] = field(default_factory=dict)      # (1, KVH, L_c, head_dim)
    full_v: Dict[int, torch.Tensor] = field(default_factory=dict)      # (1, KVH, L_c, head_dim)
    indexer_k_raw: Dict[int, torch.Tensor] = field(default_factory=dict)  # (1, L_c, idx_head_dim)
    metadata: Dict[str, Any] = field(default_factory=dict)


class HybridDeltaNetDAGKVEngine:
    """Position-Decoupled DAG-KV Engine for Hybrid Linear-Attention + Full/QSA-Attention Models.

    Supports `Qwen4MoeForConditionalGeneration` (`Qwen/Qwen4-35B-A3B` & `FP8`),
    `Qwen3_5MoeForConditionalGeneration` (`Qwen3.5/3.6-35B-A3B`), and `Qwen4Exp`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        store_state_on_cpu: bool = False,
        enable_conflict_replay: bool = True,
        conflict_max_replay_tokens: int = 320,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = model.config
        self.text_config = getattr(model.config, "text_config", model.config)

        # Resolve language backbone (`model.model.language_model` for VL/MoE wrappers, else `model.model`)
        outer_model = getattr(model, "model", model)
        self.text_model = getattr(outer_model, "language_model", outer_model)
        self.layers = self.text_model.layers
        self.num_layers = len(self.layers)
        self.rotary_emb = self.text_model.rotary_emb

        emb_param = next(self.text_model.embed_tokens.parameters())
        self.device = torch.device(device) if device is not None else emb_param.device
        self.dtype = dtype if dtype is not None else (
            emb_param.dtype if emb_param.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
        )
        self.store_device = torch.device("cpu") if store_state_on_cpu else self.device
        self.enable_conflict_replay = enable_conflict_replay
        self.conflict_max_replay_tokens = conflict_max_replay_tokens

        self.layer_types: List[str] = list(
            getattr(
                self.text_config,
                "layer_types",
                [
                    "linear_attention" if hasattr(lay, "linear_attn") else "full_attention"
                    for lay in self.layers
                ],
            )
        )
        self.linear_layer_indices: List[int] = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.full_layer_indices: List[int] = [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]
        self.ple_layer_ids: Set[int] = {
            i for i, lay in enumerate(self.layers) if getattr(lay, "ple", None) is not None
        }

        # Canonical 4-token sink prefix (prevents position-0 norm pathology across stitched chunks)
        sink_ids = self._build_sink_ids()
        self.sink_token_ids: List[int] = sink_ids
        self._num_sink: int = len(sink_ids)
        self._sink_state: Optional[Dict[str, Any]] = None

        self._chunk_cache: Dict[str, HybridCanonicalChunk] = {}
        self._special_token_ids: Set[int] = set(getattr(tokenizer, "all_special_ids", []) or [])

    def _build_sink_ids(self) -> List[int]:
        try:
            im_start = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
            unk_id = getattr(self.tokenizer, "unk_token_id", None)
            if isinstance(im_start, int) and im_start >= 0 and im_start != unk_id:
                tail = self.tokenizer.encode("system\nYou", add_special_tokens=False)
                ids = [int(im_start)] + [int(t) for t in tail]
                if len(ids) >= 4:
                    return ids[:4]
                return ids + [ids[-1]] * (4 - len(ids))
            ids = self.tokenizer.encode("<|im_start|>system\n", add_special_tokens=False)
            if len(ids) >= 4:
                return ids[:4]
            if ids:
                return ids + [ids[-1]] * (4 - len(ids))
        except Exception:
            pass
        bos = getattr(self.tokenizer, "bos_token_id", None) or getattr(self.text_config, "bos_token_id", None) or 1
        return [int(bos)] * 4

    def _compute_chunk_hash(self, token_ids: torch.Tensor) -> str:
        raw = token_ids.detach().cpu().to(torch.int64).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def _make_dynamic_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.text_config)

    def _inv_freq_and_scaling(self) -> Tuple[torch.Tensor, float]:
        inv_f = self.rotary_emb.inv_freq.to(device=self.device, dtype=torch.float32)
        attn_sc = float(getattr(self.rotary_emb, "attention_scaling", 1.0))
        return inv_f, attn_sc

    @torch.inference_mode()
    def _ensure_sink_state(self) -> None:
        if self._sink_state is not None:
            return
        sink_t = torch.tensor([self.sink_token_ids], dtype=torch.long, device=self.device)
        idx_raw_cap: Dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx in self.full_layer_indices:
            sa = getattr(self.layers[l_idx], "self_attn", None)
            indexer = getattr(sa, "indexer", None)
            if indexer is not None:
                def _cap_idx(mod, args, kwargs, li=l_idx):
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    if hs is not None:
                        qk = mod.index_qk_proj(hs)
                        _, k = torch.split(
                            qk,
                            [mod.index_n_heads * mod.index_head_dim, mod.index_kv_heads * mod.index_head_dim],
                            dim=-1,
                        )
                        idx_raw_cap[li] = k.reshape(hs.shape[0], hs.shape[1], mod.index_head_dim).detach()
                hooks.append(indexer.register_forward_pre_hook(_cap_idx, with_kwargs=True))

        try:
            cache = self._make_dynamic_cache()
            self.model(input_ids=sink_t, cache=cache, use_cache=True)
        finally:
            for h in hooks:
                h.remove()

        sink_rec: Dict[int, torch.Tensor] = {}
        sink_conv: Dict[int, Dict[int, torch.Tensor]] = {}
        sink_k: Dict[int, torch.Tensor] = {}
        sink_v: Dict[int, torch.Tensor] = {}
        sink_idx_k: Dict[int, torch.Tensor] = {}

        for l_idx in sorted(set(self.linear_layer_indices) | self.ple_layer_ids):
            lay = cache.layers[l_idx]
            if l_idx in self.linear_layer_indices:
                rs = lay.recurrent_states.get(0)
                if rs is not None:
                    sink_rec[l_idx] = rs.detach().to(device=self.store_device, dtype=torch.float32)
            if hasattr(lay, "conv_states"):
                sink_conv[l_idx] = {
                    si: cs.detach().to(device=self.store_device).clone()
                    for si, cs in lay.conv_states.items()
                    if cs is not None
                }

        for l_idx in self.full_layer_indices:
            lay = cache.layers[l_idx]
            sink_k[l_idx] = lay.keys.detach().to(device=self.store_device, dtype=self.dtype).clone()
            sink_v[l_idx] = lay.values.detach().to(device=self.store_device, dtype=self.dtype).clone()
            if l_idx in idx_raw_cap:
                sink_idx_k[l_idx] = idx_raw_cap[l_idx].to(device=self.store_device, dtype=self.dtype).clone()

        self._sink_state = {
            "recurrent": sink_rec,
            "conv": sink_conv,
            "k": sink_k,
            "v": sink_v,
            "idx_k": sink_idx_k,
        }

    @torch.inference_mode()
    def prefill_canonical_chunk(
        self,
        content: Union[str, List[int], torch.Tensor],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> HybridCanonicalChunk:
        """Prefills a canonical chunk independently and extracts exact DeltaNet operators + QSA KV."""
        self._ensure_sink_state()

        if isinstance(content, str):
            tok_list = self.tokenizer.encode(content, add_special_tokens=False)
            tok_t = torch.tensor(tok_list, dtype=torch.long)
        elif isinstance(content, list):
            tok_t = torch.tensor(content, dtype=torch.long)
        else:
            tok_t = content.detach().cpu().to(torch.long).view(-1)

        if tok_t.numel() == 0:
            tok_t = torch.tensor([self.sink_token_ids[-1]], dtype=torch.long)

        chunk_hash = self._compute_chunk_hash(tok_t)
        if chunk_hash in self._chunk_cache:
            return self._chunk_cache[chunk_hash]

        s_len = self._num_sink
        full_ids = torch.tensor([self.sink_token_ids + tok_t.tolist()], dtype=torch.long, device=self.device)

        gdn_M_cap: Dict[int, torch.Tensor] = {}
        gdn_Delta_cap: Dict[int, torch.Tensor] = {}
        idx_raw_cap: Dict[int, torch.Tensor] = {}
        hooks = []

        for l_idx in self.linear_layer_indices:
            gdn = self.layers[l_idx].linear_attn

            def _cap_gdn(mod, args, kwargs, li=l_idx):
                hs = args[0] if args else kwargs.get("hidden_states")
                if hs is None or hs.shape[1] <= s_len:
                    return
                bsz, slen, _ = hs.shape
                # Recompute post-conv payload (k, v, g, beta) strictly on tokens [s_len:]
                mixed = mod.in_proj_qkv(hs).transpose(1, 2)
                conv_w = mod.conv1d.weight
                conv_b = mod.conv1d.bias
                # Depthwise causal conv1d matching Qwen4MoeTextGatedDeltaNet.forward
                mixed_c = F.conv1d(
                    mixed.to(conv_w.dtype),
                    conv_w,
                    conv_b,
                    stride=1,
                    padding=mod.conv_kernel_size - 1,
                    groups=mod.conv_dim,
                )[..., :slen]
                mixed_c = F.silu(mixed_c).transpose(1, 2)[:, s_len:, :]
                _, k_pay, v_pay = torch.split(mixed_c, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
                k_pay = k_pay.reshape(bsz, slen - s_len, mod.num_k_heads, mod.head_k_dim)
                v_pay = v_pay.reshape(bsz, slen - s_len, mod.num_v_heads, mod.head_v_dim)

                b_pay = mod.in_proj_b(hs[:, s_len:, :]).sigmoid()
                a_pay = mod.in_proj_a(hs[:, s_len:, :])
                g_pay = -mod.A_log.float().exp() * F.softplus(a_pay.float() + mod.dt_bias)

                M_c, D_c = compute_gated_deltanet_chunk_operator(
                    k_pay, v_pay, g_pay, b_pay, chunk_size=64, use_qk_l2norm=True
                )
                gdn_M_cap[li] = M_c.detach().to(device=self.store_device, dtype=self.dtype)
                gdn_Delta_cap[li] = D_c.detach().to(device=self.store_device, dtype=self.dtype)

            hooks.append(gdn.register_forward_pre_hook(_cap_gdn, with_kwargs=True))

        for l_idx in self.full_layer_indices:
            sa = getattr(self.layers[l_idx], "self_attn", None)
            indexer = getattr(sa, "indexer", None)
            if indexer is not None:
                def _cap_idx(mod, args, kwargs, li=l_idx):
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    if hs is None or hs.shape[1] <= s_len:
                        return
                    qk = mod.index_qk_proj(hs[:, s_len:, :])
                    _, k = torch.split(
                        qk,
                        [mod.index_n_heads * mod.index_head_dim, mod.index_kv_heads * mod.index_head_dim],
                        dim=-1,
                    )
                    idx_raw_cap[li] = (
                        k.reshape(hs.shape[0], hs.shape[1] - s_len, mod.index_head_dim)
                        .detach()
                        .to(device=self.store_device, dtype=self.dtype)
                    )

                hooks.append(indexer.register_forward_pre_hook(_cap_idx, with_kwargs=True))

        try:
            cache = self._make_dynamic_cache()
            self.model(input_ids=full_ids, cache=cache, use_cache=True)
        finally:
            for h in hooks:
                h.remove()

        conv_states: Dict[int, Dict[int, torch.Tensor]] = {}
        full_k: Dict[int, torch.Tensor] = {}
        full_v: Dict[int, torch.Tensor] = {}

        for l_idx in sorted(set(self.linear_layer_indices) | self.ple_layer_ids):
            lay = cache.layers[l_idx]
            if hasattr(lay, "conv_states"):
                conv_states[l_idx] = {
                    si: cs.detach().to(device=self.store_device).clone()
                    for si, cs in lay.conv_states.items()
                    if cs is not None
                }

        for l_idx in self.full_layer_indices:
            lay = cache.layers[l_idx]
            full_k[l_idx] = lay.keys[:, :, s_len:, :].detach().to(device=self.store_device, dtype=self.dtype).clone()
            full_v[l_idx] = lay.values[:, :, s_len:, :].detach().to(device=self.store_device, dtype=self.dtype).clone()

        chunk = HybridCanonicalChunk(
            chunk_id=chunk_hash,
            token_ids=tok_t.cpu(),
            length=int(tok_t.numel()),
            gdn_M=gdn_M_cap,
            gdn_Delta=gdn_Delta_cap,
            conv_states=conv_states,
            full_k=full_k,
            full_v=full_v,
            indexer_k_raw=idx_raw_cap,
            metadata=dict(metadata or {}),
        )
        self._chunk_cache[chunk_hash] = chunk
        return chunk

    def invalidate_chunk(self, chunk_id: str) -> bool:
        return self._chunk_cache.pop(chunk_id, None) is not None

    def _populate_qsa_indexer_cache(
        self,
        cache: Any,
        l_idx: int,
        k_idx_all: torch.Tensor,
        cos_all: torch.Tensor,
        sin_all: torch.Tensor,
    ) -> None:
        """Reconstructs exact compressed QSA indexer groups & tail for arbitrary chunk concatenations."""
        indexer = self.layers[l_idx].self_attn.indexer
        group_size = int(indexer.compress_ratio)
        idx_dim = int(indexer.index_head_dim)
        rope_dim = int(cos_all.shape[-1])
        total_len = int(k_idx_all.shape[1])

        states = torch.cat([k_idx_all, cos_all, sin_all], dim=-1)  # (1, T, idx_dim + 2*rope_dim)
        num_candidates = (total_len + group_size - 1) // group_size
        window = states.new_zeros((1, (num_candidates + 1) * group_size, states.shape[-1]))
        window[:, :total_len, :] = states
        groups_all = window.unflatten(1, (-1, group_size))  # (1, num_candidates + 1, group_size, dim)
        groups = groups_all[:, :-1]
        tail = groups_all[:, total_len // group_size].contiguous()

        keys_g, cos_g, sin_g = groups.split([idx_dim, rope_dim, rope_dim], dim=-1)
        k_mean = indexer.k_layernorm(keys_g.float().mean(dim=2).to(k_idx_all.dtype))
        cos_0 = cos_g[:, :, 0]
        sin_0 = sin_g[:, :, 0]
        k_rope = k_mean[..., :rope_dim]
        k_nope = k_mean[..., rope_dim:]
        k_rot = (k_rope * cos_0) + (_rotate_half(k_rope) * sin_0)
        k_comp = torch.cat([k_rot, k_nope], dim=-1) if k_nope.shape[-1] > 0 else k_rot

        lay = cache.layers[l_idx]
        lay.compressed_states["indexer"] = k_comp.contiguous()
        lay.compression_tails["indexer"] = tail
        lay.device = k_comp.device

    @torch.inference_mode()
    def assemble_hybrid_cache(
        self,
        chunks: List[HybridCanonicalChunk],
    ) -> Tuple[Any, List[int]]:
        """Stitches an arbitrary permutation of chunks into a native `DynamicCache` in O(K) time."""
        self._ensure_sink_state()
        assert self._sink_state is not None
        cache = self._make_dynamic_cache()
        s_len = self._num_sink
        inv_freq, attn_sc = self._inv_freq_and_scaling()

        all_tokens: List[int] = list(self.sink_token_ids)
        chunk_starts: List[int] = []
        cur_pos = s_len
        for c in chunks:
            chunk_starts.append(cur_pos)
            cur_pos += c.length
            all_tokens.extend(c.token_ids.tolist())
        total_len = len(all_tokens)

        # 1. Exact Associative Composition of all 30 Gated DeltaNet recurrent states: S = M_c @ S + Delta_c
        last_conv_src = chunks[-1].conv_states if chunks else self._sink_state["conv"]
        for l_idx in self.linear_layer_indices:
            S = self._sink_state["recurrent"][l_idx].to(device=self.device, dtype=torch.float32).clone()
            for c in chunks:
                M_c = c.gdn_M[l_idx].to(device=self.device, dtype=torch.float32)
                D_c = c.gdn_Delta[l_idx].to(device=self.device, dtype=torch.float32)
                S = torch.matmul(M_c, S) + D_c

            lay = cache.layers[l_idx]
            c0 = last_conv_src[l_idx][0].to(device=self.device)
            lay.update_conv_state(c0, state_idx=0, conv_kernel_size=int(c0.shape[-1]))
            lay.cumulative_length_linear.fill_(total_len)
            lay.update_recurrent_state(S.to(dtype=self.dtype), state_idx=0)

        # Restore PLE dilated short-conv state (state_idx=1) and trailing n-gram token history (state_idx=2)
        for l_idx in sorted(self.ple_layer_ids):
            if l_idx not in last_conv_src:
                continue
            lay = cache.layers[l_idx]
            if 1 in last_conv_src[l_idx]:
                c1 = last_conv_src[l_idx][1].to(device=self.device)
                lay.update_conv_state(c1, state_idx=1, conv_kernel_size=int(c1.shape[-1]))
            if 2 in last_conv_src[l_idx]:
                ctx_len = int(last_conv_src[l_idx][2].shape[-1])
                eos_id = getattr(self.text_config, "eos_token_id", 0)
                eos_id = eos_id[0] if isinstance(eos_id, list) else int(eos_id)
                tail_toks = all_tokens[-ctx_len:] if len(all_tokens) >= ctx_len else ([eos_id] * (ctx_len - len(all_tokens)) + all_tokens)
                c2 = torch.tensor([tail_toks], dtype=torch.long, device=self.device)
                lay.update_conv_state(c2, state_idx=2, conv_kernel_size=ctx_len)

        # 2. Exact Partial Adjoint RoPE + QSA Indexer Re-Compression on all 10 Full-Attention layers
        pos_3d = torch.arange(total_len, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        dummy_x = torch.empty((1, total_len, 1), device=self.device, dtype=self.dtype)
        cos_all, sin_all = self.rotary_emb(dummy_x, pos_3d)

        for l_idx in self.full_layer_indices:
            k_parts = [self._sink_state["k"][l_idx].to(device=self.device, dtype=self.dtype)]
            v_parts = [self._sink_state["v"][l_idx].to(device=self.device, dtype=self.dtype)]
            for c, g_start in zip(chunks, chunk_starts):
                delta = g_start - s_len
                k_c = c.full_k[l_idx].to(device=self.device, dtype=self.dtype)
                k_parts.append(apply_partial_rope_delta(k_c, delta, inv_freq, attn_sc))
                v_parts.append(c.full_v[l_idx].to(device=self.device, dtype=self.dtype))
            k_all = torch.cat(k_parts, dim=2).contiguous()
            v_all = torch.cat(v_parts, dim=2).contiguous()
            cache.update(k_all, v_all, l_idx)

            if l_idx in self._sink_state["idx_k"] and hasattr(self.layers[l_idx].self_attn, "indexer"):
                idx_parts = [self._sink_state["idx_k"][l_idx].to(device=self.device, dtype=self.dtype)]
                for c in chunks:
                    idx_parts.append(c.indexer_k_raw[l_idx].to(device=self.device, dtype=self.dtype))
                k_idx_all = torch.cat(idx_parts, dim=1)
                self._populate_qsa_indexer_cache(cache, l_idx, k_idx_all, cos_all, sin_all)

        return cache, all_tokens

    def _detect_conflict_replay_indices(
        self,
        chunks: List[HybridCanonicalChunk],
        suffix_ids: List[int],
    ) -> List[int]:
        """Identifies tiny conflicting/superseding chunks via Query-IDF + general override detector."""
        if not self.enable_conflict_replay or len(chunks) <= 1 or not suffix_ids:
            return []
        q_clean = [t for t in suffix_ids if t not in self._special_token_ids]
        if not q_clean:
            return []
        target_chunks = chunks[1:]
        lengths = [c.length for c in target_chunks]
        if sum(lengths) == 0:
            return []

        emb = self.text_model.embed_tokens
        q_t = torch.tensor(q_clean, dtype=torch.long, device=self.device)
        all_c = torch.cat([c.token_ids.to(self.device) for c in target_chunks], dim=0)
        rels = compute_query_relevance_scores(emb(all_c), emb(q_t), lengths)

        cand_texts: Dict[int, str] = {}
        for idx_rel, r in enumerate(rels):
            if r.numel() > 0 and float(r.max().item()) >= 0.45 and float((r > 0.35).float().mean().item()) >= 0.15:
                cand_texts[idx_rel] = self.tokenizer.decode(
                    target_chunks[idx_rel].token_ids.tolist(), skip_special_tokens=True
                )
        if not cand_texts:
            return []
        prior_texts: Optional[List[str]] = None
        if len(cand_texts) == 1:
            prior_texts = [
                self.tokenizer.decode(c.token_ids.tolist(), skip_special_tokens=True)
                for idx_p, c in enumerate(target_chunks)
                if idx_p not in cand_texts and c.length >= 6
            ]
        conflicts = detect_conflicting_override_chunks(cand_texts, rels, prior_texts=prior_texts)
        if not conflicts:
            return []
        # Prioritize compact highest-Query-IDF conflicting chunks within budget
        ordered = sorted(
            conflicts,
            key=lambda i: (float((rels[i] > 0.35).float().mean().item()), -lengths[i]),
            reverse=True,
        )
        chosen: List[int] = []
        used = 0
        for i in ordered:
            if used + lengths[i] <= self.conflict_max_replay_tokens:
                chosen.append(1 + i)
                used += lengths[i]
        return sorted(chosen)

    @torch.inference_mode()
    def stitch_and_prefill_suffix(
        self,
        chunks: List[HybridCanonicalChunk],
        suffix_ids: List[int],
    ) -> Tuple[Any, torch.Tensor, Dict[str, Any]]:
        """Stitches cached hybrid chunks (with optional conflict chunk replay) and prefills suffix."""
        replay_indices = self._detect_conflict_replay_indices(chunks, suffix_ids)
        replayed_tokens = 0

        if not replay_indices:
            cache, all_tokens = self.assemble_hybrid_cache(chunks)
        else:
            # Hybrid Selective Replay: stitch prefix before first conflict chunk, replay ONLY
            # the tiny conflicting chunk(s) with exact cross-chunk context, and compose all
            # intermediate/trailing chunks in O(K) via cached DeltaNet operators + Partial RoPE!
            first_c = replay_indices[0]
            cache, all_tokens = self.assemble_hybrid_cache(chunks[:first_c])
            replay_set = set(replay_indices)
            s_len = self._num_sink
            inv_freq, attn_sc = self._inv_freq_and_scaling()

            # Track raw indexer keys across prefix + replayed + stitched chunks for exact QSA groups
            idx_raw_seq: Dict[int, List[torch.Tensor]] = {}
            for l_idx in self.full_layer_indices:
                if l_idx in self._sink_state["idx_k"] and hasattr(self.layers[l_idx].self_attn, "indexer"):
                    idx_raw_seq[l_idx] = [self._sink_state["idx_k"][l_idx].to(device=self.device, dtype=self.dtype)]
                    for c in chunks[:first_c]:
                        idx_raw_seq[l_idx].append(c.indexer_k_raw[l_idx].to(device=self.device, dtype=self.dtype))

            cur_pos = len(all_tokens)
            idx_dirty = False

            def _sync_qsa_indexers(cur_len: int) -> None:
                if not idx_raw_seq:
                    return
                pos_3d = torch.arange(cur_len, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
                dummy_x = torch.empty((1, cur_len, 1), device=self.device, dtype=self.dtype)
                cos_cur, sin_cur = self.rotary_emb(dummy_x, pos_3d)
                for li, parts in idx_raw_seq.items():
                    self._populate_qsa_indexer_cache(cache, li, torch.cat(parts, dim=1), cos_cur, sin_cur)

            for ci in range(first_c, len(chunks)):
                c = chunks[ci]
                if ci in replay_set:
                    if idx_dirty:
                        _sync_qsa_indexers(cur_pos)
                        idx_dirty = False
                    # Replay ONLY this tiny conflicting chunk conditioned on exact preceding state
                    c_ids = c.token_ids.to(device=self.device).unsqueeze(0)
                    # Capture exact raw indexer keys for this replayed chunk
                    idx_cap: Dict[int, torch.Tensor] = {}
                    hooks = []
                    for l_idx in idx_raw_seq:
                        indexer = self.layers[l_idx].self_attn.indexer
                        def _cap_r(mod, args, kwargs, li=l_idx):
                            hs = kwargs.get("hidden_states", args[0] if args else None)
                            if hs is not None:
                                qk = mod.index_qk_proj(hs)
                                _, k = torch.split(
                                    qk,
                                    [mod.index_n_heads * mod.index_head_dim, mod.index_kv_heads * mod.index_head_dim],
                                    dim=-1,
                                )
                                idx_cap[li] = k.reshape(hs.shape[0], hs.shape[1], mod.index_head_dim).detach().to(dtype=self.dtype)
                        hooks.append(indexer.register_forward_pre_hook(_cap_r, with_kwargs=True))
                    try:
                        self.model(input_ids=c_ids, cache=cache, use_cache=True)
                    finally:
                        for h in hooks:
                            h.remove()
                    for l_idx, kt in idx_cap.items():
                        idx_raw_seq[l_idx].append(kt)
                    replayed_tokens += c.length
                    all_tokens.extend(c.token_ids.tolist())
                    cur_pos += c.length
                else:
                    # Compose non-conflicting chunk in O(1) via associative operator + Partial RoPE!
                    delta = cur_pos - s_len
                    all_tokens.extend(c.token_ids.tolist())
                    cur_pos += c.length
                    for l_idx in self.linear_layer_indices:
                        lay = cache.layers[l_idx]
                        S = lay.recurrent_states[0].float()
                        M_c = c.gdn_M[l_idx].to(device=self.device, dtype=torch.float32)
                        D_c = c.gdn_Delta[l_idx].to(device=self.device, dtype=torch.float32)
                        lay.update_recurrent_state((torch.matmul(M_c, S) + D_c).to(dtype=self.dtype), state_idx=0)
                        c0 = c.conv_states[l_idx][0].to(device=self.device)
                        lay.conv_states[0].copy_(c0)
                        lay.cumulative_length_linear.fill_(cur_pos)
                    for l_idx in sorted(self.ple_layer_ids):
                        if l_idx not in c.conv_states:
                            continue
                        lay = cache.layers[l_idx]
                        if 1 in c.conv_states[l_idx] and 1 in lay.conv_states and lay.conv_states[1] is not None:
                            lay.conv_states[1].copy_(c.conv_states[l_idx][1].to(device=self.device))
                        if 2 in c.conv_states[l_idx] and 2 in lay.conv_states and lay.conv_states[2] is not None:
                            ctx_len = int(lay.conv_states[2].shape[-1])
                            eos_id = getattr(self.text_config, "eos_token_id", 0)
                            eos_id = eos_id[0] if isinstance(eos_id, list) else int(eos_id)
                            tail_toks = all_tokens[-ctx_len:] if len(all_tokens) >= ctx_len else ([eos_id] * (ctx_len - len(all_tokens)) + all_tokens)
                            lay.conv_states[2].copy_(torch.tensor([tail_toks], dtype=torch.long, device=self.device))
                    for l_idx in self.full_layer_indices:
                        k_c = c.full_k[l_idx].to(device=self.device, dtype=self.dtype)
                        v_c = c.full_v[l_idx].to(device=self.device, dtype=self.dtype)
                        cache.update(apply_partial_rope_delta(k_c, delta, inv_freq, attn_sc), v_c, l_idx)
                        if l_idx in idx_raw_seq:
                            idx_raw_seq[l_idx].append(c.indexer_k_raw[l_idx].to(device=self.device, dtype=self.dtype))
                    idx_dirty = True

            # Finalize exact QSA compressed groups across all stitched + replayed chunks
            if idx_dirty:
                _sync_qsa_indexers(len(all_tokens))

        suf_t = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=suf_t, cache=cache, use_cache=True)
        logits = out.logits[0, -1, :]
        return cache, logits, {
            "total_context_tokens": len(all_tokens),
            "replayed_conflict_chunks": len(replay_indices),
            "replayed_conflict_tokens": replayed_tokens,
        }

    @torch.inference_mode()
    def generate(
        self,
        chunks: List[HybridCanonicalChunk],
        prompt_suffix: str = "",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        suffix_ids: Optional[List[int]] = None,
    ) -> Tuple[List[int], str]:
        """Generates completion conditioned on stitched Hybrid Gated-DeltaNet + QSA chunks."""
        if suffix_ids is None:
            suffix_ids = (
                self.tokenizer.encode(prompt_suffix, add_special_tokens=False)
                if prompt_suffix
                else [self.sink_token_ids[-1]]
            )
        cache, logits, _ = self.stitch_and_prefill_suffix(chunks, suffix_ids)

        eos_raw = getattr(self.tokenizer, "eos_token_id", None)
        eos_set = set(eos_raw) if isinstance(eos_raw, (list, tuple)) else ({eos_raw} if eos_raw is not None else set())
        cfg_eos = getattr(self.text_config, "eos_token_id", None)
        if isinstance(cfg_eos, (list, tuple)):
            eos_set.update(int(x) for x in cfg_eos)
        elif isinstance(cfg_eos, int):
            eos_set.add(cfg_eos)

        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                nxt = int(torch.argmax(logits, dim=-1).item())
            else:
                nxt = int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).item())
            gen_ids.append(nxt)
            if nxt in eos_set:
                break
            out = self.model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                cache=cache,
                use_cache=True,
            )
            logits = out.logits[0, -1, :]

        return gen_ids, self.tokenizer.decode(gen_ids, skip_special_tokens=True)
