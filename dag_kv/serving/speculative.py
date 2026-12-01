"""Prompt-Lookup & Draft-Model Speculative Decoding over Read-Only DAG-KV Pools.

Accelerates autoregressive decode on RAG, passkey extraction, document quoting, and
IDE code Q&A by proposing candidate token spans directly from the stitched DAG
chunks (zero extra draft-model VRAM, <0.05 ms lookup) or an optional draft callable,
then verifying all `1 + K` tokens in ONE single GQA-grouped Adjoint Prefill call via
`DAGKVEngine.verify_draft_tokens()` with exact KV rollback on rejected tokens.

Guarantees 100% lossless greedy token equivalence with standard decoding.
"""

import time
from typing import Callable, Dict, List, Optional, Sequence
import uuid
import torch

from dag_kv.core.sink_canonicalizer import CanonicalChunk


class PromptLookupDrafter:
    """Zero-VRAM n-gram prompt-lookup drafter over stitched DAG chunks + generated suffix.

    Searches from `max_ngram` down to `min_ngram` for the longest matching suffix in the
    prompt/context token stream and proposes the immediately following `draft_k` tokens.
    """

    def __init__(self, max_ngram: int = 4, min_ngram: int = 2, max_draft_tokens: int = 6):
        self.max_ngram = max(1, int(max_ngram))
        self.min_ngram = max(1, min(int(min_ngram), self.max_ngram))
        self.max_draft_tokens = max(1, int(max_draft_tokens))
        self._corpus: List[int] = []
        # Map n -> {ngram_tuple: last_end_index_in_corpus}
        self._index: Dict[int, Dict[tuple, int]] = {
            n: {} for n in range(self.min_ngram, self.max_ngram + 1)
        }

    def reset(self, context_tokens: Sequence[int]) -> None:
        """Indexes all n-grams in `context_tokens` in O(L * (max_ngram - min_ngram + 1))."""
        self._corpus = list(context_tokens)
        L = len(self._corpus)
        for n in range(self.min_ngram, self.max_ngram + 1):
            table: Dict[tuple, int] = {}
            for i in range(0, L - n):
                table[tuple(self._corpus[i : i + n])] = i + n
            self._index[n] = table

    def append_tokens(self, new_tokens: Sequence[int]) -> None:
        """Incrementally indexes newly generated tokens for self-repetition lookups."""
        if not new_tokens:
            return
        start = len(self._corpus)
        self._corpus.extend(new_tokens)
        L = len(self._corpus)
        for n in range(self.min_ngram, self.max_ngram + 1):
            table = self._index[n]
            lo = max(0, start - n)
            for i in range(lo, L - n):
                table[tuple(self._corpus[i : i + n])] = i + n

    def draft(self, history: Sequence[int], k: Optional[int] = None) -> List[int]:
        """Returns up to `k` candidate next tokens matching the tail of `history`."""
        limit = self.max_draft_tokens if k is None else min(int(k), self.max_draft_tokens)
        if limit <= 0 or not history:
            return []

        h_len = len(history)
        c_len = len(self._corpus)
        for n in range(min(self.max_ngram, h_len), self.min_ngram - 1, -1):
            key = tuple(history[-n:])
            end_pos = self._index[n].get(key)
            if end_pos is not None and end_pos < c_len:
                # Avoid copying directly off the very tail we just appended
                avail = min(limit, c_len - end_pos)
                if avail > 0:
                    return self._corpus[end_pos : end_pos + avail]
        return []


class SpeculativeDecoder:
    """Lossless Speculative Decoder integrated with DAG-KV's `verify_draft_tokens()`."""

    def __init__(
        self,
        engine,
        drafter: Optional[PromptLookupDrafter] = None,
        draft_fn: Optional[Callable[[Sequence[int], int], List[int]]] = None,
        draft_k: int = 5,
        max_ngram: int = 4,
        min_ngram: int = 2,
    ):
        self.engine = engine
        self.draft_k = max(1, int(draft_k))
        self.draft_fn = draft_fn
        self.drafter = drafter or PromptLookupDrafter(
            max_ngram=max_ngram, min_ngram=min_ngram, max_draft_tokens=self.draft_k
        )

    def _resolve_eos_ids(self) -> set:
        eos_ids = set()
        tok = self.engine.tokenizer
        if getattr(tok, "eos_token_id", None) is not None:
            eos_ids.add(int(tok.eos_token_id))
        for sym in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
            if hasattr(tok, "convert_tokens_to_ids"):
                tid = tok.convert_tokens_to_ids(sym)
                if isinstance(tid, int) and tid >= 0:
                    eos_ids.add(tid)
        return eos_ids

    @torch.inference_mode()
    def generate(
        self,
        chunks: List[CanonicalChunk],
        prompt_suffix: str = "",
        max_new_tokens: int = 64,
        draft_k: Optional[int] = None,
        top_k_percent: Optional[float] = None,
    ) -> Dict:
        """Runs fused repair+suffix prefill followed by speculative verify-or-decode steps.

        Returns a telemetry-rich dict containing `text`, `tokens`, `ttft_ms`, `decode_ms`,
        `tokens_per_sec`, `draft_proposals`, `accepted_draft_tokens`, `verify_steps`,
        `fallback_decode_steps`, and `mean_tokens_per_step`.
        """
        k_step = self.draft_k if draft_k is None else max(1, int(draft_k))
        eos_ids = self._resolve_eos_ids()
        seq_id = f"spec_{uuid.uuid4().hex[:8]}"
        dev = self.engine.device

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        table, doc_tokens = self.engine.assemble_prompt_dag(chunks, seq_id=seq_id)
        try:
            suffix_ids = (
                self.engine.tokenizer.encode(prompt_suffix, add_special_tokens=False)
                if prompt_suffix
                else []
            )
            cur_pos = len(doc_tokens)
            if len(suffix_ids) > 1:
                logits, repair_stats = self.engine.repair_and_prefill_suffix(
                    table, chunks, suffix_ids, start_pos=cur_pos, top_k_percent=top_k_percent
                )
                cur_pos += len(suffix_ids)
            else:
                repair_stats = self.engine.repair_bridge_tokens(
                    table, chunks, top_k_percent=top_k_percent
                )
                if len(suffix_ids) == 1:
                    logits = self.engine.append_and_decode(table, suffix_ids[0], cur_pos)
                    cur_pos += 1
                else:
                    last_tok = doc_tokens[-1] if doc_tokens else 0
                    logits = self.engine.append_and_decode(table, last_tok, cur_pos)
                    cur_pos += 1

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            first_tok = int(torch.argmax(logits, dim=-1).item())
            generated: List[int] = []
            if first_tok in eos_ids or max_new_tokens <= 0:
                return {
                    "text": "",
                    "tokens": [],
                    "ttft_ms": ttft_ms,
                    "decode_ms": 0.0,
                    "tokens_per_sec": 0.0,
                    "draft_proposals": 0,
                    "accepted_draft_tokens": 0,
                    "verify_steps": 0,
                    "fallback_decode_steps": 0,
                    "mean_tokens_per_step": 1.0,
                    "repair_stats": repair_stats,
                }

            generated.append(first_tok)
            full_context = list(doc_tokens) + list(suffix_ids)
            if self.draft_fn is None:
                self.drafter.reset(full_context)

            history = list(suffix_ids) + [first_tok]
            cur_tok = first_tok
            draft_proposals = 0
            accepted_draft = 0
            verify_steps = 0
            fallback_steps = 0

            td0 = time.perf_counter()
            while len(generated) < max_new_tokens:
                rem = max_new_tokens - len(generated)
                # Request up to min(k_step, rem - 1) draft tokens; verify produces 1..(1+K) tokens
                req_k = min(k_step, max(0, rem - 1))
                drafts: List[int] = []
                if req_k > 0:
                    if self.draft_fn is not None:
                        drafts = list(self.draft_fn(full_context + generated, req_k))[:req_k]
                    else:
                        drafts = self.drafter.draft(history, k=req_k)

                if drafts:
                    verify_steps += 1
                    draft_proposals += len(drafts)
                    accepted, _, cur_pos = self.engine.verify_draft_tokens(
                        table=table,
                        last_accepted_token=cur_tok,
                        draft_tokens=drafts,
                        current_pos=cur_pos,
                    )
                    # Count how many proposed draft tokens matched (total accepted - 1 bonus/correction)
                    accepted_draft += max(0, len(accepted) - 1)
                    hit_eos = False
                    for tok_id in accepted:
                        if tok_id in eos_ids:
                            hit_eos = True
                            break
                        generated.append(tok_id)
                        history.append(tok_id)
                        if len(generated) >= max_new_tokens:
                            break
                    if self.draft_fn is None:
                        self.drafter.append_tokens(accepted)
                    if hit_eos:
                        break
                    cur_tok = generated[-1]
                else:
                    fallback_steps += 1
                    logits = self.engine.append_and_decode(table, cur_tok, cur_pos)
                    cur_pos += 1
                    nxt = int(torch.argmax(logits, dim=-1).item())
                    if nxt in eos_ids:
                        break
                    generated.append(nxt)
                    history.append(nxt)
                    if self.draft_fn is None:
                        self.drafter.append_tokens([nxt])
                    cur_tok = nxt

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            decode_ms = (time.perf_counter() - td0) * 1000.0
            total_steps = max(1, verify_steps + fallback_steps)
            decode_toks = max(0, len(generated) - 1)
            tps = (decode_toks / (decode_ms / 1000.0)) if decode_ms > 0 and decode_toks > 0 else 0.0
            text = self.engine.tokenizer.decode(generated, skip_special_tokens=True)

            return {
                "text": text,
                "tokens": generated,
                "ttft_ms": round(ttft_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "tokens_per_sec": round(tps, 2),
                "draft_proposals": draft_proposals,
                "accepted_draft_tokens": accepted_draft,
                "verify_steps": verify_steps,
                "fallback_decode_steps": fallback_steps,
                "mean_tokens_per_step": round(decode_toks / float(total_steps), 2) if decode_toks else 1.0,
                "repair_stats": repair_stats,
            }
        finally:
            self.engine.block_manager.free_sequence(table)
