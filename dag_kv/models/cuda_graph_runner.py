"""CUDA Graph Decode Runner for Low-Latency DAG-KV Decode Steps.

Eliminates per-layer Python dispatch and kernel-launch overhead during decode by
capturing the entire transformer layer loop (`embed -> L layers of QKV + fused KV write
+ Triton Adjoint PagedAttention + MLP -> norm -> lm_head`) into a static-buffer
`torch.cuda.CUDAGraph`.

Because DAG-KV's paged block tables (`block_tables`, `offset_tables`, `block_starts`,
`valid_lens`, `seq_lens`) have fixed shape `(B, max_blocks_cap)` with trailing unused
slots masked via `valid_lens = 0`, the exact same captured graph replays seamlessly
across arbitrary chunk permutations and growing sequence lengths up to
`max_blocks_cap * block_size` tokens.
"""

from typing import List, Optional, Tuple
import torch

from dag_kv.core.block_manager import OffsetBlockTable


class CUDAGraphDecodeRunner:
    """Captures and replays a static-buffer CUDA Graph for a fixed `(batch_size, max_blocks_cap)`."""

    def __init__(
        self,
        engine,
        batch_size: int = 1,
        max_blocks_cap: int = 256,
        warmup_iters: int = 3,
    ):
        if engine.device.type != "cuda":
            raise RuntimeError("CUDAGraphDecodeRunner requires a CUDA device")
        if engine.kv_device != engine.device:
            raise RuntimeError("CUDAGraphDecodeRunner requires KV pool on the same CUDA device")

        self.engine = engine
        self.device = engine.device
        self.batch_size = int(batch_size)
        self.max_blocks_cap = int(max_blocks_cap)
        self.graph: Optional[torch.cuda.CUDAGraph] = None

        B = self.batch_size
        M = self.max_blocks_cap
        dev = self.device

        # Static input buffers populated in-place before each replay()
        self.static_inp = torch.zeros((B, 1), dtype=torch.long, device=dev)
        self.static_pos = torch.zeros((B,), dtype=torch.float32, device=dev)
        self.static_phys = torch.zeros((B,), dtype=torch.long, device=dev)
        self.static_slots = torch.zeros((B,), dtype=torch.long, device=dev)
        self.static_bt = torch.zeros((B, M), dtype=torch.int32, device=dev)
        self.static_ot = torch.zeros((B, M), dtype=torch.int32, device=dev)
        self.static_bs = torch.zeros((B, M), dtype=torch.int32, device=dev)
        self.static_vl = torch.zeros((B, M), dtype=torch.int32, device=dev)
        self.static_sl = torch.ones((B,), dtype=torch.int32, device=dev)
        self.static_logits: Optional[torch.Tensor] = None

        # Reserve a single scratch physical block so warmup/capture writes never touch live chunks
        self._scratch_pid = engine.block_manager.allocate_block(is_canonical=False)
        try:
            self.static_phys.fill_(self._scratch_pid)
            self.static_bt[:, 0] = self._scratch_pid
            self.static_vl[:, 0] = 1
            self._capture(warmup_iters=warmup_iters)
        finally:
            engine.block_manager.free_block(self._scratch_pid)
            self._scratch_pid = None

    def _capture(self, warmup_iters: int = 3) -> None:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(max(2, warmup_iters)):
                _ = self.engine._forward_decode_tensors(
                    self.static_inp,
                    self.static_pos,
                    self.static_phys,
                    self.static_slots,
                    self.static_bt,
                    self.static_ot,
                    self.static_bs,
                    self.static_vl,
                    self.static_sl,
                )
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.inference_mode():
            self.static_logits = self.engine._forward_decode_tensors(
                self.static_inp,
                self.static_pos,
                self.static_phys,
                self.static_slots,
                self.static_bt,
                self.static_ot,
                self.static_bs,
                self.static_vl,
                self.static_sl,
            )
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def replay(
        self,
        token_ids: List[int],
        current_positions: List[int],
        phys_list: List[int],
        slot_list: List[int],
        tables: List[OffsetBlockTable],
    ) -> torch.Tensor:
        """Populates static GPU buffers and replays the captured CUDA Graph."""
        B = self.batch_size
        M = self.max_blocks_cap
        dev = self.device

        self.static_inp.copy_(torch.tensor(token_ids, dtype=torch.long, device=dev).unsqueeze(1))
        self.static_pos.copy_(torch.tensor(current_positions, dtype=torch.float32, device=dev))
        self.static_phys.copy_(torch.tensor(phys_list, dtype=torch.long, device=dev))
        self.static_slots.copy_(torch.tensor(slot_list, dtype=torch.long, device=dev))

        self.static_bt.zero_()
        self.static_ot.zero_()
        self.static_bs.zero_()
        self.static_vl.zero_()
        for i, t in enumerate(tables):
            n_b = len(t.blocks)
            assert n_b <= M, f"Sequence has {n_b} blocks exceeding captured CUDA Graph cap {M}"
            self.static_bt[i, :n_b].copy_(t.get_physical_indices(device=dev))
            self.static_ot[i, :n_b].copy_(t.get_deltas(device=dev))
            self.static_bs[i, :n_b].copy_(t.get_block_starts(device=dev))
            self.static_vl[i, :n_b].copy_(t.get_valid_tokens(device=dev))
            self.static_sl[i] = current_positions[i] + 1

        self.graph.replay()
        return self.static_logits.clone()
