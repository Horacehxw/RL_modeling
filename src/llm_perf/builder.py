"""Builder: converts ModelConfig + ParallelismConfig into SimOp sequences.

Parallelism shapes are divided HERE — ops.py knows nothing about TP/EP.
Each op produces a SimOp with name, stream, duration, depends_on,
weight_bytes, and output_bytes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from llm_perf import ops
from llm_perf.config import (
    HardwareConfig,
    LayerConfig,
    ModelConfig,
    ParallelismConfig,
    Phase,
    WorkloadConfig,
)


def _split_stages(
    all_layers: List[LayerConfig], pp: int
) -> List[List[LayerConfig]]:
    """Split layers into pp pipeline stages, allowing uneven distribution.

    When num_layers is not divisible by pp, the first (num_layers % pp) stages
    get one extra layer — matching Megatron-LM's behavior.

    E.g. 51 layers / pp=8 → [7, 7, 7, 6, 6, 6, 6, 6]
    """
    n = len(all_layers)
    base = n // pp
    remainder = n % pp
    stages = []
    offset = 0
    for i in range(pp):
        count = base + (1 if i < remainder else 0)
        stages.append(all_layers[offset : offset + count])
        offset += count
    return stages


def _validate_parallelism(
    all_layers: List[LayerConfig], parallel_cfg: ParallelismConfig
):
    """Validate parallelism config against model dimensions."""
    tp = parallel_cfg.tp
    pp = parallel_cfg.pp

    if pp > len(all_layers):
        raise ValueError(
            f"pp={pp} exceeds num_layers={len(all_layers)}. "
            f"pp must be <= number of model layers."
        )

    for i, layer in enumerate(all_layers):
        if layer.num_heads % tp != 0:
            raise ValueError(
                f"Layer {i}: num_heads={layer.num_heads} not divisible by tp={tp}. "
                f"Choose tp that evenly divides num_heads."
            )
        if layer.attention in ("GQA", "MHA", "SWA") and layer.num_kv_heads % tp != 0:
            raise ValueError(
                f"Layer {i}: num_kv_heads={layer.num_kv_heads} not divisible by tp={tp}. "
                f"Choose tp that evenly divides num_kv_heads."
            )
        if layer.ffn == "SwiGLU" and layer.intermediate_size % tp != 0:
            raise ValueError(
                f"Layer {i}: intermediate_size={layer.intermediate_size} not divisible by tp={tp}. "
                f"Choose tp that evenly divides intermediate_size."
            )
        if layer.attention == "DSA" and layer.compress_ratio == 4 and layer.index_n_heads % tp != 0:
            raise ValueError(
                f"Layer {i}: index_n_heads={layer.index_n_heads} not divisible by tp={tp}. "
                f"Choose tp that evenly divides index_n_heads for DSA C4A layers."
            )


@dataclass
class SimOp:
    name: str
    stream: str  # "compute", "tp_comm", "ep_comm", "dp_comm"
    duration: float  # seconds
    depends_on: List[int] = field(default_factory=list)
    weight_bytes: float = 0
    output_bytes: float = 0
    comm_bytes: float = 0  # communication volume in bytes (for comm ops)
    consumers: Optional[List[int]] = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_intra_node(group_size: int, hw: HardwareConfig) -> bool:
    return group_size <= hw.devices_per_node


def _cp_is_intra_node(tp: int, cp: int, hw: HardwareConfig) -> bool:
    """Whether a CP (context-parallel) group stays within one node.

    With the standard TP-innermost rank layout, CP ranks are strided by tp, so
    a cp-member group occupies tp*cp device slots and is intra-node only when
    tp*cp <= devices_per_node. Checking cp alone (as _is_intra_node does)
    wrongly treats e.g. tp=4, cp=4 (=16 slots > 8/node) as intra-node and
    charges the KV ring at NVLink/HCCS bandwidth instead of inter-node.
    """
    return tp * cp <= hw.devices_per_node


_COLLECTIVE_OPS = {
    "allreduce": (ops.op_allreduce, "ring"),
    "allgather": (ops.op_allgather, "ring_half"),
    "reducescatter": (ops.op_reducescatter, "ring_half"),
}


def _build_tp_comm(
    name: str,
    collective: str,
    batch: int,
    seq_len: int,
    hidden_size: int,
    dtype_bytes: int,
    tp: int,
    hw: HardwareConfig,
    dep_idx: int,
) -> SimOp:
    """Build a TP collective comm SimOp (allreduce, allgather, or reducescatter).

    Note: seq_len should already be CP-local (i.e. seq_len // cp) when called
    from build_layer_ops, which handles CP sharding internally.
    """
    op_fn, algorithm = _COLLECTIVE_OPS[collective]
    msg = batch * seq_len * hidden_size * dtype_bytes
    cost = op_fn(msg, group_size=tp)
    duration = ops.comm_time(
        cost,
        hw,
        group_size=tp,
        is_intra_node=_is_intra_node(tp, hw),
        algorithm=algorithm,
    )
    return SimOp(
        name=name,
        stream="tp_comm",
        duration=duration,
        depends_on=[dep_idx],
        weight_bytes=0,
        output_bytes=0,
        comm_bytes=cost.comm_bytes,
    )


# ---------------------------------------------------------------------------
# build_layer_ops
# ---------------------------------------------------------------------------


def build_layer_ops(
    layer_cfg: LayerConfig,
    model_cfg: ModelConfig,
    parallel_cfg: ParallelismConfig,
    hw: HardwareConfig,
    batch: int,
    seq_len: int,
    phase: Phase,
    kv_len: Optional[int] = None,
    index_offset: int = 0,
) -> List[SimOp]:
    """Build SimOps for one transformer layer.

    Parameters
    ----------
    index_offset:
        Global index of the first op returned (used so depends_on indices are
        globally consistent when ops from multiple layers are concatenated).
    """
    tp = parallel_cfg.tp
    ep = parallel_cfg.ep
    cp = parallel_cfg.cp
    sp = parallel_cfg.sp
    d = model_cfg.hidden_size
    dtype_bytes = model_cfg.dtype_bytes
    # CP shards the sequence across ranks; all per-rank ops use the local length
    local_seq_len = seq_len // cp if cp > 1 else seq_len
    # SP further shards the sequence across TP ranks (only when sp=True and tp>1)
    sp_seq_len = local_seq_len // tp if (sp and tp > 1) else local_seq_len

    # batch_tokens for ops that run on SP-sharded data (rmsnorm, residual, etc.)
    sp_batch_tokens = batch * sp_seq_len
    # batch_tokens for ops that run on full CP-local data (attention, FFN)
    batch_tokens = batch * local_seq_len

    result: List[SimOp] = []

    def _idx(local: int) -> int:
        """Convert local (within-layer) index to global index."""
        return index_offset + local

    # ---- 0. Pre-attention RMSNorm ----------------------------------------
    # RMSNorm runs on SP-sharded data (seq_len/cp/tp when SP on, seq_len/cp otherwise)
    norm1_cost = ops.op_rmsnorm(d, sp_batch_tokens, phase, dtype_bytes)
    norm1 = SimOp(
        name="rmsnorm_pre_attn",
        stream="compute",
        duration=ops.roofline_time(norm1_cost, hw, is_large_gemm=False),
        depends_on=[],  # first op in layer; caller chains layers together
        weight_bytes=norm1_cost.weight_bytes,
        output_bytes=norm1_cost.output_bytes,
    )
    result.append(norm1)  # local idx 0

    # ---- SP AllGather (before CP ring / attention) ----------------------------
    # SP AllGather restores sequence from sp_seq_len to local_seq_len (CP-local).
    # Must happen BEFORE CP ring, because CP ring operates on full CP-local sequence.
    # Comm volume is sized by the GATHERED (full) sequence, so this AllGather
    # matches the ReduceScatter below — together they equal one AllReduce.
    if sp and tp > 1:
        ag_attn = _build_tp_comm(
            name="tp_allgather_attn",
            collective="allgather",
            batch=batch,
            seq_len=local_seq_len,
            hidden_size=d,
            dtype_bytes=dtype_bytes,
            tp=tp,
            hw=hw,
            dep_idx=_idx(len(result) - 1),  # depends on norm1
        )
        result.append(ag_attn)

    # Op feeding the attention block (SP AllGather or norm1). Both the CP ring
    # and the attention compute hang off this, so they run concurrently.
    pre_attn_idx = _idx(len(result) - 1)

    # ---- CP Ring comm (before attention) -------------------------------------
    # CP Ring operates on the full CP-local sequence (after SP AllGather if SP is on).
    cp_ring_idx = None
    if cp > 1:
        attn_type = layer_cfg.attention
        if attn_type == "MLA":
            kv_dim = layer_cfg.kv_compression_dim + layer_cfg.rope_dim
        elif attn_type == "DSA":
            kv_dim = layer_cfg.compress_c_kv
        elif attn_type in ("GQA", "MHA", "SWA"):
            tp_kv_heads = layer_cfg.num_kv_heads // tp
            kv_dim = tp_kv_heads * layer_cfg.head_dim
        else:
            kv_dim = layer_cfg.num_kv_heads * layer_cfg.head_dim

        cp_cost = ops.op_ring_cp(seq_len, cp, kv_dim, dtype_bytes, phase=phase)
        cp_ring = SimOp(
            name="cp_ring_kv",
            stream="cp_comm",
            duration=ops.comm_time(
                cp_cost,
                hw,
                group_size=cp,
                is_intra_node=_cp_is_intra_node(tp, cp, hw),
                algorithm="ring_half",
            ),
            depends_on=[pre_attn_idx],  # depends on SP AG or norm1
            weight_bytes=0,
            output_bytes=0,
            comm_bytes=cp_cost.comm_bytes,
        )
        result.append(cp_ring)
        cp_ring_idx = _idx(len(result) - 1)

    # ---- 1. Attention -------------------------------------------------------
    attn_type = layer_cfg.attention

    # Under CP, ring attention gathers the whole sequence's KV, so each rank's
    # CP-local queries attend to the FULL context. For prefill/training we pass
    # the full (un-sharded) sequence length as the attention kv_len (queries
    # stay CP-local via seq_len=local_seq_len); decode keeps its cache length;
    # without CP, kv_len is unchanged (None for prefill/train).
    if cp > 1 and phase in (Phase.PREFILL, Phase.TRAIN_FWD, Phase.TRAIN_BWD):
        attn_kv_len = seq_len  # full context = local_seq_len * cp
    else:
        attn_kv_len = kv_len

    if attn_type in ("GQA", "MHA"):
        tp_num_heads = layer_cfg.num_heads // tp
        tp_kv_heads = layer_cfg.num_kv_heads // tp
        attn_cost = ops.op_gqa_attention(
            num_heads=tp_num_heads,
            num_kv_heads=tp_kv_heads,
            head_dim=layer_cfg.head_dim,
            hidden_size=d,
            batch=batch,
            seq_len=local_seq_len,
            phase=phase,
            kv_len=attn_kv_len,
            dtype_bytes=dtype_bytes,
        )
    elif attn_type == "SWA":
        tp_num_heads = layer_cfg.num_heads // tp
        tp_kv_heads = layer_cfg.num_kv_heads // tp
        attn_cost = ops.op_swa_attention(
            num_heads=tp_num_heads,
            num_kv_heads=tp_kv_heads,
            head_dim=layer_cfg.head_dim,
            hidden_size=d,
            batch=batch,
            seq_len=local_seq_len,
            phase=phase,
            window_size=layer_cfg.window_size,
            kv_len=attn_kv_len,
            dtype_bytes=dtype_bytes,
        )
    elif attn_type == "MLA":
        tp_num_heads = layer_cfg.num_heads // tp
        attn_cost = ops.op_mla_attention(
            hidden_size=d,
            num_heads=tp_num_heads,
            head_dim=layer_cfg.head_dim,
            kv_compression_dim=layer_cfg.kv_compression_dim,
            query_compression_dim=layer_cfg.query_compression_dim,
            rope_dim=layer_cfg.rope_dim,
            batch=batch,
            seq_len=local_seq_len,
            phase=phase,
            kv_len=attn_kv_len,
            dtype_bytes=dtype_bytes,
        )
    elif attn_type == "DSA":
        tp_num_heads = layer_cfg.num_heads // tp
        tp_index_heads = layer_cfg.index_n_heads // tp if layer_cfg.index_n_heads > 0 else 0
        attn_cost = ops.op_dsa_attention(
            hidden_size=d,
            num_heads=tp_num_heads,
            head_dim=layer_cfg.head_dim,
            q_lora_rank=layer_cfg.q_lora_rank,
            o_lora_rank=layer_cfg.o_lora_rank,
            o_groups=layer_cfg.o_groups,
            compress_ratio=layer_cfg.compress_ratio,
            compress_c_kv=layer_cfg.compress_c_kv,
            compress_coeff=layer_cfg.compress_coeff,
            index_n_heads=tp_index_heads,
            index_head_dim=layer_cfg.index_head_dim,
            index_topk=layer_cfg.index_topk,
            window_size=layer_cfg.window_size,
            batch=batch,
            seq_len=local_seq_len,
            phase=phase,
            kv_len=attn_kv_len,
            dtype_bytes=dtype_bytes,
            rope_dim=layer_cfg.rope_dim,
        )
    else:
        raise ValueError(f"Unknown attention type: {attn_type}")

    attn_is_large_gemm = attn_type != "DSA"  # DSA uses small_gemm for mixed cube+vec ops
    attn_duration = ops.roofline_time(attn_cost, hw, is_large_gemm=attn_is_large_gemm)

    if cp_ring_idx is None:
        # No CP: a single attention op depending on the pre-attention op.
        attn_op = SimOp(
            name=f"attention_{attn_type.lower()}",
            stream="compute",
            duration=attn_duration,
            depends_on=[pre_attn_idx],
            weight_bytes=attn_cost.weight_bytes,
            output_bytes=attn_cost.output_bytes,
        )
        result.append(attn_op)
    else:
        # Ring attention (context parallelism): local queries attend to cp KV
        # blocks. The bulk (this rank's own block + the earlier ring blocks)
        # computes concurrently with the ring exchange, but the FINAL block's
        # attention is strongly coupled to comm — it cannot run until the last
        # KV block has arrived over the ring. Splitting the attention into a
        # bulk op and a one-block tail that also depends on cp_ring makes the
        # simulator yield  max(T_compute, T_comm + C_block):  comm is hidden
        # when compute-bound, but the rank stalls waiting for KV when
        # comm-bound. (C_block ≈ one of the cp blocks = T_compute / cp.)
        c_block = attn_duration / cp
        attn_bulk = SimOp(
            name=f"attention_{attn_type.lower()}",
            stream="compute",
            duration=attn_duration - c_block,
            depends_on=[pre_attn_idx],
            weight_bytes=attn_cost.weight_bytes,
            output_bytes=attn_cost.output_bytes,
        )
        result.append(attn_bulk)
        bulk_idx = _idx(len(result) - 1)
        attn_tail = SimOp(
            name=f"attention_{attn_type.lower()}_cp_tail",
            stream="compute",
            duration=c_block,
            depends_on=[bulk_idx, cp_ring_idx],  # waits for last KV block
            weight_bytes=0,
            output_bytes=0,
        )
        result.append(attn_tail)

    # ---- 1b. Lightning Index AllReduce (DSA C4A only, when TP > 1) ----------
    if attn_type == "DSA" and layer_cfg.compress_ratio == 4 and tp > 1:
        index_allreduce_cost = ops.op_dsa_index_score_allreduce(
            batch=batch,
            seq_len=local_seq_len,
            compress_ratio=layer_cfg.compress_ratio,
            index_n_heads=layer_cfg.index_n_heads,
            index_head_dim=layer_cfg.index_head_dim,
            phase=phase,
            kv_len=kv_len,
            dtype_bytes=dtype_bytes,
        )
        if index_allreduce_cost.comm_bytes > 0:
            index_allreduce_duration = ops.comm_time(
                index_allreduce_cost,
                hw,
                group_size=tp,
                is_intra_node=_is_intra_node(tp, hw),
                algorithm="ring",
            )
            index_allreduce_op = SimOp(
                name="tp_allreduce_index_score",
                stream="tp_comm",
                duration=index_allreduce_duration,
                depends_on=[_idx(len(result) - 1)],
                weight_bytes=0,
                output_bytes=0,
                comm_bytes=index_allreduce_cost.comm_bytes,
            )
            result.append(index_allreduce_op)

    # ---- 2. TP comm (attention) ---------------------------------------------
    if tp > 1:
        # SP: ReduceScatter (returns to SP-sharded state)
        # No SP: AllReduce
        collective = "reducescatter" if sp else "allreduce"
        tp_attn_comm = _build_tp_comm(
            name=f"tp_{collective}_attn",
            collective=collective,
            batch=batch,
            seq_len=local_seq_len,
            hidden_size=d,
            dtype_bytes=dtype_bytes,
            tp=tp,
            hw=hw,
            dep_idx=_idx(len(result) - 1),
        )
        result.append(tp_attn_comm)
    last_compute_idx = _idx(len(result) - 1)

    # ---- 3. mHC post-attn + pre-MoE (deep-fused, optional) ------------------
    # Placed after attention TP comm, before pre-FFN RMSNorm.
    # This deep-fused kernel eliminates x_{l+0.5} from HBM.
    if layer_cfg.residual == "mHC":
        mhc_mid_cost = ops.op_mhc_post_pre_fused(
            hidden_size=d,
            expansion=layer_cfg.mhc_expansion,
            batch_tokens=sp_batch_tokens,
            phase=phase,
            dtype_bytes=dtype_bytes,
        )
        mhc_mid_op = SimOp(
            name="mhc_post_attn_pre_moe",
            stream="compute",
            duration=ops.roofline_time(mhc_mid_cost, hw, is_large_gemm=False),
            depends_on=[last_compute_idx],
            weight_bytes=mhc_mid_cost.weight_bytes,
            output_bytes=mhc_mid_cost.output_bytes,
        )
        result.append(mhc_mid_op)
        last_compute_idx = _idx(len(result) - 1)

    # ---- 4. Pre-FFN RMSNorm -------------------------------------------------
    # After TP ReduceScatter (SP), data is back to SP-sharded state.
    # So RMSNorm runs on SP-sharded data.
    norm2_cost = ops.op_rmsnorm(d, sp_batch_tokens, phase, dtype_bytes)
    norm2 = SimOp(
        name="rmsnorm_pre_ffn",
        stream="compute",
        duration=ops.roofline_time(norm2_cost, hw, is_large_gemm=False),
        depends_on=[last_compute_idx],
        weight_bytes=norm2_cost.weight_bytes,
        output_bytes=norm2_cost.output_bytes,
    )
    result.append(norm2)  # local idx = len(result)-1
    last_compute_local = len(result) - 1

    # ---- 4. FFN -------------------------------------------------------------
    # SP: insert AllGather before FFN to restore from sp_seq_len to local_seq_len.
    # Comm volume is sized by the GATHERED (full) sequence (matches ReduceScatter).
    if sp and tp > 1:
        ag_ffn = _build_tp_comm(
            name="tp_allgather_ffn",
            collective="allgather",
            batch=batch,
            seq_len=local_seq_len,
            hidden_size=d,
            dtype_bytes=dtype_bytes,
            tp=tp,
            hw=hw,
            dep_idx=_idx(len(result) - 1),  # depends on norm2
        )
        result.append(ag_ffn)
        last_compute_local = len(result) - 1

    ffn_type = layer_cfg.ffn

    if ffn_type == "SwiGLU":
        tp_intermediate = layer_cfg.intermediate_size // tp
        ffn_cost = ops.op_swiglu_ffn(
            hidden_size=d,
            intermediate_size=tp_intermediate,
            batch_tokens=batch_tokens,
            phase=phase,
            dtype_bytes=dtype_bytes,
        )
        ffn_op = SimOp(
            name="ffn_swiglu",
            stream="compute",
            duration=ops.roofline_time(ffn_cost, hw, is_large_gemm=True),
            depends_on=[_idx(last_compute_local)],
            weight_bytes=ffn_cost.weight_bytes,
            output_bytes=ffn_cost.output_bytes,
        )
        result.append(ffn_op)
        last_compute_local = len(result) - 1

    elif ffn_type == "MoE":
        # EP AllToAll dispatch: send tokens to target expert EP ranks
        if ep > 1:
            a2a_dispatch_cost = ops.op_alltoall_dispatch(
                tokens=batch_tokens,
                hidden_size=d,
                top_k=layer_cfg.top_k,
                ep_size=ep,
                dtype_bytes=dtype_bytes,
            )
            ep_dispatch = SimOp(
                name="ep_alltoall_dispatch",
                stream="ep_comm",
                duration=ops.comm_time(
                    a2a_dispatch_cost,
                    hw,
                    group_size=ep,
                    is_intra_node=_is_intra_node(ep, hw),
                    algorithm="alltoall",
                ),
                depends_on=[_idx(last_compute_local)],
                weight_bytes=0,
                output_bytes=0,
                comm_bytes=a2a_dispatch_cost.comm_bytes,
            )
            result.append(ep_dispatch)
            last_compute_local = len(result) - 1

        ffn_cost = ops.op_moe_ffn(
            hidden_size=d,
            expert_intermediate_size=layer_cfg.expert_intermediate_size,
            num_experts=layer_cfg.num_experts,  # global; op divides by ep
            num_shared_experts=layer_cfg.num_shared_experts,
            shared_intermediate_size=layer_cfg.shared_intermediate_size,
            top_k=layer_cfg.top_k,
            batch_tokens=batch_tokens,
            phase=phase,
            dtype_bytes=dtype_bytes,
            ep=ep,
        )
        ffn_op = SimOp(
            name="ffn_moe",
            stream="compute",
            duration=ops.roofline_time(ffn_cost, hw, is_large_gemm=True),
            depends_on=[_idx(last_compute_local)],
            weight_bytes=ffn_cost.weight_bytes,
            output_bytes=ffn_cost.output_bytes,
        )
        result.append(ffn_op)
        last_compute_local = len(result) - 1

        # EP AllToAll combine: gather expert outputs back to original EP ranks
        if ep > 1:
            a2a_combine_cost = ops.op_alltoall_combine(
                tokens=batch_tokens,
                hidden_size=d,
                top_k=layer_cfg.top_k,
                ep_size=ep,
                dtype_bytes=dtype_bytes,
            )
            ep_combine = SimOp(
                name="ep_alltoall_combine",
                stream="ep_comm",
                duration=ops.comm_time(
                    a2a_combine_cost,
                    hw,
                    group_size=ep,
                    is_intra_node=_is_intra_node(ep, hw),
                    algorithm="alltoall",
                ),
                depends_on=[_idx(last_compute_local)],
                weight_bytes=0,
                output_bytes=0,
                comm_bytes=a2a_combine_cost.comm_bytes,
            )
            result.append(ep_combine)
            last_compute_local = len(result) - 1
    else:
        raise ValueError(f"Unknown FFN type: {ffn_type}")

    # ---- 5. TP comm (FFN) ----------------------------------------------------
    if tp > 1:
        collective = "reducescatter" if sp else "allreduce"
        tp_ffn_comm = _build_tp_comm(
            name=f"tp_{collective}_ffn",
            collective=collective,
            batch=batch,
            seq_len=local_seq_len,
            hidden_size=d,
            dtype_bytes=dtype_bytes,
            tp=tp,
            hw=hw,
            dep_idx=_idx(last_compute_local),
        )
        result.append(tp_ffn_comm)
        last_compute_local = len(result) - 1

    # ---- 6. mHC pre-attn + post-moe (optional) -------------------------------
    # mHC (manifold Hyper Connection) replaces standard residual connections.
    # With fused kernels, each layer has 3 mHC ops:
    #   a) mhc_pre_attn: BEFORE norm1 (inserted at start of layer)
    #   b) mhc_post_attn_pre_moe: after attn TP comm, before norm2 (already inserted above)
    #   c) mhc_post_moe: after FFN TP ReduceScatter (inserted here)
    # Ref: arXiv:2512.24880
    if layer_cfg.residual == "mHC":
        # 6a. mHC pre-attention: placed BEFORE norm1
        # In the V4 reference, mhc_pre comes before RMSNorm.
        # We insert it at the beginning by shifting norm1's dependency.
        mhc_pre_cost = ops.op_mhc_pre_fused(
            hidden_size=d,
            expansion=layer_cfg.mhc_expansion,
            batch_tokens=sp_batch_tokens,
            phase=phase,
            dtype_bytes=dtype_bytes,
        )
        mhc_pre_op = SimOp(
            name="mhc_pre_attn",
            stream="compute",
            duration=ops.roofline_time(mhc_pre_cost, hw, is_large_gemm=False),
            depends_on=[],  # first op; caller chains layers together
            weight_bytes=mhc_pre_cost.weight_bytes,
            output_bytes=mhc_pre_cost.output_bytes,
        )
        # Insert mhc_pre before norm1, and make norm1 depend on it
        result.insert(0, mhc_pre_op)
        result[1].depends_on = [_idx(0)]  # norm1 now depends on mhc_pre

        # 6c. mHC post-MoE: after FFN TP ReduceScatter
        mhc_post_cost = ops.op_mhc_post_fused(
            hidden_size=d,
            expansion=layer_cfg.mhc_expansion,
            batch_tokens=sp_batch_tokens,
            phase=phase,
            dtype_bytes=dtype_bytes,
        )
        mhc_post_op = SimOp(
            name="mhc_post_moe",
            stream="compute",
            duration=ops.roofline_time(mhc_post_cost, hw, is_large_gemm=False),
            depends_on=[_idx(last_compute_local)],
            weight_bytes=mhc_post_cost.weight_bytes,
            output_bytes=mhc_post_cost.output_bytes,
        )
        result.append(mhc_post_op)

    # Zero out weight_bytes for BWD ops to avoid double-counting in simulator
    if phase == Phase.TRAIN_BWD:
        for op in result:
            op.weight_bytes = 0

    return result


# ---------------------------------------------------------------------------
# Parameter estimation
# ---------------------------------------------------------------------------


def _estimate_param_count(
    model_cfg: ModelConfig,
    parallel_cfg: ParallelismConfig,
    all_layers: List[LayerConfig],
) -> int:
    """Quick estimate of model parameters per TP shard for gradient sync sizing."""
    tp = parallel_cfg.tp
    d = model_cfg.hidden_size
    dtype_bytes = model_cfg.dtype_bytes

    param_bytes = 0
    for layer_cfg in all_layers:
        # Attention
        attn_type = layer_cfg.attention
        if attn_type in ("GQA", "MHA", "SWA"):
            tp_num_heads = layer_cfg.num_heads // tp
            tp_kv_heads = layer_cfg.num_kv_heads // tp
            # Q: d*num_heads*head_dim; K,V: d*kv_heads*head_dim
            # O: RowParallel, input dim = tp_num_heads * head_dim
            q_params = d * tp_num_heads * layer_cfg.head_dim
            kv_params = 2 * d * tp_kv_heads * layer_cfg.head_dim
            o_params = tp_num_heads * layer_cfg.head_dim * d
            param_bytes += (q_params + kv_params + o_params) * dtype_bytes
        elif attn_type == "MLA":
            w_b = (
                d * layer_cfg.query_compression_dim
                + layer_cfg.query_compression_dim * d
                + d * layer_cfg.kv_compression_dim
                + layer_cfg.kv_compression_dim * d
                + layer_cfg.kv_compression_dim * d
                + d * d
            ) * dtype_bytes
            param_bytes += w_b
        elif attn_type == "DSA":
            tp_num_heads = layer_cfg.num_heads // tp
            q_params = d * layer_cfg.q_lora_rank + layer_cfg.q_lora_rank * tp_num_heads * layer_cfg.head_dim
            kv_params = d * layer_cfg.head_dim  # MQA
            o_params = tp_num_heads * layer_cfg.head_dim * layer_cfg.o_lora_rank + (layer_cfg.o_groups * layer_cfg.o_lora_rank * d) // tp
            param_bytes += (q_params + kv_params + o_params) * dtype_bytes
            if layer_cfg.compress_ratio == 4:
                tp_index_heads = layer_cfg.index_n_heads // tp
                param_bytes += layer_cfg.q_lora_rank * tp_index_heads * layer_cfg.index_head_dim * dtype_bytes

        # FFN
        ffn_type = layer_cfg.ffn
        if ffn_type == "SwiGLU":
            tp_intermediate = layer_cfg.intermediate_size // tp
            param_bytes += 3 * d * tp_intermediate * dtype_bytes
        elif ffn_type == "MoE":
            ep = parallel_cfg.ep
            ep_num_experts = max(1, layer_cfg.num_experts // ep)
            param_bytes += (
                ep_num_experts
                * 3
                * d
                * layer_cfg.expert_intermediate_size
                * dtype_bytes
            )
            # Shared experts (not EP-partitioned)
            if layer_cfg.num_shared_experts > 0:
                shared_int = (
                    layer_cfg.shared_intermediate_size or layer_cfg.intermediate_size
                )
                param_bytes += (
                    layer_cfg.num_shared_experts * 3 * d * shared_int * dtype_bytes
                )

        # RMSNorm (small, 2 per layer)
        param_bytes += 2 * d * dtype_bytes

        # mHC weights (FP32): 4 matrices of [n,n] per layer
        # H_res_attn, H_res_moe, H_pre (×2), H_post (×2) → 4 * n² FP32 params
        if layer_cfg.residual == "mHC":
            n = layer_cfg.mhc_expansion
            param_bytes += 4 * 3 * n * n * dtype_bytes

    return int(param_bytes / dtype_bytes)  # return as element count


# ---------------------------------------------------------------------------
# Embedding / LM-head ops (input token embedding + final logit projection)
# ---------------------------------------------------------------------------


def _vocab_shard(model_cfg: ModelConfig, parallel_cfg: ParallelismConfig) -> int:
    """Per-rank vocabulary size (embedding & LM head are vocab-parallel over TP)."""
    return max(1, model_cfg.vocab_size // parallel_cfg.tp)


def _build_embedding_op(
    model_cfg, parallel_cfg, hw, batch_tokens, phase, depends_on, name="embedding"
) -> SimOp:
    """Input token embedding lookup (first PP stage only).

    A gather over the (vocab-parallel) embedding table; compute is negligible,
    but it carries the embedding weight and produces the hidden-state input.
    """
    d = model_cfg.hidden_size
    dtype_bytes = model_cfg.dtype_bytes
    weight_b = _vocab_shard(model_cfg, parallel_cfg) * d * dtype_bytes
    # gather: read batch_tokens rows of size d + write the embedded output
    mem_rw = 2 * batch_tokens * d * dtype_bytes
    output_b = batch_tokens * d * dtype_bytes if phase == Phase.TRAIN_FWD else 0
    cost = ops.OpCost(flops=0, mem_rw=mem_rw, weight_bytes=weight_b, output_bytes=output_b)
    return SimOp(
        name=name,
        stream="compute",
        duration=ops.roofline_time(cost, hw, is_large_gemm=False),
        depends_on=list(depends_on),
        weight_bytes=weight_b,
        output_bytes=output_b,
    )


def _build_lm_head_op(
    model_cfg, parallel_cfg, hw, batch_tokens, phase, depends_on, name="lm_head"
) -> SimOp:
    """Final LM head: hidden→vocab logit projection (last PP stage only).

    Dense logit GEMM: forward 2·B·s·h·V, backward 4·B·s·h·V (vocab-parallel,
    so V is sharded over TP). The forward pass stores the B·s·V logits as a
    saved activation. This was previously omitted from the training/forward
    build entirely (only the transformer body + MTP head were built).
    """
    d = model_cfg.hidden_size
    dtype_bytes = model_cfg.dtype_bytes
    cost = ops.op_linear(
        in_features=d,
        out_features=_vocab_shard(model_cfg, parallel_cfg),
        batch_tokens=batch_tokens,
        phase=phase,
        dtype_bytes=dtype_bytes,
    )
    weight_b = 0 if phase == Phase.TRAIN_BWD else cost.weight_bytes
    return SimOp(
        name=name,
        stream="compute",
        duration=ops.roofline_time(cost, hw, is_large_gemm=True),
        depends_on=list(depends_on),
        weight_bytes=weight_b,
        output_bytes=cost.output_bytes,
    )


# ---------------------------------------------------------------------------
# build_forward_pass
# ---------------------------------------------------------------------------


def build_forward_pass(
    model_cfg: ModelConfig,
    hw: HardwareConfig,
    parallel_cfg: ParallelismConfig,
    rl_cfg: WorkloadConfig,
    include_mtp: bool = True,
    name_prefix: str = "",
    stage_layers: Optional[List[LayerConfig]] = None,
    is_first_stage: bool = True,
    is_last_stage: bool = True,
) -> List[SimOp]:
    """Build SimOps for a forward-pass-only (no backward, no DP sync, no optimizer).

    Used for reference model forward.

    Parameters
    ----------
    include_mtp: Whether to include MTP head forward ops.
    name_prefix: Prefix for op names to disambiguate (e.g. "ref_").
    stage_layers: Optional per-stage layer list. If None, uses _split_stages()[0].
    is_first_stage / is_last_stage: PP stage position — the token embedding is
        built on the first stage and the LM head on the last stage (both True
        for pp=1).
    """
    all_layers = model_cfg.get_layers()
    _validate_parallelism(all_layers, parallel_cfg)
    pp = parallel_cfg.pp
    dtype_bytes = model_cfg.dtype_bytes

    seq_len = rl_cfg.avg_prompt_len + rl_cfg.avg_response_len
    batch = rl_cfg.train_micro_batch_size
    cp = parallel_cfg.cp
    local_seq_len = seq_len // cp if cp > 1 else seq_len

    if stage_layers is None:
        stage_layers = _split_stages(all_layers, pp)[0]

    all_ops: List[SimOp] = []
    prev_dep: Optional[int] = None

    # ------ Input embedding (first stage) --------------------------------------
    if is_first_stage:
        embed = _build_embedding_op(
            model_cfg, parallel_cfg, hw, batch * local_seq_len,
            Phase.TRAIN_FWD, depends_on=[],
        )
        all_ops.append(embed)
        prev_dep = len(all_ops) - 1

    # ------ Forward pass -------------------------------------------------------
    for layer_cfg in stage_layers:
        offset = len(all_ops)
        layer_ops = build_layer_ops(
            layer_cfg=layer_cfg,
            model_cfg=model_cfg,
            parallel_cfg=parallel_cfg,
            hw=hw,
            batch=batch,
            seq_len=seq_len,
            phase=Phase.TRAIN_FWD,
            index_offset=offset,
        )
        if prev_dep is not None and layer_ops:
            layer_ops[0].depends_on = [prev_dep]
        all_ops.extend(layer_ops)
        if layer_ops:
            prev_dep = len(all_ops) - 1

    # ------ LM head (last stage) ----------------------------------------------
    if is_last_stage:
        lm_head = _build_lm_head_op(
            model_cfg, parallel_cfg, hw, batch * local_seq_len,
            Phase.TRAIN_FWD, depends_on=[prev_dep] if prev_dep is not None else [],
        )
        all_ops.append(lm_head)
        prev_dep = len(all_ops) - 1

    # ------ MTP head (forward only) -------------------------------------------
    if include_mtp:
        mtp_depth = 0
        if model_cfg.auxiliary:
            mtp_depth = model_cfg.auxiliary.get("mtp_depth", 0)

        if mtp_depth > 0:
            mtp_fwd_cost = ops.op_mtp_head(
                hidden_size=model_cfg.hidden_size,
                vocab_size=model_cfg.vocab_size,
                mtp_depth=mtp_depth,
                batch_tokens=batch * local_seq_len,
                phase=Phase.TRAIN_FWD,
                dtype_bytes=dtype_bytes,
            )
            mtp_fwd = SimOp(
                name=f"{name_prefix}mtp_head_fwd",
                stream="compute",
                duration=ops.roofline_time(mtp_fwd_cost, hw, is_large_gemm=True),
                depends_on=[prev_dep] if prev_dep is not None else [],
                weight_bytes=mtp_fwd_cost.weight_bytes,
                output_bytes=mtp_fwd_cost.output_bytes,
            )
            all_ops.append(mtp_fwd)
            prev_dep = len(all_ops) - 1

    # Apply name prefix
    if name_prefix:
        for op in all_ops:
            op.name = f"{name_prefix}{op.name}"

    return all_ops


# ---------------------------------------------------------------------------
# build_training_step
# ---------------------------------------------------------------------------


def build_training_step(
    model_cfg: ModelConfig,
    hw: HardwareConfig,
    parallel_cfg: ParallelismConfig,
    rl_cfg: WorkloadConfig,
    stage_layers: Optional[List[LayerConfig]] = None,
    is_first_stage: bool = True,
    is_last_stage: bool = True,
) -> List[SimOp]:
    """Build SimOps for one full training micro-step (forward + backward + DP sync + optim).

    Parameters
    ----------
    stage_layers: Optional per-stage layer list. If None, uses _split_stages()[0].
    is_first_stage / is_last_stage: PP stage position — the token embedding is
        built (fwd) on the first stage and the LM head (fwd+bwd) on the last
        stage. Both default True (pp=1). Previously neither was built at all,
        so the dense logit GEMM (2/4·B·s·h·V) and its B·s·V activation were
        unaccounted.
    """
    all_layers = model_cfg.get_layers()
    _validate_parallelism(all_layers, parallel_cfg)
    pp = parallel_cfg.pp
    dp = parallel_cfg.dp
    dtype_bytes = model_cfg.dtype_bytes

    seq_len = rl_cfg.avg_prompt_len + rl_cfg.avg_response_len
    batch = rl_cfg.train_micro_batch_size
    cp = parallel_cfg.cp
    local_seq_len = seq_len // cp if cp > 1 else seq_len

    # PP stage layers: use provided or default to stage 0
    if stage_layers is None:
        stage_layers = _split_stages(all_layers, pp)[0]

    all_ops: List[SimOp] = []

    # Dependency chain: track the global index of the last op in the main sequence
    prev_dep: Optional[int] = None

    # ------ Input embedding (first stage) --------------------------------------
    if is_first_stage:
        embed = _build_embedding_op(
            model_cfg, parallel_cfg, hw, batch * local_seq_len,
            Phase.TRAIN_FWD, depends_on=[],
        )
        all_ops.append(embed)
        prev_dep = len(all_ops) - 1

    # ------ Forward pass -------------------------------------------------------
    for layer_cfg in stage_layers:
        offset = len(all_ops)
        layer_ops = build_layer_ops(
            layer_cfg=layer_cfg,
            model_cfg=model_cfg,
            parallel_cfg=parallel_cfg,
            hw=hw,
            batch=batch,
            seq_len=seq_len,
            phase=Phase.TRAIN_FWD,
            index_offset=offset,
        )
        # Chain: first op of this layer depends on last op of previous layer
        if prev_dep is not None and layer_ops:
            layer_ops[0].depends_on = [prev_dep]
        all_ops.extend(layer_ops)
        if layer_ops:
            prev_dep = len(all_ops) - 1

    # ------ LM head (forward, last stage) -------------------------------------
    if is_last_stage:
        lm_head_fwd = _build_lm_head_op(
            model_cfg, parallel_cfg, hw, batch * local_seq_len,
            Phase.TRAIN_FWD, depends_on=[prev_dep] if prev_dep is not None else [],
            name="lm_head_fwd",
        )
        all_ops.append(lm_head_fwd)
        prev_dep = len(all_ops) - 1

    # ------ MTP head (forward) ------------------------------------------------
    mtp_depth = 0
    if model_cfg.auxiliary:
        mtp_depth = model_cfg.auxiliary.get("mtp_depth", 0)

    if mtp_depth > 0:
        mtp_fwd_cost = ops.op_mtp_head(
            hidden_size=model_cfg.hidden_size,
            vocab_size=model_cfg.vocab_size,
            mtp_depth=mtp_depth,
            batch_tokens=batch * local_seq_len,
            phase=Phase.TRAIN_FWD,
            dtype_bytes=dtype_bytes,
        )
        mtp_fwd = SimOp(
            name="mtp_head_fwd",
            stream="compute",
            duration=ops.roofline_time(mtp_fwd_cost, hw, is_large_gemm=True),
            depends_on=[prev_dep] if prev_dep is not None else [],
            weight_bytes=mtp_fwd_cost.weight_bytes,
            output_bytes=mtp_fwd_cost.output_bytes,
        )
        all_ops.append(mtp_fwd)
        prev_dep = len(all_ops) - 1

    # ------ MTP head (backward) — before layer backward (backprop output→input)
    if mtp_depth > 0:
        mtp_bwd_cost = ops.op_mtp_head(
            hidden_size=model_cfg.hidden_size,
            vocab_size=model_cfg.vocab_size,
            mtp_depth=mtp_depth,
            batch_tokens=batch * local_seq_len,
            phase=Phase.TRAIN_BWD,
            dtype_bytes=dtype_bytes,
        )
        mtp_bwd = SimOp(
            name="mtp_head_bwd",
            stream="compute",
            duration=ops.roofline_time(mtp_bwd_cost, hw, is_large_gemm=True),
            depends_on=[prev_dep] if prev_dep is not None else [],
            weight_bytes=0,
            output_bytes=0,
        )
        all_ops.append(mtp_bwd)
        prev_dep = len(all_ops) - 1

    # ------ LM head (backward, last stage) ------------------------------------
    if is_last_stage:
        lm_head_bwd = _build_lm_head_op(
            model_cfg, parallel_cfg, hw, batch * local_seq_len,
            Phase.TRAIN_BWD, depends_on=[prev_dep] if prev_dep is not None else [],
            name="lm_head_bwd",
        )
        all_ops.append(lm_head_bwd)
        prev_dep = len(all_ops) - 1

    # ------ Backward pass (reversed layers) ------------------------------------
    for layer_cfg in reversed(stage_layers):
        offset = len(all_ops)
        layer_ops = build_layer_ops(
            layer_cfg=layer_cfg,
            model_cfg=model_cfg,
            parallel_cfg=parallel_cfg,
            hw=hw,
            batch=batch,
            seq_len=seq_len,
            phase=Phase.TRAIN_BWD,
            index_offset=offset,
        )
        if prev_dep is not None and layer_ops:
            layer_ops[0].depends_on = [prev_dep]
        all_ops.extend(layer_ops)
        if layer_ops:
            prev_dep = len(all_ops) - 1

    # ------ DP gradient sync ---------------------------------------------------
    param_count = _estimate_param_count(model_cfg, parallel_cfg, stage_layers)
    # Embedding (first stage) and LM head (last stage) params also need syncing;
    # both are vocab-parallel, so per-rank each holds vocab_shard * hidden.
    vocab_shard = _vocab_shard(model_cfg, parallel_cfg)
    if is_first_stage:
        param_count += vocab_shard * model_cfg.hidden_size
    if is_last_stage:
        param_count += vocab_shard * model_cfg.hidden_size
    if dp > 1:
        grad_bytes = param_count * dtype_bytes  # gradient same dtype as weights

        if parallel_cfg.zero_stage < 3:
            # AllReduce (ring)
            dp_cost = ops.op_allreduce(grad_bytes, group_size=dp)
        else:
            # ZeRO-3: ReduceScatter
            dp_cost = ops.op_reducescatter(grad_bytes, group_size=dp)

        dp_algorithm = "ring_half" if parallel_cfg.zero_stage >= 3 else "ring"
        dp_duration = ops.comm_time(
            dp_cost,
            hw,
            group_size=dp,
            is_intra_node=_is_intra_node(dp, hw),
            algorithm=dp_algorithm,
        )
        dp_sync = SimOp(
            name="dp_grad_sync",
            stream="dp_comm",
            duration=dp_duration,
            depends_on=[prev_dep] if prev_dep is not None else [],
            weight_bytes=0,
            output_bytes=0,
            comm_bytes=dp_cost.comm_bytes,
        )
        all_ops.append(dp_sync)
        prev_dep = len(all_ops) - 1

        # ZeRO-3 also shards the PARAMETERS across DP, so they must be
        # all-gathered before the forward pass and again before the backward
        # pass. Total DP comm ≈ 3Ψ (reduce-scatter Ψ + 2× all-gather Ψ), which
        # correctly exceeds ZeRO-0/1/2 all-reduce (2Ψ). Without these the
        # ZeRO-3 grad-only cost (Ψ) wrongly appears cheaper than ZeRO-0.
        if parallel_cfg.zero_stage >= 3:
            param_bytes = param_count * dtype_bytes
            for tag in ("fwd", "bwd"):
                ag_cost = ops.op_allgather(param_bytes, group_size=dp)
                ag_dur = ops.comm_time(
                    ag_cost, hw, group_size=dp,
                    is_intra_node=_is_intra_node(dp, hw), algorithm="ring_half",
                )
                ag = SimOp(
                    name=f"zero3_param_allgather_{tag}",
                    stream="dp_comm",
                    duration=ag_dur,
                    depends_on=[prev_dep] if prev_dep is not None else [],
                    weight_bytes=0,
                    output_bytes=0,
                    comm_bytes=ag_cost.comm_bytes,
                )
                all_ops.append(ag)
                prev_dep = len(all_ops) - 1

    # ------ Optimizer step (placeholder) ---------------------------------------
    optim_duration = param_count * 1e-10  # rough placeholder
    optim_op = SimOp(
        name="optimizer_step",
        stream="compute",
        duration=optim_duration,
        depends_on=[prev_dep] if prev_dep is not None else [],
        weight_bytes=0,
        output_bytes=0,
    )
    all_ops.append(optim_op)

    return all_ops


# ---------------------------------------------------------------------------
# build_generation_step
# ---------------------------------------------------------------------------


def build_generation_step(
    model_cfg: ModelConfig,
    hw: HardwareConfig,
    parallel_cfg: ParallelismConfig,
    rl_cfg: WorkloadConfig,
    stage_layers: Optional[List[LayerConfig]] = None,
) -> Tuple[List[SimOp], List[SimOp]]:
    """Build SimOps for generation (prefill + decode-per-token).

    Returns (prefill_ops, decode_per_token_ops).

    Parameters
    ----------
    stage_layers: Optional per-stage layer list. If None, uses _split_stages()[0].
    """
    all_layers = model_cfg.get_layers()
    _validate_parallelism(all_layers, parallel_cfg)
    pp = parallel_cfg.pp

    if stage_layers is None:
        stage_layers = _split_stages(all_layers, pp)[0]

    # GRPO group-aware batching: each prompt is sampled group_size times, so a
    # gen_batch of B responses covers only ceil(B/group_size) distinct prompts.
    # Prefill is paid once per distinct prompt (shared prefix), decode per
    # response. Using gen_batch_size for prefill would overestimate it by
    # ~group_size×.
    group_size = max(1, rl_cfg.group_size)
    decode_batch = rl_cfg.gen_batch_size / parallel_cfg.dp
    distinct_prompts = math.ceil(rl_cfg.gen_batch_size / group_size)
    prefill_batch = distinct_prompts / parallel_cfg.dp
    prompt_len = rl_cfg.avg_prompt_len
    kv_len = rl_cfg.avg_prompt_len + rl_cfg.avg_response_len

    # ------ Prefill ------------------------------------------------------------
    prefill_ops: List[SimOp] = []
    prev_dep: Optional[int] = None

    for layer_cfg in stage_layers:
        offset = len(prefill_ops)
        layer_ops = build_layer_ops(
            layer_cfg=layer_cfg,
            model_cfg=model_cfg,
            parallel_cfg=parallel_cfg,
            hw=hw,
            batch=prefill_batch,
            seq_len=prompt_len,
            phase=Phase.PREFILL,
            kv_len=None,
            index_offset=offset,
        )
        if prev_dep is not None and layer_ops:
            layer_ops[0].depends_on = [prev_dep]
        prefill_ops.extend(layer_ops)
        if layer_ops:
            prev_dep = len(prefill_ops) - 1

    # ------ Decode (per token) -------------------------------------------------
    decode_ops: List[SimOp] = []
    prev_dep = None

    for layer_cfg in stage_layers:
        offset = len(decode_ops)
        layer_ops = build_layer_ops(
            layer_cfg=layer_cfg,
            model_cfg=model_cfg,
            parallel_cfg=parallel_cfg,
            hw=hw,
            batch=decode_batch,
            seq_len=1,
            phase=Phase.DECODE,
            kv_len=kv_len,
            index_offset=offset,
        )
        if prev_dep is not None and layer_ops:
            layer_ops[0].depends_on = [prev_dep]
        decode_ops.extend(layer_ops)
        if layer_ops:
            prev_dep = len(decode_ops) - 1

    return prefill_ops, decode_ops