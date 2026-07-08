"""Shared utility functions for pipeline stage simulation.

Contains PP P2P time estimation, bubble time calculation, CPU offload
transfer time, optimizer offload time, and the slowest-stage simulation
helper. These are used by inference.py, training.py, and pipeline.py.
"""

from llm_perf.builder import _split_stages
from llm_perf.ops import comm_time, op_p2p
from llm_perf.simulator import simulate


def _cpu_offload_transfer_time(weight_bytes: float, hw) -> float:
    """Time to transfer weights from CPU to GPU over PCIe/HCCS.

    When model weights are offloaded to CPU memory, they must be transferred
    to GPU before each forward pass. The transfer time is:
        t = weight_bytes / (cpu_gpu_bw * 1e9)

    Args:
        weight_bytes: Total weight bytes to transfer (per device, after TP sharding).
        hw: HardwareConfig with cpu_gpu_bw_gb_s field.

    Returns:
        Transfer time in seconds.
    """
    bw_bytes = hw.cpu_gpu_bw_gb_s * 1e9
    return weight_bytes / bw_bytes if bw_bytes > 0 else 0.0


def _compute_pp_p2p_time(model_cfg, hw, parallel_cfg, batch_size, seq_len):
    """PP bubble P2P time for one pipeline step (fwd + bwd).

    In 1F1B, the pipeline bubble at the start of each step contains (pp-1)
    idle micro-batches. Each idle micro-batch requires 2 P2P transfers per
    stage boundary (1 forward activation + 1 backward gradient).
    Total bubble P2Ps = (pp-1) * 2.

    In steady state, P2P transfers overlap with the next micro-batch's
    compute, so only the bubble P2Ps are on the critical path.
    This function returns the total bubble P2P time for the entire step,
    NOT per micro-batch — callers should NOT multiply by micro-batch count.

    Each P2P incurs both bandwidth cost (size / bw) and a latency cost,
    consistent with ops.comm_time's P2P modeling.

    Note: CP shards the sequence across CP ranks, so the activation tensor
    between PP stages is CP-local: local_seq_len = seq_len // cp.
    """
    pp = parallel_cfg.pp
    if pp <= 1:
        return 0.0
    tp = parallel_cfg.tp
    cp = parallel_cfg.cp
    # CP shards the sequence; each PP P2P sends only the local shard
    local_seq_len = seq_len // cp if cp > 1 else seq_len
    # Activation tensor between stages (TP-sharded, each rank sends its shard)
    activation_bytes = batch_size * local_seq_len * model_cfg.hidden_size * model_cfg.dtype_bytes
    activation_bytes_per_tp = activation_bytes // tp
    num_p2p = (pp - 1) * 2
    # Route through ops.py so P2P cost uses the same bandwidth/latency
    # accounting as every other collective. group_size=2 (sender+receiver);
    # inter-node fabric because PP stages typically span nodes.
    t_p2p = comm_time(
        op_p2p(activation_bytes_per_tp),
        hw,
        group_size=2,
        is_intra_node=False,
        algorithm="p2p",
    )
    return num_p2p * t_p2p


def _compute_pp_p2p_time_fwd(model_cfg, hw, parallel_cfg, batch_size, seq_len):
    """PP bubble P2P time for one pipeline step (forward only, no backward).

    Same as _compute_pp_p2p_time but for forward-only passes (e.g. reference,
    reward, old_logprob). Only (pp-1) forward P2Ps are on the critical path.
    This is the total bubble P2P time for the step — callers should NOT
    multiply by micro-batch count.

    Each P2P incurs both bandwidth cost and latency, consistent with
    ops.comm_time's P2P modeling.

    Note: CP shards the sequence across CP ranks, so the activation tensor
    between PP stages is CP-local: local_seq_len = seq_len // cp.
    """
    pp = parallel_cfg.pp
    if pp <= 1:
        return 0.0
    tp = parallel_cfg.tp
    cp = parallel_cfg.cp
    # CP shards the sequence; each PP P2P sends only the local shard
    local_seq_len = seq_len // cp if cp > 1 else seq_len
    activation_bytes = batch_size * local_seq_len * model_cfg.hidden_size * model_cfg.dtype_bytes
    activation_bytes_per_tp = activation_bytes // tp
    num_p2p = pp - 1  # forward only
    # Route through ops.py (see _compute_pp_p2p_time for rationale).
    t_p2p = comm_time(
        op_p2p(activation_bytes_per_tp),
        hw,
        group_size=2,
        is_intra_node=False,
        algorithm="p2p",
    )
    return num_p2p * t_p2p


def _pp_bubble_time(t_non_bubble, parallel_cfg, num_micro_batches):
    """PP bubble idle time for a pipeline execution.

    Standard 1F1B pipeline bubble (Narayanan et al., arXiv:2104.04473):
    the warmup/cooldown leaves (pp-1) micro-batches of idle time on some
    stages. Here t_non_bubble is the ideal (bubble-free) compute time for
    all M micro-batches, so per-micro-batch time is t_non_bubble / M and

      t_bubble = (pp-1) * (t_non_bubble / M) = t_non_bubble * (pp-1) / M.

    The bubble *fraction* of the full step is (pp-1)/(M+pp-1), but that is
    a fraction of the total step (incl. bubble), not of t_non_bubble — so
    the multiplier applied to t_non_bubble is (pp-1)/M.

    Args:
      t_non_bubble: Total non-bubble (ideal) time for all M micro-batches
        (compute + recompute + p2p).
      parallel_cfg: ParallelismConfig with pp field.
      num_micro_batches: Number of micro-batches in this pipeline execution.

    Returns:
      Bubble idle time in seconds.
     """
    if parallel_cfg.pp <= 1 or num_micro_batches <= 0:
        return 0.0
    M = num_micro_batches
    bubble_ratio = (parallel_cfg.pp - 1) / M
    return t_non_bubble * bubble_ratio


# Recomputation / activation-offload time multipliers (overhead ratios).
_FULL_RECOMPUTE_PENALTY = 1.33      # recompute all activations in backward
_ATTENTION_RECOMPUTE_PENALTY = 1.05  # recompute only the attention block
_ACTIVATION_OFFLOAD_PENALTY = 1.10   # stream activations to CPU


def _recompute_penalty(parallel_cfg) -> float:
    """Multiplicative overhead on the fwd+bwd compute from recomputation and
    activation offload. Full recomputation and attention-only recomputation are
    mutually exclusive; activation offload stacks on top.
    """
    penalty = 1.0
    if parallel_cfg.full_recomputation:
        penalty *= _FULL_RECOMPUTE_PENALTY
    elif parallel_cfg.recompute_attention:
        penalty *= _ATTENTION_RECOMPUTE_PENALTY
    if parallel_cfg.activation_offload:
        penalty *= _ACTIVATION_OFFLOAD_PENALTY
    return penalty


def _num_micro_batches(rl_cfg, parallel_cfg):
    """Micro-batches processed per DP rank per optimizer step.

    One DAG simulation (build_training_step / build_forward_pass) covers a
    SINGLE micro-batch of train_micro_batch_size samples. To scale a per-
    micro-batch simulated time up to the full step we multiply by the number
    of micro-batches per DP rank:

        num_micro_batches = train_batch_size / (dp * train_micro_batch_size)

    (Scaling by train_batch_size / dp — i.e. omitting the division by
    train_micro_batch_size — overestimates step time by a factor of the
    micro-batch size.)
    """
    mbs = max(1, rl_cfg.train_micro_batch_size)
    return rl_cfg.train_batch_size / (parallel_cfg.dp * mbs)


def _optimizer_offload_time(model_cfg, hw, weight_bytes):
    """CPU offload transfer time for optimizer states.

    ZeRO-Offload: gradients (GPU→CPU, bf16) + updated master weights (CPU→GPU, fp32).
    Total = param_count * (2 + 4) = param_count * 6 bytes.
    weight_bytes is per-device (after TP sharding).
    """
    param_count = weight_bytes / model_cfg.dtype_bytes
    grad_bytes = param_count * 2    # bf16 gradients GPU→CPU
    master_bytes = param_count * 4  # fp32 master weights CPU→GPU
    total_bytes = grad_bytes + master_bytes
    return total_bytes / (hw.cpu_gpu_bw_gb_s * 1e9)


def _simulate_slowest_stage(build_fn, model_cfg, hw, parallel_cfg, rl_cfg, **kwargs):
    """Simulate all PP stages and return (slowest_time, stage0_sim_result).

    For mixed-layer models (e.g. 4 SwiGLU + 47 MoE), different PP stages
    have different layer compositions and thus different compute times.
    The pipeline time is determined by the slowest stage.

    Returns (max_wall_clock_time, stage0_sim_result) where stage0_sim_result
    provides weight_bytes and peak_activation_bytes for memory analysis.

    Args:
        build_fn: Builder function (build_training_step, build_forward_pass, etc.)
        model_cfg: ModelConfig.
        hw: HardwareConfig.
        parallel_cfg: ParallelismConfig.
        rl_cfg: WorkloadConfig.
        **kwargs: Additional keyword arguments passed to build_fn.

    Returns:
        Tuple of (slowest_wall_clock_time, stage0_sim_result).
    """
    pp = parallel_cfg.pp
    if pp <= 1:
        ops_list = build_fn(model_cfg, hw, parallel_cfg, rl_cfg, **kwargs)
        sim = simulate(ops_list)
        return sim.wall_clock_time, sim

    all_layers = model_cfg.get_layers()
    stages = _split_stages(all_layers, pp)

    slowest_time = 0.0
    stage0_sim = None

    num_stages = len(stages)
    for i, stage_layers in enumerate(stages):
        ops_list = build_fn(
            model_cfg, hw, parallel_cfg, rl_cfg,
            stage_layers=stage_layers,
            is_first_stage=(i == 0),
            is_last_stage=(i == num_stages - 1),
            **kwargs,
        )
        sim = simulate(ops_list)
        stage_time = sim.wall_clock_time
        if i == 0:
            stage0_sim = sim
        if stage_time > slowest_time:
            slowest_time = stage_time

    return slowest_time, stage0_sim