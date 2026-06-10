"""Belief propagation solvers for hypergraph matching."""

from typing import Literal

import torch


def solve_hyperedge_bp_vectorized(
    global_hedge_inc: torch.Tensor,
    hedge_scores: torch.Tensor,
    lam: float = 2.5,
    max_iters: int = 100,
    damping: float = 0.5,
    convergence_tol: float = 1e-4,
    extraction: Literal["greedy", "decimation", "threshold"] = "greedy",
    threshold: float = 0.5,
    temperature: float = 1.0,
    gpu_extraction: bool = True,
    max_product: bool = False,
    convergence_check_interval: int = 5,
) -> tuple[torch.Tensor, float, dict]:
    """Solve hyperedge matching with vectorized loopy belief propagation.

    Runs sum-product (or max-product) belief propagation on the bipartite
    node/hyperedge factor graph, then extracts a discrete assignment.

    Args:
        global_hedge_inc: LongTensor ``(2, E_inc)`` incidence list; row 0 is
            node ids, row 1 is hyperedge ids.
        hedge_scores: Tensor ``(m,)`` per-hyperedge score in ``(0, 1]``.
        lam: Penalty subtracted from each hyperedge's log-potential (controls
            how many hyperedges are selected).
        max_iters: Maximum number of message-passing iterations.
        damping: Blend weight on the fresh message in ``[0, 1]``; HIGHER means
            LESS damping (more weight on the new message). ``damping=1.0``
            disables damping; ``damping -> 0`` freezes messages on prior values.
        convergence_tol: Max absolute message change below which BP is
            considered converged.
        extraction: Discrete-assignment strategy: ``"greedy"``,
            ``"decimation"``, or ``"threshold"``.
        threshold: Belief cutoff used when ``extraction="threshold"``.
        temperature: Softmax temperature applied to the log-potentials.
        gpu_extraction: If True, run the extraction step on the GPU.
        max_product: If True, use max-product instead of sum-product BP.
        convergence_check_interval: Iterations between convergence checks.

    Returns:
        chosen_mask: BoolTensor ``(m,)`` — True where hyperedge ``j`` is selected.
        objective_value: Objective value of the extracted assignment.
        info: Dict with ``"beliefs"`` ``(m,)``, ``"n_iters"`` and ``"converged"``.
    """
    device = global_hedge_inc.device
    dtype = hedge_scores.dtype

    node_ids = global_hedge_inc[0].long()
    hedge_ids = global_hedge_inc[1].long()

    m = int(hedge_scores.shape[0])
    n = int(node_ids.max().item()) + 1 if node_ids.numel() > 0 else 0
    E_inc = global_hedge_inc.shape[1]

    if m == 0 or n == 0 or E_inc == 0:
        return (
            torch.zeros(m, dtype=torch.bool, device=device),
            0.0,
            {"beliefs": torch.zeros(m, device=device), "n_iters": 0, "converged": True},
        )

    # Pre-compute log potentials (in-place chain)
    log_psi = hedge_scores.clamp_min(1e-10).log().sub_(lam).div_(temperature)

    # Pre-allocate message buffers
    lambda_inc = torch.zeros(E_inc, device=device, dtype=dtype)
    gamma_inc = torch.zeros(E_inc, device=device, dtype=dtype)

    # Pre-allocate loop temporaries to avoid per-iteration allocation
    gamma_sum_per_hedge = torch.zeros(m, device=device, dtype=dtype)
    if max_product:
        max_per_node = torch.empty(n, device=device, dtype=dtype)
        second_max_per_node = torch.empty(n, device=device, dtype=dtype)
        max_count_per_node = torch.empty(n, device=device, dtype=dtype)
    else:
        exp_sum_per_node = torch.zeros(n, device=device, dtype=dtype)

    # Pre-index log_psi for hedge messages (constant across iterations)
    log_psi_at_hedges = log_psi[hedge_ids]

    # Scalar for -inf in max-product (avoid repeated tensor creation)
    if max_product:
        neg_inf_scalar = torch.tensor(float("-inf"), device=device, dtype=dtype)

    converged = False
    n_iters = 0
    prev_beliefs = None
    beliefs_current = None

    for iteration in range(max_iters):
        # --- Lambda update (hedge -> node messages) ---
        gamma_sum_per_hedge.zero_()
        gamma_sum_per_hedge.index_add_(0, hedge_ids, gamma_inc)

        new_lambda = log_psi_at_hedges + gamma_sum_per_hedge[hedge_ids] - gamma_inc

        if damping < 1.0:
            new_lambda.mul_(damping).add_(lambda_inc, alpha=(1 - damping))

        lambda_inc = new_lambda

        # --- Gamma update (node -> hedge messages) ---
        if max_product:
            max_per_node.fill_(float("-inf"))
            second_max_per_node.fill_(float("-inf"))

            max_per_node.scatter_reduce_(0, node_ids, lambda_inc, reduce="amax", include_self=True)
            is_max = lambda_inc == max_per_node[node_ids]

            # Count how many incidences tie for each node's max. When two or more
            # tie, removing one still leaves a max, so the leave-one-out max for a
            # tied entry is the max itself -- not the (masked) second-largest.
            max_count_per_node.zero_()
            max_count_per_node.index_add_(0, node_ids, is_max.to(dtype))
            max_is_unique = max_count_per_node[node_ids] < 1.5

            # Avoid .clone(): build masked values with torch.where directly
            lambda_masked = torch.where(is_max, neg_inf_scalar, lambda_inc)
            second_max_per_node.scatter_reduce_(0, node_ids, lambda_masked, reduce="amax", include_self=True)

            # Leave-one-out max: the second-largest only for a node's unique max
            # entry; the max itself for non-max entries and for tied maxima.
            other_max = torch.where(is_max & max_is_unique, second_max_per_node[node_ids], max_per_node[node_ids])
            new_gamma = other_max.clamp_min(0).neg_()
        else:
            lambda_clamped = lambda_inc.clamp(max=80)
            exp_lambda = torch.exp(lambda_clamped)

            exp_sum_per_node.zero_()
            exp_sum_per_node.index_add_(0, node_ids, exp_lambda)

            other_exp_sum = exp_sum_per_node[node_ids] - exp_lambda
            new_gamma = -torch.log1p(other_exp_sum.clamp_min(0))

        if damping < 1.0:
            new_gamma.mul_(damping).add_(gamma_inc, alpha=(1 - damping))

        gamma_inc = new_gamma
        n_iters = iteration + 1

        # Check convergence periodically via belief stability (reduces GPU syncs)
        if n_iters % convergence_check_interval == 0:
            gamma_sum_per_hedge.zero_()
            gamma_sum_per_hedge.index_add_(0, hedge_ids, gamma_inc)
            beliefs_current = torch.sigmoid(log_psi + gamma_sum_per_hedge)

            if prev_beliefs is not None:
                belief_delta = (beliefs_current - prev_beliefs).abs().max().item()
                if belief_delta < convergence_tol:
                    converged = True
                    break
            prev_beliefs = beliefs_current.clone()

    # Final beliefs — reuse if we just computed them on the last convergence check
    if beliefs_current is not None and (converged or n_iters % convergence_check_interval == 0):
        beliefs = beliefs_current
    else:
        gamma_sum_per_hedge.zero_()
        gamma_sum_per_hedge.index_add_(0, hedge_ids, gamma_inc)
        beliefs = torch.sigmoid(log_psi + gamma_sum_per_hedge)

    effective_scores = hedge_scores - lam

    # --- Extraction ---
    if extraction == "greedy" and gpu_extraction:
        chosen_mask = _extract_greedy_gpu(node_ids, hedge_ids, effective_scores, m, n, device)
    elif extraction == "threshold":
        chosen_mask = _extract_threshold_gpu(beliefs, threshold, node_ids, hedge_ids, m, n, device)
    elif extraction == "decimation":
        chosen_mask = _extract_threshold_gpu(beliefs, 0.5, node_ids, hedge_ids, m, n, device)
    else:
        # CPU greedy fallback with CSR adjacency + heap
        chosen_mask = _extract_greedy_cpu(node_ids, hedge_ids, effective_scores, m, n, device)

    chosen_indices = chosen_mask.nonzero(as_tuple=False).view(-1)
    objective_value = float(effective_scores[chosen_indices].sum()) if len(chosen_indices) > 0 else 0.0

    return (
        chosen_mask,
        objective_value,
        {
            "beliefs": beliefs,
            "n_iters": n_iters,
            "converged": converged,
            "inference": "max_product" if max_product else "sum_product",
        },
    )


# ---------------------------------------------------------------------------
# Vectorized threshold / decimation extraction (GPU)
# ---------------------------------------------------------------------------


def _extract_threshold_gpu(
    beliefs: torch.Tensor,
    threshold: float,
    node_ids: torch.Tensor,
    hedge_ids: torch.Tensor,
    m: int,
    n: int,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized threshold extraction: greedily pick highest-belief
    hyperedges above threshold, skipping those with node conflicts.

    Works for both threshold and decimation (threshold=0.5) modes.
    Iterates in descending belief order but uses GPU scatter ops
    instead of Python sets for conflict checking.
    """
    chosen_mask = torch.zeros(m, dtype=torch.bool, device=device)
    covered_nodes = torch.zeros(n, dtype=torch.bool, device=device)

    # Sort hyperedges by belief descending
    sorted_hedges = torch.argsort(beliefs, descending=True)

    # Pre-build CSR-like mapping: for each hedge, which incidence entries?
    # Sort incidence by hedge_id for efficient slicing
    sort_idx = hedge_ids.argsort()
    sorted_hedge_ids = hedge_ids[sort_idx]
    sorted_node_ids = node_ids[sort_idx]

    # Compute CSR offsets for hedges
    hedge_counts = torch.zeros(m + 1, device=device, dtype=torch.long)
    hedge_counts.index_add_(0, sorted_hedge_ids + 1, torch.ones_like(sorted_hedge_ids))
    hedge_offsets = hedge_counts.cumsum(0)

    # Iterate in sorted order — this is sequential but each step is O(k) where k is hedge size
    for e_idx in sorted_hedges:
        e = e_idx.item()
        if beliefs[e] < threshold:
            break

        start = hedge_offsets[e].item()
        end = hedge_offsets[e + 1].item()
        nodes_in_e = sorted_node_ids[start:end]

        # Check if any node is already covered
        if covered_nodes[nodes_in_e].any():
            continue

        chosen_mask[e] = True
        covered_nodes[nodes_in_e] = True

    return chosen_mask


# ---------------------------------------------------------------------------
# CPU greedy extraction with CSR adjacency + heap (O(m log m))
# ---------------------------------------------------------------------------


def _extract_greedy_cpu(
    node_ids: torch.Tensor,
    hedge_ids: torch.Tensor,
    effective_scores: torch.Tensor,
    m: int,
    n: int,
    device: torch.device,
) -> torch.Tensor:
    """Greedy extraction using CSR adjacency and sorted traversal.

    O(m log m) from the initial sort, then O(E_inc) total work across
    all iterations (each incidence edge visited at most twice).
    """
    import heapq

    # Move to CPU for Python-level iteration
    node_ids_cpu = node_ids.cpu().numpy()
    hedge_ids_cpu = hedge_ids.cpu().numpy()
    scores_cpu = effective_scores.cpu().numpy()

    # Build CSR for hedge -> nodes
    # Sort by hedge_id
    order = hedge_ids_cpu.argsort()
    sorted_hedges = hedge_ids_cpu[order]
    sorted_nodes = node_ids_cpu[order]

    # CSR offsets for hedge -> nodes
    hedge_offsets = [0] * (m + 1)
    for e in sorted_hedges:
        hedge_offsets[e + 1] += 1
    for i in range(1, m + 1):
        hedge_offsets[i] += hedge_offsets[i - 1]

    # Build node -> hedges CSR
    order_n = node_ids_cpu.argsort()
    sorted_nodes_n = node_ids_cpu[order_n]
    sorted_hedges_n = hedge_ids_cpu[order_n]

    node_offsets = [0] * (n + 1)
    for d in sorted_nodes_n:
        node_offsets[d + 1] += 1
    for i in range(1, n + 1):
        node_offsets[i] += node_offsets[i - 1]

    # Priority queue: (-priority, hedge_id)
    # For matching, each hyperedge covers k nodes and priority = score / k
    chosen = [False] * m
    covered = [False] * n
    excluded = [False] * m

    heap = []
    for e in range(m):
        start, end = hedge_offsets[e], hedge_offsets[e + 1]
        k = end - start
        if k > 0:
            priority = scores_cpu[e] / k
            heapq.heappush(heap, (-priority, e))

    chosen_mask = torch.zeros(m, dtype=torch.bool, device=device)
    n_covered = 0

    while heap and n_covered < n:
        neg_priority, e = heapq.heappop(heap)
        if excluded[e] or chosen[e]:
            continue

        # Get nodes for this hedge
        start, end = hedge_offsets[e], hedge_offsets[e + 1]
        nodes_e = sorted_nodes[start:end]

        # Check for conflicts
        conflict = False
        for d in nodes_e:
            if covered[d]:
                conflict = True
                break
        if conflict:
            excluded[e] = True
            continue

        # Choose this hedge
        chosen[e] = True
        chosen_mask[e] = True
        excluded[e] = True

        # Mark nodes covered and exclude conflicting hedges
        for d in nodes_e:
            if not covered[d]:
                covered[d] = True
                n_covered += 1
                # Exclude all other hedges containing this node
                ns, ne = node_offsets[d], node_offsets[d + 1]
                for j in range(ns, ne):
                    excluded[sorted_hedges_n[j]] = True

    return chosen_mask


# ---------------------------------------------------------------------------
# GPU greedy extraction (optimized)
# ---------------------------------------------------------------------------


def _extract_greedy_gpu(
    node_ids: torch.Tensor,
    hedge_ids: torch.Tensor,
    effective_scores: torch.Tensor,
    m: int,
    n: int,
    device: torch.device,
    skip_dedup: bool = False,
) -> torch.Tensor:
    """GPU greedy extraction with reduced per-iteration overhead.

    Optimizations:
    - Optional skip of dedup if incidence is already unique.
    - Pre-computed CSR offsets for hedge->node mapping.
    - Reduced GPU syncs by batching exclusion updates.
    """
    if not skip_dedup:
        # Dedup incidence entries
        combined = node_ids.long() * m + hedge_ids.long()
        unique_combined = combined.unique()
        node_ids = unique_combined // m
        hedge_ids = unique_combined % m

    E_inc = node_ids.shape[0]

    chosen_mask = torch.zeros(m, dtype=torch.bool, device=device)
    covered_nodes = torch.zeros(n, dtype=torch.bool, device=device)
    excluded_hedges = torch.zeros(m, dtype=torch.bool, device=device)

    # Pre-compute nodes per hedge (constant)
    ones_inc = torch.ones(E_inc, device=device, dtype=torch.float32)
    total_nodes_per_hedge = torch.zeros(m, device=device, dtype=torch.float32)
    total_nodes_per_hedge.index_add_(0, hedge_ids, ones_inc)

    scores = effective_scores.float()

    # Pre-sort incidence by hedge_id for efficient node lookup
    sort_idx = hedge_ids.argsort()
    sorted_hedge_ids = hedge_ids[sort_idx]
    sorted_node_ids = node_ids[sort_idx]

    # CSR offsets for hedge -> incidence entries
    hedge_counts = torch.zeros(m + 1, device=device, dtype=torch.long)
    hedge_counts.index_add_(0, sorted_hedge_ids + 1, torch.ones(E_inc, device=device, dtype=torch.long))
    hedge_offsets = hedge_counts.cumsum(0)

    n_covered = 0

    for _ in range(m):
        if n_covered >= n:
            break

        # Compute uncovered count per hedge via scatter
        is_inc_node_covered = covered_nodes[node_ids]
        uncovered_per_inc = (~is_inc_node_covered).float()
        uncovered_count = torch.zeros(m, device=device, dtype=torch.float32)
        uncovered_count.index_add_(0, hedge_ids, uncovered_per_inc)

        # A hedge has a conflict if any of its nodes are covered
        has_conflict = (total_nodes_per_hedge - uncovered_count) > 0.5
        valid_mask = ~excluded_hedges & ~has_conflict & (uncovered_count > 0.5)
        if not valid_mask.any():
            break

        # Compute priorities only for valid hedges
        priorities = torch.full((m,), float("-inf"), device=device, dtype=torch.float32)
        valid_uncovered = uncovered_count.clamp_min(1.0)
        priorities[valid_mask] = scores[valid_mask] / valid_uncovered[valid_mask]
        best_e = priorities.argmax().item()
        if priorities[best_e] == float("-inf"):
            break

        chosen_mask[best_e] = True
        excluded_hedges[best_e] = True

        # Use CSR offsets to find nodes in best hedge (avoids boolean index)
        start = hedge_offsets[best_e].item()
        end = hedge_offsets[best_e + 1].item()
        nodes_in_best = sorted_node_ids[start:end]

        n_covered += (~covered_nodes[nodes_in_best]).sum().item()
        covered_nodes[nodes_in_best] = True

        # Exclude all hedges that share any now-covered node
        hedges_to_exclude = hedge_ids[covered_nodes[node_ids]].unique()
        excluded_hedges[hedges_to_exclude] = True

    return chosen_mask
