"""Greedy maximum-weight hyperedge cover (ablation baseline)."""

import torch


def solve_hyperedge_greedy(
    global_hedge_inc: torch.Tensor,  # (2, E_inc): [0]=node_ids, [1]=hedge_ids
    hedge_scores: torch.Tensor,       # (m,)
    lam: float,
    bvnj_lookup: torch.Tensor | None = None,  # (E_inc, 4) used to identify single-view hedges
) -> tuple[torch.Tensor, float, dict]:
    """Greedy maximum-weight set packing over hyperedges (ablation baseline).

    Picks hyperedges in two passes:

    1. **Multi-view first.** Among hyperedges that span at least two distinct
       camera views, repeatedly select the highest-scoring one whose incident
       nodes are all still unclaimed.
    2. **Single-view fallback.** For any detection still uncovered after pass
       one, claim its single-view hyperedge so every detection ends up assigned
       (matching the ``augment_with_single_view_hyperedges`` invariant the
       ILP/BP solvers rely on).

    The two-pass split is necessary because the augmented single-view
    hyperedges carry the constant ``single_hedge_score`` (=1.0) which is
    structurally larger than typical multi-view geometric scores -- a naive
    one-pass greedy would lock out every multi-view hyperedge. The ILP/BP
    objectives avoid this via the ``lam`` penalty against picking many
    hyperedges; greedy mimics it by preferring multi-view coverage.

    ``lam`` does not drive selection (greedy has no per-edge penalty; the
    two-pass split provides the analogous bias toward few high-coverage
    hyperedges). It is only folded into the reported ``objective_value`` so that
    value is comparable to the ILP/BP objectives (``sum(scores - lam)``).

    If ``bvnj_lookup`` is not provided, falls back to a single-pass greedy
    (purely score-driven), which is what most reviewers will want to see as
    a worst-case baseline anyway.

    Returns:
        chosen_mask: BoolTensor (m,)
        objective_value: sum of chosen hyperedge scores.
        info: dict with 'beliefs' key (chosen_mask cast to float).
    """
    device = hedge_scores.device
    m = hedge_scores.shape[0]
    if m == 0:
        empty = torch.zeros(0, dtype=torch.bool, device=device)
        return empty, 0.0, {"beliefs": torch.zeros(0, device=device)}

    inc_cpu = global_hedge_inc.detach().cpu().numpy()
    scores_cpu = hedge_scores.detach().cpu().numpy()
    node_ids = inc_cpu[0, :]
    hedge_ids = inc_cpu[1, :]

    # Build hedge -> incident-node-set
    hedge_nodes: list[set[int]] = [set() for _ in range(m)]
    for u, e in zip(node_ids, hedge_ids):
        hedge_nodes[int(e)].add(int(u))

    # Identify multi-view hyperedges from bvnj_lookup if available.
    multi_view_mask = None
    if bvnj_lookup is not None:
        bvnj_cpu = bvnj_lookup.detach().cpu().numpy()
        hedge_views: list[set[int]] = [set() for _ in range(m)]
        for v_id, h_id in zip(bvnj_cpu[:, 1], hedge_ids):
            hedge_views[int(h_id)].add(int(v_id))
        multi_view_mask = [len(s) >= 2 for s in hedge_views]

    chosen_indices: list[int] = []
    claimed: set[int] = set()
    order = scores_cpu.argsort()[::-1]

    # ---- Pass 1: multi-view hyperedges, descending score ----
    for j in order:
        ji = int(j)
        if multi_view_mask is not None and not multi_view_mask[ji]:
            continue
        nodes = hedge_nodes[ji]
        if not nodes or claimed.isdisjoint(nodes):
            chosen_indices.append(ji)
            claimed.update(nodes)

    # ---- Pass 2: single-view fallback for uncovered detections ----
    if multi_view_mask is not None:
        for j in order:
            ji = int(j)
            if multi_view_mask[ji]:
                continue
            nodes = hedge_nodes[ji]
            if nodes and claimed.isdisjoint(nodes):
                chosen_indices.append(ji)
                claimed.update(nodes)

    chosen_mask = torch.zeros(m, dtype=torch.bool, device=device)
    if chosen_indices:
        idx = torch.tensor(chosen_indices, dtype=torch.long, device=device)
        chosen_mask[idx] = True

    objective = float((hedge_scores[chosen_mask] - lam).sum().item())
    beliefs = chosen_mask.to(hedge_scores.dtype)
    return chosen_mask, objective, {"beliefs": beliefs}
