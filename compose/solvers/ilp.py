"""ILP solver for hypergraph matching (PuLP / CBC backend)."""

import pulp
import torch


def solve_hyperedge_ilp_single_objective(
    global_hedge_inc: torch.Tensor,  # (2, E_inc): [0]=node_ids, [1]=hedge_ids
    hedge_scores: torch.Tensor,  # (m,)
    lam: float,  # penalty λ per chosen hyperedge
    solver: pulp.LpSolver | None = None,
) -> tuple[torch.Tensor, float, dict]:
    """
    Solve: max sum_j (c_j - lam) * x_j
           s.t. for each node i: sum_{j: i ∈ H_j} x_j = 1
           x_j ∈ {0,1}

    Args:
        global_hedge_inc: LongTensor (2, E_inc)
        hedge_scores: Tensor (m,)
        lam: penalty λ on the number of chosen hyperedges
        solver: optional pulp solver instance

    Returns:
        chosen_mask: BoolTensor (m,) — True if hyperedge j is selected
        objective_value: optimal objective value
        info: dict with 'beliefs' key containing discrete ILP values (1.0 or 0.0)
    """
    # Move data to CPU/numpy for pulp
    global_hedge_inc_np = global_hedge_inc.detach().cpu().numpy()
    hedge_scores_np = hedge_scores.detach().cpu().numpy()

    node_ids = global_hedge_inc_np[0, :]
    hedge_ids = global_hedge_inc_np[1, :]

    m = hedge_scores_np.shape[0]

    # Empty-input guard (matches BP / greedy): nothing to cover.
    if m == 0 or node_ids.size == 0:
        return (
            torch.zeros(m, dtype=torch.bool, device=global_hedge_inc.device),
            0.0,
            {"beliefs": torch.zeros(m, dtype=hedge_scores.dtype, device=global_hedge_inc.device)},
        )

    n = int(node_ids.max()) + 1

    # Build incidence mapping
    node_to_hedges: list[set[int]] = [set() for _ in range(n)]
    for u, e in zip(node_ids, hedge_ids):
        node_to_hedges[int(u)].add(int(e))

    if max(hedge_ids) >= m:
        raise ValueError(f"hedge_scores has m={m}, but hedge id {max(hedge_ids)} found")

    # Define ILP problem
    prob = pulp.LpProblem("HyperedgeSetPartition", sense=pulp.LpMaximize)

    # Binary decision variables x_j
    x = {j: pulp.LpVariable(f"x_{j}", cat=pulp.LpBinary) for j in range(m)}

    # Objective
    prob += pulp.lpSum((float(hedge_scores_np[j]) - lam) * x[j] for j in range(m)), "Objective"

    # Constraints: exact cover
    for i in range(n):
        incident = node_to_hedges[i]
        if not incident:
            raise ValueError(f"Node {i} has no incident hyperedges; exact cover impossible.")
        prob += pulp.lpSum(x[j] for j in incident) == 1, f"cover_node_{i}"

    # Solve ILP
    if solver is None:
        solver = pulp.PULP_CBC_CMD(msg=False)

    result_status = prob.solve(solver)
    status_str = pulp.LpStatus[result_status]
    if status_str != "Optimal":
        raise RuntimeError(f"ILP did not find an optimal solution. Status: {status_str}")

    # Extract solution for BOTH the mask and the discrete "beliefs"
    chosen_mask = torch.zeros(m, dtype=torch.bool, device=global_hedge_inc.device)
    lp_values = torch.zeros(m, dtype=hedge_scores.dtype, device=global_hedge_inc.device)

    for j in range(m):
        val = pulp.value(x[j])
        if val is None:
            val = 0.0

        is_chosen = val > 0.5
        chosen_mask[j] = is_chosen
        lp_values[j] = float(is_chosen)

    objective_value = float(pulp.value(prob.objective))

    return chosen_mask, objective_value, {"beliefs": lp_values}
