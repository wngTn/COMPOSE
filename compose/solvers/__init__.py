"""Hypergraph matching solvers.

Three implementations share the contract:

    chosen_mask, objective, info = solve_*(global_hedge_inc, hedge_scores, lam, ...)

- ``solve_hyperedge_ilp`` -- exact PuLP/CBC ILP.
- ``solve_hyperedge_bp`` -- vectorized loopy belief propagation (GPU).
- ``solve_hyperedge_greedy`` -- two-pass greedy ablation baseline.

Select one by key via ``SOLVER_REGISTRY`` (or ``PipelineConfig.matching_solver``,
one of ``"ilp" | "bp" | "greedy"``).
"""

from compose.solvers.bp import solve_hyperedge_bp_vectorized
from compose.solvers.greedy import solve_hyperedge_greedy
from compose.solvers.ilp import solve_hyperedge_ilp_single_objective

# Canonical, uniform public names; the originals are kept as back-compat aliases.
solve_hyperedge_ilp = solve_hyperedge_ilp_single_objective
solve_hyperedge_bp = solve_hyperedge_bp_vectorized

SOLVER_REGISTRY = {
    "ilp": solve_hyperedge_ilp,
    "bp": solve_hyperedge_bp,
    "greedy": solve_hyperedge_greedy,
}

__all__ = [
    "solve_hyperedge_ilp",
    "solve_hyperedge_bp",
    "solve_hyperedge_greedy",
    "solve_hyperedge_ilp_single_objective",
    "solve_hyperedge_bp_vectorized",
    "SOLVER_REGISTRY",
]
