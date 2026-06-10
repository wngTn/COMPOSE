"""Geometric hyperedge cue.

Builds the V-partite hypergraph from per-frame detections and scores each
hyperedge by a multi-view geometric consistency measure. Supports four
score types:

* ``reprojection`` (default) -- uses the hierarchical / "grown"
  construction: triangulate per-joint, prune by squared-pixel reprojection
  threshold, repeat at every order. Memory-bounded by survivor count.
* ``epipolar``    -- algebraic constraint ``|x_b^T E x_a|`` per view pair
  in normalized camera coordinates.
* ``sampson``     -- pixel-space Sampson distance via the fundamental
  matrix ``F = K_b^{-T} E K_a^{-1}``.
* ``trifocal``    -- ``||[x_b]_x (sum_s x_a^s T_s) [x_c]_x||_F^2`` per
  view triple in normalized coordinates (Sampson fallback for 2-view
  groups).

For ``reprojection`` the cue uses the hierarchical grower directly. For the
other score types it falls back to the enumerate-then-prune path
(``GeometricHyperedgeCue`` in :mod:`compose.cues._impl`), which is fine for
ablation runs at small V where the combinatorial cost is manageable.
"""

from __future__ import annotations

import torch

from compose.cues.base import CueResult, CueSpec, HyperedgeContext

# The heavy scorers (``GeometricHyperedgeCue`` in compose.cues._impl and the
# ``build_hyper_edges_*`` grower in compose.hypergraph) are imported lazily
# inside the process methods to avoid a circular import at module load.
_VALID_SCORE_TYPES = ("reprojection", "epipolar", "sampson", "trifocal")


class GeometricCue:
    """Pluggable geometric scorer + graph builder."""

    is_graph_builder: bool = True

    def __init__(
        self,
        *,
        name: str = "geometric",
        num_views: int,
        score_type: str = "reprojection",
        lam: float = 0.01,
        pixel_threshold: float = 1024.0,
        score_joint_indices: list[int] | None = None,
        contribute_score: bool = True,
    ):
        if score_type not in _VALID_SCORE_TYPES:
            raise ValueError(
                f"score_type={score_type!r} not in {_VALID_SCORE_TYPES}. "
                f"Use ``reprojection`` for the production pipeline; the others are "
                f"for the cost-function ablation."
            )
        self.name = name
        self.num_views = num_views
        self.score_type = score_type
        self.lam = lam
        self.pixel_threshold = pixel_threshold
        self.score_joint_indices = score_joint_indices
        self.contribute_score = contribute_score

        # Built lazily so we can move modules to device after construction.
        self._legacy_scorer = None  # only used for non-reprojection score types
        self._device = torch.device("cpu")

    # --- Spec / device plumbing -----------------------------------------

    @classmethod
    def from_spec(cls, spec: CueSpec, *, num_views: int) -> "GeometricCue":
        params = dict(spec.params)
        cue = cls(
            name=spec.name,
            num_views=num_views,
            contribute_score=spec.contribute_score,
            score_type=params.pop("score_type", "reprojection"),
            lam=params.pop("lam", 0.01),
            pixel_threshold=params.pop("pixel_threshold", 1024.0),
            score_joint_indices=params.pop("score_joint_indices", None),
        )
        if params:
            raise ValueError(f"geometric cue '{spec.name}': unknown params {sorted(params)}")
        return cue

    def to(self, device: torch.device) -> "GeometricCue":
        self._device = device
        if self._legacy_scorer is not None:
            self._legacy_scorer = self._legacy_scorer.to(device)
        return self

    # --- Process --------------------------------------------------------

    def process(
        self, ctx: HyperedgeContext, prev: CueResult | None,
    ) -> CueResult:
        if prev is not None:
            raise ValueError(
                "GeometricCue must be the first cue in the chain (graph builder); "
                "received a non-None previous result."
            )
        if self.score_type == "reprojection":
            return self._process_reprojection(ctx)
        return self._process_legacy(ctx)

    # ------------------------------------------------------------------
    # Reprojection: hierarchical grown construction (the production path)
    # ------------------------------------------------------------------

    def _process_reprojection(self, ctx: HyperedgeContext) -> CueResult:
        from compose.hypergraph import build_hyper_edges_grown

        hedge_scores, hedge_inc_scores, gh, bvnj = build_hyper_edges_grown(
            node_data=ctx.node_data,
            node_mask=ctx.node_mask,
            cam_params=ctx.cam_params,
            pixel_threshold=self.pixel_threshold,
            lam=self.lam,
            score_joint_indices=self.score_joint_indices,
        )
        if not self.contribute_score and hedge_scores.numel() > 0:
            hedge_scores = torch.ones_like(hedge_scores)
            hedge_inc_scores = torch.ones_like(hedge_inc_scores)
        return CueResult(
            global_hedge_inc=gh,
            bvnj_lookup=bvnj,
            hedge_scores=hedge_scores,
            hedge_inc_scores=hedge_inc_scores,
        )

    # ------------------------------------------------------------------
    # Legacy enumerate-then-prune for epipolar / sampson / trifocal
    # ------------------------------------------------------------------

    def _process_legacy(self, ctx: HyperedgeContext) -> CueResult:
        from compose.cues._impl import GeometricHyperedgeCue
        from compose.hypergraph import build_hyper_edges_masked

        if self._legacy_scorer is None:
            self._legacy_scorer = GeometricHyperedgeCue(
                num_views=self.num_views,
                pixel_threshold=self.pixel_threshold,
                lam=self.lam,
                score_joint_indices=self.score_joint_indices,
                score_type=self.score_type,
            ).to(self._device)

        gh, bvnj = build_hyper_edges_masked(ctx.node_mask)
        node_img_masked = ctx.node_data[ctx.node_mask]
        hedge_scores, hedge_inc_scores, gh, bvnj = self._legacy_scorer(
            node_img_masked, gh, bvnj, ctx.cam_params,
        )
        if not self.contribute_score and hedge_scores.numel() > 0:
            hedge_scores = torch.ones_like(hedge_scores)
            hedge_inc_scores = torch.ones_like(hedge_inc_scores)
        return CueResult(
            global_hedge_inc=gh,
            bvnj_lookup=bvnj,
            hedge_scores=hedge_scores,
            hedge_inc_scores=hedge_inc_scores,
        )
