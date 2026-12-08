"""Geometric hyperedge cue.

Builds the V-partite hypergraph from per-frame detections and scores each
hyperedge by a multi-view geometric consistency measure. Supports four
score types:

* ``reprojection`` (default) 
* ``epipolar``
* ``sampson``
* ``trifocal``
"""

from __future__ import annotations

import math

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
        score_error_space: str = "pixel",
        score_threshold: float | None = None,
        view_normalization: str = "legacy_power",
        world_to_meter_scale: float = 1.0,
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
        if score_error_space not in ("pixel", "point_to_ray"):
            raise ValueError(f"Unknown geometric score error space: {score_error_space!r}")
        if view_normalization not in ("legacy_power", "none"):
            raise ValueError(f"Unknown view normalization: {view_normalization!r}")
        if score_threshold is not None and not math.isfinite(score_threshold):
            raise ValueError("score_threshold must be finite")
        if not math.isfinite(world_to_meter_scale) or world_to_meter_scale <= 0:
            raise ValueError("world_to_meter_scale must be positive and finite")
        if score_type != "reprojection" and (score_error_space != "pixel" or score_threshold is not None):
            raise ValueError("Metric scoring and score_threshold require score_type=reprojection")
        self.score_error_space = score_error_space
        self.score_threshold = score_threshold
        self.view_normalization = view_normalization
        self.world_to_meter_scale = world_to_meter_scale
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
            score_error_space=params.pop("score_error_space", "pixel"),
            score_threshold=params.pop("score_threshold", None),
            view_normalization=params.pop("view_normalization", "legacy_power"),
            world_to_meter_scale=params.pop("world_to_meter_scale", 1.0),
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
            score_error_space=self.score_error_space,
            score_threshold=self.score_threshold,
            view_normalization=self.view_normalization,
            world_to_meter_scale=self.world_to_meter_scale,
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
