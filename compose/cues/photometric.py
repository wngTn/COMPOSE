"""Photometric hyperedge cue.

Scores hyperedges by the appearance consistency of per-detection feature
embeddings (re-ID, DinoV2, ...). Generic over the embedding source: each
photometric cue carries a ``feature_key`` that names the per-detection
tensor in the data batch.

A photometric cue is always a refiner -- it operates on a graph that some
upstream cue (today, ``GeometricCue``) has already built. It can:

* multiply its score into the running ``hedge_scores`` (when
  ``contribute_score = True``), and / or
* prune hyperedges whose mean pairwise feature distance exceeds
  ``threshold`` (when ``threshold > 0``).
"""

from __future__ import annotations

import torch

from compose.cues.base import CueResult, CueSpec, HyperedgeContext


class PhotometricCue:
    """Pluggable photometric scorer / prefilter."""

    is_graph_builder: bool = False

    def __init__(
        self,
        *,
        name: str,
        num_views: int,
        feature_key: str,
        lam: float = 4.0,
        metric: str = "cosine",
        aggregation: str = "mean",
        threshold: float = -1.0,
        contribute_score: bool = True,
    ):
        self.name = name
        self.num_views = num_views
        self.feature_key = feature_key
        self.lam = float(lam)
        self.metric = metric
        self.aggregation = aggregation
        self.threshold = float(threshold)
        self.contribute_score = contribute_score
        self._inner = None  # lazy: the underlying nn.Module
        self._device = torch.device("cpu")

    @classmethod
    def from_spec(cls, spec: CueSpec, *, num_views: int) -> "PhotometricCue":
        params = dict(spec.params)
        try:
            feature_key = params.pop("feature_key")
        except KeyError as e:
            raise ValueError(
                f"Photometric cue {spec.name!r} requires a 'feature_key' param "
                f"naming the per-detection feature tensor in the data batch."
            ) from e
        cue = cls(
            name=spec.name,
            num_views=num_views,
            contribute_score=spec.contribute_score,
            feature_key=feature_key,
            lam=params.pop("lam", 4.0),
            metric=params.pop("metric", "cosine"),
            aggregation=params.pop("aggregation", "mean"),
            threshold=params.pop("threshold", -1.0),
        )
        if params:
            raise ValueError(f"photometric cue '{spec.name}': unknown params {sorted(params)}")
        return cue

    def to(self, device: torch.device) -> "PhotometricCue":
        self._device = device
        if self._inner is not None:
            self._inner = self._inner.to(device)
        return self

    # ------------------------------------------------------------------

    def process(
        self, ctx: HyperedgeContext, prev: CueResult | None,
    ) -> CueResult:
        if prev is None:
            raise ValueError(
                f"PhotometricCue {self.name!r} requires a graph-builder cue "
                f"to run first; got prev=None."
            )
        if prev.is_empty():
            return prev

        feats = ctx.feature_tensors.get(self.feature_key)
        if feats is None:
            raise ValueError(
                f"PhotometricCue {self.name!r} expects the data batch to carry "
                f"'{self.feature_key}' but it was not provided. Verify your "
                f"detections pickle contains this feature and the dataset is "
                f"loading it."
            )

        # No-op configuration (neither contributes a score nor prefilters):
        # skip the O(H*V^2*D) distance computation entirely.
        if not self.contribute_score and self.threshold <= 0.0:
            return prev

        feats = feats.to(device=self._device, dtype=prev.hedge_scores.dtype)

        # Build the underlying scorer module lazily so we can move it to device.
        if self._inner is None:
            from compose.cues._impl import PhotometricHyperedgeCue
            self._inner = PhotometricHyperedgeCue(
                num_views=self.num_views,
                lam=self.lam,
                metric=self.metric,
                aggregation=self.aggregation,
            ).to(self._device)

        reduced, has_pair = self._inner.compute_distance(
            feats, prev.global_hedge_inc, prev.bvnj_lookup, num_hedges=prev.num_hedges,
        )

        # ---- Optional prefilter: drop multi-view hyperedges whose distance > threshold.
        if self.threshold > 0.0:
            keep = ~(has_pair & (reduced > self.threshold))
            if not bool(keep.all()):
                prev = _compact_by_keep_mask(prev, keep)
                reduced = reduced[keep]
                has_pair = has_pair[keep]

        # ---- Score contribution.
        if not self.contribute_score:
            return prev

        score = torch.exp(-self.lam * reduced)
        score = torch.where(has_pair, score, torch.ones_like(score))
        return CueResult(
            global_hedge_inc=prev.global_hedge_inc,
            bvnj_lookup=prev.bvnj_lookup,
            hedge_scores=prev.hedge_scores * score,
            hedge_inc_scores=prev.hedge_inc_scores,
        )


def _compact_by_keep_mask(prev: CueResult, keep: torch.Tensor) -> CueResult:
    """Return a CueResult with only the hyperedges where ``keep`` is True."""
    H = int(keep.shape[0])
    H_kept = int(keep.sum().item())
    if H_kept == H:
        return prev
    device = prev.global_hedge_inc.device
    new_hid = torch.full((H,), -1, dtype=torch.long, device=device)
    new_hid[keep] = torch.arange(H_kept, device=device)
    inc_keep = keep[prev.global_hedge_inc[1].long()]
    gh = prev.global_hedge_inc[:, inc_keep].clone()
    gh[1] = new_hid[gh[1].long()]
    return CueResult(
        global_hedge_inc=gh,
        bvnj_lookup=prev.bvnj_lookup[inc_keep],
        hedge_scores=prev.hedge_scores[keep],
        hedge_inc_scores=prev.hedge_inc_scores[inc_keep],
    )
