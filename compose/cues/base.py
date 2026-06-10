"""Cue protocol + shared dataclasses.

A cue is a strategy that contributes to the per-hyperedge scoring pipeline.
The contract is:

* The first cue in the chain is the *graph builder*: it consumes the raw
  per-frame node tensors (``HyperedgeContext``) and emits a fresh
  ``CueResult`` containing both the candidate graph and an initial score.
* Subsequent cues are *refiners*: they receive the running ``CueResult``,
  compute their own per-hyperedge scores, optionally apply a prefilter, and
  return an updated ``CueResult`` with the same shape contract.

Concretely, a refiner can:

* multiply its score into ``hedge_scores`` (the default behaviour for
  cues with ``contribute_score = True``),
* apply a per-hyperedge ``keep_mask`` to prune the graph and compact every
  result tensor accordingly,
* or both.

Cues must implement :meth:`HyperedgeCue.process`. They expose
``is_graph_builder`` so the runtime can validate that the first cue can
construct the graph from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch


@dataclass(kw_only=True)
class CueSpec:
    """Declarative cue config, typically loaded from YAML.

    All non-listed extras go in ``params`` and are forwarded to the cue's
    ``from_spec`` factory unchanged.
    """

    kind: str                       # registry key, e.g. "geometric" / "photometric"
    name: str                       # display name; must be unique within the cue list
    contribute_score: bool = True   # if False, the cue only filters; its score is the multiplicative identity
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class HyperedgeContext:
    """Per-frame inputs every cue's ``process`` receives.

    Carries the raw node tensors plus the dict of optional photometric
    feature tensors keyed by name (``reid_features``, ``dinov2_features``,
    ...). Cues that need a feature tensor look it up by their ``feature_key``.
    """

    node_data: torch.Tensor                 # (B, V, N, J, 3) [u, v, conf]
    node_mask: torch.Tensor                 # (B, V, N, J) bool
    cam_params: torch.Tensor                # (B, V, 51)
    feature_tensors: dict[str, torch.Tensor]  # name -> (B, V, N, D)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


@dataclass
class CueResult:
    """The running result threaded through the cue chain.

    Tensors share the same indexing convention as the legacy
    ``GeometricHyperedgeCue.forward`` outputs::

        global_hedge_inc:  (2, H_inc) -- (compact_node_id, compact_hedge_id) pairs
        bvnj_lookup:       (H_inc, 4) -- (b, v, n, j) per incidence
        hedge_scores:      (H,)        -- per-hyperedge cue, in (0, 1]
        hedge_inc_scores:  (H_inc,)    -- per-incidence cue
    """

    global_hedge_inc: torch.Tensor
    bvnj_lookup: torch.Tensor
    hedge_scores: torch.Tensor
    hedge_inc_scores: torch.Tensor

    @property
    def num_hedges(self) -> int:
        return int(self.hedge_scores.shape[0])

    def is_empty(self) -> bool:
        return self.num_hedges == 0


@runtime_checkable
class HyperedgeCue(Protocol):
    """Strategy interface every cue implements."""

    name: str
    is_graph_builder: bool   # True iff the cue can produce a fresh CueResult from raw context
    contribute_score: bool   # whether ``process`` multiplies its score into hedge_scores

    @classmethod
    def from_spec(cls, spec: CueSpec, *, num_views: int) -> "HyperedgeCue":
        """Construct a cue instance from a declarative spec."""
        ...

    def to(self, device: torch.device) -> "HyperedgeCue":
        """Move any internal state to ``device``."""
        ...

    def process(
        self, ctx: HyperedgeContext, prev: CueResult | None,
    ) -> CueResult:
        """Build / refine a ``CueResult``.

        ``prev is None`` is only valid if ``is_graph_builder`` is True. The
        return value must always be a complete, internally-consistent
        ``CueResult`` (i.e. tensor shapes line up; ``hedge_scores`` indexes
        into ``[0, num_hedges)``).
        """
        ...
