"""Hyperedge cues: pluggable scoring + filtering strategies.

A cue is a strategy that, given the per-frame node tensors and an existing
candidate graph, produces (or refines) per-hyperedge scores and optionally
prunes the graph by an internal threshold.

The default pipeline uses one ``GeometricCue`` (which builds the V-partite
hyperedge graph from reprojection error or one of the constraint-based
distances) followed by zero or more ``PhotometricCue`` instances that score
hyperedges by the appearance consistency of per-detection embeddings (re-ID,
DinoV2, ...). Adding a new cue requires only registering its class -- no
changes to the pipeline or config layout.

Public API
----------

* ``CueSpec``           -- declarative cue config, deserialized from YAML
* ``HyperedgeCue``      -- Protocol every cue implements
* ``HyperedgeContext``  -- per-frame inputs every cue's ``process`` receives
* ``CueResult``         -- the running result threaded through the cue chain
* ``build_cues``        -- factory that turns a list of ``CueSpec`` into cues
* ``CUE_REGISTRY``      -- name → cue class mapping; extend in third-party code
* ``score_hyperedges``  -- top-level entry point used by the pipeline
"""

from compose.cues.base import CueResult, CueSpec, HyperedgeContext, HyperedgeCue
from compose.cues.geometric import GeometricCue
from compose.cues.photometric import PhotometricCue

CUE_REGISTRY: dict[str, type[HyperedgeCue]] = {
    "geometric": GeometricCue,
    "photometric": PhotometricCue,
}


def build_cues(specs: list[CueSpec], num_views: int, device) -> list[HyperedgeCue]:
    """Instantiate the cue list described by ``specs``.

    Validates that the first cue is a graph-builder (currently only
    ``GeometricCue``) and that no two cues share a ``name``.
    """
    if not specs:
        raise ValueError("At least one cue must be configured (the graph builder).")
    if len({s.name for s in specs}) != len(specs):
        raise ValueError(f"Cue names must be unique; got {[s.name for s in specs]}")

    cues: list[HyperedgeCue] = []
    for i, spec in enumerate(specs):
        if spec.kind not in CUE_REGISTRY:
            raise ValueError(
                f"Unknown cue kind {spec.kind!r}. "
                f"Registered kinds: {sorted(CUE_REGISTRY)}"
            )
        cue_cls = CUE_REGISTRY[spec.kind]
        cue = cue_cls.from_spec(spec, num_views=num_views).to(device)
        if i == 0 and not cue.is_graph_builder:
            raise ValueError(
                f"The first cue must be a graph-builder; '{spec.name}' "
                f"({spec.kind}) is a refiner."
            )
        if i > 0 and cue.is_graph_builder:
            raise ValueError(
                f"Only the first cue may be a graph-builder; '{spec.name}' "
                f"({spec.kind}) is one but appears at position {i}."
            )
        cues.append(cue)
    return cues


def score_hyperedges(
    cues: list[HyperedgeCue], ctx: HyperedgeContext,
) -> CueResult:
    """Run the full cue chain and return the final ``CueResult``.

    The first cue builds the graph and produces an initial ``CueResult``;
    each subsequent cue takes the running result and either refines its
    scores, prunes its graph, or both.
    """
    result: CueResult | None = None
    for cue in cues:
        result = cue.process(ctx, result)
    assert result is not None
    return result


__all__ = [
    "CUE_REGISTRY",
    "CueResult",
    "CueSpec",
    "GeometricCue",
    "HyperedgeContext",
    "HyperedgeCue",
    "PhotometricCue",
    "build_cues",
    "score_hyperedges",
]
