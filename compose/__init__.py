"""COMPOSE: Hypergraph Cover Optimization for Multi-view 3D Human Pose Estimation.

COMPOSE estimates multi-view 3D human poses by matching 2D detections across
camera views as a weighted exact-cover optimization over a hypergraph of person
hypotheses, then triangulating the matched correspondences into 3D skeletons.

The symbols re-exported here form the stable, public API. Internal building
blocks (hypergraph construction, scoring kernels, camera math, filtering,
visualization, ...) remain available via their submodules, e.g.
``from compose.hypergraph import build_hyper_edges_grown``.

Typical use::

    from compose import PipelineConfig, load_dataset, build_cues, process_frame

    config = PipelineConfig.from_yaml("experiments/panoptic.yaml", split="test")
    dataset = load_dataset(config)
    cues = build_cues(config.cues, num_views=config.V, device="cuda")
    # ... iterate frames and call process_frame(...) ...
"""

from compose.config import PipelineConfig, ResultsLogger, RunManager
from compose.cues import (
    CUE_REGISTRY,
    CueResult,
    CueSpec,
    HyperedgeContext,
    HyperedgeCue,
    build_cues,
    score_hyperedges,
)
from compose.data import (
    BaseDataset,
    CampusDataset,
    MMORDataset,
    PanopticDataset,
    ShelfDataset,
    get_image_path,
    load_dataset,
)
from compose.pipeline import process_frame
from compose.solvers import (
    SOLVER_REGISTRY,
    solve_hyperedge_bp,
    solve_hyperedge_greedy,
    solve_hyperedge_ilp,
)
from compose.triangulation import triangulate_algebraic as triangulate

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Configuration & run management
    "PipelineConfig",
    "RunManager",
    "ResultsLogger",
    # Datasets
    "load_dataset",
    "get_image_path",
    "BaseDataset",
    "PanopticDataset",
    "ShelfDataset",
    "CampusDataset",
    "MMORDataset",
    # Cues
    "build_cues",
    "score_hyperedges",
    "CueSpec",
    "CueResult",
    "HyperedgeContext",
    "HyperedgeCue",
    "CUE_REGISTRY",
    # Solvers
    "solve_hyperedge_ilp",
    "solve_hyperedge_bp",
    "solve_hyperedge_greedy",
    "SOLVER_REGISTRY",
    # Pipeline & triangulation
    "process_frame",
    "triangulate",
]
