"""Configuration dataclasses and run management utilities."""

import difflib
import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from compose.cues.base import CueSpec


def sequence_slug(sequence: str) -> str:
    """Use a nested recording name as a single output filename component."""
    return sequence.replace("/", "__").replace("\\", "__")


def _get_timestamp() -> str:
    """Generate timestamp string for run directory."""
    return datetime.now().strftime("%Y_%m_%d_%H_%M")


def _cue_spec_from_dict(d: dict[str, Any]) -> CueSpec:
    """Deserialize one entry of the YAML ``cues:`` list into a CueSpec.

    The ``kind``, ``name``, and ``contribute_score`` keys map directly onto
    CueSpec fields; everything else goes into ``params`` and is forwarded to
    the cue's ``from_spec`` factory.
    """
    if not isinstance(d, dict):
        raise TypeError(f"cue entry must be a mapping, got {type(d).__name__}: {d!r}")
    d = dict(d)  # don't mutate caller's data
    try:
        kind = d.pop("kind")
        name = d.pop("name")
    except KeyError as e:
        raise ValueError(f"cue entry missing required field {e}: {d!r}") from None
    contribute_score = d.pop("contribute_score", True)
    return CueSpec(kind=kind, name=name, contribute_score=contribute_score, params=d)


def _parse_cli_value(value_str: str) -> Any:
    """Parse a CLI string value to the appropriate Python type.

    Tries JSON parsing first (handles booleans, numbers, lists, objects),
    then falls back to raw string.
    """
    try:
        return json.loads(value_str)
    except json.JSONDecodeError:
        return value_str


@dataclass
class PipelineConfig:
    """Configuration for pose estimation pipeline."""
    root_id : int | list = -1 # Set during run-time

    # Dataset paths
    dataset: str = ""
    dataset_path: Path = Path("./data/panoptic")
    detections_path: str = ""
    output_dir: Path = Path("./output")

    # Dataset parameters
    interval: int = 1  # For Testing: 12, For Training: 1
    batch_size: int = 1
    num_workers: int = 4

    # Sequences and cameras
    sequences: list = field(default_factory=list)
    cameras: list = field(default_factory=list)

    # Hypergraph parameters
    V: int = 0  # Max number of views
    N: int = 10  # Max number of persons per view
    J: int = 0  # Number of joints

    # Confidence thresholds
    hedge_conf_thresh: float = 0.4  # Main threshold for hyperedge construction
    single_hedge_score: float = 1.0  # Initial score for single-view hyperedges
    root_min_conf: float = 0.2  # Minimum confidence for root joint
    triangulation_threshold: float = 0.3  # Threshold for triangulation
    confidence_threshold: float = 0.3  # General confidence threshold for visualization

    # Matching parameters
    matching_solver: str = "ilp"  # One of: "ilp", "bp", "greedy"
    lam: float = 2.5  # Penalty per chosen hyperedge

    # Belief propagation parameters
    bp_max_iters: int = 100
    bp_damping: float = 0.5
    bp_convergence_tol: float = 1e-4
    bp_extraction: str = "greedy"  # One of: "greedy", "decimation", "threshold"
    bp_threshold: float = 0.5
    bp_temperature: float = 1.0
    bp_gpu_extraction: bool = True
    bp_max_product: bool = False

    # Hyperedge cue chain. The first cue is the graph builder; the rest refine
    # scores and / or apply prefilters. See ``compose.cues`` for the strategy
    # interface and the YAML schema below.
    #
    #   cues:
    #     - kind: geometric        # registered cue kind (geometric | photometric)
    #       name: reprojection     # unique name within the chain
    #       score_type: reprojection
    #       lam: 0.01
    #       pixel_threshold: 1024
    #     - kind: photometric      # optional re-ID / DinoV2 cue
    #       name: reid
    #       feature_key: reid_features
    #       lam: 4.0
    #       metric: cosine
    #       aggregation: mean
    #       threshold: -1
    cues: list[CueSpec] = field(default_factory=lambda: [
        CueSpec(kind="geometric", name="reprojection", params={
            "score_type": "reprojection", "lam": 0.01, "pixel_threshold": 1024.0,
        }),
    ])
    score_joint_indices: list = field(default_factory=lambda: [-1])  # [-1] = all joints; otherwise indices to average across

    # Video generation
    video_fps: int = 15
    video_codec: str = "mp4v"
    save_video: bool = True
    save_image_interval: int = 256
    jpeg_quality: int = 20
    visualization_max_width: int | None = None
    visualization_max_height: int | None = None

    # Visualization parameters
    line_thickness: int = 10
    keypoint_radius: int = 16
    font_scale: float = 3.0
    font_thickness: int = 2
    text_offset_x: int = 10
    text_offset_y: int = -10
    unmatched_color: tuple[int, int, int] = (128, 128, 128)

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        split: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> "PipelineConfig":
        """Load configuration from a YAML file.

        Args:
            yaml_path: Path to the YAML configuration file.
            split: Optional split name (e.g., ``"train"``, ``"test"``).
                When provided, values from the ``splits.<split>`` section of
                the YAML are merged on top of the base config.
            overrides: Optional dict of key-value pairs applied last, after
                base config and split merging. Useful for CLI overrides.

        Returns:
            PipelineConfig instance with values from YAML merged with defaults.
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with open(yaml_path) as f:
            yaml_data: dict[str, Any] = yaml.safe_load(f) or {}

        # --- Handle splits section ---
        splits = yaml_data.pop("splits", None)
        if split is not None:
            if splits is None:
                raise ValueError(
                    f"Config file has no 'splits' section, but --split={split} was specified."
                )
            if split not in splits:
                available = ", ".join(splits.keys())
                raise ValueError(f"Unknown split '{split}'. Available splits: {available}")
            # Merge split-specific values on top of the base config
            yaml_data.update(splits[split])
        elif splits is not None:
            available = ", ".join(splits.keys())
            raise ValueError(
                f"Config file defines splits ({available}). "
                f"Please specify one with --split."
            )

        # --- Apply CLI overrides last ---
        if overrides:
            yaml_data.update(overrides)

        # Rename legacy YAML key
        if "pseudo_label_path" in yaml_data and "detections_path" not in yaml_data:
            yaml_data["detections_path"] = yaml_data.pop("pseudo_label_path")

        # Convert dataset_path to Path if present
        if "dataset_path" in yaml_data:
            yaml_data["dataset_path"] = Path(yaml_data["dataset_path"])

        # Resolve cameras: either a config name (str) or an explicit list
        if "cameras" in yaml_data:
            if isinstance(yaml_data["cameras"], str):
                from compose.skeleton import resolve_camera_config

                yaml_data["cameras"] = resolve_camera_config(
                    yaml_data["cameras"], dataset=yaml_data.get("dataset")
                )
            else:
                # Normalize explicit entries so list-form Panoptic cameras
                # become (panel, node) tuples like the named presets produce.
                yaml_data["cameras"] = [
                    tuple(cam) if isinstance(cam, (list, tuple)) else cam
                    for cam in yaml_data["cameras"]
                ]

        # Derive V (number of views) from the resolved camera list
        if "cameras" in yaml_data:
            yaml_data["V"] = len(yaml_data["cameras"])

        # Convert unmatched_color from list to tuple if present
        if "unmatched_color" in yaml_data:
            yaml_data["unmatched_color"] = tuple(yaml_data["unmatched_color"])

        # Cues list: each entry is a dict {kind, name, contribute_score, ...other-params}.
        # Pop the meta fields (kind / name / contribute_score) and stuff the rest in `params`.
        if "cues" in yaml_data:
            yaml_data["cues"] = [_cue_spec_from_dict(d) for d in yaml_data["cues"]]

        # Convenience overrides that target the geometric (graph-builder) cue
        # rather than a top-level field. These let the ``--pixel-threshold`` CLI
        # flag (and ``--set pixel_threshold=... / geom_lam=...``) tune the cue
        # without spelling out a full ``cues:`` block.
        geom_cue_overrides: dict[str, Any] = {}
        if "pixel_threshold" in yaml_data:
            geom_cue_overrides["pixel_threshold"] = yaml_data.pop("pixel_threshold")
        if "geom_lam" in yaml_data:
            geom_cue_overrides["lam"] = yaml_data.pop("geom_lam")

        # Friendly error for old-style configs.
        legacy_keys = {
            "geom_score_type", "score_function",
            "use_reid", "reid_lam", "reid_metric", "reid_aggregation", "reid_threshold",
            "use_dinov2", "dinov2_lam", "dinov2_metric", "dinov2_aggregation", "dinov2_threshold",
        }
        present = legacy_keys & set(yaml_data)
        if present:
            raise ValueError(
                f"YAML uses pre-refactor cue keys ({sorted(present)}). "
                f"Replace them with a `cues:` list. See compose/cues/__init__.py for the schema."
            )

        # Friendly error for unknown top-level keys (typo guard).
        valid_keys = {f.name for f in fields(cls)}
        unknown = [k for k in yaml_data if k not in valid_keys]
        if unknown:
            hints = []
            for k in unknown:
                close = difflib.get_close_matches(k, valid_keys, n=1)
                hints.append(repr(k) + (f" (did you mean {close[0]!r}?)" if close else ""))
            raise ValueError(
                f"Unknown config key(s): {', '.join(hints)}. "
                f"Cue-specific parameters belong inside the `cues:` list, not at the top level."
            )

        config = cls(**yaml_data)

        if geom_cue_overrides:
            for spec in config.cues:
                if spec.kind == "geometric":
                    spec.params.update(geom_cue_overrides)
                    break
            else:
                raise ValueError(
                    "pixel_threshold / geom_lam was provided but the cue chain has no "
                    "`geometric` cue to apply it to."
                )

        # The top-level ``score_joint_indices`` is a convenience that targets the
        # geometric (graph-builder) cue, which is the single source of truth for
        # which joints are averaged. Apply it unless the cue sets its own.
        for spec in config.cues:
            if spec.kind == "geometric" and "score_joint_indices" not in spec.params:
                spec.params["score_joint_indices"] = config.score_joint_indices
                break

        # Catch under-specified configs early (e.g. J/cameras only set per-split).
        if config.J <= 0:
            raise ValueError(
                f"Config resolved to J={config.J}. Set the joint count `J`; for some datasets "
                f"it is only defined inside a split, so make sure you passed the right --split."
            )
        if config.V <= 0:
            raise ValueError(
                f"Config resolved to V={config.V} views. Set `cameras` (a preset name like "
                f"CMU0/Shelf5, or an explicit list)."
            )

        return config

    @staticmethod
    def build_overrides(**cli_args: Any) -> dict[str, Any]:
        """Build an overrides dict from CLI arguments, dropping None values.

        Also parses ``--set KEY=VALUE`` pairs from a ``set`` key (list of
        strings) and merges them in.
        """
        set_pairs = cli_args.pop("set", None)
        overrides = {k: v for k, v in cli_args.items() if v is not None}

        if set_pairs:
            for kv in set_pairs:
                if "=" not in kv:
                    raise ValueError(f"Invalid --set format: '{kv}'. Expected KEY=VALUE.")
                key, value = kv.split("=", 1)
                overrides[key] = _parse_cli_value(value)

        return overrides or {}

    def to_dict(self) -> dict:
        """Convert config to dictionary, handling Path objects."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
        return d


class RunManager:
    """Manages output directories and files for a single run."""

    def __init__(self, base_dir: Path = Path("./output/panoptic"), name: str = "", timestamp: str | None = None):
        self.timestamp = timestamp or _get_timestamp()
        self.run_dir = base_dir / f"{self.timestamp}_{name}" if name else base_dir / self.timestamp
        self._setup_directories()

    def _setup_directories(self):
        """Create run directory structure."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)

    @property
    def images_dir(self) -> Path:
        return self.run_dir / "images"

    @property
    def video_path(self) -> Path:
        return self.run_dir / f"{self.timestamp}.mp4"

    @property
    def pickle_path(self) -> Path:
        return self.run_dir / f"poses_{self.timestamp}.pkl"

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.json"

    @property
    def results_path(self) -> Path:
        return self.run_dir / "results.log"

    def save_config(self, config: PipelineConfig):
        """Save configuration to JSON file."""
        with open(self.config_path, "w") as f:
            json.dump(config.to_dict(), f, indent=2)

    def get_image_path(self, seq_name: str, frame_num: int) -> Path:
        """Get path for saving a frame image."""
        return self.images_dir / f"{sequence_slug(seq_name)}_{frame_num:08d}_poses.jpg"


class ResultsLogger:
    """Logger for evaluation results that writes to both file and terminal."""

    def __init__(self, results_path: Path, echo: bool = True):
        self.results_path = results_path
        self.echo = echo
        self._lines: list[str] = []

    def log(self, message: str):
        """Buffer a message and, when ``echo`` is set, print it to the terminal."""
        if self.echo:
            print(message)
        self._lines.append(message)

    def save(self):
        """Write buffered messages to results file."""
        with open(self.results_path, "w") as f:
            f.write("\n".join(self._lines))
