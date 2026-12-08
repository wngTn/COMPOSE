<h1 align="center">COMPOSE</h1>

<p align="center">
  <b>Hypergraph Cover Optimization for<br>Multi-view 3D Human Pose Estimation</b>
</p>

<p align="center">
  Tony Danjun Wang &nbsp;·&nbsp; Tolga Birdal &nbsp;·&nbsp; Nassir Navab &nbsp;·&nbsp; Lennart Bastian
</p>
<p align="center">
  <sub>Technical University of Munich &nbsp;·&nbsp; Munich Center for Machine Learning &nbsp;·&nbsp; Imperial College London</sub>
</p>

<p align="center">
  <a href="https://wngtn.github.io/COMPOSE"><img src="https://img.shields.io/badge/Project-Page-0a7d2c?style=for-the-badge&logo=github&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2601.09698"><img src="https://img.shields.io/badge/arXiv-2601.09698-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2601.09698"><img src="https://img.shields.io/badge/Paper-PDF-2563eb?style=for-the-badge&logoColor=white" alt="Paper"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/BibTeX-cite-1f2937?style=for-the-badge" alt="BibTeX"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.7">
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.8">
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="MIT License"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="92%" alt="COMPOSE replaces pairwise correspondence filtering with higher-order hyperedge filtering: geometrically consistent cross-view relations form a single hypergraph cover that is then triangulated into 3D poses.">
</p>

<p align="center">
  <sub><em>From pairwise to higher-order: COMPOSE filters <b>hyperedges</b> rather than pairwise edges (consistent relations in green), resolving cross-view association as a single hypergraph cover before triangulating 3D poses.</em></sub>
</p>

---

**COMPOSE** estimates 3D human poses from 2D detections and calibrated cameras without training or 3D supervision. It groups detections across views by solving a weighted exact-cover problem over a hypergraph of person hypotheses. Integer linear programming solves the cover exactly. Loopy belief propagation gives an approximate solution. COMPOSE then triangulates the matched detections into 3D skeletons.

## Installation

> [!IMPORTANT]
> Tested with **Python 3.11** + **CUDA 12.8** + **PyTorch 2.7**. **Git LFS** is required for the bundled 2D detections, and the Panoptic data scripts need **`ffmpeg`** and **`wget`** (or `curl`) on your `PATH`.

```bash
# Package manager: uv (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/wngTn/COMPOSE && cd COMPOSE
git lfs install && git lfs pull   # pulls the bundled 2D detections
uv sync                           # creates the env and installs the `compose` package
```

## Quickstart

Download and extract the Panoptic test sequences using the [data instructions](#data). The repository includes their 2D detections.

```bash
# Estimate 3D poses on the Panoptic test split
uv run python tools/generate.py --config experiments/panoptic.yaml --split test

# Evaluate using the run directory printed by generate.py
uv run python tools/evaluate.py --run-dir "./output/panoptic/<run_dir>"

# Visualize the most recent Panoptic run
uv run python tools/visualize.py --dataset panoptic
```

`--config` selects a dataset experiment from `experiments/`. Choose `ilp` (exact), `bp` (belief propagation), or `greedy` (baseline) with `--matching-solver`. A CUDA GPU is recommended for triangulation and the BP solver.

> [!TIP]
> For example, run belief propagation and save a video with a matching penalty of 3.0 and a geometric threshold of 1024 px².
> ```bash
> uv run python tools/generate.py --config experiments/panoptic.yaml --split test --matching-solver bp --save-video --lam 3.0 --pixel-threshold 1024
> ```

## Data

Test-split 2D detections for **CMU Panoptic**, **Shelf**, **Campus**, and **EgoHumans** are bundled with Git LFS. Each dataset also needs its camera calibration, images for previews, and 3D annotations for evaluation. The Panoptic scripts download the four test sequences and five `CMU0` cameras.

```bash
bash scripts/data/panoptic/0_get_data.sh   # download CMU Panoptic (test sequences, 5 cameras)
bash scripts/data/panoptic/1_extract.sh    # extract HD frames (needs ffmpeg)
EXTRACT=1 uv run bash scripts/data/ego_humans/0_get_data.sh
```

> [!NOTE]
> COMPOSE consumes per-frame, per-camera **2D detections** (keypoints + bounding boxes, stored as a pickle) alongside each dataset's images and camera calibration. To use another dataset or your own data, place a detections pickle under `data/` and point the split's `detections_path` in `experiments/<dataset>.yaml` at it.

<details>
<summary><b>Expected directory layout</b></summary>

```text
data/
├── detections/                      # test detections bundled via Git LFS
│   ├── campus_test.pkl
│   ├── ego_humans_test.pkl
│   ├── panoptic_test.pkl
│   └── shelf_test.pkl
├── ego_humans/
│   ├── benchmark/                   # official benchmark files
│   ├── <activity>/<recording>/
│   │   ├── colmap/workplace/        # calibration and Aria-to-COLMAP transform
│   │   ├── exo/<camera>/images/
│   │   └── processed_data/fit_poses3d/
│   ├── detections/
│   │   ├── stage_0_test.pkl         # checkpoint for regenerating detections
│   │   └── previews/                # optional stage_0/ and stage_1/ images
│   └── downloads/                   # archives, manifest and resume state
└── panoptic/
    └── <sequence>/
        ├── hdImgs/                  # 00_03/ 00_06/ 00_12/ 00_13/ 00_23/
        ├── hdPose3d_stage1_coco19/  # 3D ground truth
        └── calibration_<sequence>.json
```

</details>

<details>
<summary><b>Using your own 2D detections</b></summary>

A detections pickle is `db[sequence][frame]["2D"][camera] -> dict`, where `camera` is
a `"<panel>_<node>"` string for Panoptic (e.g. `"00_03"`), an exocentric camera name for EgoHumans
(e.g. `"cam12"`), or an integer for Shelf and Campus.
Each per-camera dict holds:

- `keypoints_xys`: `(M, J, 3)` float — `M` detections, `J` joints, `[x, y, confidence]`
- `bbox_xywhs`: `(M, 5)` float — `[x, y, w, h, score]`
- *(optional)* `<name>_features`: `(M, D)` float — per-detection embeddings for a `photometric` cue (e.g. `reid_features`, `dinov2_features`)

`J` and the joint order follow the dataset's convention (`compose/skeleton.py`). Point the
split's `detections_path` at your pickle. The `scripts/data/<dataset>/` stage scripts produce
these from raw images (detect → filter → optionally extract features).

</details>

Check the Panoptic camera calibration with `uv run python tools/verify.py --dataset panoptic`.

## Configuration

Each dataset has **one YAML** in `experiments/` with shared base parameters and a `splits:` section.

```yaml
cues:
  - kind: geometric
    name: reprojection
    score_type: reprojection   # reprojection | epipolar | sampson | trifocal
    pixel_threshold: 1024.0    # px²; -1 disables geometric pre-filtering
```

Precedence is **defaults < YAML base < YAML split < CLI flags**, all merged by `PipelineConfig.from_yaml`. New cues are added by registering a class in `compose.cues.CUE_REGISTRY`.

<details>
<summary><b>Pipeline &amp; key CLI flags</b></summary>

Each frame is processed by `compose.pipeline.process_frame`:

1. **Hypergraph construction**: grow a $V$-partite hypergraph of person hypotheses hierarchically over the valid 2D detections (level-by-level pruning, no $O(N^V)$ enumeration).
2. **Cue scoring**: rank every surviving hyperedge with a configurable cue chain (geometric, with optional photometric refinement).
3. **Correspondence matching**: select a cover via ILP (exact), Belief Propagation (approximate), or a greedy baseline.
4. **Triangulation**: algebraic SVD triangulation, Hungarian re-matching of leftover detections, and a final re-triangulation with per-joint worst-view dropout.

| flag | meaning |
|---|---|
| `--config` | dataset YAML (required) |
| `--split` | dataset split (only `test` is shipped) |
| `--matching-solver` | `ilp` · `bp` · `greedy` |
| `--cameras` | camera preset (e.g. `CMU0`, `Shelf5`) |
| `--lam` | matching penalty per chosen hyperedge |
| `--pixel-threshold` | geometric pre-filter (px²) |
| `--save-video` / `--no-save-video` | toggle MP4 output |
| `--set KEY=VALUE ...` | override any top-level config field |

</details>

<details>
<summary><b>Python API</b></summary>

Load the Panoptic test split and configure its scoring cues.

```python
from compose import PipelineConfig, build_cues, load_dataset

config = PipelineConfig.from_yaml("experiments/panoptic.yaml", split="test")
dataset = load_dataset(config)
cues = build_cues(config.cues, num_views=config.V, device="cuda")
```

</details>

## Citation

```bibtex
@inproceedings{wang2026compose,
  title     = {{COMPOSE}: Hypergraph Cover Optimization for Multi-view {3D} Human Pose Estimation},
  author    = {Tony Danjun Wang and Tolga Birdal and Nassir Navab and Lennart Bastian},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=e20UHiy3l3}
}
```

## License

Released under the [MIT License](LICENSE).
