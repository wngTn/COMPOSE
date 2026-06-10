"""Skeleton post-processing utilities."""

from typing import Tuple

import torch
import torch.nn as nn

from compose.skeleton import (
    FILTER_DEFAULTS,
    RECTIFY_Z_THRESHOLD,
    STD_EPS,
    build_gate_links,
    build_rectifier_tree,
)


class AnatomicalFilter(nn.Module):
    """Bone-length plausibility gate (``forward``) and limb-length rectifier (``rectify``)."""

    def __init__(
        self,
        skeleton_type: str = "panoptic",
        convention_2d: str = "coco",
        convert=lambda x: x,
    ):
        super().__init__()
        self.skeleton_type = skeleton_type
        self.convert = convert
        self.std_eps = STD_EPS

        # Bone-length plausibility gate.
        d = FILTER_DEFAULTS.get(skeleton_type, FILTER_DEFAULTS["panoptic"])
        self.k = int(d["k"])
        self.sigma_threshold = float(d["sigma_threshold"])
        self.min_checkable_limbs = int(d["min_checkable_limbs"])
        self.min_conf = float(d["min_conf"])

        idx_a, idx_b, means, stds = build_gate_links(skeleton_type)
        self.register_buffer("idx_a", torch.tensor(idx_a, dtype=torch.long))
        self.register_buffer("idx_b", torch.tensor(idx_b, dtype=torch.long))
        self.register_buffer("means", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("stds", torch.tensor(stds, dtype=torch.float32))

        # Kinematic-tree limb-length rectifier.
        self.rectify_z_threshold = RECTIFY_Z_THRESHOLD
        parents, children, rect_means, rect_stds, self._level_slices = build_rectifier_tree(
            convention_2d, skeleton_type
        )
        self.register_buffer("parents", torch.tensor(parents, dtype=torch.long))
        self.register_buffer("_children", torch.tensor(children, dtype=torch.long))
        self.register_buffer("rect_means", torch.tensor(rect_means, dtype=torch.float32))
        self.register_buffer("rect_stds", torch.tensor(rect_stds, dtype=torch.float32))

    @torch.no_grad()
    def forward(
        self,
        poses_xyz: torch.Tensor,  # (B, J, 3)
        confidences: torch.Tensor,  # (B, J) or (B, J, 1)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-pose validity mask from a top-K worst-limb bone-length z-score."""
        if self.sigma_threshold < 0:
            # Gate bypassed.
            B = poses_xyz.size(0)
            valid_mask = torch.ones(B, dtype=torch.bool, device=poses_xyz.device)
            z_scores = torch.zeros(B, self.idx_a.size(0), device=poses_xyz.device)
            return valid_mask, z_scores

        if confidences.dim() == 3:
            confidences = confidences.squeeze(-1)

        poses = self.convert(poses_xyz)

        # Per-limb length and its deviation from the prior, in standard deviations.
        lengths = (poses[:, self.idx_b] - poses[:, self.idx_a]).norm(dim=-1)
        z_scores = (lengths - self.means).abs() / self.stds.clamp_min(self.std_eps)

        # Only score limbs whose endpoints are both confident enough.
        conf_a = confidences[:, self.idx_a]
        conf_b = confidences[:, self.idx_b]
        checkable = (conf_a > self.min_conf) & (conf_b > self.min_conf)
        masked_z = z_scores.masked_fill(~checkable, float("-inf"))

        # Aggregate over the K worst limbs to decide if the pose is plausible.
        topk_vals, _ = masked_z.topk(k=min(self.k, masked_z.size(-1)), dim=-1)
        finite = torch.isfinite(topk_vals)
        n_finite = finite.sum(dim=-1)
        score = topk_vals.masked_fill(~finite, 0.0).sum(dim=-1) / n_finite.clamp_min(1)
        score = torch.where(n_finite > 0, score, torch.zeros_like(score))

        n_checkable = checkable.sum(dim=-1)
        valid_mask = (n_checkable >= self.min_checkable_limbs) & (score <= self.sigma_threshold)
        return valid_mask, z_scores

    @torch.no_grad()
    def rectify(self, poses_xyz: torch.Tensor) -> torch.Tensor:
        """Clamp each limb of ``poses_xyz`` (B, J, 3) to its prior, one BFS level at a time."""
        poses_in = poses_xyz
        poses_out = poses_in.clone()

        for start, end in self._level_slices:
            p_l = self.parents[start:end]
            c_l = self._children[start:end]
            m_l = self.rect_means[start:end]
            s_l = self.rect_stds[start:end]

            # Keep the estimated limb direction; clamp only its length.
            raw_vec = poses_in[:, c_l] - poses_in[:, p_l]  # (B, K, 3)
            raw_len = raw_vec.norm(dim=-1, keepdim=True)  # (B, K, 1)
            unit = raw_vec / raw_len.clamp_min(1e-6)

            min_len = (m_l - self.rectify_z_threshold * s_l).view(1, -1, 1)
            max_len = (m_l + self.rectify_z_threshold * s_l).view(1, -1, 1)
            target_len = raw_len.clamp(min=min_len, max=max_len)

            # Anchor the child to its already-rectified parent.
            poses_out[:, c_l] = poses_out[:, p_l] + unit * target_len

        return poses_out
