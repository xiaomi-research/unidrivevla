"""Minimal copy-paste Policy adapter template for plugging any new driving model into UniDriveVLA.

Required contract (see `drivevla.adapters`):
  - `trajectory_sampling`: object with `num_poses` and `interval_length` (e.g. 0.5 s)
  - `forward(features, targets=None, tokens=None)`:
      * train: object with `.loss` (and optional scalar `loss_*` attributes)
      * eval: `{"pred_traj": Tensor[B, num_poses, 3]}` in ego frame `(x_fwd, y_left, yaw)`
  - `compute_loss(features, targets, predictions)` -> scalar validation loss Tensor
  - `get_optimizers(total_steps=0, steps_per_epoch=0)` -> Optimizer or `{"optimizer": ..., "lr_scheduler": ...}`
Optional hooks: `worker_transform(image_augment=None, train=False)`, `initialize(strict=True)`,
`training_runtime_state_dict()` / `load_training_runtime_state_dict()`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
from torch import nn


class EgoMLPPolicy(nn.Module):
    """Lightweight ego-history + dynamics MLP planner illustrating the minimal adapter boundary."""

    def __init__(
        self,
        num_poses: int = 8,
        interval_length: float = 0.5,
        history_poses: int = 4,
        hidden_dim: int = 256,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        checkpoint_path: Optional[str] = None,
        **_unused_cfg,
    ):
        super().__init__()
        self.trajectory_sampling = SimpleNamespace(num_poses=int(num_poses), interval_length=float(interval_length))
        self.num_poses = int(num_poses)
        self.history_poses = int(history_poses)
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.checkpoint_path = checkpoint_path
        # Input: flattened history (history_poses * 3) + [vel_x, vel_y, acc_x, acc_y]
        in_dim = self.history_poses * 3 + 4
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_poses * 3),
        )

    def initialize(self, strict: bool = True) -> None:
        if not self.checkpoint_path:
            return
        from drivevla.distributed.checkpoint import canonical, load_model_checkpoint

        state, _ = load_model_checkpoint(self.checkpoint_path)
        cleaned = {}
        for k, v in state.items():
            name = canonical(k)
            if name.startswith("agent."):
                name = name[len("agent."):]
            cleaned[name] = v
        self.load_state_dict(cleaned, strict=strict)

    def worker_transform(self, image_augment=None, train: bool = False):
        def _transform(features: dict, targets: dict):
            hist = np.asarray(features.get("history_trajectory", np.zeros((self.history_poses, 3))), dtype=np.float32)
            hist = np.nan_to_num(hist[-self.history_poses:], nan=0.0, posinf=0.0, neginf=0.0)
            if len(hist) < self.history_poses:
                hist = np.vstack([np.zeros((self.history_poses - len(hist), 3), dtype=np.float32), hist])
            vel = np.asarray(features.get("ego_velocity", np.zeros(2)), dtype=np.float32).reshape(-1)
            acc = np.asarray(features.get("ego_acceleration", np.zeros(2)), dtype=np.float32).reshape(-1)
            vel2 = np.pad(vel, (0, max(0, 2 - len(vel))))[:2]
            acc2 = np.pad(acc, (0, max(0, 2 - len(acc))))[:2]
            kin = np.nan_to_num(np.concatenate([vel2, acc2]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            out_f = {
                "history_trajectory": torch.from_numpy(hist.copy()),
                "ego_kinematics": torch.from_numpy(kin),
            }
            out_t = {}
            if targets and "trajectory" in targets:
                traj = np.asarray(targets["trajectory"], dtype=np.float32)
                if traj.ndim == 2 and traj.shape[1] == 2:
                    traj = np.concatenate([traj, np.zeros((len(traj), 1), dtype=np.float32)], axis=1)
                traj = traj[:self.num_poses, :3]
                if len(traj) < self.num_poses:
                    pad_row = traj[-1:] if len(traj) > 0 else np.zeros((1, 3), dtype=np.float32)
                    traj = np.vstack([traj, np.repeat(pad_row, self.num_poses - len(traj), axis=0)])
                out_t["trajectory"] = torch.as_tensor(np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0))
            return out_f, out_t

        return _transform

    def forward(self, features: dict, targets: Optional[dict] = None, tokens=None):
        inputs = torch.cat([features["history_trajectory"].flatten(1), features["ego_kinematics"]], dim=1)
        compute_dtype = self.mlp[0].weight.dtype
        poses = self.mlp(inputs.to(compute_dtype)).float().view(-1, self.num_poses, 3)
        if self.training:
            target = targets["trajectory"][:, :self.num_poses].float()
            loss = nn.functional.l1_loss(poses, target)
            return SimpleNamespace(loss=loss, loss_l1=loss.detach())
        return {"pred_traj": poses}

    def compute_loss(self, features: dict, targets: dict, predictions: dict) -> torch.Tensor:
        target = targets["trajectory"][:, :self.num_poses].float()
        return nn.functional.l1_loss(predictions["pred_traj"].float(), target)

    def get_optimizers(self, total_steps: int = 0, steps_per_epoch: int = 0):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
