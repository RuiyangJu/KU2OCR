"""Partial-vocabulary adapters for the bundled torchdistill loss modules.

The loss formulas live in classification/torchdistill, not in this adapter.
Only covered GT rows and teacher-ordered student columns enter distillation.
"""
import math
import sys
from pathlib import Path

import torch
from torch import nn

# Prefer this project's checked-out torchdistill (including its SKD implementation).
sys.path.insert(0, str(Path(__file__).absolute().parent / "torchdistill"))
from torchdistill.losses.mid_level import KDLoss, DISTLoss, SKDInstanceLoss, SKDDirectionLoss

METHODS = ("kd", "dist", "skd")
COMPONENTS = ("kl", "dist", "skd_instance", "skd_direction")
IO_KWARGS = dict(student_module_path=".", student_module_io="output",
                 teacher_module_path=".", teacher_module_io="output")


class MaskedDistillationLoss(nn.Module):
    def __init__(self, num_classes, shared_indices, temperature=4.0, method="kd",
                 dist_beta=1.0, dist_gamma=1.0, skd_mode="code", skd_tikhonov=0.1,
                 skd_instance_weight=1.0, skd_direction_weight=1.0):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown distillation method: {method}")
        for name, value in (("temperature", temperature), ("skd_tikhonov", skd_tikhonov)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for value in (dist_beta, dist_gamma, skd_instance_weight, skd_direction_weight):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Loss weights must be finite and nonnegative")
        indices = torch.as_tensor(shared_indices, dtype=torch.long).clone()
        if (indices.ndim != 1 or len(indices) < 2 or indices.min() < 0
                or indices.max() >= num_classes or indices.unique().numel() != len(indices)):
            raise ValueError("Shared indices must contain at least two unique valid student class IDs")
        self.num_classes, self.temperature, self.method = num_classes, temperature, method
        self.skd_instance_weight, self.skd_direction_weight = skd_instance_weight, skd_direction_weight
        self.register_buffer("shared_indices", indices)
        lookup = torch.zeros(num_classes, dtype=torch.bool)
        lookup[indices] = True
        self.register_buffer("shared_lookup", lookup)
        if method == "kd":
            # alpha=0 selects only KL; full-vocabulary CE and T² are applied outside KDLoss.
            self.criterion = KDLoss(**IO_KWARGS, temperature=temperature, alpha=0, beta=1,
                                    reduction="batchmean")
        elif method == "dist":
            self.criterion = DISTLoss(**IO_KWARGS, tau=temperature, beta=dist_beta, gamma=dist_gamma)
        else:
            self.instance = SKDInstanceLoss(**IO_KWARGS, temperature=temperature, mode=skd_mode)
            self.direction = SKDDirectionLoss(**IO_KWARGS, tikhonov=skd_tikhonov, mode=skd_mode)

    def compute_loss(self, student_logits, teacher_logits, targets):
        if student_logits.ndim != 2 or student_logits.shape != (len(targets), self.num_classes):
            raise ValueError("Student logits do not match targets/student vocabulary")
        shared = student_logits[self.shared_lookup[targets]].index_select(1, self.shared_indices)
        if teacher_logits.shape != shared.shape:
            raise ValueError("Teacher logits must contain covered rows in batch order")
        zero = student_logits.float().sum() * 0.0
        components = {name: zero for name in COMPONENTS}
        if not len(shared):
            return zero, components
        # Relations/covariance must use FP32 even when the student uses AMP.
        with torch.autocast(device_type=student_logits.device.type, enabled=False):
            student = {".": {"output": shared.float()}}
            teacher = {".": {"output": teacher_logits.detach().float()}}
            if self.method == "kd":
                loss = self.criterion(student, teacher) * self.temperature**2
                components["kl"] = loss
            elif self.method == "dist":
                if len(shared) == 1:
                    # No intra-class relation can be estimated from a single sample.
                    y_s = (student["."]["output"] / self.temperature).softmax(1)
                    y_t = (teacher["."]["output"] / self.temperature).softmax(1)
                    loss = self.criterion.beta * self.temperature**2 * self.criterion.inter_class_relation(y_s, y_t)
                else:
                    loss = self.criterion(student, teacher)
                components["dist"] = loss
            else:
                instance = self.instance(student, teacher)
                # torch.cov uses B-1; a batch with one covered sample has no covariance.
                direction = self.direction(student, teacher) if len(shared) >= 2 else zero
                components["skd_instance"], components["skd_direction"] = instance, direction
                loss = self.skd_instance_weight * instance + self.skd_direction_weight * direction
        return loss, components

    def forward(self, student_logits, teacher_logits, targets):
        return self.compute_loss(student_logits, teacher_logits, targets)[0]


class MaskedKDLoss(MaskedDistillationLoss):
    """Compatibility name used by existing packed-data checks."""
    def __init__(self, num_classes, shared_indices, temperature=4.0):
        super().__init__(num_classes, shared_indices, temperature, method="kd")
