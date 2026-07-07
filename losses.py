"""Losses for P1-B (Knowledge Distillation)."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class KDLoss(nn.Module):
    """KD loss = alpha * CE(student, y; label_smoothing, class_weight)
              + (1 - alpha) * KL(student/T || teacher/T) * T^2

    Notes
    -----
    * `alpha` is the weight on the *hard-label* CE branch (matches the
      P1-B design doc: alpha=0.5, T=4 by default).
    * `class_weight` is an optional [num_classes] tensor applied only to
      the CE branch — used to upweight `inclusion` and `pitted_surface`
      per the P1-A weakness diagnosis.
    * KL term uses the standard `T**2` scaling so the distillation
      gradient magnitude does not vanish as T grows.
    * No support for soft targets (MixUp) on the CE branch — KD is run
      with hard labels for stability. Disable mixup in the KD config.
    """

    def __init__(self,
                 alpha: float = 0.5,
                 T: float = 4.0,
                 label_smoothing: float = 0.0,
                 class_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.alpha = float(alpha)
        self.T = float(T)
        self.ce = nn.CrossEntropyLoss(
            weight=class_weight,
            label_smoothing=float(label_smoothing),
        )

    def forward(self,
                student_logits: torch.Tensor,
                teacher_logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(student_logits, targets)
        T = self.T
        kd_loss = F.kl_div(
            F.log_softmax(student_logits / T, dim=1),
            F.softmax(teacher_logits / T, dim=1),
            reduction="batchmean",
        ) * (T * T)
        return self.alpha * ce_loss + (1.0 - self.alpha) * kd_loss
