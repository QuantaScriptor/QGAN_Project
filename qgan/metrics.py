"""Small distribution metrics used by the training baseline."""

from __future__ import annotations

import torch


def mean_std_distance(real_samples: torch.Tensor, generated_samples: torch.Tensor) -> torch.Tensor:
    """Return an interpretable distance between first and second moments."""

    if real_samples.shape != generated_samples.shape:
        raise ValueError("real_samples and generated_samples must have the same shape")
    mean_distance = torch.mean(torch.abs(real_samples.mean(dim=0) - generated_samples.mean(dim=0)))
    std_distance = torch.mean(torch.abs(real_samples.std(dim=0) - generated_samples.std(dim=0)))
    return mean_distance + std_distance
