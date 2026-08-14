"""Synthetic datasets for the QGAN baseline."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset


def make_target_distribution(
    num_samples: int,
    n_qubits: int,
    seed: int = 7,
    std: float = 0.08,
) -> torch.Tensor:
    """Create a deterministic two-mode target distribution in [-1, 1]."""

    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    if n_qubits < 1:
        raise ValueError("n_qubits must be at least 1")
    if std <= 0:
        raise ValueError("std must be positive")

    rng = torch.Generator().manual_seed(seed)
    if n_qubits == 1:
        positive = torch.tensor([0.65])
    else:
        positive = torch.linspace(-0.65, 0.65, steps=n_qubits)
    patterns = torch.stack([positive, -positive])
    assignments = torch.randint(0, 2, (num_samples,), generator=rng)
    noise = torch.randn(num_samples, n_qubits, generator=rng) * std
    samples = patterns[assignments] + noise
    return torch.clamp(samples, min=-1.0, max=1.0).float()


def make_dataloader(
    samples: torch.Tensor,
    batch_size: int,
    seed: int = 7,
    shuffle: bool = True,
) -> DataLoader:
    if samples.ndim != 2:
        raise ValueError("samples must be a 2D tensor")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    rng = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(samples.float())
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        generator=rng,
    )
