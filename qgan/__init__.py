"""QGAN Project public package API."""

from importlib import import_module

from qgan.data import make_dataloader, make_target_distribution
from qgan.metrics import mean_std_distance
from qgan.models import (
    DiscriminatorQuantumCircuit,
    GeneratorQuantumCircuit,
    QuantumDiscriminator,
    QuantumGenerator,
)

__all__ = [
    "DiscriminatorQuantumCircuit",
    "EpochMetrics",
    "GeneratorQuantumCircuit",
    "QuantumDiscriminator",
    "QuantumGenerator",
    "TrainingConfig",
    "make_dataloader",
    "make_target_distribution",
    "mean_std_distance",
    "train",
]


def __getattr__(name: str):
    if name in {"EpochMetrics", "TrainingConfig", "train"}:
        train_module = import_module("qgan.train")
        return getattr(train_module, name)
    raise AttributeError(f"module 'qgan' has no attribute {name!r}")
