"""Training loop and command-line entry point for QGAN Project."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from qgan.data import make_dataloader, make_target_distribution
from qgan.metrics import mean_std_distance
from qgan.models import QuantumDiscriminator, QuantumGenerator


@dataclass(frozen=True)
class TrainingConfig:
    n_qubits: int = 2
    latent_dim: int = 2
    n_layers: int = 2
    epochs: int = 5
    batch_size: int = 16
    steps_per_epoch: int = 10
    dataset_size: int = 128
    learning_rate: float = 0.02
    seed: int = 7


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    generator_loss: float
    discriminator_loss: float
    mean_std_distance: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _next_batch(iterator, dataloader):
    try:
        return next(iterator)[0], iterator
    except StopIteration:
        iterator = iter(dataloader)
        return next(iterator)[0], iterator


def train(config: TrainingConfig) -> list[EpochMetrics]:
    if config.batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if config.steps_per_epoch < 1:
        raise ValueError("steps_per_epoch must be at least 1")
    if config.dataset_size < config.batch_size:
        raise ValueError("dataset_size must be greater than or equal to batch_size")

    set_seed(config.seed)

    real_samples = make_target_distribution(
        num_samples=config.dataset_size,
        n_qubits=config.n_qubits,
        seed=config.seed,
    )
    dataloader = make_dataloader(real_samples, config.batch_size, seed=config.seed)
    loader_iterator = iter(dataloader)

    generator = QuantumGenerator(
        n_qubits=config.n_qubits,
        latent_dim=config.latent_dim,
        n_layers=config.n_layers,
    )
    discriminator = QuantumDiscriminator(
        n_qubits=config.n_qubits,
        n_layers=config.n_layers,
    )

    criterion = nn.BCELoss()
    generator_optimizer = torch.optim.Adam(
        generator.parameters(), lr=config.learning_rate
    )
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(), lr=config.learning_rate
    )

    history: list[EpochMetrics] = []
    latent_rng = torch.Generator().manual_seed(config.seed + 1)

    for epoch in range(1, config.epochs + 1):
        last_generator_loss = torch.tensor(0.0)
        last_discriminator_loss = torch.tensor(0.0)
        last_generated = None
        last_real = None

        for _ in range(config.steps_per_epoch):
            real_batch, loader_iterator = _next_batch(loader_iterator, dataloader)
            latent = torch.randn(
                real_batch.shape[0],
                config.latent_dim,
                generator=latent_rng,
            )

            discriminator_optimizer.zero_grad()
            generated_batch = generator(latent).detach()
            real_scores = discriminator(real_batch)
            fake_scores = discriminator(generated_batch)
            real_labels = torch.ones_like(real_scores)
            fake_labels = torch.zeros_like(fake_scores)
            discriminator_loss = criterion(real_scores, real_labels) + criterion(
                fake_scores, fake_labels
            )
            discriminator_loss.backward()
            discriminator_optimizer.step()

            generator_optimizer.zero_grad()
            latent = torch.randn(
                real_batch.shape[0],
                config.latent_dim,
                generator=latent_rng,
            )
            generated_batch = generator(latent)
            generated_scores = discriminator(generated_batch)
            generator_loss = criterion(generated_scores, torch.ones_like(generated_scores))
            generator_loss.backward()
            generator_optimizer.step()

            last_generator_loss = generator_loss.detach()
            last_discriminator_loss = discriminator_loss.detach()
            last_generated = generated_batch.detach()
            last_real = real_batch.detach()

        assert last_generated is not None
        assert last_real is not None
        history.append(
            EpochMetrics(
                epoch=epoch,
                generator_loss=float(last_generator_loss.item()),
                discriminator_loss=float(last_discriminator_loss.item()),
                mean_std_distance=float(mean_std_distance(last_real, last_generated).item()),
            )
        )

    return history


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the QGAN baseline.")
    parser.add_argument("--n-qubits", type=int, default=TrainingConfig.n_qubits)
    parser.add_argument("--latent-dim", type=int, default=TrainingConfig.latent_dim)
    parser.add_argument("--n-layers", type=int, default=TrainingConfig.n_layers)
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument(
        "--steps-per-epoch", type=int, default=TrainingConfig.steps_per_epoch
    )
    parser.add_argument("--dataset-size", type=int, default=TrainingConfig.dataset_size)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        n_qubits=args.n_qubits,
        latent_dim=args.latent_dim,
        n_layers=args.n_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        steps_per_epoch=args.steps_per_epoch,
        dataset_size=args.dataset_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)

    print(f"Training QGAN baseline with config: {asdict(config)}")
    history = train(config)
    for metrics in history:
        print(
            "Epoch "
            f"{metrics.epoch}: "
            f"generator_loss={metrics.generator_loss:.6f} "
            f"discriminator_loss={metrics.discriminator_loss:.6f} "
            f"mean_std_distance={metrics.mean_std_distance:.6f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
