# Architecture

## Overview

QGAN Project is a compact Python package for adversarial training with PennyLane quantum circuits and PyTorch optimizers. The first milestone is a deterministic research baseline, not a full product platform.

## Components

- `qgan.models`: Trainable PyTorch modules that wrap PennyLane QNodes.
- `qgan.data`: Synthetic data generation and dataloader helpers.
- `qgan.metrics`: Lightweight distribution-quality metrics used during tests and training.
- `qgan.train`: CLI entry point and orchestration for training.
- `qgan.utils`: Utility functions and optional quantum chemistry helpers.

## Runtime Flow

1. Parse training configuration from CLI arguments.
2. Seed Python, NumPy, and PyTorch for reproducibility.
3. Create a synthetic target distribution.
4. Instantiate quantum generator and discriminator modules.
5. Alternate discriminator and generator updates.
6. Emit epoch-level losses and distribution metrics.

## Design Constraints

- Keep the first baseline CPU-friendly and small enough for CI.
- Avoid external datasets in the default path.
- Avoid network calls, cloud credentials, or real quantum hardware requirements.
- Keep PennyLane optional extension points clear but do not hide fallback behavior.

## Implementation Strategy

The generator and discriminator are `torch.nn.Module` classes. Each owns trainable `torch.nn.Parameter` tensors that are consumed by PennyLane QNodes. The default circuits run on `default.qubit` and return expectation values that can participate in PyTorch autograd.

## Documentation Strategy

The repository root README is the quick-start surface. The `docs/` directory is the durable project knowledge base:

- `docs/README.md`: documentation index
- `docs/API_REFERENCE.md`: public API and CLI reference
- `docs/DEVELOPMENT.md`: contributor workflow and verification commands
- `docs/EXPERIMENTS.md`: experiment guidance and metric interpretation
- `docs/TROUBLESHOOTING.md`: common setup and runtime issues
- `docs/adr/`: architecture decision records

## Future Architecture Extensions

- Pluggable target distributions.
- Config files for repeatable experiments.
- Artifact output for loss curves and generated samples.
- Optional quantum hardware backends.
- Benchmark harness against classical GAN baselines.
