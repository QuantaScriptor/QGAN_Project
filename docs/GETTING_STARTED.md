# Getting Started

This guide starts from a fresh clone and gets to a verified one-epoch training run.

## Requirements

- Python 3.10, 3.11, or 3.12
- `uv` recommended for dependency installation
- CPU execution is the default supported local path

Python 3.13+ is not part of the current support contract because PyTorch and PennyLane compatibility can lag newer Python releases.

## Install With uv

```bash
git clone https://github.com/QuantaScriptor/QGAN_Project.git
cd QGAN_Project
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu -e ".[dev]"
```

The `--torch-backend cpu` flag matters. Without it, PyTorch resolution may download CUDA packages that are unnecessary for the baseline and can consume several gigabytes of disk space.

## Train

```bash
.venv/bin/python -m qgan.train --epochs 1 --batch-size 8 --steps-per-epoch 2
```

Expected behavior:

- The command exits with status code `0`.
- It prints the training configuration.
- It prints generator loss, discriminator loss, and `mean_std_distance` for each epoch.

## Use the Console Script

After installation, the package exposes `qgan-train`:

```bash
.venv/bin/qgan-train --epochs 1 --batch-size 8 --steps-per-epoch 2
```

## Run Tests

```bash
.venv/bin/pytest
```

The current baseline test suite covers synthetic data generation, distribution metrics, model shape contracts, gradient flow, training, and CLI smoke behavior.

## Deployment Script

The deployment helper installs the package and forwards arguments to the trainer:

```bash
bash deployment/deploy.sh --epochs 1 --batch-size 4 --steps-per-epoch 1 --dataset-size 8 --n-layers 1
```

If `.venv/bin/python` exists, the script uses it. Otherwise it falls back to `python3`. Set `PYTHON=/path/to/python` to override that choice.
