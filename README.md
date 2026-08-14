# QGAN Project

QGAN Project is a compact research baseline for hybrid quantum-classical generative adversarial training with PennyLane and PyTorch.

The current implementation trains a quantum generator and quantum discriminator on a deterministic synthetic target distribution. It is designed to be runnable from a fresh clone, small enough for CI, and honest about what has been verified.

## Status

Operational v0.1 baseline:

- trainable `torch.nn.Module` generator and discriminator wrappers around PennyLane QNodes
- deterministic synthetic target distribution
- command-line training entry point
- importable Python APIs
- unit tests for data, metrics, models, gradient flow, and CLI smoke behavior
- CPU-friendly local development path

Not yet claimed:

- quantum advantage
- real quantum hardware execution
- chemistry, finance, or cryptography benchmarks
- production deployment readiness

## Quick Start

Use Python 3.10 through 3.12. The project was verified locally with Python 3.12.

```bash
git clone https://github.com/QuantaScriptor/QGAN_Project.git
cd QGAN_Project
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu -e ".[dev]"
```

If you do not use `uv`, create a virtual environment with Python 3.12 and install CPU PyTorch from the PyTorch CPU wheel index before installing the package.

## Train

Run the verified smoke training command:

```bash
.venv/bin/python -m qgan.train --epochs 1 --batch-size 8 --steps-per-epoch 2
```

Example output:

```text
Training QGAN baseline with config: {'n_qubits': 2, 'latent_dim': 2, 'n_layers': 2, 'epochs': 1, 'batch_size': 8, 'steps_per_epoch': 2, 'dataset_size': 128, 'learning_rate': 0.02, 'seed': 7}
Epoch 1: generator_loss=0.985174 discriminator_loss=1.524920 mean_std_distance=1.293514
```

The console script is also available after installation:

```bash
.venv/bin/qgan-train --epochs 1 --batch-size 8 --steps-per-epoch 2
```

## Test

```bash
.venv/bin/pytest
```

Current verified result:

```text
9 passed
```

## Python API

```python
from qgan.data import make_dataloader, make_target_distribution
from qgan.models import QuantumDiscriminator, QuantumGenerator
from qgan.train import TrainingConfig, train

config = TrainingConfig(epochs=1, batch_size=8, steps_per_epoch=2)
history = train(config)
```

Tensor shape contract:

- latent samples: `(batch_size, latent_dim)`
- generated samples: `(batch_size, n_qubits)`
- real samples: `(batch_size, n_qubits)`
- discriminator scores: `(batch_size, 1)`

## Project Layout

```text
qgan/
  data.py       synthetic target distributions and dataloaders
  metrics.py    distribution metrics for training feedback
  models.py     trainable PennyLane/PyTorch generator and discriminator
  train.py      training loop and CLI
  utils.py      optional chemistry helper utilities
docs/
  README.md
  GETTING_STARTED.md
  API_REFERENCE.md
  DEVELOPMENT.md
  EXPERIMENTS.md
  TROUBLESHOOTING.md
  PRD.md
  ARCHITECTURE.md
  CONTRACTS.md
  RISK_REGISTER.md
  DEFINITION_OF_DONE.md
  adr/
tests/
  test_data.py
  test_metrics.py
  test_models.py
  test_train.py
```

## Documentation

- [Documentation index](docs/README.md)
- [Getting started](docs/GETTING_STARTED.md)
- [API reference](docs/API_REFERENCE.md)
- [Development guide](docs/DEVELOPMENT.md)
- [Experiment guide](docs/EXPERIMENTS.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Product requirements](docs/PRD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Contracts](docs/CONTRACTS.md)
- [Risk register](docs/RISK_REGISTER.md)
- [Definition of done](docs/DEFINITION_OF_DONE.md)
- [Changelog](CHANGELOG.md)

## Roadmap

1. Add configurable target distributions and experiment output artifacts.
2. Add classical GAN baseline comparisons.
3. Add plotting for generated versus real sample distributions.
4. Add optional quantum hardware backend configuration.
5. Add domain-specific experiments only after the baseline is benchmarked.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
