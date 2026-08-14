# Contracts

## Command-Line Contract

The default training command must run without external data:

```bash
python -m qgan.train --epochs 1 --batch-size 8 --steps-per-epoch 2
```

Expected behavior:

- exits with status code `0`
- prints epoch-level generator and discriminator losses
- does not require API keys, cloud services, or network access

## Python API Contract

```python
from qgan.models import QuantumGenerator, QuantumDiscriminator
from qgan.data import make_target_distribution, make_dataloader
from qgan.train import TrainingConfig, train
```

Expected behavior:

- models are callable PyTorch modules
- model parameters are discoverable through `.parameters()`
- training returns structured history instead of only printing output
- synthetic data helpers return `torch.Tensor` values with stable shapes

## Tensor Shape Contract

- Latent samples: `(batch_size, latent_dim)`
- Generated samples: `(batch_size, n_qubits)`
- Real samples: `(batch_size, n_qubits)`
- Discriminator scores: `(batch_size, 1)`

## Reproducibility Contract

For the same seed and config, synthetic data generation and initial model weights should be deterministic on the same platform.

## Documentation Contract

README commands must be runnable from a fresh clone after installing project dependencies. Claims about quantum advantage, chemistry, finance, or production readiness must be framed as future work unless verified by tests or examples in the repository.

Documentation surfaces must remain consistent:

- root `README.md`: quick overview and common commands
- `docs/README.md`: documentation navigation
- `docs/API_REFERENCE.md`: public API and CLI contracts
- `docs/DEVELOPMENT.md`: maintainer workflow
- `docs/EXPERIMENTS.md`: experiment guidance
- `docs/TROUBLESHOOTING.md`: known setup and runtime issues
- `CHANGELOG.md`: user-visible changes
