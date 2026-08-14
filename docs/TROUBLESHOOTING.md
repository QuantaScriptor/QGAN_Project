# Troubleshooting

## PyTorch Downloads CUDA Packages

Symptom:

- install downloads large `nvidia-*` wheels
- disk usage grows by several gigabytes
- install fails with `No space left on device`

Use CPU PyTorch resolution:

```bash
uv pip install --torch-backend cpu -e ".[dev]"
```

## Python Version Is Unsupported

Symptom:

- dependency resolution fails
- PyTorch or PennyLane cannot be installed

Use Python 3.10, 3.11, or 3.12:

```bash
uv venv --python 3.12 .venv
```

The project does not currently target Python 3.13+.

## `.venv/bin/python: No module named pip`

Some `uv` virtual environments do not include `pip`. Use `uv pip`:

```bash
uv pip install --python .venv/bin/python --torch-backend cpu -e ".[dev]"
```

The deployment script uses `uv pip` automatically when `uv` is available.

## Training Is Slow

PennyLane QNodes run once per sample in the current baseline. Keep smoke runs small:

```bash
.venv/bin/python -m qgan.train --epochs 1 --batch-size 4 --steps-per-epoch 1 --dataset-size 8 --n-layers 1
```

Use larger runs only after the smoke command and test suite pass.

## Shape Errors

The public tensor contracts are strict:

- latent samples: `(batch_size, latent_dim)`
- generated samples: `(batch_size, n_qubits)`
- real samples: `(batch_size, n_qubits)`
- discriminator scores: `(batch_size, 1)`

If a model raises `ValueError`, check the second dimension of the input tensor against the model configuration.

## Chemistry Helpers

The molecule helper is an extension utility, not part of the verified training path:

```python
from qgan.utils import Molecule

molecule = Molecule("H2O")
```

Supported demo geometries are `H2O` and `CH4`.
