# API Reference

This page documents the public surface expected to remain stable during the v0.1 baseline.

## Package Exports

```python
from qgan import (
    QuantumGenerator,
    QuantumDiscriminator,
    TrainingConfig,
    train,
    make_target_distribution,
    make_dataloader,
    mean_std_distance,
)
```

Legacy aliases remain available:

```python
from qgan import GeneratorQuantumCircuit, DiscriminatorQuantumCircuit
```

## Models

### `QuantumGenerator`

```python
from qgan.models import QuantumGenerator

generator = QuantumGenerator(n_qubits=2, latent_dim=2, n_layers=2)
generated_samples = generator(latent_samples)
```

Input:

- `latent_samples`: `torch.Tensor` shaped `(batch_size, latent_dim)`

Output:

- `torch.Tensor` shaped `(batch_size, n_qubits)`

The generator is a `torch.nn.Module`. Its trainable parameters are returned by `.parameters()`.

### `QuantumDiscriminator`

```python
from qgan.models import QuantumDiscriminator

discriminator = QuantumDiscriminator(n_qubits=2, n_layers=2)
scores = discriminator(samples)
```

Input:

- `samples`: `torch.Tensor` shaped `(batch_size, n_qubits)`

Output:

- `torch.Tensor` shaped `(batch_size, 1)` with values in `[0, 1]`

The discriminator is a `torch.nn.Module`. Its trainable parameters are returned by `.parameters()`.

## Data

### `make_target_distribution`

```python
from qgan.data import make_target_distribution

samples = make_target_distribution(num_samples=128, n_qubits=2, seed=7)
```

Returns a deterministic two-mode synthetic distribution as a `torch.Tensor` shaped `(num_samples, n_qubits)`.

### `make_dataloader`

```python
from qgan.data import make_dataloader

dataloader = make_dataloader(samples, batch_size=16, seed=7)
```

Returns a PyTorch `DataLoader` that yields batches shaped `(batch_size, n_qubits)`.

## Metrics

### `mean_std_distance`

```python
from qgan.metrics import mean_std_distance

distance = mean_std_distance(real_samples, generated_samples)
```

Returns a scalar tensor measuring distance between the first and second moments of two sample batches. Lower is better for the current baseline, but this is not a complete generative quality metric.

## Training

### `TrainingConfig`

```python
from qgan.train import TrainingConfig

config = TrainingConfig(
    n_qubits=2,
    latent_dim=2,
    n_layers=2,
    epochs=5,
    batch_size=16,
    steps_per_epoch=10,
    dataset_size=128,
    learning_rate=0.02,
    seed=7,
)
```

### `train`

```python
from qgan.train import train

history = train(config)
```

Returns a list of `EpochMetrics` records:

- `epoch`
- `generator_loss`
- `discriminator_loss`
- `mean_std_distance`

## CLI

```bash
.venv/bin/python -m qgan.train \
  --n-qubits 2 \
  --latent-dim 2 \
  --n-layers 2 \
  --epochs 1 \
  --batch-size 8 \
  --steps-per-epoch 2 \
  --dataset-size 128 \
  --learning-rate 0.02 \
  --seed 7
```

The installed console script accepts the same arguments:

```bash
.venv/bin/qgan-train --epochs 1 --batch-size 8 --steps-per-epoch 2
```
