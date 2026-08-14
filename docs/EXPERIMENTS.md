# Experiment Guide

The v0.1 baseline is intended for small, reproducible experiments. It proves the training mechanics before expanding into domain-specific use cases.

## Baseline Run

```bash
.venv/bin/python -m qgan.train --epochs 5 --batch-size 16 --steps-per-epoch 10
```

The trainer reports:

- `generator_loss`: adversarial loss for the generator
- `discriminator_loss`: adversarial loss for real versus generated discrimination
- `mean_std_distance`: distance between real and generated batch means and standard deviations

## Reproducibility

Set `--seed` to reproduce synthetic data, initial model weights, and latent sampling on the same platform:

```bash
.venv/bin/python -m qgan.train --seed 13 --epochs 3 --batch-size 8 --steps-per-epoch 4
```

Small numerical differences can still occur across different PyTorch, PennyLane, Python, or CPU environments.

## Useful Experiment Knobs

- `--n-qubits`: output dimensionality and number of simulated qubits.
- `--latent-dim`: latent input size for the generator.
- `--n-layers`: circuit depth for generator and discriminator.
- `--epochs`: number of training passes to report.
- `--steps-per-epoch`: number of adversarial updates per epoch.
- `--dataset-size`: synthetic target sample count.
- `--learning-rate`: Adam optimizer learning rate for both networks.

## Interpreting Results

This baseline is a training-mechanics benchmark. It is useful when:

- losses are finite
- gradients flow through both models
- metrics are emitted consistently
- the default smoke command remains fast enough for local development and CI

It is not sufficient evidence for:

- quantum advantage
- superior generative quality
- domain-specific readiness
- production reliability

## Recommended Next Experiments

1. Save training history to JSON or CSV.
2. Plot real versus generated samples for `n_qubits=2`.
3. Add a classical GAN baseline with the same data distribution.
4. Add configurable target distributions.
5. Benchmark runtime and metric stability across seeds.
