# Product Requirements Document

## Product Name

QGAN Project

## Problem

The repository presents a quantum generative adversarial network concept, but the current implementation is not operational: the training loop references missing data-loading code, model classes are not trainable PyTorch modules, documentation overstates verified behavior, and there is no automated test suite.

## Goal

Create a credible, runnable QGAN research baseline that demonstrates hybrid quantum-classical adversarial training on a small synthetic distribution using PennyLane and PyTorch.

## Target Users

- Quantum machine learning researchers who need a compact reference implementation.
- ML engineers evaluating how PennyLane QNodes can be trained with PyTorch.
- Developers who want a reproducible starting point for quantum generative modeling experiments.

## Initial Release Scope

- A Python package with importable generator, discriminator, data, training, and metrics modules.
- A command-line training entry point that runs without hidden datasets or external credentials.
- Deterministic synthetic data generation for a first baseline.
- Unit tests for model shapes, differentiability, data generation, metrics, and CLI behavior.
- Documentation that describes verified behavior, known limits, and extension points.

## Non-Goals

- Claiming proven quantum advantage.
- Running on real quantum hardware in the first release.
- Solving chemistry, finance, or cryptography use cases before a reliable baseline exists.
- Adding heavyweight experiment tracking or cloud deployment before local training is stable.

## Success Metrics

- `python -m qgan.train --epochs 1 --batch-size 8 --steps-per-epoch 2` completes locally.
- `pytest` passes without requiring network access or private credentials.
- The package exposes stable Python APIs for model construction, synthetic data, metrics, and training.
- README examples match commands that have been verified.

## User Stories

- As a researcher, I can run a short training job and inspect generator/discriminator losses.
- As a developer, I can import the model classes and verify gradients flow through trainable parameters.
- As a maintainer, I can run tests before accepting future changes.
- As a reader, I can understand what the project does today and what remains experimental.
