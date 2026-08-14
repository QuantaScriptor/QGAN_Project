# Development Guide

## Workflow

1. Create or reuse a Python 3.10-3.12 virtual environment.
2. Install the package in editable mode.
3. Make focused changes.
4. Run tests and a CLI smoke command.
5. Update docs when behavior, commands, public APIs, or project scope changes.

## Local Setup

```bash
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu -e ".[dev]"
```

The local `.venv` created by `uv` may not include `pip`. Prefer `uv pip install` for this project.

## Verification Commands

```bash
.venv/bin/pytest
.venv/bin/python -m qgan.train --epochs 1 --batch-size 8 --steps-per-epoch 2
git diff --check
```

Run the deployment helper when changes affect installation or command forwarding:

```bash
bash deployment/deploy.sh --epochs 1 --batch-size 4 --steps-per-epoch 1 --dataset-size 8 --n-layers 1
```

## Dependency Policy

- Keep default dependencies minimal.
- Use CPU PyTorch for local development and CI unless a separate GPU or hardware plan exists.
- Do not add experiment tracking, plotting, notebooks, or quantum hardware SDKs to the default dependency set until there is a PRD update and tests for the new behavior.
- Optional integrations should use extras or separate docs.

## Code Style

- Keep public APIs typed and shape-validated.
- Prefer deterministic test inputs.
- Keep default circuit sizes small enough for CI.
- Raise `ValueError` for invalid user configuration or tensor shapes.
- Avoid claims in docs that are not backed by tests, examples, or reproducible scripts.

## CI

The GitHub Actions workflow installs CPU PyTorch, installs project dependencies, and runs `pytest` on Python 3.12.

Before changing CI, verify that the local commands above still pass.
