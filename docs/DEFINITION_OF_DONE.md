# Definition of Done

## v0.1 Operational Baseline

A change is done when all of the following are true:

- The project installs in editable mode in a clean Python environment.
- `python -m qgan.train --epochs 1 --batch-size 8 --steps-per-epoch 2` completes successfully.
- `pytest` passes.
- Public Python APIs are importable from the package root.
- README setup, training, and testing commands match verified behavior.
- `docs/README.md` links to any new durable documentation.
- API, development, experiment, and troubleshooting docs are updated when their covered behavior changes.
- `CHANGELOG.md` notes user-visible changes.
- Unsupported capabilities are documented as future work, not current features.
- Git status contains only intentional source, docs, and test changes.

## Quality Bar

- No hidden datasets or credentials are needed for the default path.
- Tests cover model construction, tensor shapes, gradient flow, synthetic data, and training smoke behavior.
- CLI defaults are small enough for local development and CI.
- Errors should be actionable when users pass invalid config.
