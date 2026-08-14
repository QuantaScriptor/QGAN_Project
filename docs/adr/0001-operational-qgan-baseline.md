# ADR 0001: Establish an Operational QGAN Baseline

## Status

Accepted

## Context

The original repository described an ambitious QGAN system but did not provide a complete runnable implementation. The training loop referenced missing data-loading code, model classes were not trainable PyTorch modules, and documentation claimed capabilities that were not verified by tests.

The project needs a credible foundation before expanding into chemistry, finance, hardware backends, or productized workflows.

## Decision

Build v0.1 around a small operational baseline:

- PennyLane QNodes wrapped in `torch.nn.Module` classes.
- Deterministic synthetic data.
- CPU-first training path.
- One command-line training entry point.
- Unit tests for data, metrics, model contracts, gradient flow, training, and CLI smoke behavior.
- Documentation that separates verified behavior from future work.

## Consequences

Positive:

- The project is runnable from a fresh clone.
- Public APIs have concrete shape and behavior contracts.
- CI can verify the baseline without private data, credentials, or hardware.
- Future experiments can compare against a known working reference point.

Tradeoffs:

- The baseline does not claim quantum advantage.
- The default implementation favors clarity over high-throughput simulation.
- Domain-specific experiments are deferred until the foundation is benchmarked.

## Related Docs

- [Product requirements](../PRD.md)
- [Architecture](../ARCHITECTURE.md)
- [Contracts](../CONTRACTS.md)
- [Experiment guide](../EXPERIMENTS.md)
