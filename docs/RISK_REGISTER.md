# Risk Register

| Risk | Impact | Likelihood | Mitigation |
| --- | --- | --- | --- |
| Documentation overclaims current capability | High | High | Rewrite README around verified behavior and label future work clearly. |
| PennyLane/PyTorch gradient integration breaks silently | High | Medium | Add tests for trainable parameters and backward passes. |
| Quantum circuits are too slow for CI | Medium | Medium | Keep default qubit count, batch size, and test epochs small. |
| Dependency drift breaks installation | Medium | Medium | Add version ranges and a lightweight test suite. |
| Chemistry support implies unsupported features | Medium | High | Keep chemistry helpers optional and documented as extension points. |
| No baseline metrics for generated distribution | Medium | Medium | Add simple mean/std distance metrics in first release. |
| Project direction spreads across too many domains | High | High | Anchor v0.1 on one runnable QGAN baseline before vertical expansion. |
| Default PyTorch resolution pulls large CUDA wheels | Medium | Medium | Document and use CPU PyTorch installation paths for local dev and CI. |
| New Python releases outpace ML dependency support | Medium | Medium | Support Python 3.10-3.12 until dependency compatibility is verified. |

## Open Risks

- The current dependency set may need adjustment after local installation is tested.
- The first implementation will prove training mechanics, not scientific novelty.
- Real quantum backend support requires a separate design and test plan.
