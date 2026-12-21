# Architecture

`cooling-surrogate` enforces an eight-layer solver-to-serving package hierarchy via `import-linter` so the FastAPI inference container (`requirements-serve.txt`) never depends on MLflow or training code, dataset versions remain SHA-256 content-addressed, and candidate surrogates must clear upper-confidence-bound physics checks before promotion.

## Dataflow and Module Layers

```mermaid
flowchart LR
  Phys["physics.py (1D Enthalpy Finite-Volume Solver)"] --> Data["data.py (SHA-256 Content-Addressed Splits)"]
  Phys --> Verify["verify.py (Exact Robin Fourier Series & 4x Refinement)"]
  Data --> Train["train.py & model.py (Dimensionless MLP)"]
  Train --> Reg["registry.py (MLflow SQLite Lineage & Weight SHA-256)"]
  Reg --> Gate["gate.py, checks.py, presets.py, metrics.py, rates.py (95% CI & Wilson Physics Gate)"]
  Gate --> Bundle["Exported Production Bundle"]
  Bundle --> Svc["service.py (FastAPI + Out-of-Box & Physics Solver Fallback)"]
  Phys --> Svc
  Svc --> Mon["monitor.py (Shadow Solver Re-Runs & Drift Alerts)"]
  JSON["Serialized Rollout JSON"] --> StdGate["conservation_gate.py & conservation_checks.py (Pure-Stdlib Gate)"]
```

## Module Responsibilities

| Module | Layer | Responsibility |
| :--- | :--- | :--- |
| `cooling_surrogate/physics.py` | 1 (Solver) | Vertex-centred Crank-Nicolson finite-volume solver with Rannacher startup and Picard chord enthalpy iteration, plus exact zero-latent Fourier series. |
| `cooling_surrogate/data.py` | 2 (Versioned Data) | Latin-hypercube training box + four single-parameter OOD shifts, SHA-256 file manifest, and solver/generator `code_hash()` recipe lock. |
| `cooling_surrogate/model.py` | 3 (Surrogate) | Standardised dimensionless MLP mapping 6 process inputs to `log(t_cool)`, dimensionless profile `theta`, and normalised heat removed. |
| `cooling_surrogate/metrics.py` & `rates.py` | 4 (Intervals) | Per-case error metrics, percentile bootstrap intervals (`mean`, `p95`), and Wilson score intervals for physics violation rates. |
| `cooling_surrogate/presets.py` | 5 (Policies) | `published` and opt-in `stricter` gate thresholds plus recorded-evaluation judgement without retraining. |
| `cooling_surrogate/checks.py` & `monitor.py` | 6 (Guards) | Five deterministic physical checks (`within_bounds`, `cools_monotonically`, `coolest_at_face`, `energy_balance`, `ejects_at_cooling_time`), box guard, and shadow solver traffic auditing. |
| `cooling_surrogate/verify.py`, `train.py`, `registry.py`, `gate.py`, `speed.py`, `service.py` | 7 (Operations) | Solver order verification, training, MLflow lineage registry, upper-CI promotion gate, single-thread benchmarking, and FastAPI serving with solver fallback. |
| `cooling_surrogate/pipeline.py` | 8 (Orchestration) | End-to-end deterministic runner executing `configs/full.json` or `configs/smoke.json`. |
| `cooling_surrogate/conservation_checks.py` & `conservation_gate.py` | Standalone | Zero-dependency stdlib conservation, bounds, and symmetry rollout gate, CLI (`physics-conservation-audit`), and GitHub Action entrypoint. |

## Extension Guide

1. **Adding a New Physical Invariant to the Promotion and Serving Gate:** Add a boolean per-case check in `cooling_surrogate/checks.py` (`CHECKS` / `run_all`); both `gate.py` (95% Wilson upper bound) and `service.py` (per-request solver fallback) enforce every entry returned by `checks.run_all` automatically.
2. **Adding a New Gate Policy Preset:** Add a threshold dictionary to `PRESETS` in `cooling_surrogate/presets.py` without mutating `PUBLISHED`, and verify it against `results/evaluation.json` in `tests/test_recorded_gate.py`.
3. **Auditing External Surrogate Rollouts in CI:** Export scalar invariants (`conserved`), physical intervals (`bounds`), or equivariance pairs (`symmetry`) to JSON and run `physics-conservation-audit --audit-json` or `uses: zuhalsicim/cooling-surrogate@v1`.
