# Changelog

All notable changes to `cooling-surrogate` are documented in this file.

## [Unreleased]

### Added
- Modularized the pure-stdlib conservation audit gate into `cooling_surrogate/conservation_checks.py` and `cooling_surrogate/conservation_gate.py` while preserving all public exports and isolated `python3 -I` CLI execution.
- Added 1:1 unit tests mirroring `cooling_surrogate/` (`test_metrics.py`, `test_monitor.py`, `test_presets.py`, `test_speed.py`, `test_train.py`, `test_verify.py`).
- Added runnable `examples/01_quickstart.py` and `examples/02_custom_array_audit.py` executed in CI.
- Added `NOTICE`, `scripts/check_spdx.py`, `ARCHITECTURE.md`, `SECURITY.md`, `.typos.toml`, `.github/pull_request_template.md`, and Zenodo DOI metadata in `CITATION.cff`.

## [1.1.0] - 2026-12-08

### Added
- Pure-stdlib rollout conservation, physical bounds, and symmetry gate (`physics-conservation-audit` CLI and composite GitHub Action `action.yml`).
- Fail-closed handling for non-finite predictions and box checks across `checks.py` and `monitor.py`.
- End-to-end verified finite-volume enthalpy cooling solver, SHA-256 dataset versioning, MLflow registry, 95% confidence-bound promotion gate blocking `int8` physics violations (`749 / 1,000` cases), FastAPI solver fallback service, and shadow monitoring.
