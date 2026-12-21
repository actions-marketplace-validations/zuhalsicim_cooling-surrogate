# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib data structures and checks for conservation drift, physical bounds, and symmetry."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ConservedReport:
    """Conservation drift summary for one scalar invariant across rollout steps."""

    name: str
    step_count: int
    baseline: float
    max_abs_drift: float
    max_rel_drift: float
    worst_step: int


@dataclass(frozen=True)
class BoundReport:
    """Out-of-bounds summary for one physical variable."""

    name: str
    total_count: int
    violation_count: int
    worst_violation: float
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class SymmetryReport:
    """Relative L2 symmetry or equivariance residual for one paired array."""

    name: str
    element_count: int
    l2_residual: float
    relative_l2_error: float


@dataclass(frozen=True)
class ConservationAuditReport:
    """Combined conservation, bounds, and symmetry audit metrics."""

    conserved: tuple[ConservedReport, ...]
    bounds: tuple[BoundReport, ...]
    symmetry: tuple[SymmetryReport, ...]
    max_conservation_drift: float
    bound_violations: int
    worst_bound_violation: float
    max_symmetry_error: float


@dataclass(frozen=True)
class GateResult:
    """Pass/fail verdict for a conservation audit against configured thresholds."""

    report: ConservationAuditReport
    passed: bool
    max_conservation_drift: float
    max_bound_violations: int
    max_symmetry_error: float
    violations: tuple[str, ...]

    @property
    def status(self) -> str:
        return "pass" if self.passed else "fail"

    def summary_line(self) -> str:
        r = self.report
        base = (
            f"{self.status}: "
            f"max_conservation_drift={format_fixed(r.max_conservation_drift)} "
            f"bound_violations={r.bound_violations} "
            f"max_symmetry_error={format_fixed(r.max_symmetry_error)}"
        )
        if self.violations:
            return f"{base} [{'; '.join(self.violations)}]"
        return base


def format_fixed(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def format_percent(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.4%}"


def sanitize_single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def _to_non_empty_name(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value.strip()


def _to_finite_float(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{context} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{context} must be finite, got {out!r}")
    return out


def _to_finite_sequence(seq: object, context: str) -> tuple[float, ...]:
    if isinstance(seq, str | bytes | bytearray | Mapping) or not isinstance(seq, Sequence):
        raise ValueError(f"{context} must be a sequence of numbers")
    if len(seq) == 0:
        raise ValueError(f"{context} must contain at least one value")
    return tuple(_to_finite_float(item, f"{context}[{idx}]") for idx, item in enumerate(seq))


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _validate_threshold_float(value: float, name: str) -> float:
    out = _to_finite_float(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


def _validate_threshold_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def audit_conserved(conserved: Mapping[str, Sequence[float]]) -> tuple[ConservedReport, ...]:
    """Audit relative and absolute drift for each conserved rollout quantity."""
    if not isinstance(conserved, Mapping):
        raise ValueError("'conserved' must be a mapping of quantity names to rollout sequences")
    reports: list[ConservedReport] = []
    for raw_name, raw_series in conserved.items():
        name = _to_non_empty_name(raw_name, "conserved quantity name")
        series = _to_finite_sequence(raw_series, f"conserved[{name!r}]")
        baseline = series[0]
        scale = max(abs(v) for v in series)
        max_abs_drift = 0.0
        max_rel_drift = 0.0
        worst_step = 0
        for step, val in enumerate(series):
            abs_drift = abs(val - baseline)
            if math.isfinite(abs_drift):
                rel_drift = _safe_ratio(abs_drift, abs(baseline))
            else:
                rel_drift = _safe_ratio(abs((val / scale) - (baseline / scale)), abs(baseline / scale))
            if rel_drift > max_rel_drift or (rel_drift == max_rel_drift and abs_drift > max_abs_drift):
                max_rel_drift = rel_drift
                max_abs_drift = abs_drift
                worst_step = step
        reports.append(
            ConservedReport(
                name=name,
                step_count=len(series),
                baseline=baseline,
                max_abs_drift=max_abs_drift,
                max_rel_drift=max_rel_drift,
                worst_step=worst_step,
            )
        )
    return tuple(reports)


def audit_bounds(bounds: Sequence[Mapping[str, Any]]) -> tuple[BoundReport, ...]:
    """Audit out-of-bounds counts and worst violations for each bounded field."""
    if isinstance(bounds, str | bytes | bytearray | Mapping) or not isinstance(bounds, Sequence):
        raise ValueError("'bounds' must be a list of bound check objects")
    reports: list[BoundReport] = []
    for idx, entry in enumerate(bounds):
        if not isinstance(entry, Mapping):
            raise ValueError(f"bounds[{idx}] must be an object")
        name = _to_non_empty_name(entry.get("name"), f"bounds[{idx}].name")
        values = _to_finite_sequence(entry.get("values"), f"bounds[{idx}].values")
        raw_min = entry.get("min")
        raw_max = entry.get("max")
        lower = None if raw_min is None else _to_finite_float(raw_min, f"bounds[{idx}].min")
        upper = None if raw_max is None else _to_finite_float(raw_max, f"bounds[{idx}].max")
        if lower is None and upper is None:
            raise ValueError(f"bounds[{idx}] ({name!r}) must specify at least one of 'min' or 'max'")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"bounds[{idx}] ({name!r}) has min ({lower}) greater than max ({upper})")

        violation_count = 0
        worst_violation = 0.0
        for val in values:
            below = (lower - val) if (lower is not None and val < lower) else 0.0
            above = (val - upper) if (upper is not None and val > upper) else 0.0
            margin = max(below, above)
            if margin > 0.0:
                violation_count += 1
                worst_violation = max(worst_violation, margin)
        reports.append(
            BoundReport(
                name=name,
                total_count=len(values),
                violation_count=violation_count,
                worst_violation=worst_violation,
                lower=lower,
                upper=upper,
            )
        )
    return tuple(reports)


def audit_symmetry(symmetry: Sequence[Mapping[str, Any]]) -> tuple[SymmetryReport, ...]:
    """Audit relative L2 symmetry or equivariance residuals for paired arrays."""
    if isinstance(symmetry, str | bytes | bytearray | Mapping) or not isinstance(symmetry, Sequence):
        raise ValueError("'symmetry' must be a list of symmetry check objects")
    reports: list[SymmetryReport] = []
    for idx, entry in enumerate(symmetry):
        if not isinstance(entry, Mapping):
            raise ValueError(f"symmetry[{idx}] must be an object")
        name = _to_non_empty_name(entry.get("name"), f"symmetry[{idx}].name")
        original = _to_finite_sequence(entry.get("original"), f"symmetry[{idx}].original")
        transformed = _to_finite_sequence(entry.get("transformed"), f"symmetry[{idx}].transformed")
        if len(original) != len(transformed):
            raise ValueError(
                f"symmetry[{idx}] ({name!r}) has mismatched lengths: "
                f"original has {len(original)}, transformed has {len(transformed)}"
            )
        orig_norm = math.hypot(*original)
        diff_norm = math.hypot(*(a - b for a, b in zip(original, transformed, strict=True)))
        if math.isfinite(orig_norm) and math.isfinite(diff_norm):
            relative_l2_error = _safe_ratio(diff_norm, orig_norm)
        else:
            scale = max(abs(v) for vec in (original, transformed) for v in vec)
            orig_norm_s = math.hypot(*(a / scale for a in original))
            diff_norm_s = math.hypot(*((a / scale) - (b / scale) for a, b in zip(original, transformed, strict=True)))
            diff_norm = diff_norm_s * scale
            relative_l2_error = _safe_ratio(diff_norm_s, orig_norm_s)
        reports.append(
            SymmetryReport(
                name=name,
                element_count=len(original),
                l2_residual=diff_norm,
                relative_l2_error=relative_l2_error,
            )
        )
    return tuple(reports)


def audit_payload(payload: Mapping[str, Any]) -> ConservationAuditReport:
    """Validate and audit a payload with conserved, bounds, and/or symmetry sections."""
    if not isinstance(payload, Mapping):
        raise ValueError("audit payload must be a JSON object")

    raw_conserved = payload.get("conserved")
    raw_bounds = payload.get("bounds")
    raw_symmetry = payload.get("symmetry")

    conserved_reports = () if raw_conserved is None else audit_conserved(raw_conserved)
    bound_reports = () if raw_bounds is None else audit_bounds(raw_bounds)
    symmetry_reports = () if raw_symmetry is None else audit_symmetry(raw_symmetry)

    if not conserved_reports and not bound_reports and not symmetry_reports:
        raise ValueError(
            "audit payload must contain at least one non-empty section among 'conserved', 'bounds', and 'symmetry'"
        )

    max_conservation_drift = max((c.max_rel_drift for c in conserved_reports), default=0.0)
    bound_violations = sum(b.violation_count for b in bound_reports)
    worst_bound_violation = max((b.worst_violation for b in bound_reports), default=0.0)
    max_symmetry_error = max((s.relative_l2_error for s in symmetry_reports), default=0.0)

    return ConservationAuditReport(
        conserved=conserved_reports,
        bounds=bound_reports,
        symmetry=symmetry_reports,
        max_conservation_drift=max_conservation_drift,
        bound_violations=bound_violations,
        worst_bound_violation=worst_bound_violation,
        max_symmetry_error=max_symmetry_error,
    )


def evaluate_gate(
    report: ConservationAuditReport,
    *,
    max_conservation_drift: float = 0.01,
    max_bound_violations: int = 0,
    max_symmetry_error: float = 0.01,
) -> GateResult:
    """Compare an audit report against conservation, bounds, and symmetry thresholds."""
    drift_limit = _validate_threshold_float(max_conservation_drift, "max_conservation_drift")
    bound_limit = _validate_threshold_int(max_bound_violations, "max_bound_violations")
    symmetry_limit = _validate_threshold_float(max_symmetry_error, "max_symmetry_error")

    violations: list[str] = []
    for item in report.conserved:
        if not (item.max_rel_drift <= drift_limit):
            safe_name = sanitize_single_line(item.name)
            violations.append(
                f"conserved:{safe_name} drift {format_percent(item.max_rel_drift)} > {format_percent(drift_limit)}"
            )

    if report.bound_violations > bound_limit:
        failing = ", ".join(
            f"{sanitize_single_line(b.name)}={b.violation_count}" for b in report.bounds if b.violation_count > 0
        )
        violations.append(f"bounds violations {report.bound_violations} > {bound_limit} ({failing})")

    for sym in report.symmetry:
        if not (sym.relative_l2_error <= symmetry_limit):
            safe_name = sanitize_single_line(sym.name)
            violations.append(
                f"symmetry:{safe_name} rel_l2 {format_percent(sym.relative_l2_error)} > "
                f"{format_percent(symmetry_limit)}"
            )

    return GateResult(
        report=report,
        passed=len(violations) == 0,
        max_conservation_drift=drift_limit,
        max_bound_violations=bound_limit,
        max_symmetry_error=symmetry_limit,
        violations=tuple(violations),
    )


def demo_quantized_rollout() -> dict[str, Any]:
    """Built-in quantized thermal rollout that keeps low RMSE while breaking physics."""
    return {
        "conserved": {
            "total_enthalpy_plus_removed_kj_m2": [100.0, 99.6, 98.9, 97.8, 96.6, 95.8],
            "polymer_mass_kg_m2": [1.800, 1.800, 1.799, 1.798, 1.797, 1.796],
        },
        "bounds": [
            {
                "name": "wall_temperature_c",
                "values": [229.8, 194.2, 148.6, 100.4, 41.2, 38.7, 39.4],
                "min": 40.0,
                "max": 230.0,
            },
            {
                "name": "cumulative_heat_removed_kj_m2",
                "values": [-0.35, 14.2, 31.8, 52.4, 71.9],
                "min": 0.0,
                "max": None,
            },
        ],
        "symmetry": [
            {
                "name": "midplane_mirror_profile_c",
                "original": [100.2, 98.5, 92.1, 80.4, 62.0, 44.3],
                "transformed": [100.2, 97.9, 90.4, 77.2, 58.6, 42.1],
            }
        ],
    }
