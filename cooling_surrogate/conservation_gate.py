# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CLI and GitHub Action gate for conservation drift, bounds, and symmetry.

Checks serialized surrogate rollout quantities using only the Python standard
library so it runs as a fast CLI check or GitHub Action without NumPy or PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from .conservation_checks import (
        BoundReport,
        ConservationAuditReport,
        ConservedReport,
        GateResult,
        SymmetryReport,
        audit_bounds,
        audit_conserved,
        audit_payload,
        audit_symmetry,
        demo_quantized_rollout,
        evaluate_gate,
        format_fixed,
        format_percent,
        sanitize_single_line,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from conservation_checks import (  # type: ignore[import-not-found,no-redef]
        BoundReport,
        ConservationAuditReport,
        ConservedReport,
        GateResult,
        SymmetryReport,
        audit_bounds,
        audit_conserved,
        audit_payload,
        audit_symmetry,
        demo_quantized_rollout,
        evaluate_gate,
        format_fixed,
        format_percent,
        sanitize_single_line,
    )

__all__ = [
    "BoundReport",
    "ConservationAuditReport",
    "ConservedReport",
    "GateResult",
    "SymmetryReport",
    "audit_bounds",
    "audit_conserved",
    "audit_payload",
    "audit_symmetry",
    "demo_quantized_rollout",
    "evaluate_gate",
    "load_audit_json",
    "main",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return "nan"
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def _md_escape(text: str) -> str:
    return sanitize_single_line(text).replace("|", "\\|")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def load_audit_json(path: Path) -> dict[str, Any]:
    """Read and parse a JSON audit payload, rejecting NaN and Infinity literals."""
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text, parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a top-level JSON object")
    return raw


def _serialize_report(result: GateResult) -> dict[str, Any]:
    report = result.report
    payload: dict[str, Any] = {
        "status": result.status,
        "passed": result.passed,
        "max_conservation_drift": report.max_conservation_drift,
        "bound_violations": report.bound_violations,
        "worst_bound_violation": report.worst_bound_violation,
        "max_symmetry_error": report.max_symmetry_error,
        "thresholds": {
            "max_conservation_drift": result.max_conservation_drift,
            "max_bound_violations": result.max_bound_violations,
            "max_symmetry_error": result.max_symmetry_error,
        },
        "violations": list(result.violations),
        "summary": result.summary_line(),
        "conserved": [asdict(c_item) for c_item in report.conserved],
        "bounds": [asdict(b_item) for b_item in report.bounds],
        "symmetry": [asdict(s_item) for s_item in report.symmetry],
    }
    sanitized: dict[str, Any] = _json_safe(payload)
    return sanitized


def _write_github_output(result: GateResult) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    r = result.report
    lines = [
        f"status={result.status}",
        f"passed={'true' if result.passed else 'false'}",
        f"max_conservation_drift={format_fixed(r.max_conservation_drift)}",
        f"bound_violations={r.bound_violations}",
        f"max_symmetry_error={format_fixed(r.max_symmetry_error)}",
        f"summary={sanitize_single_line(result.summary_line())}",
    ]
    with Path(output_path).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def _write_github_step_summary(result: GateResult) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    r = result.report
    lines = [
        f"### Physics Conservation Audit Gate: `{result.status.upper()}`",
        "",
        "| Check | Measured | Threshold |",
        "|---|---:|---:|",
        f"| Max conservation drift | {format_percent(r.max_conservation_drift)} | "
        f"{format_percent(result.max_conservation_drift)} |",
        f"| Bound violations | {r.bound_violations} (worst {r.worst_bound_violation:.6g}) | "
        f"{result.max_bound_violations} |",
        f"| Max symmetry error | {format_percent(r.max_symmetry_error)} | "
        f"{format_percent(result.max_symmetry_error)} |",
        "",
    ]
    if r.conserved:
        lines += [
            "| Conserved quantity | Steps | Baseline | Max abs drift | Max rel drift | Worst step |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for item in r.conserved:
            lines.append(
                f"| `{_md_escape(item.name)}` | {item.step_count} | {item.baseline:.6g} | "
                f"{item.max_abs_drift:.6g} | {format_percent(item.max_rel_drift)} | {item.worst_step} |"
            )
        lines.append("")
    if r.bounds:
        lines += [
            "| Bounded quantity | Values | Range | Violations | Worst margin |",
            "|---|---:|---|---:|---:|",
        ]
        for b in r.bounds:
            lo = "-inf" if b.lower is None else f"{b.lower:.6g}"
            hi = "+inf" if b.upper is None else f"{b.upper:.6g}"
            lines.append(
                f"| `{_md_escape(b.name)}` | {b.total_count} | [{lo}, {hi}] | "
                f"{b.violation_count} | {b.worst_violation:.6g} |"
            )
        lines.append("")
    if r.symmetry:
        lines += [
            "| Symmetry check | Elements | L2 residual | Relative L2 error |",
            "|---|---:|---:|---:|",
        ]
        for sym in r.symmetry:
            lines.append(
                f"| `{_md_escape(sym.name)}` | {sym.element_count} | "
                f"{sym.l2_residual:.6g} | {format_percent(sym.relative_l2_error)} |"
            )
        lines.append("")
    if result.violations:
        lines.append("Violations:")
        lines.extend(f"- {_md_escape(msg)}" for msg in result.violations)
        lines.append("")

    with Path(summary_path).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))


def _format_human_report(result: GateResult) -> str:
    r = result.report
    lines = [
        f"Physics Conservation Audit Gate: {result.status.upper()}",
        f"  max conservation drift: {format_percent(r.max_conservation_drift)} "
        f"(limit {format_percent(result.max_conservation_drift)})",
        f"  bound violations:       {r.bound_violations} "
        f"(worst {r.worst_bound_violation:.6g}, limit {result.max_bound_violations})",
        f"  max symmetry error:     {format_percent(r.max_symmetry_error)} "
        f"(limit {format_percent(result.max_symmetry_error)})",
    ]
    for item in r.conserved:
        lines.append(
            f"  [conserved] {sanitize_single_line(item.name)}: steps={item.step_count} "
            f"baseline={item.baseline:.6g} max_abs={item.max_abs_drift:.6g} "
            f"max_rel={format_percent(item.max_rel_drift)} (step {item.worst_step})"
        )
    for b in r.bounds:
        lo = "-inf" if b.lower is None else f"{b.lower:.6g}"
        hi = "+inf" if b.upper is None else f"{b.upper:.6g}"
        lines.append(
            f"  [bounds]    {sanitize_single_line(b.name)}: violations={b.violation_count}/{b.total_count} "
            f"range=[{lo}, {hi}] worst={b.worst_violation:.6g}"
        )
    for sym in r.symmetry:
        lines.append(
            f"  [symmetry]  {sanitize_single_line(sym.name)}: n={sym.element_count} "
            f"l2={sym.l2_residual:.6g} rel_l2={format_percent(sym.relative_l2_error)}"
        )
    if result.violations:
        lines.append("  violations: " + "; ".join(sanitize_single_line(msg) for msg in result.violations))
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physics-conservation-audit",
        description="Check conservation drift, physical bounds, and symmetry residuals on surrogate rollouts.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in quantized thermal rollout demo.",
    )
    mode.add_argument(
        "--audit-json",
        type=Path,
        metavar="PATH",
        help="Path to a JSON file with conserved, bounds, and/or symmetry sections.",
    )
    parser.add_argument(
        "--max-conservation-drift",
        type=float,
        default=0.01,
        help="Maximum allowed relative conservation drift across rollout steps (default: 0.01).",
    )
    parser.add_argument(
        "--max-bound-violations",
        type=int,
        default=0,
        help="Maximum allowed total out-of-bounds entries across all bounded fields (default: 0).",
    )
    parser.add_argument(
        "--max-symmetry-error",
        type=float,
        default=0.01,
        help="Maximum allowed relative L2 symmetry residual (default: 0.01).",
    )
    enforcement = parser.add_mutually_exclusive_group()
    enforcement.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 1 when any threshold fails (default for --audit-json).",
    )
    enforcement.add_argument(
        "--warn-only",
        action="store_true",
        help="Exit with code 0 even when thresholds fail (default for --demo).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the audit report and verdict as JSON.",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Append structured outputs to the file named by GITHUB_OUTPUT.",
    )
    parser.add_argument(
        "--github-step-summary",
        action="store_true",
        help="Append a Markdown summary to the file named by GITHUB_STEP_SUMMARY.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``physics-conservation-audit`` and ``python -m cooling_surrogate.conservation_gate``."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        payload = demo_quantized_rollout() if args.demo else load_audit_json(args.audit_json)
        report = audit_payload(payload)
        result = evaluate_gate(
            report,
            max_conservation_drift=args.max_conservation_drift,
            max_bound_violations=args.max_bound_violations,
            max_symmetry_error=args.max_symmetry_error,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.github_output:
        _write_github_output(result)
    if args.github_step_summary:
        _write_github_step_summary(result)

    if args.json:
        print(json.dumps(_serialize_report(result), indent=2, allow_nan=False))
    else:
        print(_format_human_report(result))

    if args.fail_on_violation:
        should_fail = True
    elif args.warn_only:
        should_fail = False
    else:
        should_fail = not args.demo

    return 0 if (result.passed or not should_fail) else 1


if __name__ == "__main__":
    raise SystemExit(main())
