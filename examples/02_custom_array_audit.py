# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib example: audit rollout conservation, bounds, and mirror symmetry without PyTorch."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cooling_surrogate.conservation_gate import (  # noqa: E402
    audit_payload,
    demo_quantized_rollout,
    evaluate_gate,
)
from cooling_surrogate.conservation_gate import main as gate_main  # noqa: E402


def main() -> None:
    clean_rollout = {
        "conserved": {"total_enthalpy_plus_removed_kj_m2": [100.0, 99.98, 99.96, 99.95]},
        "bounds": [{"name": "wall_temperature_c", "values": [228.0, 165.0, 100.0, 41.5], "min": 40.0, "max": 230.0}],
        "symmetry": [
            {
                "name": "midplane_mirror_profile_c",
                "original": [100.0, 92.0, 74.0, 45.0],
                "transformed": [100.0, 92.0, 74.0, 45.0],
            }
        ],
    }
    clean_verdict = evaluate_gate(audit_payload(clean_rollout))
    assert clean_verdict.passed is True

    quantized_verdict = evaluate_gate(audit_payload(demo_quantized_rollout()))
    assert quantized_verdict.passed is False
    assert quantized_verdict.report.bound_violations > 0

    with tempfile.TemporaryDirectory() as tmp:
        rollout_path = Path(tmp) / "rollout.json"
        rollout_path.write_text(json.dumps(clean_rollout), encoding="utf-8")
        rc = gate_main(["--audit-json", str(rollout_path)])
        assert rc == 0

    print(f"Clean rollout: {clean_verdict.summary_line()} | Quantized demo: {quantized_verdict.status}")


if __name__ == "__main__":
    main()
