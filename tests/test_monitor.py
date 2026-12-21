# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring cooling_surrogate/monitor.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from cooling_surrogate import data, monitor, physics


def test_out_of_box_and_monitor_report_alerts(tmp_path: Path) -> None:
    lo, hi = data.box_arrays(data.TRAIN_BOX)
    inside = 0.5 * (lo + hi)
    outside = inside.copy()
    outside[physics.PARAM_NAMES.index("thickness_mm")] = 4.5

    flagged = monitor.out_of_box(np.vstack([inside, outside]), lo, hi)
    assert flagged == [[], ["thickness_mm"]]

    sol_in = physics.solve(inside[None])
    sol_out = physics.solve(outside[None])
    log_path = tmp_path / "requests.jsonl"
    rows: list[dict[str, Any]] = []
    for _ in range(4):
        rows.append(
            {
                "source": "surrogate",
                "fallback_reason": None,
                "out_of_box": [],
                "inputs": dict(zip(physics.PARAM_NAMES, inside.tolist(), strict=True)),
                "t_cool_s": float(sol_in.t_cool[0]),
                "surrogate_t_cool_s": float(sol_in.t_cool[0]),
                "latency_ms": 0.5,
            }
        )
    for _ in range(6):
        rows.append(
            {
                "source": "solver",
                "fallback_reason": "out_of_box",
                "out_of_box": ["thickness_mm"],
                "inputs": dict(zip(physics.PARAM_NAMES, outside.tolist(), strict=True)),
                "t_cool_s": float(sol_out.t_cool[0]),
                "surrogate_t_cool_s": float(sol_out.t_cool[0]) * 1.15,
                "latency_ms": 120.0,
            }
        )
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep = monitor.report(
        log_path,
        sample_size=2,
        seed=0,
        n_boot=50,
        alerts_policy={"max_out_of_box_rate": 0.05, "max_shadow_t_cool_rel_error_p95": 0.02},
    )
    assert rep["requests"] == 10
    assert rep["served_by"] == {"surrogate": 4, "solver": 6}
    assert rep["out_of_box_by_feature"] == {"thickness_mm": 6}
    assert len(rep["alerts"]) == 1
    assert "thickness_mm" in rep["alerts"][0]
