# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring cooling_surrogate/presets.py."""

from __future__ import annotations

import pytest

from cooling_surrogate.presets import PUBLISHED, evaluation_criteria, resolve_policy


def test_resolve_policy_rejects_unknown_preset_and_formats_live_estimates() -> None:
    with pytest.raises(KeyError, match="unknown gate preset"):
        resolve_policy({"preset": "nonexistent"})

    summary = {
        "t_cool_rel_error_p95": {"value": 0.001, "high": 0.002},
        "field_rmse_k_mean": {"value": 0.15, "high": 0.18},
    }
    rows = evaluation_criteria(
        summary,
        PUBLISHED,
        {"within_bounds": 0},
        cases=100,
        include_error_estimate=True,
    )
    assert rows[0]["estimate"] == pytest.approx(0.001)
    assert rows[0]["passed"] is True
    assert rows[-1]["name"] == "physics:within_bounds"
