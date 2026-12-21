# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Quickstart example: verify finite-volume polymer cooling solver and physical gate checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cooling_surrogate import checks, physics  # noqa: E402
from cooling_surrogate.model import Prediction  # noqa: E402


def main() -> None:
    params = np.array(
        [
            [230.0, 40.0, 2.0, 0.10, 2500.0, 0.0],
            [245.0, 50.0, 2.4, 0.09, 2200.0, 45.0],
        ],
        dtype=np.float64,
    )
    sol = physics.solve(params)
    exact_zero_latent = float(physics.analytic_cooling_time(params[:1])[0])
    rel_err = abs(float(sol.t_cool[0]) - exact_zero_latent) / exact_zero_latent
    assert rel_err < 5.0e-4

    pred = Prediction(t_cool=sol.t_cool, field=sol.field, heat=sol.heat)
    phys = checks.run_all(pred, params)
    assert all(not bool(mask.any()) for mask in phys.values())

    bad_field = sol.field.copy()
    bad_field[0, -1, -1] = 35.0  # 5 K below the 40 C mould wall
    bad_phys = checks.run_all(Prediction(t_cool=sol.t_cool, field=bad_field, heat=sol.heat), params)
    assert bool(bad_phys["within_bounds"][0]) is True

    print(
        f"Zero-latent cooling time: {sol.t_cool[0]:.3f} s (rel err vs exact series: {rel_err:.4%}) | "
        f"5/5 physical checks passed on solver trajectory"
    )


if __name__ == "__main__":
    main()
