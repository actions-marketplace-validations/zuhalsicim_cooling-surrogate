# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring cooling_surrogate/verify.py."""

from __future__ import annotations

import numpy as np

from cooling_surrogate import physics, verify


def test_verify_exact_field_and_energy_residual_stay_within_solver_bounds() -> None:
    params = np.array(
        [
            [230.0, 40.0, 2.0, 0.10, 2500.0, 0.0],
            [240.0, 45.0, 2.2, 0.095, 2800.0, 0.0],
        ],
        dtype=np.float64,
    )
    sol = physics.solve(params)
    exact_field = verify._exact_field(params, sol.t_cool, physics.N_CELLS)
    residual = verify._energy_residual(params, sol, physics.N_CELLS)

    assert float(np.abs(sol.field - exact_field).max()) < 0.5
    assert float(residual.max()) < 1.0e-7
