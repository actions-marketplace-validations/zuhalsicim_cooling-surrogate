# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring cooling_surrogate/metrics.py and cooling_surrogate/rates.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cooling_surrogate import data, metrics
from cooling_surrogate.model import Prediction
from cooling_surrogate.rates import wilson


def test_errors_bootstrap_summarise_and_wilson(tiny_dataset: Path) -> None:
    split = data.load_split(tiny_dataset, "val")
    exact_pred = Prediction(t_cool=split.t_cool, field=split.field, heat=split.heat)
    errs = metrics.errors(exact_pred, split)
    for arr in errs.values():
        assert float(np.max(arr)) == 0.0

    vals = np.linspace(0.0, 1.0, 21)
    assert float(metrics.p95(vals)) == pytest.approx(0.95)
    mean_ci = metrics.bootstrap(vals, "mean", n_boot=200, seed=3)
    assert mean_ci["low"] <= mean_ci["value"] <= mean_ci["high"]
    assert mean_ci["value"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="unknown bootstrap statistic"):
        metrics.bootstrap(vals, "median", n_boot=10, seed=0)

    summary = metrics.summarise(errs, n_boot=50, seed=1)
    assert summary["n"] == len(split.inputs)
    assert summary["t_cool_rel_error_p95"]["high"] == 0.0

    rate = wilson(0, 100)
    assert rate["value"] == 0.0
    assert 0.0 < float(rate["high"]) < 0.05
