# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring cooling_surrogate/speed.py."""

from __future__ import annotations

from pathlib import Path

import torch

from cooling_surrogate import data, model, speed


def test_one_thread_restores_torch_threads_and_measures_tiny_model(
    tiny_dataset: Path,
    tiny_model: Path,
) -> None:
    before = torch.get_num_threads()
    with speed.one_thread():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == before

    net, meta = model.load(tiny_model)
    inputs = data.load_split(tiny_dataset, "test").inputs[:4]
    res = speed.measure({"tiny": (net, meta)}, inputs, {"solver_cases": 1, "repeats": 2})
    assert res["threads"] == 1
    assert res["batch_cases"] == 4
    assert res["models"]["tiny"]["single_case_s_median"] > 0.0
    assert res["models"]["tiny"]["speedup_single_vs_solver"] > 0.0
