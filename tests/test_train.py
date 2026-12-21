# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring cooling_surrogate/train.py."""

from __future__ import annotations

from pathlib import Path

from cooling_surrogate import model, train
from tests.conftest import TINY_MODEL


def test_train_subsampled_fraction_saves_loadable_artifact(tiny_dataset: Path, tmp_path: Path) -> None:
    cfg = {**TINY_MODEL, "epochs": 2, "train_fraction": 0.5}
    out_dir = tmp_path / "trained"
    rec = train.train(tiny_dataset, cfg, out_dir, log=lambda *_: None)
    assert rec["n_train"] == 32
    assert len(rec["history"]) >= 1
    net, meta = model.load(out_dir)
    assert meta.hidden == cfg["hidden"]
    assert sum(p.numel() for p in net.parameters()) == rec["n_parameters"]
