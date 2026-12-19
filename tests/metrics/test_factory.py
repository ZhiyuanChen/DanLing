# DanLing
# Copyright (C) 2022-Present  DanLing

# This file is part of DanLing.

# DanLing is free software: you can redistribute it and/or modify
# it under the terms of the following licenses:
# - The Unlicense
# - GNU Affero General Public License v3.0 or later
# - GNU General Public License v2.0
# - BSD 4-Clause "Original" or "Old" License
# - MIT License
# - Apache License 2.0

# DanLing is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for more details.

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from danling.metrics.factory import (
    binary_metrics,
    multiclass_metrics,
    multilabel_metrics,
    regression_metrics,
)
from danling.metrics.functional import mcc, multiclass_accuracy, multiclass_auroc
from danling.metrics.global_metrics import GlobalMetrics
from danling.metrics.preprocess import preprocess_binary
from danling.metrics.stream_metrics import StreamMetrics


@pytest.fixture(
    params=[
        (binary_metrics, {}, (8,), (8,)),
        (multiclass_metrics, {"num_classes": 5}, (8, 5), (8,)),
        (multilabel_metrics, {"num_labels": 5}, (8, 5), (8, 5)),
        (regression_metrics, {"num_outputs": 1}, (8,), (8,)),
        (regression_metrics, {"num_outputs": 2}, (8, 2), (8, 2)),
    ],
    ids=["binary", "multiclass", "multilabel", "regression", "multioutput"],
)
def factory_case(request):
    factory, options, input_shape, target_shape = request.param
    regression = factory is regression_metrics
    targets = torch.randn(target_shape) if regression else torch.randint(options.get("num_classes", 2), target_shape)
    return SimpleNamespace(
        build=partial(factory, **options, distributed=False),
        inputs=torch.randn(input_shape),
        targets=targets,
        names={"pearson", "spearman", "r2", "mse", "rmse"} if regression else {"auroc", "auprc", "acc", "f1", "mcc"},
    )


class TestMetricFactories:
    @pytest.mark.parametrize("mode", ["global", "stream"])
    @pytest.mark.parametrize("from_logits", [True, None])
    def test_binary_score_order(self, mode, from_logits):
        metrics = binary_metrics(mode=mode, from_logits=from_logits, distributed=False)
        metrics.update([100.0, 101.0], [0, 1])
        assert metrics.avg["auroc"] == pytest.approx(1.0)
        assert metrics.avg["auprc"] == pytest.approx(1.0)
        metrics.update(torch.tensor([-1e-5, 1e-5], dtype=torch.float16), [0, 1])
        assert metrics.val["acc"] == pytest.approx(1.0)
        assert metrics.avg["auroc"] == pytest.approx(0.75 if mode == "global" else 1.0)

    @pytest.mark.parametrize("mode", ["global", "stream"])
    def test_unobserved_labels(self, mode):
        metrics = multilabel_metrics(2, mode=mode, distributed=False)
        metrics.update([[100.0, 0.0], [101.0, 1.0]], [[0, -100], [1, -100]])
        assert metrics.avg["auroc"] == pytest.approx(1.0)
        assert metrics.avg["auprc"] == pytest.approx(1.0)

    @pytest.mark.parametrize("mode", ["global", "stream"])
    def test_single_valid_sample(self, mode):
        metrics = regression_metrics(mode=mode, distributed=False)
        metrics.update([3.0, 5.0], [1.0, float("nan")])
        for name in ("r2", "pearson", "spearman"):
            assert torch.isnan(torch.as_tensor(metrics.val[name]))
        assert metrics.val["mse"] == pytest.approx(4.0)
        metrics.update([1.0, 2.0], [1.0, 2.0])
        assert metrics.avg["mse"] == pytest.approx(4.0 / 3.0)

    @pytest.mark.parametrize("mode", ["global", "stream"])
    @pytest.mark.parametrize("from_logits", [None, True])
    def test_multiclass_score_order(self, mode, from_logits):
        metrics = multiclass_metrics(
            3,
            "micro",
            multiclass_accuracy(3, average="micro"),
            mcc(task="multiclass", num_classes=3),
            multiclass_accuracy(3, average="micro", k=2, name="top2"),
            mode=mode,
            from_logits=from_logits,
            distributed=False,
        )
        logits = torch.tensor([[0.0, 0.001, -5.0], [0.0, 1e-9, -5.0], [1e-9, 0.0, -5.0]], dtype=torch.bfloat16)
        metrics.update(logits, torch.tensor([1, 1, 0]))
        assert metrics.avg["acc"] == pytest.approx(1.0)
        assert metrics.avg["mcc"] == pytest.approx(1.0)
        metrics.update(torch.tensor([[0.0, 1e-9, 2.0], [1e-9, 0.0, 2.0]], dtype=torch.bfloat16), [1, 0])
        assert metrics.val["top2"] == pytest.approx(1.0)
        assert metrics.avg["top2"] == pytest.approx(1.0)

    @pytest.mark.parametrize("mode", ["global", "stream"])
    @pytest.mark.parametrize("ranking", [multiclass_auroc(3), multiclass_accuracy(3, k=2, name="top2")])
    def test_rejected_indices(self, mode, ranking):
        metrics = multiclass_metrics(
            3, "micro", multiclass_accuracy(3, average="micro"), ranking, mode=mode, distributed=False
        )
        with pytest.raises(ValueError, match="class scores"):
            metrics.update([0, 1, 2], [0, 1, 2])
        metrics.update(torch.eye(3)[[1, 2, 0]], [0, 1, 2])
        assert metrics.avg["acc"] == pytest.approx(0.0)

    def test_unsigned_targets(self):
        metrics = multiclass_metrics(256, "micro", multiclass_accuracy(256, average="micro"), distributed=False)
        metrics.update(torch.tensor([0, 1], dtype=torch.uint8), torch.tensor([0, 156], dtype=torch.uint8))
        assert metrics.avg["acc"] == pytest.approx(0.5)

    @pytest.mark.parametrize("mode", ["global", "stream"])
    @pytest.mark.parametrize("from_logits,expected", [(True, 0.5), (False, 1.0)])
    def test_explicit_score_scale(self, mode, from_logits, expected):
        metrics = binary_metrics(mode=mode, distributed=False, from_logits=from_logits)
        metrics.update([0.2, 0.9, -7.0], [0, 1, -100])
        assert metrics.avg["acc"] == pytest.approx(expected)

    @pytest.mark.parametrize("mode,expected", [(None, GlobalMetrics), ("stream", StreamMetrics)])
    def test_mode(self, factory_case, mode, expected):
        metrics = factory_case.build(**({} if mode is None else {"mode": mode}))
        assert isinstance(metrics, expected)

    def test_default_metrics(self, factory_case):
        metrics = factory_case.build(mode="stream")
        metrics.update(factory_case.inputs, factory_case.targets)
        assert factory_case.names <= metrics.avg.keys()

    @pytest.mark.parametrize("mode", ["global", "stream"])
    def test_preprocess_option(self, mode):
        metrics = binary_metrics(mode=mode, distributed=False, preprocess=preprocess_binary)
        metrics.update(torch.tensor([-10.0, 10.0]), torch.tensor([0, 1]))
        assert metrics.avg["acc"] == pytest.approx(1.0)

    def test_multioutput(self):
        metrics = regression_metrics(num_outputs=2, mode="stream", distributed=False)
        metrics.update(torch.randn(8, 2), torch.randn(8, 2))
        assert isinstance(metrics.avg["pearson"], float)
        assert isinstance(metrics.avg["spearman"], float)
        assert isinstance(metrics.avg["r2"], float)
        assert metrics.avg["mse"].shape == torch.Size([2])
        assert metrics.avg["rmse"].shape == torch.Size([2])
