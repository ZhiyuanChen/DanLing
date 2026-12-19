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

import pytest
import torch
import torchmetrics.functional as tmf
from torch.testing import assert_close

from danling.metrics.functional.regression import mae, mse, pearson, r2_score, rmse, spearman
from danling.metrics.state import MetricState

ATOL = 1e-6
RTOL = 1e-5

PREDS = torch.tensor(
    [
        [0.10, 1.20],
        [0.25, 1.35],
        [0.40, 1.60],
        [0.55, 1.85],
        [0.70, 2.00],
        [0.85, 2.25],
        [1.00, 2.50],
        [1.15, 2.70],
    ]
)
TARGETS = torch.tensor(
    [
        [0.20, 1.10],
        [0.35, 1.30],
        [0.50, 1.55],
        [0.65, 1.70],
        [0.80, 1.95],
        [0.95, 2.10],
        [1.10, 2.40],
        [1.25, 2.60],
    ]
)


def assert_metric_close(actual, expected) -> None:
    assert_close(
        torch.as_tensor(actual),
        torch.as_tensor(expected),
        rtol=RTOL,
        atol=ATOL,
        check_dtype=False,
    )


class TestRegressionMetrics:
    def test_half_precision_errors(self):
        predictions = torch.tensor([300.0, 0.0], dtype=torch.float16)
        state = MetricState(predictions, torch.zeros_like(predictions))
        assert mse()(state) == pytest.approx(45000)
        assert rmse()(state) == pytest.approx(45000**0.5)

    def test_metrics(self, device) -> None:
        preds = PREDS.to(device)
        targets = TARGETS.to(device)
        state = MetricState(preds=preds, targets=targets)

        expected_pearson = tmf.pearson_corrcoef(preds, targets).mean()
        expected_spearman = tmf.spearman_corrcoef(preds, targets).mean()
        expected_r2 = tmf.r2_score(preds, targets)
        expected_mse = (preds - targets).square().mean(dim=0)
        expected_rmse = expected_mse.sqrt()
        expected_mae = (preds - targets).abs().mean(dim=0)

        assert_metric_close(pearson()(state), expected_pearson)
        assert_metric_close(spearman()(state), expected_spearman)
        assert_metric_close(r2_score()(state), expected_r2)
        assert_metric_close(mse(num_outputs=2)(state), expected_mse)
        assert_metric_close(rmse(num_outputs=2)(state), expected_rmse)
        assert_metric_close(mae(num_outputs=2)(state), expected_mae)

    @pytest.mark.parametrize("metric", [mse, rmse, mae])
    def test_output_count_error(self, metric) -> None:
        state = MetricState(preds=torch.ones(3, 2), targets=torch.ones(3, 2))
        with pytest.raises(ValueError):
            metric(num_outputs=3)(state)

    def test_correlation_metrics_support_multioutput_reductions(self, device) -> None:
        preds = PREDS.to(device)
        targets = TARGETS.to(device)
        state = MetricState(preds=preds, targets=targets)

        pearson_raw = tmf.pearson_corrcoef(preds, targets)
        spearman_raw = tmf.spearman_corrcoef(preds, targets)
        target_weights = targets.var(dim=0, correction=0)
        weighted_pearson = (pearson_raw * target_weights).sum() / target_weights.sum()
        weighted_spearman = (spearman_raw * target_weights).sum() / target_weights.sum()

        assert_metric_close(pearson(multioutput="raw_values")(state), pearson_raw)
        assert_metric_close(pearson(multioutput="uniform_average")(state), pearson_raw.mean())
        assert_metric_close(pearson(multioutput="variance_weighted")(state), weighted_pearson)

        assert_metric_close(spearman(multioutput="raw_values")(state), spearman_raw)
        assert_metric_close(spearman(multioutput="uniform_average")(state), spearman_raw.mean())
        assert_metric_close(spearman(multioutput="variance_weighted")(state), weighted_spearman)

    def test_multioutput_rejects_invalid_mode(self, device) -> None:
        state = MetricState(preds=PREDS.to(device), targets=TARGETS.to(device))
        with pytest.raises(ValueError, match="Invalid multioutput value"):
            pearson(multioutput="invalid")(state)
        with pytest.raises(ValueError, match="Invalid multioutput value"):
            spearman(multioutput="invalid")(state)

    @pytest.mark.parametrize(
        "metric",
        [
            pearson(),
            spearman(),
            r2_score(),
            mse(num_outputs=2),
            rmse(num_outputs=2),
            mae(num_outputs=2),
        ],
    )
    def test_return_nan_on_empty_state(self, metric, device) -> None:
        empty = MetricState(preds=torch.tensor([], device=device), targets=torch.tensor([], device=device))
        value = torch.as_tensor(metric(empty))
        assert torch.isnan(value).all()
