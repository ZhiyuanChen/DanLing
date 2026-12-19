# DanLing
# Copyright (C) 2022-Present  DanLing

# This file is part of DanLing.

# DanLing is free software: you can redistribute it and/or modify
# it under the terms of the following licenses:
# - The Unlicense
# - GNU Affero General Public License v3.0 or later
# - GNU General Public License v2.0 or later
# - BSD 4-Clause "Original" or "Old" License
# - MIT License
# - Apache License 2.0

# DanLing is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for more details.

import math
import os
import subprocess
import sys
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from danling.tensors import NestedTensor, create_flex_block_mask
from tests.tensors.utils import (
    FLOAT_DTYPES,
    assert_close,
    assert_nested_function_matches,
    low_precision_cuda_tolerances,
    nested_rand,
)

NT = NestedTensor


def reference_options(source: NestedTensor) -> dict:
    r"""Return public construction options for an elementwise reference."""
    return {
        "batch_first": source.batch_first,
        "padding_value": source.padding_value,
        "mask_value": source.mask_value,
    }


try:
    from torch.nn.attention.flex_attention import flex_attention
except Exception:
    flex_attention = None


def _compile_fullgraph(fn):
    return torch.compile(fn, backend="inductor", fullgraph=True)


class TestActivations:

    @pytest.mark.parametrize(
        ("activation", "args", "kwargs"),
        [
            pytest.param(torch.Tensor.relu_, (), {}, id="tensor-relu"),
            pytest.param(F.relu, (), {"inplace": True}, id="functional-relu"),
            pytest.param(nn.ReLU(inplace=True), (), {}, id="module-relu"),
            pytest.param(F.relu, (True,), {}, id="positional-relu"),
            pytest.param(F.relu6, (), {"inplace": True}, id="relu6"),
            pytest.param(F.elu, (0.7, True), {}, id="elu"),
            pytest.param(F.celu, (), {"alpha": 0.7, "inplace": True}, id="celu"),
            pytest.param(F.selu, (), {"inplace": True}, id="selu"),
            pytest.param(F.silu, (), {"inplace": True}, id="silu"),
            pytest.param(F.mish, (), {"inplace": True}, id="mish"),
            pytest.param(F.leaky_relu, (0.2, True), {}, id="leaky-relu"),
            pytest.param(F.rrelu, (), {"training": True, "inplace": True}, id="rrelu"),
            pytest.param(F.hardsigmoid, (), {"inplace": True}, id="hardsigmoid"),
            pytest.param(F.hardswish, (), {"inplace": True}, id="hardswish"),
            pytest.param(F.hardtanh, (-0.5, 0.5, True), {}, id="hardtanh"),
            pytest.param(F.threshold, (0.0, -0.1, True), {}, id="threshold"),
            pytest.param(F.dropout, (0.3, True, True), {}, id="dropout"),
            pytest.param(F.alpha_dropout, (0.3, True, True), {}, id="alpha-dropout"),
        ],
    )
    def test_inplace_preserves_aliases_and_gradients(self, activation, args, kwargs, device):
        parts = [torch.randn(length, 3, device=device, dtype=torch.float64, requires_grad=True) for length in (2, 4)]
        references = [part.detach().clone().requires_grad_() for part in parts]
        output = NT(parts, ragged_dims=(0,)).sin()
        expected = torch.cat(references).sin()
        alias = output.detach()
        _ = alias.tensor

        torch.manual_seed(1234)
        assert activation(output, *args, **kwargs) is output
        torch.manual_seed(1234)
        activation(expected, *args, **kwargs)

        torch.testing.assert_close(output.values(), expected)
        torch.testing.assert_close(alias.tensor, output.tensor)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts),
            torch.autograd.grad(expected.square().sum(), references),
        )

    @pytest.mark.parametrize("activation", [F.relu, F.mish, F.rrelu, F.threshold, F.dropout, F.alpha_dropout])
    @pytest.mark.parametrize("detached", [False, True])
    def test_inplace_detects_saved_packed_mutation(self, activation, detached):
        output = NT([torch.randn(length, 3, requires_grad=True) for length in (2, 4)]).sin()
        if detached:
            saved = output.detach().values()
            weight = torch.ones_like(saved, requires_grad=True)
            loss = (saved * weight).sum()
        else:
            loss = output.values().square().sum()
        kwargs = {"p": 0.3, "training": True} if activation in (F.dropout, F.alpha_dropout) else {}
        if activation is F.threshold:
            kwargs = {"threshold": 0.0, "value": -0.1}
        activation(output, inplace=True, **kwargs)
        with pytest.raises(RuntimeError, match="modified.*inplace|view.*modified|version"):
            loss.backward()

    @pytest.mark.parametrize("activation", [F.relu, F.dropout, F.alpha_dropout])
    def test_inplace_rejects_wrapper_leaf(self, activation):
        source = NT([torch.randn(length, 3) for length in (2, 4)]).requires_grad_()
        before = source.values().detach().clone()
        kwargs = {} if activation is F.relu else {"p": 0.3, "training": True}
        with pytest.raises(RuntimeError, match="leaf Variable"):
            activation(source, inplace=True, **kwargs)
        torch.testing.assert_close(source.values(), before)

    @pytest.mark.parametrize("activation", [F.relu, F.mish, F.rrelu, F.dropout, F.alpha_dropout])
    def test_inplace_fullgraph_gradients(self, activation, device):
        torch._dynamo.reset()
        kwargs = {"p": 1.0, "training": True} if activation in (F.dropout, F.alpha_dropout) else {}

        def activate(template, values):
            return activation(template.packed_like(values).sin(), inplace=True, **kwargs).values()

        template = NT([torch.empty(length, 3, device=device) for length in (2, 4)])
        values = torch.randn_like(template.values(), requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        compiled = torch.compile(activate, backend="aot_eager", fullgraph=True)
        actual = compiled(template, values)
        expected = activation(reference_values.sin(), inplace=True, **kwargs)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), values),
            torch.autograd.grad(expected.square().sum(), reference_values),
        )

    @pytest.mark.parametrize(
        ("activation", "shape", "kwargs"),
        [
            pytest.param(F.softsign, [(2, 3), (1, 3)], {}, id="softsign"),
            pytest.param(F.tanhshrink, [(2, 3), (1, 3)], {}, id="tanhshrink"),
            pytest.param(F.sigmoid, [(2, 3), (1, 3)], {}, id="sigmoid"),
            pytest.param(F.tanh, [(2, 3), (1, 3)], {}, id="tanh"),
            pytest.param(F.relu6, [(2, 3), (1, 3)], {}, id="relu6"),
            pytest.param(F.elu, [(2, 4), (1, 4)], {}, id="elu"),
            pytest.param(F.celu, [(2, 4), (1, 4)], {}, id="celu"),
            pytest.param(F.selu, [(2, 4), (1, 4)], {}, id="selu"),
            pytest.param(F.relu, [(2, 4), (1, 4)], {"inplace": False}, id="relu"),
            pytest.param(F.leaky_relu, [(2, 4), (1, 4)], {"negative_slope": 0.1}, id="leaky_relu"),
            pytest.param(F.rrelu, [(2, 4), (1, 4)], {"training": False}, id="rrelu"),
            pytest.param(F.glu, [(2, 4), (1, 4)], {"dim": -1}, id="glu"),
            pytest.param(F.gelu, [(2, 3), (1, 3)], {}, id="gelu"),
            pytest.param(F.softplus, [(2, 3), (1, 3)], {}, id="softplus"),
            pytest.param(F.hardsigmoid, [(2, 3), (1, 3)], {}, id="hardsigmoid"),
            pytest.param(F.hardswish, [(2, 3), (1, 3)], {}, id="hardswish"),
            pytest.param(F.hardtanh, [(2, 3), (1, 3)], {}, id="hardtanh"),
            pytest.param(F.softshrink, [(2, 3), (1, 3)], {"lambd": 0.5}, id="softshrink"),
            pytest.param(F.hardshrink, [(2, 3), (1, 3)], {"lambd": 0.5}, id="hardshrink"),
            pytest.param(F.threshold, [(2, 3), (1, 3)], {"threshold": 0.0, "value": -0.1}, id="threshold"),
            pytest.param(F.silu, [(2, 3), (1, 3)], {}, id="silu"),
            pytest.param(F.mish, [(2, 3), (1, 3)], {}, id="mish"),
            pytest.param(F.logsigmoid, [(2, 3), (1, 3)], {}, id="logsigmoid"),
        ],
    )
    def test_matches_tensor(self, activation, shape, kwargs, device, float_dtype):
        nt = nested_rand(shape, device, float_dtype)
        assert_nested_function_matches(activation, nt, **kwargs)

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_activation_compile_fullgraph(self, device):
        nt = nested_rand([(2, 4), (1, 4)], device, torch.float32)
        compiled = _compile_fullgraph(F.gelu)
        output = compiled(nt)
        reference = F.gelu(nt.tensor)
        assert_close(output, reference)

    def test_prelu_channels(self):
        parts = [torch.randn(2, 3, 4), torch.randn(2, 3, 5)]
        weight = torch.tensor([0.1, 0.5], requires_grad=True)
        output = F.prelu(NT(parts), weight)
        for actual, source in zip(output, parts):
            assert actual.shape == source.shape
            torch.testing.assert_close(actual, F.prelu(source.unsqueeze(0), weight).squeeze(0))

    def test_inplace_relu_materialization(self):
        source = NT(torch.tensor([-1.0, 2.0]), torch.tensor([-3.0, 4.0, -5.0]))
        source.tensor  # Materialize a view before the mutation.
        result = F.relu(source, inplace=True)
        assert result is source
        torch.testing.assert_close(source[0], torch.tensor([0.0, 2.0]))
        torch.testing.assert_close(source[1], torch.tensor([0.0, 4.0, 0.0]))
        torch.testing.assert_close(source.tensor[1], torch.tensor([0.0, 4.0, 0.0]))

    @pytest.mark.parametrize("nonfinite", (False, True))
    def test_compiled_prelu_channels(self, device, nonfinite):
        torch.compiler.reset()
        parts = [torch.randn(3, length, device=device, dtype=torch.float64) for length in (2, 4)]
        if nonfinite:
            parts[0][0, 0] = float("inf")
        source = NT(parts, ragged_dims=(0, 1))
        values = source.values().detach().requires_grad_()
        weight = torch.randn(3, device=device, dtype=torch.float64, requires_grad=True)
        if nonfinite:
            with torch.no_grad():
                weight[0] = float("nan")
        reference_values = values.detach().clone().requires_grad_()
        reference_weight = weight.detach().clone().requires_grad_()
        references = NT(
            [F.prelu(part.unsqueeze(0), reference_weight).squeeze(0) for part in source.packed_like(reference_values)],
            ragged_dims=(0, 1),
        ).values()
        run = torch.compile(
            lambda template, packed, slopes: F.prelu(template.packed_like(packed), slopes).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        actual = run(source, values, weight)
        assert_close(actual, references, equal_nan=True)
        cotangent = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (values, weight), cotangent)
        expected_grads = torch.autograd.grad(references, (reference_values, reference_weight), cotangent)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            assert_close(actual_grad, expected_grad, equal_nan=True)


class TestAdaptiveAvgPool:

    def test_adaptive_avg_pool1d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(6.0, device=device, dtype=float_dtype).view(1, 1, 6),
                torch.ones(1, 1, 6, device=device, dtype=float_dtype),
            ]
        )
        output = F.adaptive_avg_pool1d(input, output_size=3)
        reference = torch.stack([F.adaptive_avg_pool1d(t, output_size=3) for t in input])
        assert_close(output, reference)

    def test_adaptive_avg_pool2d(self, device, float_dtype):
        input = nested_rand([(1, 3, 3), (1, 3, 3)], device, float_dtype)
        output = F.adaptive_avg_pool2d(input, output_size=(1, 1))
        reference = torch.stack([F.adaptive_avg_pool2d(t, output_size=(1, 1)) for t in input])
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_adaptive_avg_pool3d(self, device, float_dtype):
        input = NT(
            [
                torch.randn(1, 1, 2, 2, 2, device=device, dtype=float_dtype),
                torch.randn(1, 1, 3, 3, 3, device=device, dtype=float_dtype),
            ]
        )
        output = F.adaptive_avg_pool3d(input, output_size=(1, 1, 1))
        reference = torch.stack([F.adaptive_avg_pool3d(t, output_size=(1, 1, 1)) for t in input])
        assert_close(output, reference, atol=1e-6, rtol=1e-6)


class TestAdaptiveMaxPool:

    def test_adaptive_max_pool1d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(1, 7, device=device, dtype=float_dtype).view(1, 1, 6),
                torch.ones(1, 1, 6, device=device, dtype=float_dtype),
            ]
        )
        output = F.adaptive_max_pool1d(input, output_size=3)
        reference = torch.stack([F.adaptive_max_pool1d(t, output_size=3) for t in input])
        assert_close(output, reference)

    def test_adaptive_max_pool2d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(9, device=device, dtype=float_dtype).view(1, 1, 3, 3),
                torch.ones(1, 1, 3, 3, device=device, dtype=float_dtype),
            ]
        )
        output = F.adaptive_max_pool2d(input, output_size=(1, 1))
        reference = torch.stack([F.adaptive_max_pool2d(t, output_size=(1, 1)) for t in input])
        assert_close(output, reference)


class TestAdaptiveMaxPoolWithIndices:

    def test_adaptive_max_pool1d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(1, 7, dtype=float_dtype, device=device).view(1, 1, 6),
                torch.ones(1, 1, 6, device=device, dtype=float_dtype),
            ]
        )
        output, idx = F.adaptive_max_pool1d_with_indices(nt, output_size=3)
        reference_output, reference_idx = zip(
            *[F.adaptive_max_pool1d(t, output_size=3, return_indices=True) for t in nt]
        )
        assert_close(output, torch.stack(reference_output))
        assert_close(idx, torch.stack(reference_idx))

    def test_adaptive_max_pool2d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(1, 1, 3, 3, device=device, dtype=float_dtype),
                torch.randn(1, 1, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output, idx = F.adaptive_max_pool2d_with_indices(nt, output_size=(2, 2))
        reference_output, reference_idx = zip(
            *[F.adaptive_max_pool2d(t, output_size=(2, 2), return_indices=True) for t in nt]
        )
        assert_close(output, torch.stack(reference_output), atol=1e-6, rtol=1e-6)
        assert_close(idx, torch.stack(reference_idx))

    def test_adaptive_max_pool3d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(1, 2, 2, 2, 2, device=device, dtype=float_dtype),
                torch.randn(1, 2, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output, idx = F.adaptive_max_pool3d_with_indices(nt, output_size=(1, 1, 1))
        reference_output, reference_idx = zip(
            *[F.adaptive_max_pool3d(t, output_size=(1, 1, 1), return_indices=True) for t in nt]
        )
        assert_close(output, torch.stack(reference_output))
        assert_close(idx, torch.stack(reference_idx))


class TestAvgPool:

    def test_avg_pool1d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(8, device=device, dtype=float_dtype).reshape(1, 1, 8),
                torch.ones(1, 1, 8, device=device, dtype=float_dtype),
            ]
        )
        output = F.avg_pool1d(input, kernel_size=2, stride=2)
        reference = torch.stack([F.avg_pool1d(t, kernel_size=2, stride=2) for t in input])
        assert_close(output, reference)

    def test_avg_pool2d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(16.0, device=device, dtype=float_dtype).view(1, 1, 4, 4),
                torch.ones(1, 1, 4, 4, device=device, dtype=float_dtype),
            ]
        )
        output = F.avg_pool2d(input, kernel_size=2, stride=2)
        reference = torch.stack([F.avg_pool2d(t, kernel_size=2, stride=2) for t in input])
        assert_close(output, reference)

    def test_avg_pool3d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(8.0, device=device, dtype=float_dtype).view(1, 1, 2, 2, 2),
                torch.ones(1, 1, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.avg_pool3d(input, kernel_size=2)
        reference = torch.stack([F.avg_pool3d(t, kernel_size=2) for t in input])
        assert_close(output, reference)


class TestBilinear:

    def test_bilinear(self, device, float_dtype):
        x1 = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        x2 = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        weight = torch.randn(5, 3, 4, device=device, dtype=float_dtype)
        bias = torch.randn(5, device=device, dtype=float_dtype)
        output = F.bilinear(x1, x2, weight, bias)
        reference = NT([F.bilinear(a, b, weight, bias) for a, b in zip(x1, x2)], **reference_options(x1))
        assert_close(output, reference, atol=1e-5, rtol=1e-5)


class TestChannelShuffle:

    def test_channel_shuffle(self, device, float_dtype):
        x = NT(
            [
                torch.randn(4, 2, 2, device=device, dtype=float_dtype),
                torch.randn(4, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.channel_shuffle(x, groups=2)
        reference = NT([F.channel_shuffle(t.unsqueeze(0), groups=2).squeeze(0) for t in x], **reference_options(x))
        assert_close(output, reference)


class TestClassificationLosses:

    def test_binary_cross_entropy(self, device, float_dtype):
        logits = NT(
            [
                torch.rand(2, 3, device=device, dtype=float_dtype),
                torch.rand(1, 3, device=device, dtype=float_dtype),
            ]
        )
        targets = NT(
            [
                torch.rand(2, 3, device=device, dtype=float_dtype),
                torch.rand(1, 3, device=device, dtype=float_dtype),
            ]
        )
        output = F.binary_cross_entropy(logits, targets, reduction="sum")
        reference = F.binary_cross_entropy(
            torch.cat(tuple(logits), dim=0),
            torch.cat(tuple(targets), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_binary_cross_entropy_with_logits(self, device, float_dtype):
        logits = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        targets = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum")
        reference = F.binary_cross_entropy_with_logits(
            torch.cat(tuple(logits), dim=0),
            torch.cat(tuple(targets), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_squeezed_logits_derivatives(self, device, float_dtype):
        values = torch.randn(3, 3, 1, device=device, dtype=float_dtype, requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        logits = NT(values.split((2, 1)))
        targets = NT(
            [
                torch.rand(2, 3, 1, device=device, dtype=float_dtype),
                torch.rand(1, 3, 1, device=device, dtype=float_dtype),
            ]
        )
        output = F.binary_cross_entropy_with_logits(logits.squeeze(-1), targets.squeeze(-1), reduction="mean")
        reference = F.binary_cross_entropy_with_logits(
            reference_values.squeeze(-1),
            targets.values().squeeze(-1),
            reduction="mean",
        )

        actual_gradient = torch.autograd.grad(output, values)[0]
        expected_gradient = torch.autograd.grad(reference, reference_values)[0]
        assert_close(output, reference)
        assert_close(actual_gradient, expected_gradient)

    def test_cross_entropy_loss(self, device, float_dtype):
        logits = NT(
            [
                torch.tensor([[2.0, 0.5], [0.1, 1.0]], device=device, dtype=float_dtype),
                torch.tensor([[1.0, 0.0]], device=device, dtype=float_dtype),
            ]
        )
        targets = NT(
            [torch.tensor([0, 1], device=device, dtype=torch.long), torch.tensor([1], device=device, dtype=torch.long)]
        )
        output = F.cross_entropy(logits.movedim(-1, 1), targets, reduction="sum")
        reference_input = torch.cat(tuple(logits), dim=0)
        reference_target = torch.cat(tuple(targets), dim=0)
        reference = F.cross_entropy(reference_input, reference_target, reduction="sum")
        assert_close(output, reference)

    def test_kl_div(self, device, float_dtype):
        p = NT(
            [
                torch.log_softmax(torch.tensor([[0.2, 0.8]], device=device, dtype=float_dtype), dim=-1),
                torch.log_softmax(torch.tensor([[0.5, 0.5]], device=device, dtype=float_dtype), dim=-1),
            ]
        )
        q = NT(
            [
                torch.tensor([[0.3, 0.7]], device=device, dtype=float_dtype),
                torch.tensor([[0.4, 0.6]], device=device, dtype=float_dtype),
            ]
        )
        output = F.kl_div(p, q, reduction="sum", log_target=False)
        reference = F.kl_div(
            torch.cat(tuple(p), dim=0),
            torch.cat(tuple(q), dim=0),
            reduction="sum",
            log_target=False,
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("loss", [F.multi_margin_loss, F.multilabel_margin_loss, F.multilabel_soft_margin_loss])
    def test_margin_target_order(self, device, loss):
        parts = [torch.randn(n, m, 3, device=device, requires_grad=True) for n, m in ((2, 3), (3, 2))]
        labels = [torch.randint(3, x.shape[:2], device=device) for x in parts]
        if loss is F.multilabel_margin_loss:
            labels = [F.pad(t.unsqueeze(-1), (0, 2), value=-1) for t in labels]
        elif loss is F.multilabel_soft_margin_loss:
            labels = [F.one_hot(t, 3).float() for t in labels]
        actual = loss(NT(parts), NT(labels, ragged_dims=(1, 0)), reduction="sum")
        expected = sum(loss(x.flatten(0, 1), y.flatten(0, 1), reduction="sum") for x, y in zip(parts, labels))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, parts), torch.autograd.grad(expected, parts))

    def test_multi_margin_loss(self, device, float_dtype):
        inp = NT(
            [
                torch.tensor([[0.2, 0.8, 0.1]], device=device, dtype=float_dtype),
                torch.tensor([[0.5, 0.3, 0.2]], device=device, dtype=float_dtype),
            ]
        )
        tgt = NT(
            [torch.tensor([1], device=device, dtype=torch.long), torch.tensor([0], device=device, dtype=torch.long)]
        )
        output = F.multi_margin_loss(inp, tgt, reduction="sum")
        reference = F.multi_margin_loss(torch.cat(tuple(inp), dim=0), torch.cat(tuple(tgt), dim=0), reduction="sum")
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_multilabel_margin_loss(self, device, float_dtype):
        inp = NT(
            [
                torch.tensor([[0.2, 0.5, 0.1]], device=device, dtype=float_dtype),
                torch.tensor([[0.3, 0.4, 0.2]], device=device, dtype=float_dtype),
            ]
        )
        tgt = NT(
            [
                torch.tensor([[1, 0, -1]], device=device, dtype=torch.long),
                torch.tensor([[0, 2, -1]], device=device, dtype=torch.long),
            ]
        )
        output = F.multilabel_margin_loss(inp, tgt, reduction="sum")
        reference = F.multilabel_margin_loss(
            torch.cat(tuple(inp), dim=0),
            torch.cat(tuple(tgt), dim=0),
            reduction="sum",
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_multilabel_soft_margin_loss(self, device, float_dtype):
        inp = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        tgt = NT(
            [
                torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device=device, dtype=float_dtype),
                torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=float_dtype),
            ]
        )
        weight = torch.tensor([1.0, 0.5, 2.0], device=device, dtype=float_dtype)
        output = F.multilabel_soft_margin_loss(inp, tgt, weight=weight, reduction="sum")
        reference = F.multilabel_soft_margin_loss(
            torch.cat(tuple(inp), dim=0),
            torch.cat(tuple(tgt), dim=0),
            weight=weight,
            reduction="sum",
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_nll_loss(self, device, float_dtype):
        logits = NT(
            [
                torch.tensor([[2.0, 0.5], [0.1, 1.0]], device=device, dtype=float_dtype),
                torch.tensor([[1.0, 0.0]], device=device, dtype=float_dtype),
            ]
        )
        log_probs = NT([torch.log_softmax(t, dim=-1) for t in logits], **reference_options(logits))
        targets = NT(
            [torch.tensor([0, 1], device=device, dtype=torch.long), torch.tensor([1], device=device, dtype=torch.long)]
        )
        output = F.nll_loss(log_probs.movedim(-1, 1), targets, reduction="sum")
        reference_input = torch.cat(tuple(logits), dim=0)
        reference_target = torch.cat(tuple(targets), dim=0)
        reference = F.nll_loss(reference_input.log_softmax(dim=-1), reference_target, reduction="sum")
        assert_close(output, reference)

    @pytest.mark.parametrize("loss", [F.nll_loss, F.cross_entropy])
    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    def test_scalar_labels(self, device, loss, backend, isolated_compiler):
        values = torch.randn(2, 3, device=device).log_softmax(1).requires_grad_()
        labels = torch.tensor([0, 1], device=device)
        scores = NT(values.unbind(), ragged_dims=(), batch_first=False)
        targets = NT(labels.unbind(), ragged_dims=(), batch_first=False)
        run = loss if backend is None else torch.compile(loss, backend=backend, fullgraph=True)
        actual = run(scores, targets, reduction="sum")
        expected = loss(values, labels, reduction="sum")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, values), torch.autograd.grad(expected, values))

    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize("batch_first,classes", [(True, 2), (False, 3)])
    def test_nll_transposed_classes(self, device, backend, batch_first, classes, isolated_compiler):
        parts = [torch.randn(n, 2, classes, device=device).log_softmax(-1).requires_grad_() for n in (1, 3)]
        labels = [torch.randint(classes, (2, n), device=device) for n in (1, 3)]
        scores = NT(parts, ragged_dims=(0,), batch_first=batch_first).transpose(1 if batch_first else 0, 3)
        targets = NT(labels, ragged_dims=(1,))
        loss = F.nll_loss if backend is None else torch.compile(F.nll_loss, backend=backend, fullgraph=True)
        actual = loss(scores, targets if batch_first else targets.tensor, reduction="none")
        expected = [
            F.nll_loss(x.transpose(0, 2)[None].contiguous(), y[None], reduction="none")[0]
            for x, y in zip(parts, labels)
        ]
        torch.testing.assert_close(actual.unbind(0), expected)
        reference = sum(part.sum() for part in expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), parts), torch.autograd.grad(reference, parts))

    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    def test_nll_permuted_labels(self, device, backend, isolated_compiler):
        labels = [torch.tensor(rows, device=device) for rows in ([[0, 1, 2], [2, 1, 0]], [[1, 2], [0, 1], [1, 1]])]
        parts = [torch.randn(3, *target.shape, device=device).log_softmax(0).requires_grad_() for target in labels]
        scores = NT(parts, ragged_dims=(1, 2))
        targets = NT(labels, ragged_dims=(1, 0))
        loss = F.nll_loss if backend is None else torch.compile(F.nll_loss, backend=backend, fullgraph=True)
        actual = loss(scores, targets)
        expected = sum(F.nll_loss(x[None], y[None], reduction="sum") for x, y in zip(parts, labels))
        expected = expected / sum(target.numel() for target in labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, parts), torch.autograd.grad(expected, parts))

    def test_soft_margin_loss(self, device, float_dtype):
        inp = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        tgt = NT(
            [
                torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]], device=device, dtype=float_dtype),
                torch.tensor([[1.0, 1.0, -1.0]], device=device, dtype=float_dtype),
            ]
        )
        output = F.soft_margin_loss(inp, tgt, reduction="sum")
        reference = F.soft_margin_loss(torch.cat(tuple(inp), dim=0), torch.cat(tuple(tgt), dim=0), reduction="sum")
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_kl_batchmean(self):
        parts = [torch.log(torch.tensor([[0.2, 0.8], [0.4, 0.6]])), torch.log(torch.tensor([[0.6, 0.4]]))]
        parts = [part.requires_grad_() for part in parts]
        targets = [torch.full_like(part, 0.5) for part in parts]
        actual = F.kl_div(NT(parts), NT(targets), reduction="batchmean")
        expected = sum(F.kl_div(part, target, reduction="sum") for part, target in zip(parts, targets)) / 2
        torch.testing.assert_close(actual, expected)
        for gradient in torch.autograd.grad(actual, parts):
            torch.testing.assert_close(gradient, torch.full_like(gradient, -0.25))

    def test_probability_weight_positions(self):
        parts = [torch.tensor([[0.2], [0.4]]), torch.tensor([[0.8]])]
        weights = torch.tensor([[[1.0], [2.0]], [[3.0], [100.0]]])
        actual = F.binary_cross_entropy(
            NT(parts), NT([torch.zeros_like(part) for part in parts]), weight=weights, reduction="sum"
        )
        expected = sum(
            F.binary_cross_entropy(part, torch.zeros_like(part), weight=weights[i, : len(part)], reduction="sum")
            for i, part in enumerate(parts)
        )
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "loss,argument",
        [
            (F.binary_cross_entropy, "weight"),
            (F.binary_cross_entropy_with_logits, "weight"),
            (F.binary_cross_entropy_with_logits, "pos_weight"),
        ],
    )
    def test_transposed_binary_weights(self, device, loss, argument):
        parts = [torch.rand(n, 3, 3, device=device, dtype=torch.double, requires_grad=True) for n in (2, 4)]
        targets = [torch.rand_like(x, requires_grad=True) for x in parts]
        kwargs = {argument: torch.tensor([0.2, 0.9, 2.5], device=device, dtype=torch.double), "reduction": "sum"}
        actual = loss(NT(parts).transpose(-2, -1), NT(targets).transpose(-2, -1), **kwargs)
        expected = sum(loss(x.mT, y.mT, **kwargs) for x, y in zip(parts, targets))
        torch.testing.assert_close(actual, expected)
        leaves = parts + targets
        torch.testing.assert_close(torch.autograd.grad(actual, leaves), torch.autograd.grad(expected, leaves))

    @pytest.mark.parametrize("loss", [F.binary_cross_entropy, F.binary_cross_entropy_with_logits])
    @pytest.mark.parametrize("nested_input", [False, True])
    def test_packed_binary_operands(self, device, loss, nested_input):
        parts = [torch.rand(n, 3, device=device, requires_grad=True) for n in (2, 4)]
        labels = [torch.rand_like(x) for x in parts]
        inputs = NT(parts) if nested_input else torch.cat(parts)
        targets = torch.cat(labels) if nested_input else NT(labels)
        weights = torch.arange(1.0, 7.0, device=device).unsqueeze(-1)
        kwargs = {"weight" if loss is F.binary_cross_entropy else "pos_weight": weights}
        actual = loss(inputs, targets, **kwargs)
        expected = loss(torch.cat(parts), torch.cat(labels), **kwargs)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, parts), torch.autograd.grad(expected, parts))
        with pytest.raises(ValueError):
            loss(NT(parts), torch.cat(labels)[:, :1])

    @pytest.mark.parametrize("loss", [F.binary_cross_entropy, F.binary_cross_entropy_with_logits])
    def test_binary_label_mismatch(self, device, loss):
        inputs = NT([torch.rand(n, 3, device=device) for n in (2, 4)])
        targets = NT([torch.rand(n, 3, device=device) for n in (1, 4)])
        with pytest.raises(RuntimeError, match="observation shapes must match"):
            loss(inputs, targets)

    @pytest.mark.parametrize("nested_scores", [False, True])
    def test_nll_spatial_gradients(self, device, nested_scores):
        scores = torch.randn(2, 3, 2, 3, 4, device=device).log_softmax(1).requires_grad_()
        labels = torch.randint(3, (2, 2, 3, 4), device=device)
        labels[0, 1] = -100
        if nested_scores:
            inputs = NT([scores[0, :, :1].movedim(0, -1), scores[1].movedim(0, -1)]).movedim(-1, 1)
            actual = F.nll_loss(inputs, labels)
        else:
            targets = NT([labels[0, :1].mT, labels[1].mT]).transpose(-2, -1)
            actual = F.nll_loss(scores, targets)
        expected = F.nll_loss(scores, labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, scores), torch.autograd.grad(expected, scores))


@pytest.mark.usefixtures("isolated_compiler")
class TestCompile:

    @pytest.mark.parametrize("name", ["linear", "softmax", "log_softmax", "layer_norm", "rms_norm"])
    def test_functional(self, name):
        source = NT(
            [
                torch.tensor([[3.0, 1.0], [4.0, 2.0], [0.0, 5.0]]),
                torch.tensor([[7.0, 8.0], [1.0, 0.0], [9.0, 6.0], [2.0, 3.0], [5.0, 4.0]]),
            ]
        )
        if name == "linear":
            options = {"weight": torch.tensor([[0.2, -0.5], [1.1, 0.3]]), "bias": torch.tensor([0.4, -0.2])}
        elif name in {"softmax", "log_softmax"}:
            options = {"dim": 1}
        else:
            options = {"normalized_shape": (2,)}
        reference_options = {**options, "dim": 0} if "dim" in options else options
        operation = getattr(F, name)
        output = torch.compile(lambda value: operation(value, **options), backend="inductor", fullgraph=True)(source)
        expected = NT([operation(part, **reference_options) for part in source])
        assert_close(output, expected)


class TestConv:

    @staticmethod
    def _tolerances(device, dtype):
        if dtype == torch.float64:
            return 1e-8, 1e-8
        if device.type != "cuda":
            return 1e-5, 1e-5
        return low_precision_cuda_tolerances(
            device,
            dtype,
            default=(5e-3, 5e-3),
            fp16=(5e-3, 5e-3),
            bf16=(1e-1, 1e-1),
        )

    @pytest.mark.parametrize(
        ("kernel_size", "stride", "padding", "dilation", "groups"),
        [(1, 1, 0, 1, 1), (2, 2, 1, 2, 2)],
        ids=("default", "combined-options"),
    )
    def test_conv1d(self, kernel_size, stride, padding, dilation, groups, device, float_dtype):
        shape = [(5, 8), (7, 8)]
        base = nested_rand(shape, device, float_dtype)
        weight = torch.randn(4, base.shape[-1] // groups, kernel_size, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        input = base.transpose(-1, -2)
        output = F.conv1d(input, weight, bias, stride, padding, dilation, groups)
        reference = NT(
            [F.conv1d(t, weight, bias, stride, padding, dilation, groups) for t in input], **reference_options(input)
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    def test_conv1d_module_pointwise(self, device, float_dtype):
        input = NT(
            [
                torch.randn(2, 5, device=device, dtype=float_dtype),
                torch.randn(2, 7, device=device, dtype=float_dtype),
            ]
        )
        module = nn.Conv1d(2, 4, kernel_size=1).to(device=device, dtype=float_dtype).eval()

        output = module(input)

        reference = NT([module(t) for t in input], **reference_options(input))
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    def test_conv1d_padding_same(self, device, float_dtype):
        input = NT(
            [
                torch.randn(2, 5, device=device, dtype=float_dtype),
                torch.randn(2, 7, device=device, dtype=float_dtype),
            ]
        )
        weight = torch.randn(4, 2, 3, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        output = F.conv1d(input, weight, bias, padding="same")
        reference = NT([F.conv1d(t, weight, bias, padding="same") for t in input], **reference_options(input))
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    def test_conv1d_batch_first_false(self, device, float_dtype):
        input = NT(
            [
                torch.randn(2, 5, device=device, dtype=float_dtype),
                torch.randn(2, 5, device=device, dtype=float_dtype),
            ],
            batch_first=False,
        )
        weight = torch.randn(4, 2, 3, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        output = F.conv1d(input, weight, bias, stride=1, padding=1)
        reference = NT(
            [F.conv1d(t, weight, bias, stride=1, padding=1) for t in input.unbind(1)], **reference_options(input)
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    def test_conv1d_ragged_nonzero_padding_value(self, device, float_dtype):
        input = NT(
            [
                torch.randn(2, 5, device=device, dtype=float_dtype),
                torch.randn(2, 3, device=device, dtype=float_dtype),
            ],
            padding_value=7.0,
        )
        weight = torch.randn(4, 2, 3, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        output = F.conv1d(input, weight, bias, stride=1, padding=1)
        reference = NT([F.conv1d(t, weight, bias, stride=1, padding=1) for t in input], **reference_options(input))
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        ("kernel_size", "stride", "padding", "dilation", "groups"),
        [(1, 1, 0, 1, 1), (2, 2, 1, 2, 2)],
        ids=("default", "combined-options"),
    )
    def test_conv2d(self, kernel_size, stride, padding, dilation, groups, device, float_dtype):
        shape = [(5, 7, 8), (11, 13, 8)]
        base = nested_rand(shape, device, float_dtype)
        weight = torch.randn(4, base.shape[-1] // groups, kernel_size, kernel_size, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        input = base.transpose(1, -1)
        output = F.conv2d(input, weight, bias, stride, padding, dilation, groups)
        reference = NT(
            [F.conv2d(t, weight, bias, stride, padding, dilation, groups) for t in input], **reference_options(input)
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        ("kernel_size", "stride", "padding", "dilation", "groups"),
        [(1, 1, 0, 1, 1), (2, 2, 1, 2, 2)],
        ids=("default", "combined-options"),
    )
    def test_conv3d(self, kernel_size, stride, padding, dilation, groups, device, float_dtype):
        shape = [(5, 7, 9, 8), (11, 13, 15, 8)]
        base = nested_rand(shape, device, float_dtype)
        weight = torch.randn(
            4, base.shape[-1] // groups, kernel_size, kernel_size, kernel_size, device=device, dtype=float_dtype
        )
        bias = torch.randn(4, device=device, dtype=float_dtype)
        input = base.permute(0, 4, 1, 2, 3)
        output = F.conv3d(input, weight, bias, stride, padding, dilation, groups)
        reference = NT(
            [F.conv3d(t, weight, bias, stride, padding, dilation, groups) for t in input], **reference_options(input)
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)


class TestConvTranspose:

    @staticmethod
    def _tolerances(device, dtype):
        if dtype == torch.float64:
            return 1e-8, 1e-8
        if device.type != "cuda":
            return 1e-5, 1e-5
        return low_precision_cuda_tolerances(
            device,
            dtype,
            default=(5e-3, 5e-3),
            fp16=(5e-3, 5e-3),
            bf16=(1e-1, 1e-1),
        )

    @pytest.mark.parametrize(
        ("kernel_size", "stride", "padding", "output_padding", "groups", "dilation"),
        [(1, 1, 0, 0, 1, 1), (2, 2, 1, 1, 2, 2)],
        ids=("default", "combined-options"),
    )
    def test_conv_transpose1d_functional(
        self, kernel_size, stride, padding, output_padding, groups, dilation, device, float_dtype
    ):
        shape = [(5, 8), (7, 8)]
        input = nested_rand(shape, device, float_dtype)
        weight = torch.randn(input.shape[-1], 4 // groups, kernel_size, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        input = input.transpose(1, -1)
        output = F.conv_transpose1d(input, weight, bias, stride, padding, output_padding, groups, dilation)
        reference = NT(
            [F.conv_transpose1d(t, weight, bias, stride, padding, output_padding, groups, dilation) for t in input],
            **reference_options(input),
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        ("kernel_size", "stride", "padding", "output_padding", "groups", "dilation"),
        [(1, 1, 0, 0, 1, 1), (2, 2, 1, 1, 2, 2)],
        ids=("default", "combined-options"),
    )
    def test_conv_transpose2d_functional(
        self, kernel_size, stride, padding, output_padding, groups, dilation, device, float_dtype
    ):
        shape = [(5, 7, 8), (11, 13, 8)]
        input = nested_rand(shape, device, float_dtype)
        weight = torch.randn(input.shape[-1], 4 // groups, kernel_size, kernel_size, device=device, dtype=float_dtype)
        bias = torch.randn(4, device=device, dtype=float_dtype)
        input = input.permute(0, 3, 1, 2)
        output = F.conv_transpose2d(input, weight, bias, stride, padding, output_padding, groups, dilation)
        reference = NT(
            [F.conv_transpose2d(t, weight, bias, stride, padding, output_padding, groups, dilation) for t in input],
            **reference_options(input),
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        ("kernel_size", "stride", "padding", "output_padding", "groups", "dilation"),
        [(1, 1, 0, 0, 1, 1), (2, 2, 1, 1, 2, 2)],
        ids=("default", "combined-options"),
    )
    def test_conv_transpose3d_functional(
        self, kernel_size, stride, padding, output_padding, groups, dilation, device, float_dtype
    ):
        shape = [(5, 7, 9, 8), (11, 13, 15, 8)]
        input = nested_rand(shape, device, float_dtype)
        weight = torch.randn(
            input.shape[-1], 4 // groups, kernel_size, kernel_size, kernel_size, device=device, dtype=float_dtype
        )
        bias = torch.randn(4, device=device, dtype=float_dtype)
        input = input.transpose(1, -1)
        output = F.conv_transpose3d(input, weight, bias, stride, padding, output_padding, groups, dilation)
        reference = NT(
            [F.conv_transpose3d(t, weight, bias, stride, padding, output_padding, groups, dilation) for t in input],
            **reference_options(input),
        )
        atol, rtol = self._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)


class TestDropout:

    @pytest.mark.parametrize(
        ("activation", "shape"),
        [
            (F.dropout1d, (2, 3)),
            (F.dropout2d, (2, 3, 2)),
            (F.dropout3d, (2, 3, 2, 2)),
            (F.feature_alpha_dropout, (2, 3)),
        ],
    )
    def test_channel_dropout_aliases(self, activation, shape, device):
        parts = [
            torch.randn(*shape, length, device=device, dtype=torch.float64, requires_grad=True) for length in (2, 4)
        ]
        references = [part.detach().clone().requires_grad_() for part in parts]
        output = NT(parts).sin()
        alias = output.detach()
        _ = alias.tensor

        torch.manual_seed(1234)
        assert activation(output, 0.3, True, True) is output
        torch.manual_seed(1234)
        expected = [activation(part.sin(), p=0.3, training=True, inplace=True) for part in references]

        torch.testing.assert_close(output.unbind(), expected)
        torch.testing.assert_close(alias.tensor, output.tensor)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected), references),
        )

    def test_dropout_eval_is_identity(self, device, float_dtype):
        nt = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.dropout(nt, p=0.7, training=False)
        assert_close(output, nt)

    def test_dropout_training(self, device, float_dtype):
        nt = NT(
            [
                torch.ones(10, 20, device=device, dtype=float_dtype),
                torch.ones(8, 20, device=device, dtype=float_dtype),
            ]
        )
        output = F.dropout(nt, p=1.0, training=True)
        assert_close(output, torch.zeros_like(nt))

    def test_dropout_variants_eval_is_identity(self, device, float_dtype):
        """All dropout variants are identity in eval mode."""
        nt_3d = NT(
            [
                torch.randn(1, 3, 4, device=device, dtype=float_dtype),
                torch.randn(1, 3, 4, device=device, dtype=float_dtype),
            ]
        )
        assert_close(F.dropout1d(nt_3d, p=0.2, training=False), nt_3d)

        nt_4d = NT(
            [
                torch.randn(1, 2, 2, 2, device=device, dtype=float_dtype),
                torch.randn(1, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        assert_close(F.dropout2d(nt_4d, p=0.3, training=False), nt_4d)

        nt_5d = NT(
            [
                torch.randn(1, 2, 2, 2, 2, device=device, dtype=float_dtype),
                torch.randn(1, 2, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        assert_close(F.dropout3d(nt_5d, p=0.4, training=False), nt_5d)

        nt_2d = nested_rand([(2, 3), (2, 3)], device, float_dtype)
        assert_close(F.alpha_dropout(nt_2d, p=0.1, training=False), nt_2d)
        assert_close(F.feature_alpha_dropout(nt_4d, p=0.25, training=False), nt_4d)


class TestEmbeddingOps:

    def test_embedding(self, device, float_dtype):
        weight = torch.randn(10, 4, device=device, dtype=float_dtype)
        nt_idx = NT(
            [
                torch.tensor([1, 3, 5], dtype=torch.long, device=device),
                torch.tensor([0, 2], dtype=torch.long, device=device),
            ]
        )
        output = F.embedding(nt_idx, weight)
        reference = NT([F.embedding(t, weight) for t in nt_idx], **reference_options(nt_idx))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("ragged_dims", [(0, 1), (1, 0)])
    def test_multi_ragged_derivatives(
        self,
        device,
        float_dtype,
        ragged_dims,
    ):
        indices = NT(
            [
                torch.tensor([[1, 3, 5], [2, 4, 6]], dtype=torch.long, device=device),
                torch.tensor([[0, 7], [8, 2], [6, 1]], dtype=torch.long, device=device),
            ],
            ragged_dims=ragged_dims,
        )
        weight = torch.randn(10, 4, device=device, dtype=float_dtype, requires_grad=True)
        reference_weight = weight.detach().clone().requires_grad_()

        output = F.embedding(indices, weight)

        reference = F.embedding(indices.values(), reference_weight)
        cotangent = torch.randn_like(reference)
        output_gradient = torch.autograd.grad(output.values(), weight, cotangent)[0]
        reference_gradient = torch.autograd.grad(reference, reference_weight, cotangent)[0]
        assert output.ragged_dims == ragged_dims
        assert [element.shape for element in output] == [torch.Size((2, 3, 4)), torch.Size((3, 2, 4))]
        assert_close(output.values(), reference)
        assert_close(output_gradient, reference_gradient)

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compiled_multi_ragged_derivatives(self, device):
        compiled = torch.compile(
            lambda indices, weight: F.embedding(indices, weight).square().values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )

        indices = NT(
            [torch.arange(6, device=device).reshape(2, 3), torch.arange(4, device=device).reshape(1, 4)],
            ragged_dims=(0, 1),
        )
        weight = torch.randn(13, 4, device=device, requires_grad=True)
        reference_weight = weight.detach().clone().requires_grad_()
        output = compiled(indices, weight)
        reference = F.embedding(indices.values(), reference_weight).square()
        cotangent = torch.randn_like(reference)
        output_gradient = torch.autograd.grad(output, weight, cotangent)[0]
        reference_gradient = torch.autograd.grad(reference, reference_weight, cotangent)[0]
        assert_close(output, reference)
        assert_close(output_gradient, reference_gradient)

    def test_embedding_bag(self, device, float_dtype):
        weight = torch.randn(10, 4, device=device, dtype=float_dtype)
        nt_idx = NT(
            [
                torch.tensor([1, 3, 5], dtype=torch.long, device=device),
                torch.tensor([0, 2], dtype=torch.long, device=device),
            ]
        )
        offsets = torch.tensor([0], dtype=torch.long, device=device)
        output = F.embedding_bag(nt_idx, weight, offsets=offsets, mode="mean")
        reference = NT(
            [F.embedding_bag(t, weight, offsets=offsets, mode="mean") for t in nt_idx], **reference_options(nt_idx)
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compiled_default_offsets(self, device, float_dtype):
        weight = torch.randn(16, 8, device=device, dtype=float_dtype)
        nt_idx = NT(
            [
                torch.tensor([1, 3, 5], dtype=torch.long, device=device),
                torch.tensor([0, 2, 4, 6], dtype=torch.long, device=device),
            ]
        )
        compiled = torch.compile(lambda x, w: F.embedding_bag(x, w, mode="mean"), backend="inductor", fullgraph=True)
        output = compiled(nt_idx, weight)
        reference = NT(
            [F.embedding_bag(t, weight, offsets=torch.tensor([0], device=device), mode="mean") for t in nt_idx],
            **reference_options(nt_idx),
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_embedding_bag_shared_offsets(self, device, float_dtype):
        weight = torch.randn(16, 8, device=device, dtype=float_dtype)
        nt_idx = NT(
            [
                torch.tensor([1, 3, 5, 7], dtype=torch.long, device=device),
                torch.tensor([0, 2, 4, 6], dtype=torch.long, device=device),
            ]
        )
        offsets = torch.tensor([0, 2], dtype=torch.long, device=device)
        output = F.embedding_bag(nt_idx, weight, offsets=offsets, mode="sum")
        reference = NT(
            [F.embedding_bag(t, weight, offsets=offsets, mode="sum") for t in nt_idx], **reference_options(nt_idx)
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_embedding_bag_packed(self, device, float_dtype):
        weight = torch.randn(16, 8, device=device, dtype=float_dtype)
        nt_idx = NT(
            [
                torch.tensor([1, 3, 5], dtype=torch.long, device=device),
                torch.tensor([0, 2, 4, 6], dtype=torch.long, device=device),
            ]
        )
        output = F.embedding_bag(nt_idx, weight, mode="mean")
        reference = NT(
            [F.embedding_bag(t, weight, offsets=torch.tensor([0], device=device), mode="mean") for t in nt_idx],
            **reference_options(nt_idx),
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_matrix_bags(self):
        parts = [torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 2]])]
        weight = torch.arange(12.0).reshape(4, 3)
        actual = F.embedding_bag(NT(parts), weight)
        for result, part in zip(actual, parts):
            torch.testing.assert_close(result, F.embedding_bag(part, weight))

    def test_compiled_explicit_offsets(self):
        source = NT(torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3, 0]))
        weight = torch.arange(12.0).reshape(4, 3)
        offsets = torch.tensor([0, 2])
        compiled = torch.compile(F.embedding_bag, backend="aot_eager", fullgraph=True)
        actual = compiled(source, weight, offsets=offsets, mode="sum")
        for result, part in zip(actual, source):
            torch.testing.assert_close(result, F.embedding_bag(part, weight, offsets=offsets, mode="sum"))


class TestFractionalMaxPool:

    @pytest.mark.parametrize("rank", [2, 3])
    @pytest.mark.parametrize("shared", [False, True])
    def test_batch_windows(self, device, rank, shared):
        pool = F.fractional_max_pool2d if rank == 2 else F.fractional_max_pool3d
        parts = [
            torch.arange(c * n**rank, device=device, dtype=torch.float32).reshape(c, *((n,) * rank)).requires_grad_()
            for c, n in ((1, 8), (2, 10))
        ]
        windows = torch.tensor([0.1, 0.9], device=device).view(2, 1, 1).expand(2, 2, rank).contiguous()
        if shared:
            windows = windows[:1]
        output, indices = pool(NT(parts), 2, output_size=4, return_indices=True, _random_samples=windows)
        references = [
            pool(part, 2, output_size=4, return_indices=True, _random_samples=row[:, : part.size(0)])
            for part, row in zip(parts, windows.expand(2, -1, -1).split(1))
        ]
        expected, positions = zip(*references)
        torch.testing.assert_close(output.unbind(), expected)
        torch.testing.assert_close(indices.unbind(), positions)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), parts),
            torch.autograd.grad(sum(value.sum() for value in expected), parts),
        )

    def test_fractional_max_pool2d(self, device, float_dtype):
        x = NT(
            [
                torch.randn(1, 4, 4, device=device, dtype=float_dtype),
                torch.randn(1, 4, 4, device=device, dtype=float_dtype),
            ]
        )
        random_samples = torch.tensor([[[0.5, 0.5]]], dtype=float_dtype, device=device)
        output = F.fractional_max_pool2d(x, kernel_size=2, output_size=2, _random_samples=random_samples)
        reference = NT(
            [F.fractional_max_pool2d(t, kernel_size=2, output_size=2, _random_samples=random_samples) for t in x],
            **reference_options(x),
        )
        assert_close(output, reference)

    def test_fractional_max_pool3d(self, device, float_dtype):
        x = NT(
            [
                torch.randn(1, 4, 4, 4, device=device, dtype=float_dtype),
                torch.randn(1, 4, 4, 4, device=device, dtype=float_dtype),
            ]
        )
        random_samples = torch.tensor([[[0.3, 0.3, 0.3]]], dtype=float_dtype, device=device)
        output = F.fractional_max_pool3d(x, kernel_size=2, output_size=2, _random_samples=random_samples)
        reference = NT(
            [F.fractional_max_pool3d(t, kernel_size=2, output_size=2, _random_samples=random_samples) for t in x],
            **reference_options(x),
        )
        assert_close(output, reference)

    def test_fractional_max_pool2d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(16, dtype=float_dtype, device=device).view(1, 1, 4, 4),
                torch.ones(1, 1, 4, 4, device=device, dtype=float_dtype),
            ]
        )
        random_samples = torch.tensor([[[0.5, 0.5]]], dtype=float_dtype, device=device)
        output, idx = F.fractional_max_pool2d_with_indices(
            nt, kernel_size=2, output_size=2, _random_samples=random_samples
        )
        reference_output, reference_idx = zip(
            *[
                F.fractional_max_pool2d(
                    t, kernel_size=2, output_size=2, _random_samples=random_samples, return_indices=True
                )
                for t in nt
            ]
        )
        assert_close(output, torch.stack(reference_output), atol=1e-6, rtol=1e-6)
        assert_close(idx, torch.stack(reference_idx))

    def test_fractional_max_pool3d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(64, dtype=float_dtype, device=device).view(1, 1, 4, 4, 4),
                torch.ones(1, 1, 4, 4, 4, device=device, dtype=float_dtype),
            ]
        )
        random_samples = torch.tensor([[[0.3, 0.3, 0.3]]], dtype=float_dtype, device=device)
        output, idx = F.fractional_max_pool3d_with_indices(
            nt, kernel_size=2, output_size=2, _random_samples=random_samples
        )
        reference_output, reference_idx = zip(
            *[
                F.fractional_max_pool3d(
                    t, kernel_size=2, output_size=2, _random_samples=random_samples, return_indices=True
                )
                for t in nt
            ]
        )
        reference_output = NT(reference_output, **reference_options(nt))
        reference_idx = NT(reference_idx, **reference_options(nt))
        assert_close(output, reference_output)
        assert_close(idx, reference_idx)

    @pytest.mark.parametrize("spatial_rank", (2, 3))
    @pytest.mark.parametrize("ratio", (False, True))
    @pytest.mark.parametrize("backend", (None, "aot_eager", "inductor"))
    def test_compiled_indices_derivatives(self, device, backend, spatial_rank, ratio):
        torch.compiler.reset()
        pool = F.fractional_max_pool2d if spatial_rank == 2 else F.fractional_max_pool3d
        spatial_shapes = ((5, 6), (7, 4)) if spatial_rank == 2 else ((4, 5, 6), (6, 7, 4))
        parts = [
            torch.randn(2, *shape, device=device, dtype=torch.float64, requires_grad=True) for shape in spatial_shapes
        ]
        template = NT(parts, ragged_dims=tuple(range(1, spatial_rank + 1)))
        values = template.values().detach().requires_grad_()
        reference_parts = [part.detach().clone().requires_grad_() for part in parts]
        samples = torch.full((1, 2, spatial_rank), 0.37, device=device, dtype=torch.float64) if ratio else None
        kwargs = {"output_ratio": (0.5,) * spatial_rank} if ratio else {"output_size": 2}
        expected_outputs, expected_indices = [], []
        torch.manual_seed(716)
        for part in reference_parts:
            output, index = pool(part, 2, return_indices=True, _random_samples=samples, **kwargs)
            expected_outputs.append(output)
            expected_indices.append(index)
        expected = NT(expected_outputs, ragged_dims=template.ragged_dims)

        def run(source, packed):
            return pool(source.packed_like(packed), 2, return_indices=True, _random_samples=samples, **kwargs)

        if backend is not None:
            run = torch.compile(run, backend=backend, fullgraph=True, dynamic=True)
        torch.manual_seed(716)
        actual, actual_indices = run(template, values)
        assert_close(actual, expected)
        assert_close(actual_indices, NT(expected_indices, ragged_dims=template.ragged_dims))
        cotangent = torch.randn_like(actual.values())
        expected_grads = torch.autograd.grad(expected.values(), reference_parts, cotangent)
        assert_close(
            torch.autograd.grad(actual.values(), values, cotangent)[0],
            NT(expected_grads, ragged_dims=template.ragged_dims).values(),
        )


class TestGridOps:

    def test_affine_grid(self, device, float_dtype):
        imgs = [
            torch.arange(4.0, device=device, dtype=float_dtype).view(1, 1, 2, 2),
            torch.arange(4.0, 8.0, device=device, dtype=float_dtype).view(1, 1, 2, 2),
        ]
        thetas = [torch.eye(2, 3, device=device, dtype=float_dtype).unsqueeze(0) for _ in imgs]
        nt_theta = NT(thetas)
        grids = F.affine_grid(nt_theta, size=imgs[0].shape, align_corners=False)
        nt_imgs = NT(imgs)
        output = F.grid_sample(nt_imgs, grids, align_corners=False)
        reference = NT(
            [F.grid_sample(img, grid, align_corners=False) for img, grid in zip(nt_imgs, grids)],
            **reference_options(nt_imgs),
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_grid_sample_tensor_grid(self, device, float_dtype):
        imgs = [
            torch.arange(4.0, device=device, dtype=float_dtype).view(1, 1, 2, 2),
            torch.arange(4.0, 8.0, device=device, dtype=float_dtype).view(1, 1, 2, 2),
        ]
        nt_imgs = NT(imgs)
        grid = torch.zeros(1, 2, 2, 2, device=device, dtype=float_dtype)
        output = F.grid_sample(nt_imgs, grid, align_corners=False)
        reference = torch.stack([F.grid_sample(img, grid, align_corners=False) for img in nt_imgs])
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_natural_batch_dimensions(self):
        parts = [torch.randn(2, 3, 4), torch.randn(2, 4, 5)]
        grids = [torch.zeros(2, 2, 2), torch.zeros(3, 3, 2)]
        actual = F.grid_sample(NT(parts), NT(grids), align_corners=False)
        for result, source, grid in zip(actual, parts, grids):
            torch.testing.assert_close(result, F.grid_sample(source[None], grid[None], align_corners=False)[0])
        theta = [torch.eye(2, 3), torch.eye(2, 3)]
        actual = F.affine_grid(NT(theta), (2, 1, 3, 4), align_corners=False)
        expected = F.affine_grid(torch.stack(theta), (2, 1, 3, 4), align_corners=False)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)


class TestInterpolate:

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_transposed_spatial_axes(self, device, batch_first):
        parts = [torch.randn(c, 3, 4, device=device, dtype=torch.double, requires_grad=True) for c in (2, 4)]
        source = NT(parts, batch_first=batch_first).transpose(-2, -1)
        output = F.interpolate(source, scale_factor=(2, 1), mode="nearest")
        actual = output.unbind(0 if batch_first else 1)
        expected = [F.interpolate(part.mT[None], scale_factor=(2, 1), mode="nearest")[0] for part in parts]
        torch.testing.assert_close(actual, expected)
        gradients = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(actual, parts, gradients), torch.autograd.grad(expected, parts, gradients)
        )

    def test_interpolate_bilinear(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(8.0, device=device, dtype=float_dtype).view(2, 2, 2),
                torch.ones(2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.interpolate(nt, scale_factor=2, mode="bilinear", align_corners=False)
        reference = NT(
            [
                F.interpolate(t.unsqueeze(0), scale_factor=2, mode="bilinear", align_corners=False).squeeze(0)
                for t in nt
            ],
            **reference_options(nt),
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_interpolate_nearest(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(8.0, device=device, dtype=float_dtype).view(2, 2, 2),
                torch.ones(2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.interpolate(nt, scale_factor=2, mode="nearest")
        reference = NT(
            [F.interpolate(t.unsqueeze(0), scale_factor=2, mode="nearest").squeeze(0) for t in nt],
            **reference_options(nt),
        )
        assert_close(output, reference)

    def test_interpolate_ragged_spatial(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(8.0, device=device, dtype=float_dtype).view(2, 2, 2),
                torch.ones(2, 3, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.interpolate(nt, scale_factor=2, mode="nearest")
        reference = NT(
            [F.interpolate(t.unsqueeze(0), scale_factor=2, mode="nearest").squeeze(0) for t in nt],
            **reference_options(nt),
        )
        assert_close(output, reference)

    def test_interpolate_ragged_channels_view_gradients(self, device):
        parts = [
            torch.randn(channels, 3, 4, device=device, dtype=torch.float64, requires_grad=True) for channels in (2, 3)
        ]
        options = {"scale_factor": 2, "mode": "bilinear", "align_corners": False}
        actual = F.interpolate(NT(parts), **options).transpose(-1, -2).unbind()
        expected = [F.interpolate(part[None], **options)[0].transpose(-1, -2) for part in parts]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts),
        )


@pytest.mark.usefixtures("isolated_compiler")
class TestLinear:

    @pytest.mark.parametrize("ragged_dims", [(0,), (0, 1), (1, 0)])
    def test_declared_features(self, device, ragged_dims):
        parts = [torch.randn(length, 14, device=device, dtype=torch.float64, requires_grad=True) for length in (2, 4)]
        weight = torch.randn(6, 14, device=device, dtype=torch.float64, requires_grad=True)
        bias = torch.randn(6, device=device, dtype=torch.float64, requires_grad=True)
        source = NT(parts, ragged_dims=ragged_dims)
        output = F.linear(source, weight, bias)
        expected = [F.linear(part, weight, bias) for part in parts]
        torch.testing.assert_close(output.unbind(), expected)
        assert output.ragged_dims == (0,)
        for coordinate, column in enumerate(output.unbind(-1)):
            torch.testing.assert_close(column.unbind(), [part[..., coordinate] for part in expected])
        actual_grad = torch.autograd.grad(output.square().sum(), (*parts, weight, bias), retain_graph=True)
        expected_grad = torch.autograd.grad(sum(part.square().sum() for part in expected), (*parts, weight, bias))
        torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("shape", [[(3, 5), (3, 5)], [(3, 5), (2, 5)], [(2, 3, 5), (3, 2, 5)]])
    def test_linear(self, shape):
        input = NT([torch.randn(*i) for i in shape])
        weight = torch.randn(3, input.shape[-1])
        bias = torch.randn(3)
        output = F.linear(input, weight, bias)
        reference = F.linear(input.tensor, weight, bias)
        assert_close(output, reference)

    def test_linear_1d(self):
        input = NT([torch.randn(5), torch.randn(5)])
        weight = torch.randn(3, 5)
        bias = torch.randn(3)
        output = F.linear(input, weight, bias)
        reference = NT([F.linear(t, weight, bias) for t in input], **reference_options(input))
        assert_close(output, reference)

    def test_channel_scaling(self, device):
        source = NT([torch.randn(3, n, n, device=device) for n in (4, 5)])
        pooled = F.adaptive_avg_pool2d(source, 1).view(2, 3)
        scale = F.linear(pooled, torch.randn(3, 3, device=device)).sigmoid().view(2, 3, 1, 1)

        output = F.batch_norm(source * scale, None, None, training=True)
        expected = F.batch_norm(source * scale.tensor, None, None, training=True)
        assert_close(output, expected)

    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    def test_permuted_features(self, device, float_dtype, backend):
        template = NT([torch.empty(2, 78, 2, device=device), torch.empty(5, 78, 2, device=device)], ragged_dims=(0,))
        values = torch.randn_like(template.values(), dtype=float_dtype, requires_grad=True)
        weight = torch.randn(8, 78, device=device, dtype=float_dtype, requires_grad=True)
        bias = torch.randn(8, device=device, dtype=float_dtype, requires_grad=True)

        def linear(template, values, weight, bias):
            return F.linear(template.packed_like(values).movedim(2, 3), weight, bias)

        run = linear if backend is None else torch.compile(linear, backend=backend, fullgraph=True, dynamic=True)
        output = run(template, values, weight, bias)
        expected = F.linear(values.movedim(1, 2), weight, bias)
        leaves = (values, weight, bias)
        cotangent = torch.randn_like(expected)
        actual_gradients = torch.autograd.grad(output.values(), leaves, cotangent)
        expected_gradients = torch.autograd.grad(expected, leaves, cotangent)
        assert output.shape == torch.Size((2, 5, 2, 8))
        assert output.ragged_dims == (0,)
        assert_close(output.values(), expected)
        assert_close(actual_gradients, expected_gradients)


class TestLpPool:

    def test_lp_pool1d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(1, 5, device=device, dtype=float_dtype).view(1, 1, 4),
                torch.ones(1, 1, 4, device=device, dtype=float_dtype),
            ]
        )
        output = F.lp_pool1d(input, 2, kernel_size=2, stride=2)
        reference = torch.stack([F.lp_pool1d(t, 2, kernel_size=2, stride=2) for t in input])
        assert_close(output, reference)

    def test_lp_pool2d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(16, device=device, dtype=float_dtype).view(1, 1, 4, 4),
                torch.ones(1, 1, 4, 4, device=device, dtype=float_dtype),
            ]
        )
        output = F.lp_pool2d(input, 2, kernel_size=2, stride=2)
        reference = torch.stack([F.lp_pool2d(t, 2, kernel_size=2, stride=2) for t in input])
        assert_close(output, reference)

    def test_lp_pool3d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(8, device=device, dtype=float_dtype).view(1, 1, 2, 2, 2),
                torch.ones(1, 1, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.lp_pool3d(input, 2, kernel_size=2)
        reference = torch.stack([F.lp_pool3d(t, 2, kernel_size=2) for t in input])
        assert_close(output, reference)


class TestMaxPool:

    def test_max_pool1d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(1, 7, device=device, dtype=float_dtype).view(1, 1, 6),
                torch.ones(1, 1, 6, device=device, dtype=float_dtype),
            ]
        )
        output = F.max_pool1d(input, kernel_size=2, stride=2)
        reference = torch.stack([F.max_pool1d(t, kernel_size=2, stride=2) for t in input])
        assert_close(output, reference)

    def test_max_pool2d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(16, device=device, dtype=float_dtype).reshape(1, 4, 4),
                torch.arange(16, 32, device=device, dtype=float_dtype).reshape(1, 4, 4),
            ]
        )
        output = F.max_pool2d(input, kernel_size=2)
        reference = torch.stack([F.max_pool2d(t, kernel_size=2) for t in input])
        assert_close(output, reference)

    def test_max_pool3d(self, device, float_dtype):
        input = NT(
            [
                torch.arange(8, device=device, dtype=float_dtype).view(1, 1, 2, 2, 2),
                torch.ones(1, 1, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.max_pool3d(input, kernel_size=2)
        reference = torch.stack([F.max_pool3d(t, kernel_size=2) for t in input])
        assert_close(output, reference)


class TestMaxPoolWithIndices:

    def test_max_pool1d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(1, 7, dtype=float_dtype, device=device).view(1, 1, 6),
                torch.ones(1, 1, 6, device=device, dtype=float_dtype),
            ]
        )
        output, idx = F.max_pool1d_with_indices(nt, kernel_size=2, stride=2)
        reference_output, reference_idx = zip(
            *[F.max_pool1d(t, kernel_size=2, stride=2, return_indices=True) for t in nt]
        )
        assert_close(output, torch.stack(reference_output))
        assert_close(idx, torch.stack(reference_idx))

    def test_max_pool2d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(16, dtype=float_dtype, device=device).view(1, 1, 4, 4),
                torch.arange(16, 32, dtype=float_dtype, device=device).view(1, 1, 4, 4),
            ]
        )
        output, idx = F.max_pool2d_with_indices(nt, kernel_size=2, stride=2)
        reference_output, reference_idx = zip(
            *[F.max_pool2d(t, kernel_size=2, stride=2, return_indices=True) for t in nt]
        )
        assert_close(output, torch.stack(reference_output), atol=1e-6, rtol=1e-6)
        assert_close(idx, torch.stack(reference_idx))

    def test_max_pool3d_with_indices(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(8, dtype=float_dtype, device=device).view(1, 1, 2, 2, 2),
                torch.ones(1, 1, 2, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output, idx = F.max_pool3d_with_indices(nt, kernel_size=2)
        reference_output, reference_idx = zip(*[F.max_pool3d(t, kernel_size=2, return_indices=True) for t in nt])
        assert_close(output, torch.stack(reference_output))
        assert_close(idx, torch.stack(reference_idx))


class TestMaxUnpool:

    def test_max_unpool1d_nested_indices(self):
        orig = [
            torch.arange(1, 5, dtype=torch.float32).reshape(1, 1, 4),
            torch.arange(5, 9, dtype=torch.float32).reshape(1, 1, 4),
        ]
        pooled_indices = [F.max_pool1d(t, kernel_size=2, stride=2, return_indices=True) for t in orig]
        pooled = [p[0] for p in pooled_indices]
        indices = [p[1] for p in pooled_indices]
        pooled_nt = NT(pooled)
        indices_nt = NT(indices)
        unpooled = F.max_unpool1d(pooled_nt, indices_nt, kernel_size=2, stride=2, output_size=orig[0].shape)
        reference = torch.stack(
            [
                F.max_unpool1d(pooled[i], indices[i], kernel_size=2, stride=2, output_size=orig[i].shape)
                for i in range(2)
            ]
        )
        assert_close(unpooled, reference)

    def test_max_unpool1d_tensor_indices(self):
        orig = torch.arange(1, 5, dtype=torch.float32).reshape(1, 1, 4)
        pooled, idx = F.max_pool1d(orig, kernel_size=2, stride=2, return_indices=True)
        pooled_nt = NT([pooled])
        unpooled = F.max_unpool1d(pooled_nt, idx, kernel_size=2, stride=2, output_size=orig.shape)
        reference = F.max_unpool1d(pooled, idx, kernel_size=2, stride=2, output_size=orig.shape)
        reference = NT([reference], **reference_options(unpooled))
        assert_close(unpooled, reference)

    def test_max_unpool2d_nested_indices(self):
        orig = [
            torch.arange(1, 10, dtype=torch.float32).view(1, 1, 3, 3),
            torch.arange(10, 19, dtype=torch.float32).view(1, 1, 3, 3),
        ]
        pooled_indices = [F.max_pool2d(t, kernel_size=2, stride=1, return_indices=True) for t in orig]
        pooled = [p[0] for p in pooled_indices]
        indices = [p[1] for p in pooled_indices]
        pooled_nt = NT(pooled)
        indices_nt = NT(indices)
        unpooled = F.max_unpool2d(pooled_nt, indices_nt, kernel_size=2, stride=1, output_size=orig[0].shape)
        reference = torch.stack(
            [
                F.max_unpool2d(pooled[i], indices[i], kernel_size=2, stride=1, output_size=orig[i].shape)
                for i in range(2)
            ]
        )
        assert_close(unpooled, reference)

    def test_max_unpool2d_tensor_indices(self):
        orig = torch.arange(1, 10, dtype=torch.float32).view(1, 1, 3, 3)
        pooled, idx = F.max_pool2d(orig, kernel_size=2, stride=1, return_indices=True)
        pooled_nt = NT([pooled])
        unpooled = F.max_unpool2d(pooled_nt, idx, kernel_size=2, stride=1, output_size=orig.shape)
        reference = F.max_unpool2d(pooled, idx, kernel_size=2, stride=1, output_size=orig.shape)
        reference = NT([reference], **reference_options(unpooled))
        assert_close(unpooled, reference)

    def test_max_unpool3d_nested_indices(self):
        orig = [
            torch.arange(1, 9, dtype=torch.float32).view(1, 1, 2, 2, 2),
            torch.arange(9, 17, dtype=torch.float32).view(1, 1, 2, 2, 2),
        ]
        pooled_indices = [F.max_pool3d(t, kernel_size=2, return_indices=True) for t in orig]
        pooled = [p[0] for p in pooled_indices]
        indices = [p[1] for p in pooled_indices]
        pooled_nt = NT(pooled)
        indices_nt = NT(indices)
        unpooled = F.max_unpool3d(pooled_nt, indices_nt, kernel_size=2, output_size=orig[0].shape)
        reference = torch.stack(
            [F.max_unpool3d(pooled[i], indices[i], kernel_size=2, output_size=orig[i].shape) for i in range(2)]
        )
        assert_close(unpooled, reference)

    def test_max_unpool3d_tensor_indices(self):
        orig = torch.arange(1, 9, dtype=torch.float32).view(1, 1, 2, 2, 2)
        pooled, idx = F.max_pool3d(orig, kernel_size=2, return_indices=True)
        pooled_nt = NT([pooled])
        unpooled = F.max_unpool3d(pooled_nt, idx, kernel_size=2, output_size=orig.shape)
        reference = F.max_unpool3d(pooled, idx, kernel_size=2, output_size=orig.shape)
        reference = NT([reference], **reference_options(unpooled))
        assert_close(unpooled, reference)


class TestModuleIntegration:

    def test_conv2d_module(self, device, float_dtype):
        input = nested_rand([(5, 7, 8), (11, 13, 8)], device, float_dtype).permute(0, 3, 1, 2)
        layer = nn.Conv2d(input.shape[1], 4, kernel_size=2, padding=1).to(device=device, dtype=float_dtype)
        reference_layer = nn.Conv2d(input.shape[1], 4, kernel_size=2, padding=1).to(device=device, dtype=float_dtype)
        reference_layer.load_state_dict(layer.state_dict())

        output = layer(input)
        reference_storage = [reference_layer(t.unsqueeze(0)).squeeze(0) for t in input]
        reference = NT(reference_storage, **reference_options(input))
        atol, rtol = TestConv._tolerances(device, float_dtype)
        assert_close(output, reference, atol=atol, rtol=rtol)

        output.sum().backward()
        sum(part.sum() for part in reference_storage).backward()
        assert_close(layer.weight.grad, reference_layer.weight.grad, atol=atol, rtol=max(rtol, 1e-2))
        assert_close(layer.bias.grad, reference_layer.bias.grad, atol=atol, rtol=max(rtol, 1e-2))

    def test_linear_module(self, device, float_dtype):
        input = nested_rand([(3, 5), (2, 5)], device, float_dtype)
        layer = nn.Linear(input.shape[-1], 3).to(device=device, dtype=float_dtype)
        reference_layer = nn.Linear(input.shape[-1], 3).to(device=device, dtype=float_dtype)
        reference_layer.load_state_dict(layer.state_dict())

        output = layer(input)
        reference = [reference_layer(element) for element in input]
        assert [element.shape for element in output] == [element.shape for element in reference]
        for actual, expected in zip(output, reference):
            assert_close(actual, expected)

        sum(element.sum() for element in output).backward()
        # d(sum(y))/dW is the input column sum. Per-element half-precision
        # gradients round before accumulation and are not an exact oracle.
        columns = torch.cat([element.detach().cpu().double() for element in input]).T.tolist()
        expected_weight = layer.weight.new_tensor([math.fsum(column) for column in columns])
        assert_close(layer.weight.grad, expected_weight.expand_as(layer.weight))
        assert_close(layer.bias.grad, torch.full_like(layer.bias, sum(len(element) for element in input)))

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile not available")
    def test_compiled_linear_derivatives(self, device):
        layer = nn.Linear(3, 4).to(device)
        reference_layer = nn.Linear(3, 4).to(device)
        reference_layer.load_state_dict(layer.state_dict())
        compiled = torch.compile(layer, backend="aot_eager", fullgraph=True, dynamic=True)

        for lengths in ((2, 4), (3, 1, 5)):
            elements = [torch.randn(length, 3, device=device, requires_grad=True) for length in lengths]
            reference_elements = [element.detach().clone().requires_grad_() for element in elements]

            output = compiled(NT(elements, ragged_dims=(0,))).values()
            reference = torch.cat([reference_layer(element) for element in reference_elements])
            assert_close(output, reference)

            output.square().sum().backward()
            reference.square().sum().backward()

            for actual, expected in zip(elements, reference_elements, strict=True):
                assert_close(actual.grad, expected.grad)
            assert_close(layer.weight.grad, reference_layer.weight.grad)
            assert_close(layer.bias.grad, reference_layer.bias.grad)

            layer.zero_grad(set_to_none=True)
            reference_layer.zero_grad(set_to_none=True)

    @pytest.mark.parametrize(
        "module_factory",
        [
            pytest.param(lambda: nn.RNN(8, 16, batch_first=True), id="rnn"),
            pytest.param(lambda: nn.GRU(8, 16, batch_first=True), id="gru"),
            pytest.param(lambda: nn.LSTM(8, 16, num_layers=2, bidirectional=True, batch_first=True), id="lstm"),
        ],
    )
    def test_recurrent_module(self, device, module_factory):
        # This comparison asks for float32 accuracy, including inside cuDNN.
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, allow_tf32=False):
            dtype = torch.float32
            elements = [torch.randn(length, 8, device=device, dtype=dtype) for length in (4, 7, 5)]
            nested = NT([t.clone() for t in elements])
            module = module_factory().to(device=device, dtype=dtype).eval()

            with torch.no_grad():
                output = module(nested)[0]
                reference = NT([module(t.unsqueeze(0))[0].squeeze(0) for t in elements], **reference_options(nested))

            assert_close(output, reference, atol=1e-4, rtol=1e-4)
            if isinstance(module, nn.RNN):
                weight_ih = module.weight_ih_l0.detach().cpu().double()
                weight_hh = module.weight_hh_l0.detach().cpu().double()
                bias_ih = module.bias_ih_l0.detach().cpu().double()
                bias_hh = module.bias_hh_l0.detach().cpu().double()
                for actual, element in zip(output, elements, strict=True):
                    hidden = torch.zeros(module.hidden_size, dtype=torch.float64)
                    expected = []
                    for step in element.cpu().double():
                        hidden = torch.tanh(weight_ih @ step + bias_ih + weight_hh @ hidden + bias_hh)
                        expected.append(hidden)
                    assert_close(actual.cpu().double(), torch.stack(expected), atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("module_type", [nn.RNN, nn.GRU, nn.LSTM])
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_recurrent_training(self, device, module_type, batch_first):
        from torch.nn.utils.rnn import pack_sequence, unpack_sequence

        parts = [torch.randn(length, 3, device=device, requires_grad=True) for length in (3, 5, 2)]
        references = [part.detach().clone().requires_grad_() for part in parts]
        module = module_type(3, 4, num_layers=2, bidirectional=True, dropout=0.25, batch_first=batch_first).to(device)
        reference_module = deepcopy(module)
        states = [
            torch.randn(4, 3, 4, device=device, requires_grad=True) for _ in range(2 if module_type is nn.LSTM else 1)
        ]
        reference_states = [state.detach().clone().requires_grad_() for state in states]
        initial = tuple(states) if module_type is nn.LSTM else states[0]
        reference_initial = tuple(reference_states) if module_type is nn.LSTM else reference_states[0]

        torch.manual_seed(1234)
        output, hidden = module(NT(parts, batch_first=batch_first), initial)
        next_random = torch.rand(3, device=device)
        torch.manual_seed(1234)
        expected, expected_hidden = reference_module(pack_sequence(references, enforce_sorted=False), reference_initial)
        assert_close(next_random, torch.rand(3, device=device))
        expected_parts = unpack_sequence(expected)
        output_parts = output.unbind(0 if batch_first else 1)
        assert_close(output_parts, expected_parts, atol=1e-5, rtol=1e-4)
        hidden = hidden if module_type is nn.LSTM else (hidden,)
        expected_hidden = expected_hidden if module_type is nn.LSTM else (expected_hidden,)
        assert_close(hidden, expected_hidden, atol=1e-5, rtol=1e-4)
        loss = sum(part.square().sum() for part in output_parts) + sum(state.square().sum() for state in hidden)
        expected_loss = sum(part.square().sum() for part in expected_parts) + sum(
            state.square().sum() for state in expected_hidden
        )
        gradients = torch.autograd.grad(loss, (*parts, *states, *module.parameters()))
        expected_gradients = torch.autograd.grad(
            expected_loss, (*references, *reference_states, *reference_module.parameters())
        )
        assert_close(gradients, expected_gradients, atol=1e-5, rtol=1e-4)

    def test_lstm_state(self, device):
        dtype = torch.float32
        elements = [torch.randn(length, 8, device=device, dtype=dtype) for length in (4, 7, 5)]
        nested = NT([t.clone() for t in elements])
        module = nn.LSTM(8, 16, batch_first=True).to(device=device, dtype=dtype).eval()

        with torch.no_grad():
            _, (h_n, c_n) = module(nested)
            states = [module(t.unsqueeze(0))[1] for t in elements]

        assert_close(h_n, torch.cat([state[0] for state in states], dim=1), atol=1e-4, rtol=1e-4)
        assert_close(c_n, torch.cat([state[1] for state in states], dim=1), atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_recurrent_empty(self, device, batch_first):
        dtype = torch.float32
        elements = [torch.randn(0, 8, device=device, dtype=dtype), torch.randn(3, 8, device=device, dtype=dtype)]
        nested = NT([t.clone() for t in elements], batch_first=batch_first)
        module = nn.GRU(8, 16, batch_first=batch_first).to(device=device, dtype=dtype).eval()
        batch_axis = 0 if batch_first else 1

        with torch.no_grad():
            output, hidden = module(nested)
            reference = module(elements[1].unsqueeze(batch_axis))[0].squeeze(batch_axis)

        parts = output.unbind(batch_axis)
        assert [tuple(t.shape) for t in parts] == [(0, 16), (3, 16)]
        assert_close(parts[1], reference, atol=1e-4, rtol=1e-4)
        assert hidden.shape == (1, 2, 16)

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_recurrent_all_empty(self, device, batch_first):
        dtype = torch.float32
        nested = NT([torch.randn(0, 8, device=device, dtype=dtype) for _ in range(2)], batch_first=batch_first)
        module = nn.GRU(8, 16, batch_first=batch_first).to(device=device, dtype=dtype).eval()

        with torch.no_grad():
            output, hidden = module(nested)

        assert [tuple(t.shape) for t in output.unbind(0 if batch_first else 1)] == [(0, 16), (0, 16)]
        assert hidden.shape == (1, 2, 16)


class TestMultiHeadAttentionForward:

    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("dropout", [0.0, 0.1])
    def test_packed_projection_gradients(self, device, backend, batch_first, dropout):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 CUDA attention")
        torch.compiler.reset()
        model = nn.MultiheadAttention(
            32, 4, dropout=dropout, batch_first=batch_first, device=device, dtype=torch.bfloat16
        )
        reference = deepcopy(model)
        lengths = (3, 3) if dropout else (3, 5)
        parts = [torch.randn(n, 32, device=device, dtype=torch.bfloat16, requires_grad=True) for n in lengths]
        references = [part.detach().clone().requires_grad_() for part in parts]

        def attention(source):
            return model(source, source, source, need_weights=False, is_causal=True)[0]

        run = attention if backend is None else torch.compile(attention, backend=backend, fullgraph=True)
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                torch.cuda.manual_seed(12)
                output = run(NT(parts, ragged_dims=(0,), batch_first=batch_first))
                state = torch.cuda.get_rng_state()
                torch.cuda.manual_seed(12)
                if dropout:
                    batch = torch.stack(references, dim=0 if batch_first else 1)
                    mask = torch.ones(3, 3, dtype=torch.bool, device=device).triu(1)
                    expected = reference(batch, batch, batch, need_weights=False, attn_mask=mask, is_causal=True)[0]
                    expected_values = (expected if batch_first else expected.transpose(0, 1)).reshape(-1, 32)
                    assert_close(torch.cuda.get_rng_state(), state)
                else:
                    expected = []
                    for part in references:
                        batch = part.unsqueeze(0 if batch_first else 1)
                        mask = torch.ones(part.shape[0], part.shape[0], dtype=torch.bool, device=device).triu(1)
                        expected.append(
                            reference(batch, batch, batch, need_weights=False, attn_mask=mask, is_causal=True)[
                                0
                            ].squeeze(0 if batch_first else 1)
                        )
                    expected_values = torch.cat(expected)
            assert_close(output.values(), expected_values, atol=0.03, rtol=0.03)
            assert_close(
                torch.autograd.grad(output.values().float().square().sum(), (*parts, *model.parameters())),
                torch.autograd.grad(expected_values.float().square().sum(), (*references, *reference.parameters())),
                atol=0.03,
                rtol=0.03,
            )
        finally:
            torch.compiler.reset()

    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("empty_query", [False, True])
    def test_dynamic_empty(self, device, backend, empty_query):
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 CUDA attention")
        torch.compiler.reset()
        model = nn.MultiheadAttention(16, 2, dropout=0.0, batch_first=True, device=device, dtype=torch.bfloat16)
        reference = deepcopy(model)

        def attention(query, key):
            if empty_query:
                query = query[:, 1:, :]
            else:
                key = key[:, 1:, :]
            return model(query, key, key, need_weights=False)[0]

        run = torch.compile(attention, backend=backend, dynamic=True, fullgraph=True)
        for lengths in ((4, 6), (0, 1)):
            query_lengths, key_lengths = (lengths, (3, 5)) if empty_query else ((3, 5), lengths)
            query = [torch.randn(n, 16, device=device, dtype=torch.bfloat16, requires_grad=True) for n in query_lengths]
            key = [torch.randn(n, 16, device=device, dtype=torch.bfloat16, requires_grad=True) for n in key_lengths]
            query_ref = [part.detach().clone().requires_grad_() for part in query]
            key_ref = [part.detach().clone().requires_grad_() for part in key]
            output = run(NT(query, ragged_dims=(0,)), NT(key, ragged_dims=(0,)))
            expected = []
            for q, k in zip(query_ref, key_ref):
                q = q[1:] if empty_query else q
                k = k if empty_query else k[1:]
                expected.append(reference(q.unsqueeze(0), k.unsqueeze(0), k.unsqueeze(0), need_weights=False)[0][0])
            torch.testing.assert_close(output.unbind(), expected, atol=0.03, rtol=0.03)
            torch.testing.assert_close(
                torch.autograd.grad(output.values().float().square().sum(), (*query, *key, *model.parameters())),
                torch.autograd.grad(
                    sum(part.float().square().sum() for part in expected),
                    (*query_ref, *key_ref, *reference.parameters()),
                ),
                atol=0.03,
                rtol=0.03,
            )

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("need_weights", [True, False])
    def test_dense_query_ragged_key_value(self, device, batch_first, need_weights):
        torch.manual_seed(42)
        model = nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=batch_first).to(device).train()
        reference = deepcopy(model)
        shape = (2, 3, 8) if batch_first else (3, 2, 8)
        query = torch.randn(shape, device=device, requires_grad=True)
        query_ref = query.detach().clone().requires_grad_()
        key = [torch.randn(n, 8, device=device, requires_grad=True) for n in (4, 6)]
        value = [torch.randn(n, 8, device=device, requires_grad=True) for n in (4, 6)]
        key_ref = [part.detach().clone().requires_grad_() for part in key]
        value_ref = [part.detach().clone().requires_grad_() for part in value]
        nested_key = NT(key, ragged_dims=(0,), batch_first=batch_first)
        nested_value = NT(value, ragged_dims=(0,), batch_first=batch_first)
        attention_mask = torch.zeros((3, 6), dtype=torch.bool, device=device)
        attention_mask[0, 0] = True
        actual, weights = model(query, nested_key, nested_value, need_weights=need_weights, attn_mask=attention_mask)
        padded_key = torch.nn.utils.rnn.pad_sequence(key_ref, batch_first=batch_first)
        padded_value = torch.nn.utils.rnn.pad_sequence(value_ref, batch_first=batch_first)
        padding = torch.arange(6, device=device)[None, :] >= torch.tensor([4, 6], device=device)[:, None]
        expected, expected_weights = reference(
            query_ref,
            padded_key,
            padded_value,
            need_weights=need_weights,
            attn_mask=attention_mask,
            key_padding_mask=padding,
        )
        assert type(actual) is torch.Tensor
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        if need_weights:
            torch.testing.assert_close(weights, expected_weights, atol=1e-5, rtol=1e-5)
        else:
            assert weights is None
        actual_inputs = (query, *key, *value, *model.parameters())
        expected_inputs = (query_ref, *key_ref, *value_ref, *reference.parameters())
        actual_grad = torch.autograd.grad(actual.square().sum(), actual_inputs)
        expected_grad = torch.autograd.grad(expected.square().sum(), expected_inputs)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("nested_query", [False, True])
    @pytest.mark.parametrize("empty_query", [False, True])
    @pytest.mark.parametrize("need_weights", [False, True])
    def test_empty_attention_gradients(self, device, nested_query, empty_query, need_weights):
        model = nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=True).to(device).train()
        reference = deepcopy(model)
        query_length = 0 if empty_query else 3
        key_lengths = (4, 6) if empty_query else (0, 0)
        query = [torch.randn(query_length, 8, device=device, requires_grad=True) for _ in range(2)]
        key = [torch.randn(n, 8, device=device, requires_grad=True) for n in key_lengths]
        query_ref = [part.detach().clone().requires_grad_() for part in query]
        key_ref = [part.detach().clone().requires_grad_() for part in key]
        query_input = NT(query, ragged_dims=(0,)) if nested_query else torch.stack(query)
        nested_key = NT(key, ragged_dims=(0,))
        actual, weights = model(query_input, nested_key, nested_key, need_weights=need_weights)
        if nested_query:
            actual = actual.values().reshape(2, query_length, 8)
        padded_key = torch.nn.utils.rnn.pad_sequence(key_ref, batch_first=True)
        padding = (
            torch.arange(max(key_lengths), device=device)[None, :] >= torch.tensor(key_lengths, device=device)[:, None]
            if max(key_lengths)
            else None
        )
        expected, expected_weights = reference(
            torch.stack(query_ref), padded_key, padded_key, need_weights=need_weights, key_padding_mask=padding
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        if need_weights:
            torch.testing.assert_close(weights, expected_weights, atol=1e-5, rtol=1e-5)
        else:
            assert weights is None
        actual_grad = torch.autograd.grad(actual.sum(), (*query, *key, *model.parameters()))
        expected_grad = torch.autograd.grad(expected.sum(), (*query_ref, *key_ref, *reference.parameters()))
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("cross", [False, True])
    def test_mixed_empty_keys(self, device, cross):
        model = nn.MultiheadAttention(4, 2, batch_first=True, device=device)
        with torch.no_grad():
            model.out_proj.bias.fill_(0.25)
        keys = [torch.randn(n, 4, device=device, requires_grad=True) for n in (0, 3)]
        queries = [torch.randn(2, 4, device=device, requires_grad=True) for _ in keys] if cross else keys
        key = NT(keys)
        query = NT(queries, ragged_dims=(0,)) if cross else key
        output, weights = model(query, key, key)
        reference = [model(q[None], k[None], k[None]) for q, k in zip(queries, keys)]
        expected = tuple(result[0] for result, _ in reference)
        torch.testing.assert_close(output.unbind(), expected)
        torch.testing.assert_close(weights[0], torch.zeros_like(weights[0]))
        torch.testing.assert_close(weights[1], reference[1][1][0])
        inputs = (*keys, *(queries if cross else ()), *model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), inputs),
            torch.autograd.grad(sum(part.square().sum() for part in expected), inputs),
        )

    @pytest.mark.parametrize("per_head", [False, True])
    def test_padded_query_gradients(self, device, per_head):
        model = nn.MultiheadAttention(4, 2, batch_first=True, device=device)
        parts = [torch.randn(n, 4, device=device, requires_grad=True) for n in (0, 1, 2)]
        source = NT(parts)
        mask = ~torch.eye(2, dtype=torch.bool, device=device)
        attn_mask = mask.expand(len(parts) * model.num_heads, -1, -1) if per_head else mask
        output, weights = model(source, source, source, attn_mask=attn_mask, average_attn_weights=not per_head)
        expected = tuple(model(x, x, x, attn_mask=mask[: len(x), : len(x)])[0] for x in parts)
        torch.testing.assert_close(output.unbind(), expected)
        torch.testing.assert_close(weights[1, ..., 1, :], torch.zeros_like(weights[1, ..., 1, :]))
        inputs = (*parts, *model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), inputs),
            torch.autograd.grad(sum(x.square().sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("need_weights", [False, True])
    def test_nonfinite_padding(self, device, need_weights):
        model = nn.MultiheadAttention(4, 2, batch_first=True, device=device)
        parts = [torch.randn(n, 4, device=device, requires_grad=True) for n in (1, 2)]
        source = NT(parts, padding_value=torch.nan)
        mask = torch.zeros(4, 2, 2, device=device)
        mask[:2, 1, :] = torch.nan
        mask[:2, :, 1] = torch.inf
        mask.requires_grad_()
        output, _ = model(source, source, source, attn_mask=mask, need_weights=need_weights)
        expected = tuple(
            model(x, x, x, attn_mask=m[:, : len(x), : len(x)], need_weights=need_weights)[0]
            for x, m in zip(parts, mask.chunk(2))
        )
        torch.testing.assert_close(output.unbind(), expected)
        inputs = (*parts, mask, *model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs),
            torch.autograd.grad(sum(x.sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_dense_query_empty_batch(self, device, batch_first):
        model = nn.MultiheadAttention(8, 2, batch_first=batch_first).to(device).train()
        key = NT.from_packed(
            torch.empty((0, 8), device=device),
            torch.tensor([0]),
            torch.empty((0, 2), dtype=torch.long),
            ragged_dims=(0,),
            batch_first=batch_first,
            outer_size=(0, 0, 8),
            validate=False,
        )
        shape = (0, 3, 8) if batch_first else (3, 0, 8)
        query = torch.empty(shape, device=device, requires_grad=True)
        with pytest.raises(NotImplementedError, match="empty batch"):
            model(query, key, key, need_weights=False)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("cross_attention", [False, True])
    @pytest.mark.parametrize("checkpointed", [False, True])
    def test_mha_values_and_gradients(self, device, batch_first, cross_attention, checkpointed):
        from torch.utils.checkpoint import checkpoint

        model = nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=batch_first).to(device).train()
        reference = deepcopy(model)
        query = [torch.randn(length, 8, device=device, requires_grad=True) for length in (3, 5)]
        query_ref = [part.detach().clone().requires_grad_() for part in query]
        key = (
            [torch.randn(length, 8, device=device, requires_grad=True) for length in (4, 6)]
            if cross_attention
            else query
        )
        key_ref = [part.detach().clone().requires_grad_() for part in key] if cross_attention else query_ref
        nested_query = NT(query, ragged_dims=(0,), batch_first=batch_first)
        nested_key = NT(key, ragged_dims=(0,), batch_first=batch_first) if cross_attention else nested_query

        def attention(q, k):
            return model(q, k, k, need_weights=False)[0]

        actual = (
            checkpoint(attention, nested_query, nested_key, use_reentrant=False)
            if checkpointed
            else attention(nested_query, nested_key)
        )
        dense_query = torch.nn.utils.rnn.pad_sequence(query_ref, batch_first=batch_first)
        dense_key = (
            torch.nn.utils.rnn.pad_sequence(key_ref, batch_first=batch_first) if cross_attention else dense_query
        )
        key_lengths = (4, 6) if cross_attention else (3, 5)
        padding = torch.arange(max(key_lengths), device=device).unsqueeze(0) >= torch.tensor(
            key_lengths, device=device
        ).unsqueeze(1)
        expected = reference(dense_query, dense_key, dense_key, key_padding_mask=padding, need_weights=False)[0]
        expected = expected if batch_first else expected.transpose(0, 1)
        expected_values = torch.cat([expected[i, :length] for i, length in enumerate((3, 5))])
        torch.testing.assert_close(actual.values(), expected_values, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(expected_values)
        actual_inputs = (*query, *key, *model.parameters()) if cross_attention else (*query, *model.parameters())
        expected_inputs = (
            (*query_ref, *key_ref, *reference.parameters())
            if cross_attention
            else (*query_ref, *reference.parameters())
        )
        torch.testing.assert_close(
            torch.autograd.grad((actual.values() * probe).sum(), actual_inputs),
            torch.autograd.grad((expected_values * probe).sum(), expected_inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_batch_axis_errors(self):
        embed_dim = 4
        num_heads = 2
        query = NestedTensor([torch.randn(3, embed_dim), torch.randn(2, embed_dim)], batch_first=True)
        key = NestedTensor([torch.randn(3, embed_dim), torch.randn(2, embed_dim)], batch_first=False)
        weight = torch.randn(3 * embed_dim, embed_dim)
        bias = torch.randn(3 * embed_dim)
        out_weight = torch.randn(embed_dim, embed_dim)
        out_bias = torch.randn(embed_dim)

        with pytest.raises(ValueError, match="batch_first mismatch between query and key"):
            F.multi_head_attention_forward(
                query,
                key,
                key,
                embed_dim,
                num_heads,
                weight,
                bias,
                None,
                None,
                False,
                0.0,
                out_weight,
                out_bias,
                training=False,
                need_weights=False,
            )

    def test_query_batch_mismatch(self):
        tensor_query = torch.randn(2, 3, 4)
        nested_key = NestedTensor([torch.randn(3, 4)])
        with pytest.raises(ValueError, match="batch lengths"):
            F.multi_head_attention_forward(
                tensor_query,
                nested_key,
                nested_key,
                4,
                1,
                torch.randn(12, 4),
                torch.randn(12),
                None,
                None,
                False,
                0.0,
                torch.randn(4, 4),
                torch.randn(4),
            )

    def test_nonleading_batch(self, device, float_dtype):
        embed_dim = 4
        num_heads = 2
        lengths = [2, 3]
        data = [torch.randn(length, embed_dim, device=device, dtype=float_dtype) for length in lengths]
        query = NT(data, batch_first=False)

        module = nn.MultiheadAttention(embed_dim, num_heads, batch_first=False, dropout=0.0).to(
            device=device, dtype=float_dtype
        )

        key_padding_mask = (~query.mask).transpose(0, 1)
        reference, _ = module(query.tensor, query.tensor, query.tensor, key_padding_mask=key_padding_mask)

        output, weights = F.multi_head_attention_forward(
            query,
            query,
            query,
            embed_dim,
            num_heads,
            module.in_proj_weight,
            module.in_proj_bias,
            module.bias_k,
            module.bias_v,
            False,
            0.0,
            module.out_proj.weight,
            module.out_proj.bias,
            training=False,
            need_weights=False,
        )

        assert weights is None
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-6, 1e-6),
            fp16=(1e-3, 1e-3),
            bf16=(5e-3, 5e-3),
        )
        assert_close(output, reference, atol=atol, rtol=rtol)

    def test_multi_head_attention_cross_attention(self):
        torch.manual_seed(1016)
        embed_dim = 4
        num_heads = 2
        mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.0)
        query = NestedTensor([torch.randn(2, embed_dim), torch.randn(1, embed_dim)])
        key = NestedTensor([torch.randn(3, embed_dim), torch.randn(2, embed_dim)])
        output, weights = F.multi_head_attention_forward(
            query,
            key,
            key,
            embed_dim,
            num_heads,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.bias_k,
            mha.bias_v,
            mha.add_zero_attn,
            mha.dropout,
            mha.out_proj.weight,
            mha.out_proj.bias,
            training=mha.training,
            key_padding_mask=None,
            need_weights=False,
            attn_mask=None,
            use_separate_proj_weight=False,
            q_proj_weight=None,
            k_proj_weight=None,
            v_proj_weight=None,
            static_k=None,
            static_v=None,
            average_attn_weights=True,
            is_causal=False,
        )
        reference, _ = mha(query.tensor, key.tensor, key.tensor, key_padding_mask=~key.mask, need_weights=False)
        reference = reference.masked_fill(~query.mask.unsqueeze(-1), 0)
        assert weights is None
        assert_close(output, reference, atol=1e-5)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("key_length", [4, 6])
    @pytest.mark.parametrize("masked", [False, True])
    def test_mha_dense_keys(self, device, batch_first, key_length, masked):
        model = nn.MultiheadAttention(8, 2, batch_first=batch_first, dropout=0.0).to(device)
        reference = deepcopy(model)
        parts = [torch.randn(length, 8, device=device, requires_grad=True) for length in (2, 4)]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(0,), batch_first=batch_first)
        dense_query = torch.nn.utils.rnn.pad_sequence(references, batch_first=batch_first)
        key_shape = (2, key_length, 8) if batch_first else (key_length, 2, 8)
        key = torch.randn(key_shape, device=device, requires_grad=True)
        key_ref = key.detach().clone().requires_grad_()
        padding = torch.zeros(2, key_length, device=device, dtype=torch.bool) if masked else None
        if masked:
            padding[0, -1] = True

        output, weights = model(source, key, key, key_padding_mask=padding, need_weights=False)
        expected, _ = reference(dense_query, key_ref, key_ref, key_padding_mask=padding, need_weights=False)
        expected = expected if batch_first else expected.transpose(0, 1)
        expected_values = torch.cat([expected[index, :length] for index, length in enumerate((2, 4))])
        assert weights is None
        torch.testing.assert_close(output.values(), expected_values, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(expected_values)
        torch.testing.assert_close(
            torch.autograd.grad((output.values() * probe).sum(), (*parts, key, *model.parameters())),
            torch.autograd.grad((expected_values * probe).sum(), (*references, key_ref, *reference.parameters())),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_custom_mask_value(self):
        torch.manual_seed(1016)
        embed_dim = 4
        num_heads = 2
        mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.0)
        query = NestedTensor(
            [torch.randn(2, embed_dim), torch.randn(1, embed_dim)],
            mask_value=True,
        )
        key = NestedTensor(
            [torch.randn(3, embed_dim), torch.randn(1, embed_dim)],
            mask_value=True,
        )
        output, weights = F.multi_head_attention_forward(
            query,
            key,
            key,
            embed_dim,
            num_heads,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.bias_k,
            mha.bias_v,
            mha.add_zero_attn,
            mha.dropout,
            mha.out_proj.weight,
            mha.out_proj.bias,
            training=mha.training,
            key_padding_mask=None,
            need_weights=False,
            attn_mask=None,
            use_separate_proj_weight=False,
            q_proj_weight=None,
            k_proj_weight=None,
            v_proj_weight=None,
            static_k=None,
            static_v=None,
            average_attn_weights=True,
            is_causal=False,
        )
        reference, _ = mha(query.tensor, key.tensor, key.tensor, key_padding_mask=key.mask, need_weights=False)
        reference = reference.masked_fill(query.mask.unsqueeze(-1), 0)
        assert weights is None
        assert_close(output, reference, atol=1e-5)

    def test_multi_head_attention_forward(self):
        torch.manual_seed(1016)
        embed_dim = 4
        num_heads = 2
        mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.0)
        input = NestedTensor([torch.randn(3, embed_dim), torch.randn(2, embed_dim)])
        attn_output, attn_weights = F.multi_head_attention_forward(
            input,
            input,
            input,
            embed_dim,
            num_heads,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.bias_k,
            mha.bias_v,
            mha.add_zero_attn,
            mha.dropout,
            mha.out_proj.weight,
            mha.out_proj.bias,
            training=mha.training,
            key_padding_mask=None,
            need_weights=False,
            attn_mask=None,
            use_separate_proj_weight=False,
            q_proj_weight=None,
            k_proj_weight=None,
            v_proj_weight=None,
            static_k=None,
            static_v=None,
            average_attn_weights=True,
            is_causal=False,
        )
        reference, _ = mha(input.tensor, input.tensor, input.tensor, key_padding_mask=~input.mask, need_weights=False)
        reference = reference.masked_fill(~input.mask.unsqueeze(-1), 0)
        assert attn_weights is None
        assert_close(attn_output, reference, atol=1e-5)

    def test_padding_tokens(self, device, float_dtype):
        embed_dim = 1
        num_heads = 1
        mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=False, dropout=0.0).to(
            device=device, dtype=float_dtype
        )

        seq1 = torch.tensor([[1.0], [0.5]], device=device, dtype=float_dtype)
        seq2 = torch.tensor([[2.0]], device=device, dtype=float_dtype)
        nested = NestedTensor([seq1, seq2], padding_value=10.0, dtype=float_dtype, device=device)

        qkv = nested.tensor.transpose(0, 1)
        key_padding_mask = ~nested.mask

        reference, _ = F.multi_head_attention_forward(
            qkv,
            qkv,
            qkv,
            embed_dim,
            num_heads,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.bias_k,
            mha.bias_v,
            mha.add_zero_attn,
            0.0,
            mha.out_proj.weight,
            mha.out_proj.bias,
            training=mha.training,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            attn_mask=None,
            use_separate_proj_weight=False,
            q_proj_weight=None,
            k_proj_weight=None,
            v_proj_weight=None,
            static_k=None,
            static_v=None,
            average_attn_weights=True,
            is_causal=False,
        )
        reference = reference.transpose(0, 1)
        reference = reference.masked_fill(~nested.mask.unsqueeze(-1), nested.padding_value)

        output, weights = F.multi_head_attention_forward(
            nested,
            nested,
            nested,
            embed_dim,
            num_heads,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.bias_k,
            mha.bias_v,
            mha.add_zero_attn,
            0.0,
            mha.out_proj.weight,
            mha.out_proj.bias,
            training=mha.training,
            key_padding_mask=None,
            need_weights=False,
            attn_mask=None,
            use_separate_proj_weight=False,
            q_proj_weight=None,
            k_proj_weight=None,
            v_proj_weight=None,
            static_k=None,
            static_v=None,
            average_attn_weights=True,
            is_causal=False,
        )

        assert weights is None
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_multi_head_attention_with_weights(self):
        torch.manual_seed(1016)
        embed_dim = 6
        num_heads = 3
        mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.0)
        query = NestedTensor([torch.randn(2, embed_dim), torch.randn(1, embed_dim)])
        output, weights = F.multi_head_attention_forward(
            query,
            query,
            query,
            embed_dim,
            num_heads,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.bias_k,
            mha.bias_v,
            mha.add_zero_attn,
            mha.dropout,
            mha.out_proj.weight,
            mha.out_proj.bias,
            training=mha.training,
            key_padding_mask=None,
            need_weights=True,
            attn_mask=None,
            use_separate_proj_weight=False,
            q_proj_weight=None,
            k_proj_weight=None,
            v_proj_weight=None,
            static_k=None,
            static_v=None,
            average_attn_weights=True,
            is_causal=False,
        )
        reference, reference_weights = mha(
            query.tensor, query.tensor, query.tensor, key_padding_mask=~query.mask, need_weights=True
        )
        reference = reference.masked_fill(~query.mask.unsqueeze(-1), 0)
        assert_close(output, reference, atol=1e-5)
        assert weights.shape[0] == query.tensor.shape[1]

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("length", [3, 12])
    def test_feature_axis_derivatives(self, device, batch_first, length):
        model = nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=batch_first).to(device).train()
        reference = deepcopy(model)
        parts = [torch.randn(length, 8, device=device, requires_grad=True) for _ in range(2)]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(1,), batch_first=batch_first)
        dense = torch.stack(references, dim=0 if batch_first else 1)
        actual = model(source, source, source, need_weights=False)[0]
        expected = reference(dense, dense, dense, need_weights=False)[0]
        actual_values = torch.stack(actual.unbind(0 if batch_first else 1), dim=0 if batch_first else 1)
        torch.testing.assert_close(actual_values, expected, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad((actual_values * probe).sum(), (*parts, *model.parameters())),
            torch.autograd.grad((expected * probe).sum(), (*references, *reference.parameters())),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("add_zero_attn,lengths", [(False, (3, 5)), (True, (3, 5)), (True, (5, 5))])
    def test_causal_mask_derivatives(self, device, batch_first, add_zero_attn, lengths):
        model = (
            nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=batch_first, add_zero_attn=add_zero_attn)
            .to(device)
            .train()
        )
        reference = deepcopy(model)
        parts = [torch.randn(length, 8, device=device, requires_grad=True) for length in lengths]
        references = [part.detach().clone().requires_grad_() for part in parts]
        source = NT(parts, ragged_dims=(0,), batch_first=batch_first)
        padded = torch.nn.utils.rnn.pad_sequence(references, batch_first=batch_first)
        mask = torch.ones(5, 5, device=device, dtype=torch.bool).triu(1)
        padding = torch.arange(5, device=device).unsqueeze(0) >= torch.tensor(lengths, device=device).unsqueeze(1)
        actual = model(source, source, source, attn_mask=mask, is_causal=True, need_weights=False)[0]
        expected = reference(
            padded, padded, padded, key_padding_mask=padding, attn_mask=mask, is_causal=True, need_weights=False
        )[0]
        expected = expected if batch_first else expected.transpose(0, 1)
        expected_values = torch.cat([expected[i, :length] for i, length in enumerate(lengths)])
        torch.testing.assert_close(actual.values(), expected_values, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(expected_values)
        torch.testing.assert_close(
            torch.autograd.grad((actual.values() * probe).sum(), (*parts, *model.parameters())),
            torch.autograd.grad((expected_values * probe).sum(), (*references, *reference.parameters())),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize(("causal", "cross_attention"), [(False, False), (True, False), (False, True)])
    def test_compiled_wrapper_derivatives(self, batch_first, causal, cross_attention):
        if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("BF16 attention requires an Ampere-or-newer GPU")

        model = nn.MultiheadAttention(32, 4, dropout=0.0, batch_first=batch_first).cuda().bfloat16().train()
        reference = deepcopy(model)

        def attention(query, key, mask):
            return model(query, key, key, attn_mask=mask, is_causal=causal, need_weights=False)[0]

        compiled = torch.compile(attention, backend="inductor", fullgraph=True, dynamic=True)
        for lengths in ((3, 5), (4, 7)):
            parts = [torch.randn(n, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True) for n in lengths]
            references = [part.detach().clone().requires_grad_() for part in parts]
            source = NT(parts, ragged_dims=(0,), batch_first=batch_first)
            source_ref = NT(references, ragged_dims=(0,), batch_first=batch_first)
            keys = (
                [torch.randn(n, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True) for n in (6, 8)]
                if cross_attention
                else parts
            )
            key_refs = [part.detach().clone().requires_grad_() for part in keys] if cross_attention else references
            key = NT(keys, ragged_dims=(0,), batch_first=batch_first) if cross_attention else source
            key_ref = NT(key_refs, ragged_dims=(0,), batch_first=batch_first) if cross_attention else source_ref
            mask = torch.ones(max(lengths), max(lengths), dtype=torch.bool, device="cuda").triu(1) if causal else None
            actual = compiled(source, key, mask)
            expected = reference(source_ref, key_ref, key_ref, attn_mask=mask, is_causal=causal, need_weights=False)[0]
            assert actual.batch_first is batch_first
            torch.testing.assert_close(actual.values(), expected.values(), atol=5e-3, rtol=2e-2)
            probe = torch.randn_like(expected.values())
            actual_inputs = (*parts, *keys, *model.parameters()) if cross_attention else (*parts, *model.parameters())
            expected_inputs = (
                (*references, *key_refs, *reference.parameters())
                if cross_attention
                else (*references, *reference.parameters())
            )
            actual_grads = torch.autograd.grad((actual.values().float() * probe.float()).sum(), actual_inputs)
            expected_grads = torch.autograd.grad((expected.values().float() * probe.float()).sum(), expected_inputs)
            torch.testing.assert_close(actual_grads, expected_grads, atol=5e-2, rtol=2e-2)

    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float64])
    def test_structural_padding_mask(self, mask_dtype):
        parts = [torch.randn(length, 4, dtype=torch.float64) for length in (2, 4)]
        model = nn.MultiheadAttention(4, 2, batch_first=True, dtype=torch.float64).eval()
        source = NT(parts, padding_value=13)
        mask = torch.zeros(2, 4, dtype=mask_dtype)
        actual, _ = model(source, source, source, key_padding_mask=mask, need_weights=True)
        for i, (result, part) in enumerate(zip(actual, parts)):
            expected, _ = model(part[None], part[None], part[None], key_padding_mask=mask[i : i + 1, : len(part)])
            torch.testing.assert_close(result, expected[0])


class TestTransformer:

    @pytest.mark.parametrize("backend", ["eager", "aot_eager", "inductor"])
    @pytest.mark.parametrize("training", [True, False], ids=["train", "infer"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
    def test_compile(self, device, backend, training, dtype):
        if device.type != "cuda":
            pytest.skip("Compiled packed attention requires CUDA")
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 attention requires a supported GPU")

        model = (
            nn.Transformer(
                d_model=32,
                nhead=2,
                num_encoder_layers=1,
                num_decoder_layers=1,
                dim_feedforward=64,
                dropout=0.0,
                batch_first=True,
            )
            .to(device=device, dtype=dtype)
            .train(training)
        )
        reference = deepcopy(model)
        value_tolerance = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
        grad_tolerance = (5e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
        torch.compiler.reset()
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
        # Match the compiler's BF16 fusion and accumulation order in the dense reference.
        compiled_reference = torch.compile(reference, backend=backend, fullgraph=True, dynamic=True)
        try:
            lengths = (((3, 5), (2, 4)), ((4, 7), (3, 6)))
            if dtype == torch.float32:
                lengths = (((129, 257), (128, 259)), ((257, 129), (259, 128)))
            for source_lengths, target_lengths in lengths:
                parts = tuple(
                    [torch.randn(length, 32, device=device, dtype=dtype, requires_grad=training) for length in lengths]
                    for lengths in (source_lengths, target_lengths)
                )
                references = tuple([part.detach().clone().requires_grad_(training) for part in side] for side in parts)
                nested = tuple(NT(side) for side in parts)
                with torch.inference_mode(not training):
                    actual = compiled(*nested)
                    expected = [
                        compiled_reference(src.unsqueeze(0), tgt.unsqueeze(0)).squeeze(0)
                        for src, tgt in zip(*references)
                    ]
                torch.testing.assert_close(
                    tuple(actual), tuple(expected), atol=value_tolerance[0], rtol=value_tolerance[1]
                )
                if training:
                    probes = [torch.randn_like(part) for part in expected]
                    torch.testing.assert_close(
                        torch.autograd.grad(
                            (actual.values().float() * torch.cat(probes).float()).sum(),
                            (*parts[0], *parts[1], *model.parameters()),
                        ),
                        torch.autograd.grad(
                            sum((part.float() * probe.float()).sum() for part, probe in zip(expected, probes)),
                            (*references[0], *references[1], *reference.parameters()),
                        ),
                        atol=grad_tolerance[0],
                        rtol=grad_tolerance[1],
                    )
        finally:
            torch.compiler.reset()


class TestBatchNorm:

    @pytest.mark.parametrize(
        ("momentum", "backend", "dtype", "spatial_tail"),
        [
            (0.1, None, torch.float32, ()),
            (None, None, torch.float32, ()),
            (0.1, "aot_eager", torch.float32, ()),
            (0.1, None, torch.bfloat16, ()),
            (0.1, "aot_eager", torch.float32, (2,)),
        ],
    )
    def test_train(self, device, momentum, backend, dtype, spatial_tail):
        torch._dynamo.reset()
        batch_norm = nn.BatchNorm2d if spatial_tail else nn.BatchNorm1d
        module = batch_norm(3, momentum=momentum).to(device)
        with torch.no_grad():
            module.weight.copy_(torch.tensor([0.7, -1.3, 1.8], device=device))
            module.bias.copy_(torch.tensor([0.2, 0.3, -0.4], device=device))
        reference = deepcopy(module)
        operation = module if backend is None else torch.compile(module, backend=backend, fullgraph=True, dynamic=True)
        for step, lengths in enumerate(((1, 4), (3, 3)), 1):
            parts = [
                (torch.randn(3, length, *spatial_tail, device=device, dtype=dtype) + index * 2).requires_grad_()
                for index, length in enumerate(lengths)
            ]
            references = [part.detach().clone().requires_grad_() for part in parts]
            source = NT(parts, ragged_dims=(1,)) if lengths[0] != lengths[1] else NT(parts)
            actual = operation(source)
            expected = reference(torch.cat(references, dim=1).unsqueeze(0)).squeeze(0).split(lengths, dim=1)
            tolerance = 0.03 if dtype == torch.bfloat16 else 2e-5
            torch.testing.assert_close(actual.unbind(), expected, atol=tolerance, rtol=tolerance)
            probes = [torch.randn_like(part) for part in expected]
            torch.testing.assert_close(
                torch.autograd.grad(
                    sum((part * probe).sum() for part, probe in zip(actual, probes)),
                    (*parts, module.weight, module.bias),
                ),
                torch.autograd.grad(
                    sum((part * probe).sum() for part, probe in zip(expected, probes)),
                    (*references, reference.weight, reference.bias),
                ),
                atol=tolerance,
                rtol=tolerance,
            )
            torch.testing.assert_close(module.running_mean, reference.running_mean, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(module.running_var, reference.running_var, atol=2e-5, rtol=2e-5)
            assert module.running_var.dtype == torch.float32
            assert module.num_batches_tracked.item() == reference.num_batches_tracked.item() == step

    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    @pytest.mark.parametrize("ragged_dims", [(1,), (0, 1), (1, 0)])
    def test_eval(self, device, backend, ragged_dims):
        torch._dynamo.reset()
        module = nn.BatchNorm1d(2).to(device).eval()
        with torch.no_grad():
            module.running_mean.copy_(torch.tensor([1.003, -2.007], device=device))
            module.running_var.copy_(torch.tensor([0.011, 0.023], device=device))
            module.weight.copy_(torch.tensor([1.003, 0.997], device=device))
            module.bias.copy_(torch.tensor([0.003, -0.007], device=device))
        reference = deepcopy(module)
        parts = [
            torch.tensor([[1.0], [-2.0]], device=device, dtype=torch.bfloat16)
            .expand(-1, length)
            .clone()
            .requires_grad_()
            for length in (1, 4)
        ]
        references = [part.detach().clone().requires_grad_() for part in parts]
        operation = module if backend is None else torch.compile(module, backend=backend, fullgraph=True, dynamic=True)
        actual = operation(NT(parts, ragged_dims=ragged_dims))
        assert actual.ragged_dims == ragged_dims
        expected = [reference(part.unsqueeze(0)).squeeze(0) for part in references]
        torch.testing.assert_close(actual.unbind(), expected)
        probes = [torch.randn_like(part) for part in expected]
        torch.testing.assert_close(
            torch.autograd.grad(
                sum((part * probe).sum() for part, probe in zip(actual, probes)), (*parts, module.weight, module.bias)
            ),
            torch.autograd.grad(
                sum((part * probe).sum() for part, probe in zip(expected, probes)),
                (*references, reference.weight, reference.bias),
            ),
            atol=0.03,
            rtol=0.03,
        )
        torch.testing.assert_close(module.running_mean, reference.running_mean)
        torch.testing.assert_close(module.running_var, reference.running_var)
        assert module.num_batches_tracked.item() == 0

    @pytest.mark.parametrize("shapes", [((3, 0), (3, 1)), ((3, 0), (3, 0)), ((2, 3), (4, 3))])
    def test_counts(self, device, shapes):
        module = nn.BatchNorm1d(3).to(device)
        parts = [torch.randn(shape, device=device) for shape in shapes]
        if shapes[0][0] != shapes[1][0]:
            with pytest.raises(RuntimeError, match="channel"):
                module(NT(parts))
            return
        reference = deepcopy(module)
        dense = torch.cat(parts, dim=1).unsqueeze(0)
        if dense.shape[-1] == 1:
            with pytest.raises(ValueError, match="more than 1 value"):
                module(NT(parts, ragged_dims=(1,)))
            with pytest.raises(ValueError, match="more than 1 value"):
                reference(dense)
        else:
            actual = module(NT(parts, ragged_dims=(1,)))
            expected = reference(dense).squeeze(0).split([shape[1] for shape in shapes], dim=1)
            torch.testing.assert_close(actual.unbind(), expected)
        torch.testing.assert_close(module.running_mean, reference.running_mean)
        torch.testing.assert_close(module.running_var, reference.running_var)


class TestNormalizationOps:

    @pytest.mark.parametrize("operation,args", [(F.group_norm, (2,)), (F.instance_norm, ())])
    def test_empty_batch(self, device, operation, args):
        parts = [torch.randn(4, n, device=device, requires_grad=True) for n in (2, 5)]
        source = NT(parts, batch_first=False)[:, :0]
        weight, bias = (torch.randn(4, device=device, requires_grad=True) for _ in range(2))
        actual = operation(source, *args, weight=weight, bias=bias)
        torch.testing.assert_close(actual.tensor, source.tensor)
        leaves = [*parts, weight, bias]
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().sum(), leaves), tuple(torch.zeros_like(t) for t in leaves)
        )

    def test_singleton_groups(self, device):
        x = torch.randn(2, 4, 1, device=device, dtype=torch.double, requires_grad=True)
        weight, bias = (torch.randn(4, device=device, dtype=x.dtype, requires_grad=True) for _ in range(2))
        actual = F.group_norm(NT(x.unbind()), 4, weight, bias)
        expected = F.group_norm(x, 4, weight, bias)
        torch.testing.assert_close(actual.unbind(), expected.unbind())
        leaves = [x, weight, bias]
        torch.testing.assert_close(
            torch.autograd.grad(actual.values().sum(), leaves), torch.autograd.grad(expected.sum(), leaves)
        )
        with pytest.raises(ValueError, match="more than 1 value"):
            F.group_norm(NT(x[:1].unbind()), 4)

    @pytest.mark.parametrize("lengths", [(0, 0), (0, 3, 3)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_empty_instance_statistics(self, device, lengths, dtype):
        parts = [torch.randn(2, n, device=device, dtype=dtype) for n in lengths]
        running = [torch.randn(2, device=device), torch.rand(2, device=device)]
        expected = [t.clone() for t in running]
        actual = F.instance_norm(NT(parts), *running, momentum=0.3)
        observed = [t for t in parts if t.numel()]
        if observed:
            reference = F.instance_norm(torch.stack(observed), *expected, momentum=0.3)
            torch.testing.assert_close(actual.unbind()[1:], reference.unbind())
        torch.testing.assert_close(running, expected)

    def test_group_norm(self, device, float_dtype):
        nt = nested_rand([(3, 4), (2, 4)], device, float_dtype)
        output = F.group_norm(nt, num_groups=1)
        reference = NT([F.group_norm(t.unsqueeze(0), num_groups=1).squeeze(0) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    def test_instance_norm(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 2, 2, device=device, dtype=float_dtype),
                torch.randn(3, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.instance_norm(nt, use_input_stats=True)
        reference = NT(
            [F.instance_norm(t.unsqueeze(0), use_input_stats=True).squeeze(0) for t in nt], **reference_options(nt)
        )
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    def test_layer_norm(self, device, float_dtype):
        nt = nested_rand([(3, 4), (2, 4)], device, float_dtype)
        output = F.layer_norm(nt, normalized_shape=(4,))
        reference = NT([F.layer_norm(t, (4,)) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    def test_local_response_norm(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(3, 3, 3, device=device, dtype=float_dtype),
                torch.randn(3, 3, 3, device=device, dtype=float_dtype),
            ]
        )
        output = F.local_response_norm(nt, size=2)
        reference = NT([F.local_response_norm(t.unsqueeze(0), size=2).squeeze(0) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    def test_rms_norm(self, device, float_dtype):
        nt = nested_rand([(1, 4), (1, 4)], device, float_dtype)
        output = F.rms_norm(nt, normalized_shape=(4,))
        reference = NT([F.rms_norm(t, (4,)) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    def test_instance_running_statistics(self):
        parts = [torch.arange(8.0).reshape(2, 4), torch.arange(8.0, 16.0).reshape(2, 4)]
        running_mean, running_var = torch.zeros(2), torch.ones(2)
        expected_mean, expected_var = running_mean.clone(), running_var.clone()
        actual = F.instance_norm(NT(parts), running_mean, running_var, use_input_stats=True)
        expected = F.instance_norm(torch.stack(parts), expected_mean, expected_var, use_input_stats=True)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
        torch.testing.assert_close(running_mean, expected_mean)
        torch.testing.assert_close(running_var, expected_var)

    @pytest.mark.parametrize("ragged_channels", (False, True))
    @pytest.mark.parametrize("backend", ("aot_eager", "inductor"))
    def test_compiled_response_norm(self, device, backend, ragged_channels):
        torch.compiler.reset()
        shapes = ((2, 3, 4), (4, 2, 5)) if ragged_channels else ((3, 2, 4), (3, 4, 2))
        parts = [torch.randn(shape, device=device, dtype=torch.float64, requires_grad=True) for shape in shapes]
        template = NT(parts, padding_value=float("nan"))
        values = template.values().detach().requires_grad_()
        reference_parts = [part.detach().clone().requires_grad_() for part in parts]
        run = torch.compile(
            lambda source, packed: F.local_response_norm(source.packed_like(packed), 4, alpha=0.2, beta=0.6).values(),
            backend=backend,
            fullgraph=True,
            dynamic=True,
        )
        actual = run(template, values)
        reference = NT(
            [F.local_response_norm(part.unsqueeze(0), 4, alpha=0.2, beta=0.6).squeeze(0) for part in reference_parts],
            ragged_dims=template.ragged_dims,
        )
        assert_close(actual, reference.values())
        cotangent = torch.randn_like(actual)
        actual_grad = torch.autograd.grad(actual, values, cotangent)[0]
        reference_grads = torch.autograd.grad(reference.values(), reference_parts, cotangent)
        assert_close(actual_grad, NT(reference_grads, ragged_dims=template.ragged_dims).values())

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("ragged_channels", (False, True))
    @pytest.mark.parametrize("backend", (None, "inductor"))
    def test_low_precision_response_norm(self, device, dtype, ragged_channels, backend):
        if device.type != "cuda":
            pytest.skip("low precision native LRN reference requires CUDA")
        torch.compiler.reset()
        shapes = ((3, 2), (4, 3)) if ragged_channels else ((3, 2), (3, 4))
        parts = [torch.full(shape, 180.0, device=device, dtype=dtype) for shape in shapes]
        source = NT(parts, ragged_dims=(0, 1) if ragged_channels else (1,))
        values = source.values().detach().requires_grad_()
        references = [part.detach().clone().requires_grad_() for part in parts]
        expected = NT(
            [F.local_response_norm(part.unsqueeze(0), 3, alpha=0.2, beta=0.6).squeeze(0) for part in references],
            ragged_dims=source.ragged_dims,
        )

        def run(template, packed):
            return F.local_response_norm(template.packed_like(packed), 3, alpha=0.2, beta=0.6).values()

        if backend is not None:
            run = torch.compile(run, backend=backend, fullgraph=True, dynamic=True)
        actual = run(source, values)
        tolerances = {"rtol": 0.02, "atol": 0.002} if dtype == torch.bfloat16 else {"rtol": 0.002, "atol": 0.0002}
        assert_close(actual, expected.values(), **tolerances)
        cotangent = torch.ones_like(actual)
        expected_grads = torch.autograd.grad(expected.values(), references, cotangent)
        assert_close(
            torch.autograd.grad(actual, values, cotangent)[0],
            NT(expected_grads, ragged_dims=source.ragged_dims).values(),
            **tolerances,
        )


@pytest.mark.usefixtures("isolated_compiler")
class TestNormalizeFunction:

    def test_normalize_batch_dim_raises(self, device, float_dtype):
        input = nested_rand([(3, 4), (2, 4)], device, float_dtype)
        with pytest.raises(ValueError):
            F.normalize(input, dim=0)

    def test_normalize(self, device, float_dtype):
        input = nested_rand([(3, 4), (3, 4)], device, float_dtype)
        output = F.normalize(input, dim=2)
        reference = F.normalize(input.tensor, dim=2)
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_normalize_ragged_axis(self, device, float_dtype):
        input = NT(
            [
                torch.tensor([3.0, 4.0], device=device, dtype=float_dtype),
                torch.tensor([1.0, 2.0, 2.0], device=device, dtype=float_dtype),
            ]
        )
        output = F.normalize(input, dim=1)
        reference = NT([F.normalize(t, dim=0) for t in input], **reference_options(input))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize(
        ("backend", "float_dtype"),
        [pytest.param(None, dtype, id=str(dtype)) for dtype in FLOAT_DTYPES]
        + [pytest.param("aot_eager", torch.float32, id="compiled")],
        indirect=["float_dtype"],
    )
    def test_static_tail_derivatives(self, device, float_dtype, backend):
        template = NT(
            [torch.empty(2, 4, device=device, dtype=float_dtype), torch.empty(5, 4, device=device, dtype=float_dtype)],
            ragged_dims=(0,),
        )
        values = torch.randn_like(template.values(), requires_grad=True)

        def normalize(template, values):
            return F.normalize(template.packed_like(values), p=1.5, dim=-1, eps=0.25)

        run = normalize if backend is None else torch.compile(normalize, backend=backend, fullgraph=True, dynamic=True)
        output = run(template, values)
        expected = F.normalize(values, p=1.5, dim=-1, eps=0.25)
        cotangent = torch.randn_like(expected)
        actual_gradient = torch.autograd.grad(output.values(), values, cotangent)[0]
        expected_gradient = torch.autograd.grad(expected, values, cotangent)[0]
        assert output.shape == template.shape
        assert output.ragged_dims == template.ragged_dims
        assert_close(output.values(), expected, atol=1e-6, rtol=1e-6)
        assert_close(actual_gradient, expected_gradient, atol=1e-6, rtol=1e-6)

    def test_nonleading_static_derivatives(self, device, float_dtype):
        template = NT(
            [
                torch.empty(2, 3, 4, device=device, dtype=float_dtype),
                torch.empty(2, 5, 4, device=device, dtype=float_dtype),
            ],
            ragged_dims=(1,),
        )
        values = torch.randn_like(template.values(), requires_grad=True)
        input = template.packed_like(values)
        reference = F.normalize(values, dim=-1)

        output = F.normalize(input, dim=-1)

        cotangent = torch.randn_like(reference)
        output_gradient = torch.autograd.grad(output.values(), values, cotangent)[0]
        reference_gradient = torch.autograd.grad(reference, values, cotangent)[0]
        assert output.ragged_dims == (1,)
        assert output.shape == input.shape
        assert_close(output.values(), reference)
        assert_close(output_gradient, reference_gradient)

    @pytest.mark.parametrize("p", (0.0, 1.5, 2.0, -1.0, float("inf"), float("-inf")))
    @pytest.mark.parametrize("backend", ("aot_eager", "inductor"))
    def test_compiled_ragged_derivatives(self, device, backend, p):
        torch.compiler.reset()
        rows = (2, 4) if p < 0 or math.isinf(p) else (0, 2, 4)
        parts = [torch.randn(size, 3, device=device, dtype=torch.float64, requires_grad=True) for size in rows]
        with torch.no_grad():
            parts[-1][0] = 0
        source = NT(parts, ragged_dims=(0,))
        packed = source.values().detach().requires_grad_()
        references = [part.detach().clone().requires_grad_() for part in parts]
        expected = torch.cat([F.normalize(part, p=p, dim=0) for part in references])
        run = torch.compile(
            lambda template, values: F.normalize(template.packed_like(values), p=p, dim=1).values(),
            backend=backend,
            fullgraph=True,
            dynamic=True,
        )
        actual = run(source, packed)
        assert_close(actual, expected)
        cotangent = torch.randn_like(actual)
        expected_grads = torch.autograd.grad(expected, references, cotangent)
        assert_close(torch.autograd.grad(actual, packed, cotangent)[0], torch.cat(expected_grads))

    @pytest.mark.parametrize("p", (0.5, 1.5, 2.0, -1.0))
    @pytest.mark.parametrize("dtype", (torch.float64, torch.complex128))
    def test_zero_coordinate_hessian(self, device, p, dtype):
        parts = [
            torch.tensor([0.0, 2.0, 3.0], device=device, dtype=dtype),
            torch.tensor([4.0, 5.0], device=device, dtype=dtype),
            torch.zeros(3, device=device, dtype=dtype),
        ]
        source = NT(parts, ragged_dims=(0,))
        packed = source.values().detach().requires_grad_()
        reference = packed.detach().clone().requires_grad_()
        cotangent = torch.tensor([1.0, -2.0, 0.5, 3.0, -0.25, 0.25, -1.0, 2.0], device=device, dtype=dtype)
        direction = torch.tensor([2.0, 1.0, -1.0, 0.5, -3.0, 1.0, 0.5, -0.5], device=device, dtype=dtype)
        actual = F.normalize(source.packed_like(packed), p=p, dim=1).values()
        expected = torch.cat([F.normalize(part, p=p, dim=0) for part in reference.split((3, 2, 3))])
        actual_grad = torch.autograd.grad(actual, packed, cotangent, create_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, reference, cotangent, create_graph=True)[0]
        assert_close(actual_grad, expected_grad)
        assert_close(
            torch.autograd.grad(actual_grad, packed, direction)[0],
            torch.autograd.grad(expected_grad, reference, direction)[0],
            equal_nan=True,
        )


class TestOneHot:

    def test_scalar_batch_second(self, device):
        labels = torch.tensor([0, 2], device=device)
        source = NT(labels.unbind(), batch_first=False)
        actual = F.one_hot(source, num_classes=3)
        torch.testing.assert_close(actual.tensor, F.one_hot(labels, num_classes=3).T)

    @pytest.mark.parametrize("backend", ("aot_eager", "inductor"))
    @pytest.mark.parametrize(
        "ragged_dims,relative",
        [(None, False), ((1, 0), False), ((0,), True)],
        ids=["inferred", "permuted", "relative"],
    )
    def test_pair_encoding(self, device, backend, ragged_dims, relative):
        def encode(source):
            if relative:
                source = (source.unsqueeze(-1) - source.unsqueeze(-2) + 32).clamp(0, 64)
            return F.one_hot(source, num_classes=65)

        torch.compiler.reset()
        compiled = torch.compile(encode, backend=backend, fullgraph=True, dynamic=True)
        try:
            for lengths in ((3, 5), (0, 1)):
                indices = [torch.arange(length, device=device) for length in lengths]
                pairs = [(part[:, None] - part[None, :] + 32).clamp(0, 64) for part in indices]
                source = NT(indices if relative else pairs, ragged_dims=ragged_dims)
                expected = tuple(F.one_hot(part, num_classes=65) for part in pairs)
                with torch.inference_mode():
                    actual = compiled(source)
                torch.testing.assert_close(actual.unbind(0), expected)
                assert actual.element_sizes().tolist() == [[length, length, 65] for length in lengths]
                assert actual.ragged_dims == ((1, 0) if ragged_dims == (1, 0) else (0, 1))
        finally:
            torch.compiler.reset()

    def test_one_hot(self):
        x = NT([torch.tensor([0, 1, 2], dtype=torch.long), torch.tensor([1, 0], dtype=torch.long)])
        output = F.one_hot(x, num_classes=3)
        reference = NT([F.one_hot(t, num_classes=3) for t in x], **reference_options(x))
        assert_close(output, reference)

    @pytest.mark.parametrize("classes", (-1, 5))
    @pytest.mark.parametrize("backend", (None, "aot_eager", "inductor"))
    def test_compiled_inferred_classes(self, device, backend, classes):
        torch.compiler.reset()
        source = NT([torch.tensor([0, 2], device=device), torch.tensor([4, 1, 3], device=device)], ragged_dims=(0,))

        def run(value):
            return F.one_hot(value, num_classes=classes)

        if backend is not None:
            run = torch.compile(run, backend=backend, fullgraph=True)
        actual = run(source)
        expected = NT([F.one_hot(part, num_classes=5) for part in source], ragged_dims=(0,))
        assert_close(actual, expected)
        if classes == -1:
            changed = source.packed_like(source.values().remainder(2))
            assert_close(run(changed), NT([F.one_hot(part, num_classes=2) for part in changed], ragged_dims=(0,)))


class TestPad:

    def test_zero_padding(self, device):
        parts = [torch.arange(length, device=device, dtype=torch.float32, requires_grad=True) for length in (3, 5)]
        source = NT(parts)
        output = F.pad(source, (0, 0))
        output.add_(1)
        torch.testing.assert_close(source.unbind(), parts)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().square().sum(), parts), [2 * (part + 1) for part in parts]
        )

    def test_pad(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(4.0, device=device, dtype=float_dtype).view(1, 1, 2, 2),
                torch.ones(1, 1, 2, 2, device=device, dtype=float_dtype),
            ]
        )
        output = F.pad(nt, (1, 1, 1, 1), value=0.5)
        reference = NT([F.pad(t, (1, 1, 1, 1), value=0.5) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_pad_ragged_leading_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(4.0, device=device, dtype=float_dtype).view(1, 1, 2, 2),
                torch.arange(8.0, device=device, dtype=float_dtype).view(2, 1, 2, 2),
            ]
        )
        output = F.pad(nt, (1, 1, 1, 1), value=0.25)
        reference = NT([F.pad(t, (1, 1, 1, 1), value=0.25) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_pad_variable_last_dim(self, device, float_dtype):
        nt = NT(
            [
                torch.randn(4, 17, device=device, dtype=float_dtype),
                torch.randn(4, 29, device=device, dtype=float_dtype),
            ]
        )
        output = F.pad(nt, (3, 5), value=0.25)
        reference = NT([F.pad(t, (3, 5), value=0.25) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_ragged_pad_view_gradients(self, device):
        parts = [torch.randn(4, length, device=device, dtype=torch.float64, requires_grad=True) for length in (5, 7)]
        actual = F.pad(NT(parts), (1, 2), value=0.25).transpose(-1, -2).unbind()
        expected = [F.pad(part, (1, 2), value=0.25).transpose(-1, -2) for part in parts]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(sum(part.square().sum() for part in actual), parts),
            torch.autograd.grad(sum(part.square().sum() for part in expected), parts),
        )


class TestPairwiseDistance:

    def test_pairwise_distance(self, device, float_dtype):
        x1 = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        x2 = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.pairwise_distance(x1, x2)
        reference = NT([F.pairwise_distance(a, b) for a, b in zip(x1, x2)], **reference_options(x1))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_pairwise_distance_p1(self, device, float_dtype):
        x1 = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        x2 = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        output = F.pairwise_distance(x1, x2, p=1)
        reference = NT([F.pairwise_distance(a, b, p=1) for a, b in zip(x1, x2)], **reference_options(x1))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)


class TestPdist:

    def test_pdist(self, device, float_dtype):
        x = NT(
            [
                torch.randn(4, 3, device=device, dtype=float_dtype),
                torch.randn(3, 3, device=device, dtype=float_dtype),
            ]
        )
        try:
            reference = NT([F.pdist(t) for t in x], **reference_options(x))
        except RuntimeError as error:
            with pytest.raises(type(error)):
                F.pdist(x)
            return
        output = F.pdist(x)
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("p", (1.5, 2.0))
    @pytest.mark.parametrize("backend", (None, "aot_eager", "inductor"))
    def test_compiled_derivatives(self, device, backend, p):
        torch.compiler.reset()
        parts = [
            torch.randn(rows, columns, device=device, dtype=torch.float64, requires_grad=True)
            for rows, columns in ((0, 3), (1, 2), (4, 2), (3, 3))
        ]
        template = NT(parts, ragged_dims=(0, 1))
        values = template.values().detach().requires_grad_()
        reference_parts = [part.detach().clone().requires_grad_() for part in parts]

        def run(source, packed):
            return F.pdist(source.packed_like(packed), p=p).values()

        if backend is not None:
            run = torch.compile(run, backend=backend, fullgraph=True, dynamic=True)
        actual = run(template, values)
        expected = torch.cat(
            [F.pdist(part, p=p) if part.shape[0] > 1 else part.sum().expand(0) for part in reference_parts]
        )
        assert_close(actual, expected)
        cotangent = torch.randn_like(actual)
        expected_grads = torch.autograd.grad(expected, reference_parts, cotangent)
        assert_close(torch.autograd.grad(actual, values, cotangent)[0], NT(expected_grads, ragged_dims=(0, 1)).values())


class TestPixelShuffle:

    def test_pixel_shuffle(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(4, device=device, dtype=float_dtype).view(1, 4, 1, 1),
                torch.arange(4, 8, device=device, dtype=float_dtype).view(1, 4, 1, 1),
            ]
        )
        output = F.pixel_shuffle(nt, upscale_factor=2)
        reference = NT([F.pixel_shuffle(t, upscale_factor=2) for t in nt], **reference_options(nt))
        assert_close(output, reference)

    def test_pixel_unshuffle(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(4, device=device, dtype=float_dtype).view(1, 4, 1, 1),
                torch.arange(4, 8, device=device, dtype=float_dtype).view(1, 4, 1, 1),
            ]
        )
        output = F.pixel_shuffle(nt, upscale_factor=2)
        output = F.pixel_unshuffle(output, downscale_factor=2)
        assert_close(output, nt)


class TestRankingLosses:

    @pytest.mark.parametrize(
        "loss", [F.margin_ranking_loss, F.triplet_margin_loss, F.triplet_margin_with_distance_loss]
    )
    def test_ranking_operand_order(self, device, loss):
        inputs = [torch.randn(n, m, 3, device=device, requires_grad=True) for n, m in ((2, 3), (3, 2))]
        others = [torch.randn_like(x, requires_grad=True) for x in inputs]
        third = [torch.randn_like(x).sign() for x in inputs]
        actual = loss(NT(inputs), NT(others, ragged_dims=(1, 0)), NT(third), reduction="sum")
        expected = sum(
            loss(x.flatten(0, 1), y.flatten(0, 1), z.flatten(0, 1), reduction="sum")
            for x, y, z in zip(inputs, others, third)
        )
        torch.testing.assert_close(actual, expected)
        leaves = inputs + others
        torch.testing.assert_close(torch.autograd.grad(actual, leaves), torch.autograd.grad(expected, leaves))

    def test_cosine_permuted_positions(self, device):
        inputs = [torch.randn(n, m, 3, device=device, requires_grad=True) for n, m in ((2, 3), (3, 2))]
        others = [torch.randn_like(x, requires_grad=True) for x in inputs]
        labels = [torch.randint(2, x.shape[:2], device=device).mul(2).sub(1) for x in inputs]
        actual = F.cosine_embedding_loss(
            NT(inputs), NT(others, ragged_dims=(1, 0)), NT(labels, ragged_dims=(1, 0)), reduction="sum"
        )
        expected = sum(
            F.cosine_embedding_loss(x.flatten(0, 1), y.flatten(0, 1), t.flatten(), reduction="sum")
            for x, y, t in zip(inputs, others, labels)
        )
        torch.testing.assert_close(actual, expected)
        leaves = inputs + others
        torch.testing.assert_close(torch.autograd.grad(actual, leaves), torch.autograd.grad(expected, leaves))

    def test_cosine_embedding_loss(self, device, float_dtype):
        x1 = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        x2 = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        target = NT(
            [
                torch.tensor([1.0, -1.0], device=device, dtype=float_dtype),
                torch.tensor([1.0], device=device, dtype=float_dtype),
            ]
        )
        output = F.cosine_embedding_loss(x1, x2, target, reduction="sum")
        reference = F.cosine_embedding_loss(
            torch.cat(tuple(x1), dim=0),
            torch.cat(tuple(x2), dim=0),
            torch.cat(tuple(target), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_hinge_embedding_loss(self, device, float_dtype):
        x = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        target = NT(
            [
                torch.tensor([[1.0], [-1.0]], device=device, dtype=float_dtype),
                torch.tensor([[1.0]], device=device, dtype=float_dtype),
            ]
        )
        output = F.hinge_embedding_loss(x, target, reduction="sum")
        reference = F.hinge_embedding_loss(
            torch.cat(tuple(x), dim=0),
            torch.cat(tuple(target), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_margin_ranking_loss(self, device, float_dtype):
        input1 = nested_rand([(2,), (1,)], device, float_dtype)
        input2 = nested_rand([(2,), (1,)], device, float_dtype)
        target = NT(
            [
                torch.tensor([1.0, -1.0], device=device, dtype=float_dtype),
                torch.tensor([1.0], device=device, dtype=float_dtype),
            ]
        )
        output = F.margin_ranking_loss(input1, input2, target, reduction="sum")
        reference = F.margin_ranking_loss(
            torch.cat(tuple(input1), dim=0),
            torch.cat(tuple(input2), dim=0),
            torch.cat(tuple(target), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_triplet_margin_loss(self, device, float_dtype):
        anchor = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        positive = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        negative = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        output = F.triplet_margin_loss(anchor, positive, negative, reduction="sum")
        reference = F.triplet_margin_loss(
            torch.cat(tuple(anchor), dim=0),
            torch.cat(tuple(positive), dim=0),
            torch.cat(tuple(negative), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_triplet_margin_with_distance_loss(self, device, float_dtype):
        anchor = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        positive = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        negative = nested_rand([(2, 4), (1, 4)], device, float_dtype)
        output = F.triplet_margin_with_distance_loss(anchor, positive, negative, reduction="sum")
        reference = F.triplet_margin_with_distance_loss(
            anchor.values(), positive.values(), negative.values(), reduction="sum"
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)


class TestRegressionLosses:

    @pytest.mark.parametrize("loss", [F.binary_cross_entropy_with_logits, F.mse_loss, F.huber_loss])
    def test_nested_weight_positions(self, device, loss):
        inputs = torch.rand(2, 4, 3, device=device, requires_grad=True)
        labels = torch.rand_like(inputs)
        weights = [torch.rand(n, 3, device=device) for n in (2, 4)]
        actual = loss(inputs, labels, weight=NT(weights), reduction="sum")
        expected = sum(
            loss(x[: len(w)], y[: len(w)], weight=w, reduction="sum") for x, y, w in zip(inputs, labels, weights)
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))

    def test_singleton_variance_axis(self, device):
        parts = [torch.randn(n, 3, 4, device=device, requires_grad=True) for n in (2, 4)]
        targets = [torch.randn_like(x) for x in parts]
        variances = [(torch.rand(n, 1, 4, device=device) + 0.5).requires_grad_() for n in (2, 4)]
        actual = F.gaussian_nll_loss(NT(parts), NT(targets), NT(variances))
        expected = F.gaussian_nll_loss(torch.cat(parts), torch.cat(targets), torch.cat(variances))
        torch.testing.assert_close(actual, expected)
        leaves = parts + variances
        torch.testing.assert_close(torch.autograd.grad(actual, leaves), torch.autograd.grad(expected, leaves))

    def test_gaussian_nll_loss(self, device, float_dtype):
        pred = nested_rand([(2, 2), (1, 2)], device, float_dtype)
        target = nested_rand([(2, 2), (1, 2)], device, float_dtype)
        var = torch.ones_like(torch.cat(tuple(pred), dim=0))
        output = F.gaussian_nll_loss(pred, target, var=var, reduction="sum")
        reference = F.gaussian_nll_loss(
            torch.cat(tuple(pred), dim=0),
            torch.cat(tuple(target), dim=0),
            var=var,
            reduction="sum",
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_huber_loss(self, device, float_dtype):
        pred = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        target = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.huber_loss(pred, target, reduction="sum")
        reference = F.huber_loss(torch.cat(tuple(pred), dim=0), torch.cat(tuple(target), dim=0), reduction="sum")
        assert_close(output, reference)

    def test_l1_loss(self, device, float_dtype):
        pred = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        target = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.l1_loss(pred, target, reduction="sum")
        reference = F.l1_loss(torch.cat(tuple(pred), dim=0), torch.cat(tuple(target), dim=0), reduction="sum")
        assert_close(output, reference)

    def test_mse_loss(self, device, float_dtype):
        pred = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        target = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.mse_loss(pred, target, reduction="sum")
        reference = F.mse_loss(torch.cat(tuple(pred), dim=0), torch.cat(tuple(target), dim=0), reduction="sum")
        assert_close(output, reference)

    def test_mse_loss_mask_value_true(self, device, float_dtype):
        pred = NT(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0], device=device, dtype=float_dtype),
            ],
            mask_value=True,
        )
        target = torch.tensor([[0.0, 0.0], [10.0, 100.0]], device=device, dtype=float_dtype)
        output = F.mse_loss(pred, target, reduction="mean")
        reference = torch.tensor([1.0, 4.0, 49.0], device=device, dtype=float_dtype).mean()
        assert_close(output, reference)

    def test_poisson_nll_loss(self, device, float_dtype):
        pred = NT(
            [torch.rand(2, 2, device=device, dtype=float_dtype), torch.rand(1, 2, device=device, dtype=float_dtype)]
        )
        target = NT(
            [torch.rand(2, 2, device=device, dtype=float_dtype), torch.rand(1, 2, device=device, dtype=float_dtype)]
        )
        output = F.poisson_nll_loss(pred, target, reduction="sum")
        reference = F.poisson_nll_loss(
            torch.cat(tuple(pred), dim=0),
            torch.cat(tuple(target), dim=0),
            reduction="sum",
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_smooth_l1_loss(self, device, float_dtype):
        pred = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        target = nested_rand([(2, 3), (1, 3)], device, float_dtype)
        output = F.smooth_l1_loss(pred, target, reduction="sum")
        reference = F.smooth_l1_loss(
            torch.cat(tuple(pred), dim=0),
            torch.cat(tuple(target), dim=0),
            reduction="sum",
        )
        assert_close(output, reference)

    def test_broadcast_topology(self):
        parts = [torch.tensor([[1.0], [2.0]], requires_grad=True), torch.tensor([[3.0]], requires_grad=True)]
        targets = [torch.tensor([[1.0]]), torch.tensor([[2.0], [3.0]])]
        output = F.mse_loss(NT(parts), NT(targets), reduction="none")
        assert [tuple(t.shape) for t in output] == [(2, 1), (2, 1)]
        expected = [torch.tensor([[0.0], [1.0]]), torch.tensor([[1.0], [0.0]])]
        for actual, reference in zip(output, expected):
            torch.testing.assert_close(actual, reference)
        grads = torch.autograd.grad(output.values().mean(), parts)
        torch.testing.assert_close(grads[0], torch.tensor([[0.0], [0.5]]))
        torch.testing.assert_close(grads[1], torch.tensor([[0.5]]))

    def test_variance_sample_positions(self):
        parts = [torch.tensor([[0.2], [0.4]]), torch.tensor([[0.8]])]
        target = NT([torch.zeros_like(part) for part in parts])
        actual = F.gaussian_nll_loss(
            NT(parts), target, var=NT([torch.ones_like(part) for part in parts]), reduction="sum"
        )
        torch.testing.assert_close(actual, sum(0.5 * part.square().sum() for part in parts))
        with pytest.raises(RuntimeError, match="variance sample shapes"):
            F.gaussian_nll_loss(NT(parts), target, var=NT(torch.ones(1, 1), torch.ones(2, 1)))
        per_position = NT(torch.ones(2), torch.ones(1))
        torch.testing.assert_close(F.gaussian_nll_loss(NT(parts), target, var=per_position, reduction="sum"), actual)

    @pytest.mark.parametrize("backend", [None, "aot_eager"])
    def test_dense_variance_positions(self, device, backend, isolated_compiler):
        parts = [torch.randn(n, 2, 3, device=device, requires_grad=True) for n in (2, 4)]
        targets = [torch.randn_like(x, requires_grad=True) for x in parts]
        variance = torch.rand(2, 4, 3, device=device) + 0.5
        variance[0, 2:] = -1
        variance.requires_grad_()
        loss = F.gaussian_nll_loss
        if backend is not None:
            loss = torch.compile(loss, backend=backend, fullgraph=True)
        actual = loss(NT(parts).transpose(-2, -1), NT(targets).transpose(-2, -1), variance, reduction="sum")
        expected = sum(
            F.gaussian_nll_loss(x.mT, y.mT, v[: len(x)], reduction="sum") for x, y, v in zip(parts, targets, variance)
        )
        torch.testing.assert_close(actual, expected)
        leaves = parts + targets + [variance]
        torch.testing.assert_close(torch.autograd.grad(actual, leaves), torch.autograd.grad(expected, leaves))

    def test_compiled_variance_gradients(self):
        parts = [torch.randn(2, 3, requires_grad=True), torch.randn(4, 3, requires_grad=True)]
        target = NT([torch.randn_like(part) for part in parts])
        variance = torch.ones(6, 3, requires_grad=True)
        compiled = torch.compile(F.gaussian_nll_loss, backend="aot_eager", fullgraph=True)
        actual = compiled(NT(parts), target, variance, reduction="sum", full=True)
        expected = F.gaussian_nll_loss(torch.cat(parts), target.values(), variance, reduction="sum", full=True)
        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual, (*parts, variance))
        expected_grads = torch.autograd.grad(expected, (*parts, variance))
        for result, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(result, reference)


@pytest.mark.skipif(not hasattr(F, "scaled_dot_product_attention"), reason="scaled_dot_product_attention not available")
class TestScaledDotProductAttention:

    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("causal", [False, True])
    def test_scale_compile(self, device, backend, causal):
        if device.type != "cuda":
            pytest.skip("Compiled packed attention requires CUDA")

        def attention(query, key, value, scale):
            def split_heads(tensor):
                return tensor.view(*tensor.shape[:-1], -1, 16).transpose(-3, -2)

            q, k, v = (split_heads(tensor) for tensor in (query, key, value))
            output = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=causal)
            joined = output.transpose(-3, -2).contiguous().reshape(*query.shape[:-1], -1)
            return F.scaled_dot_product_attention(split_heads(joined + query), k, v, scale=scale, is_causal=causal)

        torch.compiler.reset()
        run = torch.compile(attention, backend=backend, fullgraph=True, dynamic=True)
        try:
            for lengths, scale in (((129, 257), 0.25), ((257, 129), -0.375)):
                parts = [
                    [torch.randn(n, 32, device=device, requires_grad=True) for n in sizes]
                    for sizes in (lengths, lengths[::-1], lengths[::-1])
                ]
                references = [[part.detach().clone().requires_grad_() for part in side] for side in parts]
                output = run(*(NT(side, ragged_dims=(0,)) for side in parts), scale).unbind()
                expected = [attention(q, k, v, scale) for q, k, v in zip(*references)]
                torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-4)
                probes = [torch.randn_like(part) for part in expected]
                torch.testing.assert_close(
                    torch.autograd.grad(output, tuple(part for side in parts for part in side), probes),
                    torch.autograd.grad(expected, tuple(part for side in references for part in side), probes),
                    atol=1e-4,
                    rtol=1e-4,
                )
        finally:
            torch.compiler.reset()

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_compiled_partitions(self, device):
        if device.type != "cuda":
            pytest.skip("Compiled packed attention requires CUDA")
        torch.compiler.reset()
        compiled = torch.compile(F.scaled_dot_product_attention, backend="inductor", fullgraph=True, dynamic=True)
        try:
            for query_lengths in ((128, 129), (129, 128)):
                key_lengths = query_lengths[::-1]
                parts = [
                    [torch.randn(2, length, 16, device=device, requires_grad=True) for length in lengths]
                    for lengths in (query_lengths, key_lengths, key_lengths)
                ]
                references = [[part.detach().clone().requires_grad_() for part in side] for side in parts]
                output = compiled(*(NT(side, ragged_dims=(1,)) for side in parts)).unbind()
                expected = [F.scaled_dot_product_attention(q, k, v) for q, k, v in zip(*references)]
                torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-4)
                probes = [torch.randn_like(part) for part in expected]
                torch.testing.assert_close(
                    torch.autograd.grad(output, tuple(part for side in parts for part in side), probes),
                    torch.autograd.grad(expected, tuple(part for side in references for part in side), probes),
                    atol=1e-4,
                    rtol=1e-4,
                )
        finally:
            torch.compiler.reset()

    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    def test_dynamic_dropout(self, device, backend):
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 CUDA attention")
        torch.compiler.reset()

        def attention(query, key, value, query_add, key_add):
            query = (query + query_add)[:, :, 1:, :]
            output = F.scaled_dot_product_attention(query, key + key_add, value, dropout_p=0.25)
            return F.scaled_dot_product_attention(output, output.detach(), output.detach(), dropout_p=0.25)

        run = torch.compile(attention, backend=backend, dynamic=True, fullgraph=True)
        for lengths in ((0, 1), (4, 6), (0, 1)):
            groups = [
                [torch.randn(2, n, 64, device=device, dtype=torch.bfloat16, requires_grad=True) for n in lens]
                for lens in (lengths, (3, 5), (3, 5), lengths, (3, 5))
            ]
            references = [[part.detach().clone().requires_grad_() for part in group] for group in groups]
            inputs = [NT(group, ragged_dims=(1,)) for group in groups]
            reference_inputs = [NT(group, ragged_dims=(1,)) for group in references]
            torch.manual_seed(321)
            output = run(*inputs).values()
            forward_rng = torch.cuda.get_rng_state(device)
            gradients = torch.autograd.grad(output, tuple(part for group in groups for part in group), output.detach())
            torch.testing.assert_close(torch.cuda.get_rng_state(device), forward_rng)
            torch.manual_seed(321)
            expected = attention(*reference_inputs).values()
            expected_rng = torch.cuda.get_rng_state(device)
            expected_gradients = torch.autograd.grad(
                expected, tuple(part for group in references for part in group), expected.detach()
            )
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
            torch.testing.assert_close(gradients, expected_gradients, atol=0, rtol=0)
            torch.testing.assert_close(forward_rng, expected_rng)
            torch.testing.assert_close(torch.cuda.get_rng_state(device), expected_rng)

    @pytest.mark.parametrize("backend", [None, "aot_eager", "inductor"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("shared", [False, True])
    def test_shared_grad(self, device, backend, dtype, shared):
        if device.type != "cuda" or (dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported()):
            pytest.skip("Low precision CUDA attention")
        torch.compiler.reset()

        def attention(source):
            query = source[:, :, 1:, :]
            key = source[:, :, :-1, :] if shared else query
            output = F.scaled_dot_product_attention(query, key, query, dropout_p=0.25)
            return F.scaled_dot_product_attention(output, output, output, dropout_p=0.25).values()

        query_index = torch.tensor([1, 2, 3, 5, 6, 7, 8, 9], device=device)
        key_index = torch.tensor([0, 1, 2, 4, 5, 6, 7, 8], device=device)
        offsets = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)

        def reference(values):
            def flash(query, key, value):
                return torch.ops.aten._flash_attention_forward.default(
                    query, key, value, offsets, offsets, 5, 5, 0.25, False, False, scale=0.125
                )[0]

            query = values.index_select(0, query_index)
            key = values.index_select(0, key_index) if shared else query
            output = flash(query, key, query)
            return flash(output, output, output)

        run, reference_run = attention, reference
        if backend is not None:
            run = torch.compile(attention, backend=backend, fullgraph=True, dynamic=True)
            reference_run = torch.compile(reference, backend=backend, fullgraph=True, dynamic=True)
        values = torch.randn(10, 2, 64, device=device, dtype=dtype, requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        source = NT([values[:4].transpose(0, 1), values[4:].transpose(0, 1)], ragged_dims=(1,))
        torch.manual_seed(321)
        output = run(source)
        rng = torch.cuda.get_rng_state(device)
        gradient = torch.autograd.grad(output, values, output.detach())
        torch.testing.assert_close(torch.cuda.get_rng_state(device), rng)
        torch.manual_seed(321)
        expected = reference_run(reference_values)
        expected_rng = torch.cuda.get_rng_state(device)
        expected_gradient = torch.autograd.grad(expected, reference_values, expected.detach())
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        torch.testing.assert_close(gradient, expected_gradient, atol=0, rtol=0)
        torch.testing.assert_close(rng, expected_rng)
        torch.testing.assert_close(torch.cuda.get_rng_state(device), expected_rng)

    @pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
    @pytest.mark.parametrize("side", ["both", "query", "key", "raw"])
    def test_dynamic_slice(self, device, backend, side):
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 CUDA attention")
        torch.compiler.reset()

        def attention(query, key, value):
            if side in {"both", "query"}:
                query = query[:, :, 1:, :]
            if side in {"both", "key"}:
                key, value = key[:, :, 1:, :], value[:, :, 1:, :]
            return F.scaled_dot_product_attention(query, key, value, enable_gqa=side in {"query", "key"})

        def dense_attention(query, key, value):
            if query.shape[-2] == 0 or key.shape[-2] == 0:
                return torch.ops.aten._scaled_dot_product_attention_math.default(
                    query, key, value, enable_gqa=side in {"query", "key"}
                )[0]
            return F.scaled_dot_product_attention(query, key, value, enable_gqa=side in {"query", "key"})

        run = torch.compile(attention, backend=backend, dynamic=True, fullgraph=True)
        reference_run = torch.compile(dense_attention, backend=backend, dynamic=True, fullgraph=True)
        for lengths in ((4, 6), (0, 0) if side == "raw" else (0, 1)):
            query_lengths = lengths if side != "key" else (3, 5)
            key_lengths = lengths if side in {"both", "key"} else (3, 5)
            query = [
                torch.randn(
                    4 if side in {"query", "key"} else 2,
                    n,
                    64,
                    device=device,
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                for n in query_lengths
            ]
            if side == "both":
                key = value = query
            else:
                key = [
                    torch.randn(2, n, 64, device=device, dtype=torch.bfloat16, requires_grad=True) for n in key_lengths
                ]
                value = [
                    torch.randn(
                        2, n, 64 if side == "raw" else 32, device=device, dtype=torch.bfloat16, requires_grad=True
                    )
                    for n in key_lengths
                ]
            if lengths == (0, 1):
                with torch.no_grad():
                    if side == "key":
                        for part in query:
                            part.fill_(float("nan"))
                    elif side == "query":
                        for part in key:
                            part.fill_(float("nan"))
                        for part in value:
                            part.fill_(float("inf"))
            query_ref = [part.detach().clone().requires_grad_() for part in query]
            key_ref = query_ref if side == "both" else [part.detach().clone().requires_grad_() for part in key]
            value_ref = query_ref if side == "both" else [part.detach().clone().requires_grad_() for part in value]
            nested_query = NT(query, ragged_dims=(1,))
            nested_key = nested_value = nested_query
            if side != "both":
                nested_key, nested_value = NT(key, ragged_dims=(1,)), NT(value, ragged_dims=(1,))
            output = run(nested_query, nested_key, nested_value)
            expected = [
                reference_run(
                    q[:, 1:] if side in {"both", "query"} else q,
                    k[:, 1:] if side in {"both", "key"} else k,
                    v[:, 1:] if side in {"both", "key"} else v,
                )
                for q, k, v in zip(query_ref, key_ref, value_ref)
            ]
            actual = output.unbind()
            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03, equal_nan=True)
            inputs = query if side == "both" else (*query, *key, *value)
            refs = query_ref if side == "both" else (*query_ref, *key_ref, *value_ref)
            probes = [torch.randn_like(part) for part in expected]
            torch.testing.assert_close(
                torch.autograd.grad(actual, inputs, probes),
                torch.autograd.grad(expected, refs, probes),
                atol=0.03,
                rtol=0.03,
            )

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_attention_wrapper(self, device):
        if device.type != "cuda":
            pytest.skip("DanLing FlexAttention wrapper is currently CUDA-focused")

        query = NT(
            [
                torch.randn(4, 23, 16, device=device, dtype=torch.float32),
                torch.randn(4, 11, 16, device=device, dtype=torch.float32),
            ]
        )
        key = NT(
            [
                torch.randn(4, 23, 16, device=device, dtype=torch.float32),
                torch.randn(4, 11, 16, device=device, dtype=torch.float32),
            ]
        )
        value = NT(
            [
                torch.randn(4, 23, 16, device=device, dtype=torch.float32),
                torch.randn(4, 11, 16, device=device, dtype=torch.float32),
            ]
        )

        output = flex_attention(query, key, value)
        reference = NT(
            [F.scaled_dot_product_attention(q, k, v, dropout_p=0.0) for q, k, v in zip(query, key, value)],
            **reference_options(query),
        )
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_block_mask(self, device):
        if device.type != "cuda":
            pytest.skip("DanLing FlexAttention wrapper is currently CUDA-focused")

        query = NT(
            [
                torch.randn(4, 19, 16, device=device, dtype=torch.float32),
                torch.randn(4, 7, 16, device=device, dtype=torch.float32),
            ]
        )
        key = NT(
            [
                torch.randn(4, 19, 16, device=device, dtype=torch.float32),
                torch.randn(4, 7, 16, device=device, dtype=torch.float32),
            ]
        )
        value = NT(
            [
                torch.randn(4, 19, 16, device=device, dtype=torch.float32),
                torch.randn(4, 7, 16, device=device, dtype=torch.float32),
            ]
        )

        block_mask = create_flex_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            query,
            key,
        )
        output, lse = flex_attention(query, key, value, block_mask=block_mask, return_lse=True)
        reference = NT(
            [
                F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
                for q, k, v in zip(query, key, value)
            ],
            **reference_options(query),
        )
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    def test_nonleading_batch(self):
        device = torch.device("cpu")
        dtype = torch.float32
        query_elems = [
            torch.randn(2, 5, 8, device=device, dtype=dtype),
            torch.randn(2, 3, 8, device=device, dtype=dtype),
        ]
        key_elems = [
            torch.randn(2, 6, 8, device=device, dtype=dtype),
            torch.randn(2, 4, 8, device=device, dtype=dtype),
        ]
        value_elems = [
            torch.randn(2, 6, 8, device=device, dtype=dtype),
            torch.randn(2, 4, 8, device=device, dtype=dtype),
        ]
        query = NT(query_elems, batch_first=False)
        key = NT(key_elems, batch_first=False)
        value = NT(value_elems, batch_first=False)

        output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        reference = NT(
            [
                F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
                for q, k, v in zip(query_elems, key_elems, value_elems)
            ],
            **reference_options(query),
        )
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("heads", [2, 3])
    @pytest.mark.parametrize("additive", [True, False])
    def test_shared_head_masks(self, device, batch_first, heads, additive):
        parts = [torch.randn(heads, n, 4, device=device, requires_grad=True) for n in (2, 3)]
        masks = [torch.eye(2, dtype=torch.bool, device=device), torch.ones(3, 3, dtype=torch.bool, device=device)]
        if additive:
            masks = [torch.zeros_like(m, dtype=torch.float).masked_fill(~m, -torch.inf) for m in masks]
        source = NT(parts, batch_first=batch_first)
        mask = NT(masks, batch_first=batch_first, padding_value=torch.inf if additive else False)
        output = F.scaled_dot_product_attention(source, source, source, attn_mask=mask)
        expected = tuple(F.scaled_dot_product_attention(x, x, x, attn_mask=m) for x, m in zip(parts, masks))
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), parts),
            torch.autograd.grad(sum(x.sum() for x in expected), parts),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("additive", [True, False])
    def test_mask_broadcast(self, device, batch_first, additive):
        parts = [torch.randn(2, n, 4, device=device, requires_grad=True) for n in (3, 2)]
        shapes = [(1, 1, 3), (2, 2, 1)]
        if additive:
            masks = [torch.randn(shape, device=device, requires_grad=True) for shape in shapes]
        else:
            masks = [torch.ones(shape, dtype=torch.bool, device=device) for shape in shapes]
        source = NT(parts, batch_first=batch_first)
        mask = NT(masks, batch_first=batch_first, padding_value=torch.inf if additive else True)
        output = F.scaled_dot_product_attention(source, source, source, attn_mask=mask)
        expected = tuple(F.scaled_dot_product_attention(x, x, x, attn_mask=m) for x, m in zip(parts, masks))
        torch.testing.assert_close(output.unbind(0 if batch_first else 1), expected, atol=1e-5, rtol=1e-5)
        inputs = parts + masks if additive else parts
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs),
            torch.autograd.grad(sum(x.sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_nonfinite_padding(self, device):
        parts = [torch.randn(2, n, 4, device=device, requires_grad=True) for n in (1, 2)]
        source = NT(parts, padding_value=torch.inf)
        mask = torch.zeros(2, 1, 2, 2, device=device)
        mask[0, :, 1, :] = torch.nan
        mask[0, :, :, 1] = torch.inf
        mask.requires_grad_()
        output = F.scaled_dot_product_attention(source, source, source, attn_mask=mask)
        expected = tuple(
            F.scaled_dot_product_attention(x, x, x, attn_mask=m[:, : x.size(1), : x.size(1)])
            for x, m in zip(parts, mask)
        )
        torch.testing.assert_close(output.unbind(), expected, atol=1e-5, rtol=1e-5)
        inputs = (*parts, mask)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs),
            torch.autograd.grad(sum(x.sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("query_heads,enable_gqa", [(1, False), (4, True)])
    def test_mask_head_broadcast(self, device, query_heads, enable_gqa):
        queries = [torch.randn(query_heads, n, 4, device=device, requires_grad=True) for n in (2, 3)]
        keys = [torch.randn(2, n, 4, device=device, requires_grad=True) for n in ((5, 5) if enable_gqa else (3, 5))]
        masks = [
            torch.randn(max(query_heads, 2), q.size(1), k.size(1), device=device, requires_grad=True)
            for q, k in zip(queries, keys)
        ]
        key = NT(keys)
        output = F.scaled_dot_product_attention(NT(queries), key, key, attn_mask=NT(masks), enable_gqa=enable_gqa)
        expected = tuple(
            F.scaled_dot_product_attention(q, k, k, attn_mask=m, enable_gqa=enable_gqa)
            for q, k, m in zip(queries, keys, masks)
        )
        torch.testing.assert_close(output.unbind(), expected, atol=1e-5, rtol=1e-5)
        inputs = queries + keys + masks
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs),
            torch.autograd.grad(sum(x.sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("query_heads,key_heads", [((1, 1), (2, 2)), ((2, 1), (1, 2))])
    def test_ragged_head_broadcast(self, device, query_heads, key_heads):
        queries = [torch.randn(h, 3, 4, device=device, requires_grad=True) for h in query_heads]
        keys = [torch.randn(h, n, 4, device=device, requires_grad=True) for h, n in zip(key_heads, (3, 5))]
        masks = [torch.randn(2, 3, n, device=device, requires_grad=True) for n in (3, 5)]
        key = NT(keys)
        output = F.scaled_dot_product_attention(NT(queries), key, key, attn_mask=NT(masks))
        expected = tuple(F.scaled_dot_product_attention(q, k, k, attn_mask=m) for q, k, m in zip(queries, keys, masks))
        torch.testing.assert_close(output.unbind(), expected, atol=1e-5, rtol=1e-5)
        inputs = queries + keys + masks
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs),
            torch.autograd.grad(sum(x.sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_nonleading_shared_keys(self, device):
        queries = [torch.randn(2, n, 4, device=device, requires_grad=True) for n in (1, 2)]
        key = torch.randn(2, 2, 4, device=device, requires_grad=True)
        mask = torch.randn(2, 2, 2, device=device, requires_grad=True)
        output = F.scaled_dot_product_attention(NT(queries, batch_first=False), key, key, attn_mask=mask)
        expected = tuple(F.scaled_dot_product_attention(q, key, key, attn_mask=mask[:, : q.size(1)]) for q in queries)
        torch.testing.assert_close(output.unbind(1), expected, atol=1e-5, rtol=1e-5)
        inputs = [*queries, key, mask]
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), inputs),
            torch.autograd.grad(sum(x.sum() for x in expected), inputs),
            atol=1e-5,
            rtol=1e-5,
        )

    @pytest.mark.parametrize("nested", [None, "key", "value"])
    def test_nonleading_dense_keys(self, device, nested):
        queries = [torch.randn(n, 4, device=device) for n in (2, 3)]
        key = torch.randn(5, 2, 4, device=device)
        packed = NT(key.unbind(1), batch_first=False)
        masks = [torch.randn(n, 5, device=device) for n in (2, 3)]
        output = F.scaled_dot_product_attention(
            NT(queries, batch_first=False),
            packed if nested == "key" else key,
            packed if nested == "value" else key,
            attn_mask=NT(masks, batch_first=False),
        )
        expected = tuple(
            F.scaled_dot_product_attention(q, k, k, attn_mask=m) for q, k, m in zip(queries, key.unbind(1), masks)
        )
        torch.testing.assert_close(output.unbind(1), expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dtype,offset", [(torch.float16, 4096.0), (torch.bfloat16, 256.0)])
    def test_float_mask_precision(self, device, dtype, offset):
        queries = [torch.zeros(1, n, 4, device=device, dtype=dtype) for n in (1, 2)]
        key = torch.zeros(1, 2, 4, device=device, dtype=dtype)
        value = torch.stack((key[:, 0], key[:, 1] + 1), dim=1)
        mask = torch.tensor([[offset, offset + 1]], device=device, requires_grad=True)
        output = F.scaled_dot_product_attention(NT(queries), NT([key, key]), NT([value, value]), attn_mask=mask)
        expected = tuple(F.scaled_dot_product_attention(q, key, value, attn_mask=mask) for q in queries)
        torch.testing.assert_close(output.unbind(), expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.values().sum(), mask), torch.autograd.grad(sum(x.sum() for x in expected), mask)
        )

    def test_nonleading_nested_mask(self):
        device = torch.device("cpu")
        dtype = torch.float32
        query_elems = [
            torch.randn(2, 4, 8, device=device, dtype=dtype),
            torch.randn(2, 3, 8, device=device, dtype=dtype),
        ]
        key_elems = [
            torch.randn(2, 5, 8, device=device, dtype=dtype),
            torch.randn(2, 4, 8, device=device, dtype=dtype),
        ]
        value_elems = [
            torch.randn(2, 5, 8, device=device, dtype=dtype),
            torch.randn(2, 4, 8, device=device, dtype=dtype),
        ]
        masks = [
            torch.ones(2, 4, 5, device=device, dtype=torch.bool),
            torch.ones(2, 3, 4, device=device, dtype=torch.bool),
        ]
        masks[0][:, :, -1] = False
        masks[1][:, -1, :] = False

        query = NT(query_elems, batch_first=False)
        key = NT(key_elems, batch_first=False)
        value = NT(value_elems, batch_first=False)
        attn_mask = NT(masks, batch_first=False)

        output = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0)
        reference = NT(
            [
                F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=0.0)
                for q, k, v, m in zip(query_elems, key_elems, value_elems, masks)
            ],
            **reference_options(query),
        )
        assert_close(output, reference, atol=1e-5, rtol=1e-5)

    def test_sdpa_batched_mask(self, device, float_dtype):
        query = NT(
            [
                torch.randn(2, 6, 16, device=device, dtype=float_dtype),
                torch.randn(2, 6, 16, device=device, dtype=float_dtype),
            ]
        )
        mask = torch.ones(2, 2, 6, 6, dtype=torch.bool, device=device)
        mask[0, :, :, -1] = False
        mask[1, :, -1, :] = False
        output = F.scaled_dot_product_attention(query, query, query, attn_mask=mask, dropout_p=0.0)
        reference = NT(
            [F.scaled_dot_product_attention(q, q, q, attn_mask=mask[i], dropout_p=0.0) for i, q in enumerate(query)],
            **reference_options(query),
        )
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-5, 1e-5),
            fp16=(1e-3, 1e-3),
            bf16=(5e-3, 5e-3),
        )
        assert_close(output, reference, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("checkpointed", [False, True])
    def test_sdpa_matches_reference(self, device, float_dtype, checkpointed):
        query_parts = [
            torch.randn(2, length, 8, device=device, dtype=float_dtype, requires_grad=True) for length in (6, 4)
        ]
        key_parts = [
            torch.randn(2, length, 8, device=device, dtype=float_dtype, requires_grad=True) for length in (7, 3)
        ]
        value_parts = [
            torch.randn(2, length, 8, device=device, dtype=float_dtype, requires_grad=True) for length in (7, 3)
        ]
        reference_query = [part.detach().clone().requires_grad_() for part in query_parts]
        reference_key = [part.detach().clone().requires_grad_() for part in key_parts]
        reference_value = [part.detach().clone().requires_grad_() for part in value_parts]
        query = NT(query_parts)
        key = NT(key_parts)
        value = NT(value_parts)
        if checkpointed:
            from torch.utils.checkpoint import checkpoint

            output = checkpoint(
                lambda q, k, v: F.scaled_dot_product_attention(q, k, v, dropout_p=0.0),
                query,
                key,
                value,
                use_reentrant=False,
            )
        else:
            output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        reference = [
            F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            for q, k, v in zip(reference_query, reference_key, reference_value)
        ]
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-5, 1e-5),
            fp16=(1e-3, 1e-3),
            bf16=(5e-3, 5e-3),
        )
        for actual, expected in zip(output, reference):
            assert_close(actual, expected, atol=atol, rtol=rtol)

        weights = [torch.randn_like(element) for element in reference]
        loss = sum((element * weight).sum() for element, weight in zip(output, weights))
        reference_loss = sum((element * weight).sum() for element, weight in zip(reference, weights))
        gradients = torch.autograd.grad(loss, (*query_parts, *key_parts, *value_parts))
        reference_gradients = torch.autograd.grad(
            reference_loss,
            (*reference_query, *reference_key, *reference_value),
        )
        for actual, expected in zip(gradients, reference_gradients):
            assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_sdpa_is_causal(self, device, float_dtype):
        query, key, value = (
            NT([torch.randn(2, length, 8, device=device, dtype=float_dtype) for length in (6, 4)]) for _ in range(3)
        )
        output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        reference = [F.scaled_dot_product_attention(q, k, v, is_causal=True) for q, k, v in zip(query, key, value)]
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-5, 1e-5),
            fp16=(1e-3, 1e-3),
            bf16=(5e-3, 5e-3),
        )
        for actual, expected in zip(output, reference):
            assert_close(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Native FlashAttention requires CUDA")
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("kind", ["bidirectional", "causal", "cross"])
    def test_inductor_dynamic_training(self, batch_first, kind):
        if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Native BF16 FlashAttention requires an Ampere-or-newer GPU")
        from itertools import accumulate

        from torch.nn.attention import SDPBackend, sdpa_kernel

        class ProjectedAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.query = nn.Linear(32, 32)
                self.key = nn.Linear(32, 32)
                self.value = nn.Linear(32, 32)
                self.output = nn.Linear(32, 32)

            def forward(self, query, key, value):
                sequence_axis = 1 if batch_first else 0
                query = self.query(query).unflatten(-1, (4, 8)).transpose(sequence_axis, 2)
                key = self.key(key).unflatten(-1, (4, 8)).transpose(sequence_axis, 2)
                value = self.value(value).unflatten(-1, (4, 8)).transpose(sequence_axis, 2)
                attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=kind == "causal")
                return self.output(attended.transpose(sequence_axis, 2).flatten(-2))

            def dense(self, query, key, value):
                query = self.query(query).unflatten(-1, (4, 8)).transpose(0, 1)
                key = self.key(key).unflatten(-1, (4, 8)).transpose(0, 1)
                value = self.value(value).unflatten(-1, (4, 8)).transpose(0, 1)
                attended = F.scaled_dot_product_attention(
                    query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), dropout_p=0.0, is_causal=kind == "causal"
                ).squeeze(0)
                return self.output(attended.transpose(0, 1).flatten(-2))

        model = ProjectedAttention().cuda().bfloat16()
        reference_model = ProjectedAttention().cuda().bfloat16()
        reference_model.load_state_dict(model.state_dict())
        query_patterns = ((2, 5, 5, 7), (3, 3, 6, 7), (1, 3, 5, 10), (4, 4, 6, 9))
        key_patterns = ((5, 2, 7, 5), (3, 7, 3, 6), (10, 1, 3, 5), (3, 8, 4, 7))
        torch.compiler.reset()
        compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=True)
        try:
            # Flash is a declared numerical backend here; unsupported configurations
            # must fail rather than silently changing to a padded or per-element path.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for index, query_lengths in enumerate(query_patterns):
                    key_lengths = key_patterns[index] if kind == "cross" else query_lengths
                    parts = tuple(
                        [
                            torch.randn(length, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                            for length in lengths
                        ]
                        for lengths in (query_lengths, key_lengths, key_lengths)
                    )
                    reference_parts = tuple([part.detach().clone().requires_grad_() for part in side] for side in parts)
                    nested = tuple(NT(side, ragged_dims=(0,), batch_first=batch_first) for side in parts)
                    model.zero_grad(set_to_none=True)
                    reference_model.zero_grad(set_to_none=True)
                    output = compiled(*nested)
                    expected = [reference_model.dense(q, k, v) for q, k, v in zip(*reference_parts)]
                    assert output.batch_first is batch_first
                    assert output.ragged_dims == (0,)
                    assert output.element_sizes().tolist() == [[length, 32] for length in query_lengths]
                    assert output.packed_offsets(device="cpu").tolist() == [0, *accumulate(query_lengths)]
                    assert output.ragged_level_offsets(0, device="cpu").tolist() == [0, *accumulate(query_lengths)]
                    for actual, reference in zip(output.unbind(0 if batch_first else 1), expected):
                        assert_close(actual, reference, atol=5e-3, rtol=2e-2)

                    # Consume the returned wrapper in eager code, exercising the
                    # forward/backward graph boundary as well as all Q/K/V inputs.
                    weights = [torch.randn_like(part) for part in expected]
                    loss = (output.values().float() * torch.cat(weights).float()).sum()
                    reference_loss = sum(
                        (part.float() * weight.float()).sum() for part, weight in zip(expected, weights)
                    )
                    loss.backward()
                    reference_loss.backward()
                    for side, reference_side in zip(parts, reference_parts):
                        for part, reference in zip(side, reference_side):
                            assert part.grad is not None and reference.grad is not None
                            assert torch.isfinite(part.grad).all()
                            assert_close(part.grad, reference.grad, atol=5e-3, rtol=2e-2)
                    for parameter, reference in zip(model.parameters(), reference_model.parameters()):
                        assert parameter.grad is not None and reference.grad is not None
                        assert torch.isfinite(parameter.grad).all()
                        assert_close(parameter.grad, reference.grad, atol=5e-2, rtol=2e-2)
        finally:
            torch.compiler.reset()

    def test_sdpa_mismatched_batch_lengths_raises(self):
        query = NT([torch.randn(2, 4, 8), torch.randn(2, 3, 8)])
        key = NT([torch.randn(2, 4, 8)])
        with pytest.raises(ValueError, match="NestedTensor batch length mismatch"):
            F.scaled_dot_product_attention(query, key, key, dropout_p=0.0)

    def test_sdpa_requires_nested_query(self):
        tensor_query = torch.randn(2, 2, 4, 8)
        key = NT([torch.randn(2, 4, 8)])
        with pytest.raises(TypeError):
            F.scaled_dot_product_attention(tensor_query, key, key, dropout_p=0.0)

    def test_sdpa_tensor_key_value(self, device, float_dtype):
        query = NT(
            [
                torch.randn(2, 6, 16, device=device, dtype=float_dtype),
                torch.randn(2, 4, 16, device=device, dtype=float_dtype),
            ]
        )
        output = F.scaled_dot_product_attention(query, query.tensor, query.tensor, dropout_p=0.0)
        reference = NT(
            [F.scaled_dot_product_attention(q, q, q, dropout_p=0.0) for q in query], **reference_options(query)
        )
        atol, rtol = low_precision_cuda_tolerances(
            device,
            float_dtype,
            default=(1e-5, 1e-5),
            fp16=(1e-3, 1e-3),
            bf16=(5e-3, 5e-3),
        )
        assert_close(output, reference, atol=atol, rtol=rtol)

    @staticmethod
    def _ragged_attention_reference(query, key, value, score_mod=None, scale=None):
        scale = scale if scale is not None else query.size(-1) ** -0.5
        outputs = []
        axis = 0 if query.batch_first else 1
        for index, (q, k, v) in enumerate(zip(query.unbind(axis), key.unbind(axis), value.unbind(axis))):
            heads, q_len, _ = q.shape
            kv_len = k.shape[1]
            scores = (q @ k.transpose(-1, -2)) * scale
            if score_mod is not None:
                head = torch.arange(heads, device=q.device).view(heads, 1, 1)
                q_idx = torch.arange(q_len, device=q.device).view(1, q_len, 1)
                kv_idx = torch.arange(kv_len, device=q.device).view(1, 1, kv_len)
                batch = torch.tensor(index, device=q.device)
                scores = score_mod(scores, batch, head, q_idx, kv_idx).broadcast_to(scores.shape)
            outputs.append(torch.softmax(scores, dim=-1) @ v)
        return NT(outputs, **reference_options(query))

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_eager_default_matches_sdpa(self, device):
        query = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 5, 16, device=device)])
        key = NT([torch.randn(4, 7, 16, device=device), torch.randn(4, 2, 16, device=device)])
        value = NT([torch.randn(4, 7, 8, device=device), torch.randn(4, 2, 8, device=device)])

        output = flex_attention(query, key, value)
        reference = NT(
            [F.scaled_dot_product_attention(q, k, v, dropout_p=0.0) for q, k, v in zip(query, key, value)],
            **reference_options(query),
        )
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_eager_cross_attention(self, device):
        # Eager ragged Flex with per-sequence q_len != kv_len must not shape-error.
        query = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 5, 16, device=device)])
        key = NT([torch.randn(4, 7, 16, device=device), torch.randn(4, 2, 16, device=device)])
        value = NT([torch.randn(4, 7, 16, device=device), torch.randn(4, 2, 16, device=device)])
        slopes = torch.arange(1, 5, device=device, dtype=torch.float32) * 0.1

        def score_mod(score, b, h, q_idx, kv_idx):
            return score - slopes[h] * (q_idx - kv_idx).abs()

        output = flex_attention(query, key, value, score_mod=score_mod)
        reference = self._ragged_attention_reference(query, key, value, score_mod)
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_nonlinear_score(self, device):
        # score_mod is an arbitrary transform, not necessarily an additive bias.
        query = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 7, 16, device=device)])
        key = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 7, 16, device=device)])
        value = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 7, 16, device=device)])

        def score_mod(score, b, h, q_idx, kv_idx):
            return score * 2

        output = flex_attention(query, key, value, score_mod=score_mod)
        reference = self._ragged_attention_reference(query, key, value, score_mod)
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_broadcast_score(self, device):
        # score_mod may return a broadcastable result rather than a fully expanded (heads, q, kv).
        query = NT([torch.randn(4, 5, 16, device=device), torch.randn(4, 2, 16, device=device)])
        key = NT([torch.randn(4, 5, 16, device=device), torch.randn(4, 2, 16, device=device)])
        value = NT([torch.randn(4, 5, 16, device=device), torch.randn(4, 2, 16, device=device)])

        def score_mod(score, b, h, q_idx, kv_idx):
            return q_idx.to(score.dtype)

        output = flex_attention(query, key, value, score_mod=score_mod)
        reference = self._ragged_attention_reference(query, key, value, score_mod)
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(flex_attention is None, reason="FlexAttention not available")
    def test_flex_eager_preserves_batch_first(self, device):
        query = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 5, 16, device=device)], batch_first=False)
        key = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 5, 16, device=device)], batch_first=False)
        value = NT([torch.randn(4, 3, 16, device=device), torch.randn(4, 5, 16, device=device)], batch_first=False)

        def score_mod(score, b, h, q_idx, kv_idx):
            return score * 2

        output = flex_attention(query, key, value, score_mod=score_mod)
        assert output.batch_first is False
        reference = self._ragged_attention_reference(query, key, value, score_mod)
        assert_close(output, reference, atol=1e-4, rtol=1e-4)

    def test_key_value_lengths(self):
        query = NT(torch.randn(1, 2, 4), torch.randn(1, 3, 4))
        value = NT(torch.randn(1, 3, 4), torch.randn(1, 2, 4))
        with pytest.raises(RuntimeError, match="sequence lengths"):
            F.scaled_dot_product_attention(query, query, value)

    @pytest.mark.parametrize(("query_width", "value_width"), [(4, 3), (4, 7), (16, 32)])
    def test_value_width(self, device, query_width, value_width):
        if device.type != "cuda":
            pytest.skip("native varlen attention requires CUDA")
        queries = [
            torch.randn(2, length, query_width, device=device, dtype=torch.bfloat16, requires_grad=True)
            for length in (2, 4)
        ]
        keys = [torch.randn_like(query, requires_grad=True) for query in queries]
        values = [
            torch.randn(2, length, value_width, device=device, dtype=torch.bfloat16, requires_grad=True)
            for length in (2, 4)
        ]
        actual = F.scaled_dot_product_attention(NT(queries), NT(keys), NT(values))
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            expected = [F.scaled_dot_product_attention(q, k, v) for q, k, v in zip(queries, keys, values)]
        for result, reference in zip(actual, expected):
            assert result.shape == reference.shape
            torch.testing.assert_close(result, reference, atol=0.02, rtol=0.02)

        leaves = (*queries, *keys, *values)
        actual_grads = torch.autograd.grad(actual.values().square().sum(), leaves)
        expected_grads = torch.autograd.grad(sum(part.square().sum() for part in expected), leaves)
        for result, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(result, reference, atol=0.04, rtol=0.04)


class TestSequenceLosses:

    def test_ctc_loss(self):
        torch.manual_seed(1016)
        vocab = 5
        logits = [
            torch.log_softmax(torch.randn(3, vocab), dim=-1),
            torch.log_softmax(torch.randn(2, vocab), dim=-1),
        ]
        targets = [torch.tensor([1, 2], dtype=torch.long), torch.tensor([2], dtype=torch.long)]
        nt_logits = NT(logits)
        nt_targets = NT(targets)
        input_lengths = torch.tensor([len(l) for l in logits], dtype=torch.long)  # noqa: E741
        target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)  # noqa: E741

        output = F.ctc_loss(nt_logits, nt_targets, input_lengths, target_lengths, reduction="sum")

        padded_logits = nt_logits.tensor.transpose(0, 1)
        targets_concat = torch.cat(targets, dim=0)
        reference = F.ctc_loss(padded_logits, targets_concat, input_lengths, target_lengths, reduction="sum")

        assert_close(output, reference, atol=1e-6, rtol=1e-6)


class TestSoftmaxFamily:

    def test_gumbel_softmax(self, device, float_dtype):
        nt = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        torch.manual_seed(1016)
        reference = nt.packed_like(F.gumbel_softmax(nt.values(), dim=-1))
        torch.manual_seed(1016)
        output = F.gumbel_softmax(nt, dim=-1)
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_log_softmax(self, device, float_dtype):
        nt = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        assert_nested_function_matches(F.log_softmax, nt, dim=-1)

    def test_softmax(self, device, float_dtype):
        nt = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        assert_nested_function_matches(F.softmax, nt, dim=-1)

    def test_softmax_accepts_positive_dim(self, device, float_dtype):
        nt = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        output = F.softmax(nt, dim=2)
        reference = F.softmax(nt.tensor, dim=2)
        assert_close(output, reference)

    @pytest.mark.parametrize("op", [F.softmax, F.log_softmax, F.softmin])
    def test_softmax_family_nonleading_ragged_axis(self, op, device, float_dtype):
        nt = NT(
            [
                torch.randn(2, 3, 3, device=device, dtype=float_dtype),
                torch.randn(2, 5, 5, device=device, dtype=float_dtype),
            ]
        )
        output = op(nt, dim=-1)
        reference = NT([op(t, dim=-1) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("op", [F.softmax, F.log_softmax, F.softmin])
    def test_softmax_family_ragged_axis(self, op, device, float_dtype):
        nt = NT(
            [
                torch.tensor([1.0, 2.0], device=device, dtype=float_dtype),
                torch.tensor([3.0, 4.0, 5.0], device=device, dtype=float_dtype),
            ]
        )
        output = op(nt, dim=1)
        reference = NT([op(t, dim=0) for t in nt], **reference_options(nt))
        assert_close(output, reference, atol=1e-6, rtol=1e-6)

    def test_softmin(self, device, float_dtype):
        nt = nested_rand([(2, 4), (3, 4)], device, float_dtype)
        assert_nested_function_matches(F.softmin, nt, dim=-1)

    @pytest.mark.parametrize("hard", (False, True))
    @pytest.mark.parametrize("dim", (1, -1))
    def test_compiled_noise_derivatives(self, device, dim, hard):
        torch.compiler.reset()
        template = NT(
            [
                torch.randn(2, 3, device=device, dtype=torch.float64),
                torch.randn(4, 3, device=device, dtype=torch.float64),
            ],
            ragged_dims=(0,),
        )
        values = template.values().detach().requires_grad_()
        reference_values = values.detach().clone().requires_grad_()
        torch.manual_seed(918)
        noise = -torch.empty_like(reference_values).exponential_().log()
        parts = list((reference_values + noise).split((2, 4)))
        references = [F.softmax(part / 0.7, dim=dim - 1 if dim > 0 else dim) for part in parts]
        if hard:
            references = [
                torch.zeros_like(part).scatter_(
                    dim - 1 if dim > 0 else dim, part.argmax(dim - 1 if dim > 0 else dim, keepdim=True), 1
                )
                - part.detach()
                + part
                for part in references
            ]
        expected = torch.cat(references)
        run = torch.compile(
            lambda source, packed: F.gumbel_softmax(source.packed_like(packed), tau=0.7, hard=hard, dim=dim).values(),
            backend="aot_eager",
            fullgraph=True,
            dynamic=True,
        )
        torch.manual_seed(918)
        actual = run(template, values)
        assert_close(actual, expected)
        cotangent = torch.randn_like(actual)
        assert_close(
            torch.autograd.grad(actual, values, cotangent)[0],
            torch.autograd.grad(expected, reference_values, cotangent)[0],
        )

    def test_compiled_ragged_groups(self, device):
        torch.compiler.reset()
        source = NT(
            [
                torch.randn(2, 3, 4, device=device, dtype=torch.float64),
                torch.randn(4, 2, 4, device=device, dtype=torch.float64),
            ],
            ragged_dims=(0, 1),
        )
        packed = source.values().detach().requires_grad_()
        run = torch.compile(
            lambda template, values: F.gumbel_softmax(template.packed_like(values), hard=True, dim=2),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
        )
        output = run(source, packed)
        for part in output:
            assert_close(part.sum(1), torch.ones_like(part.sum(1)))
            assert torch.all((part == 0) | (part == 1))
        gradient = torch.autograd.grad(output.values(), packed, torch.randn_like(output.values()))[0]
        assert torch.isfinite(gradient).all()
        assert gradient.count_nonzero() > 0

    def test_compiled_softmin_derivatives(self, device):
        torch.compiler.reset()
        source = NT([torch.randn(rows, 3, device=device, dtype=torch.float64) for rows in (2, 4)], ragged_dims=(0,))
        values = source.values().detach().requires_grad_()
        reference_values = values.detach().clone().requires_grad_()
        expected = torch.cat([F.softmin(part, dim=0) for part in reference_values.split((2, 4))])
        run = torch.compile(
            lambda template, packed: F.softmin(template.packed_like(packed), dim=1).values(),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
        )
        actual = run(source, values)
        assert_close(actual, expected)
        cotangent = torch.randn_like(actual)
        assert_close(
            torch.autograd.grad(actual, values, cotangent)[0],
            torch.autograd.grad(expected, reference_values, cotangent)[0],
        )

    def test_empty_hard_axis(self, device):
        parts = [torch.empty(0, 3, device=device), torch.randn(2, 3, device=device)]
        source = NT(parts, ragged_dims=(0,))
        assert F.gumbel_softmax(source, hard=False, dim=1)[0].shape == parts[0].shape
        with pytest.raises(IndexError, match="non-zero size"):
            F.gumbel_softmax(parts[0], hard=True, dim=0)
        with pytest.raises(IndexError, match="non-zero size"):
            F.gumbel_softmax(source, hard=True, dim=1)


class TestUnfoldFold:

    def test_unfold_and_fold_round_trip(self, device, float_dtype):
        nt = NT(
            [
                torch.arange(1.0, 10.0, device=device, dtype=float_dtype).view(1, 1, 3, 3),
                torch.ones(1, 1, 3, 3, device=device, dtype=float_dtype),
            ]
        )
        output = F.unfold(nt, kernel_size=2, stride=1)
        reference = NT([F.unfold(t, kernel_size=2, stride=1) for t in nt], **reference_options(nt))
        assert_close(output, reference)

        unfolded = output
        output = F.fold(unfolded, output_size=(3, 3), kernel_size=2, stride=1)
        reference = NT(
            [F.fold(t, output_size=(3, 3), kernel_size=2, stride=1) for t in unfolded], **reference_options(unfolded)
        )
        assert_close(output, reference, atol=1e-6, rtol=1e-6)


class TestCrossEntropy:
    r"""PyTorch class-axis cross entropy retaining native target positions."""

    @staticmethod
    def _logits_and_targets(device, float_dtype):
        logits = NestedTensor(
            [
                torch.randn(2, 5, device=device, dtype=float_dtype),
                torch.randn(3, 5, device=device, dtype=float_dtype),
            ]
        )
        targets = NestedTensor(
            [
                torch.randint(0, 5, (2,), device=device),
                torch.randint(0, 5, (3,), device=device),
            ]
        )
        return logits.movedim(-1, 1), targets

    @pytest.mark.parametrize("reduction", ["mean", "none"])
    def test_compiled_variable_lengths_and_gradients(self, reduction):
        def loss(logits, targets):
            return F.cross_entropy(logits.movedim(-1, 1), targets, reduction=reduction, label_smoothing=0.1)

        compiled = torch.compile(loss, backend="aot_eager", fullgraph=True, dynamic=True)
        for lengths in ((2, 3), (3, 5)):
            logits = [torch.randn(length, 5, dtype=torch.float64, requires_grad=True) for length in lengths]
            targets = [torch.randint(5, (length,)) for length in lengths]
            output = compiled(NestedTensor(logits, ragged_dims=(0,)), NestedTensor(targets, ragged_dims=(0,)))
            values = output.values() if isinstance(output, NestedTensor) else output

            reference_logits = [part.detach().clone().requires_grad_() for part in logits]
            reference = F.cross_entropy(
                torch.cat(reference_logits), torch.cat(targets), reduction=reduction, label_smoothing=0.1
            )
            torch.testing.assert_close(values, reference)
            gradients = torch.autograd.grad(values.sum(), logits)
            reference_gradients = torch.autograd.grad(reference.sum(), reference_logits)
            for gradient, reference_gradient in zip(gradients, reference_gradients):
                torch.testing.assert_close(gradient, reference_gradient)

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_matches_dense_on_packed_rows(self, device, float_dtype, reduction):
        # Logical input is (B, C, L); its packed rows are (sum(L), C).
        logits, targets = self._logits_and_targets(device, float_dtype)
        output = F.cross_entropy(logits, targets, reduction=reduction)
        reference = F.cross_entropy(logits.values(), targets.values(), reduction=reduction)
        torch.testing.assert_close(output, reference)

    def test_weight_ignore_index(self, device, float_dtype):
        logits, targets = self._logits_and_targets(device, float_dtype)
        weight = torch.rand(5, device=device, dtype=float_dtype)
        ignore_index = int(targets[0][0])

        kwargs = {"weight": weight, "ignore_index": ignore_index}
        torch.testing.assert_close(
            F.cross_entropy(logits, targets, **kwargs),
            F.cross_entropy(logits.values(), targets.values(), **kwargs),
        )

    def test_unreduced_multi_ragged(self, device, float_dtype):
        # The generic path concatenates into one (rows, C) matrix, which flattens this away.
        logits = NestedTensor(
            [
                torch.randn(2, 2, 5, device=device, dtype=float_dtype),
                torch.randn(3, 3, 5, device=device, dtype=float_dtype),
            ]
        )
        targets = NestedTensor(
            [
                torch.randint(0, 5, (2, 2), device=device),
                torch.randint(0, 5, (3, 3), device=device),
            ]
        )
        output = F.cross_entropy(logits.movedim(-1, 1), targets, reduction="none")
        assert [tuple(element.shape) for element in output] == [(2, 2), (3, 3)]

        reference = NestedTensor(
            [
                -torch.log_softmax(element, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
                for element, target in zip(logits, targets)
            ],
            ragged_dims=targets.ragged_dims,
        )
        torch.testing.assert_close(output.values(), reference.values())

    def test_preserves_autograd(self, device, float_dtype):
        values = torch.randn(5, 5, device=device, dtype=float_dtype, requires_grad=True)
        logits = NestedTensor([values[:2], values[2:]])
        targets = NestedTensor([torch.randint(0, 5, (2,), device=device), torch.randint(0, 5, (3,), device=device)])
        loss = F.cross_entropy(logits.movedim(-1, 1), targets)
        assert loss.requires_grad
        loss.backward()
        assert values.grad is not None

    def test_ignore_index_matches_dense(self, device, float_dtype):
        logits, targets = self._logits_and_targets(device, float_dtype)

        # An ignored sentinel is allowed to sit outside the class range.
        sentinel = NestedTensor(
            [
                torch.tensor([999, 1], device=device),
                torch.tensor([0, 1, 999], device=device),
            ]
        )
        torch.testing.assert_close(
            F.cross_entropy(logits, sentinel, ignore_index=999),
            F.cross_entropy(logits.values(), sentinel.values(), ignore_index=999),
        )

    def test_label_range_errors(self, device, float_dtype, request):
        if device.type == "cuda" and os.environ.get("DANLING_TEST_CUDA_ASSERT_CHILD") != "1":
            # A device assertion poisons the CUDA context even when caught. Execute
            # this same parametrized case in a fresh process, synchronizing below.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    "addopts=",
                    "-p",
                    "no:cacheprovider",
                    "-q",
                    request.node.nodeid,
                ],
                cwd=request.config.rootpath,
                env={**os.environ, "DANLING_TEST_CUDA_ASSERT_CHILD": "1"},
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            torch.testing.assert_close(torch.ones(1, device=device).sum(), torch.ones((), device=device))
            return
        # Clamping an invalid label into a valid class would score it silently; the dense
        # operator raises, so this must raise too.
        logits, _ = self._logits_and_targets(device, float_dtype)
        bad = NestedTensor(
            [
                torch.tensor([-5, 1], device=device),
                torch.tensor([0, 1, 2], device=device),
            ]
        )
        with pytest.raises((RuntimeError, IndexError), match="out of bounds|out of range|device-side assert"):
            F.cross_entropy(logits, bad, ignore_index=-100)
            if device.type == "cuda":
                torch.cuda.synchronize()

    def test_label_smoothing_matches_dense(self, device, float_dtype):
        logits, targets = self._logits_and_targets(device, float_dtype)
        torch.testing.assert_close(
            F.cross_entropy(logits, targets, label_smoothing=0.1),
            F.cross_entropy(logits.values(), targets.values(), label_smoothing=0.1),
        )

    @pytest.mark.parametrize("layout", ["sequence", "samples", "pair", "classification"])
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    @pytest.mark.parametrize("smoothing", [0.0, 0.1])
    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("probabilities", [False, True])
    def test_native_value_and_vjp(self, device, float_dtype, layout, reduction, smoothing, weighted, probabilities):

        classes = 5
        position_shapes = {
            "sequence": [(0,), (2,), (5,)],
            "samples": [(2, 0), (2, 2), (2, 5)],
            "pair": [(0, 3), (2, 4), (5, 2)],
            "classification": [(), (), ()],
        }[layout]
        ragged = {"sequence": (0,), "samples": (1,), "pair": (0, 1), "classification": ()}[layout]
        elements = [
            torch.randn(*shape, classes, device=device, dtype=float_dtype, requires_grad=True)
            for shape in position_shapes
        ]
        logits = NestedTensor(elements, ragged_dims=ragged).movedim(-1, 1)
        if probabilities:
            targets = [torch.randn_like(element).softmax(-1).detach().requires_grad_() for element in elements]
            native_target = NestedTensor(targets, ragged_dims=ragged).movedim(-1, 1)
        else:
            targets = [torch.randint(classes, shape, device=device) for shape in position_shapes]
            # Give ignored positions a sentinel outside the vocabulary, including an entire element.
            targets[1].fill_(999)
            native_target = NestedTensor(targets, ragged_dims=ragged)
            if layout == "pair":
                # Identical logical targets with a different packed ragged-axis order.
                native_target = NestedTensor([target.T for target in targets], ragged_dims=(0, 1)).transpose(-1, -2)
        weight = torch.linspace(0.2, 1.1, classes, dtype=float_dtype, device=device) if weighted else None
        kwargs = {
            "weight": weight,
            "label_smoothing": smoothing,
            "reduction": reduction,
            "ignore_index": -100 if probabilities else 999,
        }
        actual = F.cross_entropy(logits, native_target, **kwargs)
        objective = actual.sum() if reduction == "none" else actual
        leaves = elements + targets if probabilities else elements
        actual_gradient = torch.autograd.grad(objective, leaves)

        # Evaluate the complete equation independently in FP64 on the actual quantized data.
        # Grouping half-precision element losses and weight sums before a global mean introduces
        # an extra rounded denominator and can scale every reference gradient incorrectly.
        reference_elements = [element.detach().double().requires_grad_() for element in elements]
        reference_targets = (
            [target.detach().double().requires_grad_() for target in targets] if probabilities else targets
        )
        reference_weight = weight.detach().double() if weighted else None
        values, position_weights, gradient_scales = [], [], []
        target_gradient_scales = []
        for element, target in zip(reference_elements, reference_targets):
            log_probabilities = element.log_softmax(-1)
            if probabilities:
                distribution = (1.0 - smoothing) * target + smoothing / classes
                position_weights.append(torch.ones_like(target[..., 0]).reshape(-1))
            else:
                valid = target != 999
                safe_target = torch.where(valid, target, 0)
                distribution = (1.0 - smoothing) * F.one_hot(safe_target, classes).double() + smoothing / classes
                distribution = torch.where(valid.unsqueeze(-1), distribution, 0.0)
                selected_weight = (
                    reference_weight[safe_target] if weighted else torch.ones_like(valid, dtype=torch.float64)
                )
                position_weights.append(torch.where(valid, selected_weight, 0.0).reshape(-1))
            coefficient = distribution * reference_weight if weighted else distribution
            values.append(-(coefficient * log_probabilities).sum(-1))
            # Before cancellation, both terms of dL/dz = softmax(z) * sum(coefficient)
            # - coefficient are bounded by this row's total coefficient mass.
            gradient_scales.append(coefficient.sum(-1, keepdim=True).detach().expand_as(element))
            if probabilities:
                target_scale = (1.0 - smoothing) * log_probabilities.detach().abs()
                target_gradient_scales.append(target_scale * reference_weight if weighted else target_scale)
        reference = torch.cat([value.reshape(-1) for value in values]).sum()
        denominator = torch.cat(position_weights).sum()
        if reduction == "mean":
            reference = reference / denominator
            gradient_scales = [scale / denominator for scale in gradient_scales]
            target_gradient_scales = [scale / denominator for scale in target_gradient_scales]
        expected = NestedTensor(values, ragged_dims=ragged)
        if reduction == "none":
            torch.testing.assert_close(actual.element_sizes(), expected.element_sizes())
            assert actual.ragged_dims == expected.ragged_dims
            actual_values, expected_values = actual.values(), expected.values()
        else:
            actual_values, expected_values = actual, reference
        reference_leaves = reference_elements + reference_targets if probabilities else reference_elements
        expected_gradient = torch.autograd.grad(reference, reference_leaves)
        if float_dtype in (torch.float16, torch.bfloat16):
            # Native CE stores log probabilities, loss/weight totals and backward products in
            # the requested dtype. Eight elementary roundings bound the composed coefficient,
            # normalization and subtractive backward arithmetic: gamma_8 = 8u / (1 - 8u).
            # Use the non-cancelled derivative scale rather than demanding a relative match
            # to a tiny gradient; ignored rows must still be exactly zero.
            info = torch.finfo(float_dtype)
            unit_roundoff = info.eps / 2
            gamma = 8 * unit_roundoff / (1 - 8 * unit_roundoff)
            subnormal_step = info.tiny * info.eps
            value_error = (actual_values.double() - expected_values).abs()
            assert torch.all(value_error <= gamma * expected_values.abs() + subnormal_step)
            for actual_grad, expected_grad, scale in zip(
                actual_gradient, expected_gradient, gradient_scales + target_gradient_scales
            ):
                assert torch.all((actual_grad.double() - expected_grad).abs() <= gamma * scale + subnormal_step)
                torch.testing.assert_close(
                    actual_grad[scale == 0], torch.zeros_like(actual_grad[scale == 0]), atol=0.0, rtol=0.0
                )
        else:
            # Retain the previous float32/float64 tolerances after rounding the FP64 equation
            # to the result dtype. This checks the intended equation, not another grouped CE.
            torch.testing.assert_close(actual_values, expected_values.to(float_dtype))
            for actual_grad, expected_grad in zip(actual_gradient, expected_gradient):
                torch.testing.assert_close(
                    actual_grad,
                    expected_grad.to(float_dtype),
                    atol=1e-5 if float_dtype != torch.float64 else 1e-12,
                    rtol=1e-5,
                )

    def test_all_ignored_gradients(self, device, float_dtype):
        elements = [torch.randn(n, 5, device=device, dtype=float_dtype, requires_grad=True) for n in (2, 4)]
        logits = NestedTensor(elements).movedim(-1, 1)
        targets = NestedTensor([torch.full((n,), 999, device=device) for n in (2, 4)])
        loss = F.cross_entropy(logits, targets, ignore_index=999, label_smoothing=0.1)
        assert loss.isnan()
        for gradient in torch.autograd.grad(loss, elements):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_explicit_class_axis(self, device, float_dtype):
        logits = NestedTensor(
            [torch.randn(2, 5, device=device, dtype=float_dtype), torch.randn(3, 5, device=device, dtype=float_dtype)]
        )
        targets = NestedTensor(
            [torch.zeros(2, dtype=torch.long, device=device), torch.zeros(3, dtype=torch.long, device=device)]
        )
        with pytest.raises(ValueError, match=r"movedim\(-1, 1\)"):
            F.cross_entropy(logits, targets)

    @pytest.mark.parametrize("probabilities", [False, True])
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_dense_target_positions(self, device, float_dtype, probabilities, reduction):

        lengths, classes = (0, 2, 5), 5
        values = torch.randn(3, classes, 5, device=device, dtype=float_dtype, requires_grad=True)
        if probabilities:
            target_elements = [
                torch.randn(classes, n, device=device, dtype=float_dtype).softmax(0).requires_grad_() for n in lengths
            ]
            targets = NestedTensor(target_elements, ragged_dims=(1,))
        else:
            target_elements = [torch.randint(classes, (n,), device=device) for n in lengths]
            targets = NestedTensor(target_elements, ragged_dims=(0,))
        result = F.cross_entropy(values, targets, label_smoothing=0.1, reduction=reduction)
        actual = result.sum() if reduction == "none" else result
        gradient = torch.autograd.grad(actual, values)[0]
        reference_parts = [
            F.cross_entropy(
                values[i : i + 1, :, :n], target.unsqueeze(0), label_smoothing=0.1, reduction="none"
            ).squeeze(0)
            for i, (n, target) in enumerate(zip(lengths, target_elements))
        ]
        reference = sum(part.sum() for part in reference_parts)
        if reduction == "mean":
            reference = reference / sum(lengths)
        if reduction == "none":
            torch.testing.assert_close(result.values(), torch.cat(reference_parts))
        else:
            torch.testing.assert_close(result, reference)
        torch.testing.assert_close(gradient, torch.autograd.grad(reference, values)[0])

    @pytest.mark.parametrize("probabilities", [False, True])
    def test_dense_targets_follow_logical_shape(self, device, float_dtype, probabilities):

        elements = [torch.randn(n, 5, device=device, dtype=float_dtype, requires_grad=True) for n in (2, 5)]
        logits = NestedTensor(elements, ragged_dims=(0,)).movedim(-1, 1)
        targets = (
            torch.randn(2, 5, 5, device=device, dtype=float_dtype).softmax(1)
            if probabilities
            else torch.randint(5, (2, 5), device=device)
        )
        result = F.cross_entropy(logits, targets, label_smoothing=0.1, reduction="sum")
        gradient = torch.autograd.grad(result, elements)
        reference = sum(
            F.cross_entropy(
                element.T.unsqueeze(0),
                targets[i : i + 1, :, :n] if probabilities else targets[i : i + 1, :n],
                label_smoothing=0.1,
                reduction="sum",
            )
            for i, (n, element) in enumerate(zip((2, 5), elements))
        )
        torch.testing.assert_close(result, reference)
        for actual, expected in zip(gradient, torch.autograd.grad(reference, elements)):
            torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="shapes must match"):
            F.cross_entropy(logits, targets[0], label_smoothing=0.1)

    @pytest.mark.parametrize("classes", [2, 3, 5])
    @pytest.mark.parametrize("native_input,batch_first", [(False, True), (False, False), (True, True)])
    def test_probability_target_axes(self, device, classes, native_input, batch_first):

        # The class count can match the batch size or a static position extent.
        # Check both VJPs even when swapping axes would preserve the shape.
        elements = [
            torch.randn(*shape, classes, dtype=torch.float64, device=device).requires_grad_()
            for shape in [(2, 3, 3), (4, 2, 3)]
        ]
        if not native_input:
            elements = [element.detach().softmax(-1).requires_grad_() for element in elements]
        native = NestedTensor(elements, ragged_dims=(0, 1)).movedim(-1, 1).transpose(2, 3)
        logical_elements = [element.movedim(-1, 0).transpose(1, 2) for element in elements]
        dense = torch.randn(tuple(native.shape), dtype=torch.float64, device=device)
        if native_input:
            dense = dense.softmax(1)
        dense.requires_grad_()
        logits, targets = (native, dense) if native_input else (dense, native)
        if not batch_first:
            targets = targets.transpose(0, 1)
        weights = torch.linspace(0.2, 1.1, classes, dtype=torch.float64, device=device)
        kwargs = {"weight": weights, "label_smoothing": 0.17, "reduction": "none"}
        leaves = elements + [dense]
        result = F.cross_entropy(logits, targets, **kwargs)
        actual_gradients = torch.autograd.grad(result.sum(), leaves)

        # Form rows directly from each element's logical class axis and slice the supplied
        # dense storage. This reference is independent of the NestedTensor packed permutation.
        input_rows, target_rows, logical_shapes = [], [], []
        for index, element in enumerate(logical_elements):
            logical_shape = tuple(element.shape[1:])
            slices = (index, slice(None), *(slice(0, extent) for extent in logical_shape))
            dense_element = dense[slices]
            input_element, target_element = (element, dense_element) if native_input else (dense_element, element)
            input_rows.append(input_element.movedim(0, -1).reshape(-1, classes))
            target_rows.append(target_element.movedim(0, -1).reshape(-1, classes))
            logical_shapes.append(logical_shape)
        expected = F.cross_entropy(torch.cat(input_rows), torch.cat(target_rows), **kwargs)
        assert result.ragged_dims == (1, 0)
        assert [tuple(element.shape) for element in result] == logical_shapes
        offset = 0
        for actual_element, shape in zip(result, logical_shapes):
            positions = math.prod(shape)
            torch.testing.assert_close(actual_element, expected[offset : offset + positions].reshape(shape))
            offset += positions
        for actual, expected_gradient in zip(actual_gradients, torch.autograd.grad(expected.sum(), leaves)):
            torch.testing.assert_close(actual, expected_gradient)

    @pytest.mark.parametrize("probabilities", [False, True])
    def test_vector_class_axis(self, device, float_dtype, probabilities):
        values = torch.randn(5, device=device, dtype=float_dtype, requires_grad=True)
        logits = NestedTensor(list(values.unbind()), ragged_dims=())
        target = torch.randn_like(values).softmax(0) if probabilities else torch.tensor(2, device=device)
        native_target = NestedTensor(list(target.unbind()), ragged_dims=()) if probabilities else target
        output = F.cross_entropy(logits, native_target, label_smoothing=0.1)
        reference = F.cross_entropy(values, target, label_smoothing=0.1)
        torch.testing.assert_close(output, reference)
        torch.testing.assert_close(torch.autograd.grad(output, values)[0], torch.autograd.grad(reference, values)[0])

    @pytest.mark.parametrize("size_average,reduce", [(False, False), (False, True), (True, True)])
    def test_legacy_reduction_aliases(self, device, float_dtype, size_average, reduce):
        logits, targets = self._logits_and_targets(device, float_dtype)
        with pytest.warns(UserWarning, match="size_average and reduce"):
            output = F.cross_entropy(logits, targets, size_average=size_average, reduce=reduce, label_smoothing=0.1)
        with pytest.warns(UserWarning, match="size_average and reduce"):
            expected = F.cross_entropy(
                logits.values(), targets.values(), size_average=size_average, reduce=reduce, label_smoothing=0.1
            )
        torch.testing.assert_close(output.values() if isinstance(output, NestedTensor) else output, expected)

    def test_target_type_errors(self, device, float_dtype):
        logits, targets = self._logits_and_targets(device, float_dtype)
        with pytest.raises(RuntimeError, match="Long"):
            F.cross_entropy(logits, targets.short())
        probabilities = logits.softmax(1)
        with pytest.raises(RuntimeError, match="ignore_index"):
            F.cross_entropy(logits, probabilities, ignore_index=1)

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_empty_classes_ignore_index(self, device, float_dtype, reduction):

        values = torch.empty(3, 0, device=device, dtype=float_dtype, requires_grad=True)
        logits = NestedTensor(list(values.unbind()), ragged_dims=())
        target_values = torch.full((3,), -100, device=device)
        targets = NestedTensor(list(target_values.unbind()), ragged_dims=())
        output = F.cross_entropy(logits, targets, reduction=reduction)
        actual = output.sum() if reduction == "none" else output
        gradient = torch.autograd.grad(actual, values)[0]
        reference = F.cross_entropy(values, target_values, reduction=reduction)
        torch.testing.assert_close(
            output.values() if isinstance(output, NestedTensor) else output, reference, equal_nan=True
        )
        torch.testing.assert_close(gradient, torch.autograd.grad(reference.sum(), values)[0])

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("unbatched", [False, True])
    @pytest.mark.parametrize("probabilities", [False, True])
    @pytest.mark.parametrize("smoothing", [0.0, 0.1])
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_native_weight_derivatives(
        self, device, float_dtype, native, unbatched, probabilities, smoothing, reduction
    ):

        values = torch.randn(2, 3, device=device, dtype=float_dtype, requires_grad=True)
        target_values = values.detach().softmax(-1) if probabilities else torch.tensor([0, 2], device=device)
        weights = torch.tensor([0.4, 0.7, 1.2], device=device, dtype=float_dtype)
        native_weights = NestedTensor(list(weights.unbind()), ragged_dims=())
        dense_input = values[0] if unbatched else values
        dense_target = target_values[0] if unbatched else target_values
        input = NestedTensor(list(dense_input.unbind()), ragged_dims=()) if native else dense_input
        target = (
            NestedTensor(list(dense_target.unbind()), ragged_dims=()) if native and dense_target.dim() else dense_target
        )
        output = F.cross_entropy(input, target, weight=native_weights, label_smoothing=smoothing, reduction=reduction)
        gradient = torch.autograd.grad(output.sum(), values)[0]
        reference = F.cross_entropy(
            dense_input, dense_target, weight=weights, label_smoothing=smoothing, reduction=reduction
        )
        torch.testing.assert_close(output.values() if isinstance(output, NestedTensor) else output, reference)
        torch.testing.assert_close(gradient, torch.autograd.grad(reference.sum(), values)[0])

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("probabilities", [False, True])
    def test_native_weight_gradient(self, device, float_dtype, native, probabilities):
        values = torch.randn(2, 3, device=device, dtype=float_dtype, requires_grad=True)
        target_values = values.detach().softmax(-1) if probabilities else torch.tensor([0, 2], device=device)
        weights = torch.tensor([0.4, 0.7, 1.2], device=device, dtype=float_dtype, requires_grad=True)
        native_weights = NestedTensor(list(weights.unbind()), ragged_dims=())
        input = NestedTensor(list(values.unbind()), ragged_dims=()) if native else values
        target = NestedTensor(list(target_values.unbind()), ragged_dims=()) if native else target_values
        if not probabilities:
            with pytest.raises(RuntimeError, match="not differentiable.*weight|weight.*requires_grad"):
                F.cross_entropy(values, target_values, weight=weights, label_smoothing=0.1)
            with pytest.raises(RuntimeError, match="not differentiable.*weight|weight.*requires_grad"):
                F.cross_entropy(input, target, weight=native_weights, label_smoothing=0.1)
            return
        output = F.cross_entropy(input, target, weight=native_weights, label_smoothing=0.1)
        reference = F.cross_entropy(values, target_values, weight=weights, label_smoothing=0.1)
        torch.testing.assert_close(output, reference)
        actual_gradients = torch.autograd.grad(output, (values, weights))
        expected_gradients = torch.autograd.grad(reference, (values, weights))
        for actual, expected in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("probabilities", [False, True])
    def test_native_weight_dtype(self, device, float_dtype, probabilities):
        values = torch.randn(2, 3, device=device, dtype=float_dtype)
        target = values.softmax(-1) if probabilities else torch.tensor([0, 2], device=device)
        weight_dtype = torch.float32 if float_dtype == torch.float64 else torch.float64
        weights = torch.tensor([0.4, 0.7, 1.2], device=device, dtype=weight_dtype)
        native_weights = NestedTensor(list(weights.unbind()), ragged_dims=())
        if probabilities:
            output = F.cross_entropy(values, target, weight=native_weights)
            reference = F.cross_entropy(values, target, weight=weights)
            assert output.dtype == reference.dtype
            torch.testing.assert_close(output, reference)
        else:
            with pytest.raises(RuntimeError, match="scalar type|same dtype|expected.*type"):
                F.cross_entropy(values, target, weight=weights)
            with pytest.raises(RuntimeError, match="scalar type|same dtype|expected.*type"):
                F.cross_entropy(values, target, weight=native_weights)

    def test_native_weight_shape(self, device, float_dtype):
        values = torch.randn(2, 3, device=device, dtype=float_dtype)
        target = torch.tensor([0, 2], device=device)
        weights = NestedTensor([torch.ones(3, device=device, dtype=float_dtype)] * 2, ragged_dims=())
        with pytest.raises(ValueError, match="class weights must be one-dimensional"):
            F.cross_entropy(values, target, weight=weights)
