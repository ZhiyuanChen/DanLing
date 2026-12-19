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

import pytest
import torch

from danling.modules.transformer.attention.multihead_attention import MultiHeadAttention


class TestMultiHeadAttention:
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_forward(self, batch_first):
        query = torch.randn(1, 4, 8, requires_grad=True)
        attention = MultiHeadAttention(embed_dim=8, num_heads=2, attn_dropout=0.0, batch_first=batch_first)
        value = query if batch_first else query.transpose(0, 1)
        output, weights = attention(value, value, value, need_weights=True)
        assert output.shape == value.shape
        assert weights.shape == (1, 2, 4, 4)
        output.square().sum().backward()
        assert query.grad is not None
        assert torch.isfinite(query.grad).all()

    def test_cross(self):
        query = torch.randn(1, 4, 8, requires_grad=True)
        memory = torch.randn(1, 5, 8, requires_grad=True)
        attention = MultiHeadAttention(embed_dim=8, num_heads=2, batch_first=False)
        value = query.transpose(0, 1)
        context = memory.transpose(0, 1)
        output, _ = attention(value, context, context)
        output.sum().backward()
        assert output.shape == value.shape
        assert query.grad is not None and memory.grad is not None

    @pytest.mark.parametrize("boolean", [False, True])
    def test_additive_padding(self, boolean):
        attention = MultiHeadAttention(embed_dim=4, num_heads=2, bias=False).double()
        query = torch.zeros(1, 1, 4, dtype=torch.double)
        memory = torch.randn(1, 3, 4, dtype=torch.double)
        padding = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.double, requires_grad=True)
        mask = torch.tensor([[False, False, True]]) if boolean else torch.tensor([[0.0, 0.5, -0.5]])
        _, weights = attention(query, memory, memory, attn_mask=mask, key_padding_mask=padding, need_weights=True)

        bias = padding.new_tensor([0.0, 0.0, -torch.inf] if boolean else [0.0, 0.5, -0.5])
        expected = (padding + bias).softmax(-1).expand_as(weights)
        torch.testing.assert_close(weights, expected)
        probe = torch.randn_like(weights)
        torch.testing.assert_close(
            torch.autograd.grad(weights, padding, probe), torch.autograd.grad(expected, padding, probe)
        )

    @pytest.mark.parametrize(("dtype", "offset"), [(torch.bfloat16, -256.0), (torch.float16, -4096.0)])
    @pytest.mark.parametrize("low_precision", [False, True])
    def test_mask_precision(self, dtype, offset, low_precision):
        score_dtype = dtype if low_precision else torch.float32
        attention = MultiHeadAttention(4, 2, bias=False).to(score_dtype)
        query = torch.zeros(1, 1, 4, dtype=score_dtype)
        memory = torch.randn(1, 2, 4, dtype=score_dtype)
        padding = torch.tensor([[0.0, -1.0]], dtype=dtype, requires_grad=True)
        mask = torch.full_like(padding, offset)
        _, weights = attention(query, memory, memory, attn_mask=mask, key_padding_mask=padding, need_weights=True)

        expected = padding.float().softmax(-1).to(score_dtype).expand_as(weights)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(
            torch.autograd.grad(weights[..., 0].sum(), padding), torch.autograd.grad(expected[..., 0].sum(), padding)
        )

    @pytest.mark.parametrize(("dtype", "offset"), [(torch.bfloat16, 256.0), (torch.float16, 4096.0)])
    @pytest.mark.parametrize("cancel_bias", [True, False])
    def test_mask_cancellation(self, device, dtype, offset, cancel_bias):
        attention = MultiHeadAttention(4, 2, bias=False).to(device=device, dtype=dtype)
        query = torch.zeros(1, 1, 4, device=device, dtype=dtype)
        memory = torch.randn(1, 2, 4, device=device, dtype=dtype)
        residual = torch.tensor([[0.0, 1.0]], device=device, dtype=dtype, requires_grad=True)
        mask = torch.full_like(residual, offset)
        bias, padding = (-mask, residual) if cancel_bias else (residual, -mask)
        _, weights = attention(
            query, memory, memory, attn_bias=bias, attn_mask=mask, key_padding_mask=padding, need_weights=True
        )
        expected = residual.softmax(-1).expand_as(weights)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(
            torch.autograd.grad(weights[..., 0].sum(), residual), torch.autograd.grad(expected[..., 0].sum(), residual)
        )

    @pytest.mark.parametrize("extra", ["add_zero_attn", "add_bias_kv"])
    def test_appended_bias(self, extra):
        attention = MultiHeadAttention(4, 2, bias=False, **{extra: True})
        query = torch.zeros(1, 1, 4)
        memory = torch.randn(1, 2, 4)
        bias = torch.tensor([[1.0, -2.0]], requires_grad=True)
        _, weights = attention(query, memory, memory, attn_bias=bias, need_weights=True)
        expected = torch.nn.functional.pad(bias, (0, 1)).softmax(-1).expand_as(weights)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(
            torch.autograd.grad(weights[..., 0].sum(), bias), torch.autograd.grad(expected[..., 0].sum(), bias)
        )

    def test_heads(self):
        with pytest.raises(ValueError, match="not divisible"):
            MultiHeadAttention(embed_dim=10, num_heads=3)
