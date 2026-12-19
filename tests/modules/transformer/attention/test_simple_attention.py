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

from danling.modules.transformer.attention.simple_attention import SimpleAttention


class TestSimpleAttention:
    @pytest.mark.parametrize("batch_first", [True, False])
    def test_forward(self, batch_first):
        query = torch.randn(1, 4, 8, requires_grad=True)
        attention = SimpleAttention(embed_dim=8, num_heads=2, attn_dropout=0.0, batch_first=batch_first)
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
        attention = SimpleAttention(embed_dim=8, num_heads=2, batch_first=False)
        value = query.transpose(0, 1)
        context = memory.transpose(0, 1)
        output, _ = attention(value, context, context)
        output.sum().backward()
        assert output.shape == value.shape
        assert query.grad is not None and memory.grad is not None

    @pytest.mark.parametrize("dtype", [torch.bool, torch.float32])
    def test_neutral_mask(self, dtype):
        attention = SimpleAttention(embed_dim=4, num_heads=2)
        x = torch.randn(1, 2, 4)
        padding = torch.tensor([[0.0, -1.0]])
        expected = attention(x, x, x, key_padding_mask=padding, need_weights=True)
        actual = attention(
            x, x, x, attn_mask=torch.zeros(2, 2, dtype=dtype), key_padding_mask=padding, need_weights=True
        )
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("hard_padding", [True, False])
    @pytest.mark.parametrize("additive", [True, False])
    def test_masked_bias(self, hard_padding, additive):
        attention = SimpleAttention(4, 2)
        query, memory = torch.randn(1, 1, 4), torch.randn(1, 2, 4)
        bias = torch.tensor([[0.0, torch.inf]], requires_grad=True)
        hard = torch.tensor([[0.0, -torch.inf]]) if additive else torch.tensor([[False, True]])
        mask, padding = (bias, hard) if hard_padding else (hard, bias)
        output, weights = attention(query, memory, memory, attn_mask=mask, key_padding_mask=padding, need_weights=True)
        expected, _ = attention(query, memory[:, :1], memory[:, :1])
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(weights, weights.new_tensor([1.0, 0.0]).expand_as(weights))
        torch.testing.assert_close(torch.autograd.grad(output.sum(), bias)[0], torch.zeros_like(bias))

    def test_heads(self):
        with pytest.raises(ValueError, match="not divisible"):
            SimpleAttention(embed_dim=10, num_heads=3)

    def test_mask_overflow(self, device):
        attention = SimpleAttention(4, 2, bias=False).to(device=device, dtype=torch.float16)
        query = torch.zeros(1, 1, 4, device=device, dtype=torch.float16)
        memory = torch.randn(1, 2, 4, device=device, dtype=torch.float16)
        padding = query.new_tensor([[0, 32000]], requires_grad=True)
        mask = torch.full_like(padding, 40000)
        output, weights = attention(
            query, memory, memory, attn_bias=-mask, attn_mask=mask, key_padding_mask=padding, need_weights=True
        )
        expected = attention(query, memory, memory, key_padding_mask=padding, need_weights=True)
        torch.testing.assert_close((output, weights), expected)
        torch.testing.assert_close(torch.autograd.grad(output.sum(), padding)[0], torch.zeros_like(padding))
