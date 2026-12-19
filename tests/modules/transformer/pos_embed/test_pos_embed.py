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

import torch

from danling.modules.transformer.pos_embed.pos_embed import UnitedPositionEmbedding, relative_position_bucket


class TestRelativePositionBucket:
    def test_causal(self):
        bucket = relative_position_bucket(3, bidirectional=False)
        torch.testing.assert_close(bucket, torch.tensor([[0, 0, 0], [1, 0, 0], [2, 1, 0]]))

    def test_shape(self):
        bucket = relative_position_bucket(seq_len_max=6, num_buckets=8, max_distance=16)

        assert bucket.shape == (6, 6)
        assert not bucket.requires_grad


class TestUnitedPositionEmbedding:
    def test_cls_positions(self):
        embedding = UnitedPositionEmbedding(4, 2, 4, rel_pos_embed=True)
        inputs = torch.randn(2, 4, 4)
        indices = torch.tensor([1, 2])
        expected = embedding(inputs, indices)
        default = embedding(inputs)
        torch.testing.assert_close(embedding(inputs, indices), expected)
        torch.testing.assert_close(default, embedding(inputs, torch.zeros_like(indices)))

    def test_no_cls(self):
        embedding = UnitedPositionEmbedding(4, 2, 4, has_cls_token=False)
        inputs = torch.randn(2, 4, 4)
        torch.testing.assert_close(embedding(inputs, torch.tensor([1, 2])), embedding(inputs))

    def test_repeated_forward(self):
        embedding = UnitedPositionEmbedding(4, 2, 4, rel_pos_embed=True)
        inputs = torch.randn(2, 4, 4)
        parameters = tuple(p for p in embedding.parameters() if p.requires_grad)
        expected = torch.autograd.grad(2 * embedding(inputs).sum(), parameters)
        actual = torch.autograd.grad((embedding(inputs) + embedding(inputs)).sum(), parameters)
        torch.testing.assert_close(actual, expected)

    def test_forward(self):
        embedding = UnitedPositionEmbedding(
            embed_dim=8,
            num_heads=2,
            seq_len_max=6,
            pos_embed_dropout=0.0,
            has_cls_token=True,
        )
        inputs = torch.randn(2, 5, 8)

        outputs = embedding(inputs)

        assert outputs.shape == (4, 5, 5)
