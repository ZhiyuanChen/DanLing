# DanLing
# Copyright (C) 2022-Present  DanLing
#
# This file is part of DanLing.
#
# DanLing is free software: you can redistribute it and/or modify
# it under the terms of the following licenses:
# - The Unlicense
# - GNU Affero General Public License v3.0 or later
# - GNU General Public License v2.0 or later
# - BSD 4-Clause "Original" or "Old" License
# - MIT License
# - Apache License 2.0
#
# DanLing is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for more details.

r"""Categorical sampling for dense and packed ragged tensors."""

from __future__ import annotations

import torch
from torch.distributions import Categorical as TorchCategorical
from torch.distributions import constraints

from ..tensors import NestedTensor
from ..tensors.ops import _batch_size, _get_batch_dim
from ..tensors.torch_functions import _packed_flatten_elements


class _RealVector(constraints.Constraint):
    r"""Validate each real event vector, including an empty batch of vectors."""

    event_dim = 1

    def check(self, value):
        if value.dim() < 1:
            raise ValueError(f"Expected value.dim() >= 1 but got {value.dim()}")
        return constraints.real.check(value).all(-1)


class Categorical(TorchCategorical):
    r"""A PyTorch Categorical distribution that preserves NestedTensor batch layouts.

    The constructor and distribution methods retain the PyTorch interface.
    Ragged samples use native ``torch.multinomial`` on real probability rows.
    Samples and expanded support have zero display padding and retain the valid-entry mask.
    The current NestedTensor codec supports no sample prefix, or one sample
    axis before a batch-leading input. Expanded support uses one such axis.
    Ragged sampling runs eagerly. Dense parameters use native sampling.
    """

    arg_constraints = {"probs": constraints.simplex, "logits": _RealVector()}

    @property
    def mean(self) -> torch.Tensor:
        if isinstance(self._param, NestedTensor):
            # The maximum event count can be positive even when a sample is empty.
            if self._num_events and self._param.dim() - 2 not in self._param.ragged_dims:
                rows = self._param.select(-1, 0)
            else:
                rows = self._param.sum(-1)
            return torch.full_like(rows, torch.nan)
        return super().mean

    @property
    def variance(self) -> torch.Tensor:
        # Both categorical moments are undefined for every valid row.
        if isinstance(self._param, NestedTensor):
            return self.mean
        return super().variance

    def _row_shapes(self, sample_shape: torch.Size) -> torch.Tensor:
        if _get_batch_dim(self._param) == self._param.dim() - 1:
            raise NotImplementedError("Categorical sampling requires categories outside the NestedTensor batch axis")
        if len(sample_shape) > 1 or sample_shape and not self._param.batch_first:
            raise NotImplementedError(
                "Categorical sample axes would place the NestedTensor batch axis beyond position one"
            )

        sizes = self._param.element_sizes()
        if not bool(torch.all(sizes[:, -1] == self._num_events)):
            raise NotImplementedError("Categorical sampling requires a common category count across samples")
        return sizes[:, :-1]

    def enumerate_support(self, expand=True) -> torch.Tensor:
        if not expand or not isinstance(self._param, NestedTensor):
            return super().enumerate_support(expand)
        categories = self._num_events
        sample_shape = torch.Size((categories,))
        row_shapes = self._row_shapes(sample_shape)
        rows = self._param.numel() // categories if categories else int(row_shapes.prod(1).sum())
        support = torch.arange(categories, device=self._param.device).expand(rows, -1)
        return self._pack_samples(support, row_shapes, sample_shape)

    def sample(self, sample_shape=()) -> torch.Tensor:
        probs = self.probs
        if not isinstance(probs, NestedTensor):
            return super().sample(sample_shape)
        sample_shape = torch.Size(sample_shape)
        row_shapes = self._row_shapes(sample_shape)

        # Flatten real probability rows in logical per-sample order.
        if probs.packed_dim_order == tuple(range(probs.dim() - 1)):
            flat = probs.values().reshape(-1)
        else:
            flat, _ = _packed_flatten_elements(probs)
        draws = torch.multinomial(flat.reshape(-1, self._num_events), sample_shape.numel(), True)
        return self._pack_samples(draws, row_shapes, sample_shape)

    def _pack_samples(self, draws: torch.Tensor, row_shapes: torch.Tensor, sample_shape: torch.Size) -> NestedTensor:
        param = self._param
        lengths = row_shapes.prod(1)
        offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
        row_rank = row_shapes.shape[1]
        physical_maxima = param._max_physical_dims()[:-1]

        if sample_shape:
            batch_size = _batch_size(param)
            shape_tensor = torch.cat((row_shapes.new_full((batch_size, 1), sample_shape[0]), row_shapes), dim=1)
            ragged_dims = tuple(range(1, row_rank + 1))
            permutation = (*ragged_dims, 0)
            outer_size = torch.Size((*sample_shape, batch_size, *physical_maxima))
            values = draws
            batch_first = False
        else:
            shape_tensor = row_shapes
            ragged_dims = tuple(range(row_rank))
            permutation = ragged_dims
            outer_size = param.shape[:-1]
            values = draws.squeeze(-1)
            batch_first = param.batch_first

        return type(param)._from_packed_raw(
            values,
            offsets,
            shape_tensor,
            permutation=permutation,
            ragged_dims=ragged_dims,
            outer_size=outer_size,
            batch_first=batch_first,
            padding_value=0,
            mask_value=param.mask_value,
            pin_memory=param._pin_memory,
            validate=False,
        )
