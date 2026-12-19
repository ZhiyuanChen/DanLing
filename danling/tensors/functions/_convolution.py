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

r"""Shared helpers for NestedTensor convolution handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from ..ops import (
    _batch_size,
    _check_execution_guard,
    _empty_spatial,
    _ExecutionGuardKind,
    _per_element_unsupported,
    _static_channels_match,
)

if TYPE_CHECKING:
    from ..nested_tensor import NestedTensor


def _per_element(input: NestedTensor, fn: Callable, *args, **kwargs) -> NestedTensor:
    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, f"{fn.__name__}_per_element")
    _per_element_unsupported(input, fn.__name__)
    cls = type(input)
    if _batch_size(input) == 0:
        if input._permutation:
            return _empty_spatial(input, fn, *args, **kwargs)
        return cls([], **input._meta(include_dtype=True))
    with torch._C.DisableTorchFunctionSubclass():
        return cls([fn(t, *args, **kwargs) for t in input._storage], **input._meta())


def _autocast_convolution_tensors(values: Tensor, weight: Tensor, bias: Tensor | None):
    r"""Cast before the custom tile autograd boundary, retaining native AMP VJPs."""
    if not values.is_meta and torch.is_autocast_enabled(values.device.type):
        dtype = torch.get_autocast_dtype(values.device.type)
        eligible = (torch.float16, torch.bfloat16, torch.float32)
        values = values.to(dtype=dtype) if values.dtype in eligible else values
        weight = weight.to(dtype=dtype) if weight.dtype in eligible else weight
        if bias is not None and bias.dtype in eligible:
            bias = bias.to(dtype=dtype)
    return values, weight, bias


def _tile_convolution_backward_impl(
    gradient, tiles, weight, output_shapes, stride_h, stride_w, dilation_h, dilation_w, groups, input_grad, weight_grad
):
    r"""Differentiate only real output rectangles, batching equal boundary extents."""
    stride, dilation = (stride_h, stride_w), (dilation_h, dilation_w)

    def backward(grad, inputs):
        dx, dw, _ = torch.ops.aten.convolution_backward.default(
            grad,
            inputs,
            weight,
            None,
            stride,
            (0, 0),
            dilation,
            False,
            (0, 0),
            groups,
            (input_grad, weight_grad, False),
        )
        return dx, dw

    shapes = output_shapes.tolist()
    height, width = gradient.shape[-2:]
    if all(shape == [height, width] for shape in shapes):
        dx, dw = backward(gradient, tiles)
        return (
            dx.contiguous() if input_grad else tiles.new_empty((0,)),
            dw.contiguous() if weight_grad else weight.new_empty((0,)),
        )

    # Shape planning reads canonical CPU metadata, never CUDA tensor data.
    # Full tiles remain one native batch. Boundary tiles with the same true
    # output extent form another batch whose input ends at its last real tap.
    batches = {}
    for index, (out_h, out_w) in enumerate(shapes):
        if out_h and out_w:
            batches.setdefault((out_h, out_w), []).append(index)
    dx = tiles.new_zeros(tiles.shape) if input_grad else tiles.new_empty((0,))
    dw = weight.new_zeros(weight.shape) if weight_grad else weight.new_empty((0,))
    input_indices, input_gradients = [], []
    # Transfer one combined index plan rather than one CPU-to-device tensor
    # per boundary shape. The grouped native backward calls only take views.
    all_indices = torch.tensor(
        [index for indices in batches.values() for index in indices], dtype=torch.long, device=tiles.device
    )
    index_offset = 0
    for (out_h, out_w), indices in batches.items():
        index = all_indices.narrow(0, index_offset, len(indices))
        index_offset += len(indices)
        in_h = (out_h - 1) * stride_h + dilation_h * (weight.shape[2] - 1) + 1
        in_w = (out_w - 1) * stride_w + dilation_w * (weight.shape[3] - 1) + 1
        inputs = tiles.index_select(0, index)[:, :, :in_h, :in_w]
        grad = gradient.index_select(0, index)[:, :, :out_h, :out_w].contiguous()
        batch_dx, batch_dw = backward(grad, inputs)
        if input_grad:
            batch_dx = F.pad(batch_dx, (0, tiles.shape[3] - in_w, 0, tiles.shape[2] - in_h))
            input_indices.append(index)
            input_gradients.append(batch_dx)
        if weight_grad:
            dw = dw + batch_dw
    if input_indices:
        dx = dx.index_copy(0, torch.cat(input_indices), torch.cat(input_gradients))
    return dx, dw


@torch.library.custom_op("danling::_tile_convolution_backward", mutates_args=())
def _tile_convolution_backward(
    gradient: Tensor,
    tiles: Tensor,
    weight: Tensor,
    output_shapes: Tensor,
    stride_h: int,
    stride_w: int,
    dilation_h: int,
    dilation_w: int,
    groups: int,
    input_grad: bool,
    weight_grad: bool,
) -> tuple[Tensor, Tensor]:
    return _tile_convolution_backward_impl(
        gradient,
        tiles,
        weight,
        output_shapes,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        groups,
        input_grad,
        weight_grad,
    )


@_tile_convolution_backward.register_fake
def _tile_convolution_backward_fake(
    gradient, tiles, weight, output_shapes, stride_h, stride_w, dilation_h, dilation_w, groups, input_grad, weight_grad
):
    return (
        tiles.new_empty(tiles.shape if input_grad else (0,)),
        weight.new_empty(weight.shape if weight_grad else (0,)),
    )


class _TileConvolution(torch.autograd.Function):
    @staticmethod
    def forward(tiles, weight, bias, output_shapes, stride, dilation, groups):
        return F.conv2d(tiles, weight, bias, stride=stride, dilation=dilation, groups=groups)

    @staticmethod
    def setup_context(ctx, inputs, output):
        tiles, weight, bias, output_shapes, ctx.stride, ctx.dilation, ctx.groups = inputs
        ctx.save_for_backward(tiles, weight, output_shapes)
        ctx.has_bias = bias is not None

    @staticmethod
    def backward(ctx, gradient):
        tiles, weight, output_shapes = ctx.saved_tensors
        input_grad, weight_grad, bias_grad = ctx.needs_input_grad[:3]
        dx = dw = None
        if input_grad or weight_grad:
            # Higher-order eager derivatives keep native differentiable ops;
            # ordinary/compiled VJPs use the opaque CPU-metadata scheduler.
            backward = _tile_convolution_backward_impl if torch.is_grad_enabled() else _tile_convolution_backward
            dx, dw = backward(
                gradient,
                tiles,
                weight,
                output_shapes,
                *ctx.stride,
                *ctx.dilation,
                ctx.groups,
                input_grad,
                weight_grad,
            )
        db = gradient.sum((0, 2, 3)) if ctx.has_bias and bias_grad else None
        return dx if input_grad else None, dw if weight_grad else None, db, None, None, None, None


def _tile_convolution(tiles, weight, bias, output_shapes, stride, dilation, groups, *, native_autograd=False):
    r"""Keep native convolution forward and omit nonexistent windows from its VJP."""
    if (
        native_autograd
        or not torch.is_grad_enabled()
        or not (tiles.requires_grad or weight.requires_grad or bias is not None and bias.requires_grad)
    ):
        return F.conv2d(tiles, weight, bias, stride=stride, dilation=dilation, groups=groups)
    tiles, weight, bias = _autocast_convolution_tensors(tiles, weight, bias)
    return _TileConvolution.apply(tiles, weight, bias, output_shapes, stride, dilation, groups)


def _has_static_input_channels(input: NestedTensor, channels: int, rank: int) -> bool:
    if input._physical_shape.size(1) != rank + 1:
        return False
    if input._element_shapes is not None:
        return all(len(shape) == rank + 1 and int(shape[0]) == int(channels) for shape in input._element_shapes)
    if 0 in input._static_dims:
        # A declared static channel axis owns a packed axis; its extent is schema, not data.
        return int(input.values().shape[1 + input._static_dims.index(0)]) == int(channels)
    return _static_channels_match(input._physical_shape, channels)


def _packed_pointwise_conv_transpose_channel_dim(
    input: NestedTensor,
    weight,
    stride,
    padding,
    output_padding,
    groups,
    dilation,
    rank: int,
) -> int | None:
    r"""Return packed channel dim for pointwise transposed conv."""
    if groups != 1 or not isinstance(weight, Tensor) or weight.dim() != rank + 2:
        return None
    if tuple(int(size) for size in weight.shape[2:]) != (1,) * rank:
        return None

    if isinstance(stride, int):
        if stride != 1:
            return None
    elif not (isinstance(stride, tuple) and len(stride) == rank and all(value == 1 for value in stride)):
        return None

    if isinstance(dilation, int):
        if dilation != 1:
            return None
    elif not (isinstance(dilation, tuple) and len(dilation) == rank and all(value == 1 for value in dilation)):
        return None

    if isinstance(padding, int):
        if padding != 0:
            return None
    elif not (isinstance(padding, tuple) and len(padding) == rank and all(value == 0 for value in padding)):
        return None

    if isinstance(output_padding, int):
        if output_padding != 0:
            return None
    elif not (
        isinstance(output_padding, tuple)
        and len(output_padding) == rank
        and all(value == 0 for value in output_padding)
    ):
        return None

    in_channels = int(weight.shape[0])
    if not _has_static_input_channels(input, in_channels, rank):
        return None

    suffix_rank = input.values().dim() - 1
    if suffix_rank <= 0:
        return None
    static_dims = tuple(int(dim) for dim in input._permutation[-suffix_rank:])
    if 0 not in static_dims:
        return None
    channel_dim = 1 + static_dims.index(0)
    if int(input.values().shape[channel_dim]) != in_channels:
        return None
    return channel_dim


def _packed_pointwise_conv_transpose(
    input: NestedTensor,
    weight: Tensor,
    bias: Tensor | None,
    channel_dim: int,
) -> NestedTensor:
    out_channels = int(weight.shape[1])
    values = input.values()
    moved = channel_dim != values.dim() - 1
    if moved:
        values = values.movedim(channel_dim, -1)
    output = F.linear(values.reshape(-1, int(weight.shape[0])), weight.flatten(2).squeeze(-1).T, bias)
    output = output.reshape(*values.shape[:-1], out_channels)
    if moved:
        output = output.movedim(-1, channel_dim).contiguous()

    shape_tensor = input._physical_shape.clone()
    shape_tensor[:, 0] = out_channels
    element_shapes = None
    if input._element_shapes is not None:
        element_shapes = tuple((out_channels, *shape[1:]) for shape in input._element_shapes)

    from ..aten_functions import _packed_with_shape

    return _packed_with_shape(
        input,
        output,
        shape_tensor,
        input._logical_shape_from_components(replace_dims={0: out_channels}),
        permutation=input._permutation,
        packed_sizes=input._packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _ceil_div(value: int, divisor: int) -> int:
    return -((-int(value)) // int(divisor))


def _conv_output_size(size: int, kernel: int, stride: int, padding: int, dilation: int) -> int:
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _conv_transpose_output_size(
    size: int,
    kernel: int,
    stride: int,
    padding: int,
    output_padding: int,
    dilation: int,
) -> int:
    return (size - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1


def _resolve_element_shapes(input: NestedTensor) -> tuple[tuple[int, ...], ...]:
    if input._element_shapes is not None:
        return input._element_shapes
    return tuple(type(input)._trim_shape(row) for row in input._physical_shape.tolist())


def _can_use_spatial_tile_convolution(
    input: NestedTensor,
    weight: Tensor,
    groups: int,
    rank: int,
    input_channel_dim: int,
) -> bool:
    if groups != 1 or not isinstance(weight, Tensor) or weight.dim() != rank + 2:
        return False
    if input_channel_dim < 0 or input_channel_dim >= weight.dim():
        return False
    if not input.values().is_cuda:
        return False
    if weight.device != input.values().device:
        return False
    if weight.dtype != input.values().dtype:
        return False
    if input._physical_shape.size(1) != rank + 1:
        return False
    if tuple(int(dim) for dim in input._permutation) != (*range(1, rank + 1), 0) or input.values().dim() != 2:
        return False
    if not input.values().is_contiguous():
        return False

    in_channels = int(weight.shape[input_channel_dim])
    if int(input.values().shape[1]) != in_channels:
        return False
    return _has_static_input_channels(input, in_channels, rank)


def _valid_conv_bias(bias: Tensor | None, *, out_channels: int, device: torch.device, dtype: torch.dtype) -> bool:
    if bias is None:
        return True
    return (
        isinstance(bias, Tensor)
        and bias.dim() == 1
        and int(bias.shape[0]) == int(out_channels)
        and bias.device == device
        and bias.dtype == dtype
    )


def _has_cuda_tensors(*tensors: Tensor | None) -> bool:
    return all(tensor is not None and tensor.is_cuda for tensor in tensors)


def _spatial_tile_triton_block_size() -> int:
    return 1024


def _valid_output_padding(
    output_padding: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
) -> bool:
    return all(
        output_padding[dim] < stride[dim] or output_padding[dim] < dilation[dim] for dim in range(len(output_padding))
    )


def _spatial_tile_max_batch(max_tiles_per_batch: int | None, tile_count: int) -> int:
    if max_tiles_per_batch is None:
        return max(int(tile_count), 1)
    return max(int(max_tiles_per_batch), 1)


def _spatial_tile_length_occupancy(input_shapes: tuple[tuple[int, ...], ...]) -> float:
    if not input_shapes:
        return 0.0
    max_length = max(int(shape[1]) for shape in input_shapes)
    dense_length = len(input_shapes) * max(max_length, 1)
    real_length = sum(int(shape[1]) for shape in input_shapes)
    return float(real_length) / float(max(dense_length, 1))


def _spatial_tile_area_occupancy(input_shapes: tuple[tuple[int, ...], ...]) -> float:
    if not input_shapes:
        return 0.0
    max_h = max(int(shape[1]) for shape in input_shapes)
    max_w = max(int(shape[2]) for shape in input_shapes)
    dense_area = len(input_shapes) * max(max_h, 1) * max(max_w, 1)
    real_area = sum(int(shape[1]) * int(shape[2]) for shape in input_shapes)
    return float(real_area) / float(max(dense_area, 1))


def _prod(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def _cap_spatial_tile_batch_for_channels(
    max_tiles_per_batch: int | None,
    *,
    in_channels: int,
    out_channels: int,
    input_tile_shape: tuple[int, ...],
    local_output_shape: tuple[int, ...],
) -> int:
    target_elements = 128 * 1024 * 1024
    input_elements = int(in_channels) * _prod(input_tile_shape)
    output_elements = int(out_channels) * _prod(local_output_shape)
    elements_per_tile = max(input_elements, output_elements, 1)
    channel_cap = max(1, target_elements // elements_per_tile)
    if max_tiles_per_batch is None:
        return channel_cap
    return max(1, min(int(max_tiles_per_batch), channel_cap))


def _new_spatial_tile2d_tensor(
    reference: Tensor,
    shape: tuple[int, int, int, int],
    *,
    channels_last: bool,
) -> Tensor:
    if channels_last and reference.is_cuda:
        return torch.empty(
            shape,
            device=reference.device,
            dtype=reference.dtype,
            memory_format=torch.channels_last,
        )
    return reference.new_empty(shape)


def _tile_output_intersection(
    local_start: int,
    valid: int,
    local_size: int,
) -> tuple[int, int, int, int] | None:
    dst0 = max(0, -local_start)
    dst1 = min(valid, local_size - local_start)
    if dst0 >= dst1:
        return None
    src0 = local_start + dst0
    src1 = local_start + dst1
    return dst0, dst1, src0, src1
