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
r"""``avg_pool2d`` and ``max_pool2d`` handlers for NestedTensor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ..ops import _batch_size, _compile_unsupported, _is_compiling, _static_channels_match
from ._pooling import (
    _from_pool_values,
    _per_element,
    _per_element_pair,
    _pool_block_size,
    _pool_output_size,
    _pool_tile_batch,
    _resolve_element_shapes,
    _tile_to_batch,
)

if TYPE_CHECKING:
    from ..nested_tensor import NestedTensor

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency/runtime
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# NestedTensor pool2d dispatch
# ---------------------------------------------------------------------------


def avg_pool2d(
    input,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
    *,
    _fn=None,
):
    output = _packed_avg_pool2d(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
    if output is not None:
        return output
    return _per_element(
        input,
        F.avg_pool2d if _fn is None else _fn,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )


def max_pool2d(
    input,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
    return_indices=False,
    *,
    _fn=None,
):
    fn = F.max_pool2d if _fn is None else _fn
    if input._physical_shape.size(1) == 3:
        torch._assert_async(torch.all(input._physical_shape > 0), "max_pool2d input dimensions must be positive")
    if _is_compiling():
        if not _can_compile_max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode, return_indices):
            _compile_unsupported("max_pool2d", "unsupported layout or pooling parameters")
        return _compiled_max_pool2d(input, kernel_size, stride, padding, dilation)
    if not return_indices:
        output = _packed_max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode)
        if output is not None:
            return output
    if return_indices:
        return _per_element_pair(input, fn, kernel_size, stride, padding, dilation, ceil_mode)
    return _per_element(input, fn, kernel_size, stride, padding, dilation, ceil_mode, return_indices)


# ---------------------------------------------------------------------------
# Packed CUDA pooling implementation
# ---------------------------------------------------------------------------


def _can_use_packed_pool2d(input: NestedTensor) -> bool:
    if _batch_size(input) == 0 or triton is None or not input.values().is_cuda:
        return False
    # These kernels accumulate in float32; other dtypes retain native semantics.
    if input.values().dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if input._physical_shape.size(1) != 3:
        return False
    if input._element_shapes is not None and any(len(shape) != 3 for shape in input._element_shapes):
        return False
    if tuple(int(dim) for dim in input._permutation) != (1, 2, 0) or input.values().dim() != 2:
        return False

    # Read the channel count from the packed values (a static dim) rather than the
    # metadata tensor, whose entries are data-dependent under tracing.
    return _static_channels_match(input._physical_shape, int(input.values().shape[1]))


def _pool2d_output_meta(
    input: NestedTensor,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int] = (1, 1),
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], Tensor] | None:
    output_shapes = []
    output_packed_sizes = []
    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = stride
    padding_h, padding_w = padding
    dilation_h, dilation_w = dilation
    for shape in _resolve_element_shapes(input):
        if len(shape) != 3:
            return None
        channels, height, width = shape
        out_h = _pool_output_size(height, kernel_h, stride_h, padding_h, dilation_h)
        out_w = _pool_output_size(width, kernel_w, stride_w, padding_w, dilation_w)
        if out_h <= 0 or out_w <= 0:
            return None
        output_shapes.append((channels, out_h, out_w))
        output_packed_sizes.append(out_h * out_w)
    if not output_shapes:
        return None
    return tuple(output_shapes), tuple(output_packed_sizes), torch.tensor(output_shapes, dtype=torch.long, device="cpu")


def _pool2d_tile_counts(output_shapes: tuple[tuple[int, ...], ...], tile_size: int) -> tuple[int, ...]:
    return tuple((int(shape[1]) * int(shape[2]) + tile_size - 1) // tile_size for shape in output_shapes)


def _make_pool2d_metadata(
    input: NestedTensor,
    output_shapes: tuple[tuple[int, ...], ...],
    output_offsets: Tensor,
    tile_counts: tuple[int, ...],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    device = input.values().device
    input_shapes = _resolve_element_shapes(input)
    shape_meta = torch.tensor(
        [
            (int(input_shape[1]), int(input_shape[2]), int(output_shape[1]), int(output_shape[2]))
            for input_shape, output_shape in zip(input_shapes, output_shapes)
        ],
        device=device,
        dtype=torch.int64,
    )
    tile_offsets = type(input)._offsets_from_sizes(tile_counts, dtype=torch.long)
    return (
        input._offsets.to(device=device, non_blocking=True),
        output_offsets.to(device=device, non_blocking=True),
        shape_meta,
        tile_offsets.to(device=device, non_blocking=True),
        _tile_to_batch(tile_counts, device=device),
    )


if triton is not None:

    @triton.jit
    def _avg_pool2d_forward_kernel(
        input_ptr,
        output_ptr,
        input_offsets_ptr,
        output_offsets_ptr,
        shape_meta_ptr,
        tile_offsets_ptr,
        tile_to_batch_ptr,
        batch_count: tl.constexpr,
        channels: tl.constexpr,
        input_stride_l,
        input_stride_c,
        kernel_h: tl.constexpr,
        kernel_w: tl.constexpr,
        stride_h: tl.constexpr,
        stride_w: tl.constexpr,
        padding_h: tl.constexpr,
        padding_w: tl.constexpr,
        count_include_pad: tl.constexpr,
        divisor_override: tl.constexpr,
        block_l: tl.constexpr,
        block_c: tl.constexpr,
    ):
        tile = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch = _pool_tile_batch(tile_to_batch_ptr, tile)
        out_start = (tile - tl.load(tile_offsets_ptr + batch)) * block_l
        in_h = tl.load(shape_meta_ptr + batch * 4)
        in_w = tl.load(shape_meta_ptr + batch * 4 + 1)
        out_h = tl.load(shape_meta_ptr + batch * 4 + 2)
        out_w = tl.load(shape_meta_ptr + batch * 4 + 3)
        out_hw = out_h * out_w
        input_base = tl.load(input_offsets_ptr + batch)
        output_base = tl.load(output_offsets_ptr + batch)
        offsets_l = tl.arange(0, block_l)
        offsets_c = channel_block * block_c + tl.arange(0, block_c)
        out_flat = out_start + offsets_l
        out_y = out_flat // out_w
        out_x = out_flat - out_y * out_w
        acc = tl.zeros((block_l, block_c), dtype=tl.float32)
        valid_count = tl.zeros((block_l,), dtype=tl.float32)

        for kernel_y in range(0, kernel_h):
            in_y = out_y * stride_h - padding_h + kernel_y
            valid_y = (in_y >= 0) & (in_y < in_h)
            for kernel_x in range(0, kernel_w):
                in_x = out_x * stride_w - padding_w + kernel_x
                valid = (out_flat < out_hw) & valid_y & (in_x >= 0) & (in_x < in_w)
                safe_in_y = tl.where(valid, in_y, 0)
                safe_in_x = tl.where(valid, in_x, 0)
                values = tl.load(
                    input_ptr
                    + (input_base + safe_in_y[:, None] * in_w + safe_in_x[:, None]) * input_stride_l
                    + offsets_c[None, :] * input_stride_c,
                    mask=valid[:, None] & (offsets_c[None, :] < channels),
                    other=0.0,
                )
                acc += values
                valid_count += tl.where(valid, 1.0, 0.0)

        if divisor_override > 0:
            divisor = divisor_override + tl.zeros((block_l,), dtype=tl.float32)
        elif count_include_pad:
            divisor = kernel_h * kernel_w + tl.zeros((block_l,), dtype=tl.float32)
        else:
            divisor = valid_count
        result = acc / divisor[:, None]
        output_mask = (out_flat[:, None] < out_hw) & (offsets_c[None, :] < channels)
        tl.store(
            output_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
            result,
            mask=output_mask,
        )

    @triton.jit
    def _avg_pool2d_backward_kernel(
        grad_output_ptr,
        grad_input_ptr,
        input_offsets_ptr,
        output_offsets_ptr,
        shape_meta_ptr,
        tile_offsets_ptr,
        tile_to_batch_ptr,
        batch_count: tl.constexpr,
        channels: tl.constexpr,
        kernel_h: tl.constexpr,
        kernel_w: tl.constexpr,
        stride_h: tl.constexpr,
        stride_w: tl.constexpr,
        padding_h: tl.constexpr,
        padding_w: tl.constexpr,
        count_include_pad: tl.constexpr,
        divisor_override: tl.constexpr,
        non_overlapping: tl.constexpr,
        block_l: tl.constexpr,
        block_c: tl.constexpr,
    ):
        tile = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch = _pool_tile_batch(tile_to_batch_ptr, tile)
        out_start = (tile - tl.load(tile_offsets_ptr + batch)) * block_l
        in_h = tl.load(shape_meta_ptr + batch * 4)
        in_w = tl.load(shape_meta_ptr + batch * 4 + 1)
        out_h = tl.load(shape_meta_ptr + batch * 4 + 2)
        out_w = tl.load(shape_meta_ptr + batch * 4 + 3)
        out_hw = out_h * out_w
        input_base = tl.load(input_offsets_ptr + batch)
        output_base = tl.load(output_offsets_ptr + batch)
        offsets_l = tl.arange(0, block_l)
        offsets_c = channel_block * block_c + tl.arange(0, block_c)
        out_flat = out_start + offsets_l
        out_y = out_flat // out_w
        out_x = out_flat - out_y * out_w
        valid_count = tl.zeros((block_l,), dtype=tl.float32)

        for kernel_y in range(0, kernel_h):
            in_y = out_y * stride_h - padding_h + kernel_y
            valid_y = (in_y >= 0) & (in_y < in_h)
            for kernel_x in range(0, kernel_w):
                in_x = out_x * stride_w - padding_w + kernel_x
                valid = (out_flat < out_hw) & valid_y & (in_x >= 0) & (in_x < in_w)
                valid_count += tl.where(valid, 1.0, 0.0)

        if divisor_override > 0:
            divisor = divisor_override + tl.zeros((block_l,), dtype=tl.float32)
        elif count_include_pad:
            divisor = kernel_h * kernel_w + tl.zeros((block_l,), dtype=tl.float32)
        else:
            divisor = valid_count
        grad = (
            tl.load(
                grad_output_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
                mask=(out_flat[:, None] < out_hw) & (offsets_c[None, :] < channels),
                other=0.0,
            )
            / divisor[:, None]
        )

        for kernel_y in range(0, kernel_h):
            in_y = out_y * stride_h - padding_h + kernel_y
            valid_y = (in_y >= 0) & (in_y < in_h)
            for kernel_x in range(0, kernel_w):
                in_x = out_x * stride_w - padding_w + kernel_x
                valid = (out_flat < out_hw) & valid_y & (in_x >= 0) & (in_x < in_w)
                safe_in_y = tl.where(valid, in_y, 0)
                safe_in_x = tl.where(valid, in_x, 0)
                grad_input_ptrs = (
                    grad_input_ptr
                    + (input_base + safe_in_y[:, None] * in_w + safe_in_x[:, None]) * channels
                    + offsets_c[None, :]
                )
                grad_mask = valid[:, None] & (offsets_c[None, :] < channels)
                if non_overlapping:
                    tl.store(grad_input_ptrs, grad, mask=grad_mask)
                else:
                    tl.atomic_add(grad_input_ptrs, grad, sem="relaxed", mask=grad_mask)

    @triton.jit
    def _max_pool2d_forward_kernel(
        input_ptr,
        output_ptr,
        indices_ptr,
        input_offsets_ptr,
        output_offsets_ptr,
        shape_meta_ptr,
        tile_offsets_ptr,
        tile_to_batch_ptr,
        batch_count: tl.constexpr,
        channels: tl.constexpr,
        input_stride_l,
        input_stride_c,
        kernel_h: tl.constexpr,
        kernel_w: tl.constexpr,
        stride_h: tl.constexpr,
        stride_w: tl.constexpr,
        padding_h: tl.constexpr,
        padding_w: tl.constexpr,
        dilation_h: tl.constexpr,
        dilation_w: tl.constexpr,
        save_indices: tl.constexpr,
        block_l: tl.constexpr,
        block_c: tl.constexpr,
    ):
        tile = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch = _pool_tile_batch(tile_to_batch_ptr, tile)
        out_start = (tile - tl.load(tile_offsets_ptr + batch)) * block_l
        in_h = tl.load(shape_meta_ptr + batch * 4)
        in_w = tl.load(shape_meta_ptr + batch * 4 + 1)
        out_h = tl.load(shape_meta_ptr + batch * 4 + 2)
        out_w = tl.load(shape_meta_ptr + batch * 4 + 3)
        out_hw = out_h * out_w
        input_base = tl.load(input_offsets_ptr + batch)
        output_base = tl.load(output_offsets_ptr + batch)
        offsets_l = tl.arange(0, block_l)
        offsets_c = channel_block * block_c + tl.arange(0, block_c)
        out_flat = out_start + offsets_l
        out_y = out_flat // out_w
        out_x = out_flat - out_y * out_w
        max_values = tl.full((block_l, block_c), -float("inf"), dtype=tl.float32)
        max_indices = tl.full((block_l, block_c), -1, dtype=tl.int64)

        for kernel_y in range(0, kernel_h):
            in_y = out_y * stride_h - padding_h + kernel_y * dilation_h
            valid_y = (in_y >= 0) & (in_y < in_h)
            for kernel_x in range(0, kernel_w):
                in_x = out_x * stride_w - padding_w + kernel_x * dilation_w
                valid = (out_flat < out_hw) & valid_y & (in_x >= 0) & (in_x < in_w)
                safe_in_y = tl.where(valid, in_y, 0)
                safe_in_x = tl.where(valid, in_x, 0)
                values = tl.load(
                    input_ptr
                    + (input_base + safe_in_y[:, None] * in_w + safe_in_x[:, None]) * input_stride_l
                    + offsets_c[None, :] * input_stride_c,
                    mask=valid[:, None] & (offsets_c[None, :] < channels),
                    other=-float("inf"),
                )
                input_index = safe_in_y * in_w + safe_in_x
                better = valid[:, None] & ((max_indices < 0) | (values > max_values) | (values != values))
                max_values = tl.where(better, values, max_values)
                max_indices = tl.where(better, input_index[:, None], max_indices)

        output_mask = (out_flat[:, None] < out_hw) & (offsets_c[None, :] < channels)
        tl.store(
            output_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
            max_values,
            mask=output_mask,
        )
        if save_indices:
            tl.store(
                indices_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
                max_indices,
                mask=output_mask,
            )

    @triton.jit
    def _max_pool2d_backward_kernel(
        input_ptr,
        grad_output_ptr,
        grad_input_ptr,
        input_offsets_ptr,
        output_offsets_ptr,
        shape_meta_ptr,
        tile_offsets_ptr,
        tile_to_batch_ptr,
        batch_count: tl.constexpr,
        channels: tl.constexpr,
        input_stride_l,
        input_stride_c,
        kernel_h: tl.constexpr,
        kernel_w: tl.constexpr,
        stride_h: tl.constexpr,
        stride_w: tl.constexpr,
        padding_h: tl.constexpr,
        padding_w: tl.constexpr,
        dilation_h: tl.constexpr,
        dilation_w: tl.constexpr,
        block_l: tl.constexpr,
        block_c: tl.constexpr,
    ):
        tile = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch = _pool_tile_batch(tile_to_batch_ptr, tile)
        out_start = (tile - tl.load(tile_offsets_ptr + batch)) * block_l
        in_h = tl.load(shape_meta_ptr + batch * 4)
        in_w = tl.load(shape_meta_ptr + batch * 4 + 1)
        out_h = tl.load(shape_meta_ptr + batch * 4 + 2)
        out_w = tl.load(shape_meta_ptr + batch * 4 + 3)
        out_hw = out_h * out_w
        input_base = tl.load(input_offsets_ptr + batch)
        output_base = tl.load(output_offsets_ptr + batch)
        offsets_l = tl.arange(0, block_l)
        offsets_c = channel_block * block_c + tl.arange(0, block_c)
        out_flat = out_start + offsets_l
        out_y = out_flat // out_w
        out_x = out_flat - out_y * out_w
        max_values = tl.full((block_l, block_c), -float("inf"), dtype=tl.float32)
        max_indices = tl.full((block_l, block_c), -1, dtype=tl.int64)

        for kernel_y in range(0, kernel_h):
            in_y = out_y * stride_h - padding_h + kernel_y * dilation_h
            valid_y = (in_y >= 0) & (in_y < in_h)
            for kernel_x in range(0, kernel_w):
                in_x = out_x * stride_w - padding_w + kernel_x * dilation_w
                valid = (out_flat < out_hw) & valid_y & (in_x >= 0) & (in_x < in_w)
                safe_in_y = tl.where(valid, in_y, 0)
                safe_in_x = tl.where(valid, in_x, 0)
                input_index = safe_in_y * in_w + safe_in_x
                values = tl.load(
                    input_ptr
                    + (input_base + input_index[:, None]) * input_stride_l
                    + offsets_c[None, :] * input_stride_c,
                    mask=valid[:, None] & (offsets_c[None, :] < channels),
                    other=-float("inf"),
                )
                better = valid[:, None] & ((max_indices < 0) | (values > max_values) | (values != values))
                max_values = tl.where(better, values, max_values)
                max_indices = tl.where(better, input_index[:, None], max_indices)

        grad = tl.load(
            grad_output_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
            mask=(out_flat[:, None] < out_hw) & (offsets_c[None, :] < channels),
            other=0.0,
        )
        grad_input_ptrs = grad_input_ptr + (input_base + max_indices) * channels + offsets_c[None, :]
        grad_mask = (out_flat[:, None] < out_hw) & (offsets_c[None, :] < channels) & (max_indices >= 0)
        tl.atomic_add(grad_input_ptrs, grad, sem="relaxed", mask=grad_mask)

    @triton.jit
    def _max_pool2d_backward_indices_kernel(
        grad_output_ptr,
        grad_input_ptr,
        indices_ptr,
        input_offsets_ptr,
        output_offsets_ptr,
        shape_meta_ptr,
        tile_offsets_ptr,
        tile_to_batch_ptr,
        batch_count: tl.constexpr,
        channels: tl.constexpr,
        block_l: tl.constexpr,
        block_c: tl.constexpr,
    ):
        tile = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch = _pool_tile_batch(tile_to_batch_ptr, tile)
        out_start = (tile - tl.load(tile_offsets_ptr + batch)) * block_l
        out_h = tl.load(shape_meta_ptr + batch * 4 + 2)
        out_w = tl.load(shape_meta_ptr + batch * 4 + 3)
        out_hw = out_h * out_w
        input_base = tl.load(input_offsets_ptr + batch)
        output_base = tl.load(output_offsets_ptr + batch)
        offsets_l = tl.arange(0, block_l)
        offsets_c = channel_block * block_c + tl.arange(0, block_c)
        out_flat = out_start + offsets_l
        mask = (out_flat[:, None] < out_hw) & (offsets_c[None, :] < channels)
        indices = tl.load(
            indices_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
            mask=mask,
            other=0,
        )
        grad = tl.load(
            grad_output_ptr + (output_base + out_flat[:, None]) * channels + offsets_c[None, :],
            mask=mask,
            other=0.0,
        )
        grad_input_ptrs = grad_input_ptr + (input_base + indices) * channels + offsets_c[None, :]
        tl.atomic_add(grad_input_ptrs, grad, sem="relaxed", mask=mask & (indices >= 0))

else:  # pragma: no cover - optional dependency/runtime
    _avg_pool2d_forward_kernel = None
    _avg_pool2d_backward_kernel = None
    _max_pool2d_forward_kernel = None
    _max_pool2d_backward_kernel = None
    _max_pool2d_backward_indices_kernel = None


class _PackedAvgPool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_values: Tensor,
        input_offsets: Tensor,
        output_offsets: Tensor,
        shape_meta: Tensor,
        tile_offsets: Tensor,
        tile_to_batch: Tensor,
        tile_count: int,
        batch_count: int,
        output_size: int,
        channels: int,
        kernel_h: int,
        kernel_w: int,
        stride_h: int,
        stride_w: int,
        padding_h: int,
        padding_w: int,
        count_include_pad: bool,
        divisor_override: int,
    ) -> Tensor:
        output = input_values.new_empty((output_size, channels))
        block_l, block_c = _pool_block_size()
        grid = (tile_count, triton.cdiv(channels, block_c))
        _avg_pool2d_forward_kernel[grid](
            input_values,
            output,
            input_offsets,
            output_offsets,
            shape_meta,
            tile_offsets,
            tile_to_batch,
            batch_count,
            channels,
            input_values.stride(0),
            input_values.stride(1),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            count_include_pad,
            divisor_override,
            block_l,
            block_c,
        )
        ctx.save_for_backward(input_offsets, output_offsets, shape_meta, tile_offsets, tile_to_batch)
        ctx.tile_count = tile_count
        ctx.batch_count = batch_count
        ctx.input_shape = tuple(int(size) for size in input_values.shape)
        ctx.channels = channels
        ctx.kernel_h = kernel_h
        ctx.kernel_w = kernel_w
        ctx.stride_h = stride_h
        ctx.stride_w = stride_w
        ctx.padding_h = padding_h
        ctx.padding_w = padding_w
        ctx.count_include_pad = count_include_pad
        ctx.divisor_override = divisor_override
        ctx.non_overlapping = stride_h >= kernel_h and stride_w >= kernel_w
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        input_offsets, output_offsets, shape_meta, tile_offsets, tile_to_batch = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_input = grad_output.new_zeros(ctx.input_shape)
        block_l, block_c = _pool_block_size()
        grid = (ctx.tile_count, triton.cdiv(ctx.channels, block_c))
        _avg_pool2d_backward_kernel[grid](
            grad_output,
            grad_input,
            input_offsets,
            output_offsets,
            shape_meta,
            tile_offsets,
            tile_to_batch,
            ctx.batch_count,
            ctx.channels,
            ctx.kernel_h,
            ctx.kernel_w,
            ctx.stride_h,
            ctx.stride_w,
            ctx.padding_h,
            ctx.padding_w,
            ctx.count_include_pad,
            ctx.divisor_override,
            ctx.non_overlapping,
            block_l,
            block_c,
        )
        return (grad_input, *([None] * 17))


def _launch_max_pool2d_forward(
    values,
    output,
    indices,
    input_offsets,
    output_offsets,
    shapes,
    tile_offsets,
    tile_to_batch,
    tile_count,
    kernel,
    stride,
    padding,
    dilation,
    save_indices,
):
    channels = values.shape[1]
    block_l, block_c = _pool_block_size()
    _max_pool2d_forward_kernel[(tile_count, triton.cdiv(channels, block_c))](
        values,
        output,
        indices,
        input_offsets,
        output_offsets,
        shapes,
        tile_offsets,
        tile_to_batch,
        shapes.shape[0],
        channels,
        values.stride(0),
        values.stride(1),
        *kernel,
        *stride,
        *padding,
        *dilation,
        save_indices,
        block_l,
        block_c,
    )


def _launch_max_pool2d_backward_indices(
    gradient,
    result,
    indices,
    input_offsets,
    output_offsets,
    shapes,
    tile_offsets,
    tile_to_batch,
    tile_count,
):
    channels = gradient.shape[1]
    block_l, block_c = _pool_block_size()
    _max_pool2d_backward_indices_kernel[(tile_count, triton.cdiv(channels, block_c))](
        gradient,
        result,
        indices,
        input_offsets,
        output_offsets,
        shapes,
        tile_offsets,
        tile_to_batch,
        shapes.shape[0],
        channels,
        block_l,
        block_c,
    )


class _PackedMaxPool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_values: Tensor,
        input_offsets: Tensor,
        output_offsets: Tensor,
        shape_meta: Tensor,
        tile_offsets: Tensor,
        tile_to_batch: Tensor,
        tile_count: int,
        batch_count: int,
        output_size: int,
        channels: int,
        kernel_h: int,
        kernel_w: int,
        stride_h: int,
        stride_w: int,
        padding_h: int,
        padding_w: int,
        dilation_h: int,
        dilation_w: int,
    ) -> Tensor:
        output = input_values.new_empty((output_size, channels))
        max_input_size = int((shape_meta[:, 0] * shape_meta[:, 1]).max().item())
        save_indices = bool(input_values.requires_grad and max_input_size < 2**31)
        indices = (
            torch.empty((output_size, channels), device=input_values.device, dtype=torch.int32)
            if save_indices
            else output
        )
        _launch_max_pool2d_forward(
            input_values,
            output,
            indices,
            input_offsets,
            output_offsets,
            shape_meta,
            tile_offsets,
            tile_to_batch,
            tile_count,
            (kernel_h, kernel_w),
            (stride_h, stride_w),
            (padding_h, padding_w),
            (dilation_h, dilation_w),
            save_indices,
        )
        if save_indices:
            ctx.save_for_backward(indices, input_offsets, output_offsets, shape_meta, tile_offsets, tile_to_batch)
        else:
            ctx.save_for_backward(input_values, input_offsets, output_offsets, shape_meta, tile_offsets, tile_to_batch)
        ctx.use_indices = save_indices
        ctx.tile_count = tile_count
        ctx.batch_count = batch_count
        ctx.input_shape = tuple(int(size) for size in input_values.shape)
        ctx.channels = channels
        ctx.kernel_h = kernel_h
        ctx.kernel_w = kernel_w
        ctx.stride_h = stride_h
        ctx.stride_w = stride_w
        ctx.padding_h = padding_h
        ctx.padding_w = padding_w
        ctx.dilation_h = dilation_h
        ctx.dilation_w = dilation_w
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_output = grad_output.contiguous()
        block_l, block_c = _pool_block_size()
        grid = (ctx.tile_count, triton.cdiv(ctx.channels, block_c))
        if ctx.use_indices:
            indices, input_offsets, output_offsets, shape_meta, tile_offsets, tile_to_batch = ctx.saved_tensors
            grad_input = grad_output.new_zeros(ctx.input_shape)
            _launch_max_pool2d_backward_indices(
                grad_output,
                grad_input,
                indices,
                input_offsets,
                output_offsets,
                shape_meta,
                tile_offsets,
                tile_to_batch,
                ctx.tile_count,
            )
            return (grad_input, *([None] * 17))

        input_values, input_offsets, output_offsets, shape_meta, tile_offsets, tile_to_batch = ctx.saved_tensors
        # Gradients address logical packed coordinates even when input storage
        # is transposed, sliced, or expanded. Autograd applies the view's VJP.
        grad_input = input_values.new_zeros(ctx.input_shape)
        _max_pool2d_backward_kernel[grid](
            input_values,
            grad_output,
            grad_input,
            input_offsets,
            output_offsets,
            shape_meta,
            tile_offsets,
            tile_to_batch,
            ctx.batch_count,
            ctx.channels,
            input_values.stride(0),
            input_values.stride(1),
            ctx.kernel_h,
            ctx.kernel_w,
            ctx.stride_h,
            ctx.stride_w,
            ctx.padding_h,
            ctx.padding_w,
            ctx.dilation_h,
            ctx.dilation_w,
            block_l,
            block_c,
        )
        return (grad_input, *([None] * 17))


@torch.library.custom_op("danling::_max_pool2d_packed_forward", mutates_args=())
def _compiled_max_pool2d_forward(
    values: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    shapes: Tensor,
    tile_offsets: Tensor,
    tile_to_batch: Tensor,
    tile_count: int,
    output_size: int,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    padding_h: int,
    padding_w: int,
    dilation_h: int,
    dilation_w: int,
    save_indices: bool,
    wide_indices: bool,
) -> tuple[Tensor, Tensor]:
    channels = values.shape[1]
    output = values.new_empty((output_size, channels))
    indices = torch.empty(
        (output_size, channels) if save_indices else (0,),
        device=values.device,
        dtype=torch.int64 if wide_indices else torch.int32,
    )
    _launch_max_pool2d_forward(
        values,
        output,
        indices,
        input_offsets,
        output_offsets,
        shapes,
        tile_offsets,
        tile_to_batch,
        tile_count,
        (kernel_h, kernel_w),
        (stride_h, stride_w),
        (padding_h, padding_w),
        (dilation_h, dilation_w),
        save_indices,
    )
    return output, indices


@_compiled_max_pool2d_forward.register_fake
def _compiled_max_pool2d_forward_fake(
    values,
    input_offsets,
    output_offsets,
    shapes,
    tile_offsets,
    tile_to_batch,
    tile_count,
    output_size,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    padding_h,
    padding_w,
    dilation_h,
    dilation_w,
    save_indices,
    wide_indices,
):
    output = values.new_empty((output_size, values.shape[1]))
    indices = values.new_empty(
        (output_size, values.shape[1]) if save_indices else (0,),
        dtype=torch.int64 if wide_indices else torch.int32,
    )
    return output, indices


@torch.library.custom_op("danling::_max_pool2d_packed_backward", mutates_args=())
def _compiled_max_pool2d_backward(
    gradient: Tensor,
    indices: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    shapes: Tensor,
    tile_offsets: Tensor,
    tile_to_batch: Tensor,
    tile_count: int,
    input_size: int,
) -> Tensor:
    channels = gradient.shape[1]
    result = gradient.new_zeros((input_size, channels))
    _launch_max_pool2d_backward_indices(
        gradient.contiguous(),
        result,
        indices,
        input_offsets,
        output_offsets,
        shapes,
        tile_offsets,
        tile_to_batch,
        tile_count,
    )
    return result


@_compiled_max_pool2d_backward.register_fake
def _compiled_max_pool2d_backward_fake(
    gradient, indices, input_offsets, output_offsets, shapes, tile_offsets, tile_to_batch, tile_count, input_size
):
    return gradient.new_empty((input_size, gradient.shape[1]))


class _CompiledMaxPool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        values,
        input_offsets,
        output_offsets,
        shapes,
        tile_offsets,
        tile_to_batch,
        tile_count,
        output_size,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        wide_indices,
        save_indices,
    ):
        output, indices = _compiled_max_pool2d_forward(
            values,
            input_offsets,
            output_offsets,
            shapes,
            tile_offsets,
            tile_to_batch,
            tile_count,
            output_size,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            save_indices,
            wide_indices,
        )
        ctx.save_for_backward(indices, input_offsets, output_offsets, shapes, tile_offsets, tile_to_batch)
        ctx.input_size, ctx.tile_count = values.shape[0], tile_count
        return output

    @staticmethod
    def backward(ctx, gradient):
        indices, input_offsets, output_offsets, shapes, tile_offsets, tile_to_batch = ctx.saved_tensors
        result = _compiled_max_pool2d_backward(
            gradient,
            indices,
            input_offsets,
            output_offsets,
            shapes,
            tile_offsets,
            tile_to_batch,
            ctx.tile_count,
            ctx.input_size,
        )
        return (result, *([None] * 17))


def _pool2d_pair(value):
    def static_integer(item):
        return (
            isinstance(item, (int, torch.SymInt))
            and not isinstance(item, bool)
            and (not isinstance(item, torch.SymInt) or item.node.hint is not None)
        )

    if static_integer(value):
        return int(value), int(value)
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(static_integer(item) for item in value):
        return tuple(int(item) for item in value)
    return None


def _can_compile_max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode, return_indices):
    from ..nested_tensor import NestedTensor

    if not isinstance(input, NestedTensor) or ceil_mode or return_indices or triton is None:
        return False
    values = input._packed_values
    if (
        not values.is_cuda
        or values.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or values.dim() != 2
        or _batch_size(input) == 0
        or input._physical_shape.size(1) != 3
        or input._ragged_dims != (1, 2)
        or input._permutation != (1, 2, 0)
    ):
        return False
    kernel = _pool2d_pair(kernel_size)
    stride_pair = kernel if stride is None else _pool2d_pair(stride)
    padding_pair, dilation_pair = _pool2d_pair(padding), _pool2d_pair(dilation)
    if kernel is None or stride_pair is None or padding_pair is None or dilation_pair is None:
        return False
    return all(value > 0 for value in (*kernel, *stride_pair, *dilation_pair)) and all(
        0 <= padding_pair[i] <= kernel[i] // 2 for i in range(2)
    )


def _compiled_max_pool2d(input, kernel_size, stride, padding, dilation):
    from ..aten_functions import _packed_with_shape
    from ..nested_tensor import _layout_scalar
    from .conv2d import _has_size_hint

    kernel = _pool2d_pair(kernel_size)
    stride = kernel if stride is None else _pool2d_pair(stride)
    padding, dilation = _pool2d_pair(padding), _pool2d_pair(dilation)
    shape = input._physical_shape
    spatial = shape[:, 1:]
    shrink = spatial.new_tensor([2 * padding[i] - dilation[i] * (kernel[i] - 1) - 1 for i in range(2)])
    output_spatial = torch.div(spatial + shrink, spatial.new_tensor(stride), rounding_mode="floor") + 1
    torch._assert_async(torch.all(output_spatial > 0), "max_pool2d output dimensions must be positive")
    counts = output_spatial.prod(1)
    output_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    total = _layout_scalar(output_offsets[-1])
    batch_size = shape.shape[0]
    torch._check(total >= batch_size)
    heights = output_spatial[:, 0]
    row_offsets = torch.cat((heights.new_zeros(1), heights.cumsum(0)))
    row_count = _layout_scalar(row_offsets[-1] + 1)
    torch._check(row_count >= batch_size + 1)
    widths = torch.repeat_interleave(output_spatial[:, 1], heights, output_size=row_count - 1)
    pixel_offsets = torch.cat((widths.new_zeros(1), widths.cumsum(0)))
    block_l, _ = _pool_block_size()
    tile_counts = torch.div(counts + block_l - 1, block_l, rounding_mode="floor")
    tile_offsets = torch.cat((tile_counts.new_zeros(1), tile_counts.cumsum(0)))
    # This bound adds at most B-1 tiles and depends only on the returned packed extent.
    tile_count = (total + (block_l - 1) * batch_size) // block_l
    values = input.values()
    device = values.device
    tile_to_batch = torch.bucketize(
        torch.arange(tile_count, device=device), tile_offsets[1:].to(device), right=True
    ).clamp(max=batch_size - 1)
    shapes = torch.cat((spatial, output_spatial), dim=1).to(device)
    maximum = input._max_physical_dims()
    wide_indices = not (_has_size_hint(maximum[1]) and _has_size_hint(maximum[2]) and maximum[1] * maximum[2] < 2**31)
    output_values = _CompiledMaxPool2dFunction.apply(
        values,
        input._offsets.to(device),
        output_offsets.to(device),
        shapes,
        tile_offsets.to(device),
        tile_to_batch,
        tile_count,
        total,
        *kernel,
        *stride,
        *padding,
        *dilation,
        wide_indices,
        torch.is_grad_enabled() and values.requires_grad,
    )
    output_shape = torch.cat((shape[:, :1], output_spatial), dim=1)
    max_output = tuple(
        (maximum[i + 1] + 2 * padding[i] - dilation[i] * (kernel[i] - 1) - 1) // stride[i] + 1 for i in range(2)
    )
    logical_shape = input._logical_shape_from_components(replace_dims={1: max_output[0], 2: max_output[1]})
    return _packed_with_shape(
        input,
        output_values,
        output_shape,
        logical_shape,
        offsets=output_offsets,
        permutation=(1, 2, 0),
        force_explicit_ragged_dims=(1, 2),
        ragged_offsets=(row_offsets, pixel_offsets),
    )


def _packed_avg_pool2d(
    input: NestedTensor,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
) -> NestedTensor | None:
    if ceil_mode or not _can_use_packed_pool2d(input):
        return None
    if not isinstance(kernel_size, int) or (stride is not None and not isinstance(stride, int)):
        return None
    if not isinstance(padding, int):
        return None
    kernel = (int(kernel_size), int(kernel_size))
    stride_value = kernel_size if stride is None else int(stride)
    stride_pair = (stride_value, stride_value)
    padding_pair = (int(padding), int(padding))
    divisor = 0 if divisor_override is None else int(divisor_override)
    if any(value <= 0 for value in (*kernel, *stride_pair)):
        return None
    if min(padding_pair) < 0 or padding_pair[0] > kernel[0] // 2 or padding_pair[1] > kernel[1] // 2:
        return None
    if divisor <= 0 and divisor_override is not None:
        return None
    output_meta = _pool2d_output_meta(input, kernel, stride_pair, padding_pair)
    if output_meta is None:
        return None
    output_shapes, output_packed_sizes, output_shape_tensor = output_meta
    output_offsets = type(input)._offsets_from_sizes(output_packed_sizes, dtype=torch.long)
    total_out = int(output_offsets[-1].item())
    channels = int(input.values().shape[1])
    tile_counts = _pool2d_tile_counts(output_shapes, _pool_block_size()[0])
    input_offsets, output_offsets_device, shape_meta, tile_offsets, tile_to_batch = _make_pool2d_metadata(
        input,
        output_shapes,
        output_offsets,
        tile_counts,
    )
    output_values = _PackedAvgPool2dFunction.apply(
        input.values(),
        input_offsets,
        output_offsets_device,
        shape_meta,
        tile_offsets,
        tile_to_batch,
        sum(tile_counts),
        len(tile_counts),
        total_out,
        channels,
        kernel[0],
        kernel[1],
        stride_pair[0],
        stride_pair[1],
        padding_pair[0],
        padding_pair[1],
        bool(count_include_pad),
        divisor,
    )
    return _from_pool_values(
        input, output_values, output_offsets, output_shape_tensor, output_packed_sizes, output_shapes
    )


def _packed_max_pool2d(
    input: NestedTensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
) -> NestedTensor | None:
    if ceil_mode or not _can_use_packed_pool2d(input):
        return None
    if not isinstance(kernel_size, int) or (stride is not None and not isinstance(stride, int)):
        return None
    if not isinstance(padding, int) or not isinstance(dilation, int):
        return None
    kernel = (int(kernel_size), int(kernel_size))
    stride_value = kernel_size if stride is None else int(stride)
    stride_pair = (stride_value, stride_value)
    padding_pair = (int(padding), int(padding))
    dilation_pair = (int(dilation), int(dilation))
    if any(value <= 0 for value in (*kernel, *stride_pair, *dilation_pair)):
        return None
    if min(padding_pair) < 0 or padding_pair[0] > kernel[0] // 2 or padding_pair[1] > kernel[1] // 2:
        return None
    output_meta = _pool2d_output_meta(input, kernel, stride_pair, padding_pair, dilation_pair)
    if output_meta is None:
        return None
    output_shapes, output_packed_sizes, output_shape_tensor = output_meta
    output_offsets = type(input)._offsets_from_sizes(output_packed_sizes, dtype=torch.long)
    total_out = int(output_offsets[-1].item())
    channels = int(input.values().shape[1])
    tile_counts = _pool2d_tile_counts(output_shapes, _pool_block_size()[0])
    input_offsets, output_offsets_device, shape_meta, tile_offsets, tile_to_batch = _make_pool2d_metadata(
        input,
        output_shapes,
        output_offsets,
        tile_counts,
    )
    output_values = _PackedMaxPool2dFunction.apply(
        input.values(),
        input_offsets,
        output_offsets_device,
        shape_meta,
        tile_offsets,
        tile_to_batch,
        sum(tile_counts),
        len(tile_counts),
        total_out,
        channels,
        kernel[0],
        kernel[1],
        stride_pair[0],
        stride_pair[1],
        padding_pair[0],
        padding_pair[1],
        dilation_pair[0],
        dilation_pair[1],
    )
    return _from_pool_values(
        input, output_values, output_offsets, output_shape_tensor, output_packed_sizes, output_shapes
    )
