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
r"""
``torch.nn.functional.*`` overrides for NestedTensor via ``__torch_function__``.

This module is the **Level 3** dispatch layer, registering handlers for
``F.linear``, ``F.conv*``, ``F.max_pool*``, ``F.embedding``,
``F.layer_norm``, ``F.scaled_dot_product_attention``, and other
``torch.nn.functional`` ops.

Handlers preserve logical sample boundaries, native dtypes and differentiation
semantics. Compiled paths use packed tensor operations or segmented native
kernels with explicit metadata and autograd registrations. Compile support is
recorded per operator and layout; remaining per-element handlers still require
packed implementations before they can enter fullgraph execution.
"""

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.nn import functional as F

from .aten_functions import (
    _is_native_attention_layout,
    _sdpa_flash_values,
    _sdpa_restore_native,
    _sdpa_via_native_flash,
)
from .functions._convolution import _has_static_input_channels
from .functions.channel import channel_shuffle as _channel_shuffle_handler
from .functions.channel import pixel_shuffle as _pixel_shuffle_handler
from .functions.channel import pixel_unshuffle as _pixel_unshuffle_handler
from .functions.conv1d import _can_use_packed_conv1d
from .functions.conv1d import conv1d as _conv1d_handler
from .functions.conv2d import _can_use_packed_conv2d
from .functions.conv2d import conv2d as _conv2d_handler
from .functions.conv_transpose1d import conv_transpose1d as _conv_transpose1d_handler
from .functions.conv_transpose2d import conv_transpose2d as _conv_transpose2d_handler
from .functions.pool1d import avg_pool1d as _avg_pool1d_handler
from .functions.pool1d import max_pool1d as _max_pool1d_handler
from .functions.pool2d import _can_compile_max_pool2d
from .functions.pool2d import avg_pool2d as _avg_pool2d_handler
from .functions.pool2d import max_pool2d as _max_pool2d_handler
from .functions.pool3d import avg_pool3d as _avg_pool3d_handler
from .functions.pool3d import max_pool3d as _max_pool3d_handler
from .ops import (
    NestedTensorFuncRegistry,
    _aligned_values,
    _batch_leading_valid_mask_from_sizes,
    _batch_size,
    _bind_fn,
    _check_execution_guard,
    _compile_unsupported,
    _concat_apply_same_shape,
    _empty_spatial,
    _ensure_nested_input,
    _ExecutionGuardKind,
    _get_batch_dim,
    _is_compiling,
    _map_storage_pair,
    _map_storage_serial,
    _packed_dense_values,
    _per_element_unsupported,
    _physical_to_values_dim,
    _run_layer_norm,
    _run_rms_norm,
    _translate_non_batch_dim,
    _validate_probability,
)

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import FlexKernelOptions

    from .nested_tensor import NestedTensor

_LOW_PRECISION_CUDA_DTYPES = {torch.float16, torch.bfloat16}

try:
    import torch.nn.attention.flex_attention as _torch_flex_attention_module
    from torch.nn.attention.flex_attention import AuxOutput as _FlexAuxOutput
    from torch.nn.attention.flex_attention import BlockMask as _TorchBlockMask
    from torch.nn.attention.flex_attention import create_block_mask as _torch_create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _torch_flex_attention
except Exception:
    _flex_attention_available = False
else:
    _flex_attention_available = True

# Read the runtime exports omitted by Torch's functional stub.
_torch_in_projection: Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None],
    tuple[Tensor, Tensor, Tensor],
] = vars(F)["_in_projection"]
_torch_in_projection_packed: Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor | None], tuple[Tensor, Tensor, Tensor]
] = vars(F)["_in_projection_packed"]


# Helpers


def _concat_tensors(*values: NestedTensor | Tensor) -> tuple[Tensor, ...]:
    r"""
    Return tensors for each input, expanding NestedTensor values to their concatenated representation.

    Args:
        *values: NestedTensor or Tensor inputs to expand.

    Returns:
        tuple[Tensor, ...]: A tuple of tensors with NestedTensors expanded to concatenated form.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> from danling.tensors.nn_functions import _concat_tensors
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]]))
        >>> a, b = _concat_tensors(nt, nt)
        >>> torch.equal(a, nt.values()) and torch.equal(b, nt.values())
        True
    """
    from .nested_tensor import NestedTensor

    ref = None
    for v in values:
        if isinstance(v, NestedTensor):
            ref = v
            break

    if ref is None:
        return tuple(values)

    result = []
    for v in values:
        if isinstance(v, NestedTensor):
            result.append(v.values())
        elif v.dim() < ref.dim():
            # Per-sample tensor (e.g. labels [B]) — pass through unchanged
            result.append(v)
        else:
            if v.shape != ref.shape:
                raise ValueError(
                    f"Cannot apply NestedTensor mask (shape {tuple(ref.shape)}) " f"to tensor of shape {tuple(v.shape)}"
                )
            packed = ref._dense_to_packed_values(v)
            if packed is None:
                raise ValueError(
                    "Cannot extract concatenated values from padded tensor that does not cover NestedTensor shape."
                )
            result.append(packed)
    return tuple(result)


def _attention_outer_size(source: NestedTensor, num_heads: int, head_dim: int) -> torch.Size:
    max_seq = source._logical_shape[1 if source.batch_first else 0]
    if source.batch_first:
        return torch.Size((_batch_size(source), num_heads, max_seq, head_dim))
    return torch.Size((num_heads, _batch_size(source), max_seq, head_dim))


def _sequence_packed_attention_input(source: NestedTensor) -> bool:
    return source._ragged_dims == (0,) and source._permutation == (0, 1)


def _project_attention_values(source: NestedTensor, values: Tensor, num_heads: int, head_dim: int) -> NestedTensor:
    from .aten_functions import _packed_with_shape

    sequence_packed = _sequence_packed_attention_input(source)
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(
        prefix=(num_heads,),
        keep_dims=(0,),
        suffix=(head_dim,),
    )
    return _packed_with_shape(
        source,
        values,
        shape,
        _attention_outer_size(source, num_heads, head_dim),
        permutation=(1, 0, 2) if sequence_packed else None,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        force_explicit_ragged_dims=(1,) if sequence_packed else None,
        preserve_ragged_offsets=sequence_packed,
    )


def _nested_sequence_valid_mask(source: NestedTensor) -> Tensor:
    if _batch_size(source) == 0:
        return torch.empty((0, 0), dtype=torch.bool, device=source.device)
    with torch._C.DisableTorchFunctionSubclass():
        outer = torch.Tensor.size(source)
    lengths = source._physical_shape[:, 0].to(device=source.device, dtype=torch.long)
    max_len = outer[1 if source.batch_first else 0]
    positions = torch.arange(max_len, device=source.device, dtype=torch.long)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def _nested_attention_valid_mask(source: NestedTensor, key_tensor: Tensor) -> Tensor:
    rank = source._physical_shape.size(1)
    if rank <= 1:
        return _nested_sequence_valid_mask(source)

    padded_shape = key_tensor.shape[1:-1]
    return _batch_leading_valid_mask_from_sizes(
        source._physical_shape[:, :-1],
        padded_shape,
        device=source.device,
    )


def _nested_from_padded_tensor(reference: NestedTensor, tensor: Tensor) -> NestedTensor:
    _check_execution_guard(_ExecutionGuardKind.DENSE_REPACK, "nn_functions._nested_from_padded_tensor")
    cls = type(reference)
    if _batch_size(reference) == 0:
        return cls([], **reference._meta(include_dtype=True))
    batch_dense = tensor if reference.batch_first else tensor.movedim(1, 0)
    return _nested_from_batch_leading_tensor(reference, batch_dense)


def _nested_from_batch_leading_tensor(reference: NestedTensor, batch_dense: Tensor) -> NestedTensor:
    from .aten_functions import _packed_with_shape

    _check_execution_guard(_ExecutionGuardKind.DENSE_REPACK, "nn_functions._nested_from_batch_leading_tensor")
    cls = type(reference)
    tensor = batch_dense if reference.batch_first else batch_dense.movedim(0, 1)
    if _batch_size(reference) == 0:
        return cls([], dtype=tensor.dtype, **reference._meta(include_dtype=False))
    values = batch_dense[reference._packed_dense_index(device=batch_dense.device)].contiguous()
    return _packed_with_shape(
        reference,
        values,
        reference._physical_shape_like_batch_dense(batch_dense.shape),
        torch.Size(tensor.shape),
        packed_sizes=reference._packed_sizes,
        element_shapes=reference._element_shapes_like_batch_dense(batch_dense.shape),
    )


def _nested_from_batch_leading_tensor_with_suffix(
    reference: NestedTensor,
    batch_dense: Tensor,
    suffix: tuple[int, ...],
) -> NestedTensor:
    from .aten_functions import _packed_with_shape

    _check_execution_guard(
        _ExecutionGuardKind.DENSE_REPACK, "nn_functions._nested_from_batch_leading_tensor_with_suffix"
    )
    cls = type(reference)
    suffix = tuple(int(size) for size in suffix)
    tensor = batch_dense if reference.batch_first else batch_dense.movedim(0, 1)
    if _batch_size(reference) == 0:
        return cls([], dtype=tensor.dtype, **reference._meta(include_dtype=False))
    values = batch_dense[reference._packed_dense_index(device=batch_dense.device)].contiguous()
    shape, packed_sizes, element_shapes = reference._shape_meta_from_components(suffix=suffix)
    outer_size = reference._logical_shape_from_components(suffix=suffix)
    permutation = tuple(int(dim) for dim in reference._permutation) + tuple(
        range(reference._physical_shape.size(1), reference._physical_shape.size(1) + len(suffix))
    )
    return _packed_with_shape(
        reference,
        values,
        shape,
        outer_size,
        permutation=permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _nested_full_valid_mask_batch_leading(source: NestedTensor, batch_dense: Tensor) -> Tensor:
    r"""Return a full-rank validity mask for a batch-leading dense materialization."""
    return _batch_leading_valid_mask_from_sizes(
        source._physical_shape,
        batch_dense.shape[1:],
        device=batch_dense.device,
    )


def _nested_full_valid_mask(source: NestedTensor, tensor: Tensor) -> Tensor:
    r"""Return a full-rank validity mask matching ``tensor`` without squeezing static channel dims."""
    batch_dense = tensor if source.batch_first else tensor.movedim(1, 0)
    valid = _nested_full_valid_mask_batch_leading(source, batch_dense)
    return valid if source.batch_first else valid.movedim(0, 1)


def _apply_per_element(input: NestedTensor, op: Callable, *args, **kwargs) -> NestedTensor:
    r"""
    Applies an operator to each tensor in a NestedTensor serially.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> from danling.tensors.nn_functions import _apply_per_element
        >>> nt = NestedTensor(torch.tensor([1.0, -2.0]), torch.tensor([3.0, -4.0, 5.0]))
        >>> out = _apply_per_element(nt, torch.abs)
        >>> ref = torch.abs(nt.tensor)
        >>> torch.equal(out, ref)
        True
    """
    return _map_storage_serial(input, lambda t: op(t, *args, **kwargs))


def _apply_with_indices(input: NestedTensor, pool_fn: Callable, *args, **kwargs):
    r"""Applies a pooling op that returns (output, indices) to each element of a NestedTensor."""
    return _map_storage_pair(input, lambda t: pool_fn(t, *args, return_indices=True, **kwargs))


def _apply_pair(input: NestedTensor | Tensor, other: NestedTensor | Tensor, op: Callable, *args, **kwargs):
    r"""
    Applies a binary operator to a NestedTensor and another operand.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> from danling.tensors.nn_functions import _apply_pair
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
        >>> other = torch.tensor([1.0, 1.0])
        >>> out = _apply_pair(nt, other, torch.add)
        >>> ref = torch.add(nt.tensor, other)
        >>> torch.equal(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    cls = type(input) if isinstance(input, NestedTensor) else type(other)
    nested: NestedTensor = _ensure_nested_input(input, other, cls)
    if _batch_size(nested) == 0:
        return cls([], **nested._meta(include_dtype=True))
    if isinstance(other, NestedTensor) and _batch_size(nested) != _batch_size(other):
        raise ValueError(
            "NestedTensor batch length mismatch between input and other: "
            f"input={_batch_size(nested)}, other={_batch_size(other)}"
        )
    if isinstance(other, NestedTensor):
        return cls((op(x, y, *args, **kwargs) for x, y in zip(nested._storage, other._storage)), **nested._meta())
    return _map_storage_serial(nested, lambda x: op(x, other, *args, **kwargs))


def _apply_packed(input: NestedTensor, op: Callable, *args, **kwargs) -> NestedTensor:
    r"""
    Applies an operator to a NestedTensor and return a NestedTensor result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> from danling.tensors.nn_functions import _apply_packed
        >>> nt = NestedTensor(torch.tensor([1.0, -2.0]), torch.tensor([3.0, -4.0, 5.0]))
        >>> out = _apply_packed(nt, torch.abs)
        >>> ref = torch.abs(nt.tensor)
        >>> torch.equal(out, ref)
        True
    """
    return _concat_apply_same_shape(input, lambda t: op(t, *args, **kwargs))


# Out-of-place activations run on packed values; mutations need wrapper autograd.


def _activation_handler(input: NestedTensor, *args, _fn=None, inplace=False, **kwargs):
    r"""Run an activation on packed storage with native in-place behavior."""
    if inplace:
        with torch._C.DisableTorchFunctionSubclass():
            return _fn(input, *args, inplace=True, **kwargs)
    new_values = _fn(input.values(), *args, **kwargs)
    return input._packed_like_unchecked(new_values)


@NestedTensorFuncRegistry.implement(F.prelu, compile_safe=True)
def prelu(input: NestedTensor, weight: Tensor) -> NestedTensor:
    from .ops import _physical_to_values_dim

    if weight.numel() == 1:
        return input._packed_like_unchecked(F.prelu(input.values(), weight))
    channel_dim = _physical_to_values_dim(input, 0)
    if channel_dim is None:
        if _batch_size(input) == 0:
            return input._packed_like_unchecked(input.values())
        if weight.dim() != 1:
            raise RuntimeError("prelu: weight must have one dimension")
        values = input.values()
        F.prelu(values[:0], weight[:1])
        torch._assert_async(
            torch.all(input._physical_shape[:, 0] == weight.numel()),
            "prelu: per-channel weights must match every sample's channel extent",
        )
        batch, local = input._packed_batch_local_indices(device=values.device)
        coordinates = input._packed_varying_coords(batch, local, device=values.device)
        channels = coordinates[input._varying_dims.index(0)]
        slopes = weight.index_select(0, channels)
        return input._packed_like_unchecked(F.prelu(values.unsqueeze(0), slopes).squeeze(0))
    values = input.values().movedim(channel_dim, 1)
    output = F.prelu(values, weight).movedim(1, channel_dim)
    return input._packed_like_unchecked(output)


NN_ACTIVATION_OPS: list[Callable[..., Tensor]] = [
    F.relu,
    F.relu6,
    F.elu,
    F.celu,
    F.selu,
    F.gelu,
    F.silu,
    F.mish,
    F.leaky_relu,
    F.rrelu,
    F.hardsigmoid,
    F.hardswish,
    F.hardtanh,
    F.logsigmoid,
    F.softplus,
    F.softshrink,
    F.hardshrink,
    F.tanhshrink,
    F.softsign,
    F.sigmoid,
    F.tanh,
]


# Attention


def _attention_inputs(
    query: NestedTensor, key: NestedTensor | Tensor, value: NestedTensor | Tensor, *, batch_first: bool
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Use zero padding for projection and matmul, independent of display padding."""
    from .nested_tensor import NestedTensor

    def materialize(source):
        if isinstance(source, NestedTensor):
            if source.padding_value:
                dense = source._materialize_batch_leading(0)
                return dense if batch_first else dense.transpose(0, 1)
            source = source.tensor
        elif source.dim() < query.dim():
            # Shared SDPA keys and values have no batch axis to move.
            return source
        return source if query.batch_first == batch_first else source.transpose(0, 1)

    q = materialize(query)
    k = q if key is query else materialize(key)
    v = q if value is query else k if value is key else materialize(value)
    return q, k, v


def _broadcast_sdpa_heads(query: NestedTensor, key: Tensor, value: Tensor) -> tuple[NestedTensor, Tensor, Tensor]:
    r"""Expand singleton heads within each sample before padding hides their widths."""
    from .nested_tensor import NestedTensor

    def counts(source):
        if isinstance(source, NestedTensor):
            return source._physical_shape[:, 0]
        head_dim = 1 if source.ndim == 4 and query.batch_first else 0
        width = source.size(head_dim) if source.ndim >= 3 else 1
        return torch.full_like(query._physical_shape[:, 0], width)

    q, k, v = counts(query), counts(key), counts(value)
    heads = torch.where(q == 1, k, q)
    heads = torch.where(heads == 1, v, heads)

    def expand(source, widths):
        if torch.equal(widths, heads):
            return source
        if ((widths != 1) & (widths != heads)).any():
            raise RuntimeError("SDPA head counts must broadcast for each sample")
        if not isinstance(source, NestedTensor):
            return source
        lengths = source._physical_shape[:, 1]
        # Derive coordinates from CPU lengths, avoiding a device nonzero on the padded canvas.
        rows = int((heads * lengths).sum())
        placeholder = source.values().new_empty(()).expand(rows, source.size(-1))
        layout = source.packed_with_rectangular_lengths(placeholder, heads, lengths)
        batch, head, position, _ = layout._packed_dense_index()
        head = torch.where(widths.to(source.device)[batch] == 1, 0, head)
        values = source._materialize_batch_leading(0)[batch, head, position]
        return layout.packed_like(values)

    expanded_key = expand(key, k)
    return expand(query, q), expanded_key, expanded_key if value is key else expand(value, v)


def _nested_sdpa_mask(
    mask: NestedTensor,
    query: NestedTensor,
    key: NestedTensor | Tensor,
    query_tensor: Tensor,
    key_tensor: Tensor,
    *,
    enable_gqa: bool,
) -> Tensor:
    r"""Broadcast singleton mask axes within each sample, excluding the batch axis."""
    from .nested_tensor import NestedTensor

    # Use the batch-leading key layout even for a dense sequence-first key.
    # Ordinary attention broadcasts Q and K heads, while GQA uses Q heads.
    q_sizes = query._physical_shape
    if isinstance(key, NestedTensor):
        k_sizes = key._physical_shape
    else:
        key_shape = key_tensor.shape[-q_sizes.size(1) :]
        k_sizes = q_sizes.new_tensor(key_shape).expand(q_sizes.size(0), -1)
    prefix = query_tensor.shape[1:-2]
    heads = q_sizes[:, :-2]
    if not enable_gqa:
        prefix = torch.broadcast_shapes(query_tensor.shape[:-2], key_tensor.shape[:-2])[1:]
        key_heads = k_sizes[:, :-2]
        # Shared keys can omit leading dimensions.
        if key_heads.size(1) < heads.size(1):
            key_heads = F.pad(key_heads, (heads.size(1) - key_heads.size(1), 0), value=1)
        heads = torch.where(heads == 1, key_heads, heads)
    score_shape = (*prefix, query_tensor.size(-2), key_tensor.size(-2))
    sizes = mask._physical_shape
    shift = len(score_shape) - sizes.size(1)
    if shift < 0:
        raise RuntimeError("SDPA mask has more dimensions than the attention scores")
    scores = torch.cat((heads, q_sizes[:, -2:-1], k_sizes[:, -2:-1]), dim=1)[:, shift:]
    if ((sizes != 1) & (sizes != scores)).any():
        raise RuntimeError("SDPA mask must broadcast to the attention scores for each sample")

    dense = mask._materialize_batch_leading(0) if mask.padding_value else mask.tensor.movedim(_get_batch_dim(mask), 0)
    # Globally singleton dimensions can broadcast directly in SDPA. Only
    # mixed widths need an explicit expansion across the padded batch.
    for dim, extent in enumerate(score_shape[shift:]):
        axis = dim + 1
        if dense.size(axis) == 1:
            continue
        if extent != dense.size(axis):
            padding = (0, 0) * (dense.dim() - axis - 1) + (0, extent - dense.size(axis))
            dense = F.pad(dense, padding)
        singleton = (sizes[:, dim] == 1) & (scores[:, dim] > 1)
        if singleton.any():
            expand = singleton.to(mask.device).view(-1, *((1,) * (dense.dim() - 1)))
            dense = torch.where(expand, dense.narrow(axis, 0, 1), dense)
    for _ in range(shift):
        dense = dense.unsqueeze(1)
    return dense


def _build_sdpa_mask(
    query: NestedTensor,
    key: NestedTensor | Tensor,
    attn_mask: NestedTensor | Tensor | None,
    is_causal: bool,
    query_tensor: Tensor,
    key_tensor: Tensor,
    *,
    enable_gqa: bool = False,
) -> tuple:
    r"""
    Build combined attention mask for batched SDPA.

    Constructs a mask that prevents attention to padding key positions,
    combines with any user-provided attn_mask, and handles is_causal conflicts.

    Returns:
        (combined_mask, is_causal): The combined mask and updated is_causal flag.
    """
    from .nested_tensor import NestedTensor

    # Structural and causal masks use True for visible keys.
    combined = None
    if isinstance(key, NestedTensor):
        key_mask = _nested_attention_valid_mask(key, key_tensor)
        if enable_gqa and key_mask.dim() >= 3 and key_tensor.size(-3) != query_tensor.size(-3):
            # Key lengths are shared across each sample's heads regardless of
            # which axis was chosen for packing equal-length samples.
            key_mask = key_mask[..., :1, :]
        combined = key_mask.unsqueeze(-2)
        while combined.dim() < query_tensor.dim():
            combined = combined.unsqueeze(1)

    if is_causal and (combined is not None or attn_mask is not None):
        q_len = query_tensor.size(-2)
        k_len = key_tensor.size(-2)
        causal = torch.ones(q_len, k_len, dtype=torch.bool, device=query_tensor.device).tril()
        combined = causal if combined is None else combined & causal
        is_causal = False

    if isinstance(attn_mask, NestedTensor):
        attn_mask = _nested_sdpa_mask(attn_mask, query, key, query_tensor, key_tensor, enable_gqa=enable_gqa)

    if attn_mask is not None:
        # A discarded query row still participates in the backward matmul.
        if attn_mask.is_floating_point():
            valid = _nested_attention_valid_mask(query, query_tensor).unsqueeze(-1)
            combined = valid if combined is None else combined & valid
        if combined is None:
            combined = attn_mask
        elif attn_mask.dtype == torch.bool:
            combined = combined & attn_mask
        else:
            # Masked positions must ignore even nonfinite padding biases.
            combined = attn_mask.masked_fill(~combined, float("-inf"))

    # SDPA accepts FP32 biases even for low-precision queries.
    if (
        combined is not None
        and combined.is_floating_point()
        and combined.dtype not in (torch.float32, query_tensor.dtype)
    ):
        combined = combined.to(query_tensor.dtype)

    return combined, is_causal


def _sdpa_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether a scaled-dot-product-attention call stays on the packed native/flex path."""
    from .nested_tensor import NestedTensor

    query = args[0] if len(args) > 0 else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
    dropout_p = float(cast(Any, args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)))
    is_causal = bool(args[5] if len(args) > 5 else kwargs.get("is_causal", False))
    enable_gqa = bool(args[7] if len(args) > 7 else kwargs.get("enable_gqa", False))

    if not isinstance(query, NestedTensor):
        return True
    if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
        return False
    if _batch_size(query) != _batch_size(key) or _batch_size(query) != _batch_size(value):
        return True
    if query.batch_first != key.batch_first or query.batch_first != value.batch_first:
        return True
    if attn_mask is not None:
        return False
    if not (
        _is_native_attention_layout(query)
        and _is_native_attention_layout(key)
        and _is_native_attention_layout(value)
        and query.values().is_cuda
    ):
        return False
    if (
        query.dtype in _LOW_PRECISION_CUDA_DTYPES
        and torch.backends.cuda.flash_sdp_enabled()
        and max(query.values().size(-1), value.values().size(-1)) <= 256
        and _sdpa_causal_alignment_is_safe(query, key, is_causal)
    ):
        return True
    return not enable_gqa and dropout_p == 0.0 and _flex_attention_available


def _sdpa_causal_alignment_is_safe(query: NestedTensor, key: NestedTensor, is_causal: bool) -> bool:
    r"""Flash's bottom-right causal alignment equals SDPA's upper-left rule when lengths match."""
    if not is_causal or query._offsets is key._offsets:
        return True
    from .aten_functions import _is_fake_tensor

    # Compiled/fake execution checks equal partition contents at runtime before
    # the native call rather than specializing or relying on object identity.
    if _is_compiling() or _is_fake_tensor(query._offsets) or _is_fake_tensor(key._offsets):
        return True
    return torch.equal(query._offsets, key._offsets)


def _mha_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether a multi-head-attention call stays on the packed SDPA-backed fast path."""
    from .nested_tensor import NestedTensor

    query = args[0] if len(args) > 0 else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    embed_dim_to_check = int(cast(Any, args[3] if len(args) > 3 else kwargs.get("embed_dim_to_check", 0)))
    num_heads = int(cast(Any, args[4] if len(args) > 4 else kwargs.get("num_heads", 1)))
    bias_k = args[7] if len(args) > 7 else kwargs.get("bias_k")
    bias_v = args[8] if len(args) > 8 else kwargs.get("bias_v")
    add_zero_attn = bool(args[9] if len(args) > 9 else kwargs.get("add_zero_attn", False))
    dropout_p = float(cast(Any, args[10] if len(args) > 10 else kwargs.get("dropout_p", 0.0)))
    training = bool(args[13] if len(args) > 13 else kwargs.get("training", True))
    key_padding_mask = args[14] if len(args) > 14 else kwargs.get("key_padding_mask")
    need_weights = bool(args[15] if len(args) > 15 else kwargs.get("need_weights", True))
    attn_mask = args[16] if len(args) > 16 else kwargs.get("attn_mask")
    static_k = args[21] if len(args) > 21 else kwargs.get("static_k")
    static_v = args[22] if len(args) > 22 else kwargs.get("static_v")
    is_causal = bool(args[24] if len(args) > 24 else kwargs.get("is_causal", False))
    if is_causal and key_padding_mask is None and not need_weights:
        attn_mask = None

    if not isinstance(query, NestedTensor):
        return True
    if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
        return False
    if _batch_size(query) != _batch_size(key) or _batch_size(query) != _batch_size(value):
        return True
    if query.batch_first != key.batch_first or query.batch_first != value.batch_first:
        return True
    if (
        need_weights
        or key_padding_mask is not None
        or attn_mask is not None
        or bias_k is not None
        or bias_v is not None
        or add_zero_attn
        or static_k is not None
        or static_v is not None
        or query._physical_shape.size(1) != 2
        or key._physical_shape.size(1) != 2
        or value._physical_shape.size(1) != 2
        or query.values().dim() != 2
        or key.values().dim() != 2
        or value.values().dim() != 2
        or not all(_sequence_packed_attention_input(tensor) for tensor in (query, key, value))
        or not query.values().is_cuda
        or not key.values().is_cuda
        or not value.values().is_cuda
    ):
        return False
    head_dim = embed_dim_to_check // num_heads
    if head_dim * num_heads != embed_dim_to_check:
        return True
    effective_dropout_p = dropout_p if training else 0.0
    if query.dtype in _LOW_PRECISION_CUDA_DTYPES and torch.backends.cuda.flash_sdp_enabled():
        return True
    return effective_dropout_p == 0.0 and _flex_attention_available


@functools.lru_cache(maxsize=None)
def _training_default(fn: Callable) -> bool:
    r"""Return an op's own ``training`` default.

    The dropout variants do not agree on it -- ``alpha_dropout`` and
    ``feature_alpha_dropout`` default to ``False`` while the rest default to ``True`` --
    so a shared handler must read the default off the op rather than assume one.
    """
    parameter = inspect.signature(fn).parameters.get("training")
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return True
    return bool(parameter.default)


def _make_dropout_compile_guard(fn: Callable) -> Callable[[tuple, dict[str, object]], bool]:
    r"""Build the compile guard for one dropout variant, bound to that op's own defaults."""

    def _dropout_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
        r"""Return whether a dropout call is a no-op under compile."""
        training = bool(args[2] if len(args) > 2 else kwargs.get("training", _training_default(fn)))
        p = float(cast(Any, args[1] if len(args) > 1 else kwargs.get("p", 0.5)))
        return (not training) or p == 0.0

    return _dropout_compile_safe_inputs


def _make_conv_compile_guard(rank: int) -> Callable[[tuple, dict[str, object]], bool]:
    r"""Admit convolution geometries implemented with packed tensor operations."""

    def _argument(args: tuple, kwargs: dict[str, object], position: int, name: str, default):
        return args[position] if len(args) > position else kwargs.get(name, default)

    def _unit_tuple(value, unit: int) -> bool:
        if isinstance(value, str):
            return unit == 0 and value in ("same", "valid")
        if isinstance(value, int):
            value = (value,) * rank
        if not isinstance(value, (tuple, list)) or len(value) != rank:
            return False
        return all(item == unit for item in value)

    def _conv_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
        input = _argument(args, kwargs, 0, "input", None)
        weight = _argument(args, kwargs, 1, "weight", None)
        if not hasattr(input, "_physical_shape") or not isinstance(weight, Tensor) or weight.dim() != rank + 2:
            return False
        packed_supported = _can_use_packed_conv1d if rank == 1 else _can_use_packed_conv2d
        if packed_supported(
            input,
            weight,
            _argument(args, kwargs, 2, "bias", None),
            _argument(args, kwargs, 3, "stride", 1),
            _argument(args, kwargs, 4, "padding", 0),
            _argument(args, kwargs, 5, "dilation", 1),
            _argument(args, kwargs, 6, "groups", 1),
        ):
            return True
        if any(int(size) != 1 for size in weight.shape[2:]) or _argument(args, kwargs, 6, "groups", 1) != 1:
            return False
        if not (
            _unit_tuple(_argument(args, kwargs, 3, "stride", 1), 1)
            and _unit_tuple(_argument(args, kwargs, 4, "padding", 0), 0)
            and _unit_tuple(_argument(args, kwargs, 5, "dilation", 1), 1)
        ):
            return False
        return _has_static_input_channels(input, int(weight.shape[1]), rank)

    return _conv_compile_safe_inputs


def _max_pool2d_compile_guard(args: tuple, kwargs: dict[str, object]) -> bool:
    def argument(position, name, default):
        return args[position] if len(args) > position else kwargs.get(name, default)

    return _can_compile_max_pool2d(
        argument(0, "input", None),
        argument(1, "kernel_size", None),
        argument(2, "stride", None),
        argument(3, "padding", 0),
        argument(4, "dilation", 1),
        argument(5, "ceil_mode", False),
        argument(6, "return_indices", False),
    )


def _as_flex_packed_dense(nt: NestedTensor) -> Tensor:
    r"""Build a dense packed FlexAttention view shaped ``(1, heads, total_seq, dim)``."""
    if not _flex_attention_available:
        raise RuntimeError("FlexAttention is unavailable in this PyTorch build.")
    if not _is_native_attention_layout(nt):
        raise ValueError("DanLing FlexAttention expects elements shaped like (heads, seq, dim).")
    return nt.values().contiguous().movedim(1, 0).unsqueeze(0)


def _restore_flex_dense_tensor(output: Tensor, query: NestedTensor) -> NestedTensor:
    r"""Restore dense packed FlexAttention outputs into DanLing NestedTensor storage."""
    if output.dim() < 3 or output.size(0) != 1:
        raise ValueError(
            "DanLing FlexAttention dense restore expects output shaped like (1, heads, total_seq, ...), "
            f"got {tuple(output.shape)}"
        )
    values = output.squeeze(0).movedim(0, 1).contiguous()
    return _sdpa_restore_native(values, query)


def _restore_flex_output(output, query: NestedTensor):
    r"""Recursively convert dense packed FlexAttention outputs back into DanLing outputs."""
    if isinstance(output, Tensor) and output.dim() >= 3 and output.size(0) == 1:
        return _restore_flex_dense_tensor(output, query)
    if _flex_attention_available and isinstance(output, _FlexAuxOutput):
        return type(output)(
            lse=_restore_flex_output(output.lse, query) if output.lse is not None else None,
            max_scores=_restore_flex_output(output.max_scores, query) if output.max_scores is not None else None,
        )
    if isinstance(output, tuple):
        return tuple(_restore_flex_output(item, query) for item in output)
    return output


def _flex_allow_all(_batch, _head, q_idx, _kv_idx):
    r"""Default FlexAttention mask that allows every position inside each sequence."""
    return torch.ones_like(q_idx, dtype=torch.bool)


def _flex_causal(_batch, _head, q_idx, kv_idx):
    r"""FlexAttention mask that forbids attending to future positions inside each sequence.

    ``_flex_wrap_mask_mod`` supplies per-sequence local indices and conjoins the
    same-sequence guard, so this reproduces ``is_causal=True`` per ragged element.
    """
    return q_idx >= kv_idx


def _flex_wrap_mask_mod(mask_mod: Callable, query: NestedTensor, key: NestedTensor) -> Callable:
    r"""Adapt a per-sequence DanLing Flex mask function to packed global indices."""
    q_sequence = query.packed_batch_indices(device=query.device)
    k_sequence = key.packed_batch_indices(device=key.device)
    q_local_lut = query.packed_local_indices(device=query.device)
    k_local_lut = key.packed_local_indices(device=key.device)

    def wrapped(batch, head, q_idx, kv_idx):
        q_batch = q_sequence[q_idx]
        kv_batch = k_sequence[kv_idx]
        same_sequence = q_batch == kv_batch
        q_local = q_local_lut[q_idx]
        kv_local = k_local_lut[kv_idx]
        inner = mask_mod(q_batch, head, q_local, kv_local)
        return same_sequence & inner

    return wrapped


def _flex_wrap_score_mod(score_mod: Callable, query: NestedTensor, key: NestedTensor) -> Callable:
    r"""Adapt a per-sequence DanLing Flex score modifier to packed global indices."""
    q_sequence = query.packed_batch_indices(device=query.device)
    k_sequence = key.packed_batch_indices(device=key.device)
    q_local_lut = query.packed_local_indices(device=query.device)
    k_local_lut = key.packed_local_indices(device=key.device)

    def wrapped(score, batch, head, q_idx, kv_idx):
        q_batch = q_sequence[q_idx]
        kv_batch = k_sequence[kv_idx]
        same_sequence = q_batch == kv_batch
        q_local = q_local_lut[q_idx]
        kv_local = k_local_lut[kv_idx]
        modified = score_mod(score, q_batch, head, q_local, kv_local)
        return torch.where(same_sequence, modified, score)

    return wrapped


def _apply_score_mod_block(score_mod: Callable, score: Tensor, index: int) -> Tensor:
    r"""Apply a Flex ``score_mod`` to one local ``(head, q, kv)`` score block."""
    heads, q_len, kv_len = (int(size) for size in score.shape[:3])
    device = score.device
    head = torch.arange(heads, device=device).view(heads, 1, 1)
    q_idx = torch.arange(q_len, device=device).view(1, q_len, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, 1, kv_len)
    batch = torch.tensor(index, device=device, dtype=torch.long)
    return score_mod(score, batch, head, q_idx, kv_idx).broadcast_to(score.shape).contiguous()


def _flex_eager_ragged(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    score_mod: Callable | None,
    scale: float | None,
    is_causal: bool = False,
) -> NestedTensor:
    r"""Eager default FlexAttention per ragged element, so no dense ``total_seq**2`` densification."""
    outputs = []
    batch_dim = _get_batch_dim(query)
    for index, (q, k, v) in enumerate(zip(query.unbind(batch_dim), key.unbind(batch_dim), value.unbind(batch_dim))):
        if score_mod is None:
            outputs.append(F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=is_causal, scale=scale))
            continue
        softmax_scale = scale if scale is not None else q.shape[-1] ** -0.5
        scores = (q @ k.transpose(-1, -2)) * softmax_scale
        scores = _apply_score_mod_block(score_mod, scores, index)
        if is_causal:
            # Upper-left aligned, matching the dense is_causal contract for q_len != kv_len.
            allowed = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
            scores = scores.masked_fill(~allowed, float("-inf"))
        outputs.append(torch.softmax(scores, dim=-1) @ v)
    return type(query)(outputs, **query._meta())


@functools.lru_cache(maxsize=8)
def _cached_same_sequence_block_mask(
    q_sizes: tuple[int, ...],
    k_sizes: tuple[int, ...],
    num_heads: int | None,
    block_size: int | tuple[int, int],
    device_type: str,
    device_index: int | None,
):
    r"""Cache the default same-sequence Flex block mask for repeated packed layouts."""
    if device_index is None:
        device = torch.device(device_type)
    else:
        device = torch.device(device_type, device_index)
    if isinstance(block_size, int):
        q_block_size = kv_block_size = block_size
    else:
        q_block_size, kv_block_size = block_size

    q_total = int(sum(q_sizes))
    k_total = int(sum(k_sizes))
    q_blocks = (q_total + q_block_size - 1) // q_block_size
    k_blocks = (k_total + kv_block_size - 1) // kv_block_size
    partial_blocks = torch.zeros((q_blocks, k_blocks), dtype=torch.int32)
    full_blocks = torch.zeros((q_blocks, k_blocks), dtype=torch.int32)
    has_full_blocks = False

    q_start = 0
    k_start = 0
    for q_len, k_len in zip(q_sizes, k_sizes):
        q_end = q_start + int(q_len)
        k_end = k_start + int(k_len)

        q_row_start = q_start // q_block_size
        q_row_end = (q_end + q_block_size - 1) // q_block_size
        k_col_start = k_start // kv_block_size
        k_col_end = (k_end + kv_block_size - 1) // kv_block_size
        partial_blocks[q_row_start:q_row_end, k_col_start:k_col_end] = 1

        q_full_start = (q_start + q_block_size - 1) // q_block_size
        q_full_end = q_end // q_block_size
        k_full_start = (k_start + kv_block_size - 1) // kv_block_size
        k_full_end = k_end // kv_block_size
        if q_full_start < q_full_end and k_full_start < k_full_end:
            full_blocks[q_full_start:q_full_end, k_full_start:k_full_end] = 1
            partial_blocks[q_full_start:q_full_end, k_full_start:k_full_end] = 0
            has_full_blocks = True

        q_start = q_end
        k_start = k_end

    def _dense_to_ordered(mask: Tensor) -> tuple[Tensor, Tensor]:
        return mask.sum(dim=-1).to(torch.int32), torch.argsort(mask, dim=-1, descending=True, stable=True).to(
            torch.int32
        )

    kv_num_blocks, kv_indices = _dense_to_ordered(partial_blocks)
    head_count = 1 if num_heads is None else int(num_heads)
    kv_num_blocks = kv_num_blocks.unsqueeze(0).unsqueeze(0).expand(1, head_count, q_blocks).contiguous().to(device)
    kv_indices = kv_indices.unsqueeze(0).unsqueeze(0).expand(1, head_count, q_blocks, k_blocks).contiguous().to(device)

    if has_full_blocks:
        full_kv_num_blocks, full_kv_indices = _dense_to_ordered(full_blocks)
        full_kv_num_blocks = (
            full_kv_num_blocks.unsqueeze(0).unsqueeze(0).expand(1, head_count, q_blocks).contiguous().to(device)
        )
        full_kv_indices = (
            full_kv_indices.unsqueeze(0).unsqueeze(0).expand(1, head_count, q_blocks, k_blocks).contiguous().to(device)
        )
    else:
        full_kv_num_blocks = None
        full_kv_indices = None

    # mask_mod gathers a sequence lookup instead of searchsorted, which Inductor cannot lower in the
    # pointwise kernel that re-evaluates mask_mod for partial blocks.
    q_sizes_tensor = torch.tensor(q_sizes, device=device, dtype=torch.long)
    k_sizes_tensor = torch.tensor(k_sizes, device=device, dtype=torch.long)
    q_sequence = torch.repeat_interleave(torch.arange(q_sizes_tensor.numel(), device=device), q_sizes_tensor)
    k_sequence = torch.repeat_interleave(torch.arange(k_sizes_tensor.numel(), device=device), k_sizes_tensor)

    def wrapped(_batch, _head, q_idx, kv_idx):
        return q_sequence[q_idx] == k_sequence[kv_idx]

    return _TorchBlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=(q_block_size, kv_block_size),
        mask_mod=wrapped,
        seq_lengths=(q_total, k_total),
    )


def _same_sequence_block_mask(
    query: NestedTensor,
    key: NestedTensor,
    num_heads: int | None,
    block_size: int | tuple[int, int],
):
    r"""Build same-sequence blocks from tensor metadata without a token-by-token mask."""
    if isinstance(block_size, int):
        q_block_size = kv_block_size = block_size
    else:
        q_block_size, kv_block_size = block_size
    q_total = query._packed_values.shape[0]
    k_total = key._packed_values.shape[0]
    q_blocks = (q_total + q_block_size - 1) // q_block_size
    k_blocks = (k_total + kv_block_size - 1) // kv_block_size
    q_sequence = query.packed_batch_indices(device=query.device)
    k_sequence = key.packed_batch_indices(device=key.device)
    q_start = torch.arange(q_blocks, device=query.device) * q_block_size
    k_start = torch.arange(k_blocks, device=key.device) * kv_block_size
    q_first = q_sequence[q_start]
    k_first = k_sequence[k_start]
    q_last = q_sequence[torch.clamp(q_start + q_block_size, max=q_total) - 1]
    k_last = k_sequence[torch.clamp(k_start + kv_block_size, max=k_total) - 1]
    # Sequence IDs are monotonic. Overlapping intervals include every allowed
    # token pair; empty sequences can only add partial blocks filtered by mask_mod.
    partial = (q_first[:, None] <= k_last[None, :]) & (k_first[None, :] <= q_last[:, None])
    # Full tiles must belong to one sequence and exclude the final padding tile.
    full = (
        (q_first[:, None] == k_first[None, :])
        & (q_first[:, None] == q_last[:, None])
        & (k_first[None, :] == k_last[None, :])
        & (q_start[:, None] + q_block_size <= q_total)
        & (k_start[None, :] + kv_block_size <= k_total)
    )
    partial = partial & ~full
    head_count = 1 if num_heads is None else num_heads

    def ordered(blocks):
        sorted_blocks, indices = torch.sort(blocks.to(torch.int32), dim=-1, descending=True, stable=True)
        counts = sorted_blocks.sum(dim=-1).to(torch.int32)
        indices = indices.to(torch.int32)
        return (
            counts[None, None].expand(1, head_count, q_blocks).contiguous(),
            indices[None, None].expand(1, head_count, q_blocks, k_blocks).contiguous(),
        )

    kv_num_blocks, kv_indices = ordered(partial)
    full_kv_num_blocks, full_kv_indices = ordered(full)

    def wrapped(_batch, _head, q_idx, kv_idx):
        return q_sequence[q_idx] == k_sequence[kv_idx]

    return _TorchBlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=(q_block_size, kv_block_size),
        mask_mod=wrapped,
        seq_lengths=(q_total, k_total),
    )


def _packed_sizes_tuple(source: NestedTensor) -> tuple[int, ...]:
    r"""Return per-element packed sizes directly from canonical packed offsets."""
    if source._packed_sizes is not None:
        return source._packed_sizes

    from .aten_functions import _is_fake_tensor

    if _is_fake_tensor(source._offsets):
        raise RuntimeError(
            "Packed sizes are unavailable for FlexAttention block-mask construction under fake tensor mode."
        )
    return tuple(int(size) for size in (source._offsets[1:] - source._offsets[:-1]).tolist())


def create_flex_block_mask(
    mask_mod: Callable,
    query: NestedTensor,
    key: NestedTensor | None = None,
    *,
    num_heads: int | None = None,
    block_size: int | tuple[int, int] = 128,
    compile_mask: bool = False,
):
    r"""Create a FlexAttention block mask directly from DanLing ragged attention storage."""
    if not _flex_attention_available:
        raise RuntimeError("FlexAttention is unavailable in this PyTorch build.")
    if key is None:
        key = query
    if _batch_size(query) != _batch_size(key):
        raise ValueError(
            "NestedTensor batch length mismatch between query and key: "
            f"query={_batch_size(query)}, key={_batch_size(key)}"
        )
    compiling = torch.compiler.is_compiling()
    if mask_mod is _flex_allow_all and (compiling or not compile_mask):
        if compiling:
            return _same_sequence_block_mask(query, key, num_heads, block_size)
        return _cached_same_sequence_block_mask(
            _packed_sizes_tuple(query),
            _packed_sizes_tuple(key),
            num_heads,
            block_size,
            query.device.type,
            query.device.index,
        )
    wrapped_mask_mod = _flex_wrap_mask_mod(mask_mod, query, key)
    return _torch_create_block_mask(
        wrapped_mask_mod,
        1,
        num_heads,
        query._packed_values.shape[0],
        key._packed_values.shape[0],
        device=query.device,
        BLOCK_SIZE=block_size,
        _compile=compile_mask and not compiling,
    )


def _same_sequence_flex_mask(_batch, _head, q_idx, kv_idx, q_sequence, k_sequence):
    return q_sequence[q_idx] == k_sequence[kv_idx]


def _causal_sequence_flex_mask(_batch, _head, q_idx, kv_idx, q_sequence, k_sequence, q_local, k_local):
    return (q_sequence[q_idx] == k_sequence[kv_idx]) & (q_local[q_idx] >= k_local[kv_idx])


def _sdpa_via_compiled_flex(
    query: NestedTensor, key: NestedTensor, value: NestedTensor, scale: float | None, is_causal: bool
) -> NestedTensor:
    r"""Keep symbolic scale and mask buffers in the current native Flex graph."""
    from torch._higher_order_ops.flex_attention import flex_attention as flex_attention_hop

    q_view = _as_flex_packed_dense(query)
    k_view = _as_flex_packed_dense(key)
    v_view = _as_flex_packed_dense(value)
    module = _torch_flex_attention_module
    module._validate_sdpa_input(q_view, k_view, v_view)
    module._validate_embed_dim(q_view, k_view, v_view)
    module._validate_device(q_view, k_view, v_view)
    q_view, k_view, v_view = module._enforce_mem_layouts(q_view, k_view, v_view)
    if q_view.size(1) != k_view.size(1):
        raise ValueError("Flex SDPA query and key must have the same number of heads")
    block_mask = create_flex_block_mask(_flex_causal if is_causal else _flex_allow_all, query, key)
    buffers: tuple[Tensor, ...] = (
        query.packed_batch_indices(device=query.device),
        key.packed_batch_indices(device=key.device),
    )
    mask: Callable = _same_sequence_flex_mask
    if is_causal:
        buffers += (query.packed_local_indices(device=query.device), key.packed_local_indices(device=key.device))
        mask = _causal_sequence_flex_mask
    # Native functionalization unwraps explicit buffers before tracing the mask.
    # Capturing them in a Python closure would retain another trace's wrappers.
    block_metadata = block_mask.as_tuple()[:-1] + (mask,)
    if scale is None:
        scale = 1.0 / math.sqrt(q_view.size(-1))
    options = module._apply_kernel_options(q_view, k_view, v_view, False, None)
    output, _, _ = flex_attention_hop(
        q_view, k_view, v_view, module._identity, block_metadata, scale, options, (), buffers
    )
    return _restore_flex_dense_tensor(output, query)


if _flex_attention_available:

    @NestedTensorFuncRegistry.implement(_torch_flex_attention)
    def flex_attention(
        query: NestedTensor,
        key: NestedTensor | Tensor,
        value: NestedTensor | Tensor,
        score_mod: Callable | None = None,
        block_mask=None,
        scale: float | None = None,
        enable_gqa: bool = False,
        return_lse: bool = False,
        kernel_options: FlexKernelOptions | None = None,
        *,
        return_aux=None,
        is_causal: bool = False,
    ):
        r"""Run FlexAttention on DanLing ragged attention tensors via zero-copy jagged views."""
        from .nested_tensor import NestedTensor

        if is_causal and block_mask is not None:
            raise ValueError(
                "FlexAttention cannot combine is_causal with an explicit block_mask. "
                "Fold the causal condition into the block_mask's mask_mod instead."
            )

        if not isinstance(query, NestedTensor):
            raise TypeError("query must be a NestedTensor")
        if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
            raise ValueError(
                "FlexAttention does not support mixed NestedTensor / non-NestedTensor inputs for DanLing. "
                "Pass NestedTensor query, key, and value together."
            )
        if _batch_size(query) != _batch_size(key) or _batch_size(query) != _batch_size(value):
            raise ValueError(
                "NestedTensor batch length mismatch between attention inputs: "
                f"query={_batch_size(query)}, key={_batch_size(key)}, value={_batch_size(value)}"
            )
        if query.batch_first != key.batch_first or query.batch_first != value.batch_first:
            raise ValueError(
                "NestedTensor batch_first mismatch between attention inputs. "
                "Use the same batch_first setting for query, key, and value."
            )
        if _batch_size(query) == 0:
            empty = NestedTensor([], **query._meta(include_dtype=True))
            if return_lse:
                return empty, NestedTensor([], **query._meta(include_dtype=True))
            if return_aux is not None:
                return empty, _FlexAuxOutput(lse=None, max_scores=None)
            return empty

        if (
            not torch.compiler.is_compiling()
            and block_mask is None
            and not return_lse
            and return_aux is None
            and not enable_gqa
            and _is_native_attention_layout(query)
            and _is_native_attention_layout(key)
            and _is_native_attention_layout(value)
        ):
            return _flex_eager_ragged(query, key, value, score_mod, scale, is_causal)

        q_view = _as_flex_packed_dense(query)
        k_view = _as_flex_packed_dense(key)
        v_view = _as_flex_packed_dense(value)
        # Nested FlexAttention does not implicitly isolate batch items inside the
        # packed ragged sequence. Build the same-sequence block mask by default
        # so DanLing semantics match per-element dense attention.
        if block_mask is None:
            default_mask_mod = _flex_causal if is_causal else _flex_allow_all
            block_mask = create_flex_block_mask(default_mask_mod, query, key)
        wrapped_score_mod = _flex_wrap_score_mod(score_mod, query, key) if score_mod is not None else None

        output = _torch_flex_attention(
            q_view,
            k_view,
            v_view,
            score_mod=wrapped_score_mod,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=enable_gqa,
            return_lse=return_lse,
            kernel_options=kernel_options,
            return_aux=return_aux,
        )
        return _restore_flex_output(output, query)

    _danling_flex_attention = flex_attention

    def _public_flex_attention(
        query,
        key,
        value,
        score_mod=None,
        block_mask=None,
        scale=None,
        enable_gqa: bool = False,
        return_lse: bool = False,
        kernel_options=None,
        *,
        return_aux=None,
    ):
        from .nested_tensor import NestedTensor

        if isinstance(query, NestedTensor) or isinstance(key, NestedTensor) or isinstance(value, NestedTensor):
            return _danling_flex_attention(
                query,
                key,
                value,
                score_mod=score_mod,
                block_mask=block_mask,
                scale=scale,
                enable_gqa=enable_gqa,
                return_lse=return_lse,
                kernel_options=kernel_options,
                return_aux=return_aux,
            )
        return _torch_flex_attention(
            query,
            key,
            value,
            score_mod=score_mod,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=enable_gqa,
            return_lse=return_lse,
            kernel_options=kernel_options,
            return_aux=return_aux,
        )

    _public_flex_attention.__name__ = _torch_flex_attention.__name__
    _public_flex_attention.__qualname__ = _torch_flex_attention.__qualname__
    _public_flex_attention.__doc__ = _torch_flex_attention.__doc__
    _torch_flex_attention_module.flex_attention = _public_flex_attention


@NestedTensorFuncRegistry.implement(
    F.multi_head_attention_forward,
    compile_safe=True,
    compile_guard=_mha_compile_safe_inputs,
)
def multi_head_attention_forward(
    query: NestedTensor | Tensor,
    key: NestedTensor | Tensor,
    value: NestedTensor | Tensor,
    embed_dim_to_check: int,
    num_heads: int,
    in_proj_weight: Tensor | None,
    in_proj_bias: Tensor | None,
    bias_k: Tensor | None,
    bias_v: Tensor | None,
    add_zero_attn: bool,
    dropout_p: float,
    out_proj_weight: Tensor,
    out_proj_bias: Tensor,
    training: bool = True,
    key_padding_mask: Tensor | None = None,
    need_weights: bool = True,
    attn_mask: Tensor | None = None,
    use_separate_proj_weight: bool = False,
    q_proj_weight: Tensor | None = None,
    k_proj_weight: Tensor | None = None,
    v_proj_weight: Tensor | None = None,
    static_k: Tensor | None = None,
    static_v: Tensor | None = None,
    average_attn_weights: bool = True,
    is_causal: bool = False,
):
    r"""
    Forward method for MultiHeadAttention.
    See also [torch.nn.functional.multi_head_attention_forward][].

    Args:
        query: The query NestedTensor or a rank-three dense batch.
        key: The key NestedTensor or Tensor.
        value: The value NestedTensor or Tensor.
        embed_dim_to_check: Total dimension of the model.
        num_heads: Number of parallel attention heads.
        in_proj_weight: Input projection weight.
        in_proj_bias: Input projection bias.
        bias_k: Bias of the key projection.
        bias_v: Bias of the value projection.
        add_zero_attn: Whether to add a batch of zeros to key and value.
        dropout_p: Dropout probability.
        out_proj_weight: Output projection weight.
        out_proj_bias: Output projection bias.
        training: Whether in training mode.
        key_padding_mask: Mask for padded key positions.
        need_weights: Whether to return attention weights.
        attn_mask: Attention mask tensor.
        use_separate_proj_weight: Whether to use separate projection weights for q, k, v.
        q_proj_weight: Query projection weight when using separate weights.
        k_proj_weight: Key projection weight when using separate weights.
        v_proj_weight: Value projection weight when using separate weights.
        static_k: Static key tensor.
        static_v: Static value tensor.
        average_attn_weights: Whether to average attention weights over heads.
        is_causal: Whether to apply causal masking.

    Returns:
        tuple[NestedTensor | Tensor, Tensor | None]: The attention output and attention weights.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> q1 = torch.randn(2, 4)
        >>> q2 = torch.randn(3, 4)
        >>> query = NestedTensor(q1, q2)
        >>> embed_dim = 4
        >>> num_heads = 2
        >>> in_w = torch.randn(3 * embed_dim, embed_dim)
        >>> in_b = torch.randn(3 * embed_dim)
        >>> out_w = torch.randn(embed_dim, embed_dim)
        >>> out_b = torch.randn(embed_dim)
        >>> out, attn = F.multi_head_attention_forward(
        ...     query, query, query, embed_dim, num_heads, in_w, in_b, None, None, False, 0.0, out_w, out_b,
        ...     training=False, need_weights=True,
        ... )
        >>> q_t = query.tensor.transpose(0, 1)
        >>> key_padding_mask = ~query.mask
        >>> ref_out, ref_attn = F.multi_head_attention_forward(
        ...     q_t, q_t, q_t, embed_dim, num_heads, in_w, in_b, None, None, False, 0.0, out_w, out_b,
        ...     training=False, need_weights=True, key_padding_mask=key_padding_mask,
        ... )
        >>> ref_out = ref_out.transpose(0, 1)
        >>> torch.allclose(out, ref_out)
        True
    """
    from .nested_tensor import NestedTensor

    dense_query = not isinstance(query, NestedTensor)
    if dense_query:
        if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
            raise TypeError("dense query requires NestedTensor key and value")
        if query.dim() != 3:
            raise ValueError("dense query must be a rank-three batched tensor")
        batch_first = key.batch_first
        batch_query = query if batch_first else query.transpose(0, 1)
        batch, length, width = batch_query.shape
        if batch == 0:
            raise NotImplementedError("dense-query attention with an empty batch is not supported")
        if batch != _batch_size(key):
            raise ValueError("query and key batch lengths must match")
        offsets = torch.arange(batch + 1, dtype=torch.long) * length
        sizes = torch.stack(
            (torch.full((batch,), length, dtype=torch.long), torch.full((batch,), width, dtype=torch.long)), dim=1
        )
        query = NestedTensor.from_packed(
            batch_query.reshape(-1, width),
            offsets,
            sizes,
            ragged_dims=(0,),
            batch_first=batch_first,
            outer_size=query.shape,
            validate=False,
            materialize_python_metadata=False,
            mark_dynamic=False,
        )

    cls = type(query)

    def finish(output, weights):
        if dense_query:
            output = output.values().reshape(batch, length, out_proj_weight.shape[0])
            if not batch_first:
                output = output.transpose(0, 1)
        return output, weights

    if isinstance(key, NestedTensor):
        if _batch_size(query) != _batch_size(key):
            raise ValueError(
                "NestedTensor batch length mismatch between query and key: "
                f"query={_batch_size(query)}, key={_batch_size(key)}"
            )
        if query.batch_first != key.batch_first:
            raise ValueError(
                "NestedTensor batch_first mismatch between query and key: "
                f"query.batch_first={query.batch_first}, key.batch_first={key.batch_first}. "
                "Use the same batch_first setting for query, key, and value."
            )
    if isinstance(value, NestedTensor):
        if _batch_size(query) != _batch_size(value):
            raise ValueError(
                "NestedTensor batch length mismatch between query and value: "
                f"query={_batch_size(query)}, value={_batch_size(value)}"
            )
        if query.batch_first != value.batch_first:
            raise ValueError(
                "NestedTensor batch_first mismatch between query and value: "
                f"query.batch_first={query.batch_first}, value.batch_first={value.batch_first}. "
                "Use the same batch_first setting for query, key, and value."
            )
    if isinstance(key, NestedTensor) and isinstance(value, NestedTensor) and key is not value:
        type(key)._meta_tensor_equal(
            key._physical_shape[:, 0],
            value._physical_shape[:, 0],
            "MHA key and value sequence lengths must match for every sample",
            runtime_assert=True,
        )
    if _batch_size(query) == 0:
        empty = cls([], **query._meta(include_dtype=True))
        return finish(empty, torch.empty(0, dtype=query.dtype, device=query.device) if need_weights else None)

    if (
        isinstance(key, NestedTensor)
        and isinstance(value, NestedTensor)
        and not need_weights
        and key_padding_mask is None
        and (attn_mask is None or is_causal)
        and bias_k is None
        and bias_v is None
        and not add_zero_attn
        and static_k is None
        and static_v is None
        and query._physical_shape.size(1) == 2
        and key._physical_shape.size(1) == 2
        and value._physical_shape.size(1) == 2
        and query.values().dim() == 2
        and key.values().dim() == 2
        and value.values().dim() == 2
        and all(_sequence_packed_attention_input(tensor) for tensor in (query, key, value))
    ):
        head_dim = embed_dim_to_check // num_heads
        if head_dim * num_heads != embed_dim_to_check:
            raise ValueError(
                f"embed_dim {embed_dim_to_check} must be divisible by num_heads {num_heads} for MultiheadAttention"
            )
        effective_dropout_p = dropout_p if training else 0.0
        query_values = query.values()
        key_values = query_values if key is query else key.values()
        value_values = query_values if value is query else key_values if value is key else value.values()

        if use_separate_proj_weight:
            if q_proj_weight is None or k_proj_weight is None or v_proj_weight is None:
                raise ValueError(
                    "use_separate_proj_weight=True requires q_proj_weight, k_proj_weight, and v_proj_weight"
                )
            if in_proj_bias is None:
                b_q = b_k = b_v = None
            else:
                b_q, b_k, b_v = in_proj_bias.chunk(3)
            q_values, k_values, v_values = _torch_in_projection(
                query_values,
                key_values,
                value_values,
                q_proj_weight,
                k_proj_weight,
                v_proj_weight,
                b_q,
                b_k,
                b_v,
            )
        else:
            if in_proj_weight is None:
                raise ValueError("in_proj_weight is required when use_separate_proj_weight=False")
            q_values, k_values, v_values = _torch_in_projection_packed(
                query_values,
                key_values,
                value_values,
                in_proj_weight,
                in_proj_bias,
            )

        q_heads = q_values.unflatten(-1, (num_heads, head_dim)).contiguous()
        k_heads = k_values.unflatten(-1, (num_heads, head_dim)).contiguous()
        v_heads = v_values.unflatten(-1, (num_heads, head_dim)).contiguous()

        # Projection and head views are private to this composite operator.
        # Keep their native dense autograd edges until the final NT output.
        if (
            q_heads.device.type == "cuda"
            and q_heads.dtype in _LOW_PRECISION_CUDA_DTYPES
            and torch.backends.cuda.flash_sdp_enabled()
            and 0 < head_dim <= 256
            and num_heads > 0
            and _sdpa_causal_alignment_is_safe(query, key, is_causal)
        ):
            if is_causal and query._offsets is not key._offsets:
                type(query)._meta_tensor_equal(
                    query._offsets,
                    key._offsets,
                    "Compiled causal SDPA requires matching query and key partitions",
                    runtime_assert=True,
                )
            q_cumulative = query.ragged_level_offsets(0, device=q_heads.device, dtype=torch.int32)
            k_cumulative = (
                q_cumulative
                if query._same_row_splits(key)
                else key.ragged_level_offsets(0, device=k_heads.device, dtype=torch.int32)
            )
            sequence_axis = 1 if query.batch_first else 0
            attention = _sdpa_flash_values(
                q_heads,
                k_heads,
                v_heads,
                q_cumulative,
                k_cumulative,
                query._logical_shape[sequence_axis],
                key._logical_shape[sequence_axis],
                dropout_p=effective_dropout_p,
                is_causal=is_causal,
                scale=None,
            )
            out_values = F.linear(
                attention.reshape(attention.shape[0], embed_dim_to_check), out_proj_weight, out_proj_bias
            )
            return finish(query._packed_like_unchecked(out_values), None)

        q_attn = _project_attention_values(query, q_heads, num_heads, head_dim)
        if key is query:
            k_attn = q_attn._packed_like_unchecked(k_heads)
        else:
            k_attn = _project_attention_values(key, k_heads, num_heads, head_dim)
        if value is query:
            v_attn = q_attn._packed_like_unchecked(v_heads)
        elif value is key:
            v_attn = k_attn._packed_like_unchecked(v_heads)
        else:
            v_attn = _project_attention_values(value, v_heads, num_heads, head_dim)

        attn_output: NestedTensor = scaled_dot_product_attention(
            q_attn,
            k_attn,
            v_attn,
            attn_mask=None,
            dropout_p=effective_dropout_p,
            is_causal=is_causal,
        )
        out_values = F.linear(
            attn_output.values().reshape(attn_output.values().size(0), embed_dim_to_check),
            out_proj_weight,
            out_proj_bias,
        )
        return finish(query._packed_like_unchecked(out_values), None)

    if _is_compiling():
        _compile_unsupported(
            "torch.nn.functional.multi_head_attention_forward",
            "only the packed self-attention fast path is compile-safe",
        )

    q_padded, k_padded, v_padded = _attention_inputs(query, key, value, batch_first=False)

    # Padded queries are discarded only after softmax. Clear their masks first
    # so a fully masked padding row cannot poison the projection gradients.
    query_padding = None
    if not dense_query and (query._physical_shape[:, 0] < q_padded.size(0)).any():
        query_padding = ~_nested_sequence_valid_mask(query)
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.masked_fill(query_padding.all(1, keepdim=True), 0)

    key_padding = query_padding if key is query else None
    if isinstance(key, NestedTensor) and key is not query and (key._physical_shape[:, 0] < k_padded.size(0)).any():
        key_padding = ~_nested_sequence_valid_mask(key)
    if attn_mask is not None and (query_padding is not None or key_padding is not None):
        batch = _batch_size(query)
        if attn_mask.ndim == 2:
            attn_mask = attn_mask.expand(batch, num_heads, -1, -1)
        else:
            attn_mask = attn_mask.unflatten(0, (batch, num_heads))
        attn_mask = attn_mask.clone(memory_format=torch.contiguous_format)
        if query_padding is not None:
            attn_mask.masked_fill_(query_padding[:, None, :, None], 0)
        if key_padding is not None and attn_mask.is_floating_point():
            attn_mask.masked_fill_(key_padding[:, None, None, :], 0)
        attn_mask = attn_mask.flatten(0, 1)

    # Structural padding cannot become visible through an explicit user mask.
    # PyTorch convention: True=ignore; floating masks use additive -inf.
    active = None
    if isinstance(key, NestedTensor):
        # Retain a neutral padding mask for equal lengths too. Otherwise MHA
        # can drop an explicit causal mask before appending bias or zero keys.
        structural_mask = ~_nested_sequence_valid_mask(key) if key_padding is None else key_padding
        if key_padding_mask is None and attn_mask is not None and attn_mask.is_floating_point():
            key_padding_mask = torch.zeros_like(structural_mask, dtype=attn_mask.dtype)
            key_padding_mask.masked_fill_(structural_mask, -torch.inf)
        elif key_padding_mask is None:
            key_padding_mask = structural_mask
        elif key_padding_mask.dtype == torch.bool:
            key_padding_mask = key_padding_mask | structural_mask
        else:
            key_padding_mask = key_padding_mask.masked_fill(structural_mask, float("-inf"))

        # With explicit weights an empty key sequence would turn padded softmax
        # rows into NaNs, including in the shared projection gradients.
        if need_weights and k_padded.size(0) and bias_k is None and not add_zero_attn:
            nonempty = key._physical_shape[:, 0].nonzero().flatten()
            if nonempty.numel() < _batch_size(key):
                active = nonempty.to(query.device)
                q_padded = q_padded.index_select(1, active)
                k_padded = k_padded.index_select(1, active)
                v_padded = v_padded.index_select(1, active)
                key_padding_mask = key_padding_mask.index_select(0, active)

                def select_heads(tensor):
                    return tensor.unflatten(0, (_batch_size(key), num_heads)).index_select(0, active).flatten(0, 1)

                if attn_mask is not None and attn_mask.ndim == 3:
                    attn_mask = select_heads(attn_mask)
                if static_k is not None:
                    static_k = select_heads(static_k)
                if static_v is not None:
                    static_v = select_heads(static_v)

    # Single batched MHA call (replaces per-sample Python loop)
    output, weights = F.multi_head_attention_forward(
        q_padded,
        k_padded,
        v_padded,
        embed_dim_to_check,
        num_heads,
        in_proj_weight,
        in_proj_bias,
        bias_k,
        bias_v,
        add_zero_attn,
        dropout_p,
        out_proj_weight,
        out_proj_bias,
        training=training,
        key_padding_mask=key_padding_mask,
        need_weights=need_weights,
        attn_mask=attn_mask,
        use_separate_proj_weight=use_separate_proj_weight,
        q_proj_weight=q_proj_weight,
        k_proj_weight=k_proj_weight,
        v_proj_weight=v_proj_weight,
        static_k=static_k,
        static_v=static_v,
        average_attn_weights=average_attn_weights,
        is_causal=is_causal,
    )

    if active is not None:
        # Native attention over zero keys gives zero context before projection.
        empty = output.new_zeros(()) if out_proj_bias is None else out_proj_bias.to(output)
        output = empty.expand(output.size(0), _batch_size(query), output.size(2)).index_copy(1, active, output)
        weights = weights.new_zeros((_batch_size(query), *weights.shape[1:])).index_copy(0, active, weights)

    if need_weights and query_padding is not None:
        if not average_attn_weights:
            query_padding = query_padding.unsqueeze(1)
        weights = weights.masked_fill(query_padding.unsqueeze(-1), 0)

    # Transpose back to match query's batch_first convention
    if query.batch_first:
        output = output.transpose(0, 1)  # (T, B, E) → (B, T, E)

    # Reconstruct NestedTensor (strips padding via query's structure)
    return finish(_nested_from_padded_tensor(query, output), weights)


@NestedTensorFuncRegistry.implement(
    F.scaled_dot_product_attention,
    compile_safe=True,
    compile_guard=_sdpa_compile_safe_inputs,
)
def scaled_dot_product_attention(
    query: NestedTensor,
    key: NestedTensor | Tensor,
    value: NestedTensor | Tensor,
    attn_mask: NestedTensor | Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> NestedTensor:
    r"""
    Compute scaled dot-product attention for variable-length batches.
    See also [torch.nn.functional.scaled_dot_product_attention][].

    Args:
        query: The query NestedTensor.
        key: The key NestedTensor or Tensor.
        value: The value NestedTensor or Tensor.
        attn_mask: Optional attention mask.
        dropout_p: Dropout probability.
        is_causal: Whether to apply causal masking.
        scale: Optional scaling factor for attention scores.
        enable_gqa: Whether to enable grouped query attention.

    Returns:
        NestedTensor: The attention output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> q = NestedTensor(torch.randn(2, 3, 4), torch.randn(2, 2, 4))
        >>> out = F.scaled_dot_product_attention(q, q, q, dropout_p=0.0)
        >>> ref = NestedTensor(
        ...     F.scaled_dot_product_attention(q[0], q[0], q[0], dropout_p=0.0),
        ...     F.scaled_dot_product_attention(q[1], q[1], q[1], dropout_p=0.0),
        ... )
        >>> torch.allclose(out, ref, atol=1e-6, rtol=1e-6)
        True
    """
    from .nested_tensor import NestedTensor

    if not isinstance(query, NestedTensor):
        raise TypeError("query must be a NestedTensor")
    if not isinstance(key, NestedTensor) and key.shape == query.shape:
        key = query.nested_like(key, strict=False)
    if not isinstance(value, NestedTensor) and value.shape == query.shape:
        value = query.nested_like(value, strict=False)

    if isinstance(key, NestedTensor) and _batch_size(query) != _batch_size(key):
        raise ValueError(
            "NestedTensor batch length mismatch between query and key: "
            f"query={_batch_size(query)}, key={_batch_size(key)}"
        )
    if isinstance(key, NestedTensor) and query.batch_first != key.batch_first:
        raise ValueError(
            "NestedTensor batch_first mismatch between query and key: "
            f"query.batch_first={query.batch_first}, key.batch_first={key.batch_first}. "
            "Use the same batch_first setting for query, key, and value."
        )
    if isinstance(value, NestedTensor) and _batch_size(query) != _batch_size(value):
        raise ValueError(
            "NestedTensor batch length mismatch between query and value: "
            f"query={_batch_size(query)}, value={_batch_size(value)}"
        )
    if isinstance(value, NestedTensor) and query.batch_first != value.batch_first:
        raise ValueError(
            "NestedTensor batch_first mismatch between query and value: "
            f"query.batch_first={query.batch_first}, value.batch_first={value.batch_first}. "
            "Use the same batch_first setting for query, key, and value."
        )

    # A sequence-first dense [S, B, D] operand carries its length on axis zero.
    def dense_length(source):
        if not query.batch_first and source.ndim == query.ndim == 3:
            return source.size(0)
        return source.size(-2)

    if isinstance(key, NestedTensor) and isinstance(value, NestedTensor):
        if key._physical_shape.size(1) != value._physical_shape.size(1):
            raise ValueError("SDPA key and value ranks must match")
        type(key)._meta_tensor_equal(
            key._physical_shape[:, -2],
            value._physical_shape[:, -2],
            "SDPA key and value sequence lengths must match for every sample",
            runtime_assert=True,
        )
    elif isinstance(key, NestedTensor):
        torch._assert_async(
            (key._physical_shape[:, -2] == dense_length(value)).all(),
            "SDPA key and value sequence lengths must match for every sample",
        )
    elif isinstance(value, NestedTensor):
        torch._assert_async(
            (value._physical_shape[:, -2] == dense_length(key)).all(),
            "SDPA key and value sequence lengths must match for every sample",
        )
    elif dense_length(key) != dense_length(value):
        raise ValueError("SDPA key and value sequence lengths must match")
    if isinstance(attn_mask, NestedTensor) and _batch_size(query) != _batch_size(attn_mask):
        raise ValueError(
            "NestedTensor batch length mismatch between query and attn_mask: "
            f"query={_batch_size(query)}, attn_mask={_batch_size(attn_mask)}"
        )
    if isinstance(attn_mask, NestedTensor) and query.batch_first != attn_mask.batch_first:
        raise ValueError(
            "NestedTensor batch_first mismatch between query and attn_mask: "
            f"query.batch_first={query.batch_first}, attn_mask.batch_first={attn_mask.batch_first}. "
            "Use the same batch_first setting for query, key, value, and attn_mask."
        )
    if _batch_size(query) == 0:
        return NestedTensor([], **query._meta(include_dtype=True))

    if (
        isinstance(key, NestedTensor)
        and isinstance(value, NestedTensor)
        and _is_native_attention_layout(query)
        and _is_native_attention_layout(key)
        and _is_native_attention_layout(value)
        and attn_mask is None
        and query.device.type == "cuda"
        and not statically_known_true(math.prod(query.values().shape[1:]) == 0)
        and not statically_known_true(math.prod(key.values().shape[1:]) == 0)
    ):
        if (
            query.dtype in _LOW_PRECISION_CUDA_DTYPES
            and torch.backends.cuda.flash_sdp_enabled()
            and max(query._logical_shape[-1], value._logical_shape[-1]) <= 256
            and _sdpa_causal_alignment_is_safe(query, key, is_causal)
        ):
            if enable_gqa:
                # The validated layout places the static head count first
                # among the logical element axes in either batch order.
                q_heads = query._max_physical_dims()[0]
                k_heads = key._max_physical_dims()[0]
                v_heads = value._max_physical_dims()[0]
                torch._check(k_heads > 0, lambda: "GQA requires a positive number of key/value heads")
                torch._check(k_heads == v_heads, lambda: "GQA key and value head counts must match")
                torch._check(q_heads % k_heads == 0, lambda: "GQA query heads must be divisible by key/value heads")
            if (
                is_causal
                and query._offsets is not key._offsets
                and not type(query)._meta_tensor_equal(
                    query._offsets,
                    key._offsets,
                    "Compiled causal SDPA requires matching query and key partitions",
                    runtime_assert=True,
                )
            ):
                raise ValueError("Causal SDPA requires matching query and key partitions for native Flash")
            return _sdpa_via_native_flash(
                query,
                key,
                value,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
            )
        if (
            not enable_gqa
            and dropout_p == 0.0
            and _flex_attention_available
            and not statically_known_true(query.values().numel() == 0)
            and not statically_known_true(key.values().numel() == 0)
        ):
            if _is_compiling():
                return _sdpa_via_compiled_flex(query, key, value, scale, is_causal)
            return flex_attention(query, key, value, scale=scale, enable_gqa=enable_gqa, is_causal=is_causal)

    if _is_compiling():
        _compile_unsupported(
            "torch.nn.functional.scaled_dot_product_attention",
            "only the native/flex packed attention paths are compile-safe",
        )

    if (
        not enable_gqa
        and query.ndim == 4
        and all(not isinstance(x, NestedTensor) or x.ndim == 4 for x in (key, value))
        and any(isinstance(x, NestedTensor) and 0 in x._ragged_dims for x in (query, key, value))
    ):
        query, key, value = _broadcast_sdpa_heads(query, key, value)
    q_padded, k_padded, v_padded = _attention_inputs(query, key, value, batch_first=True)
    if (
        not query.batch_first
        and isinstance(attn_mask, Tensor)
        and not isinstance(attn_mask, NestedTensor)
        and attn_mask.dim() == query.dim()
    ):
        attn_mask = attn_mask.transpose(0, 1)
    combined_mask, is_causal = _build_sdpa_mask(
        query, key, attn_mask, is_causal, q_padded, k_padded, enable_gqa=enable_gqa
    )
    if (
        combined_mask is not None
        and isinstance(combined_mask, Tensor)
        and combined_mask.dtype == torch.bool
        and q_padded.is_cuda
        and q_padded.dtype in _LOW_PRECISION_CUDA_DTYPES
    ):
        combined_mask = torch.where(
            combined_mask,
            torch.zeros((), device=combined_mask.device, dtype=q_padded.dtype),
            torch.full((), float("-inf"), device=combined_mask.device, dtype=q_padded.dtype),
        )

    out_padded = F.scaled_dot_product_attention(
        q_padded,
        k_padded,
        v_padded,
        attn_mask=combined_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    if not query.batch_first and out_padded.dim() >= 2:
        out_padded = out_padded.transpose(0, 1)

    return _nested_from_padded_tensor(query, out_padded)


# Criterions


@NestedTensorFuncRegistry.implement(F.ctc_loss)
def ctc_loss(
    input: NestedTensor,
    target: NestedTensor | Tensor,
    input_lengths: Tensor,
    target_lengths: Tensor,
    blank: int = 0,
    reduction: str = "mean",
    zero_infinity: bool = False,
) -> Tensor:
    r"""
    Compute the Connectionist Temporal Classification loss.
    See also [torch.nn.functional.ctc_loss][].

    Args:
        input: The input NestedTensor of log probabilities.
        target: The target tensor or NestedTensor.
        input_lengths: Lengths of the inputs.
        target_lengths: Lengths of the targets.
        blank: Blank label index.
        reduction: Specifies the reduction: 'none', 'mean', or 'sum'.
        zero_infinity: If True, zero infinite losses and associated gradients.

    Returns:
        Tensor: The computed loss.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> input = NestedTensor(torch.tensor([[-1.0, -2.0]]), torch.tensor([[-2.0, -1.0]]))
        >>> target = NestedTensor(torch.tensor([0]), torch.tensor([1]))
        >>> input_lengths = torch.tensor([1, 1])
        >>> target_lengths = torch.tensor([1, 1])
        >>> out = F.ctc_loss(input, target, input_lengths, target_lengths)
        >>> logits = input.tensor.transpose(0, 1)
        >>> ref = F.ctc_loss(logits, target.values(), input_lengths, target_lengths)
        >>> torch.allclose(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor):
        logits = input.tensor
        if input.batch_first:
            logits = logits.transpose(0, 1)
    else:
        logits = input
    targets = target.values() if isinstance(target, NestedTensor) else target
    return F.ctc_loss(
        logits,
        targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=blank,
        reduction=reduction,
        zero_infinity=zero_infinity,
    )


# Table-driven registrations — loss functions
# All loss functions concat NestedTensor positional args, then call the original function.

NN_LOSS_OPS_2 = [
    F.binary_cross_entropy,
    F.binary_cross_entropy_with_logits,
    F.gaussian_nll_loss,
    F.hinge_embedding_loss,
    F.huber_loss,
    F.kl_div,
    F.l1_loss,
    F.mse_loss,
    F.multi_margin_loss,
    F.multilabel_margin_loss,
    F.multilabel_soft_margin_loss,
    F.poisson_nll_loss,
    F.smooth_l1_loss,
    F.soft_margin_loss,
]
NN_LOSS_OPS_3 = [
    F.cosine_embedding_loss,
    F.margin_ranking_loss,
    F.triplet_margin_loss,
    F.triplet_margin_with_distance_loss,
]


@NestedTensorFuncRegistry.implement(F.cross_entropy, compile_safe=True)
def cross_entropy(
    input: NestedTensor | Tensor,
    target: NestedTensor | Tensor,
    weight=None,
    size_average=None,
    ignore_index: int = -100,
    reduce=None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
):
    r"""
    Cross entropy with classes on the first axis of each sample, or dim 0 for a 1-D input.

    Nested scores in either ``[B, C, ...]`` or ``[C, B, ...]`` layout use ``[B, ...]`` class indices.
    Dense scores keep the PyTorch ``[B, C, ...]`` layout regardless of the nested target's batch axis.
    Remaining ragged axes are packed into positions and scored by the ordinary PyTorch kernel,
    without padding or iterating through elements. Both class indices and class probabilities
    support weighting, label smoothing and the dense operator's
    reduction semantics. ``reduction='none'`` retains every target position's native topology.

    For sequence logits ``[B, L, C]``, move the classes to dim 1 before calling this function:
    ``F.cross_entropy(logits.movedim(-1, 1), targets)``. The class-last convention formerly used
    only by NestedTensor is deliberately not retained.
    """
    return _classification_loss(
        F.cross_entropy, input, target, weight, size_average, ignore_index, reduce, reduction, label_smoothing
    )


@NestedTensorFuncRegistry.implement(F.nll_loss, compile_safe=True)
def nll_loss(
    input: NestedTensor | Tensor,
    target: NestedTensor | Tensor,
    weight=None,
    size_average=None,
    ignore_index: int = -100,
    reduce=None,
    reduction: str = "mean",
):
    r"""Score log probabilities with classes first in each sample.

    As for cross entropy, move trailing classes to the first sample axis
    before scoring. Unreduced losses keep the remaining sample positions.
    """
    return _classification_loss(F.nll_loss, input, target, weight, size_average, ignore_index, reduce, reduction)


def _loss_positions(reference: NestedTensor, dim: int, values: Tensor) -> NestedTensor:
    r"""Drop the feature axis from a packed loss operand with features on values axis one."""
    from .aten_functions import _packed_without_dim

    # Empty vocabularies still have a defined loss for ignored indices.
    positions = values.select(1, 0) if values.size(1) else values.sum(1)
    return _packed_without_dim(reference, dim, positions)


@torch.compiler.allow_in_graph
def _classification_inputs(
    input: NestedTensor | Tensor, target: NestedTensor | Tensor, *, probabilities: bool
) -> tuple[Tensor, Tensor, NestedTensor | None]:
    r"""Align the valid observations for both loss evaluation and normalization.

    Dense pairs and unbatched vectors need no reconstruction. For packed scores
    the class axis is one. The reference describes positions for index labels
    and includes the class axis for probability labels.
    """
    from .nested_tensor import NestedTensor

    if input.dim() == 1:
        scores = input.values() if isinstance(input, NestedTensor) else input
        labels = target.values() if isinstance(target, NestedTensor) else target
        return scores, labels, None

    if isinstance(input, NestedTensor):
        reference = input
        scores = input.values()
    elif isinstance(target, NestedTensor):
        # Dense scores always follow PyTorch's [B, C, ...] convention, even
        # when the nested labels place their batch on the second axis.
        if _get_batch_dim(target) != 0:
            target = target.transpose(0, 1)
        reference = target
        if probabilities:
            scores = _aligned_values(reference, input)
        else:
            if target.shape != input.shape[:1] + input.shape[2:]:
                raise ValueError("Loss input and target shapes must match")
            scores = _packed_dense_values(target, input.movedim(1, -1)).movedim(-1, 1)
    else:
        return input, target, None

    if isinstance(input, NestedTensor) or probabilities:
        values_dim = _physical_to_values_dim(reference, 0)
        if values_dim is None:
            raise ValueError(
                "Classification loss requires a static class axis at dim 1; use movedim(-1, 1) for class-last scores"
            )
        scores = scores.movedim(values_dim, 1)
        if probabilities:
            labels = _aligned_values(reference, target)
            return scores, labels.movedim(values_dim, 1), reference
        reference = _loss_positions(reference, 0, scores)

    # NLLLoss2d backward requires a contiguous gradient buffer in class-first order.
    if scores.dim() == 4:
        scores = scores.contiguous()
    return scores, _aligned_values(reference, target), reference


def _classification_loss(fn, input, target, weight, *args):
    r"""Run the native loss and restore the logical layout of unreduced positions."""
    from .aten_functions import _packed_without_dim
    from .nested_tensor import NestedTensor

    if isinstance(weight, NestedTensor):
        if weight.dim() != 1:
            raise ValueError("Loss class weights must be one-dimensional")
        weight = weight.values()

    probabilities = fn is F.cross_entropy and target.dim() == input.dim()
    scores, labels, reference = _classification_inputs(input, target, probabilities=probabilities)
    output = fn(scores, labels, weight, *args)
    if reference is None or not output.dim():
        return output
    return _packed_without_dim(reference, 0, output) if probabilities else reference.packed_like(output)


# Linear & Embeddings


@NestedTensorFuncRegistry.implement(F.embedding, compile_safe=True)
def embedding(
    input: NestedTensor,
    weight: Tensor,
    padding_idx: int | None = None,
    max_norm: float | None = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> NestedTensor:
    r"""
    Generate a simple lookup table that looks up embeddings in a fixed dictionary and size.
    See also [torch.nn.functional.embedding][].

    Args:
        input: The input NestedTensor of indices.
        weight: The embedding matrix with number of rows equal to the maximum index + 1.
        padding_idx: If specified, entries at this index do not contribute to the gradient.
        max_norm: If given, renormalize embeddings to have norm at most this value.
        norm_type: The p of the p-norm to compute for max_norm.
        scale_grad_by_freq: If True, scale gradients by inverse frequency of the words.
        sparse: If True, gradient w.r.t. weight will be a sparse tensor.

    Returns:
        NestedTensor: The embedded output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> weight = torch.arange(6.0).reshape(3, 2)
        >>> nt = NestedTensor(torch.tensor([0, 1]), torch.tensor([1, 2, 0]))
        >>> out = F.embedding(nt, weight)
        >>> ref = F.embedding(nt.tensor, weight)
        >>> torch.allclose(out, ref)
        True
    """
    from .aten_functions import _packed_with_shape

    out_values = F.embedding(
        input.values(),
        weight,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
    )
    out_physical_shape, packed_sizes, element_shapes = input._drop_trailing_physical_dims_meta(
        0,
        suffix=(int(weight.shape[1]),),
    )
    return _packed_with_shape(
        input,
        out_values,
        out_physical_shape,
        (*input._logical_shape, int(weight.shape[1])),
        permutation=input._permutation_after_replacing_trailing_dims(0, 1),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


@NestedTensorFuncRegistry.implement(F.embedding_bag, compile_safe=True)
def embedding_bag(
    input: NestedTensor,
    weight: Tensor,
    offsets: Tensor | None = None,
    max_norm: float | None = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    mode: str = "mean",
    sparse: bool = False,
    per_sample_weights: Tensor | None = None,
    include_last_offset: bool = False,
    padding_idx: int | None = None,
) -> NestedTensor:
    r"""
    Compute sums, means or maxes of `bags` of embeddings.
    See also [torch.nn.functional.embedding_bag][].

    Args:
        input: The input NestedTensor of indices.
        weight: The embedding matrix.
        offsets: Offsets into input for each bag. Required for 1D input.
        max_norm: If given, renormalize embeddings to have norm at most this value.
        norm_type: The p of the p-norm to compute for max_norm.
        scale_grad_by_freq: If True, scale gradients by inverse frequency of the words.
        mode: Aggregation mode: 'mean', 'sum', or 'max'.
        sparse: If True, gradient w.r.t. weight will be a sparse tensor.
        per_sample_weights: Per-sample weights for weighted sum mode.
        include_last_offset: If True, treat the last offset as the size of input.
        padding_idx: If specified, entries at this index do not contribute to the gradient.

    Returns:
        NestedTensor: The embedded bag output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> weight = torch.arange(6.0).reshape(3, 2)
        >>> offsets = torch.tensor([0])
        >>> a = torch.tensor([0, 1])
        >>> b = torch.tensor([1, 2, 0])
        >>> nt = NestedTensor(a, b)
        >>> out = F.embedding_bag(nt, weight, offsets=offsets)
        >>> ref = NestedTensor(
        ...     F.embedding_bag(a, weight, offsets=offsets),
        ...     F.embedding_bag(b, weight, offsets=offsets),
        ... )
        >>> torch.allclose(out, ref)
        True
    """
    if (
        _batch_size(input) > 0
        and input.values().dim() == 1
        and input._physical_shape.size(1) == 1
        and per_sample_weights is None
        and not include_last_offset
    ):
        use_packed = offsets is None
        if offsets is not None and offsets.dim() == 1 and offsets.numel() > 0:
            # Tensor assertions remain in the graph instead of specializing data.
            torch._assert_async(offsets[0] == 0, "embedding_bag offsets must start at zero")
            use_packed = True
        if use_packed:
            from .aten_functions import _from_uniform_batched_output

            num_bags = 1 if offsets is None else int(offsets.numel())
            packed_offsets = input._offsets[:-1].to(device=input.values().device)
            if offsets is not None:
                local_offsets = offsets.detach().to(device=input.values().device, dtype=torch.long)
                packed_offsets = (packed_offsets.unsqueeze(1) + local_offsets.unsqueeze(0)).reshape(-1)
            out_values = F.embedding_bag(
                input.values(),
                weight,
                offsets=packed_offsets,
                max_norm=max_norm,
                norm_type=norm_type,
                scale_grad_by_freq=scale_grad_by_freq,
                mode=mode,
                sparse=sparse,
                per_sample_weights=None,
                include_last_offset=False,
                padding_idx=padding_idx,
            )
            # Every sample yields ``num_bags`` rows, so the output is a uniform batch whose row
            # splits no longer follow the input's.
            batched = out_values.reshape(_batch_size(input), num_bags, int(weight.shape[1]))
            return _from_uniform_batched_output(input, batched)
    if _is_compiling():
        _compile_unsupported(
            "torch.nn.functional.embedding_bag",
            "only packed 1-D bag inputs without per-sample weights or include_last_offset are compile-safe",
        )

    return _map_storage_serial(
        input,
        lambda t: F.embedding_bag(
            t,
            weight,
            offsets=(
                offsets if offsets is not None or t.dim() == 2 else torch.tensor([0], device=t.device, dtype=torch.long)
            ),
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            mode=mode,
            sparse=sparse,
            per_sample_weights=per_sample_weights,
            include_last_offset=include_last_offset,
            padding_idx=padding_idx,
        ),
    )


if hasattr(F, "grouped_mm"):

    @NestedTensorFuncRegistry.implement(F.grouped_mm)
    def grouped_mm(
        mat_a: NestedTensor,
        mat_b: Tensor | NestedTensor,
        *,
        offs: Tensor | None = None,
        bias: Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> NestedTensor:
        r"""
        Applies grouped matrix multiplication.
        See also [torch.nn.functional.grouped_mm][].

        Args:
            mat_a: The first input NestedTensor.
            mat_b: The second input Tensor or NestedTensor.
            offs: Optional offsets tensor for grouping.
            bias: Optional bias tensor.
            out_dtype: Optional output dtype.

        Returns:
            NestedTensor: The result of grouped matrix multiplication.

        Note:
            No inline doctest is provided here because ``torch.nn.functional.grouped_mm``
            is backend-sensitive and may require kernel-specific layout constraints that
            are not portable across test environments.
        """
        from .nested_tensor import NestedTensor

        cls = type(mat_a)
        if isinstance(mat_b, NestedTensor):
            if _batch_size(mat_a) != _batch_size(mat_b):
                raise ValueError(
                    "NestedTensor batch length mismatch between mat_a and mat_b: "
                    f"mat_a={_batch_size(mat_a)}, mat_b={_batch_size(mat_b)}"
                )
            if _batch_size(mat_a) == 0:
                return cls([], **mat_a._meta(include_dtype=True))
            outputs = [
                F.grouped_mm(a, b, offs=offs, bias=bias, out_dtype=out_dtype)
                for a, b in zip(mat_a._storage, mat_b._storage)
            ]
        else:
            if _batch_size(mat_a) == 0:
                return cls([], **mat_a._meta(include_dtype=True))
            outputs = [F.grouped_mm(a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype) for a in mat_a._storage]
        return cls(outputs, **mat_a._meta())


@NestedTensorFuncRegistry.implement(F.linear, compile_safe=True)
def linear(input: NestedTensor, weight: Tensor, bias: Tensor | None = None) -> NestedTensor:
    r"""
    Applies a linear transformation to the incoming data: :math:`y = xA^T + b`.
    See also [torch.nn.functional.linear][].

    Args:
        input: The input NestedTensor.
        weight: The weight matrix.
        bias: Optional bias vector.

    Returns:
        NestedTensor: The linearly transformed output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        >>> bias = torch.tensor([0.5, -0.5])
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
        >>> out = F.linear(nt, weight, bias)
        >>> ref = F.linear(nt.tensor, weight, bias)
        >>> torch.allclose(out, ref)
        True
    """
    cls = type(input)
    if _batch_size(input) == 0:
        return cls([], **input._meta(include_dtype=True))
    if input._physical_shape.size(1) == 1 and weight.dim() == 2:
        in_features = int(weight.shape[1])
        if input._element_shapes is not None:
            is_static_vector = all(shape == (in_features,) for shape in input._element_shapes)
        else:
            static_vector = input._physical_shape[:, 0].eq(in_features).all()
            torch._assert_async(
                static_vector,
                "tensor-backed NestedTensor linear requires every vector length to equal in_features",
            )
            is_static_vector = True
        if is_static_vector:
            from .aten_functions import _packed_with_shape

            batch = _batch_size(input)
            new_values = F.linear(input.values().reshape(batch, in_features), weight, bias)
            # The projection consumes the only element axis. Each sample now has one row of fixed features.
            return _packed_with_shape(
                input,
                new_values,
                input._physical_shape.new_full((batch, 1), weight.shape[0]),
                input._logical_shape_from_physical_dims((weight.shape[0],)),
                offsets=torch.arange(batch + 1, dtype=input._offsets.dtype, device=input._offsets.device),
                permutation=(0,),
                force_explicit_ragged_dims=(),
            )
    last_dim = int(input._physical_shape.size(1)) - 1
    if weight.dim() == 2 and last_dim in input._ragged_dims:
        from .aten_functions import _packed_index_positions, _packed_reshape_shapes, _packed_with_shape

        if _is_compiling():
            _compile_unsupported(
                "torch.nn.functional.linear", "a declared ragged feature axis requires concrete layout metadata"
            )
        torch._assert_async(
            torch.all(input._physical_shape[:, last_dim] == weight.shape[1]),
            "linear requires every input feature extent to equal in_features",
        )
        source = input
        shapes = tuple(tuple(shape) for shape in input._original_shapes())
        ragged = tuple(axis for axis in input._ragged_dims if axis != last_dim)
        input = _packed_reshape_shapes(input, shapes, ragged, input.batch_first)
        if last_dim in input._ragged_dims:
            static = tuple(axis for axis in range(last_dim + 1) if axis not in ragged)
            counts = source._physical_shape[:, list(ragged)].prod(1)
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            packed_shape = (int(offsets[-1]), *(shapes[0][axis] for axis in static))
            placeholder = torch.empty((), dtype=torch.long, device=source.device).expand(packed_shape)
            reference = _packed_with_shape(
                source,
                placeholder,
                source._physical_shape,
                source._logical_shape,
                offsets=offsets,
                permutation=(*ragged, *static),
                force_explicit_ragged_dims=ragged,
            )
            positions = _packed_index_positions(source, reference, None, "linear")
            values = source.values().reshape(-1).index_select(0, positions.reshape(-1)).reshape(packed_shape)
            input = reference._packed_like_unchecked(values)
    if input._static_dims:
        from .aten_functions import _packed_new_last_dim, _packed_with_shape

        last_dim = int(input._physical_shape.size(1)) - 1
        values_dim = _physical_to_values_dim(input, last_dim)
        if values_dim is not None:
            packed_values = input.values()
            values = packed_values if values_dim == packed_values.dim() - 1 else packed_values.movedim(values_dim, -1)
            new_values = F.linear(values, weight, bias)
            if values_dim == packed_values.dim() - 1:
                return _packed_new_last_dim(input, new_values, weight.shape[0])
            output_size = int(weight.shape[0])
            shape, packed_sizes, element_shapes = input._shape_meta_from_components(
                replace_dims={last_dim: output_size}
            )
            permutation = (
                *input._ragged_dims,
                *(dim for dim in input._static_dims if dim != last_dim),
                last_dim,
            )
            return _packed_with_shape(
                input,
                new_values,
                shape,
                input._logical_shape_from_components(replace_dims={last_dim: output_size}),
                permutation=permutation,
                packed_sizes=packed_sizes,
                element_shapes=element_shapes,
                preserve_ragged_offsets=True,
            )
    if _is_compiling():
        _compile_unsupported("torch.nn.functional.linear", "only packed rank >= 2 inputs are compile-safe")
    return _apply_per_element(input, F.linear, weight, bias)


def _scaled_mm(mat_a: NestedTensor, mat_b, fn, **kwargs) -> NestedTensor:
    r"""Shared implementation for scaled_mm and scaled_grouped_mm."""
    from .nested_tensor import NestedTensor

    cls = type(mat_a)
    if _batch_size(mat_a) == 0:
        return cls([], **mat_a._meta(include_dtype=True))
    if isinstance(mat_b, NestedTensor):
        if _batch_size(mat_a) != _batch_size(mat_b):
            raise ValueError(
                "NestedTensor batch length mismatch between mat_a and mat_b: "
                f"mat_a={_batch_size(mat_a)}, mat_b={_batch_size(mat_b)}"
            )
        outputs = [fn(a, b, **kwargs) for a, b in zip(mat_a._storage, mat_b._storage)]
    else:
        outputs = [fn(a, mat_b, **kwargs) for a in mat_a._storage]
    return cls(outputs, **mat_a._meta())


if hasattr(F, "scaled_grouped_mm"):
    _torch_scaled_grouped_mm: Callable[..., Tensor] = vars(F)["scaled_grouped_mm"]

    @NestedTensorFuncRegistry.implement(_torch_scaled_grouped_mm)
    def scaled_grouped_mm(
        mat_a: NestedTensor,
        mat_b: Tensor | NestedTensor,
        scale_a,
        scale_recipe_a,
        scale_b,
        scale_recipe_b,
        swizzle_a=None,
        swizzle_b=None,
        bias: Tensor | None = None,
        offs: Tensor | None = None,
        output_dtype: torch.dtype | None = torch.bfloat16,
        contraction_dim=(),
        use_fast_accum: bool = False,
    ) -> NestedTensor:
        r"""
        Applies scaled grouped matrix multiplication.
        See also [torch.nn.functional.scaled_grouped_mm][].

        Args:
            mat_a: The first input NestedTensor.
            mat_b: The second input Tensor or NestedTensor.
            scale_a: Scale factor for mat_a.
            scale_recipe_a: Scale recipe for mat_a.
            scale_b: Scale factor for mat_b.
            scale_recipe_b: Scale recipe for mat_b.
            swizzle_a: Optional swizzle pattern for mat_a.
            swizzle_b: Optional swizzle pattern for mat_b.
            bias: Optional bias tensor.
            offs: Optional offsets tensor for grouping.
            output_dtype: Optional output dtype.
            contraction_dim: Contraction dimensions.
            use_fast_accum: Whether to use fast accumulation.

        Returns:
            NestedTensor: The result of scaled grouped matrix multiplication.

        Note:
            No inline doctest is provided here because
            ``torch.nn.functional.scaled_grouped_mm`` has evolving upstream argument
            requirements and backend-specific execution constraints.
        """
        return _scaled_mm(
            mat_a,
            mat_b,
            _torch_scaled_grouped_mm,
            scale_a=scale_a,
            scale_recipe_a=scale_recipe_a,
            scale_b=scale_b,
            scale_recipe_b=scale_recipe_b,
            swizzle_a=swizzle_a,
            swizzle_b=swizzle_b,
            bias=bias,
            offs=offs,
            output_dtype=output_dtype,
            contraction_dim=contraction_dim,
            use_fast_accum=use_fast_accum,
        )


if hasattr(F, "scaled_mm"):

    @NestedTensorFuncRegistry.implement(F.scaled_mm)
    def scaled_mm(
        mat_a: NestedTensor,
        mat_b: Tensor | NestedTensor,
        scale_a,
        scale_recipe_a,
        scale_b,
        scale_recipe_b,
        swizzle_a=None,
        swizzle_b=None,
        bias: Tensor | None = None,
        output_dtype: torch.dtype | None = torch.bfloat16,
        contraction_dim=(),
        use_fast_accum: bool = False,
    ) -> NestedTensor:
        r"""
        Applies scaled matrix multiplication.
        See also [torch.nn.functional.scaled_mm][].

        Args:
            mat_a: The first input NestedTensor.
            mat_b: The second input Tensor or NestedTensor.
            scale_a: Scale factor for mat_a.
            scale_recipe_a: Scale recipe for mat_a.
            scale_b: Scale factor for mat_b.
            scale_recipe_b: Scale recipe for mat_b.
            swizzle_a: Optional swizzle pattern for mat_a.
            swizzle_b: Optional swizzle pattern for mat_b.
            bias: Optional bias tensor.
            output_dtype: Optional output dtype.
            contraction_dim: Contraction dimensions.
            use_fast_accum: Whether to use fast accumulation.

        Returns:
            NestedTensor: The result of scaled matrix multiplication.

        Note:
            No inline doctest is provided here because ``torch.nn.functional.scaled_mm``
            has evolving upstream argument requirements and backend-specific execution
            constraints.
        """
        return _scaled_mm(
            mat_a,
            mat_b,
            F.scaled_mm,
            scale_a=scale_a,
            scale_recipe_a=scale_recipe_a,
            scale_b=scale_b,
            scale_recipe_b=scale_recipe_b,
            swizzle_a=swizzle_a,
            swizzle_b=swizzle_b,
            bias=bias,
            output_dtype=output_dtype,
            contraction_dim=contraction_dim,
            use_fast_accum=use_fast_accum,
        )


# Normalization


def _batch_norm_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    from .nested_tensor import NestedTensor

    input = args[0] if args else kwargs.get("input")
    if not isinstance(input, NestedTensor) or input._physical_shape.size(1) < 1:
        return False
    training = args[5] if len(args) > 5 else kwargs.get("training", False)
    return 0 in input._static_dims or input._varying_dims == (0,) or not training


def _batch_norm_packed(
    input: NestedTensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None,
    bias: Tensor | None,
    training: bool,
    momentum: float,
    eps: float,
) -> NestedTensor:
    r"""Normalize physical channel zero using only valid packed observations."""
    if input._physical_shape.size(1) < 1:
        raise ValueError("batch_norm requires a channel dimension in every sample")
    values = input.values()
    channel_dim = _physical_to_values_dim(input, 0)
    if channel_dim is not None:
        channels_first = values.movedim(channel_dim, 0).unsqueeze(0).contiguous()
        normalized = F.batch_norm(channels_first, running_mean, running_var, weight, bias, training, momentum, eps)
        return input._packed_like_unchecked(normalized.squeeze(0).movedim(0, channel_dim))
    if not training and input._varying_dims != (0,):
        channels = input._max_physical_dims()[0]
        torch._assert_async(
            torch.all(input._physical_shape[:, 0] == channels),
            "batch_norm requires equal channel counts across samples",
        )
        if channels == 0:
            normalized = F.batch_norm(
                values.reshape(1, 0, 0), running_mean, running_var, weight, bias, False, momentum, eps
            )
            return input._packed_like_unchecked(normalized.reshape_as(values))
        torch._check(values.shape[0] % channels == 0)
        rows = values.shape[0] // channels
        batch, local = input._packed_batch_local_indices(device=values.device)
        coordinates = input._packed_varying_coords(batch, local, device=values.device)
        shapes = input.element_sizes(device=values.device)
        channel = coordinates[input._varying_dims.index(0)]
        spatial = torch.zeros_like(local)
        for dim, coordinate in zip(input._varying_dims, coordinates):
            if dim != 0:
                spatial = spatial * shapes[:, dim].index_select(0, batch) + coordinate
        offsets = input.packed_offsets(device=values.device).div(channels, rounding_mode="floor")
        destination = channel * rows + offsets.index_select(0, batch) + spatial
        planes = values.new_empty(values.shape).index_copy(0, destination, values)
        normalized = F.batch_norm(
            planes.reshape(1, channels, -1), running_mean, running_var, weight, bias, False, momentum, eps
        )
        return input._packed_like_unchecked(normalized.reshape_as(values).index_select(0, destination))
    if input._varying_dims != (0,):
        raise NotImplementedError("batch_norm requires a static channel axis when spatial dimensions are ragged")
    batch = _batch_size(input)
    if batch:
        torch._check(values.shape[0] % batch == 0, lambda: "batch_norm requires equal channel counts across samples")
        channels = values.shape[0] // batch
    else:
        channels = input._max_physical_dims()[0]
    torch._assert_async(
        torch.all(input._physical_shape[:, 0] == channels),
        "batch_norm requires equal channel counts across samples",
    )
    channels_first = values.reshape(batch, channels, *values.shape[1:])
    normalized = F.batch_norm(channels_first, running_mean, running_var, weight, bias, training, momentum, eps)
    return input._packed_like_unchecked(normalized.reshape_as(values))


@NestedTensorFuncRegistry.implement(F.batch_norm, compile_safe=True, compile_guard=_batch_norm_compile_safe)
def batch_norm(
    input: NestedTensor,
    running_mean: Tensor | None = None,
    running_var: Tensor | None = None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> NestedTensor:
    r"""
    Applies Batch Normalization for each channel across a batch of data.
    See also [torch.nn.functional.batch_norm][].

    Args:
        input: The input NestedTensor.
        running_mean: The running mean tensor.
        running_var: The running variance tensor.
        weight: Learnable per-channel affine weight (gamma).
        bias: Learnable per-channel affine bias (beta).
        training: Whether in training mode.
        momentum: Value used for running mean and variance computation.
        eps: Value added to the denominator for numerical stability.

    Returns:
        NestedTensor: The normalized output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.arange(4.0).view(1, 1, 4),
        ...     torch.arange(6.0).view(1, 1, 6),
        ... )
        >>> running_mean = torch.zeros(1)
        >>> running_var = torch.ones(1)
        >>> out = F.batch_norm(nt, running_mean, running_var, training=False)
        >>> ref = F.batch_norm(nt.tensor, running_mean, running_var, training=False)
        >>> torch.allclose(out, ref)
        True
    """
    return _batch_norm_packed(input, running_mean, running_var, weight, bias, training, momentum, eps)


@NestedTensorFuncRegistry.implement(F.group_norm)
def group_norm(
    input: NestedTensor,
    num_groups: int,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> NestedTensor:
    r"""
    Applies Group Normalization for last certain number of dimensions.
    See also [torch.nn.functional.group_norm][].

    Args:
        input: The input NestedTensor.
        num_groups: Number of groups to separate the channels into.
        weight: Learnable per-channel affine weight (gamma).
        bias: Learnable per-channel affine bias (beta).
        eps: Value added to the denominator for numerical stability.

    Returns:
        NestedTensor: The normalized output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.arange(8.0).view(4, 2), torch.arange(12.0).view(6, 2))
        >>> out = F.group_norm(nt, num_groups=2)
        >>> ref = NestedTensor(
        ...     F.group_norm(nt[0].unsqueeze(0), num_groups=2).squeeze(0),
        ...     F.group_norm(nt[1].unsqueeze(0), num_groups=2).squeeze(0),
        ... )
        >>> torch.allclose(out, ref)
        True
    """
    batch = _batch_size(input)
    if batch == 0 and input._permutation:
        dense = input.values().reshape(0, *input._max_physical_dims())
        output = F.group_norm(dense, num_groups, weight, bias, eps)
        return input._packed_like_unchecked(output.reshape_as(input.values()))

    def normalize_sample(t):
        # F.group_norm checks the number of values across the entire batch.
        # Splitting it into samples must not reject a valid singleton group.
        if batch > 1 and t.numel() == num_groups:
            output = torch.group_norm(t.unsqueeze(0), num_groups, weight, bias, eps, torch.backends.cudnn.enabled)
            return output.squeeze(0)
        return F.group_norm(t.unsqueeze(0), num_groups, weight, bias, eps).squeeze(0)

    return _map_storage_serial(input, normalize_sample)


@NestedTensorFuncRegistry.implement(F.instance_norm)
def instance_norm(
    input: NestedTensor,
    running_mean: Tensor | None = None,
    running_var: Tensor | None = None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    use_input_stats: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> NestedTensor:
    r"""
    Applies Instance Normalization independently for each channel in every data sample within a batch.
    See also [torch.nn.functional.instance_norm][].

    Args:
        input: The input NestedTensor.
        running_mean: The running mean tensor.
        running_var: The running variance tensor.
        weight: Learnable per-channel affine weight (gamma).
        bias: Learnable per-channel affine bias (beta).
        use_input_stats: If True, use input statistics; otherwise use running stats.
        momentum: Value used for running mean and variance computation.
        eps: Value added to the denominator for numerical stability.

    Returns:
        NestedTensor: The normalized output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.arange(4.0).view(1, 4), torch.arange(5.0).view(1, 5))
        >>> out = F.instance_norm(nt, use_input_stats=True)
        >>> ref = NestedTensor(
        ...     F.instance_norm(nt[0].unsqueeze(0), use_input_stats=True).squeeze(0),
        ...     F.instance_norm(nt[1].unsqueeze(0), use_input_stats=True).squeeze(0),
        ... )
        >>> torch.allclose(out, ref)
        True
    """
    means: list[Tensor] = []
    variances: list[Tensor] = []

    def sample_state(t, running, updates):
        # Each instance updates a copy of the same initial state. Only
        # instances containing observations contribute to the batch average.
        if not use_input_stats or running is None:
            return running
        if not t.numel():
            return None
        state = running.clone()
        updates.append(state)
        return state

    def normalize_sample(t):
        mean = sample_state(t, running_mean, means)
        var = sample_state(t, running_var, variances)
        return F.instance_norm(t.unsqueeze(0), mean, var, weight, bias, use_input_stats, momentum, eps).squeeze(0)

    if _batch_size(input) == 0 and input._permutation:
        # Native instance_norm supports zero spatial extent but cannot select
        # the first sample of an empty batch. Keep the affine gradient edges.
        empty = input.values().reshape(input._max_physical_dims()[0], 0)
        return input._packed_like_unchecked(normalize_sample(empty).reshape_as(input.values()))

    result = _map_storage_serial(input, normalize_sample)
    # Native instance_norm averages in the affine weight's dtype, or the
    # input dtype without affine weights, before writing back to the buffers.
    dtype = weight.dtype if weight is not None else input.dtype
    with torch.no_grad():
        if running_mean is not None and means:
            running_mean.copy_(torch.stack(means).mean(0, dtype=dtype))
        if running_var is not None and variances:
            running_var.copy_(torch.stack(variances).mean(0, dtype=dtype))
    return result


@NestedTensorFuncRegistry.implement(F.layer_norm, compile_safe=True)
def layer_norm(
    input: NestedTensor,
    normalized_shape: tuple,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> NestedTensor:
    r"""
    Applies Layer Normalization over the last certain number of dimensions.
    See also [torch.nn.functional.layer_norm][].

    Args:
        input: The input NestedTensor.
        normalized_shape: Input shape from an expected input of size.
        weight: Learnable affine weight (gamma).
        bias: Learnable affine bias (beta).
        eps: Value added to the denominator for numerical stability.

    Returns:
        NestedTensor: The normalized output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
        >>> out = F.layer_norm(nt, (2,))
        >>> ref = F.layer_norm(nt.tensor, (2,))
        >>> torch.allclose(out, ref)
        True
    """
    return _run_layer_norm(
        input,
        normalized_shape,
        weight,
        bias,
        eps,
        op_name="torch.nn.functional.layer_norm",
        fallback=lambda t, normalized, w, b, e: F.layer_norm(t, normalized, w, b, e),
    )


@NestedTensorFuncRegistry.implement(F.local_response_norm, compile_safe=True)
def local_response_norm(
    input: NestedTensor, size: int, alpha: float = 1e-4, beta: float = 0.75, k: float = 1.0
) -> NestedTensor:
    r"""
    Applies local response normalization over an input signal.
    See also [torch.nn.functional.local_response_norm][].

    Args:
        input: The input NestedTensor.
        size: Amount of neighbouring channels used for normalization.
        alpha: Multiplicative factor.
        beta: Exponent.
        k: Additive factor.

    Returns:
        NestedTensor: The normalized output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.arange(4.0).view(1, 4), torch.arange(5.0).view(1, 5))
        >>> out = F.local_response_norm(nt, size=2)
        >>> ref = F.local_response_norm(nt.tensor, size=2)
        >>> torch.allclose(out, ref)
        True
    """
    if input._physical_shape.size(1) < 2:
        raise ValueError("local_response_norm expects channel and spatial dimensions in every sample")
    if size <= 0:
        raise ValueError("local_response_norm size must be positive")
    values = input.values()
    squared = values.square()
    carrier = squared.float() if values.dtype in (torch.float16, torch.bfloat16) else squared
    channel_dim = _physical_to_values_dim(input, 0)
    if channel_dim is not None:
        squares = carrier.movedim(channel_dim, -1)
        padded = F.pad(squares, (size // 2, (size - 1) // 2))
        window_sum = torch.zeros_like(squares)
        for shift in range(size):
            window_sum = window_sum + padded.narrow(-1, shift, squares.shape[-1])
        window_sum = window_sum.movedim(-1, channel_dim)
    else:
        batch, local = input._packed_batch_local_indices(device=values.device)
        shapes = input._physical_shape.to(values.device).index_select(0, batch)
        channel_position = input._varying_dims.index(0)
        stride = shapes[:, list(input._varying_dims[channel_position + 1 :])].prod(1)
        channels = shapes[:, 0]
        coordinate = (local // stride) % channels
        positions = torch.arange(values.shape[0], device=values.device)
        squares = torch.cat((carrier, carrier.new_zeros((1, *values.shape[1:]))))
        window_sum = torch.zeros_like(carrier)
        for shift in range(-(size // 2), (size - 1) // 2 + 1):
            valid = (coordinate + shift >= 0) & (coordinate + shift < channels)
            index = torch.where(valid, positions + shift * stride, values.shape[0])
            window_sum = window_sum + squares.index_select(0, index)
    mean = window_sum.div(size).to(values.dtype)
    return input._packed_like_unchecked(values / mean.mul(alpha).add(k).pow(beta))


@NestedTensorFuncRegistry.implement(F.normalize, compile_safe=True)
def normalize(input, p=2.0, dim=1, eps=1e-12, out=None):
    r"""Normalize each sample's requested axis on its packed values."""
    if out is not None:
        raise NotImplementedError("F.normalize(..., out=...) is not supported on NestedTensor.")
    physical_dim = _translate_non_batch_dim(input, dim)
    values_dim = _physical_to_values_dim(input, physical_dim)
    if values_dim is not None:
        return input._packed_like_unchecked(F.normalize(input.values(), p=p, dim=values_dim, eps=eps))
    from ._nn_segmented import PackedVectorNorm
    from .aten_functions import _packed_ragged_reduction_groups

    values = input.values()
    # Validate the native floating/complex dtype contract without reducing an empty infinity norm.
    torch.linalg.vector_norm(values[:0], ord=2)
    if p < 0 or p in (float("inf"), float("-inf")):
        torch._assert_async(
            torch.all(input._physical_shape[:, physical_dim] > 0),
            "vector norm cannot reduce an empty dimension for this order",
        )
    _, _, groups, group_count = _packed_ragged_reduction_groups(input, physical_dim, device=values.device)
    norms = PackedVectorNorm.apply(values, groups, group_count, p)
    denominator = norms.index_select(0, groups).clamp_min(eps)
    return input._packed_like_unchecked(values / denominator)


@NestedTensorFuncRegistry.implement(F.pdist, compile_safe=True)
def pdist(input, p=2.0):
    from ._nn_segmented import segmented_pdist

    if _batch_size(input) == 0 and input._physical_shape.size(1) == 0:
        return input._packed_like_unchecked(input.values())
    if input._physical_shape.size(1) != 2:
        raise RuntimeError("pdist only supports 2D tensors in every NestedTensor sample")
    output = segmented_pdist(input.values(), input._offsets, input._physical_shape, list(input._permutation), float(p))
    rows = input._physical_shape[:, 0]
    counts = rows * (rows - 1) // 2
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    maximum = input._logical_shape[1 if input.batch_first else 0]
    maximum = maximum * (maximum - 1) // 2
    outer_size = (_batch_size(input), maximum) if input.batch_first else (maximum, _batch_size(input))
    result = type(input)._from_packed_raw(
        output,
        offsets,
        counts[:, None],
        permutation=(0,),
        ragged_dims=(0,),
        outer_size=outer_size,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        validate=False,
    )
    return result._packed_like_unchecked(output, reuse_wrapper=True)


@NestedTensorFuncRegistry.implement(F.rms_norm, compile_safe=True)
def rms_norm(
    input: NestedTensor, normalized_shape: tuple, weight: Tensor | None = None, eps: float = 1e-5
) -> NestedTensor:
    r"""
    Applies Root Mean Square Layer Normalization. See also [torch.nn.functional.rms_norm][].

    Args:
        input: The input NestedTensor.
        normalized_shape: Input shape from an expected input of size.
        weight: Learnable affine weight.
        eps: Value added to the denominator for numerical stability.

    Returns:
        NestedTensor: The normalized output.

    Examples:
        >>> import torch
        >>> from torch.nn import functional as F
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
        >>> out = F.rms_norm(nt, (2,))
        >>> ref = F.rms_norm(nt.tensor, (2,))
        >>> torch.allclose(out, ref)
        True
    """
    return _run_rms_norm(
        input,
        normalized_shape,
        weight,
        eps,
        op_name="torch.nn.functional.rms_norm",
        fallback=lambda t, normalized, w, e: F.rms_norm(t, normalized, w, e),
    )


@NestedTensorFuncRegistry.implement(F.affine_grid)
def affine_grid(input, size, align_corners=None):
    if input._physical_shape.size(1) == 2:
        if size[0] != _batch_size(input):
            raise ValueError("affine_grid size batch extent must match the NestedTensor batch")
        sample_size = (1, *size[1:])
        return _map_storage_serial(
            input, lambda t: F.affine_grid(t.unsqueeze(0), sample_size, align_corners).squeeze(0)
        )
    return _apply_per_element(input, F.affine_grid, size, align_corners)


@NestedTensorFuncRegistry.implement(F.alpha_dropout)
def alpha_dropout(input, p=0.5, training=False, inplace=False):

    _validate_probability(float(p), error_type=ValueError)
    if (not training) or p == 0:
        return input
    if inplace:
        with torch._C.DisableTorchFunctionSubclass():
            return F.alpha_dropout(input, p=p, training=training, inplace=True)
    return input._packed_like_unchecked(torch.ops.aten.alpha_dropout.default(input.values(), p, training))


@NestedTensorFuncRegistry.implement(F.bilinear)
def bilinear(input1, input2, weight, bias=None):
    from .nested_tensor import NestedTensor

    cls = type(input1) if isinstance(input1, NestedTensor) else type(input2)
    input1 = _ensure_nested_input(input1, input2, cls)
    if isinstance(input2, NestedTensor) and _batch_size(input1) != _batch_size(input2):
        raise ValueError(
            "NestedTensor batch length mismatch between input1 and input2: "
            f"input1={_batch_size(input1)}, input2={_batch_size(input2)}"
        )
    return _apply_pair(input1, input2, F.bilinear, weight, bias)


@NestedTensorFuncRegistry.implement(F.dropout)
def dropout(input, p=0.5, training=True, inplace=False):

    _validate_probability(float(p), error_type=ValueError)
    if (not training) or p == 0:
        return input
    if inplace:
        with torch._C.DisableTorchFunctionSubclass():
            return F.dropout(input, p=p, training=training, inplace=True)
    return input._packed_like_unchecked(torch.ops.aten.dropout.default(input.values(), p, training))


@NestedTensorFuncRegistry.implement(F.grid_sample)
def grid_sample(input, grid, *args, **kwargs):
    from .nested_tensor import NestedTensor

    cls = type(input) if isinstance(input, NestedTensor) else type(grid)
    input = _ensure_nested_input(input, grid, cls)
    if isinstance(grid, NestedTensor) and _batch_size(input) != _batch_size(grid):
        raise ValueError(
            "NestedTensor batch length mismatch between input and grid: "
            f"input={_batch_size(input)}, grid={_batch_size(grid)}"
        )

    def sample(source, coordinates):
        if source.dim() == coordinates.shape[-1] + 1:
            return F.grid_sample(source.unsqueeze(0), coordinates.unsqueeze(0), *args, **kwargs).squeeze(0)
        return F.grid_sample(source, coordinates, *args, **kwargs)

    return _apply_pair(input, grid, sample)


@NestedTensorFuncRegistry.implement(F.one_hot, compile_safe=True)
def one_hot(input, num_classes: int = -1):
    from ._nn_segmented import inferred_one_hot

    output_values = (
        inferred_one_hot(input.values()) if num_classes == -1 else F.one_hot(input.values(), num_classes=num_classes)
    )
    num_classes = output_values.shape[-1]
    shape_tensor = torch.cat(
        [
            input._physical_shape,
            torch.full((_batch_size(input), 1), num_classes, dtype=input._physical_shape.dtype),
        ],
        dim=1,
    )
    element_shapes = None
    if input._element_shapes is not None:
        element_shapes = tuple((*shape, num_classes) for shape in input._element_shapes)
    return type(input)._from_packed_raw(
        output_values,
        input._offsets,
        shape_tensor,
        permutation=(*input._permutation, input._physical_shape.size(1)),
        ragged_dims=input._ragged_dims if input._ragged_dims_explicit else None,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        pin_memory=input._pin_memory,
        outer_size=input._logical_shape_from_components(suffix=(num_classes,)),
        packed_sizes=input._packed_sizes,
        element_shapes=element_shapes,
        ragged_offsets=input._persistent_ragged_offsets(),
        validate=False,
    )


@NestedTensorFuncRegistry.implement(F.pad, compile_safe=True)
def pad(input, pad, mode="constant", value=None):
    if mode == "constant":
        output = _pad_packed_variable_last_dim(input, tuple(pad), value)
        if output is not None:
            return output
    if _is_compiling():
        _compile_unsupported(
            "torch.nn.functional.pad",
            "only constant padding of the packed variable last dimension is compile-safe",
        )
    return _apply_per_element(input, F.pad, tuple(pad), mode=mode, value=value)


def _pad_packed_variable_last_dim(input: NestedTensor, pad: tuple[int, ...], value=None) -> NestedTensor | None:
    if not _can_pad_packed_variable_last_dim(input, pad):
        return None
    left, right = int(pad[0]), int(pad[1])
    if left == 0 and right == 0:
        return input.clone()
    rank = input._physical_shape.size(1)
    target_dim = rank - 1

    fill_value = 0 if value is None else value
    old_sizes = input._offsets[1:] - input._offsets[:-1]
    pad_width = left + right
    new_sizes = old_sizes + pad_width
    batch_steps = torch.arange(_batch_size(input) + 1, dtype=input._offsets.dtype, device=input._offsets.device)
    new_offsets = input._offsets + batch_steps * pad_width

    old_total = input.values().size(0)
    new_total = old_total + _batch_size(input) * pad_width
    output_values = input.values().new_full((new_total, *input.values().shape[1:]), fill_value)
    batch_indices = input.packed_batch_indices(device=input.values().device)
    source_indices = torch.arange(old_total, device=input.values().device)
    destination_indices = source_indices + batch_indices * pad_width + left
    output_values.index_copy_(0, destination_indices, input.values())

    shape_tensor = input._physical_shape.clone()
    shape_tensor[:, target_dim] += pad_width
    element_shapes = None
    if input._element_shapes is not None:
        element_shapes = tuple(
            (*shape[:target_dim], shape[target_dim] + pad_width, *shape[target_dim + 1 :])
            for shape in input._element_shapes
        )

    if input._packed_sizes is not None:
        packed_sizes = tuple(int(size) + pad_width for size in input._packed_sizes)
    else:
        from .aten_functions import _is_fake_tensor

        if _is_compiling() or _is_fake_tensor(input._offsets):
            _compile_unsupported(
                "torch.nn.functional.pad",
                "tensor-backed ragged padding metadata is not implemented",
            )
        packed_sizes = tuple(int(size) for size in new_sizes.tolist())

    result = type(input)._from_packed_raw(
        output_values,
        new_offsets,
        shape_tensor,
        permutation=input._permutation,
        ragged_dims=input._ragged_dims if input._ragged_dims_explicit else None,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        pin_memory=input._pin_memory,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )
    return result._packed_like_unchecked(output_values, reuse_wrapper=True)


def _can_pad_packed_variable_last_dim(input: NestedTensor, pad: tuple[int, ...]) -> bool:
    if len(pad) != 2:
        return False
    left, right = int(pad[0]), int(pad[1])
    if left < 0 or right < 0:
        return False
    rank = input._physical_shape.size(1)
    if rank < 1:
        return False
    target_dim = rank - 1
    if len(input._permutation) == 0 or int(input._permutation[0]) != target_dim:
        return False
    if input._varying_dims != (target_dim,):
        return False
    return not (input._element_shapes is not None and any(len(shape) != rank for shape in input._element_shapes))


NN_EAGER_ONLY_PER_ELEMENT_OPS = [
    F.adaptive_avg_pool1d,
    F.adaptive_avg_pool2d,
    F.adaptive_avg_pool3d,
    F.adaptive_max_pool1d,
    F.adaptive_max_pool2d,
    F.adaptive_max_pool3d,
    # 3D tile paths lose to per-element on the large-volume workloads we target.
    F.conv3d,
    F.conv_transpose3d,
    F.lp_pool1d,
    F.lp_pool2d,
    F.lp_pool3d,
    # Grid / spatial
    F.fold,
    F.unfold,
]


NN_EAGER_ONLY_DROPOUT_OPS = [
    F.dropout1d,
    F.dropout2d,
    F.dropout3d,
    F.feature_alpha_dropout,
]

NN_NOOP_DROPOUT_OPS = [
    F.dropout,
    F.alpha_dropout,
    *NN_EAGER_ONLY_DROPOUT_OPS,
]


@NestedTensorFuncRegistry.implement(F.pairwise_distance)
def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    from .nested_tensor import NestedTensor

    cls = type(x1) if isinstance(x1, NestedTensor) else type(x2)
    x1 = _ensure_nested_input(x1, x2, cls)
    if isinstance(x2, NestedTensor) and _batch_size(x1) != _batch_size(x2):
        raise ValueError(
            "NestedTensor batch length mismatch between x1 and x2: " f"x1={_batch_size(x1)}, x2={_batch_size(x2)}"
        )
    return _apply_pair(x1, x2, F.pairwise_distance, p=p, eps=eps, keepdim=keepdim)


NN_POOL_WITH_INDICES_OPS = [
    F.max_pool1d_with_indices,
    F.max_pool2d_with_indices,
    F.max_pool3d_with_indices,
    F.adaptive_max_pool1d_with_indices,
    F.adaptive_max_pool2d_with_indices,
    F.adaptive_max_pool3d_with_indices,
]

NN_MAX_UNPOOL_OPS = [F.max_unpool1d, F.max_unpool2d, F.max_unpool3d]


# Softmax family


@NestedTensorFuncRegistry.implement(F.log_softmax, compile_safe=True)
def f_log_softmax(input, dim=-1, _stacklevel=3, dtype=None):
    del _stacklevel  # keep F.log_softmax-compatible signature
    return torch.log_softmax(input, dim=dim, dtype=dtype)


@NestedTensorFuncRegistry.implement(F.softmax, compile_safe=True)
def f_softmax(input, dim=-1, _stacklevel=3, dtype=None):
    del _stacklevel  # keep F.softmax-compatible signature
    return torch.softmax(input, dim=dim, dtype=dtype)


@NestedTensorFuncRegistry.implement(F.softmin, compile_safe=True)
def f_softmin(input, dim=-1, _stacklevel=3, dtype=None):
    del _stacklevel  # keep F.softmin-compatible signature
    source = input if dtype is None else input.to(dtype=dtype)
    return torch.softmax(torch.neg(source), dim=dim, dtype=None)


@NestedTensorFuncRegistry.implement(F.gumbel_softmax, compile_safe=True)
def gumbel_softmax(logits, tau=1, hard=False, eps=1e-10, dim=-1):
    from .aten_functions import _is_fake_tensor, _packed_varying_softmax_group_indices

    dim_adj = _translate_non_batch_dim(logits, dim)
    values_dim = _physical_to_values_dim(logits, dim_adj)
    if values_dim is not None:
        return logits._packed_like_unchecked(
            F.gumbel_softmax(logits.values(), tau=tau, hard=hard, eps=eps, dim=values_dim)
        )
    if hard:
        nonempty = torch.all(logits._physical_shape[:, dim_adj] > 0)
        message = "max(): Expected reduction dim to have non-zero size."
        if not _is_compiling() and not _is_fake_tensor(logits._physical_shape):
            if not bool(nonempty):
                raise IndexError(message)
        else:
            torch._assert_async(nonempty, message)
    if eps != 1e-10:
        import warnings

        warnings.warn("`eps` parameter is deprecated and has no effect.", stacklevel=2)
    noise = -torch.empty_like(logits.values(), memory_format=torch.legacy_contiguous_format).exponential_().log()
    perturbed = logits._packed_like_unchecked((logits.values() + noise) / tau)
    soft = torch.softmax(perturbed, dim=dim)
    if not hard:
        return soft
    group_idx, group_count = _packed_varying_softmax_group_indices(logits, dim_adj, device=logits.device)
    values = soft.values()
    index = group_idx.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
    maxima = values.new_full((group_count, *values.shape[1:]), float("-inf"))
    maxima = maxima.scatter_reduce(0, index, values, "amax", include_self=False)
    positions = torch.arange(values.shape[0], device=values.device).reshape(-1, *([1] * (values.dim() - 1)))
    candidates = torch.where(values == maxima.index_select(0, group_idx), positions, values.shape[0])
    first = torch.full(maxima.shape, values.shape[0], device=values.device, dtype=torch.long)
    first = first.scatter_reduce(0, index, candidates, "amin", include_self=True)
    hard_values = (positions == first.index_select(0, group_idx)).to(values.dtype)
    return logits._packed_like_unchecked(hard_values - values.detach() + values)


# Fractional max pool — boolean_dispatch wrappers that support return_indices


@NestedTensorFuncRegistry.implement(F.fractional_max_pool2d, compile_safe=True)
def fractional_max_pool2d(
    input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None
):
    output, indices = _fractional_max_pool(input, 2, kernel_size, output_size, output_ratio, _random_samples)
    return (output, indices) if return_indices else output


@NestedTensorFuncRegistry.implement(F.fractional_max_pool3d, compile_safe=True)
def fractional_max_pool3d(
    input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None
):
    output, indices = _fractional_max_pool(input, 3, kernel_size, output_size, output_ratio, _random_samples)
    return (output, indices) if return_indices else output


@NestedTensorFuncRegistry.implement(F.fractional_max_pool2d_with_indices, compile_safe=True)
def fractional_max_pool2d_with_indices(
    input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None
):
    del return_indices
    return _fractional_max_pool(input, 2, kernel_size, output_size, output_ratio, _random_samples)


@NestedTensorFuncRegistry.implement(F.fractional_max_pool3d_with_indices, compile_safe=True)
def fractional_max_pool3d_with_indices(
    input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None
):
    del return_indices
    return _fractional_max_pool(input, 3, kernel_size, output_size, output_ratio, _random_samples)


def _fractional_max_pool(input, spatial_rank, kernel_size, output_size, output_ratio, random_samples):
    from ._nn_segmented import segmented_fractional_max_pool
    from .aten_functions import _tensor_backed_ragged_offsets

    rank = input._physical_shape.size(1)
    if _batch_size(input) == 0 and rank == 0:
        return input._packed_like_unchecked(input.values()), input._packed_like_unchecked(input.values().to(torch.long))
    if rank not in (spatial_rank + 1, spatial_rank + 2):
        raise ValueError(f"fractional_max_pool{spatial_rank}d expects channel and spatial dimensions")
    kernel = (kernel_size,) * spatial_rank if isinstance(kernel_size, (int, torch.SymInt)) else tuple(kernel_size)
    if output_size is None and output_ratio is None:
        raise ValueError("fractional_max_pool requires either an output_size or output_ratio")
    physical_shape = input._physical_shape
    maximum = list(input._max_physical_dims())
    prefix_rank = rank - spatial_rank
    if output_size is not None:
        sizes = (output_size,) * spatial_rank if isinstance(output_size, (int, torch.SymInt)) else tuple(output_size)
        if len(sizes) != spatial_rank:
            raise ValueError("fractional_max_pool output_size must match the spatial rank")
        spatial_shape = physical_shape.new_tensor(sizes).reshape(1, spatial_rank).expand(_batch_size(input), -1)
        maximum[prefix_rank:] = sizes
    else:
        ratios = (
            (output_ratio,) * spatial_rank
            if isinstance(output_ratio, (int, float, torch.SymInt, torch.SymFloat))
            else tuple(output_ratio)
        )
        if len(ratios) != spatial_rank or any(ratio <= 0 or ratio >= 1 for ratio in ratios):
            raise ValueError("fractional_max_pool output_ratio must be between zero and one in every spatial dimension")
        spatial_shape = torch.stack(
            [
                torch.floor(physical_shape[:, prefix_rank + dim].to(torch.float64) * ratio).to(torch.long)
                for dim, ratio in enumerate(ratios)
            ],
            dim=1,
        )
        maximum[prefix_rank:] = [math.floor(extent * ratio) for extent, ratio in zip(maximum[prefix_rank:], ratios)]
    output_shape = torch.cat((physical_shape[:, :prefix_rank], spatial_shape), dim=1)
    static_shape = [maximum[dim] for dim in input._static_dims]
    values, indices, _ = segmented_fractional_max_pool(
        input.values(),
        input._offsets,
        physical_shape,
        output_shape,
        list(input._permutation),
        spatial_rank,
        list(kernel),
        static_shape,
        random_samples,
    )
    counts = output_shape[:, list(input._varying_dims)].prod(1)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    outer_size = (_batch_size(input), *maximum) if input.batch_first else (maximum[0], _batch_size(input), *maximum[1:])
    output = type(input)._from_packed_raw(
        values,
        offsets,
        output_shape,
        permutation=input._permutation,
        ragged_dims=input._ragged_dims,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        outer_size=outer_size,
        validate=False,
        ragged_offsets=(
            _tensor_backed_ragged_offsets(output_shape, input._ragged_dims, dtype=offsets.dtype)
            if len(input._ragged_dims) > 1
            else (offsets,) if input._ragged_dims else None
        ),
    )
    return output._packed_like_unchecked(values, reuse_wrapper=True), output._packed_like_unchecked(indices)


# ---------------------------------------------------------------------------
# Table-driven handlers
# ---------------------------------------------------------------------------


def _per_element_handler(input, *args, _fn=None, **kwargs):
    r"""Apply an op independently to each NestedTensor element.

    Calls the op directly on unpacked plain tensors via
    ``DisableTorchFunctionSubclass`` to avoid re-entering the NestedTensor
    dispatch machinery on each element.
    """
    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "_per_element_handler")
    _per_element_unsupported(input, getattr(_fn, "__name__", "per-element operator"))
    cls = type(input)
    if _batch_size(input) == 0:
        if input._permutation and _fn not in (F.fold, F.unfold):
            return _empty_spatial(input, _fn, *args, **kwargs)
        return cls([], **input._meta(include_dtype=True))
    elements = input._storage
    with torch._C.DisableTorchFunctionSubclass():
        results = [_fn(t, *args, **kwargs) for t in elements]
    return cls(results, **input._meta())


def _interpolate_packed_static_spatial(input, *args, _fn=None, **kwargs):
    r"""Packed interpolate for channel-first elements with static spatial dims."""
    rank = int(input._physical_shape.size(1))
    if rank < 2 or input._varying_dims != (0,) or input.values().dim() != rank:
        return None

    # Size and scale_factor describe the logical spatial axes, even after a transpose.
    values = input._logical_static_order(input.values())
    with torch._C.DisableTorchFunctionSubclass():
        output_values = _fn(values.unsqueeze(1), *args, **kwargs).squeeze(1)

    output_spatial = tuple(int(size) for size in output_values.shape[1:])
    if len(output_spatial) != rank - 1:
        return None
    if input._permutation != tuple(range(rank)):
        output_values = output_values.permute(input._permutation)

    spatial_shape = input._physical_shape.new_tensor(output_spatial).reshape(1, -1).expand(_batch_size(input), -1)
    output_shape = torch.cat((input._physical_shape[:, :1], spatial_shape), dim=1)
    max_physical = (input._max_physical_dims()[0], *output_spatial)
    element_shapes = None
    if input._element_shapes is not None:
        element_shapes = tuple((shape[0], *output_spatial) for shape in input._element_shapes)

    result = type(input)._from_packed_raw(
        output_values,
        input._offsets,
        output_shape,
        permutation=input._permutation,
        ragged_dims=input._ragged_dims if input._ragged_dims_explicit else None,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        pin_memory=input._pin_memory,
        outer_size=input._logical_shape_from_physical_dims(max_physical),
        packed_sizes=input._packed_sizes,
        element_shapes=element_shapes,
        validate=False,
    )
    return result._packed_like_unchecked(output_values, reuse_wrapper=True)


def _interpolate_handler(input, *args, _fn=None, **kwargs):
    cls = type(input)
    if _batch_size(input) == 0:
        if input._permutation:
            return _empty_spatial(input, _fn, *args, **kwargs)
        return cls([], **input._meta(include_dtype=True))
    packed = _interpolate_packed_static_spatial(input, *args, _fn=_fn, **kwargs)
    if packed is not None:
        return packed
    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "_interpolate_handler")
    with torch._C.DisableTorchFunctionSubclass():
        results = [_fn(t.unsqueeze(0), *args, **kwargs).squeeze(0) for t in input._storage]
    return cls(results, **input._meta())


def _dropout_handler(input, *args, _fn=None, **kwargs):
    r"""Apply a dropout variant to each NestedTensor element."""
    training = args[1] if len(args) > 1 else kwargs.get("training", _training_default(_fn))
    p = args[0] if len(args) > 0 else kwargs.get("p", 0.5)
    _validate_probability(float(p), error_type=ValueError)
    if (not training) or p == 0:
        return input
    inplace = args[2] if len(args) > 2 else kwargs.get("inplace", False)
    if inplace:
        # Compute per-sample dropout out of place, then mutate through wrapper
        # autograd. This keeps channel masks and the original storage aliases.
        if len(args) > 2:
            args = (*args[:2], False, *args[3:])
        else:
            kwargs = {**kwargs, "inplace": False}
        output = _map_storage_serial(input, lambda t: _fn(t, *args, **kwargs))
        return input.copy_(output)
    return _map_storage_serial(input, lambda t: _fn(t, *args, **kwargs))


def _gaussian_nll_loss_packed(input, target, var, full=False, eps=1e-6, reduction="mean"):
    r"""Native Gaussian NLL math with a tensor assertion suitable for fullgraph."""
    if not isinstance(var, Tensor):
        var = torch.full_like(input, var)
    if var.size() != input.size():
        if input.size()[:-1] == var.size():
            var = var.unsqueeze(-1)
        # A logical trailing singleton can move to any packed static axis.
        elif input.dim() != var.dim() or [v for x, v in zip(input.shape, var.shape) if x != v] != [1]:
            raise ValueError("var is of incorrect size")
    torch._assert_async((var >= 0).all(), "var has negative entries")
    var = var.clone()
    with torch.no_grad():
        var.clamp_(min=eps)
    loss = 0.5 * (torch.log(var) + (input - target).square() / var)
    if full:
        loss = loss + 0.5 * math.log(2 * math.pi)
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"{reduction} is not valid")


def _make_loss_handler(n_tensor_args):
    r"""Align loss operands by sample before calling the packed dense kernel."""

    def _handler(*args, _fn=None, **kwargs):
        from .nested_tensor import NestedTensor
        from .ops import _broadcast_nested_to_values, _resolve_dense_for_values

        names = ("input", "target")
        if _fn is F.gaussian_nll_loss:
            names = ("input", "target", "var")
        elif _fn in (F.cosine_embedding_loss, F.margin_ranking_loss):
            names = ("input1", "input2", "target")
        elif _fn in (F.triplet_margin_loss, F.triplet_margin_with_distance_loss):
            names = ("anchor", "positive", "negative")
        tensor_args = list(args[: len(names)])
        for name in names[len(tensor_args) :]:
            tensor_args.append(kwargs.pop(name))
        remaining = list(args[len(names) :])
        binary = _fn in (F.binary_cross_entropy, F.binary_cross_entropy_with_logits)
        elementwise = binary or _fn in (
            F.gaussian_nll_loss,
            F.hinge_embedding_loss,
            F.huber_loss,
            F.kl_div,
            F.l1_loss,
            F.mse_loss,
            F.poisson_nll_loss,
            F.smooth_l1_loss,
            F.soft_margin_loss,
        )
        if elementwise and not binary:
            broadcast_args = tensor_args[:2] if _fn is F.gaussian_nll_loss else tensor_args
            tensor_indices = [i for i, value in enumerate(broadcast_args) if isinstance(value, Tensor)]
            broadcasted = torch.broadcast_tensors(*(tensor_args[i] for i in tensor_indices))
            for index, value in zip(tensor_indices, broadcasted):
                tensor_args[index] = value

        # A weight can be the only operand carrying the valid positions.
        reference = next(v for v in (*tensor_args, *remaining, *kwargs.values()) if isinstance(v, NestedTensor))
        if _fn is F.gaussian_nll_loss and isinstance(tensor_args[2], NestedTensor):
            variance = tensor_args[2]
            if _get_batch_dim(variance) != _get_batch_dim(reference) or _batch_size(variance) != _batch_size(reference):
                raise ValueError("Loss operands must have matching batch lengths and batch placement")
            variance_rank = variance._physical_shape.size(1)
            input_rank = reference._physical_shape.size(1)
            if variance_rank == input_rank - 1:
                type(reference)._meta_tensor_equal(
                    reference._physical_shape[:, :-1],
                    variance._physical_shape,
                    "Gaussian variance sample shapes must match input positions",
                    runtime_assert=True,
                )
                tensor_args[2] = variance.unsqueeze(-1)
            elif variance_rank == input_rank:
                different = reference._physical_shape != variance._physical_shape
                torch._assert_async(
                    (~different | (variance._physical_shape == 1)).all() & (different.sum(1) <= 1).all(),
                    "Gaussian variance sample shapes must match input positions",
                )
            else:
                raise ValueError("var is of incorrect size")
        elif _fn is F.gaussian_nll_loss and isinstance(tensor_args[2], Tensor):
            variance = tensor_args[2]
            if variance.shape == reference.shape[:-1]:
                tensor_args[2] = variance.unsqueeze(-1)

        if _fn in (F.cosine_embedding_loss, F.multi_margin_loss) and len(reference._static_dims) == 1:
            # Each vector has one scalar label, in the vector's packed row order.
            labels = tensor_args[-1]
            if labels.dim() == reference.dim() - 1:
                positions = _loss_positions(reference, reference._static_dims[0], reference.values())
                tensor_args[-1] = _aligned_values(positions, labels)

        def pack(value):
            if isinstance(value, NestedTensor):
                if not elementwise:
                    return _aligned_values(reference, value)
                if _get_batch_dim(value) != _get_batch_dim(reference) or _batch_size(value) != _batch_size(reference):
                    raise ValueError("Loss operands must have matching batch lengths and batch placement")
                if reference._has_same_layout(value):
                    return value.values()
                values = _broadcast_nested_to_values(reference, value)
                if values is None:
                    raise ValueError("Loss tensor argument cannot be aligned with the NestedTensor input")
                return values
            if isinstance(value, Tensor) and (value.dim() == reference.dim() or (binary and value.dim() > 0)):
                values = _resolve_dense_for_values(reference, value)
                if values is None:
                    # A packed per-row weight may broadcast over the static tail.
                    if (
                        binary
                        and value.dim() == reference.values().dim()
                        and value.size(0) == reference.values().size(0)
                    ):
                        return value
                    raise ValueError("Loss tensor argument cannot be aligned with the NestedTensor input")
                return values
            return value

        batchmean = _fn is F.kl_div and (remaining[2] if len(remaining) > 2 else kwargs.get("reduction")) == "batchmean"
        if batchmean:
            if len(remaining) > 2:
                remaining[2] = "sum"
            else:
                kwargs["reduction"] = "sum"
        loss_fn = _gaussian_nll_loss_packed if _fn is F.gaussian_nll_loss and _is_compiling() else _fn
        if binary:
            # Dense packed operands go directly to BCE's exact shape check.
            operands = [
                (
                    _aligned_values(reference, value)
                    if isinstance(value, NestedTensor) or value.dim() == reference.dim()
                    else value
                )
                for value in tensor_args
            ]
        else:
            operands = [pack(value) for value in tensor_args]
        output = loss_fn(
            *operands,
            *(pack(value) for value in remaining),
            **{name: pack(value) for name, value in kwargs.items()},
        )
        if batchmean:
            return output / _batch_size(reference)
        if elementwise and output.dim() and output.shape == reference.values().shape:
            return reference._packed_like_unchecked(output)
        return output

    return _handler


def _pool_indices_handler(input, *args, _fn=None, **kwargs):
    r"""Handler for pool ops returning (output, indices)."""
    if _batch_size(input) == 0 and input._permutation:
        return _empty_spatial(input, _fn, *args, **kwargs)
    return _map_storage_pair(input, _fn, *args, **kwargs)


def _unpool_handler(input, indices, *args, _fn=None, **kwargs):
    r"""Handler for max-unpool ops (binary per-element: input + indices)."""
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor) and _batch_size(input) == 0 and input._permutation:
        if isinstance(indices, NestedTensor):
            indices = indices.values()
        return _empty_spatial(input, _fn, indices, *args, **kwargs)
    return _apply_pair(input, indices, _fn, *args, **kwargs)


# ---------------------------------------------------------------------------
# Bulk registration — all table-driven op → handler mappings.
# @NestedTensorFuncRegistry.implement(...) decorators above handle 1:1 ops.
# ---------------------------------------------------------------------------

_NN_HANDLER_TABLE: list[tuple] = [
    # Convolution handlers - packed pointwise/spatial paths and eager layout fallback.
    (F.conv1d, _conv1d_handler, False),
    (F.conv2d, _conv2d_handler, False),
    (F.conv_transpose1d, _conv_transpose1d_handler, False),
    (F.conv_transpose2d, _conv_transpose2d_handler, False),
    # Pool/channel handlers - packed direct path, per-element fallback
    (F.avg_pool1d, _avg_pool1d_handler, False),
    (F.avg_pool2d, _avg_pool2d_handler, False),
    (F.avg_pool3d, _avg_pool3d_handler, False),
    (F.max_pool1d, _max_pool1d_handler, False),
    (F.max_pool2d, _max_pool2d_handler, False),
    (F.max_pool3d, _max_pool3d_handler, False),
    (F.channel_shuffle, _channel_shuffle_handler, False),
    (F.pixel_shuffle, _pixel_shuffle_handler, False),
    (F.pixel_unshuffle, _pixel_unshuffle_handler, False),
    # interpolate/upsample need the batch dim restored per element (spatial-rank aware).
    (F.interpolate, _interpolate_handler, False),
    # Remaining non-hot spatial ops stay on per-element execution.
    *((op, _per_element_handler, False) for op in NN_EAGER_ONLY_PER_ELEMENT_OPS),
    # _dropout_handler
    *((op, _dropout_handler, False) for op in NN_EAGER_ONLY_DROPOUT_OPS),
    # _make_loss_handler - loss functions (2 or 3 tensor args)
    *((op, _make_loss_handler(2), True) for op in NN_LOSS_OPS_2),
    *((op, _make_loss_handler(3), True) for op in NN_LOSS_OPS_3),
    # _pool_indices_handler - pool ops returning (output, indices)
    *((op, _pool_indices_handler, False) for op in NN_POOL_WITH_INDICES_OPS),
    # _unpool_handler - max-unpool ops
    *((op, _unpool_handler, False) for op in NN_MAX_UNPOOL_OPS),
]

NN_TIER_A_PACKED_COMPILE_SAFE_OPS: tuple = (
    F.multi_head_attention_forward,
    F.scaled_dot_product_attention,
    F.embedding,
    F.embedding_bag,
    F.linear,
    F.layer_norm,
    F.normalize,
    F.rms_norm,
    F.local_response_norm,
    F.one_hot,
    F.gumbel_softmax,
    F.pdist,
    F.fractional_max_pool2d,
    F.fractional_max_pool3d,
    F.fractional_max_pool2d_with_indices,
    F.fractional_max_pool3d_with_indices,
)

NN_TIER_B_EAGER_ONLY_OPS: tuple = (
    F.bilinear,
    F.conv_transpose1d,
    F.conv_transpose2d,
    F.avg_pool1d,
    F.avg_pool2d,
    F.avg_pool3d,
    F.max_pool1d,
    F.max_pool2d,
    F.max_pool3d,
    F.channel_shuffle,
    F.pixel_shuffle,
    F.pixel_unshuffle,
    F.interpolate,
    *NN_EAGER_ONLY_PER_ELEMENT_OPS,
    *NN_EAGER_ONLY_DROPOUT_OPS,
    *NN_POOL_WITH_INDICES_OPS,
    *NN_MAX_UNPOOL_OPS,
    F.ctc_loss,
    F.grid_sample,
    F.pairwise_distance,
)

# Backward-compatible policy aliases used by tests and adjacent modules.
NN_TIER1_COMPILE_SAFE_OPS: tuple = NN_TIER_A_PACKED_COMPILE_SAFE_OPS
NN_EAGER_ONLY_OPS: tuple = NN_TIER_B_EAGER_ONLY_OPS

for _op, _handler, _compile_safe in _NN_HANDLER_TABLE:
    NestedTensorFuncRegistry.register(_op, _bind_fn(_handler, _op), compile_safe=_compile_safe)

# Tier A is the unconditional compile-safe surface for nn.functional: packed-first
# training hot paths with no padded materialization or dense repack on the
# supported compiled path.
for _op in NN_TIER_A_PACKED_COMPILE_SAFE_OPS:
    if _op in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.set_compile_safe(_op, True)

# Tier B is convenience coverage. These handlers may stay correct and useful in
# eager mode, but they are not part of the packed compile contract; the dispatch
# gate rejects them explicitly under compile.
for _op in NN_TIER_B_EAGER_ONLY_OPS:
    if _op in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.set_compile_safe(_op, False)

# Compile only geometries with packed implementations.
for _op, _rank in ((F.conv1d, 1), (F.conv2d, 2)):
    if _op in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.set_compile_safe(_op, True)
        NestedTensorFuncRegistry.set_compile_guard(_op, _make_conv_compile_guard(_rank))

if F.max_pool2d in NestedTensorFuncRegistry:
    NestedTensorFuncRegistry.set_compile_safe(F.max_pool2d, True)
    NestedTensorFuncRegistry.set_compile_guard(F.max_pool2d, _max_pool2d_compile_guard)

for _op in NN_NOOP_DROPOUT_OPS:
    if _op in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.set_compile_safe(_op, True)
        NestedTensorFuncRegistry.set_compile_guard(_op, _make_dropout_compile_guard(_op))

# Element-wise dropout acts on the packed values alone, so it is compile-safe in
# training mode as well; only the channel-wise variants keep the no-op guard.
for _op in (F.dropout, F.alpha_dropout):
    if _op in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.set_compile_guard(_op, None)

# Activations are compile-safe; aten handles native wrapper mutations.
for _op in NN_ACTIVATION_OPS:
    NestedTensorFuncRegistry.register(_op, _bind_fn(_activation_handler, _op), compile_safe=True)


# ---------------------------------------------------------------------------
# Recurrent layers (LSTM / GRU / RNN)
# ---------------------------------------------------------------------------
def _rnn_handler(input, hx, *rest, _fn):  # noqa: A002 — ``input`` mirrors the RNN call signature
    from torch.nn.utils.rnn import PackedSequence, pack_sequence, unpack_sequence

    from .nested_tensor import NestedTensor

    if not isinstance(input, NestedTensor) or _batch_size(input) == 0:
        with torch._C.DisableTorchFunctionSubclass():
            return _fn(input, hx, *rest)

    is_lstm = isinstance(hx, (tuple, list))
    states = tuple(hx) if is_lstm else (hx,)  # hidden states in the original batch order
    *data_rest, _batch_first = rest  # the packed (.data) overload takes no batch_first flag
    elements = list(input._unpack())

    def _num_directions() -> int:
        return 2 if len(data_rest) > 5 and bool(data_rest[5]) else 1

    def _output_feature_size() -> int:
        if hx is not None:
            return int(states[0].shape[-1]) * _num_directions()
        flat_weights: Any = data_rest[0] if data_rest else None
        if flat_weights is not None and len(flat_weights) > 1:
            return int(flat_weights[1].shape[1]) * _num_directions()
        return int(elements[0].shape[-1])

    def _empty_outputs(feature: int) -> list[Tensor]:
        outputs = []
        for element in elements:
            shape = list(element.shape)
            shape[0] = 0
            shape[-1] = feature
            outputs.append(element.new_zeros(shape))
        return outputs

    nonempty = [i for i, element in enumerate(elements) if element.shape[0] > 0]
    if len(nonempty) != len(elements):
        if not nonempty:
            output = type(input)(_empty_outputs(_output_feature_size()), **input._meta())
            return (output, *(states if hx is not None else (None,) * len(states)))
        index = torch.tensor(nonempty, device=elements[0].device)
        if hx is not None:
            sub_states = tuple(state.index_select(1, index.to(state.device)) for state in states)
            sub_hx = list(sub_states) if is_lstm else sub_states[0]
        else:
            sub_hx = hx
        sub_input = type(input)([elements[i] for i in nonempty], **input._meta())
        sub_output, *sub_hidden = _rnn_handler(sub_input, sub_hx, *rest, _fn=_fn)
        sub_out_elements = list(sub_output._unpack())
        feature = sub_out_elements[0].shape[-1]
        nonempty_set = set(nonempty)
        full_elements: list = []
        cursor = 0
        for i, element in enumerate(elements):
            if i in nonempty_set:
                full_elements.append(sub_out_elements[cursor])
                cursor += 1
            else:
                empty_shape = list(element.shape)
                empty_shape[-1] = feature
                full_elements.append(element.new_zeros(empty_shape))
        output = type(input)(full_elements, **input._meta())
        full_hidden = []
        for slot, sub_state in enumerate(sub_hidden):
            full_state = sub_state.new_zeros(sub_state.shape[0], len(elements), sub_state.shape[2])
            full_state[:, nonempty] = sub_state
            if hx is not None:
                empty = [i for i in range(len(elements)) if i not in nonempty_set]
                full_state[:, empty] = states[slot][:, empty]
            full_hidden.append(full_state)
        return (output, *full_hidden)

    packed = pack_sequence(elements, enforce_sorted=False)
    sorted_indices, unsorted_indices = packed.sorted_indices, packed.unsorted_indices
    sorted_states = (
        tuple(state.index_select(1, sorted_indices) for state in states) if sorted_indices is not None else states
    )
    hx_arg = list(sorted_states) if is_lstm else sorted_states[0]
    with torch._C.DisableTorchFunctionSubclass():
        result = _fn(packed.data, packed.batch_sizes, hx_arg, *data_rest)
    out_data, hidden = result[0], tuple(result[1:])
    output = type(input)(
        unpack_sequence(PackedSequence(out_data, packed.batch_sizes, sorted_indices, unsorted_indices)),
        **input._meta(),
    )
    if unsorted_indices is not None:
        hidden = tuple(state.index_select(1, unsorted_indices) for state in hidden)
    return (output, *hidden)


# nn.RNN modules dispatch through these private ``torch._VF`` entry points (eager-only).
for _rnn_op in (torch._VF.lstm, torch._VF.gru, torch._VF.rnn_tanh, torch._VF.rnn_relu):
    NestedTensorFuncRegistry.register(_rnn_op, _bind_fn(_rnn_handler, _rnn_op))
