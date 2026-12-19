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
``__torch_dispatch__`` handlers for NestedTensor aten ops (**Level 1** dispatch).

This module implements the dispatch table that maps aten ops to optimized handlers
operating on the packed representation (_values, _offsets, _physical_shape).

Architecture:
    - Elementwise ops operate directly on ``_values`` (no unpack/repack overhead)
    - Structural ops (clone, detach, to_copy) operate on all inner tensors
    - Unregistered ops fall back to per-element application via ``_storage``
"""

from __future__ import annotations

import builtins
import math
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor
from torch._C._functorch import is_functorch_wrapped_tensor as _is_functorch_wrapped_tensor
from torch._prims_common import make_contiguous_strides_for
from torch._subclasses.fake_tensor import is_fake as _torch_is_fake
from torch.fx.experimental.symbolic_shapes import guard_or_false, statically_known_true
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .ops import (
    _MISSING,
    ATEN_BINARY_ELEMENTWISE_OPS,
    ATEN_UNARY_ELEMENTWISE_OPS,
    NestedTensorAtenRegistry,
    NestedTensorFuncRegistry,
    _batch_size,
    _binary_complementary_singleton_square,
    _binary_op_maybe_tensor,
    _bind_fn,
    _broadcast_lower_rank_nested_to_values,
    _broadcast_nested_to_values,
    _check_execution_guard,
    _compile_unsupported,
    _complementary_singleton_square_operands,
    _complementary_square_indices,
    _dense_alignment,
    _dense_alignment_to_values,
    _dense_operand_for_element,
    _DenseReading,
    _ExecutionGuardKind,
    _expand_nested_as_values,
    _get_batch_dim,
    _is_compiling,
    _is_packed_identity,
    _logical_dim_for_element_dim,
    _maybe_align_dense_to_nested,
    _normalize_dim,
    _physical_to_values_dim,
    _reduce_none_pair,
    _resolve_dense_for_values,
    _restore_complementary_square_prefix,
    _stack_or_nest,
    _translate_dim,
    _translate_dims,
    _translate_non_batch_dim,
    _uniform_physical_extent,
)

if TYPE_CHECKING:
    from .nested_tensor import NestedTensor

aten = torch.ops.aten

#: Sentinel for a ternary operand that no packed resolution serves.
_UNRESOLVED = object()


def _is_fake_tensor(tensor: Tensor) -> bool:
    # A plain dense tensor can only hide a fake tensor behind a functorch or C++ functional
    # wrapper; those two checks are all PyTorch's ``is_fake`` does for it as well.
    if type(tensor) is Tensor and not torch._is_functional_tensor(tensor) and not _is_functorch_wrapped_tensor(tensor):
        return False
    return bool(_torch_is_fake(tensor))


def _offsets_match_identity_if_fake(a: Tensor, b: Tensor) -> bool:
    r"""
    Check if two offset tensors represent the same packing layout.

    Under fake tensor mode, requires object identity (conservative).
    Under eager mode, uses pointer identity as a fast-path before falling back
    to elementwise comparison.
    """
    if _is_fake_tensor(a) or _is_fake_tensor(b):
        return a is b
    with suppress(RuntimeError):
        if a.data_ptr() == b.data_ptr():
            return True
    if a.shape != b.shape:
        return False
    return bool(torch.equal(a, b))


def _find_nested(*args) -> NestedTensor | None:
    r"""Find and return the first NestedTensor in args, searching recursively."""
    from .nested_tensor import NestedTensor

    for a in args:
        if isinstance(a, NestedTensor):
            return a
        if isinstance(a, (list, tuple)):
            result = _find_nested(*a)
            if result is not None:
                return result
    return None


@torch._dynamo.disable
def _per_element_fallback_serial(func, args, kwargs, source):
    r"""Slow per-element fallback body for non-empty NestedTensor inputs."""
    from .nested_tensor import NestedTensor

    batch_size = _batch_size(source)

    def replace_nested_with_element(obj, idx):
        r"""Replace each NestedTensor in obj with its idx-th element."""
        if isinstance(obj, NestedTensor):
            return obj._storage[idx]
        if isinstance(obj, (list, tuple)):
            return type(obj)(replace_nested_with_element(x, idx) for x in obj)
        return obj

    results = []
    for i in range(batch_size):
        elem_args = replace_nested_with_element(args, i)
        elem_kwargs = {k: replace_nested_with_element(v, i) for k, v in kwargs.items()} if kwargs else {}
        results.append(func(*elem_args, **elem_kwargs))

    if all(result is None for result in results):
        return None

    if all(isinstance(r, Tensor) for r in results):
        return NestedTensor(
            results,
            batch_first=source.batch_first,
            padding_value=source.padding_value,
            mask_value=source.mask_value,
        )

    if isinstance(results[0], tuple):
        num_outputs = len(results[0])
        unpacked = []
        for out_idx in range(num_outputs):
            elements = [r[out_idx] for r in results]
            if all(isinstance(e, Tensor) for e in elements):
                unpacked.append(
                    NestedTensor(
                        elements,
                        batch_first=source.batch_first,
                        padding_value=source.padding_value,
                        mask_value=source.mask_value,
                    )
                )
            else:
                unpacked.append(elements)
        return tuple(unpacked)

    return results


def per_element_fallback(func, args, kwargs):
    r"""
    Fallback for unregistered ops: unpack to individual tensors, apply op, repack.

    Used both by ``__torch_dispatch__`` as a catch-all for unregistered ops and by
    registered handlers that detect a packed fast path would change dense semantics.

    Note:
        The inner serial execution helper (``_per_element_fallback_serial``) is
        ``@torch._dynamo.disable``, so any op that reaches the serial fallback
        body will exit a compiled graph. Register aten-level handlers in
        ``NestedTensorAtenRegistry`` for ops that must be compile-friendly.
    """
    from .nested_tensor import NestedTensor
    from .ops import _compile_unsupported, _is_compiling

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "aten_functions.per_element_fallback")
    if _is_compiling():
        name = getattr(func, "__name__", None) or getattr(func, "_schema", None) or repr(func)
        _compile_unsupported(str(name), "would fall back to per-element eager execution")

    source = _find_nested(*args)
    if source is None:
        source = _find_nested(*kwargs.values()) if kwargs else None
    if source is None:
        return func(*args, **kwargs)

    if _batch_size(source) == 0:

        def replace_nested_with_values(obj):
            if isinstance(obj, NestedTensor):
                return obj.values()
            if isinstance(obj, (list, tuple)):
                return type(obj)(replace_nested_with_values(x) for x in obj)
            return obj

        packed_args = replace_nested_with_values(args)
        packed_kwargs = {k: replace_nested_with_values(v) for k, v in kwargs.items()} if kwargs else {}

        def rebuild_empty(t: Tensor):
            if t.shape == source.values().shape:
                return source.packed_like(t)
            if not t.dim() or t.shape[0] != 0:
                raise NotImplementedError("Empty NestedTensor fallback cannot infer a changed packed row axis")
            if not source._ragged_dims:
                tail = tuple(t.shape[1:])
                return _packed_with_shape(
                    source,
                    t,
                    source._physical_shape.new_empty((0, len(tail))),
                    source._logical_shape_from_physical_dims(tail),
                    permutation=tuple(range(len(tail))),
                    packed_sizes=(),
                    element_shapes=(),
                    force_explicit_ragged_dims=(),
                )
            if source._ragged_dims == tuple(range(source._ragged_rank)) and source._static_dims == tuple(
                range(source._ragged_rank, source._physical_shape.size(1))
            ):
                return _packed_with_tail_from_values(source, t)
            raise NotImplementedError("Empty NestedTensor fallback shape changes require a trailing static suffix")

        empty_result = func(*packed_args, **packed_kwargs)

        if isinstance(empty_result, Tensor):
            return rebuild_empty(empty_result)
        if isinstance(empty_result, tuple):
            return tuple(rebuild_empty(x) if isinstance(x, Tensor) else x for x in empty_result)
        return empty_result
    return _per_element_fallback_serial(func, args, kwargs, source)


def _apply_per_element_nested(source: NestedTensor, op, *, ragged_dims=_MISSING, batch_first=None):
    r"""
    Apply ``op`` to each element and always rebuild a NestedTensor.

    Unlike ``per_element_fallback``, this helper is not ``@torch._dynamo.disable``.
    Use this only when we intentionally preserve NestedTensor output structure.
    """
    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "_apply_per_element_nested")
    cls = type(source)
    meta = dict(source._meta())
    if batch_first is not None:
        meta["batch_first"] = batch_first
    if _batch_size(source) == 0:
        return cls([], **meta)
    elements = source._unpack()
    outputs = tuple(op(t) for t in elements)
    if source._ragged_dims_explicit:
        if ragged_dims is _MISSING:
            shape_preserving = all(output.shape == element.shape for output, element in zip(outputs, elements))
            meta["ragged_dims"] = source._ragged_dims if shape_preserving else None
        else:
            meta["ragged_dims"] = ragged_dims
    return cls(outputs, **meta)


# ---------------------------------------------------------------------------
# Elementwise binary ops — apply directly to _values
# ---------------------------------------------------------------------------


def _resolve_other(source, other, func):
    r"""
    Resolve the *other* operand for a binary op where *source* is a NestedTensor.

    Returns the value to use alongside ``source.values()``:
    - NestedTensor → broadcast its values into the source's packed coordinates
    - Scalar or 0-dim tensor → ``other`` (broadcast-compatible with packed _values)
    - Dense tensor with shape matching ``source.shape`` → packed via ``nested_like(..., strict=False)``
    - Anything else → raises ``NotImplementedError``
    """
    from .nested_tensor import NestedTensor

    if isinstance(other, NestedTensor):
        if source._has_same_structure(other):
            return other.values()
        if _batch_size(source) != _batch_size(other):
            raise ValueError(
                "NestedTensor batch length mismatch between source and other: "
                f"source={_batch_size(source)}, other={_batch_size(other)}"
            )
        return _expand_nested_as_values(source, other)
    device = source.values().device
    if isinstance(other, Tensor) and other.dim() > 0:
        aligned = _maybe_align_dense_to_nested(source, other)
        if aligned is not None and source._has_same_structure(aligned):
            values = aligned.values()
            return values if values.device == device else values.to(device=device)
        candidate = other if other.device == device else other.to(device=device)
        resolved = _resolve_dense_for_values(source, candidate)
        if resolved is not None:
            return resolved
        raise NotImplementedError(
            f"NestedTensor: {func} with non-scalar Tensor operand that is neither shape-aligned nor "
            "broadcast-compatible with packed values"
        )
    return other


def _is_scalar_binary_overload(func) -> bool:
    return "Scalar" in str(getattr(func, "_overloadname", ""))


def _resolve_ternary_other(source, other):
    r"""
    Resolve a ternary-op operand against ``source``, or report that nothing packed applies.

    This accepts layout-aligned, singleton-prefix, and lower-rank NestedTensor
    operands plus the same dense tensor cases as ``_resolve_other``. A dense
    operand is read against the logical shape by
    :func:`_resolve_dense_for_values` and rewritten into packed axis order, which is what keeps
    a ``[B, 1, 1, C]`` operand a per-sample slab rather than an extra logical dimension.
    Returns ``_UNRESOLVED`` when the operand needs the per-element path; an operand whose shape
    has more than one reading raises from ``_resolve_dense_for_values`` and is not swallowed.
    """
    from .nested_tensor import NestedTensor
    from .ops import _has_retained_ragged_singleton_source

    device = source.values().device
    if isinstance(other, NestedTensor):
        # A known singleton broadcast is not a topology equality. Resolve it
        # before the compiled structure check asserts equal row splits.
        singleton = _has_retained_ragged_singleton_source(source, other)
        if not singleton and _has_retained_ragged_singleton_source(other, source):
            return _UNRESOLVED
        if not singleton and source._has_same_structure(other):
            values = other.values()
            return values if values.device == device else values.to(device=device)
        values = _broadcast_nested_to_values(source, other)
        if values is None:
            values = _broadcast_lower_rank_nested_to_values(source, other)
        if values is None:
            return _UNRESOLVED
        return values if values.device == device else values.to(device=device)
    if isinstance(other, Tensor):
        if other.dim() == 0:
            return other if other.device == device else other.to(device=device)
        aligned = _maybe_align_dense_to_nested(source, other)
        if aligned is not None and source._has_same_structure(aligned):
            values = aligned.values()
            return values if values.device == device else values.to(device=device)
        # Not ``_resolve_dense_for_values``: its packed-shape rule reads an operand shaped like
        # ``_values`` as elementwise on the packed rows, which for a ternary op would silently
        # accept a tensor that no element broadcasts against. Only the alignment applies here.
        candidate = other if other.device == device else other.to(device=device)
        reading = _dense_alignment(source, candidate)
        if reading is None:
            return _UNRESOLVED
        resolved = _dense_alignment_to_values(source, candidate, reading)
        return _UNRESOLVED if resolved is None else resolved
    return other


def _elementwise_binary_handler(func, args, kwargs):
    r"""Dispatch handler for elementwise binary ops on packed _values."""
    if not _is_scalar_binary_overload(func):
        return _binary_op_maybe_tensor(args[0], args[1], func, *args[2:], _native_owner=True, **kwargs)

    from .nested_tensor import NestedTensor

    lhs, rhs = args[0], args[1]
    extra = args[2:]
    if isinstance(lhs, NestedTensor):
        resolved = _resolve_other(lhs, rhs, func)
        return lhs._packed_like_unchecked(func(lhs.values(), resolved, *extra, **kwargs))
    resolved = _resolve_other(rhs, lhs, func)
    return rhs._packed_like_unchecked(func(resolved, rhs.values(), *extra, **kwargs))


# ---------------------------------------------------------------------------
# Elementwise unary ops — apply directly to _values
# ---------------------------------------------------------------------------


def _elementwise_unary_handler(func, args, kwargs):
    r"""Dispatch handler for elementwise unary ops applied to _values."""
    source = args[0]
    return source._packed_like_unchecked(func(source.values(), *args[1:], **kwargs))


# ---------------------------------------------------------------------------
# Global reductions — reduce all of _values to a scalar (no dim argument)
# ---------------------------------------------------------------------------

ATEN_GLOBAL_REDUCTION_OPS = [
    aten.sum.default,
    aten.any.default,
    aten.all.default,
    aten._is_all_true.default,
    aten._is_any_true.default,
    aten.mean.default,
    aten.max.default,
    aten.min.default,
    aten.median.default,
    aten.nanmedian.default,
]


def _global_reduction_handler(func, args, kwargs):
    r"""Dispatch handler for global reductions (sum, mean, etc.) over all _values."""
    source = args[0]
    return func(source.values(), **kwargs)


def _extract_dim_keepdim(args, kwargs, default_dim):
    r"""Parse (source, dim, keepdim) from aten dispatch args/kwargs."""
    source = args[0]
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_keepdim = kwargs.pop("keepdim", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError("got multiple values for argument 'dim'")
        dim_arg = args[1]
    else:
        dim_arg = default_dim if kw_dim is _MISSING else kw_dim
    if len(args) > 2:
        if kw_keepdim is not _MISSING:
            raise TypeError("got multiple values for argument 'keepdim'")
        keepdim = args[2]
    else:
        keepdim = False if kw_keepdim is _MISSING else kw_keepdim
    return source, _parse_dims_arg(dim_arg), keepdim


def _dim_reduction_dispatch(func, source, dims, keepdim, kwargs, *, ragged_fill, keepdim_kw=False, none_dim):
    r"""
    Shared dispatch for single-value reductions and paired statistics.

    Args:
        ragged_fill: Fill value for fallback padded ragged-dim-0 path, or ``None`` for per-element fallback.
        keepdim_kw: If True, pass keepdim as keyword arg (for std/var correction schema).
        none_dim: What to pass as the dim argument for "reduce all elements" calls.
            ``None`` for ops like sum/mean, ``[]`` for ops like amax/amin.

    Branch structure:
    1. ``len(dims) == 0`` → global reduction on packed ``_values``
    2. ``len(dims) > 1`` → multi-dim: packed fast path on static dims, padded or fallback for ragged
    3. ``dim == batch_dim`` → stack per-element reductions
    4. single ragged dim → segment reduce when supported, otherwise padded/fallback
    5. ``dim_adj > 0`` (static) → apply directly to packed ``_values``
    """

    def _call(values_or_padded, dim_arg, kd):
        if keepdim_kw:
            return func(values_or_padded, dim_arg, keepdim=kd, **kwargs)
        return func(values_or_padded, dim_arg, kd, **kwargs)

    def _fallback(dim_arg, kd):
        if keepdim_kw:
            kwargs["keepdim"] = kd
            return per_element_fallback(func, (source, dim_arg), kwargs)
        return per_element_fallback(func, (source, dim_arg, kd), kwargs)

    paired = func in (aten.var_mean.correction, aten.std_mean.correction)
    if len(dims) == 0:
        if paired:
            return _reduce_none_pair(source, func, keepdim=keepdim, **kwargs)
        return _call(source.values(), none_dim, keepdim)

    for dim in dims:
        if dim < -source.dim() or dim >= source.dim():
            raise IndexError("Dimension out of range")
    normalized_dims = tuple(int(_normalize_dim(dim, source.dim())) for dim in dims)
    if len(set(normalized_dims)) != len(normalized_dims):
        raise RuntimeError("a reduction dimension appears multiple times in the list of dims")
    batch_dim = _get_batch_dim(source)
    if len(normalized_dims) > 1 and batch_dim in normalized_dims:
        selected = tuple(_translate_dim(source, dim) for dim in normalized_dims if dim != batch_dim)
        if all(dim in selected for dim in source._ragged_dims):
            # Once the sample axis and every ragged axis are reduced, the
            # packed leading axis is precisely their joint coordinate set.
            # This also serves reductions inside a vmap over a static axis.
            values_dims = [0, *(1 + source._static_dims.index(dim) for dim in selected if dim in source._static_dims)]
            output = _call(source.values(), values_dims, False)
            remaining = tuple(dim for dim in source._static_dims if dim not in selected)
            logical_order = tuple(remaining.index(dim) for dim in sorted(remaining))

            def restore_joint(value):
                if logical_order != tuple(range(len(remaining))):
                    value = value.permute(logical_order)
                if keepdim:
                    shape = tuple(1 if dim in normalized_dims else source.size(dim) for dim in range(source.dim()))
                    value = value.reshape(shape)
                return value

            return tuple(restore_joint(part) for part in output) if paired else restore_joint(output)

    if func in (aten.sum.dim_IntList, aten.nansum.default, aten.nanmean.default, aten.logsumexp.default):
        for dim in dims:
            if dim < -source.dim() or dim >= source.dim():
                raise IndexError("Dimension out of range")
        normalized_dims = tuple(_normalize_dim(dim, source.dim()) for dim in dims)
        per_element_global = len(normalized_dims) == 1 and normalized_dims[0] == batch_dim
        if per_element_global:
            dims_adj = tuple(range(source._physical_shape.size(1)))
        elif batch_dim not in normalized_dims:
            dims_adj = _translate_dims(source, normalized_dims)
        else:
            dims_adj = None
        if dims_adj is not None and (per_element_global or any(dim in source._varying_dims for dim in dims_adj)):
            if func is aten.logsumexp.default:
                output = _packed_logsumexp_reduction(source, dims_adj, False if per_element_global else keepdim)
            else:
                output = _packed_additive_reduction(
                    func, source, dims_adj, False if per_element_global else keepdim, **kwargs
                )
            return output.unsqueeze(batch_dim) if per_element_global and keepdim else output

    if paired or func in (aten.var.correction, aten.std.correction):
        per_sample = normalized_dims == (batch_dim,)
        if per_sample or batch_dim not in normalized_dims:
            dims_adj = (
                tuple(range(source._physical_shape.size(1))) if per_sample else _translate_dims(source, normalized_dims)
            )
            if per_sample or any(dim in source._varying_dims for dim in dims_adj):
                statistic, mean = _packed_stats_reduction(
                    source,
                    dims_adj,
                    False if per_sample else keepdim,
                    correction=kwargs.get("correction"),
                    std=func in (aten.std.correction, aten.std_mean.correction),
                )
                if per_sample and keepdim:
                    statistic = statistic.unsqueeze(batch_dim)
                    mean = mean.unsqueeze(batch_dim)
                return (statistic, mean) if paired else statistic
            if paired:
                values_dims = [1 + source._static_dims.index(dim) for dim in dims_adj]
                pair = _call(source.values(), values_dims, keepdim)
                return tuple(_reduce_non_ragged_packed_dims(source, part, dims_adj, keepdim) for part in pair)

    if func is aten.mean.dim:
        for dim in dims:
            if dim < -source.dim() or dim >= source.dim():
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [{-source.dim()}, "
                    f"{source.dim() - 1}], but got {dim})"
                )
        normalized_dims = tuple(_normalize_dim(dim, source.dim()) for dim in dims)
        if len(normalized_dims) == 1 and normalized_dims[0] == batch_dim:
            reduced = _packed_mean_reduction(source, range(source._physical_shape.size(1)), False, **kwargs)
            return reduced.unsqueeze(batch_dim) if keepdim else reduced
        if batch_dim not in normalized_dims:
            dims_adj = _translate_dims(source, normalized_dims)
            if any(dim in source._varying_dims for dim in dims_adj):
                return _packed_mean_reduction(source, dims_adj, keepdim, **kwargs)

    if func in (aten.amax.default, aten.amin.default):
        for dim in dims:
            if dim < -source.dim() or dim >= source.dim():
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [{-source.dim()}, "
                    f"{source.dim() - 1}], but got {dim})"
                )
        normalized_dims = tuple(_normalize_dim(dim, source.dim()) for dim in dims)
        if len(normalized_dims) == 1 and normalized_dims[0] == batch_dim:
            reduced = _packed_extrema_reduction(func, source, range(source._physical_shape.size(1)), False)
            return reduced.unsqueeze(batch_dim) if keepdim else reduced
        if batch_dim not in normalized_dims:
            dims_adj = _translate_dims(source, normalized_dims)
            if any(dim in source._varying_dims for dim in dims_adj):
                return _packed_extrema_reduction(func, source, dims_adj, keepdim)

    if len(dims) > 1:
        try:
            dims_adj = _translate_dims(source, dims)
        except ValueError as exc:
            raise NotImplementedError(f"NestedTensor: {func} with dim={dims} is not supported") from exc
        values_dims = tuple(_physical_to_values_dim(source, dim_i) for dim_i in dims_adj)
        if all(dim_i is not None for dim_i in values_dims):
            return _reduce_non_ragged_packed_dims(
                source,
                _call(source.values(), [int(dim_i) for dim_i in values_dims], keepdim),
                dims_adj,
                keepdim,
            )
        if not _is_packed_identity(source) or source._ragged_rank > 1:
            return _fallback(list(dims_adj), keepdim)
        if ragged_fill is not None and 0 in dims_adj:
            padded, _, _, _, _, _ = _packed_to_padded(source, fill_value=ragged_fill)
            # Padded has shape [B, max_len, ...], so element dim d maps to padded dim d+1
            padded_dims = [dim_i + 1 for dim_i in dims_adj]
            output = _call(padded, padded_dims, keepdim)
            return _restore_multi_dim_batch_dim(source, output, dims_adj, keepdim)
        return _fallback(list(dims_adj), keepdim)

    dim = _normalize_dim(dims[0], source.dim())
    if dim == batch_dim:
        boolean_reduced = _packed_boolean_batch_reduction(func, source, keepdim)
        if boolean_reduced is not None:
            return boolean_reduced
        reduced = torch.stack([_call(t, none_dim, False) for t in source._storage])
        if keepdim:
            return reduced.unsqueeze(batch_dim)
        return reduced

    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is not None:
        return _reduce_non_ragged_packed(
            source,
            _call(source.values(), [values_dim], keepdim),
            dim_adj,
            keepdim,
        )
    boolean_reduced = _packed_boolean_ragged_reduction(func, source, dim_adj, keepdim)
    if boolean_reduced is not None:
        return boolean_reduced
    numeric_reduced = _packed_numeric_ragged_reduction(func, source, dim_adj, keepdim, kwargs)
    if numeric_reduced is not None:
        return numeric_reduced
    if source._ragged_rank > 1:
        # Multiple ragged levels collapse into one packed dim in ``_values``, so a per-element dim index no
        # longer maps onto the packed layout; reduce per element, where each item still carries its full rank.
        return _fallback([dim_adj], keepdim)
    segment_reduced = _segment_reduce_ragged_dim(func, source, dim_adj, keepdim, kwargs)
    if segment_reduced is not None:
        return segment_reduced

    if not _is_packed_identity(source):
        if dim_adj in source._varying_dims:
            reduced = torch.stack([_call(t, [dim_adj], False) for t in source._unpack()])
            if keepdim:
                reduced = reduced.unsqueeze(dim)
            return reduced
        return _fallback([dim_adj], keepdim)
    if dim_adj == 0:
        if ragged_fill is None:
            # Reducing the variable-length dim always produces uniform elements.
            # Stack into a regular tensor rather than returning an NT.
            reduced = torch.stack([_call(t, [0], False) for t in source._storage])
            if keepdim:
                reduced = reduced.unsqueeze(dim)
            return reduced
        padded, _, _, _, _, _ = _packed_to_padded(source, fill_value=ragged_fill)
        output = _call(padded, [1], keepdim)
        return _restore_segment_batch_dim(source, output, dim_adj, keepdim)

    return _reduce_non_ragged_packed(source, _call(source.values(), [dim_adj], keepdim), dim_adj, keepdim)


@NestedTensorAtenRegistry.implement(aten.any.dim, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.any.dims, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.all.dim, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.all.dims, compile_safe=True)
def boolean_dim_reduction(func, args, kwargs):
    r"""Handle ``any`` and ``all`` dimension reductions on packed values."""
    source, dims, keepdim = _extract_dim_keepdim(args, kwargs, None)
    is_any = func in (aten.any.dim, aten.any.dims)
    packed_func = aten.any.dims if is_any else aten.all.dims
    return _dim_reduction_dispatch(
        packed_func,
        source,
        dims,
        keepdim,
        kwargs,
        ragged_fill=not is_any,
        none_dim=None,
    )


@NestedTensorAtenRegistry.implement(aten.argmax.default, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.argmin.default, compile_safe=True)
def arg_extrema_reduction(func, args, kwargs):
    r"""Handle ``argmax/argmin`` for per-element global or dim reductions."""
    source, dims, keepdim = _extract_dim_keepdim(args, kwargs, None)
    largest = func is aten.argmax.default
    values = source.values()
    if values.dtype == torch.bool or values.dtype.is_complex:
        # Preserve native arg extrema dtype errors instead of inheriting the
        # broader max/min dtype support of the shared index-selection kernel.
        return func(values.reshape(-1), 0, False, **kwargs)

    if not dims:
        output = _packed_max_min_reduction(
            source, range(source._physical_shape.size(1)), False, largest=largest, return_values=False
        )
        if keepdim:
            output = output.unsqueeze(_get_batch_dim(source))
        return output

    if dims[0] < -source.dim() or dims[0] >= source.dim():
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dims[0], source.dim())
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        output = _packed_max_min_reduction(
            source, range(source._physical_shape.size(1)), False, largest=largest, return_values=False
        )
        if keepdim:
            output = output.unsqueeze(batch_dim)
        return output

    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        return _packed_max_min_reduction(source, (dim_adj,), keepdim, largest=largest, return_values=False)

    out_values = func(source.values(), values_dim, keepdim, **kwargs)
    return _reduce_non_ragged_packed(source, out_values, dim_adj, keepdim)


@NestedTensorAtenRegistry.implement(aten.prod.default, compile_safe=True)
def prod_global_reduction(func, args, kwargs):
    r"""Reduce all true packed values with native product dtype and gradient semantics."""
    return func(args[0].values(), **kwargs)


@NestedTensorAtenRegistry.implement(aten.prod.dim_int, compile_safe=True)
def prod_dim_reduction(func, args, kwargs):
    r"""Reduce a logical product axis directly in static values or packed row groups."""
    source, dims, keepdim = _extract_dim_keepdim(args, kwargs, _MISSING)
    if not dims:
        raise TypeError("missing required argument 'dim'")
    dim = dims[0]
    if dim < -source.dim() or dim >= source.dim():
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dim, source.dim())
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        output = _packed_prod_reduction(source, range(source._physical_shape.size(1)), False, **kwargs)
        return output.unsqueeze(batch_dim) if keepdim else output
    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        return _packed_prod_reduction(source, (dim_adj,), keepdim, **kwargs)
    output = func(source.values(), values_dim, keepdim, **kwargs)
    return _reduce_non_ragged_packed(source, output, dim_adj, keepdim)


@NestedTensorAtenRegistry.implement(aten.count_nonzero.default, compile_safe=True)
def count_nonzero_default(func, args, kwargs):
    r"""Share public count semantics with the native optional-axis overload."""
    from .torch_functions import count_nonzero

    dim = args[1] if len(args) > 1 else kwargs.get("dim")
    return count_nonzero(args[0], dim=dim)


@NestedTensorAtenRegistry.implement(aten.count_nonzero.dim_IntList, compile_safe=True)
def count_nonzero_dim_reduction(func, args, kwargs):
    r"""Handle ``count_nonzero`` dim reductions on packed values for common dim patterns."""
    source, dims, _ = _extract_dim_keepdim(args, kwargs, ())
    if len(dims) == 0:
        return aten.count_nonzero.default(source.values(), **kwargs)

    for dim in dims:
        if dim < -source.dim() or dim >= source.dim():
            raise IndexError("Dimension out of range")
    normalized_dims = tuple(_normalize_dim(dim, source.dim()) for dim in dims)
    if _get_batch_dim(source) not in normalized_dims:
        dims_adj = _translate_dims(source, normalized_dims)
        if any(dim in source._varying_dims for dim in dims_adj):
            return _packed_additive_reduction(func, source, dims_adj, False)

    if len(dims) > 1:
        dims_adj = _translate_dims(source, dims)
        values_dims = tuple(_physical_to_values_dim(source, dim_i) for dim_i in dims_adj)
        if all(dim_i is not None for dim_i in values_dims):
            out_values = func(source.values(), list(cast(tuple[int, ...], values_dims)), **kwargs)
            return _reduce_non_ragged_packed_dims(source, out_values, dims_adj, keepdim=False)
        if source._ragged_rank <= 1 and 0 in dims_adj and _is_packed_identity(source):
            padded, _, _, _, _, _ = _packed_to_padded(source, fill_value=0)
            padded_dims = [1 + dim_i for dim_i in dims_adj]
            output = func(padded, padded_dims, **kwargs)
            return _restore_multi_dim_batch_dim(source, output, dims_adj, keepdim=False)
        return per_element_fallback(func, (source, list(dims_adj)), kwargs)

    dim = _normalize_dim(dims[0], source.dim())
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        return torch.stack([torch.count_nonzero(t) for t in source._storage])

    dim_adj = _translate_dim(source, dim)
    segment_counts = _segment_count_nonzero_ragged_dim(source, dim_adj)
    if segment_counts is not None:
        return segment_counts

    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        if not _has_single_packed_ragged_dim(source, dim_adj):
            return per_element_fallback(func, (source, [dim_adj]), kwargs)
        padded, _, _, _, _, _ = _packed_to_padded(source, fill_value=0)
        output = func(padded, [1 + dim_adj], **kwargs)
        return _restore_segment_batch_dim(source, output, dim_adj, keepdim=False)

    out_values = func(source.values(), [values_dim], **kwargs)
    return _reduce_non_ragged_packed(source, out_values, dim_adj, keepdim=False)


def _order_stat_pair_reduction(source: NestedTensor, dim: int, keepdim: bool, apply):
    r"""
    Reduce order-statistic ops returning ``(values, indices)``.

    Packed fast paths only apply to static per-element dims. Ragged-dim reductions
    fall back to explicit per-element calls because padding cannot preserve
    order-statistic ranks the way max/min can.
    """
    dim = _normalize_dim(dim, source.dim())
    batch_dim = _get_batch_dim(source)

    if dim == batch_dim:
        values = []
        indices = []
        for tensor in source._storage:
            value, index = apply(tensor.reshape(-1), 0, False)
            values.append(value)
            indices.append(index)
        values_out = torch.stack(values)
        indices_out = torch.stack(indices)
        if keepdim:
            values_out = values_out.unsqueeze(batch_dim)
            indices_out = indices_out.unsqueeze(batch_dim)
        return values_out, indices_out

    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        values = []
        indices = []
        for tensor in source._storage:
            value, index = apply(tensor, dim_adj, keepdim)
            values.append(value)
            indices.append(index)
        return _stack_or_nest(values, source), _stack_or_nest(indices, source)

    values_out, indices_out = apply(source.values(), values_dim, keepdim)
    return (
        _reduce_non_ragged_packed(source, values_out, dim_adj, keepdim),
        _reduce_non_ragged_packed(source, indices_out, dim_adj, keepdim),
    )


@NestedTensorAtenRegistry.implement(aten.kthvalue.default)
def kthvalue_reduction(func, args, kwargs):
    r"""Handle ``kthvalue`` dim reductions on static packed dims."""
    source = args[0]
    kw_k = kwargs.pop("k", _MISSING)
    if len(args) > 1:
        if kw_k is not _MISSING:
            raise TypeError("got multiple values for argument 'k'")
        k = args[1]
    else:
        k = kw_k
    if k is _MISSING:
        raise TypeError("missing required argument 'k'")
    # Shift args so _extract_dim_keepdim sees (source, dim, keepdim) starting at args[2]
    _, dims, keepdim = _extract_dim_keepdim((source, *args[2:]), kwargs, -1)
    dim = dims[0] if dims else -1
    return _order_stat_pair_reduction(source, dim, keepdim, lambda t, d, kd: func(t, k, d, kd, **kwargs))


def _order_stat_dim_handler(func, args, kwargs, default_dim):
    r"""Shared handler for order-stat pair reductions (median, nanmedian, mode)."""
    source, dims, keepdim = _extract_dim_keepdim(args, kwargs, default_dim)
    if default_dim is _MISSING and not dims:
        raise TypeError("missing required argument 'dim'")
    dim = dims[0] if dims else default_dim
    return _order_stat_pair_reduction(source, dim, keepdim, lambda t, d, kd: func(t, d, kd, **kwargs))


@NestedTensorAtenRegistry.implement(aten.linalg_vector_norm.default)
def linalg_vector_norm(func, args, kwargs):
    r"""Handle vector-norm cases for NestedTensor with packed fast paths where semantics stay exact."""
    source = args[0]
    kw_ord = kwargs.pop("ord", _MISSING)
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_keepdim = kwargs.pop("keepdim", _MISSING)
    kw_dtype = kwargs.pop("dtype", _MISSING)
    if len(args) > 1:
        if kw_ord is not _MISSING:
            raise TypeError("got multiple values for argument 'ord'")
        ord_value = args[1]
    else:
        ord_value = 2 if kw_ord is _MISSING else kw_ord
    if len(args) > 2:
        if kw_dim is not _MISSING:
            raise TypeError("got multiple values for argument 'dim'")
        dim_arg = args[2]
    else:
        dim_arg = None if kw_dim is _MISSING else kw_dim
    if len(args) > 3:
        if kw_keepdim is not _MISSING:
            raise TypeError("got multiple values for argument 'keepdim'")
        keepdim = args[3]
    else:
        keepdim = False if kw_keepdim is _MISSING else kw_keepdim
    if len(args) > 4:
        if kw_dtype is not _MISSING:
            raise TypeError("got multiple values for argument 'dtype'")
        dtype = args[4]
    else:
        dtype = None if kw_dtype is _MISSING else kw_dtype

    if source._physical_shape.size(1) == 0:
        raise NotImplementedError(f"NestedTensor: {func} falls back for scalar elements")
    dims = _parse_dims_arg(dim_arg)
    if len(dims) == 0:
        if not _vector_norm_zero_padding_safe(ord_value):
            return per_element_fallback(
                func,
                (source, ord_value, None, keepdim),
                {"dtype": dtype, **kwargs},
            )
        segment_norm = _segment_vector_norm_ragged_dim(source, ord_value, None, keepdim, dtype=dtype)
        if segment_norm is not None:
            return segment_norm
        padded, _, _, _, _, _ = _packed_to_padded(source, fill_value=0)
        reduce_dims = list(range(1, padded.dim()))
        out_values = func(padded, ord_value, reduce_dims, keepdim, dtype=dtype, **kwargs)
        return _from_uniform_batched_output(source, out_values)

    if len(dims) != 1:
        raise NotImplementedError(f"NestedTensor: {func} only handles a single logical dimension")

    dim = _normalize_dim(dims[0], source.dim())
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        raise ValueError("linalg.norm along the batch dimension is not supported for NestedTensor.")

    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        if _vector_norm_zero_padding_safe(ord_value):
            segment_norm = _segment_vector_norm_ragged_dim(source, ord_value, dim_adj, keepdim, dtype=dtype)
            if segment_norm is not None:
                return segment_norm
            if _has_single_packed_ragged_dim(source, dim_adj):
                padded, _, _, _, _, _ = _packed_to_padded(source, fill_value=0)
                out_values = func(padded, ord_value, [1 + dim_adj], keepdim, dtype=dtype, **kwargs)
                return _from_uniform_batched_output(source, out_values)
        return per_element_fallback(
            func,
            (source, ord_value, [dim_adj], keepdim),
            {"dtype": dtype, **kwargs},
        )

    out_values = func(source.values(), ord_value, [values_dim], keepdim, dtype=dtype, **kwargs)
    return _reduce_non_ragged_packed(source, out_values, dim_adj, keepdim)


def _parse_dims_arg(dim_arg) -> tuple[int, ...]:
    if dim_arg is None:
        return ()
    if isinstance(dim_arg, int):
        return (dim_arg,)
    return tuple(dim_arg)


def _vector_norm_zero_padding_safe(ord_value) -> bool:
    r"""Return whether zero-padding preserves vector-norm semantics on ragged reductions."""
    if ord_value is None:
        return True
    if isinstance(ord_value, bool) or not isinstance(ord_value, (int, float)):
        return False
    ord_float = float(ord_value)
    if math.isnan(ord_float):
        return False
    return ord_float == 0.0 or ord_float > 0.0


@NestedTensorAtenRegistry.implement(aten.max.dim, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.min.dim, compile_safe=True)
def max_min_dim_reduction(func, args, kwargs):
    r"""Handle ``max/min`` dim reductions, returning both values and indices."""
    source, dims, keepdim = _extract_dim_keepdim(args, kwargs, _MISSING)
    if not dims:
        raise TypeError("missing required argument 'dim'")
    if dims[0] < -source.dim() or dims[0] >= source.dim():
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dims[0], source.dim())
    batch_dim = _get_batch_dim(source)
    largest = func is aten.max.dim

    if dim == batch_dim:
        values, indices = _packed_max_min_reduction(
            source, range(source._physical_shape.size(1)), False, largest=largest
        )
        if keepdim:
            values = values.unsqueeze(batch_dim)
            indices = indices.unsqueeze(batch_dim)
        return values, indices

    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        if (
            _batch_size(source) > 0
            and source.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            and _has_single_packed_ragged_dim(source, dim_adj)
        ):
            if _is_compiling() or _is_fake_tensor(source._physical_shape):
                torch._assert_async(
                    torch.all(source._physical_shape[:, dim_adj] > 0),
                    "max/min(): Expected reduction dim to have non-zero size.",
                )
            reduced = _segment_max_min_ragged_dim(source, dim_adj, keepdim, largest=largest)
            if reduced is not None:
                return reduced
        return _packed_max_min_reduction(source, (dim_adj,), keepdim, largest=largest)

    values, indices = func(source.values(), values_dim, keepdim, **kwargs)
    return (
        _reduce_non_ragged_packed(source, values, dim_adj, keepdim),
        _reduce_non_ragged_packed(source, indices, dim_adj, keepdim),
    )


@NestedTensorAtenRegistry.implement(aten.aminmax.default, compile_safe=True)
def aminmax_reduction(func, args, kwargs):
    r"""Compute extrema pairs with native global and static-axis reductions."""
    source = args[0]
    dim = kwargs.pop("dim", None)
    keepdim = kwargs.pop("keepdim", False)
    if dim is None:
        minimum, maximum = func(source.values(), dim=None, keepdim=False, **kwargs)
        if keepdim:
            shape = (1,) * source.dim()
            minimum, maximum = minimum.reshape(shape), maximum.reshape(shape)
        return minimum, maximum
    if dim < -source.dim() or dim >= source.dim():
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dim, source.dim())
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        minimum, maximum = _packed_aminmax_reduction(source, range(source._physical_shape.size(1)), False)
        if keepdim:
            minimum, maximum = minimum.unsqueeze(batch_dim), maximum.unsqueeze(batch_dim)
        return minimum, maximum
    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        return _packed_aminmax_reduction(source, (dim_adj,), keepdim)
    minimum, maximum = func(source.values(), dim=values_dim, keepdim=keepdim, **kwargs)
    return (
        _reduce_non_ragged_packed(source, minimum, dim_adj, keepdim),
        _reduce_non_ragged_packed(source, maximum, dim_adj, keepdim),
    )


def _component_magnitude(values: Tensor) -> Tensor:
    """Avoid overflow in the norm of a complex number with two large components."""
    return torch.maximum(values.real.abs(), values.imag.abs()) if values.is_complex() else values.abs()


def _binary_scale(magnitude: Tensor) -> tuple[Tensor, Tensor]:
    """Choose an exact, normal power of two even for subnormal inputs."""
    minimum = int(math.log2(torch.finfo(magnitude.dtype).tiny))
    exponent = (torch.frexp(magnitude).exponent - 1).clamp_min(minimum)
    exponent = torch.where(magnitude == 0, 0, exponent)
    return torch.ldexp(torch.ones_like(magnitude), exponent), exponent


def _wide_reduction_values(values):
    if values.device.type == "mps":
        return _numeric_reduction_values(values, values.dtype, mean=False)
    return values.to(torch.complex128 if values.is_complex() else torch.float64)


def _moment_counts(values, groups, output_size):
    counts = groups.new_zeros((output_size,)).index_add(0, groups, torch.ones_like(groups))
    return counts.to(values.real.dtype).reshape(output_size, *([1] * (values.ndim - 1)))


def _moment_derivative(values, groups, statistic, mean, degrees, std):
    """Derivative of each group's statistic with respect to its members."""
    center = mean.index_select(0, groups)
    # Even the difference of two finite doubles can exceed the dtype range.
    half = (_component_magnitude(values) > torch.finfo(values.real.dtype).max / 2) | (
        _component_magnitude(center) > torch.finfo(values.real.dtype).max / 2
    )
    centered = torch.where(half, values * 0.5 - center * 0.5, values - center)
    if std:
        safe = torch.where(statistic == 0, 1, statistic)
        centered = centered / safe.index_select(0, groups)
        factor = torch.where(statistic == 0, 0, degrees.reciprocal())
    else:
        factor = 2 / degrees
    derivative = centered * factor.index_select(0, groups)
    return torch.where(half, derivative * 2, derivative)


class _GroupedStats(torch.autograd.Function):
    r"""Compute joint centered moments and preserve native degenerate statistics gradients."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values: Tensor, groups: Tensor, output_size: int, correction, std: bool, scale_input: bool):
        complex_input = values.is_complex()
        if complex_input:
            values = torch.view_as_real(values.resolve_conj())
        counts = _moment_counts(values, groups, output_size)
        if scale_input:
            # Scale real and imaginary components independently. An arbitrarily
            # large constant in one must not erase variation in the other.
            lower = _GroupedExtrema.forward(values, groups, output_size, False)
            upper = _GroupedExtrema.forward(values, groups, output_size, True)
            scale, _ = _binary_scale(torch.maximum(lower.abs(), upper.abs()).nan_to_num())
            origin = lower.clamp_min(0) + upper.clamp_max(0)
            origin = torch.where(torch.isfinite(origin), origin / scale, 0)
            values = values / scale.index_select(0, groups) - origin.index_select(0, groups)
        else:
            # Double covers the squared range of every finite float. Summing
            # directly avoids cancellation against an arbitrary group member.
            origin, scale = 0, 1
        zeros = values.new_zeros((output_size, *values.shape[1:]))
        center = zeros.index_add(0, groups, values) / counts
        mean = (origin + center) * scale
        squares = (values - center.index_select(0, groups)).square()
        variance = zeros.index_add(0, groups, squares) / (counts - float(correction)).clamp_min(0)
        statistic = variance.sqrt() * scale if std else (variance * scale) * scale
        if complex_input:
            mean = torch.view_as_complex(mean)
            if std:
                # hypot(inf, nan) is inf, but a component with undefined
                # variance makes the complex standard deviation undefined.
                norm = torch.hypot(statistic[..., 0], statistic[..., 1])
                statistic = torch.where(statistic.isnan().any(-1), torch.nan, norm)
            else:
                statistic = statistic.sum(-1)
        # Keep both outputs in the accumulation dtype for double backward.
        # In particular the mean VJP must cancel the direct centered term.
        return statistic, mean

    @staticmethod
    def setup_context(ctx, inputs, output):
        values, groups, _, correction, std, _ = inputs
        statistic, mean = output
        ctx.set_materialize_grads(False)
        ctx.correction, ctx.std = correction, std
        ctx.save_for_backward(values, groups, statistic, mean)
        ctx.save_for_forward(values, groups, statistic, mean)

    @staticmethod
    def backward(ctx, grad_statistic, grad_mean):
        values, groups, statistic, mean = ctx.saved_tensors
        counts = _moment_counts(values, groups, mean.shape[0])
        gradient = torch.zeros_like(values)
        if grad_statistic is not None:
            slope = _moment_derivative(values, groups, statistic, mean, counts - float(ctx.correction), ctx.std)
            gradient = slope * grad_statistic.index_select(0, groups)
        if grad_mean is not None:
            gradient = gradient + (grad_mean / counts).index_select(0, groups)
        return gradient, None, None, None, None, None

    @staticmethod
    def jvp(ctx, tangent, *unused):
        values, groups, statistic, mean = ctx.saved_tensors
        counts = _moment_counts(values, groups, mean.shape[0])
        slope = _moment_derivative(values, groups, statistic, mean, counts - float(ctx.correction), ctx.std)
        derivative = torch.zeros_like(statistic).index_add(0, groups, (slope.conj() * tangent).real)
        return derivative, torch.zeros_like(mean).index_add(0, groups, tangent) / counts


def _packed_stats_reduction(source, dims_adj, keepdim, *, correction=None, std=False):
    r"""Reduce joint static/ragged moments with real variance for complex inputs."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    sample = aten.mean.dim(values[:0], [0], False)
    add_values = _numeric_reduction_values(values, sample.dtype, mean=True)
    remaining_ragged, _, offsets, groups, output_size = _packed_reduction_groups(source, dims_adj, device=values.device)
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    remaining_static = tuple(
        dim for dim in range(source._physical_shape.size(1)) if dim not in dims_adj and dim not in remaining_ragged
    )
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *remaining_static)))
    ordered = add_values.permute(order)
    reduction_size = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    contributions = ordered.reshape(ordered.shape[0] * reduction_size, *ordered.shape[1 + len(selected_static) :])
    groups = groups[:, None].expand(-1, reduction_size).reshape(-1)
    # Widen before the autograd boundary so the direct and mean terms of
    # double backward can cancel before rounding to the input dtype.
    wide = _wide_reduction_values(contributions)
    statistic, mean = _GroupedStats.apply(
        wide,
        groups,
        output_size,
        1 if correction is None else correction,
        std,
        wide.dtype == contributions.dtype,
    )
    return (
        _wrap_packed_reduction(source, statistic.to(sample.real.dtype), dims_adj, keepdim, remaining_ragged, offsets),
        _wrap_packed_reduction(source, mean.to(sample.dtype), dims_adj, keepdim, remaining_ragged, offsets),
    )


# ---------------------------------------------------------------------------
# masked_fill — fast path when mask is a NestedTensor with matching packed layout
# ---------------------------------------------------------------------------


def _per_element_numel(source: NestedTensor) -> Tensor:
    r"""Return the number of scalar values contributed by each NestedTensor element."""
    batch_size = _batch_size(source)
    if batch_size == 0:
        return torch.empty((0,), dtype=source._offsets.dtype, device=source._offsets.device)
    if source._physical_shape.numel() == 0:
        return torch.ones((batch_size,), dtype=source._offsets.dtype, device=source._offsets.device)
    return torch.prod(source._physical_shape, dim=1)


def _per_element_true_counts(mask: NestedTensor) -> Tensor:
    r"""Count ``True`` values per element in packed mask storage."""
    if _batch_size(mask) == 0:
        return torch.empty((0,), dtype=torch.long, device=mask.values().device)
    if mask.values().dim() > 1:
        row_counts = mask.values().reshape(mask.values().shape[0], -1).to(dtype=torch.long).sum(dim=1)
    else:
        row_counts = mask.values().to(dtype=torch.long)
    prefix = torch.zeros((row_counts.numel() + 1,), dtype=torch.long, device=row_counts.device)
    prefix[1:] = torch.cumsum(row_counts, dim=0)
    offsets = mask._offsets.to(device=row_counts.device)
    return prefix.index_select(0, offsets[1:]) - prefix.index_select(0, offsets[:-1])


def _masked_scatter_supply_suffices(mask: NestedTensor, source: NestedTensor) -> bool:
    r"""
    Check that every element of ``source`` supplies the scalars its own mask element selects.

    Dense ``masked_scatter`` consumes a prefix of the source and ignores the rest, so a surplus
    is legal and only a shortfall is an error. Fake tensors expose no mask values to count, so
    tracing accepts the packed path and leaves the shortfall to be caught eagerly.
    """
    if _batch_size(mask) != _batch_size(source):
        return False
    if _is_fake_tensor(mask.values()) or _is_fake_tensor(source.values()):
        return True
    source_numel = _per_element_numel(source).to(device=mask.values().device)
    return bool(torch.all(_per_element_true_counts(mask) <= source_numel))


def _masked_scatter_packed_supported(input: NestedTensor, mask: NestedTensor, source: NestedTensor) -> bool:
    r"""
    Check that packed ``masked_scatter`` reads the source in the order dense semantics demand.

    Dense ``masked_scatter`` walks the destination in row-major order and takes the next source
    scalar at every selected position. Packed storage keeps each element contiguous but stores
    it under the packed permutation, so packed order and element row-major order are the same
    sequence only under an identity permutation. Under any other permutation the packed pass
    would hand the right values to the wrong positions and return without complaint.
    """
    if not input._has_same_layout(mask):
        # A broadcast mask is valid per element but not packed-safe: the source stream would
        # need counts from the broadcast mask, not from the stored pre-broadcast values.
        return False
    if not (_is_packed_identity(input) and _is_packed_identity(source)):
        return False
    return _masked_scatter_supply_suffices(mask, source)


def _packed_masked_scatter(input: NestedTensor, mask: NestedTensor, source: NestedTensor) -> Tensor:
    r"""
    Fill ``input``'s selected positions from ``source`` without unpacking either side.

    Each element consumes its own slice of the source, so the position a packed scalar reads
    from is its rank among the selected positions of its *element*: a global running count of
    selected positions, less the count standing at that element's first flat position. Both
    sides being packed, those flat boundaries are just offsets scaled by the static tail.

    The source buffer carries one spare trailing slot so unselected positions have somewhere
    harmless to point; without it an all-``False`` mask or an empty source would index an
    empty buffer.
    """
    from .segmented import align_rows

    values = input.values()
    mask_values = mask.values().to(device=values.device)
    source_values = source.values().to(device=values.device, dtype=values.dtype)
    flat_mask = mask_values.reshape(-1)
    flat_source = source_values.reshape(-1)

    selected = flat_mask.to(torch.long).cumsum(0)
    rank = selected - flat_mask.to(torch.long)
    standing = torch.cat((selected.new_zeros(1), selected))

    offsets = input._offsets.to(device=values.device, dtype=torch.long)
    source_offsets = source._offsets.to(device=values.device, dtype=torch.long)
    element_rank = standing.index_select(0, offsets[:-1] * math.prod(values.shape[1:]))
    element_start = source_offsets[:-1] * math.prod(source_values.shape[1:])

    rows = align_rows(input.packed_batch_indices(device=values.device), mask_values).reshape(-1)
    read = element_start.index_select(0, rows) + rank - element_rank.index_select(0, rows)
    read = torch.where(flat_mask, read, torch.zeros_like(read))
    spare = torch.cat((flat_source, flat_source.new_zeros(1)))
    return torch.where(flat_mask, spare.index_select(0, read), values.reshape(-1)).reshape(values.shape)


def _plain_filled_by_nested_mask(source, mask, value, func, kwargs):
    r"""
    Fill a dense ``source`` by a ragged ``mask``, yielding a ragged result.

    ``__torch_function__`` also dispatches here when only the mask is nested, as in
    ``dense_bias.masked_fill(ragged_mask, -inf)``. Each element becomes
    ``source_element.masked_fill(mask_element, value)``: the source is sliced down to the
    element's ragged extent on the mask's varying dims while broadcast dims stay full, so a
    padded ``(B, H, N, N)`` attention bias filled by a ``(B, 1, N, N)`` ragged mask gives a
    ragged ``(H, n_i, n_i)`` result.
    """
    if not isinstance(source, Tensor) or source.dim() == 0:
        return type(mask)((func(source, element, value, **kwargs) for element in mask._storage), **mask._meta())
    batch_dim = _get_batch_dim(mask)
    if source.size(batch_dim) != _batch_size(mask):
        raise ValueError(
            "NestedTensor batch length mismatch between source and mask: "
            f"source={source.size(batch_dim)}, mask={_batch_size(mask)}"
        )
    varying = {int(dim) for dim in mask._varying_dims}
    results = []
    for index, element in enumerate(mask._storage):
        element_source = source.select(batch_dim, index)
        offset = element_source.dim() - element.dim()
        slices = [slice(None)] * element_source.dim()
        for dim in range(element.dim()):
            extent = int(element.shape[dim])
            if dim in varying or (extent != 1 and extent < int(element_source.shape[offset + dim])):
                slices[offset + dim] = slice(0, extent)
        results.append(func(element_source[tuple(slices)], element, value, **kwargs))
    return type(mask)(results, **mask._meta())


def _packed_masked_fill_supported(source: NestedTensor, mask: NestedTensor) -> bool:
    r"""Return whether ``mask`` broadcasts directly over ``source``'s packed rows."""
    if not source._has_same_structure(mask):
        return False
    if source.values().dim() != mask.values().dim():
        return False

    from torch.fx.experimental.symbolic_shapes import statically_known_true

    return all(
        statically_known_true(mask_size == 1) or statically_known_true(mask_size == source_size)
        for source_size, mask_size in zip(source.values().shape[1:], mask.values().shape[1:])
    )


def _masked_fill_handler(func, args, kwargs):
    r"""Dispatch handler for masked_fill: packed fast path + per-element broadcast fallback."""
    from .nested_tensor import NestedTensor

    source, mask, value = args[0], args[1], args[2]
    if not isinstance(source, NestedTensor) and isinstance(mask, NestedTensor):
        # Exact dense inputs already share the mask's retained coordinate frame.
        aligned = mask._maybe_exact_shape_nested_like(source)
        if aligned is None:
            return _plain_filled_by_nested_mask(source, mask, value, func, kwargs)
        source = aligned
    if isinstance(mask, NestedTensor) and _packed_masked_fill_supported(source, mask):
        return source._packed_like_unchecked(func(source.values(), mask.values(), value, **kwargs))
    aligned = source._maybe_exact_shape_nested_like(mask)
    if aligned is not None:
        mask = aligned
    if isinstance(mask, NestedTensor):
        if _batch_size(source) != _batch_size(mask):
            raise ValueError(
                "NestedTensor batch length mismatch between input and mask: "
                f"input={_batch_size(source)}, mask={_batch_size(mask)}"
            )
        return type(source)(
            (func(t, m, value, **kwargs) for t, m in zip(source._storage, mask._storage)),
            **source._meta(),
        )
    if not isinstance(mask, Tensor):
        mask = torch.as_tensor(mask, dtype=torch.bool, device=source.values().device)
    padded = source.tensor
    filled = func(padded, mask.to(device=padded.device), value, **kwargs)
    return source.nested_like(filled)


@NestedTensorAtenRegistry.implement(aten.masked_select.default)
def masked_select(func, args, kwargs):
    r"""Dispatch handler for masked_select with exact-shape matching-offset masks."""
    from .nested_tensor import NestedTensor

    source, mask = args[0], args[1]

    aligned_mask = source._maybe_exact_shape_nested_like(mask)
    if aligned_mask is not None:
        mask = aligned_mask

    if not isinstance(mask, NestedTensor):
        raise NotImplementedError(f"NestedTensor: {func} requires NestedTensor mask")
    if _batch_size(source) != _batch_size(mask):
        raise ValueError(
            "NestedTensor batch length mismatch between input and mask: "
            f"input={_batch_size(source)}, mask={_batch_size(mask)}"
        )
    if _is_fake_tensor(source.values()) or _is_fake_tensor(mask.values()):
        raise NotImplementedError(f"NestedTensor: {func} requires concrete mask values")
    if not source._has_same_layout(mask):
        # Broadcasted masks are valid per element, but packed masked_select needs the exact
        # per-element True-counts from the stored mask to rebuild output boundaries.
        raise NotImplementedError(f"NestedTensor: {func} requires exact-shape masks with matching packed layout")

    mask_values = mask.values()
    if mask_values.device != source.values().device:
        mask_values = mask_values.to(device=source.values().device)
    out_values = func(source.values(), mask_values, **kwargs)
    counts = _per_element_true_counts(mask).to(device=source._offsets.device, dtype=source._offsets.dtype)
    out_offsets = torch.empty((counts.numel() + 1,), dtype=source._offsets.dtype, device=source._offsets.device)
    out_offsets[0] = 0
    if counts.numel() > 0:
        out_offsets[1:] = torch.cumsum(counts, dim=0)
    out_shape = counts.unsqueeze(1)
    return type(source)._from_packed_raw(
        out_values,
        out_offsets,
        out_shape,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        validate=False,
    )


@NestedTensorAtenRegistry.implement(aten.nonzero.default)
def nonzero(func, args, kwargs):
    r"""Dispatch handler for ``nonzero(as_tuple=False)`` on non-flattened packed layouts."""
    source = args[0]
    batch_size = _batch_size(source)
    if batch_size == 0:
        from .nested_tensor import NestedTensor

        return NestedTensor([], device=source.device, dtype=torch.long, **source._meta(include_dtype=False))
    if _is_fake_tensor(source.values()):
        raise NotImplementedError(f"NestedTensor: {func} requires concrete values")
    if source._physical_shape.size(1) > 1 and source.values().dim() == 1:
        # Flattened 1-D packing loses the per-dimension coordinate structure needed by
        # nonzero. Keep those cases on the explicit per-element path instead.
        raise NotImplementedError(f"NestedTensor: {func} requires non-flattened packed storage")

    packed_indices = func(source.values(), **kwargs)
    input_ndim = source._physical_shape.size(1)
    if input_ndim == 0:
        batch_idx = packed_indices[:, 0]
        out_values = packed_indices[:, :0]
    else:
        batch_idx, local_idx0 = source._packed_batch_local_indices(
            packed_indices[:, 0],
            device=packed_indices.device,
            dtype=packed_indices.dtype,
        )
        out_values = torch.cat((local_idx0.unsqueeze(1), packed_indices[:, 1:]), dim=1)

    counts = torch.bincount(batch_idx, minlength=batch_size)
    counts_cpu = counts.to(device=source._offsets.device, dtype=source._offsets.dtype)
    out_offsets = torch.empty((batch_size + 1,), dtype=source._offsets.dtype, device=source._offsets.device)
    out_offsets[0] = 0
    out_offsets[1:] = torch.cumsum(counts_cpu, dim=0)
    rank_col = source._physical_shape.new_full((batch_size, 1), input_ndim)
    out_shape = torch.cat((counts_cpu.unsqueeze(1), rank_col), dim=1)
    return type(source)._from_packed_raw(
        out_values,
        out_offsets,
        out_shape,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        validate=False,
    )


def _masked_scatter_handler(func, args, kwargs):
    r"""Dispatch handler for masked_scatter, reading the source stream in packed order."""
    from .nested_tensor import NestedTensor

    input_tensor, mask, source = args[0], args[1], args[2]
    if kwargs:
        raise TypeError(f"NestedTensor: {func} got unexpected arguments {kwargs!r}")

    aligned_mask = input_tensor._maybe_exact_shape_nested_like(mask)
    if aligned_mask is not None:
        mask = aligned_mask
    aligned_source = input_tensor._maybe_exact_shape_nested_like(source)
    if aligned_source is not None:
        source = aligned_source

    if not isinstance(mask, NestedTensor) or not isinstance(source, NestedTensor):
        raise NotImplementedError(f"NestedTensor: {func} requires NestedTensor mask and source")
    if _batch_size(input_tensor) != _batch_size(mask):
        raise ValueError(
            "NestedTensor batch length mismatch between input and mask: "
            f"input={_batch_size(input_tensor)}, mask={_batch_size(mask)}"
        )
    if _batch_size(input_tensor) != _batch_size(source):
        raise ValueError(
            "NestedTensor batch length mismatch between input and source: "
            f"input={_batch_size(input_tensor)}, source={_batch_size(source)}"
        )
    if not _masked_scatter_packed_supported(input_tensor, mask, source):
        raise NotImplementedError(
            f"NestedTensor: {func} requires an exact-shape mask, an identity packed layout, "
            "and a source that supplies every position its own mask element selects"
        )
    return input_tensor._packed_like_unchecked(_packed_masked_scatter(input_tensor, mask, source))


# ---------------------------------------------------------------------------
# In-place ops that operate directly on _values
# ---------------------------------------------------------------------------


def _mutate_packed_values(source, func, args, kwargs):
    r"""Mutate storage below autograd while keeping its leaf and version checks."""
    from .nested_tensor import NestedTensor

    values = source._packed_values
    with torch._C.DisableTorchFunctionSubclass():
        owner = source._base
    checked_values = owner._packed_values if isinstance(owner, NestedTensor) else values
    if torch.is_grad_enabled() and checked_values.requires_grad:
        base = checked_values._base
        if checked_values.is_leaf:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        if (
            base is not None
            and torch._C._autograd._get_creation_meta(checked_values)
            == torch._C._autograd.CreationMeta.MULTI_OUTPUT_NODE
        ):
            raise RuntimeError("a view created by a function that returns multiple views cannot be modified inplace.")
        if (
            base is not None
            and torch._C._autograd._get_creation_meta(checked_values)
            == torch._C._autograd.CreationMeta.IN_CUSTOM_FUNCTION
        ):
            raise RuntimeError("a view created inside a custom Function cannot be modified inplace")
        if base is not None and base.is_leaf and base.requires_grad:
            raise RuntimeError("a view of a leaf Variable that requires grad is being used in an in-place operation.")
    from .nested_tensor import _record_native_rebase

    _record_native_rebase(source, args)
    func(values, *args, **kwargs)
    # The outer dispatcher marks the wrapper. Also mark packed writes in
    # tracing/reconstruction paths that cannot share its counter; an extra
    # increment is harmless when the ordinary eager counters already match.
    torch.autograd.graph.increment_version(values)
    source._invalidate_transient_caches()
    return source


@NestedTensorAtenRegistry.implement(aten.copy_.default)
def copy(func, args, kwargs):
    r"""In-place copy from src to dest, using packed ``_values`` only for exact layout matches."""
    from .nested_tensor import NestedTensor

    dest, src = args[0], args[1]
    if isinstance(src, NestedTensor) and dest._has_same_layout(src):
        return _mutate_packed_values(dest, func, (src.values(), *args[2:]), kwargs)
    raise NotImplementedError(f"NestedTensor: {func} requires matching packed layout")


# ---------------------------------------------------------------------------
# In-place variants of elementwise ops
# ---------------------------------------------------------------------------
ATEN_INPLACE_UNARY_OPS = [
    aten.zero_.default,
    aten.relu_.default,
    aten.silu_.default,
    aten.mish_.default,
    aten.threshold_.default,
    aten.hardswish_.default,
    aten.hardsigmoid_.default,
    aten.hardtanh_.default,
    aten.leaky_relu_.default,
    aten.elu_.default,
    aten.celu_.default,
    aten.selu_.default,
    aten.sigmoid_.default,
    aten.tanh_.default,
    aten.bernoulli_.float,
    aten.dropout_.default,
    aten.alpha_dropout_.default,
    aten.feature_alpha_dropout_.default,
]


def _inplace_unary_handler(func, args, kwargs):
    r"""Dispatch handler for in-place unary ops applied to _values."""
    source = args[0]
    return _mutate_packed_values(source, func, args[1:], kwargs)


@NestedTensorAtenRegistry.implement(aten.rrelu_with_noise_.default, compile_safe=True)
def rrelu_with_noise_(func, args, kwargs):
    r"""Preserve native RReLU's input mutation and saved noise buffer."""
    from .nested_tensor import NestedTensor

    source, noise = args[:2]
    if not isinstance(noise, NestedTensor) or not source._has_same_layout(noise):
        raise NotImplementedError(f"NestedTensor: {func} requires matching input and noise layouts")
    result = _mutate_packed_values(source, func, (noise._packed_values, *args[2:]), kwargs)
    # Native autograd saves noise before the kernel fills it. Like the dense
    # kernel, do not bump this non-mutable schema argument's shared counter.
    noise._invalidate_transient_caches()
    return result


@NestedTensorAtenRegistry.implement(aten.rrelu_with_noise_backward.default, compile_safe=True)
def rrelu_with_noise_backward(func, args, kwargs):
    r"""Apply native RReLU backward to matching packed payloads."""
    from .nested_tensor import NestedTensor

    sources = [operand for operand in args[:3] if isinstance(operand, NestedTensor)]
    source = sources[0]
    if any(not source._has_same_layout(other) for other in sources[1:]):
        return per_element_fallback(func, args, kwargs)
    values = tuple(operand.values() if isinstance(operand, NestedTensor) else operand for operand in args[:3])
    return source._packed_like_unchecked(func(*values, *args[3:], **kwargs))


ATEN_INPLACE_BINARY_OPS = [
    aten.add_.Tensor,
    aten.add_.Scalar,
    aten.sub_.Tensor,
    aten.sub_.Scalar,
    aten.mul_.Tensor,
    aten.mul_.Scalar,
    aten.div_.Tensor,
    aten.div_.Scalar,
    aten.div_.Tensor_mode,
    aten.div_.Scalar_mode,
    aten.remainder_.Tensor,
    aten.remainder_.Scalar,
    aten.fmod_.Tensor,
    aten.floor_divide_.Tensor,
    aten.pow_.Tensor,
    aten.pow_.Scalar,
    aten.bitwise_and_.Tensor,
    aten.bitwise_or_.Tensor,
    aten.bitwise_xor_.Tensor,
]


def _inplace_binary_handler(func, args, kwargs):
    r"""Dispatch handler for in-place binary ops applied to _values."""
    source = args[0]
    resolved = _resolve_other(source, args[1], func)
    return _mutate_packed_values(source, func, (resolved, *args[2:]), kwargs)


# ---------------------------------------------------------------------------
# Indexing read ops — packed fast paths when index layouts align.
# ---------------------------------------------------------------------------


class _SparsePackedGather(torch.autograd.Function):
    r"""Gather scalar positions while keeping sparse gradients in the source's packed axes."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values, positions):
        return values.reshape(-1).gather(0, positions.reshape(-1)).reshape(positions.shape)

    @staticmethod
    def setup_context(ctx, inputs, output):
        values, positions = inputs
        ctx.shape = values.shape
        ctx.save_for_backward(positions)
        ctx.save_for_forward(positions)

    @staticmethod
    def backward(ctx, gradient):
        # Native gather on flattened values would send a sparse COO tensor
        # through reshape's backward, which only accepts dense gradients.
        (positions,) = ctx.saved_tensors
        indices = torch.stack(torch.unravel_index(positions.reshape(-1), ctx.shape))
        gradient = torch.sparse_coo_tensor(
            indices,
            gradient.reshape(-1),
            ctx.shape,
            check_invariants=torch.sparse.check_sparse_tensor_invariants.is_enabled(),
        )
        return gradient, None

    @staticmethod
    def jvp(ctx, tangent, _):
        (positions,) = ctx.saved_tensors
        return _SparsePackedGather.forward(tangent, positions)


@NestedTensorAtenRegistry.implement(aten.gather.default, compile_safe=True)
def gather(func, args, kwargs):
    r"""Apply ``gather`` with packed fast paths when the index layout matches the source."""
    from .nested_tensor import NestedTensor

    source = args[0]
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_index = kwargs.pop("index", _MISSING)
    kw_sparse_grad = kwargs.pop("sparse_grad", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError("gather() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        if kw_dim is _MISSING:
            raise TypeError("gather() missing required argument 'dim'")
        dim = kw_dim
    if len(args) > 2:
        if kw_index is not _MISSING:
            raise TypeError("gather() got multiple values for argument 'index'")
        index = args[2]
    else:
        if kw_index is _MISSING:
            raise TypeError("gather() missing required argument 'index'")
        index = kw_index
    if len(args) > 3:
        if kw_sparse_grad is not _MISSING:
            raise TypeError("gather() got multiple values for argument 'sparse_grad'")
        sparse_grad = args[3]
    else:
        sparse_grad = False if kw_sparse_grad is _MISSING else kw_sparse_grad

    logical_source = not isinstance(source, NestedTensor)
    if logical_source:
        if not isinstance(index, NestedTensor) or source.dim() != index.dim():
            raise RuntimeError("gather input and index must have the same number of dimensions")
        source = _pack_uniform_logical_dense(index, source, logical_input=sparse_grad)

    if dim < -source.dim() or dim >= source.dim():
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-source.dim()}, {source.dim() - 1}], but got {dim})"
        )
    dim = _normalize_dim(dim, source.dim())
    dim_adj = _translate_non_batch_dim(source, dim, name="gather")

    if isinstance(index, Tensor):
        index_values = index.values() if isinstance(index, NestedTensor) else index
        if index_values.numel() and index_values.dtype != torch.long:
            # Rebasing ragged indices promotes them to the offsets' int64 dtype.
            # Validate the original dtype with native gather first, including
            # whichever integer dtypes this PyTorch version supports. Empty
            # indices deliberately skip native gather's dtype checks.
            func(source.values().new_zeros(1), 0, index_values.new_zeros(1, device=source.values().device))

    if logical_source and sparse_grad:
        positions = _packed_index_positions(source, index, dim_adj, "gather")
        values = source.values()
        values_dim = _packed_static_dim(source, dim_adj)
        if values_dim is None:
            rows = positions // builtins.max(1, math.prod(values.shape[1:]))
            out_values = func(values, 0, rows, sparse_grad=True, **kwargs)
        else:
            batch, local = index._packed_batch_local_indices(device=values.device)
            coordinates = index._packed_varying_coords(batch, local, device=values.device)
            sizes = source._physical_shape.to(device=values.device).index_select(0, batch)
            rows = source.packed_offsets(device=values.device).index_select(0, batch)
            stride = torch.ones_like(rows)
            for axis, coordinate in reversed(tuple(zip(source._ragged_dims, coordinates))):
                rows = rows + coordinate * stride
                stride = stride * sizes[:, axis]
            row_index = rows.reshape(-1, *([1] * (values.dim() - 1))).expand(rows.shape[0], *values.shape[1:])
            selected = func(values, 0, row_index, sparse_grad=True, **kwargs)
            out_values = func(
                selected, values_dim, index.values().to(device=values.device), sparse_grad=False, **kwargs
            )
        return _packed_gather_output(source, index, out_values)

    if isinstance(index, Tensor) and not isinstance(index, NestedTensor):
        if index.dim() == source.dim():
            packed = _logical_batched_gather(source, dim, dim_adj, index, func, sparse_grad, kwargs)
            if packed is not None:
                return packed
        elif sparse_grad and index.dim() == source.dim() - 1:
            # A shared index also needs to address the original packed source.
            # Gathering sparsely from individual row views breaks their backward.
            shared = index.unsqueeze(0).expand(_batch_size(source), *index.shape).movedim(0, _get_batch_dim(source))
            index = _pack_uniform_logical_dense(source, shared.to(device=source.device))

    aligned_index = source._maybe_exact_shape_nested_like(index)
    if aligned_index is not None:
        index = aligned_index

    if isinstance(index, NestedTensor):
        if _batch_size(source) != _batch_size(index):
            raise ValueError(
                "NestedTensor batch length mismatch between input and index: "
                f"input={_batch_size(source)}, index={_batch_size(index)}"
            )

        if _single_ragged_gather_supported(source, index, dim_adj):
            index_values = index.values().to(device=source.values().device)
            packed_index = _segmented_row_index(
                source,
                index_values,
                dim,
                "gather",
                row_batch_indices=index.packed_batch_indices(device=source.values().device),
            )
            out_values = func(source.values(), 0, packed_index, sparse_grad=sparse_grad, **kwargs)
            return _packed_gather_output(source, index, out_values)

        if _multi_ragged_outer_gather_supported(source, index, dim_adj):
            index_values = index.values().to(device=source.values().device)
            packed_index = _segmented_outer_row_index(source, index, index_values, dim, "gather")
            out_values = func(source.values(), 0, packed_index, sparse_grad=sparse_grad, **kwargs)
            return _packed_gather_output(source, index, out_values)

        known_rows = not (_is_compiling() or _is_fake_tensor(source._offsets)) or source._same_row_splits(index)
        if known_rows and source._has_same_structure(index):
            # Gather runs on the packed values, so a per-element dim has to be mapped onto its
            # packed axis: the packed axes are the permuted per-element dims with every ragged dim
            # collapsed into axis 0, so the two numberings agree only under an identity layout. A
            # static dim keeps an axis of its own, whatever its per-element position; a ragged one
            # resolves to a row of the packed buffer, which a read can name outright even where a
            # write cannot, because the index says which row rather than which stride to take.
            values_dim = _packed_static_dim(source, dim_adj)
            if values_dim is not None:
                out_values = func(source.values(), values_dim, index.values(), sparse_grad=sparse_grad, **kwargs)
                return _packed_gather_output(source, index, out_values)
            index_values = index.values().to(device=source.values().device)
            if _packed_inner_ragged_dim(source, dim_adj):
                packed_index = _segmented_row_index(source, index_values, dim, "gather")
                out_values = func(source.values(), 0, packed_index, sparse_grad=sparse_grad, **kwargs)
                return _packed_gather_output(source, index, out_values)
            if _packed_outer_ragged_dim(source, dim_adj):
                packed_index = _segmented_outer_row_index(source, index, index_values, dim, "gather")
                out_values = func(source.values(), 0, packed_index, sparse_grad=sparse_grad, **kwargs)
                return _packed_gather_output(source, index, out_values)

        positions = _packed_index_positions(source, index, dim_adj, "gather")
        if sparse_grad:
            out_values = _SparsePackedGather.apply(source.values(), positions)
            return _packed_gather_output(source, index, out_values)
        out_values = func(source.values().reshape(-1), 0, positions.reshape(-1), sparse_grad=False, **kwargs)
        return _packed_gather_output(source, index, out_values.reshape(index.values().shape))

    if isinstance(index, Tensor) and _shared_index_gather_supported(source, dim_adj, index):
        return _shared_index_gather(source, dim, dim_adj, index, func, sparse_grad, kwargs)

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "aten_functions.gather")
    storage = []
    for tensor in source._storage:
        idx = index
        if isinstance(idx, Tensor) and idx.device != tensor.device:
            idx = idx.to(device=tensor.device)
        storage.append(func(tensor, dim_adj, idx, sparse_grad=sparse_grad, **kwargs))
    return type(source)(storage, **source._meta())


def _single_ragged_gather_supported(source: NestedTensor, index: NestedTensor, dim_adj: int) -> bool:
    r"""Whether one packed ragged axis can be addressed from a different index topology."""
    return (
        source.batch_first == index.batch_first
        and len(source._ragged_dims) == 1
        and source._ragged_dims == index._ragged_dims
        and source._permutation == index._permutation
        and source.values().dim() == index.values().dim()
        and _packed_inner_ragged_dim(source, dim_adj)
    )


@NestedTensorFuncRegistry.implement(aten.gather.default, compile_safe=True)
def gather_public(self, dim, index, *, sparse_grad=False):
    r"""Preserve packed gradients before native gather's dense-only backward allocation."""
    return gather(aten.gather.default, (self, dim, index), {"sparse_grad": sparse_grad})


def _multi_ragged_outer_gather_supported(source: NestedTensor, index: NestedTensor, dim_adj: int) -> bool:
    r"""Whether an index topology can select rows from the outer of two ragged dims."""
    return (
        source.batch_first == index.batch_first
        and source._ragged_dims == index._ragged_dims
        and len(source._ragged_dims) == 2
        and source._permutation == index._permutation
        and source.values().dim() == index.values().dim()
        and _packed_outer_ragged_dim(source, dim_adj)
        and _packed_outer_ragged_dim(index, dim_adj)
    )


def _shared_index_gather_supported(source: NestedTensor, dim_adj: int, index: Tensor) -> bool:
    r"""
    Whether one dense index can be replayed against every sample without unpacking the batch.

    A dense index is not split across the batch: every sample reads the same positions, so the
    result is uniform and each sample contributes the same number of packed rows. That only
    describes a packed buffer while a single ragged level leads the layout, and only while the
    index fits inside the shortest sample -- an index reaching past a segment would be answered
    out of its neighbour instead of raising, so the ranges are checked before the kernel runs.
    """
    ragged_dims = source._ragged_dims
    if len(ragged_dims) != 1 or not _has_single_packed_ragged_dim(source, ragged_dims[0]):
        return False
    rank = int(source._physical_shape.size(1))
    if index.dim() != rank or _batch_size(source) == 0:
        return False
    if _is_fake_tensor(source.values()) or _is_fake_tensor(source._offsets):
        return False
    # Every dim the gather does not read is addressed positionally, so it has to fit the shortest
    # sample: ``gather`` reads the index as given rather than broadcasting it, and a ragged dim
    # that overran would be answered out of the next sample.
    lengths = source._offsets[1:] - source._offsets[:-1]
    sizes = source._physical_shape
    for dim in range(rank):
        if dim == dim_adj:
            continue
        limit = int(lengths.min()) if dim == ragged_dims[0] else int(sizes[:, dim].min())
        if int(index.shape[dim]) > limit:
            return False
    return True


def _shared_index_gather(source: NestedTensor, dim, dim_adj: int, index: Tensor, func, sparse_grad, kwargs):
    r"""Gather every sample with the same dense index, on the packed values."""
    from .segmented import align_rows

    ragged_dim = source._ragged_dims[0]
    batch_size = _batch_size(source)
    count = int(index.shape[ragged_dim])
    offsets = source._offsets.to(device=source.values().device, dtype=torch.long)
    # The index arrives in per-element order; the packed rows enumerate it in permutation order,
    # once per sample.
    packed_index = index.to(device=source.values().device).permute(source._permutation)
    packed_index = (
        packed_index.unsqueeze(0).expand(batch_size, *packed_index.shape).reshape(-1, *packed_index.shape[1:])
    )
    starts = torch.repeat_interleave(offsets[:-1], count, output_size=batch_size * count)

    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        # Only the first ``count`` rows of each sample can be read, so narrow to them and let the
        # kernel run on the static axis it was asked for.
        rows = starts + torch.arange(count, device=starts.device).repeat(batch_size)
        out_values = func(
            source.values().index_select(0, rows), values_dim, packed_index, sparse_grad=sparse_grad, **kwargs
        )
    else:
        lengths = torch.repeat_interleave(offsets[1:] - offsets[:-1], count, output_size=batch_size * count)
        _check_segment_index_bounds(packed_index, lengths, dim, "gather")
        out_values = func(
            source.values(), 0, align_rows(starts, packed_index) + packed_index, sparse_grad=sparse_grad, **kwargs
        )

    element_shape = tuple(int(size) for size in index.shape)
    new_physical_shape = source._physical_shape.new_tensor(element_shape).reshape(1, -1).expand(batch_size, -1).clone()
    return _packed_with_shape(
        source,
        out_values,
        new_physical_shape,
        offsets=torch.arange(batch_size + 1, device=source._offsets.device, dtype=source._offsets.dtype) * count,
        permutation=source._permutation,
        packed_sizes=(count,) * batch_size,
        element_shapes=(element_shape,) * batch_size,
    )


def _pack_uniform_logical_dense(source: NestedTensor, value: Tensor, *, logical_input: bool = False) -> NestedTensor:
    r"""Pack a logical dense batch with its actual uniform per-element extents."""
    logical_input = logical_input and torch.is_grad_enabled() and value.requires_grad
    original = value
    if logical_input:
        value = value.detach()
    batch_dim = _get_batch_dim(source)
    batch_size = int(value.shape[batch_dim])
    element_shape = tuple(int(size) for axis, size in enumerate(value.shape) if axis != batch_dim)
    count = math.prod(element_shape[axis] for axis in source._ragged_dims)
    batch_first = value.movedim(batch_dim, 0).permute(0, *(1 + dim for dim in source._permutation))
    values = batch_first.reshape(batch_size * count, *(element_shape[axis] for axis in source._static_dims))
    physical_shape = source._physical_shape.new_tensor(element_shape).reshape(1, -1).expand(batch_size, -1).clone()
    result = _packed_with_shape(
        source,
        values,
        physical_shape,
        value.shape,
        offsets=torch.arange(batch_size + 1, device=source._offsets.device, dtype=source._offsets.dtype) * count,
        permutation=source._permutation,
        packed_sizes=(count,) * batch_size,
        element_shapes=(element_shape,) * batch_size,
    )
    if logical_input:
        from .nested_tensor import _PackedLikeAutograd, _PackedStructureReference

        return _PackedLikeAutograd.apply(
            original, _PackedStructureReference(result, reuse_wrapper=True, logical_input=True)
        )
    return result


def _logical_batched_gather(source: NestedTensor, dim, dim_adj: int, index: Tensor, func, sparse_grad, kwargs):
    r"""Read a dense index's logical batch axis without replaying it inside each sample."""
    if len(source._ragged_dims) != 1:
        packed = _pack_uniform_logical_dense(source, index.to(device=source.device))
        if packed.values().numel() == 0:
            values = func(source.values(), 0, packed.values(), sparse_grad=sparse_grad, **kwargs)
        else:
            positions = _packed_index_positions(source, packed, dim_adj, "gather", allow_batch_prefix=True)
            if sparse_grad:
                tail_size = math.prod(source.values().shape[1:])
                rows = positions // tail_size
                values_dim = _packed_static_dim(source, dim_adj)
                if values_dim is None:
                    values = func(source.values(), 0, rows, sparse_grad=True, **kwargs)
                else:
                    shape = list(rows.shape)
                    shape[values_dim] = source.values().shape[values_dim]
                    rows = rows.select(values_dim, 0).unsqueeze(values_dim).expand(shape)
                    selected = func(source.values(), 0, rows, sparse_grad=True, **kwargs)
                    values = func(selected, values_dim, packed.values(), sparse_grad=False, **kwargs)
            else:
                values = func(source.values().reshape(-1), 0, positions.reshape(-1), sparse_grad=False, **kwargs)
                values = values.reshape(packed.values().shape)
        return _uniform_logical_from_values(packed, values)
    ragged_dim = source._ragged_dims[0]
    if not _packed_sole_ragged_dim(source, ragged_dim):
        return None
    batch_dim = _get_batch_dim(source)
    batch_size = int(index.shape[batch_dim])
    element_shape = tuple(int(size) for axis, size in enumerate(index.shape) if axis != batch_dim)
    packed = _pack_uniform_logical_dense(source, index.to(device=source.values().device))
    index_values = packed.values()
    count = element_shape[ragged_dim]
    values_dim = _packed_static_dim(source, dim_adj)
    if index_values.numel() == 0:
        # Native gather returns an empty result before checking index extents
        # or dtype. Reading packed values directly also avoids selecting rows
        # that do not exist when an unselected empty axis makes the read empty.
        values = func(
            source.values(), 0 if values_dim is None else values_dim, index_values, sparse_grad=sparse_grad, **kwargs
        )
    else:
        if batch_size > _batch_size(source):
            raise RuntimeError("gather index batch extent exceeds the source batch extent")
        for axis, size in enumerate(element_shape):
            if axis != dim_adj:
                torch._assert_async(
                    torch.all(source._physical_shape[:batch_size, axis] >= size),
                    "gather index size exceeds the source size outside the selected dimension",
                )
        rows = packed.packed_batch_indices(device=source.values().device)
        if values_dim is None:
            rebased = _segmented_row_index(source, index_values, dim, "gather", row_batch_indices=rows)
            values = func(source.values(), 0, rebased, sparse_grad=sparse_grad, **kwargs)
        else:
            starts = source._offsets.to(device=source.values().device).index_select(0, rows)
            local = torch.arange(batch_size * count, device=source.values().device) % count
            read_rows = starts + local
            if sparse_grad:
                # The sparse Jacobian must address the original packed source.
                # An index_select before a sparse gather would receive a sparse
                # gradient, which its backward cannot accumulate. Gather rows
                # sparsely first, then perform the static-axis read with a dense
                # intermediate gradient.
                row_indices = read_rows.reshape(-1, *([1] * (source.values().dim() - 1)))
                row_indices = row_indices.expand(read_rows.shape[0], *source.values().shape[1:])
                selected = func(source.values(), 0, row_indices, sparse_grad=True, **kwargs)
                values = func(selected, values_dim, index_values, sparse_grad=False, **kwargs)
            else:
                values = func(
                    source.values().index_select(0, read_rows), values_dim, index_values, sparse_grad=False, **kwargs
                )
    # A full logical dense index specifies a uniform output shape completely;
    # the result has no remaining ragged axis to wrap. Restore its ordinary
    # logical axis order, including a non-leading configured batch dimension.
    packed_shape = tuple(element_shape[axis] for axis in source._permutation)
    inverse = tuple(source._permutation.index(axis) for axis in range(len(element_shape)))
    return values.reshape(batch_size, *packed_shape).permute(0, *(1 + axis for axis in inverse)).movedim(0, batch_dim)


def _logical_batched_take_along(source: NestedTensor, dim: int, dim_adj: int, index: Tensor) -> Tensor:
    r"""Keep dynamically rebuilt layouts inside one dense tracing boundary."""
    geometry = (
        source._offsets,
        source._physical_shape,
        source._persistent_ragged_offsets(),
        source._permutation,
        source._ragged_dims,
        source._offsets.new_empty((0, *source._logical_shape), dtype=torch.uint8),
        source.batch_first,
    )
    values, offsets, shape, splits, logical_shape, uniform = _logical_batched_take_values(
        source.values(), geometry, index, dim, dim_adj
    )
    if uniform:
        return values
    result = type(source)._from_packed_raw(
        values,
        offsets,
        shape,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims,
        ragged_offsets=splits,
        outer_size=logical_shape,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        validate=False,
        mark_dynamic=False,
    )
    return result._packed_like_unchecked(values, reuse_wrapper=True)


@torch.compiler.allow_in_graph
def _logical_batched_take_values(source_values, geometry, index, dim, dim_adj):
    r"""Build dynamic Tensor metadata before constructing local layout references."""
    from .nested_tensor import NestedTensor

    source_offsets, source_shape, source_splits, permutation, ragged_dims, shape_binding, batch_first = geometry
    logical_shape = shape_binding.shape[1:]
    static_dims = permutation[len(ragged_dims) :]
    if index.dtype != torch.long:
        raise RuntimeError("take_along_dim: indices must have dtype int64")
    index = index.to(device=source_values.device)
    batch_dim = NestedTensor._batch_dim_from_logical_shape(logical_shape, batch_first)
    source_batch = source_shape.size(0)
    broadcast_shape = list(logical_shape)
    broadcast_shape[dim % len(logical_shape)] = 1
    output_shape = tuple(torch.broadcast_shapes(tuple(broadcast_shape), tuple(index.shape)))
    batch_size = output_shape[batch_dim]
    element_shape = tuple(size for axis, size in enumerate(output_shape) if axis != batch_dim)
    index_element_shape = tuple(size for axis, size in enumerate(index.shape) if axis != batch_dim)
    index_shape = source_shape.new_tensor(index_element_shape)
    expanded_source_shape = source_shape.expand(batch_size, -1) if source_batch == 1 else source_shape
    retained = [axis for axis in range(index_shape.numel()) if axis != dim_adj]
    compatible = (expanded_source_shape == index_shape) | (expanded_source_shape == 1) | (index_shape == 1)
    torch._assert_async(compatible[:, retained].all(), "take_along_dim: retained dimensions cannot broadcast")
    uniform = all(axis == dim_adj or index_element_shape[axis] != 1 for axis in ragged_dims)
    if uniform:
        count = math.prod(element_shape[axis] for axis in ragged_dims)
        index_values = index.expand(output_shape).movedim(batch_dim, 0).permute(0, *(axis + 1 for axis in permutation))
        index_values = index_values.reshape(batch_size * count, *(element_shape[axis] for axis in static_dims))
        physical_shape = source_shape.new_tensor(element_shape).reshape(1, -1).expand(batch_size, -1).clone()
        offsets = torch.arange(batch_size + 1, device=source_offsets.device, dtype=source_offsets.dtype) * count
        parent_count = batch_size
        levels = []
        for axis in ragged_dims:
            levels.append(
                torch.arange(parent_count + 1, device=offsets.device, dtype=offsets.dtype) * element_shape[axis]
            )
            parent_count = parent_count * element_shape[axis]
        splits = tuple(levels)
    else:
        physical_shape = torch.where(index_shape == 1, expanded_source_shape, index_shape).clone()
        physical_shape[:, dim_adj] = index_shape[dim_adj]
        counts = physical_shape[:, list(ragged_dims)].prod(1)
        offsets = NestedTensor._offsets_from_sizes(counts)
        rows = _ragged_reduction_size_binding(counts).shape[0]
        batch = torch.repeat_interleave(
            torch.arange(batch_size, device=index.device), counts.to(device=index.device), output_size=rows
        )
        local = torch.arange(rows, device=index.device) - offsets.to(device=index.device)[batch]
        sizes = physical_shape.to(device=index.device).index_select(0, batch)
        coordinates = {}
        for axis in reversed(ragged_dims):
            coordinates[axis] = local.remainder(sizes[:, axis])
            local = torch.div(local, sizes[:, axis], rounding_mode="floor")
        selection = (
            batch,
            *(coordinates[axis] if axis in coordinates else slice(None) for axis in range(physical_shape.size(1))),
        )
        index_values = index.expand(output_shape).movedim(batch_dim, 0)[selection]
        static_order = sorted(static_dims)
        packed_order = (0, *(1 + static_order.index(axis) for axis in static_dims))
        index_values = index_values.permute(packed_order).contiguous()
        splits = _tensor_backed_ragged_offsets(physical_shape, ragged_dims, dtype=offsets.dtype)

    # All data-dependent extents and row splits now have Tensor sources. Only
    # complete references cross the following native packed coordinate calls.
    source = NestedTensor._from_packed_raw(
        source_values.detach(),
        source_offsets,
        source_shape,
        permutation=permutation,
        ragged_dims=ragged_dims,
        ragged_offsets=source_splits,
        outer_size=logical_shape,
        batch_first=batch_first,
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )
    reference = NestedTensor._from_packed_raw(
        index_values,
        offsets,
        physical_shape,
        permutation=permutation,
        ragged_dims=ragged_dims,
        ragged_offsets=splits,
        outer_size=output_shape,
        batch_first=batch_first,
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )
    positions = _packed_index_positions(source, reference, dim_adj, "take_along_dim", broadcast=True)
    values = torch.gather(source_values.reshape(-1), 0, positions.reshape(-1)).reshape(index_values.shape)
    if uniform:
        values = _uniform_logical_from_values(reference, values)
    return values, offsets, physical_shape, splits, output_shape, uniform


def _gather_equivalent_index(source: NestedTensor, index: NestedTensor, dim_adj: int) -> bool:
    r"""
    Whether ``take_along_dim`` along ``dim_adj`` is exactly ``gather`` for these operands.

    ``take_along_dim`` broadcasts its two arguments against each other on every dimension but
    the one it reads, while ``gather`` reads the index as given. They coincide -- and the packed
    gather paths become available -- once nothing else is left to broadcast.
    """
    if source.values().dim() != index.values().dim():
        return False
    if _single_ragged_gather_supported(source, index, dim_adj) or _multi_ragged_outer_gather_supported(
        source, index, dim_adj
    ):
        rank = int(source._physical_shape.size(1))
        if rank != int(index._physical_shape.size(1)):
            return False
        retained_dims = [axis for axis in range(rank) if axis != dim_adj]
        source_shape = source._physical_shape[:, retained_dims]
        index_shape = index._physical_shape[:, retained_dims].to(device=source_shape.device)
        runtime_assert = _is_compiling() or _is_fake_tensor(source_shape) or _is_fake_tensor(index_shape)
        if not type(source)._meta_tensor_equal(
            source_shape,
            index_shape,
            "take_along_dim requires matching sizes outside the selected dimension",
            runtime_assert=runtime_assert,
        ):
            return False
    elif not source._has_same_structure(index):
        return False
    read_axis = _packed_static_dim(source, dim_adj)
    if read_axis is None:
        read_axis = 0
    return all(
        axis == read_axis or size == other
        for axis, (size, other) in enumerate(zip(source.values().shape, index.values().shape))
    )


def _packed_gather_output(source: NestedTensor, index: NestedTensor, out_values: Tensor) -> NestedTensor:
    r"""
    Rebuild the result of a packed gather, which is shaped like the index rather than the source.

    ``gather`` may be handed an index narrower than the source on every dim it does not read, so
    the output takes the index's element shapes. Carrying them across rather than recovering them
    from the physical shape also keeps an empty segment's rank, which trailing-zero trimming drops.
    """
    result = type(source)._from_packed_raw(
        out_values,
        index._offsets,
        index._physical_shape,
        permutation=index._permutation,
        ragged_dims=index._ragged_dims if index._ragged_dims_explicit else None,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=torch.Size(index._logical_shape),
        packed_sizes=index._packed_sizes,
        element_shapes=index._element_shapes,
        ragged_offsets=index._persistent_ragged_offsets(),
        validate=False,
    )
    if torch.is_grad_enabled() and out_values.requires_grad:
        return result._packed_like_unchecked(out_values)
    return result


def _index_write_like(source, dim, index, src, apply_fn, op_name: str):
    r"""Apply index-write ops with a packed fast path for Tensor indices on static per-element dims."""
    from .nested_tensor import NestedTensor

    dim = _normalize_dim(dim, source.dim())
    dim_adj = _translate_non_batch_dim(source, dim, name=op_name)

    aligned_src = source._maybe_exact_shape_nested_like(src)
    if aligned_src is not None:
        src = aligned_src

    if not isinstance(index, Tensor) or isinstance(index, NestedTensor):
        raise NotImplementedError(f"NestedTensor: {op_name} requires a Tensor index")
    if isinstance(src, NestedTensor) and _batch_size(source) != _batch_size(src):
        raise ValueError(
            f"{op_name}: NestedTensor batch length mismatch between input and source: "
            f"input={_batch_size(source)}, source={_batch_size(src)}"
        )

    index_values = index.to(device=source.values().device, dtype=torch.long)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if isinstance(src, NestedTensor) and values_dim is not None and source._has_same_structure(src):
        # As with scatter, packed writes are only safe on static per-element dims.
        # The source layout must share offsets with the destination so row boundaries
        # remain aligned after concatenation.
        src_values = src.values()
        if src_values.device != source.values().device:
            src_values = src_values.to(device=source.values().device)
        return source._packed_like_unchecked(apply_fn(source.values(), values_dim, index_values, src_values))

    storage = []
    if isinstance(src, NestedTensor):
        srcs = src._storage
    else:
        srcs = tuple(src for _ in source._storage)
    for tensor, src_i in zip(source._storage, srcs):
        idx = index
        if idx.device != tensor.device:
            idx = idx.to(device=tensor.device)
        if isinstance(src_i, Tensor) and src_i.device != tensor.device:
            src_i = src_i.to(device=tensor.device)
        storage.append(apply_fn(tensor, dim_adj, idx, src_i))
    return type(source)(storage, **source._meta())


@NestedTensorAtenRegistry.implement(aten.index_add.default)
def index_add(func, args, kwargs):
    r"""Apply ``index_add`` with packed fast paths when the source layout aligns with the input."""
    source, dim, index, src = args[0], args[1], args[2], args[3]
    return _index_write_like(source, dim, index, src, lambda t, d, i, s: func(t, d, i, s, **kwargs), "index_add")


@NestedTensorAtenRegistry.implement(aten.index_copy.default)
def index_copy(func, args, kwargs):
    r"""Apply ``index_copy`` with packed fast paths when the source layout aligns with the input."""
    source, dim, index, src = args[0], args[1], args[2], args[3]
    return _index_write_like(source, dim, index, src, lambda t, d, i, s: func(t, d, i, s, **kwargs), "index_copy")


def _dense_boolean_index_coordinates(source, indices):
    r"""Map a packed boolean mask to native dense tensor coordinates in logical order."""
    from .nested_tensor import NestedTensor

    if not isinstance(source, Tensor) or isinstance(source, NestedTensor) or len(indices) != 1:
        return None
    mask = indices[0]
    if not isinstance(mask, NestedTensor) or mask.dtype != torch.bool or not mask.batch_first:
        return None
    if source.dim() < mask.dim() or tuple(source.shape[: mask.dim()]) != tuple(mask.shape):
        raise IndexError(f"Boolean mask shape {tuple(mask.shape)} does not match tensor shape {tuple(source.shape)}")
    if mask.device.type != "cpu" and mask.device != source.device:
        raise RuntimeError("Boolean mask must be on CPU or on the same device as the indexed tensor")
    packed = tuple(index.to(device=source.device) for index in mask.values().nonzero(as_tuple=True))
    coordinates = list(mask._packed_dense_index(packed[0], device=source.device))
    for axis, index in zip(mask._static_dims, packed[1:]):
        coordinates[axis + 1] = index
    linear = coordinates[0]
    for size, index in zip(mask.shape[1:], coordinates[1:]):
        linear = linear * size + index
    order = linear.argsort()
    return tuple(index.index_select(0, order) for index in coordinates)


@NestedTensorAtenRegistry.implement(aten.index.Tensor, compile_safe=True)
def index_tensor(func, args, kwargs):
    r"""Index dense tensors with packed boolean masks in native logical order."""
    coordinates = _dense_boolean_index_coordinates(args[0], args[1])
    if coordinates is not None:
        return func(args[0], list(coordinates), **kwargs)
    return per_element_fallback(func, args, kwargs)


@NestedTensorAtenRegistry.implement(aten.index_put_.default, compile_safe=True)
def index_put_inplace(func, args, kwargs):
    r"""Write through a packed boolean mask using native dense mutation."""
    coordinates = _dense_boolean_index_coordinates(args[0], args[1])
    if coordinates is not None:
        from .nested_tensor import NestedTensor

        if isinstance(args[2], NestedTensor):
            raise NotImplementedError("Use Tensor.index_put_ for assignment from NestedTensor values")
        return func(args[0], list(coordinates), *args[2:], **kwargs)
    return per_element_fallback(func, args, kwargs)


def _is_integer_index_tensor(index) -> bool:
    from .nested_tensor import NestedTensor

    return (
        isinstance(index, Tensor)
        and not isinstance(index, NestedTensor)
        and index.dtype != torch.bool
        and not index.is_floating_point()
        and not index.is_complex()
    )


def _packed_index_put_indices(source: NestedTensor, indices):
    r"""
    Build flattened packed indices for shared advanced indexing over a leading dim prefix.

    Packed ``index_put`` is only safe when every element uses the same broadcasted index
    pattern. The ragged leading dim is offset per element; later indexed dims must already
    be static in the packed layout.
    """
    rank = source._physical_shape.size(1)
    if source._varying_dims != (0,) or source._static_dims != tuple(range(1, rank)):
        return None
    if not indices or len(indices) > rank:
        return None
    if any(not _is_integer_index_tensor(idx) for idx in indices):
        return None

    device = source.values().device
    index_tensors = [idx.to(device=device, dtype=torch.long) for idx in indices]
    try:
        broadcasted = torch.broadcast_tensors(*index_tensors)
    except RuntimeError:
        return None

    batch = _batch_size(source)
    shape = broadcasted[0].shape
    expand_shape = (batch,) + shape
    packed_indices = []

    offsets = source._offsets.to(device=device, dtype=torch.long)
    lengths = offsets[1:] - offsets[:-1]
    view_shape = (batch,) + (1,) * len(shape)

    first = broadcasted[0].unsqueeze(0).expand(*expand_shape)
    first = torch.where(first < 0, first + lengths.view(*view_shape), first)
    if not torch.logical_and(first >= 0, first < lengths.view(*view_shape)).all():
        return None
    packed_indices.append((first + offsets[:-1].view(*view_shape)).reshape(-1))

    for dim, idx in enumerate(broadcasted[1:], start=1):
        dim_size = source.values().shape[dim]
        idx = idx.unsqueeze(0).expand(*expand_shape)
        idx = torch.where(idx < 0, idx + dim_size, idx)
        if not torch.logical_and(idx >= 0, idx < dim_size).all():
            return None
        packed_indices.append(idx.reshape(-1))

    return packed_indices, shape


def _packed_index_put_values(source: NestedTensor, values, broadcast_shape, indexed_dims: int):
    r"""Prepare values for the packed ``index_put`` fast path."""
    from .nested_tensor import NestedTensor

    trailing_shape = tuple(source.values().shape[indexed_dims:])
    batch = _batch_size(source)
    expanded_items = batch * math.prod(broadcast_shape)

    if isinstance(values, Tensor) and not isinstance(values, NestedTensor):
        if values.device != source.values().device:
            values = values.to(device=source.values().device)
        expected_shape = tuple(broadcast_shape) + trailing_shape
        if values.dim() == 0:
            return values
        if tuple(values.shape) != expected_shape:
            return None
        return values.unsqueeze(0).expand(batch, *values.shape).reshape(expanded_items, *trailing_shape)

    if not isinstance(values, NestedTensor):
        return None
    if _batch_size(values) != batch:
        raise ValueError(
            "index_put: NestedTensor batch length mismatch between input and values: "
            f"input={batch}, values={_batch_size(values)}"
        )

    expected_suffix = source._physical_shape[:, indexed_dims:]
    if broadcast_shape:
        expected_prefix = source._physical_shape.new_tensor(broadcast_shape).expand(batch, -1)
    else:
        expected_prefix = source._physical_shape[:, :0]
    expected_sizes = torch.cat((expected_prefix, expected_suffix), dim=1)
    if not NestedTensor._meta_tensor_equal(values._physical_shape, expected_sizes):
        return None

    value_tensor = values.values()
    if value_tensor.device != source.values().device:
        value_tensor = value_tensor.to(device=source.values().device)
    return value_tensor.reshape(expanded_items, *trailing_shape)


@NestedTensorAtenRegistry.implement(aten.index_put.default)
def index_put(func, args, kwargs):
    r"""Apply ``index_put`` with packed fast paths for shared integer-tensor indices."""

    source = args[0]
    indices = args[1]
    values = args[2]
    if len(args) > 3:
        accumulate = args[3]
    else:
        accumulate = kwargs.get("accumulate", False)

    if not isinstance(indices, (tuple, list)):
        indices = [indices]
    from .nested_tensor import NestedTensor

    if any(isinstance(idx, NestedTensor) for idx in indices):
        raise NotImplementedError("NestedTensor: aten.index_put.default requires plain Tensor indices")

    packed = _packed_index_put_indices(source, indices)
    if packed is not None:
        packed_indices, broadcast_shape = packed
        value_tensor = _packed_index_put_values(source, values, broadcast_shape, len(indices))
        if value_tensor is not None:
            return source._packed_like_unchecked(func(source.values(), packed_indices, value_tensor, accumulate))

    storage = []
    for i, tensor in enumerate(source._storage):
        value_i = values._storage[i] if isinstance(values, NestedTensor) else values
        if isinstance(value_i, Tensor) and value_i.device != tensor.device:
            value_i = value_i.to(device=tensor.device)
        per_tensor_indices = []
        for idx in indices:
            idx_i = idx
            if isinstance(idx_i, Tensor) and idx_i.device != tensor.device:
                idx_i = idx_i.to(device=tensor.device)
            per_tensor_indices.append(idx_i)
        storage.append(func(tensor, per_tensor_indices, value_i, accumulate))
    return type(source)(storage, **source._meta())


def _index_select_compile_safe(args, kwargs):
    r"""Admit the same packed selection geometries through every public entry."""
    source = args[0] if args else kwargs.get("input", kwargs.get("self"))
    dim = args[1] if len(args) > 1 else kwargs.get("dim")
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    if source is None or not isinstance(dim, int):
        return False
    try:
        dim_adj = _translate_dim(source, dim)
    except (TypeError, ValueError, IndexError):
        return False
    return _packed_static_dim(source, dim_adj) is not None or _packed_inner_ragged_dim(source, dim_adj)


@NestedTensorAtenRegistry.implement(
    aten.index_select.default, compile_safe=True, compile_guard=_index_select_compile_safe
)
def index_select(func, args, kwargs):
    r"""Apply ``index_select`` with packed fast paths for batch and static dims."""
    source = args[0]
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_index = kwargs.pop("index", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError("index_select() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        if kw_dim is _MISSING:
            raise TypeError("index_select() missing required argument 'dim'")
        dim = kw_dim
    if len(args) > 2:
        if kw_index is not _MISSING:
            raise TypeError("index_select() got multiple values for argument 'index'")
        index = args[2]
    else:
        if kw_index is _MISSING:
            raise TypeError("index_select() missing required argument 'index'")
        index = kw_index

    dim = _normalize_dim(dim, source.dim())
    batch_dim = _get_batch_dim(source)
    index_device = index.to(device=source.values().device, dtype=torch.long)

    if dim == batch_dim:
        # Only batch selection needs index values on the CPU to select layout
        # metadata. Static/inner-ragged selection consumes the device index.
        index_cpu = index.to(device=source._offsets.device, dtype=torch.long)
        if _is_fake_tensor(index_cpu):
            raise NotImplementedError(
                "NestedTensor: aten.index_select.default requires a concrete batch index to preserve layout metadata"
            )
        lengths = source._offsets[1:] - source._offsets[:-1]
        out_shape = source._physical_shape.index_select(0, index_cpu)
        out_lengths = lengths.index_select(0, index_cpu)
        out_offsets = torch.empty(
            (out_lengths.numel() + 1,), dtype=source._offsets.dtype, device=source._offsets.device
        )
        out_offsets[0] = 0
        if out_lengths.numel() > 0:
            out_offsets[1:] = torch.cumsum(out_lengths, dim=0)

        offsets_dev = source.packed_offsets(device=source.values().device, dtype=torch.long)
        starts = offsets_dev.index_select(0, index_device)
        picked_offsets = out_offsets.to(device=source.values().device, dtype=torch.long)
        # The host layout already determines the exact extent; do not fetch a
        # CUDA scalar or recompute its cumulative lengths to allocate indices.
        total = int(out_offsets[-1].item())
        flat = torch.arange(total, device=source.values().device, dtype=torch.long)
        if flat.numel() == 0:
            out_values = source.values()[:0]
        else:
            batch_idx = torch.searchsorted(picked_offsets[1:], flat, right=True)
            local_idx = flat - picked_offsets.index_select(0, batch_idx)
            gather_idx = starts.index_select(0, batch_idx) + local_idx
            out_values = source.values().index_select(0, gather_idx)

        selected_indices = tuple(int(i) for i in index_cpu.tolist())
        selected_packed_sizes = None
        selected_element_shapes = None
        if source._packed_sizes is not None:
            selected_packed_sizes = tuple(source._packed_sizes[i] for i in selected_indices)
        if source._element_shapes is not None:
            selected_element_shapes = tuple(source._element_shapes[i] for i in selected_indices)

        return type(source)._from_packed_raw(
            out_values,
            out_offsets,
            out_shape,
            permutation=source._permutation,
            ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
            batch_first=source.batch_first,
            padding_value=source.padding_value,
            mask_value=source.mask_value,
            pin_memory=source._pin_memory,
            packed_sizes=selected_packed_sizes,
            element_shapes=selected_element_shapes,
            validate=False,
        )

    dim_adj = _translate_dim(source, dim)
    # ``dim_adj`` numbers per-element dims; ``_values`` numbers the permuted, ragged-collapsed
    # ones. Passing ``dim_adj`` straight through selects along whichever axis happens to sit at
    # that position and then stamps the *requested* dim with the new size, so the values and the
    # metadata disagree and the tensor only fails later, on unpacking.
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        out_values = func(source.values(), values_dim, index_device, **kwargs)
        return _packed_new_dim_size(source, out_values, dim_adj, index_device.numel())
    if _packed_inner_ragged_dim(source, dim_adj):
        return _packed_segment_index_select(source, dim_adj, index_device)
    return per_element_fallback(func, (source, dim_adj, index_device), kwargs)


def _packed_segment_index_select(source: NestedTensor, dim_adj: int, index: Tensor) -> NestedTensor:
    r"""
    Select the same positions out of every segment along the innermost ragged dim.

    A packed row steps along that dim one position at a time, so the whole batch is one
    ``index_select`` over rows: every segment contributes its own starting row plus the caller's
    positions. Selecting ``k`` of them leaves each segment ``k`` rows long, so the dim survives
    with a uniform extent and the segment boundaries move to a multiple of ``k``.
    """
    offsets = _inner_segment_offsets(source)
    count = int(index.numel())
    if count and offsets.numel() > 1:
        shortest = (offsets[1:] - offsets[:-1]).amin().reshape(1)
        _check_segment_index_bounds(index.unsqueeze(0), shortest, dim_adj, "index_select")
    rows = (offsets[:-1].unsqueeze(1) + index.reshape(1, -1)).reshape(-1)
    new_physical_shape, _, element_shapes = source._shape_meta_from_components(replace_dims={int(dim_adj): count})
    # Every outer ragged coordinate owns one selected segment. Counting only the
    # first ragged level loses intermediate coordinates at rank three and above.
    outer_dims = source._varying_dims[:-1]
    segment_counts = (
        source._physical_shape[:, list(outer_dims)].prod(1)
        if outer_dims
        else source._offsets.new_ones(_batch_size(source))
    )
    groups = torch.cat((source._offsets.new_zeros(1), segment_counts.cumsum(0)))
    return _packed_with_shape(
        source,
        source.values().index_select(0, rows),
        new_physical_shape,
        source._logical_shape_from_components(replace_dims={int(dim_adj): count}),
        offsets=groups * count,
        permutation=source._permutation,
        # Recomputing the packed sizes without naming the ragged dims would read whichever dim
        # leads each element shape, which is a ragged one only under an identity layout.
        packed_sizes=None if element_shapes is None else source._packed_sizes_like(element_shapes, source._ragged_dims),
        element_shapes=element_shapes,
    )


#: Returned by :func:`_packed_scatter_src` for a ``src`` the packed buffer cannot express.
_NO_PACKED_SRC = object()


def _packed_inner_ragged_dim(source: NestedTensor, dim_adj: int) -> bool:
    r"""
    Whether packed dim 0 steps along ``dim_adj`` one position at a time.

    Packed rows enumerate the ragged dims in permutation order, so advancing one row advances
    the *innermost* ragged coordinate by one and leaves the outer ones alone. That is what lets
    a per-sample index along that dim be rebased onto packed dim 0 by adding the row its
    segment starts at. Any other ragged dim would need a stride that varies from sample to
    sample, which no single packed axis provides.
    """
    ragged = tuple(source._varying_dims)
    if not ragged or dim_adj != ragged[-1]:
        return False
    rank = int(source._physical_shape.size(1))
    return tuple(source._permutation or tuple(range(rank)))[: len(ragged)] == ragged


def _packed_scatter_src(source: NestedTensor, src):
    r"""
    Return the packed stand-in for ``src``, or :data:`_NO_PACKED_SRC` when it has none.

    A scalar writes the same value everywhere and needs no translation. A NestedTensor sharing
    ``source``'s structure is already row-aligned with it. A dense tensor is neither: the
    per-element path replays the whole tensor once per sample, which one packed buffer with one
    row per sample cannot express.
    """
    from .nested_tensor import NestedTensor

    if isinstance(src, NestedTensor):
        if (_is_compiling() or _is_fake_tensor(source._offsets)) and not source._same_row_splits(src):
            return _NO_PACKED_SRC
        if not source._has_same_structure(src):
            return _NO_PACKED_SRC
        values = src.values()
        return values if values.device == source.values().device else values.to(device=source.values().device)
    if isinstance(src, Tensor):
        return _NO_PACKED_SRC
    return src


def _inner_segment_offsets(source: NestedTensor) -> Tensor:
    r"""Return the offsets delimiting the innermost ragged level along packed dim 0."""
    offsets = source._offsets if source._ragged_rank <= 1 else source._ragged_level_offsets(-1)
    return offsets.to(device=source.values().device, dtype=torch.long)


def _check_segment_index_bounds(index_values: Tensor, lengths: Tensor, dim: int, op_name: str) -> None:
    r"""
    Reject an index that would be rebased out of its own segment.

    Rebasing an index onto packed dim 0 turns an out-of-range write into a write into the
    neighbouring sample: the row it lands on is a real row of the packed buffer, so the dense
    kernel accepts it and the corruption is silent. The range therefore has to be checked here,
    against the sample's own extent, rather than left to the kernel.
    """
    from .segmented import align_rows

    outside = (index_values < 0) | (index_values >= align_rows(lengths, index_values))
    in_bounds = ~outside.any()
    if _is_compiling() or _is_fake_tensor(in_bounds):
        torch._assert_async(in_bounds, f"{op_name}: index is out of bounds for dimension {dim}")
        return
    if bool(in_bounds):
        return
    position = int(torch.nonzero(outside.reshape(-1))[0])
    row = position // max(1, index_values[0].numel())
    raise IndexError(
        f"{op_name}: index {int(index_values.reshape(-1)[position])} is out of bounds for "
        f"dimension {dim} with size {int(lengths[row])}"
    )


def _segmented_row_index(
    source: NestedTensor,
    index_values: Tensor,
    dim: int,
    op_name: str,
    *,
    row_batch_indices: Tensor | None = None,
) -> Tensor:
    r"""
    Rebase per-sample indices along the innermost ragged dim onto packed dim 0.

    Every operator that addresses a position along that dim -- a scatter destination, a gather
    source -- needs the same translation, because the packed buffer numbers rows across the
    whole batch while the caller numbers them inside one sample.
    """
    from .segmented import align_rows, segment_row_bounds

    offsets = _inner_segment_offsets(source)
    if row_batch_indices is None:
        starts, lengths = segment_row_bounds(offsets, source.values().shape[0])
    else:
        starts = offsets[:-1].index_select(0, row_batch_indices)
        lengths = (offsets[1:] - offsets[:-1]).index_select(0, row_batch_indices)
    _check_segment_index_bounds(index_values, lengths, dim, op_name)
    return align_rows(starts, index_values) + index_values


def _packed_outer_ragged_dim(source: NestedTensor, dim_adj: int) -> bool:
    r"""
    Whether ``dim_adj`` is the outer dim of a doubly-ragged layout that leads the packed order.

    Advancing along that dim skips a whole inner segment, and inner segments differ in length
    from sample to sample, so no packed axis has the stride. A read can still be expressed --
    the index names the segment rather than a stride -- which is what
    :func:`_segmented_outer_row_index` builds.
    """
    ragged = tuple(source._varying_dims)
    if len(ragged) != 2 or dim_adj != ragged[0]:
        return False
    rank = int(source._physical_shape.size(1))
    return tuple(source._permutation or tuple(range(rank)))[:2] == ragged


def _segmented_outer_row_index(
    source: NestedTensor,
    index: NestedTensor,
    index_values: Tensor,
    dim: int,
    op_name: str,
) -> Tensor:
    r"""
    Resolve indices along the outer of two ragged dims to the packed rows they name.

    A packed row belongs to one sample and has an inner coordinate. Moving along the outer dim
    keeps that coordinate, but source and index may contain different numbers of outer rows. Use
    the index topology to recover the retained coordinate, then address the selected row inside
    the corresponding source sample.
    """
    from .segmented import align_rows

    device = source.values().device
    batch_index, local_index = index._packed_batch_local_indices(device=device, dtype=torch.long)
    _, inner_position = index._packed_varying_coords(
        batch_index,
        local_index,
        device=device,
        dtype=torch.long,
    )

    outer_dim, inner_dim = source._varying_dims
    source_shape = source._physical_shape.to(device=device, dtype=torch.long)
    index_shape = index._physical_shape.to(device=device, dtype=torch.long)
    source_outer = source_shape[:, outer_dim]
    source_inner = source_shape[:, inner_dim]
    index_inner = index_shape[:, inner_dim]

    inner_fits = (index_inner <= source_inner).all()
    if _is_compiling() or _is_fake_tensor(inner_fits):
        torch._assert_async(
            inner_fits,
            f"{op_name}: index shape exceeds the input outside dimension {dim}",
        )
    elif not bool(inner_fits):
        raise RuntimeError(f"{op_name}: index shape exceeds the input outside dimension {dim}")

    outer_lengths = source_outer.index_select(0, batch_index)
    _check_segment_index_bounds(index_values, outer_lengths, dim, op_name)
    sample_starts = source._offsets.to(device=device, dtype=torch.long).index_select(0, batch_index)
    inner_lengths = source_inner.index_select(0, batch_index)
    base_rows = sample_starts + inner_position
    return align_rows(base_rows, index_values) + index_values * align_rows(inner_lengths, index_values)


def _scatter_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether scatter can resolve every index in packed coordinates."""
    from .nested_tensor import NestedTensor

    source = args[0] if args else kwargs.get("self")
    dim = args[1] if len(args) > 1 else kwargs.get("dim")
    index = args[2] if len(args) > 2 else kwargs.get("index")
    if not isinstance(source, Tensor) or not isinstance(index, Tensor) or source.dim() != index.dim():
        return False
    src = args[3] if len(args) > 3 else kwargs.get("src")
    if not any(isinstance(value, NestedTensor) for value in (source, index, src)):
        return False
    try:
        dim = _normalize_dim(cast(int, dim), source.dim())
        reference = next(value for value in (source, index, src) if isinstance(value, NestedTensor))
        if dim == _get_batch_dim(reference):
            return False
    except (TypeError, ValueError, IndexError):
        return False
    return True


def _packed_index_positions(
    source: NestedTensor,
    index: NestedTensor,
    dim_adj: int | None,
    name: str,
    *,
    allow_batch_prefix: bool = False,
    broadcast: bool = False,
) -> Tensor:
    r"""Resolve sample-local coordinates to scalar positions in packed storage."""
    from .segmented import align_rows

    if source.dim() != index.dim():
        raise RuntimeError(f"{name}: input and index must have the same number of dimensions")
    source_count, index_count = _batch_size(source), _batch_size(index)
    broadcast_batch = broadcast and source_count == 1
    if source_count != index_count and not broadcast_batch and (not allow_batch_prefix or index_count > source_count):
        raise ValueError(f"{name}: NestedTensor batch length mismatch")
    index_values = index.values().to(device=source.device)
    if index_values.dtype not in (torch.int32, torch.int64):
        if not _is_compiling() and not _is_fake_tensor(index_values) and index_values.numel() == 0:
            return index_values.to(dtype=torch.long)
        raise RuntimeError(f"{name}: index must have dtype int32 or int64")
    source_sizes = source._physical_shape[:index_count]
    if broadcast_batch:
        source_sizes = source_sizes.expand(index_count, -1)
    index_sizes = index._physical_shape
    retained = [axis for axis in range(source_sizes.shape[1]) if axis != dim_adj]
    empty = torch.scalar_tensor(index_values.numel(), dtype=torch.long, device=source_sizes.device) == 0
    fits = index_sizes[:, retained] <= source_sizes[:, retained]
    if broadcast:
        fits = fits | (source_sizes[:, retained] == 1)
    torch._assert_async(
        empty | torch.all(fits),
        f"{name}: index shape exceeds the input outside the selected dimension",
    )
    batch, local = index._packed_batch_local_indices(device=source.device)
    coordinates = dict(zip(index._ragged_dims, index._packed_varying_coords(batch, local, device=source.device)))
    coordinates = {axis: align_rows(value, index_values) for axis, value in coordinates.items()}
    for packed_axis, axis in enumerate(index._static_dims, start=1):
        shape = [1] * index_values.dim()
        shape[packed_axis] = index_values.shape[packed_axis]
        coordinates[axis] = torch.arange(shape[packed_axis], device=source.device).reshape(shape)
    sizes = source_sizes.to(device=source.device).index_select(0, batch)
    if broadcast:
        for axis in retained:
            coordinates[axis] = torch.where(align_rows(sizes[:, axis] == 1, index_values), 0, coordinates[axis])
    if dim_adj is not None:
        _check_segment_index_bounds(index_values, sizes[:, dim_adj], dim_adj, name)
        coordinates[dim_adj] = index_values
    stride = torch.ones_like(batch)
    positions = torch.zeros_like(index_values, dtype=torch.long)
    for axis in reversed(source._permutation):
        positions = positions + coordinates[axis] * align_rows(stride, index_values)
        stride = stride * sizes[:, axis]
    tail_size = math.prod(source.values().shape[1:])
    source_batch = torch.zeros_like(batch) if broadcast_batch else batch
    starts = source._offsets.to(device=source.device).index_select(0, source_batch) * tail_size
    return positions + align_rows(starts, index_values)


def _uniform_logical_from_values(source: NestedTensor, values: Tensor) -> Tensor:
    r"""Restore the logical axis order of an originally dense uniform batch."""
    element_shape = source._max_physical_dims()
    packed_shape = tuple(element_shape[axis] for axis in source._permutation)
    inverse = tuple(source._permutation.index(axis) for axis in range(len(element_shape)))
    return (
        values.reshape(_batch_size(source), *packed_shape)
        .permute(0, *(axis + 1 for axis in inverse))
        .movedim(0, _get_batch_dim(source))
    )


def _scatter_like(source, dim, index, src, apply_fn, op_name: str):
    r"""Apply scatter-style writes on the packed values whenever the written dim maps to one axis."""
    from .nested_tensor import NestedTensor

    if not isinstance(source, NestedTensor):
        reference = index if isinstance(index, NestedTensor) else src
        if not isinstance(reference, NestedTensor) or source.dim() != index.dim():
            raise RuntimeError(f"{op_name}: input and index must have the same number of dimensions")
        packed_source = _pack_uniform_logical_dense(reference, source)
        result = _scatter_like(packed_source, dim, index, src, apply_fn, op_name)
        return _uniform_logical_from_values(packed_source, result.values())

    dim = _normalize_dim(dim, source.dim())
    dim_adj = _translate_non_batch_dim(source, dim, name=op_name)

    # Check before rebasing onto int64 packed offsets can promote the index.
    if isinstance(index, Tensor) and index.dtype not in (torch.int32, torch.int64) and index.numel():
        raise RuntimeError(f"{op_name}: index must have dtype int32 or int64")

    logical_index = isinstance(index, Tensor) and not isinstance(index, NestedTensor) and index.dim() == source.dim()
    if logical_index:
        index = _pack_uniform_logical_dense(source, index.to(device=source.device))
    aligned_index = source._maybe_exact_shape_nested_like(index)
    if aligned_index is not None:
        index = aligned_index
    batch_size = _batch_size(source)
    if isinstance(index, NestedTensor):
        index_count = _batch_size(index)
        if batch_size != index_count and not (logical_index and index_count <= batch_size):
            raise ValueError(
                f"{op_name}: NestedTensor batch length mismatch between input and index: "
                f"input={batch_size}, index={index_count}"
            )
    if (
        isinstance(src, NestedTensor)
        and batch_size != _batch_size(src)
        and not (logical_index and _batch_size(src) >= _batch_size(index))
    ):
        raise ValueError(
            f"{op_name}: NestedTensor batch length mismatch between input and source: input={batch_size}, "
            f"source={_batch_size(src)}"
        )

    src_values = _packed_scatter_src(source, src)
    known_rows = not (_is_compiling() or _is_fake_tensor(source._offsets)) or (
        isinstance(index, NestedTensor) and source._same_row_splits(index)
    )
    if (
        isinstance(index, NestedTensor)
        and src_values is not _NO_PACKED_SRC
        and known_rows
        and source._has_same_structure(index)
    ):
        index_values = index.values().to(device=source.values().device)
        # ``dim_adj`` numbers per-element dimensions and the packed axes are the permuted,
        # ragged-collapsed ones, so the two agree only under an identity layout. Map through the
        # layout instead: a static dim keeps its own axis, and the innermost ragged dim becomes
        # packed dim 0 once its indices are rebased onto the sample's starting row.
        values_dim = _packed_static_dim(source, dim_adj)
        if values_dim is not None:
            return source._packed_like_unchecked(apply_fn(source.values(), values_dim, index_values, src_values))
        if _packed_inner_ragged_dim(source, dim_adj):
            packed_index = _segmented_row_index(source, index_values, dim, op_name)
            return source._packed_like_unchecked(apply_fn(source.values(), 0, packed_index, src_values))

    if isinstance(index, NestedTensor):
        positions = _packed_index_positions(source, index, dim_adj, op_name, allow_batch_prefix=logical_index)
        if isinstance(src, NestedTensor):
            source_positions = _packed_index_positions(src, index, None, op_name, allow_batch_prefix=logical_index)
            src_values = src.values().reshape(-1).gather(0, source_positions.reshape(-1))
        elif isinstance(src, Tensor):
            dense_src = src
            if dense_src.dim() == index.dim() - 1:
                batch_dim = _get_batch_dim(index)
                dense_src = dense_src.unsqueeze(batch_dim)
                shape = list(dense_src.shape)
                shape[batch_dim] = _batch_size(index)
                dense_src = dense_src.expand(shape)
            if dense_src.dim() != index.dim():
                raise RuntimeError(f"{op_name}: source and index must have the same number of dimensions")
            packed_src = _pack_uniform_logical_dense(index, dense_src.to(device=source.device))
            source_positions = _packed_index_positions(packed_src, index, None, op_name, allow_batch_prefix=True)
            src_values = packed_src.values().reshape(-1).gather(0, source_positions.reshape(-1))
        else:
            src_values = src
        values = apply_fn(source.values().reshape(-1), 0, positions.reshape(-1), src_values)
        return source._packed_like_unchecked(values.reshape(source.values().shape))

    # Nothing above claimed a packed axis, so report the per-sample loop rather than letting a
    # warm ``_storage`` cache carry it past the guards unannounced.
    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, f"aten_functions._scatter_like({op_name})")
    if _is_compiling():
        _compile_unsupported(op_name, "the written dimension does not resolve to a single packed axis")

    storage = []
    if isinstance(index, NestedTensor):
        indices = index._storage
    else:
        indices = tuple(index for _ in source._storage)
    if isinstance(src, NestedTensor):
        srcs = src._storage
    else:
        srcs = tuple(src for _ in source._storage)

    for tensor, idx, src_i in zip(source._storage, indices, srcs):
        if isinstance(idx, Tensor):
            idx = idx.to(device=tensor.device)
        if isinstance(src_i, Tensor) and src_i.device != tensor.device:
            src_i = src_i.to(device=tensor.device)
        storage.append(apply_fn(tensor, dim_adj, idx, src_i))
    return type(source)(storage, **source._meta())


@NestedTensorAtenRegistry.implement(
    aten.scatter_add.default,
    compile_safe=True,
    compile_guard=_scatter_compile_safe,
)
def scatter_add(func, args, kwargs):
    r"""Apply ``scatter_add`` with packed fast paths when index/source layouts align."""
    source, dim, index, src = args[0], args[1], args[2], args[3]
    return _scatter_like(source, dim, index, src, lambda t, d, i, s: func(t, d, i, s, **kwargs), "scatter_add")


@NestedTensorAtenRegistry.implement(
    aten.scatter.src,
    compile_safe=True,
    compile_guard=_scatter_compile_safe,
)
def scatter_src(func, args, kwargs):
    r"""Apply ``scatter`` with Tensor/NestedTensor src via packed fast paths when layouts align."""
    source, dim, index, src = args[0], args[1], args[2], args[3]
    return _scatter_like(source, dim, index, src, lambda t, d, i, s: func(t, d, i, s, **kwargs), "scatter")


@NestedTensorAtenRegistry.implement(
    aten.scatter.value,
    compile_safe=True,
    compile_guard=_scatter_compile_safe,
)
def scatter_value(func, args, kwargs):
    r"""Apply scalar ``scatter`` with packed fast paths when index layouts align."""
    source, dim, index, value = args[0], args[1], args[2], args[3]
    return _scatter_like(source, dim, index, value, lambda t, d, i, s: func(t, d, i, s, **kwargs), "scatter")


@NestedTensorAtenRegistry.implement(aten.scatter_.src, compile_safe=True, compile_guard=_scatter_compile_safe)
@NestedTensorAtenRegistry.implement(aten.scatter_.value, compile_safe=True, compile_guard=_scatter_compile_safe)
@NestedTensorAtenRegistry.implement(aten.scatter_add_.default, compile_safe=True, compile_guard=_scatter_compile_safe)
@NestedTensorAtenRegistry.implement(aten.scatter_reduce_.two, compile_safe=True, compile_guard=_scatter_compile_safe)
def scatter_inplace(func, args, kwargs):
    r"""Keep native wrapper autograd and storage aliases for packed scatter mutations."""
    from .nested_tensor import NestedTensor

    source, dim, index, src = args[:4]
    values = source._packed_values if isinstance(source, NestedTensor) else source
    for read in (index, src):
        read_values = read._packed_values if isinstance(read, NestedTensor) else read
        if not isinstance(read_values, Tensor) or _is_compiling() or _is_fake_tensor(values):
            continue
        overlap = values.is_set_to(read_values)
        dense = all(
            tensor.permute(sorted(range(tensor.dim()), key=tensor.stride().__getitem__, reverse=True)).is_contiguous()
            for tensor in (values, read_values)
        )
        if torch._C._overlaps(values, read_values) and dense:
            start = values.storage_offset() * values.element_size()
            src_start = read_values.storage_offset() * read_values.element_size()
            overlap = (
                start < src_start + read_values.numel() * read_values.element_size()
                and src_start < start + values.numel() * values.element_size()
            )
        if overlap and values.numel() and read_values.numel():
            raise RuntimeError("unsupported operation: input and read tensor refer to overlapping memory")
    out_func = {
        aten.scatter_.src: aten.scatter.src,
        aten.scatter_.value: aten.scatter.value,
        aten.scatter_add_.default: aten.scatter_add.default,
        aten.scatter_reduce_.two: aten.scatter_reduce.two,
    }[func]
    result = _scatter_like(
        source, dim, index, src, lambda t, d, i, s: out_func(t, d, i, s, *args[4:], **kwargs), "scatter"
    )
    if isinstance(source, NestedTensor):
        return _mutate_packed_values(source, aten.copy_.default, (result.values(),), {})
    return aten.copy_.default(source, result)


if hasattr(aten, "scatter_reduce"):

    @NestedTensorAtenRegistry.implement(
        aten.scatter_reduce.two,
        compile_safe=True,
        compile_guard=_scatter_compile_safe,
    )
    def scatter_reduce(func, args, kwargs):
        r"""Apply ``scatter_reduce`` with packed fast paths when index/source layouts align."""
        source, dim, index, src, reduce = args[0], args[1], args[2], args[3], args[4]
        include_self = True if len(args) < 6 else args[5]
        call_kwargs = dict(kwargs)
        if "include_self" in call_kwargs:
            include_self = call_kwargs.pop("include_self")
        if "reduce" in call_kwargs:
            reduce = call_kwargs.pop("reduce")
        return _scatter_like(
            source,
            dim,
            index,
            src,
            lambda t, d, i, s: func(t, d, i, s, reduce, include_self=include_self, **call_kwargs),
            "scatter_reduce",
        )


def _scatter_public(*args, _fn=None, **kwargs):
    r"""Retain packed autograd before scatter's logical dense shape inference."""
    names = ("self", "dim", "index", "value" if _fn is aten.scatter.value else "src")
    if _fn is aten.scatter_reduce.two:
        names += ("reduce",)
    if len(args) > len(names):
        raise TypeError(f"{_fn}() takes at most {len(names)} positional arguments")
    normalized = list(args)
    for position, name in enumerate(names):
        value = kwargs.pop(name, _MISSING)
        if position < len(args):
            if value is not _MISSING:
                raise TypeError(f"{_fn}() got multiple values for argument '{name}'")
        elif value is _MISSING:
            raise TypeError(f"{_fn}() missing required argument '{name}'")
        else:
            normalized.append(value)
    return NestedTensorAtenRegistry[_fn](_fn, tuple(normalized), kwargs)


for _scatter_op in (aten.scatter.src, aten.scatter.value, aten.scatter_add.default, aten.scatter_reduce.two):
    NestedTensorFuncRegistry.register(
        _scatter_op, _bind_fn(_scatter_public, _scatter_op), compile_safe=True, compile_guard=_scatter_compile_safe
    )


@NestedTensorAtenRegistry.implement(aten.take.default)
def take(func, args, kwargs):
    r"""Apply ``take`` over the flattened packed storage for plain tensor indices."""
    source = args[0]
    index = args[1]
    from .nested_tensor import NestedTensor

    if not isinstance(index, Tensor) or isinstance(index, NestedTensor):
        raise NotImplementedError(f"NestedTensor: {func} requires a Tensor index")
    if index.device != source.values().device:
        index = index.to(device=source.values().device)
    return func(source.values().reshape(-1), index, **kwargs)


# Matrix multiply ops — apply to _values, update last dim of _physical_shape
# ---------------------------------------------------------------------------


def _packed_new_last_dim(source: NestedTensor, new_values: Tensor, new_last_dim) -> NestedTensor:
    r"""Rebuild a NestedTensor with a changed last dimension (e.g. after matmul)."""
    physical_rank = int(source._physical_shape.size(1))
    if physical_rank > 0:
        last_dim = physical_rank - 1
        if last_dim not in source._static_dims:
            raise NotImplementedError("Packed last-dimension updates require the last physical dim to be static.")
        return _packed_new_dim_size(source, new_values, last_dim, int(new_last_dim))

    new_physical_shape = source._physical_shape.clone()
    new_physical_shape = new_physical_shape.new_full((_batch_size(source), 1), new_last_dim)

    packed_sizes = None
    element_shapes = None
    if source._element_shapes is not None and isinstance(new_last_dim, int):
        element_shapes = tuple((int(new_last_dim),) for _ in source._element_shapes)
        packed_sizes = tuple(int(new_last_dim) for _ in source._element_shapes)

    new_outer_size = list(source._logical_shape)
    if new_outer_size:
        new_outer_size[-1] = new_last_dim
    return _packed_with_shape(
        source,
        new_values,
        new_physical_shape,
        torch.Size(new_outer_size),
        permutation=source._permutation_after_replacing_trailing_dims(1, 1),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _packed_new_dim_size(source: NestedTensor, new_values: Tensor, dim_adj: int, new_dim_size: int) -> NestedTensor:
    r"""Rebuild a NestedTensor with a changed per-element dimension size."""
    if (
        not _is_compiling()
        and type(new_values) is Tensor
        and dim_adj in source._static_dims
        and new_dim_size == source._max_physical_dims()[dim_adj]
        and _get_current_dispatch_mode() is None
    ):
        return source._packed_like_unchecked(new_values)
    new_physical_shape, packed_sizes, element_shapes = source._shape_meta_from_components(
        replace_dims={int(dim_adj): int(new_dim_size)}
    )
    return _packed_with_shape(
        source,
        new_values,
        new_physical_shape,
        source._logical_shape_from_components(replace_dims={int(dim_adj): int(new_dim_size)}),
        permutation=source._permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=dim_adj not in source._ragged_dims,
    )


def _packed_with_static_tail_from_values(source: NestedTensor, new_values: Tensor) -> NestedTensor:
    r"""Rebuild after an elementwise broadcast that only resized packed static dimensions."""
    static_tail = tuple(int(size) for size in new_values.shape[1:])
    static_dims = source._static_dims
    if len(static_tail) != len(static_dims):
        raise RuntimeError(
            "NestedTensor packed broadcast changed the number of static dimensions: "
            f"expected {len(static_dims)}, got {len(static_tail)}"
        )
    replacements = {int(dim): size for dim, size in zip(static_dims, static_tail)}
    new_physical_shape, _, element_shapes = source._shape_meta_from_components(replace_dims=replacements)
    result = _packed_with_shape(
        source,
        new_values,
        new_physical_shape,
        source._logical_shape_from_components(replace_dims=replacements),
        permutation=source._permutation,
        packed_sizes=source._packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )
    if source._cached_hierarchical_offsets is not None:
        result._cached_hierarchical_offsets = source._cached_hierarchical_offsets
    return result


def _packed_with_shape(
    source: NestedTensor,
    new_values: Tensor,
    new_physical_shape: Tensor,
    new_logical_shape=None,
    *,
    offsets: Tensor | None = None,
    permutation: tuple[int, ...] | None = None,
    packed_sizes: tuple[int, ...] | None = None,
    element_shapes: tuple[tuple[int, ...], ...] | None = None,
    ragged_offsets: tuple[Tensor, ...] | None = None,
    preserve_ragged_offsets: bool = False,
    force_explicit_ragged_dims: tuple[int, ...] | None = None,
    batch_first: bool | None = None,
    raw_output: bool = False,
    logical_strides: tuple[int, ...] | None = None,
) -> NestedTensor:
    r"""Rebuild a NestedTensor with explicit ``_physical_shape`` and logical shape."""
    if batch_first is None:
        batch_first = source.batch_first
    source_offsets = offsets is None or offsets is source._offsets
    if offsets is None:
        offsets = source._offsets
    if new_logical_shape is None:
        new_logical_shape = type(source)._logical_shape_from_physical_shape(new_physical_shape, offsets, batch_first)
    output_permutation = permutation
    if output_permutation is None and int(new_physical_shape.size(1)) == len(source._permutation):
        output_permutation = source._permutation
    declared_ragged_dims = force_explicit_ragged_dims
    if declared_ragged_dims is None and source._ragged_dims_explicit and output_permutation is not None:
        output_ragged_rank = int(new_physical_shape.size(1)) - max(new_values.dim() - 1, 0)
        declared_ragged_dims = tuple(int(dim) for dim in output_permutation[:output_ragged_rank])
    if (
        ragged_offsets is None
        and preserve_ragged_offsets
        and source_offsets
        and declared_ragged_dims is not None
        and type(source)._is_tensor_backed_layout(output_permutation, declared_ragged_dims)
    ):
        ragged_offsets = source._persistent_ragged_offsets()
        if ragged_offsets is None and len(declared_ragged_dims) == 1 and source_offsets:
            # A single packed ragged level is completely described by the sample
            # offsets.  View-like operations may therefore promote an inferred
            # layout to the tensor-backed compile contract without consulting
            # per-element Python shape caches.
            ragged_offsets = (offsets,)
    with torch.inference_mode(source.is_inference()) if raw_output else nullcontext():
        result = type(source)._from_packed_raw(
            new_values.detach() if raw_output else new_values,
            offsets,
            new_physical_shape,
            permutation=permutation,
            ragged_dims=declared_ragged_dims,
            batch_first=batch_first,
            padding_value=source.padding_value,
            mask_value=source.mask_value,
            pin_memory=source._pin_memory,
            outer_size=torch.Size(new_logical_shape),
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            ragged_offsets=ragged_offsets,
            validate=False,
            mark_dynamic=False,
            logical_strides=logical_strides,
        )
    source._inherit_tangent_metadata(result)
    if preserve_ragged_offsets and source_offsets and source._exact_ragged_maxima:
        source_maxima, output_maxima = source._max_physical_dims(), result._max_physical_dims()
        if len(source._ragged_dims) == len(result._ragged_dims) and all(
            statically_known_true(source_maxima[old] == output_maxima[new])
            for old, new in zip(source._ragged_dims, result._ragged_dims)
        ):
            result._exact_ragged_maxima = True
    binding = getattr(source, "_compile_ragged_extents", None)
    if binding is not None:
        result._ragged_extents = binding if result._same_row_splits(source) else result._new_ragged_extents()
    if not _is_compiling():
        if result._same_row_splits(source):
            source._share_offset_caches(result)
        result._inherit_tensor_backed_dynamic_dims(source)
    if raw_output:
        result._packed_values = new_values
        return result
    return result._packed_like_unchecked(new_values, reuse_wrapper=True)


def _packed_with_tail_from_values(source: NestedTensor, new_values: Tensor) -> NestedTensor:
    r"""
    Rebuild a NestedTensor by preserving per-element dim-0 lengths and using ``new_values`` static tail dims.

    This is used by packed fast paths whose outputs keep the ragged leading element dim
    but may change trailing per-element dimensions.
    """
    tail = tuple(int(x) for x in new_values.shape[1:])
    if source._physical_shape.size(1) == 0:
        if not tail:
            return source._packed_like_unchecked(new_values)
        batch_size = _batch_size(source)
        packed_width = tail[0]
        packed_values = new_values.reshape(batch_size * packed_width, *tail[1:])
        scalar_packed_sizes = tuple(packed_width for _ in range(batch_size))
        scalar_element_shapes = tuple(tail for _ in range(batch_size))
        out_shape = source._physical_shape.new_tensor(tail).reshape(1, -1).expand(batch_size, -1).clone()
        return _packed_with_shape(
            source,
            packed_values,
            out_shape,
            source._logical_shape_from_physical_dims(tail),
            offsets=_offsets_from_packed_sizes(source, scalar_packed_sizes),
            permutation=tuple(range(len(tail))),
            packed_sizes=scalar_packed_sizes,
            element_shapes=scalar_element_shapes,
        )

    static_dims = source._static_dims
    if len(tail) == len(static_dims):
        replacements = {int(dim): size for dim, size in zip(static_dims, tail)}
        out_shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims=replacements)
        return _packed_with_shape(
            source,
            new_values,
            out_shape,
            source._logical_shape_from_components(replace_dims=replacements),
            permutation=source._permutation,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            preserve_ragged_offsets=True,
        )

    leading_ragged = tuple(range(source._ragged_rank))
    if source._ragged_dims != leading_ragged or source._static_dims != tuple(
        range(source._ragged_rank, source._physical_shape.size(1))
    ):
        raise NotImplementedError(
            "Packed tail rank changes require leading ragged dimensions and a trailing static suffix."
        )

    out_shape, packed_sizes, element_shapes = source._shape_meta_from_components(
        keep_dims=source._ragged_dims,
        suffix=tail,
    )
    outer_size = source._logical_shape_from_components(keep_dims=source._ragged_dims, suffix=tail)
    return _packed_with_shape(
        source,
        new_values,
        out_shape,
        outer_size,
        permutation=tuple(range(source._ragged_rank + len(tail))),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _offsets_from_packed_sizes(source: NestedTensor, sizes: tuple[int, ...]) -> Tensor:
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + int(size))
    return source._offsets.new_tensor(offsets)


# ---------------------------------------------------------------------------
# Packed slicing.
#
# ``narrow``, ``split``, ``chunk``, ``tensor_split`` and ``unbind`` all reduce to "keep this
# span of this axis". Which packed axis that is depends entirely on the layout: the batch dim
# is a run of packed rows, a static per-element dim is an axis of its own, and the innermost
# ragged dim is a span *inside* every segment of packed dim 0.
# ---------------------------------------------------------------------------


def _resolved_packed_sizes(source: NestedTensor, op_name: str) -> tuple[int, ...]:
    r"""Return the packed row count of every sample, refusing a layout that cannot report it."""
    packed_sizes = source._packed_sizes
    if packed_sizes is not None:
        return tuple(int(size) for size in packed_sizes)
    if _is_fake_tensor(source._offsets) or _is_compiling():
        _compile_unsupported(op_name, "the batch dimension needs concrete packed sizes")
    return tuple(int(size) for size in (source._offsets[1:] - source._offsets[:-1]).tolist())


def _outer_size(
    source: NestedTensor,
    physical_shape: Tensor,
    offsets: Tensor,
    element_shapes: tuple[tuple[int, ...], ...] | None,
) -> torch.Size:
    r"""
    Report the logical shape of a rebuilt NestedTensor, from Python metadata where there is any.

    ``_logical_shape_from_physical_shape`` reads the per-dimension maximum off the shape tensor,
    which is a value read: under tracing it makes the *shape* of the result depend on data and
    the graph refuses. The same maximum is already in ``element_shapes`` whenever the layout
    carries them, and there it is plain Python.
    """
    if (
        element_shapes is None
        and source._persistent_ragged_offsets() is not None
        and not _is_compiling()
        and not _is_fake_tensor(physical_shape)
    ):
        # A tensor-backed layout has an exact physical rank: a zero extent is a real dimension,
        # not a padding column, so it must survive rather than be trimmed off the maximum.
        element_shapes = tuple(tuple(int(size) for size in row) for row in physical_shape.tolist())
    if element_shapes is None:
        return type(source)._logical_shape_from_physical_shape(physical_shape, offsets, source.batch_first)
    batch_size = len(element_shapes)
    if batch_size == 0:
        return torch.Size((0,))
    rank = builtins.max(len(shape) for shape in element_shapes)
    dims = [
        builtins.max((shape[index] if index < len(shape) else 0) for shape in element_shapes) for index in range(rank)
    ]
    dims.insert(_get_batch_dim(source), batch_size)
    return torch.Size(dims)


def _packed_batch_slice(
    source: NestedTensor, start: int, length: int, op_name: str, *, raw_output=False
) -> NestedTensor:
    r"""
    Keep ``length`` samples starting at ``start``, addressing packed rows rather than elements.

    Every sample owns a contiguous run of packed dim 0, so a run of samples is a run of rows.
    The offsets have to be rebased on the first kept sample; everything else is a slice of the
    per-sample metadata.
    """
    if length <= 0:
        return source._empty_batch_like()
    sizes = _resolved_packed_sizes(source, op_name)
    row_start = sum(sizes[:start])
    row_count = sum(sizes[start : start + length])  # noqa: E203
    offsets = source._offsets[start : start + length + 1] - source._offsets[start]  # noqa: E203
    physical_shape = source._physical_shape[start : start + length]  # noqa: E203
    element_shapes = source._element_shapes
    sliced_shapes = None if element_shapes is None else element_shapes[start : start + length]  # noqa: E203
    values = source.values().narrow(0, row_start, row_count)
    result = type(source)._from_packed_raw(
        values,
        offsets,
        physical_shape,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=_outer_size(source, physical_shape, offsets, sliced_shapes),
        packed_sizes=tuple(sizes[start : start + length]),  # noqa: E203
        element_shapes=sliced_shapes,
        validate=False,
    )
    if not raw_output:
        result = result._packed_like_unchecked(values, reuse_wrapper=True)
    result._gathered_subset = source._gathered_subset
    return result


def _packed_static_slice(source: NestedTensor, dim_adj: int, start: int, length: int) -> NestedTensor:
    r"""Keep ``length`` positions of a static per-element dim, on the packed axis that carries it."""
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is None:
        raise RuntimeError(f"NestedTensor dimension {dim_adj} is ragged and has no packed axis of its own")
    replacement = {dim_adj: length}
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims=replacement)
    return _packed_with_shape(
        source,
        source.values().narrow(values_dim, start, length),
        shape,
        source._logical_shape_from_components(replace_dims=replacement),
        permutation=source._permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _packed_ragged_slice(
    source: NestedTensor,
    dim_adj: int,
    starts: Sequence[int],
    lengths: Sequence[int],
    *,
    raw_output=False,
) -> NestedTensor:
    r"""
    Keep a per-sample span of the sole ragged dim, gathering the rows it names.

    The span may differ from sample to sample -- that is what ``chunk`` and ``tensor_split``
    produce on a ragged axis -- so the rows cannot be a single ``narrow``. They are still
    contiguous within each segment, so the gather index is the segment's start plus the
    sample's own offset plus a running position.
    """
    device = source.values().device
    offsets = source._offsets.to(device=device, dtype=torch.long)
    starts = tuple(int(start) for start in starts)
    lengths = tuple(int(length) for length in lengths)
    total = sum(lengths)
    new_offsets = _offsets_from_packed_sizes(source, lengths)
    if total == 0:
        rows = torch.empty((0,), device=device, dtype=torch.long)
    else:
        lengths_dev = torch.as_tensor(lengths, device=device, dtype=torch.long)
        starts_dev = torch.as_tensor(starts, device=device, dtype=torch.long)
        batch_index = torch.repeat_interleave(
            torch.arange(len(lengths), device=device, dtype=torch.long),
            lengths_dev,
            output_size=total,
        )
        local = torch.arange(total, device=device, dtype=torch.long) - new_offsets.to(device=device)[batch_index]
        rows = offsets[:-1][batch_index] + starts_dev[batch_index] + local
    physical_shape = source._physical_shape.clone()
    physical_shape[:, dim_adj] = physical_shape.new_tensor(lengths)
    element_shapes = source._element_shapes
    if element_shapes is not None:
        element_shapes = tuple(
            (*shape[:dim_adj], length, *shape[dim_adj + 1 :])  # noqa: E203
            for shape, length in zip(element_shapes, lengths)
        )
    values = source.values().index_select(0, rows)
    result = type(source)._from_packed_raw(
        values,
        new_offsets,
        physical_shape,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=_outer_size(source, physical_shape, new_offsets, element_shapes),
        packed_sizes=lengths,
        element_shapes=element_shapes,
        validate=False,
    )
    return result if raw_output else result._packed_like_unchecked(values, reuse_wrapper=True)


def _packed_uniform_ragged_slice(
    source: NestedTensor, dim_adj: int, start: int, length: int, *, raw_output=False
) -> NestedTensor:
    r"""
    Keep the same span of the sole ragged dim in every sample, reading no per-sample extent.

    A layout whose ``__tensor_flatten__`` context drops the Python shape metadata has no
    per-sample lengths to slice with, so :func:`_packed_ragged_slice` cannot serve it under
    tracing. It does not need to: a span that is the same everywhere leaves every sample with
    exactly ``length`` rows, which makes both the offsets and the new ragged extent constants.
    """
    device = source.values().device
    offsets = source._offsets.to(device=device, dtype=torch.long)
    rows = (offsets[:-1] + start).unsqueeze(1) + torch.arange(length, device=device, dtype=torch.long)
    physical_shape = source._physical_shape.clone()
    physical_shape[:, dim_adj] = length
    batch_size = source._offsets.shape[0] - 1
    new_offsets = torch.arange(batch_size + 1, dtype=source._offsets.dtype, device=source._offsets.device) * length
    values = source.values().index_select(0, rows.reshape(-1))
    result = type(source)._from_packed_raw(
        values,
        new_offsets,
        physical_shape,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=source._logical_shape_from_components(replace_dims={dim_adj: length}),
        packed_sizes=None,
        element_shapes=None,
        validate=False,
    )
    return result if raw_output else result._packed_like_unchecked(values, reuse_wrapper=True)


def _packed_multi_ragged_slice(
    source: NestedTensor, dim_adj: int, start: int | slice, length: int | None = None
) -> NestedTensor:
    r"""Keep a span of a collapsed ragged axis using only output-sized row indices.

    Ragged order determines the source stride, not logical dimension order.
    The preceding ragged coordinates form a prefix, and each selected position
    carries the complete ragged suffix and static feature block. Repacking such
    spans generally copies, as the existing sole-ragged slice does; batch and
    static-axis slices retain their separate view paths.
    """
    selection = start if isinstance(start, slice) else None
    narrow_start = cast(int, start)
    narrow_length = cast(int, length)
    if _is_compiling() or any(
        _is_fake_tensor(tensor) for tensor in (source.values(), source._offsets, source._physical_shape)
    ):
        _compile_unsupported(
            "NestedTensor slice" if selection is not None else "torch.narrow",
            "multi-ragged slicing requires concrete eager extents; dynamic output cardinality "
            "and ragged partitions are not implemented",
        )

    ragged = tuple(source._varying_dims)
    axis = ragged.index(dim_adj)
    shapes = source._element_shapes
    if shapes is None:
        shapes = tuple(tuple(int(size) for size in shape) for shape in source._physical_shape.tolist())
    extents, suffixes, starts, lengths, counts = [], [], [], [], []
    step = (selection.step or 1) if selection is not None else 1
    for position, shape in enumerate(shapes):
        extent = int(shape[dim_adj])
        if selection is not None:
            resolved, stop, _ = selection.indices(extent)
            selected_length = len(range(resolved, stop, step))
        else:
            resolved = narrow_start + extent if narrow_start < 0 else narrow_start
            selected_length = narrow_length
            if resolved < 0 or resolved + selected_length > extent:
                raise RuntimeError(
                    f"start ({start}) + length ({length}) exceeds dimension size ({extent}) "
                    f"for NestedTensor element {position}."
                )
        prefix = math.prod(shape[dim] for dim in ragged[:axis])
        suffix = math.prod(shape[dim] for dim in ragged[axis + 1 :])  # noqa: E203
        extents.append(extent)
        suffixes.append(suffix)
        starts.append(resolved)
        lengths.append(selected_length)
        counts.append(prefix * selected_length * suffix)
    if not shapes and selection is None:
        # An empty batch still carries logical non-batch extents. Respect their
        # bounds instead of accepting every span merely because no samples exist.
        extent = int(source._max_physical_dims()[dim_adj])
        resolved = narrow_start + extent if narrow_start < 0 else narrow_start
        if resolved < 0 or resolved + narrow_length > extent:
            raise RuntimeError(f"start ({start}) + length ({length}) exceeds dimension size ({extent}).")

    packed_sizes = tuple(counts)
    new_offsets = _offsets_from_packed_sizes(source, packed_sizes)
    total = sum(counts)
    values = source.values()
    if total == 0:
        rows = torch.empty((0,), device=values.device, dtype=torch.long)
    else:
        device = values.device
        counts_dev = torch.tensor(counts, device=device, dtype=torch.long)
        batch_index = torch.repeat_interleave(
            torch.arange(len(shapes), device=device, dtype=torch.long), counts_dev, output_size=total
        )
        local = torch.arange(total, device=device, dtype=torch.long) - new_offsets.to(device=device)[batch_index]
        suffix = torch.tensor(suffixes, device=device, dtype=torch.long)[batch_index]
        extent = torch.tensor(extents, device=device, dtype=torch.long)[batch_index]
        resolved = torch.tensor(starts, device=device, dtype=torch.long)[batch_index]
        block = torch.tensor(lengths, device=device, dtype=torch.long)[batch_index] * suffix
        selected = local.remainder(block)
        rows = (
            source._offsets.to(device=device, dtype=torch.long)[batch_index]
            + torch.div(local, block, rounding_mode="floor") * extent * suffix
            + (resolved + torch.div(selected, suffix, rounding_mode="floor") * step) * suffix
            + selected.remainder(suffix)
        )

    physical_shape = source._physical_shape.clone()
    physical_shape[:, dim_adj] = physical_shape.new_tensor(lengths)
    element_shapes = tuple(
        (*shape[:dim_adj], selected_length, *shape[dim_adj + 1 :])  # noqa: E203
        for shape, selected_length in zip(shapes, lengths)
    )
    extent = int(source._max_physical_dims()[dim_adj])
    retained_length = len(range(*selection.indices(extent))) if selection is not None else narrow_length
    outer_size = _outer_size(source, physical_shape, new_offsets, element_shapes)
    if not shapes:
        outer_size = source._logical_shape_from_components(replace_dims={dim_adj: retained_length})
    return _packed_with_shape(
        source,
        values.index_select(0, rows),
        physical_shape,
        outer_size,
        offsets=new_offsets,
        permutation=source._permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _packed_sole_ragged_dim(source: NestedTensor, dim_adj: int) -> bool:
    r"""Whether ``dim_adj`` is the layout's only ragged dim and leads the packed order.

    A slice along it renumbers packed dim 0 and nothing else, so the sample's new row count is
    the span's length. With a second ragged level the row count is a product of two extents and
    the span no longer describes it.
    """
    return source._ragged_rank == 1 and _packed_inner_ragged_dim(source, dim_adj)


def _ragged_indexed_shape(
    source: NestedTensor,
    *,
    drop_dim: int | None = None,
    maxima: dict[int, int] | None = None,
    batch_first: bool | None = None,
) -> torch.Size:
    r"""Keep exact sample maxima for ragged results and retained extents for empty batches."""
    from .nested_tensor import _layout_scalar

    physical = list(source._max_physical_dims())
    if _batch_size(source) and not source._exact_ragged_maxima:
        for axis in source._varying_dims:
            if axis != drop_dim and (maxima is None or axis not in maxima):
                physical[axis] = _layout_scalar(source._physical_shape[:, axis].amax())
                torch._check(physical[axis] >= 0)
    if maxima is not None:
        for axis, size in maxima.items():
            physical[axis] = size
    if drop_dim is not None:
        physical.pop(drop_dim)
    return source._logical_shape_from_physical_dims(physical, batch_first=batch_first)


def _packed_symbolic_ragged_slice(source: NestedTensor, selectors: dict[int, slice]) -> NestedTensor:
    r"""Gather all sliced ragged coordinates in a single output-sized index."""
    from .nested_tensor import _packed_slice_bounds, _packed_slice_size_bindings

    shape = source._physical_shape
    ragged_dims = tuple(source._varying_dims)
    output_shape = shape.clone()
    starts = {}
    for dim, selector in selectors.items():
        starts[dim], lengths = _packed_slice_bounds(shape[:, dim], selector)
        output_shape[:, dim] = lengths

    # Bind only the final packed size. An intermediate gather would introduce
    # dynamic sizes unavailable in the single __getitem__ result.
    row_counts = output_shape[:, list(ragged_dims)].prod(dim=1)
    offsets = torch.cat((row_counts.new_zeros(1), row_counts.cumsum(0))).to(source._offsets.dtype)
    values = source.values()
    maxima = {}
    if _batch_size(source):
        total = None
        for dim in selectors:
            size, maximum = _packed_slice_size_bindings(output_shape[:, dim], total=total, row_counts=row_counts)
            total = size.shape[0]
            maxima[dim] = maximum.shape[0]
    else:
        total = values.shape[0]
        for dim, selector in selectors.items():
            maxima[dim] = source._offsets.new_empty(()).expand(source._max_physical_dims()[dim])[selector].shape[0]
    torch._check(total <= values.shape[0])
    device = values.device
    owners = torch.repeat_interleave(
        torch.arange(_batch_size(source), device=device), row_counts.to(device), output_size=total
    )
    local = torch.arange(total, device=device) - offsets.to(device)[owners]
    # Restore inner axes first so that every suffix has its original stride.
    for dim in reversed(ragged_dims):
        if dim not in selectors:
            continue
        suffix_dims = ragged_dims[ragged_dims.index(dim) + 1 :]
        stride = shape[:, list(suffix_dims)].prod(dim=1).to(device)[owners]
        length = output_shape[:, dim].to(device)[owners]
        position = local.div(stride, rounding_mode="floor")
        prefix = position.div(length, rounding_mode="floor")
        coordinate = position - prefix * length
        original = prefix * shape[:, dim].to(device)[owners] + starts[dim].to(device)[owners]
        step = 1 if selectors[dim].step is None else selectors[dim].step
        local = local + (original + coordinate * step - position) * stride
    rows = source._offsets.to(device)[owners] + local
    ragged_offsets = (
        (offsets,)
        if len(ragged_dims) == 1
        else _tensor_backed_ragged_offsets(output_shape, ragged_dims, dtype=offsets.dtype)
    )
    result = _packed_with_shape(
        source,
        values.index_select(0, rows),
        output_shape,
        _ragged_indexed_shape(source, maxima=maxima),
        offsets=offsets,
        permutation=source._permutation,
        ragged_offsets=ragged_offsets,
        force_explicit_ragged_dims=ragged_dims,
        raw_output=True,
    )
    if "_compile_ragged_extents" not in vars(result):
        result._ragged_extents = result._new_ragged_extents()
    result._exact_ragged_maxima = bool(_batch_size(source))
    return result


def _packed_without_dim(
    source: NestedTensor, dim_adj: int, values: Tensor, *, offsets: Tensor | None = None, raw_output=False
) -> NestedTensor:
    r"""Rebuild after a static or singleton ragged dim has been consumed."""
    keep_dims = tuple(dim for dim in range(int(source._physical_shape.size(1))) if dim != dim_adj)
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(keep_dims=keep_dims)
    batch_first = _get_batch_dim(source) == 0 or dim_adj == 0
    logical_shape = (
        _ragged_indexed_shape(source, drop_dim=dim_adj, batch_first=batch_first)
        if offsets is not None
        else source._logical_shape_from_components(keep_dims=keep_dims, batch_first=batch_first)
    )
    ragged_offsets = None
    if offsets is not None:
        ragged_dims = tuple(keep_dims.index(dim) for dim in source._varying_dims if dim != dim_adj)
        if len(ragged_dims) == 1:
            ragged_offsets = (offsets,)
        elif ragged_dims:
            ragged_offsets = _tensor_backed_ragged_offsets(shape, ragged_dims, dtype=offsets.dtype)
    return _packed_with_shape(
        source,
        values,
        shape,
        logical_shape,
        offsets=offsets,
        permutation=source._project_permutation(keep_dims=keep_dims),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        ragged_offsets=ragged_offsets,
        preserve_ragged_offsets=dim_adj not in source._varying_dims,
        batch_first=batch_first,
        raw_output=raw_output,
    )


def _graph_meta_equal(lhs: Tensor, rhs: Tensor, message: str) -> bool:
    r"""Compare metadata tensors under tracing, deferring the value comparison to a runtime assertion."""
    from .nested_tensor import NestedTensor

    return NestedTensor._meta_tensor_equal(lhs, rhs, message, runtime_assert=True)


def _same_batch_meta(lhs: NestedTensor, rhs: NestedTensor) -> bool:
    if _batch_size(lhs) != _batch_size(rhs) or lhs.batch_first != rhs.batch_first:
        return False
    if _is_compiling() and lhs._packed_sizes is None:
        return _graph_meta_equal(lhs._offsets, rhs._offsets, "NestedTensor packed matmul requires matching row splits")
    if _is_fake_tensor(lhs._offsets) or _is_fake_tensor(rhs._offsets):
        return lhs._packed_sizes is not None and lhs._packed_sizes == rhs._packed_sizes
    return _offsets_match_identity_if_fake(lhs._offsets, rhs._offsets)


def _packed_pair_indices_from_sizes(
    source: NestedTensor,
    sizes: tuple[int, ...],
) -> tuple[Tensor, Tensor, tuple[int, ...]]:
    pair_sizes = tuple(int(size) * int(size) for size in sizes)
    total = sum(pair_sizes)
    device = source.values().device
    sizes_tensor = torch.tensor(sizes, device=device, dtype=torch.long)
    pair_sizes_tensor = torch.tensor(pair_sizes, device=device, dtype=torch.long)
    seq = torch.repeat_interleave(
        torch.arange(len(sizes), device=device, dtype=torch.long),
        pair_sizes_tensor,
        output_size=total,
    )
    if total == 0:
        empty = torch.empty((0,), device=device, dtype=torch.long)
        return empty, empty, pair_sizes
    pair_starts = torch.cumsum(pair_sizes_tensor, 0) - pair_sizes_tensor
    local = torch.arange(total, device=device, dtype=torch.long) - pair_starts.index_select(0, seq)
    offsets = _offsets_from_packed_sizes(source, sizes).to(device=device, dtype=torch.long)
    lengths = sizes_tensor.index_select(0, seq)
    starts = offsets[:-1].index_select(0, seq)
    query = starts + torch.div(local, lengths, rounding_mode="floor")
    key = starts + torch.remainder(local, lengths)
    return query, key, pair_sizes


def _packed_pair_indices(source: NestedTensor) -> tuple[Tensor, Tensor, tuple[int, ...]] | None:
    if source._packed_sizes is None and (_is_compiling() or _is_fake_tensor(source._offsets)):
        return None
    return _packed_pair_indices_from_sizes(source, _resolved_packed_sizes(source, "torch.matmul"))


def _packed_pair_indices_from_offsets(source: NestedTensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build the same pair indices and per-sample lengths from row splits alone.

    The pair count is the sum of the squared lengths, which no tensor-backed layout reports as a
    Python integer, so it enters the graph as the unbacked size of the index tensors.
    """
    offsets = source.packed_offsets(dtype=torch.long)
    lengths = offsets[1:] - offsets[:-1]
    device = source.values().device
    query, key = _complementary_square_indices(lengths, device, source.values().shape[0])
    return query, key, lengths


def _packed_pair_indices_for_square(source: NestedTensor, square: NestedTensor) -> tuple[Tensor, Tensor]:
    r"""Pair indices of ``square`` against ``source`` rows when the pair count is already a graph size.

    ``square`` packs one ``length × length`` block per sample of ``source``, so its row count is
    the sum of the squared lengths. Reading that count off ``square.values()`` keeps the contraction
    free of a fresh data-dependent size: the count entered the graph when ``square`` was built.
    """
    device = source.values().device
    offsets = source.packed_offsets(device=device, dtype=torch.long)
    lengths = offsets[1:] - offsets[:-1]
    pair_sizes = lengths * lengths
    total = square.values().shape[0]
    sample = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=device, dtype=torch.long),
        pair_sizes,
        output_size=total,
    )
    pair_starts = torch.cumsum(pair_sizes, 0) - pair_sizes
    local = torch.arange(total, device=device, dtype=torch.long) - pair_starts.index_select(0, sample)
    widths = lengths.index_select(0, sample)
    starts = offsets[:-1].index_select(0, sample)
    query = starts + torch.div(local, widths, rounding_mode="floor")
    key = starts + torch.remainder(local, widths)
    return query, key


def _packed_contraction_in_element_order(lhs: NestedTensor, rhs: NestedTensor, prefix_rank: int, rank: int) -> bool:
    r"""Whether both operands keep their static dims in element order, so packed tails contract as they stand."""
    lhs_static = (*range(prefix_rank), rank - 1)
    rhs_static = (*range(prefix_rank), prefix_rank)
    return lhs._static_dims == lhs_static and rhs._static_dims == rhs_static


def _jagged_outer_matmul_meta(lhs: NestedTensor, rhs: NestedTensor) -> tuple[int, tuple[int, ...] | None] | None:
    rank = int(lhs._physical_shape.size(1))
    if rank < 2 or int(rhs._physical_shape.size(1)) != rank:
        return None
    prefix_rank = rank - 2
    if lhs._varying_dims != (prefix_rank,) or rhs._varying_dims != (rank - 1,):
        return None
    if lhs.values().dim() != rank or rhs.values().dim() != rank:
        return None
    if tuple(lhs.values().shape[1:]) != tuple(rhs.values().shape[1:]):
        return None
    if _is_compiling() and not _packed_contraction_in_element_order(lhs, rhs, prefix_rank, rank):
        return None
    if not _same_batch_meta(lhs, rhs):
        return None
    if lhs._element_shapes is not None and rhs._element_shapes is not None and lhs._packed_sizes is not None:
        if rhs._packed_sizes != lhs._packed_sizes:
            return None
        for lhs_shape, rhs_shape in zip(lhs._element_shapes, rhs._element_shapes):
            if len(lhs_shape) != rank or len(rhs_shape) != rank:
                return None
            if lhs_shape[:prefix_rank] != rhs_shape[:prefix_rank]:
                return None
            if lhs_shape[prefix_rank] != rhs_shape[-1] or lhs_shape[-1] != rhs_shape[prefix_rank]:
                return None
        return prefix_rank, tuple(int(size) for size in lhs._packed_sizes)
    # Tensor-backed layouts carry no Python shape caches; compare the metadata tensors instead.
    if _is_compiling():
        # Both operands pack a single ragged dimension, so the matching row splits already state
        # that every matched extent agrees, and the contracted extents are the compared tails.
        return prefix_rank, None
    if _is_fake_tensor(lhs._offsets) or _is_fake_tensor(rhs._offsets):
        return None
    lhs_shape, rhs_shape = lhs._physical_shape, rhs._physical_shape
    if lhs_shape.shape != rhs_shape.shape or not torch.equal(lhs._offsets, rhs._offsets):
        return None
    if not torch.equal(lhs_shape[:, :prefix_rank], rhs_shape[:, :prefix_rank]):
        return None
    if not torch.equal(lhs_shape[:, prefix_rank], rhs_shape[:, rank - 1]):
        return None
    if not torch.equal(lhs_shape[:, rank - 1], rhs_shape[:, prefix_rank]):
        return None
    return prefix_rank, _resolved_packed_sizes(lhs, "torch.matmul")


def _jagged_square_contract_layout(lhs: NestedTensor, rhs: NestedTensor, prefix_rank: int, rank: int) -> bool:
    r"""Whether a square score operand contracts against a jagged operand, judged from tensor metadata alone."""
    if lhs._static_dims != tuple(range(prefix_rank)):
        return False
    if rhs._static_dims != (*range(prefix_rank), *range(prefix_rank + 1, rank)):
        return False
    lhs_shape, rhs_shape = lhs._physical_shape, rhs._physical_shape
    extent = rhs_shape[:, prefix_rank]
    message = "NestedTensor packed matmul requires scores squared over the contracted extent"
    if not _graph_meta_equal(lhs_shape[:, prefix_rank], extent, message):
        return False
    if not _graph_meta_equal(lhs_shape[:, prefix_rank + 1], extent, message):
        return False
    lengths = rhs.packed_offsets(dtype=torch.long)
    lengths = lengths[1:] - lengths[:-1]
    pair_offsets = torch.nn.functional.pad(lengths.square().cumsum(0), (1, 0))
    return _graph_meta_equal(
        lhs.packed_offsets(dtype=torch.long),
        pair_offsets,
        "NestedTensor packed matmul requires row-major square score storage",
    )


def _jagged_contract_matmul_meta(lhs: NestedTensor, rhs: NestedTensor) -> tuple[int, tuple[int, ...] | None] | None:
    rank = int(rhs._physical_shape.size(1))
    if rank < 2 or int(lhs._physical_shape.size(1)) != rank:
        return None
    prefix_rank = rank - 2
    if _batch_size(lhs) != _batch_size(rhs) or lhs.batch_first != rhs.batch_first:
        return None
    if lhs._varying_dims not in ((prefix_rank, prefix_rank + 1), (prefix_rank + 1, prefix_rank)):
        return None
    if rhs._varying_dims != (prefix_rank,):
        return None
    if lhs.values().dim() != rank - 1 or rhs.values().dim() != rank:
        return None
    if tuple(lhs.values().shape[1:]) != tuple(rhs.values().shape[1:-1]):
        return None
    if lhs._element_shapes is not None and rhs._element_shapes is not None and rhs._packed_sizes is not None:
        pair_sizes = tuple(int(size) * int(size) for size in rhs._packed_sizes)
        if lhs._packed_sizes != pair_sizes:
            return None
        for lhs_shape, rhs_shape in zip(lhs._element_shapes, rhs._element_shapes):
            if len(lhs_shape) != rank or len(rhs_shape) != rank:
                return None
            if lhs_shape[:prefix_rank] != rhs_shape[:prefix_rank]:
                return None
            if lhs_shape[prefix_rank] != rhs_shape[prefix_rank] or lhs_shape[prefix_rank + 1] != rhs_shape[prefix_rank]:
                return None
        if not _is_fake_tensor(lhs._offsets) and not torch.equal(
            lhs._offsets, _offsets_from_packed_sizes(lhs, pair_sizes)
        ):
            return None
        return prefix_rank, tuple(int(size) for size in rhs._packed_sizes)
    # Tensor-backed layouts carry no Python shape caches; compare the metadata tensors instead.
    if _is_compiling():
        if not _jagged_square_contract_layout(lhs, rhs, prefix_rank, rank):
            return None
        return prefix_rank, None
    if _is_fake_tensor(lhs._offsets) or _is_fake_tensor(rhs._offsets):
        return None
    lhs_shape, rhs_shape = lhs._physical_shape, rhs._physical_shape
    if lhs_shape.shape != rhs_shape.shape:
        return None
    if not torch.equal(lhs_shape[:, :prefix_rank], rhs_shape[:, :prefix_rank]):
        return None
    if not torch.equal(lhs_shape[:, prefix_rank], rhs_shape[:, prefix_rank]):
        return None
    if not torch.equal(lhs_shape[:, prefix_rank + 1], rhs_shape[:, prefix_rank]):
        return None
    sizes = _resolved_packed_sizes(rhs, "torch.matmul")
    pair_sizes = tuple(size * size for size in sizes)
    if not torch.equal(lhs._offsets, _offsets_from_packed_sizes(lhs, pair_sizes)):
        return None
    return prefix_rank, sizes


def _packed_jagged_matmul_kind(lhs, rhs) -> str | None:
    from .nested_tensor import NestedTensor

    if not isinstance(lhs, NestedTensor) or not isinstance(rhs, NestedTensor):
        return None
    if _jagged_outer_matmul_meta(lhs, rhs) is not None:
        return "outer"
    if _jagged_contract_matmul_meta(lhs, rhs) is not None:
        return "contract"
    return None


def _packed_jagged_outer_matmul(lhs: NestedTensor, rhs: NestedTensor) -> NestedTensor | None:
    meta = _jagged_outer_matmul_meta(lhs, rhs)
    if meta is None:
        return None
    prefix_rank, _ = meta
    pair_indices = _packed_pair_indices(lhs)
    if pair_indices is None:
        return _packed_jagged_outer_matmul_from_offsets(lhs, rhs, prefix_rank)
    query, key, pair_sizes = pair_indices
    values = _bmm_product_values(lhs.values(), rhs.values(), "outer", (query, key))
    keep_dims = (*range(prefix_rank), prefix_rank, prefix_rank)
    shape, _, element_shapes = lhs._shape_meta_from_components(keep_dims=keep_dims)
    return _packed_with_shape(
        lhs,
        values,
        shape,
        lhs._logical_shape_from_components(keep_dims=keep_dims),
        offsets=_offsets_from_packed_sizes(lhs, pair_sizes),
        permutation=(prefix_rank, prefix_rank + 1, *range(prefix_rank)),
        packed_sizes=pair_sizes,
        element_shapes=element_shapes,
    )


def _packed_jagged_outer_matmul_from_offsets(
    lhs: NestedTensor,
    rhs: NestedTensor,
    prefix_rank: int,
) -> NestedTensor:
    r"""Contract matched packed rows into square elements when only row splits describe the sizes."""
    query, key, lengths = _packed_pair_indices_from_offsets(lhs)
    values = _bmm_product_values(lhs.values(), rhs.values(), "outer", (query, key))
    result = _restore_complementary_square_prefix(lhs.packed_with_square_lengths(values, lengths), prefix_rank)
    if values.requires_grad:
        return result._packed_like_unchecked(values)
    return result


def _packed_jagged_contract_matmul(lhs: NestedTensor, rhs: NestedTensor) -> NestedTensor | None:
    meta = _jagged_contract_matmul_meta(lhs, rhs)
    if meta is None:
        return None
    pair_indices = _packed_pair_indices(rhs)
    if pair_indices is None:
        query, key = _packed_pair_indices_for_square(rhs, lhs)
    else:
        query, key, _ = pair_indices
    if lhs._varying_dims[0] > lhs._varying_dims[1]:
        query, key = key, query
    values = _bmm_product_values(lhs.values(), rhs.values(), "contract", (query, key))
    return rhs._packed_like_unchecked(values)


def _packed_jagged_matmul(lhs: NestedTensor, rhs: NestedTensor) -> NestedTensor | None:
    output = _packed_jagged_outer_matmul(lhs, rhs)
    if output is not None:
        return output
    return _packed_jagged_contract_matmul(lhs, rhs)


def _packed_square_softmax(
    source: NestedTensor,
    dim_adj: int,
    *,
    log: bool,
    half_to_float: bool = False,
) -> NestedTensor | None:
    rank = int(source._physical_shape.size(1))
    if rank < 2:
        return None
    prefix_rank = rank - 2
    if dim_adj != prefix_rank + 1 or source._varying_dims != (prefix_rank, prefix_rank + 1):
        return None
    if source.values().dim() != rank - 1:
        return None
    if source._element_shapes is not None and source._packed_sizes is not None:
        sizes = []
        for shape in source._element_shapes:
            if len(shape) != rank or shape[prefix_rank] != shape[prefix_rank + 1]:
                return None
            sizes.append(int(shape[prefix_rank]))
        sizes_tuple = tuple(sizes)
        if tuple(size * size for size in sizes_tuple) != source._packed_sizes:
            return None
    else:
        # Tensor-backed layouts carry no Python shape caches; read the square extents off the shape tensor.
        if _is_compiling() or _is_fake_tensor(source._offsets):
            return None
        shape_tensor = source._physical_shape
        if not torch.equal(shape_tensor[:, prefix_rank], shape_tensor[:, prefix_rank + 1]):
            return None
        sizes_tuple = tuple(int(size) for size in shape_tensor[:, prefix_rank].tolist())
        pair_sizes = tuple(size * size for size in sizes_tuple)
        if not torch.equal(source._offsets, _offsets_from_packed_sizes(source, pair_sizes)):
            return None
    query, _, _ = _packed_pair_indices_from_sizes(source, sizes_tuple)
    total = sum(sizes_tuple)
    source_values = source.values()
    values = (
        source_values.float()
        if half_to_float or source_values.dtype in (torch.float16, torch.bfloat16)
        else source_values
    )
    tail = tuple(values.shape[1:])
    segment = query.reshape((-1, *([1] * len(tail)))).expand((-1, *tail))
    max_values = values.new_full((total, *tail), float("-inf"))
    max_values = max_values.scatter_reduce(0, segment, values, "amax", include_self=False)
    shifted = values - max_values.index_select(0, query)
    exp_values = torch.exp(shifted)
    sums = values.new_zeros((total, *tail)).index_add(0, query, exp_values)
    out_values = shifted - torch.log(sums.index_select(0, query)) if log else exp_values / sums.index_select(0, query)
    if not half_to_float and out_values.dtype != source_values.dtype:
        out_values = out_values.to(dtype=source_values.dtype)
    return source._packed_like_unchecked(out_values)


def _canonical_static_layout(source: NestedTensor) -> NestedTensor:
    r"""Put static packed axes in logical order without changing ragged row coordinates."""
    static_dims = tuple(sorted(source._static_dims))
    if static_dims == source._static_dims:
        return source
    values = source.values().permute(0, *(1 + source._static_dims.index(dim) for dim in static_dims))
    return _packed_with_shape(
        source,
        values,
        source._physical_shape,
        source._logical_shape,
        permutation=(*source._varying_dims, *static_dims),
        packed_sizes=source._packed_sizes,
        element_shapes=source._element_shapes,
        preserve_ragged_offsets=True,
    )


def _has_static_matrix_axes(source: NestedTensor) -> bool:
    rank = source._physical_shape.size(1)
    return rank >= 2 and rank - 2 in source._static_dims and rank - 1 in source._static_dims


def _has_static_last_axis(source: NestedTensor) -> bool:
    return source._physical_shape.size(1) - 1 in source._static_dims


def _matmul_is_exact_bmm(lhs, rhs) -> bool:
    from .nested_tensor import NestedTensor

    if not isinstance(lhs, Tensor) or not isinstance(rhs, Tensor) or lhs.dim() != 3 or rhs.dim() != 3:
        return False
    if isinstance(lhs, NestedTensor) == isinstance(rhs, NestedTensor):
        return False
    nested, dense = (lhs, rhs) if isinstance(lhs, NestedTensor) else (rhs, lhs)
    return nested.values().dim() == 2 and dense.shape[0] == _batch_size(nested)


def _matmul_has_packed_path(lhs, rhs) -> bool:
    from .nested_tensor import NestedTensor

    if _matmul_is_exact_bmm(lhs, rhs):
        return True
    if isinstance(lhs, NestedTensor):
        if isinstance(rhs, NestedTensor):
            return (
                (lhs._has_same_structure(rhs) and _has_static_matrix_axes(lhs) and _has_static_matrix_axes(rhs))
                or (_packed_jagged_matmul_kind(lhs, rhs) is not None)
                or (
                    lhs.values().dim() == rhs.values().dim() == 4
                    and _complementary_singleton_square_operands(lhs, rhs) is not None
                )
            )
        return isinstance(rhs, Tensor) and _has_static_last_axis(lhs) and lhs.values().dim() >= 2 and rhs.dim() <= 2
    if isinstance(rhs, NestedTensor):
        if isinstance(lhs, Tensor) and lhs.dim() <= 2 and _has_static_matrix_axes(rhs):
            return True
        if not isinstance(lhs, Tensor) or rhs.values().dim() != 2:
            return False
        if lhs.dim() == 2 and 0 not in rhs._varying_dims:
            return True
        return lhs.dim() >= 2 and _uniform_matrix_extents(rhs) is not None
    return False


def _uniform_matrix_extents(source: NestedTensor) -> tuple[int, int] | None:
    r"""Return ``(rows, cols)`` when every 2-D element has the same shape, so the batch views as ``[B, rows, cols]``."""
    if source._physical_shape.size(1) != 2 or 1 in source._varying_dims:
        return None
    rows = _uniform_physical_extent(source._physical_shape, 0)
    cols = _uniform_physical_extent(source._physical_shape, 1)
    if rows is None or cols is None:
        return None
    return rows, cols


def _from_uniform_batched_output(source: NestedTensor, batched_values: Tensor) -> NestedTensor:
    r"""Wrap a batch-major tensor ``[B, *shape]`` as a NestedTensor with uniform per-element shape."""
    batch_size = _batch_size(source)
    elem_shape: tuple[int, ...] = tuple(int(x) for x in batched_values.shape[1:])
    permutation: tuple[int, ...]
    if not elem_shape:
        out_values = batched_values.reshape(batch_size)
        out_offsets = torch.arange(batch_size + 1, dtype=source._offsets.dtype, device=source._offsets.device)
        out_shape = source._physical_shape.new_empty((batch_size, 0))
        packed_sizes = tuple(1 for _ in range(batch_size))
        element_shapes = cast(tuple[tuple[int, ...], ...], tuple(() for _ in range(batch_size)))
        permutation = ()
    else:
        lengths = source._offsets.new_full((batch_size,), elem_shape[0])
        out_offsets = torch.empty((batch_size + 1,), dtype=source._offsets.dtype, device=source._offsets.device)
        out_offsets[0] = 0
        if lengths.numel() > 0:
            out_offsets[1:] = torch.cumsum(lengths, dim=0)
        out_shape = source._physical_shape.new_tensor(elem_shape).reshape(1, -1).expand(batch_size, -1).clone()
        out_values = batched_values.reshape(batch_size * elem_shape[0], *elem_shape[1:])
        packed_sizes = tuple(int(elem_shape[0]) for _ in range(batch_size))
        element_shapes = tuple(elem_shape for _ in range(batch_size))
        permutation = source._permutation_after_replacing_trailing_dims(
            max(source._physical_shape.size(1) - 1, 0), len(elem_shape[1:])
        )
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        source._logical_shape_from_physical_dims(elem_shape),
        offsets=out_offsets,
        permutation=permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _reduce_non_ragged_packed(source: NestedTensor, out_values: Tensor, dim_adj: int, keepdim: bool):
    r"""Wrap non-ragged dim reductions on packed values as a NestedTensor."""
    if keepdim:
        out_shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims={dim_adj: 1})
    else:
        keep_dims = tuple(i for i in range(source._physical_shape.size(1)) if i != dim_adj)
        out_shape, packed_sizes, element_shapes = source._shape_meta_from_components(keep_dims=keep_dims)
    permutation = source._permutation if keepdim else source._project_permutation(keep_dims=keep_dims)
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        (
            source._logical_shape_from_components(replace_dims={dim_adj: 1})
            if keepdim
            else source._logical_shape_from_components(keep_dims=keep_dims)
        ),
        permutation=permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _reduce_non_ragged_packed_dims(source: NestedTensor, out_values: Tensor, dims_adj: tuple[int, ...], keepdim: bool):
    r"""Wrap non-ragged multi-dim reductions on packed values as a NestedTensor."""
    dims_adj = tuple(sorted({int(d) for d in dims_adj}))
    if keepdim:
        out_shape, packed_sizes, element_shapes = source._shape_meta_from_components(
            replace_dims={int(d): 1 for d in dims_adj}
        )
        return _packed_with_shape(
            source,
            out_values,
            out_shape,
            source._logical_shape_from_components(replace_dims={int(d): 1 for d in dims_adj}),
            permutation=source._permutation,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            preserve_ragged_offsets=True,
        )

    keep_dims = tuple(i for i in range(source._physical_shape.size(1)) if i not in set(dims_adj))
    out_shape, packed_sizes, element_shapes = source._shape_meta_from_components(keep_dims=keep_dims)
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        source._logical_shape_from_components(keep_dims=keep_dims),
        permutation=source._project_permutation(keep_dims=keep_dims),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _has_single_packed_ragged_dim(source: NestedTensor, dim_adj: int) -> bool:
    rank = int(source._physical_shape.size(1))
    static_dims = tuple(dim for dim in range(rank) if dim != dim_adj)
    return (
        source._varying_dims == (dim_adj,)
        and source._static_dims == static_dims
        and tuple(source._permutation or tuple(range(rank))) == (dim_adj, *static_dims)
    )


def _has_segment_reducible_ragged_dim(source: NestedTensor, dim_adj: int) -> bool:
    r"""Whether one ragged dimension leads packed values for a segmented reduction.

    Unlike :func:`_has_single_packed_ragged_dim`, this permits the remaining
    static dimensions to use any valid packed order.  Segmented reductions run
    along packed axis 0 and restore that static tail to logical physical order
    before returning a dense batch-major result.
    """
    permutation = tuple(source._permutation or tuple(range(int(source._physical_shape.size(1)))))
    return source._varying_dims == (dim_adj,) and permutation[:1] == (dim_adj,)


def _restore_segment_batch_dim(
    source: NestedTensor,
    output: Tensor,
    dim_adj: int,
    keepdim: bool,
) -> Tensor:
    r"""Move a batch-major segment result to the logical batch position."""
    return _restore_multi_dim_batch_dim(source, output, (dim_adj,), keepdim)


def _restore_multi_dim_batch_dim(
    source: NestedTensor,
    output: Tensor,
    dims_adj,
    keepdim: bool,
) -> Tensor:
    r"""Restore the logical batch position after removing the reduced dimensions."""
    if not source.batch_first and (keepdim or 0 not in dims_adj) and output.dim() > 1:
        return output.movedim(0, 1)
    return output


def _format_segment_reduction(
    source: NestedTensor,
    output: Tensor,
    dim_adj: int,
    keepdim: bool,
) -> Tensor:
    r"""Insert a kept physical dimension and restore the logical batch position."""
    if keepdim:
        output = output.unsqueeze(1 + dim_adj)
    return _restore_segment_batch_dim(source, output, dim_adj, keepdim)


def _format_permuted_segment_reduction(
    source: NestedTensor,
    output: Tensor,
    dim_adj: int,
    keepdim: bool,
) -> Tensor:
    r"""Restore a segmented output whose tail follows packed static order."""
    logical_static = tuple(dim for dim in range(int(source._physical_shape.size(1))) if dim != dim_adj)
    packed_static = source._static_dims
    if packed_static != logical_static:
        output = output.permute(0, *(1 + packed_static.index(dim) for dim in logical_static))
    return _format_segment_reduction(source, output, dim_adj, keepdim)


def _check_nonempty_extrema_segments(source: NestedTensor, func) -> None:
    r"""Match dense extrema errors when any ragged reduction segment is empty."""
    if source._packed_sizes is not None:
        has_empty = any(int(size) == 0 for size in source._packed_sizes)
    elif _is_compiling() or _is_fake_tensor(source._offsets):
        has_empty = False
    else:
        has_empty = bool((source._offsets[1:] == source._offsets[:-1]).any())
    if has_empty:
        op_name = "argmax" if func is aten.argmax.default else "argmin"
        if func in (aten.max.dim, aten.min.dim):
            op_name = "max" if func is aten.max.dim else "min"
        raise IndexError(f"{op_name}(): Expected reduction dim to have non-zero size.")


def _segment_sum(source: NestedTensor, values: Tensor, lengths: Tensor) -> Tensor:
    segment_reduce = getattr(torch, "segment_reduce", None)
    if segment_reduce is not None and values.dtype.is_floating_point and not values.dtype.is_complex:
        return segment_reduce(values, reduce="sum", lengths=lengths)
    out = values.new_zeros((_batch_size(source), *values.shape[1:]))
    batch_idx = source.packed_batch_indices(device=values.device)
    return out.index_add(0, batch_idx, values)


def _segment_extrema_values(source: NestedTensor, values: Tensor, lengths: Tensor, *, largest: bool) -> Tensor | None:
    if values.dtype.is_complex:
        return None
    segment_reduce = getattr(torch, "segment_reduce", None)
    if segment_reduce is not None and values.dtype.is_floating_point:
        return segment_reduce(values, reduce="max" if largest else "min", lengths=lengths)
    out = values.new_full((_batch_size(source), *values.shape[1:]), _topk_fill_value(values.dtype, largest=largest))
    batch_idx = source.packed_batch_indices(device=values.device)
    index = batch_idx.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
    return out.scatter_reduce(0, index, values, "amax" if largest else "amin", include_self=False)


def _matches_extrema(values: Tensor, extrema: Tensor) -> Tensor:
    matches = values == extrema
    if values.dtype.is_floating_point:
        matches = matches | (torch.isnan(values) & torch.isnan(extrema))
    return matches


def _segment_extrema_indices(source: NestedTensor, values: Tensor, extrema: Tensor) -> Tensor:
    batch_idx = source.packed_batch_indices(device=values.device)
    local_idx = source.packed_local_indices(device=values.device)
    selected = extrema.index_select(0, batch_idx)
    matches = _matches_extrema(values, selected)
    if values.dim() > 1:
        local_idx = local_idx.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
        batch_idx = batch_idx.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
    sentinel = values.shape[0]
    candidates = torch.where(matches, local_idx, torch.full_like(local_idx, sentinel))
    indices = torch.full((_batch_size(source), *values.shape[1:]), sentinel, device=values.device, dtype=torch.long)
    return indices.scatter_reduce(0, batch_idx, candidates, "amin", include_self=True)


def _segment_arg_extrema_ragged_dim(
    source: NestedTensor,
    dim_adj: int,
    keepdim: bool,
    *,
    largest: bool,
) -> Tensor | None:
    if not _has_single_packed_ragged_dim(source, dim_adj):
        return None
    _check_nonempty_extrema_segments(source, aten.argmax.default if largest else aten.argmin.default)
    values = source.values()
    offsets = source.ragged_level_offsets(0, device=values.device, dtype=torch.long)
    extrema = _segment_extrema_values(source, values, offsets[1:] - offsets[:-1], largest=largest)
    if extrema is None:
        return None
    indices = _segment_extrema_indices(source, values, extrema)
    return _format_segment_reduction(source, indices, dim_adj, keepdim)


def _segment_max_min_ragged_dim(
    source: NestedTensor,
    dim_adj: int,
    keepdim: bool,
    *,
    largest: bool,
) -> tuple[Tensor, Tensor] | None:
    if not _has_single_packed_ragged_dim(source, dim_adj):
        return None
    _check_nonempty_extrema_segments(source, aten.max.dim if largest else aten.min.dim)
    values = source.values()
    offsets = source.ragged_level_offsets(0, device=values.device, dtype=torch.long)
    extrema = _segment_extrema_values(source, values, offsets[1:] - offsets[:-1], largest=largest)
    if extrema is None:
        return None
    indices = _segment_extrema_indices(source, values, extrema)
    starts = offsets[:-1].reshape(-1, *([1] * (indices.dim() - 1)))
    extrema = torch.gather(values, 0, indices + starts)
    return (
        _format_segment_reduction(source, extrema, dim_adj, keepdim),
        _format_segment_reduction(source, indices, dim_adj, keepdim),
    )


def _segment_count_nonzero_ragged_dim(source: NestedTensor, dim_adj: int) -> Tensor | None:
    if not _has_single_packed_ragged_dim(source, dim_adj):
        return None
    values = source.values().ne(0).to(dtype=torch.long)
    offsets = source.ragged_level_offsets(0, device=values.device, dtype=torch.long)
    output = _segment_sum(source, values, offsets[1:] - offsets[:-1])
    return _restore_segment_batch_dim(source, output, dim_adj, keepdim=False)


def _resolve_vector_norm_ord(ord_value) -> float | None:
    if ord_value is None:
        return 2.0
    if isinstance(ord_value, bool) or not isinstance(ord_value, (int, float)):
        return None
    ord_float = float(ord_value)
    if math.isnan(ord_float) or math.isinf(ord_float) or ord_float < 0.0:
        return None
    return ord_float


class _GroupedVectorNorm(torch.autograd.Function):
    r"""Reduce positive finite vector norms with the native zero-gradient convention."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values, groups, output_size, order):
        carrier = _numeric_reduction_values(values, values.dtype, mean=False)
        powers = carrier.ne(0).to(carrier.dtype) if order == 0 else carrier.abs().pow(order)
        sums = powers.new_zeros((output_size, *powers.shape[1:])).index_add(0, groups, powers)
        result = sums if order == 0 else sums.pow(1.0 / order)
        return result.to(values.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        values, groups, _, order = inputs
        ctx.order = order
        ctx.save_for_backward(values, groups, output)
        ctx.save_for_forward(values, groups, output)

    @staticmethod
    def _derivative(values, norms, order):
        if order == 2:
            # A zero coordinate in a nonzero vector still has curvature 1 / norm.
            return torch.where(norms == 0, 0, values / torch.where(norms == 0, 1, norms))
        zero = (values == 0) | (norms == 0)
        magnitudes = torch.where(zero, 1, values.abs())
        safe_norms = torch.where(zero, 1, norms)
        derivative = values.sign() * magnitudes.pow(order - 1) / safe_norms.pow(order - 1)
        return torch.where(zero, 0, derivative)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.order == 0:
            return None, None, None, None
        values, groups, output = ctx.saved_tensors
        derivative = _GroupedVectorNorm._derivative(values, output.index_select(0, groups), ctx.order)
        return grad_output.index_select(0, groups) * derivative, None, None, None

    @staticmethod
    def jvp(ctx, tangent, *unused):
        values, groups, output = ctx.saved_tensors
        if ctx.order == 0:
            return torch.zeros_like(output)
        derivative = _GroupedVectorNorm._derivative(values, output.index_select(0, groups), ctx.order)
        result = torch.zeros_like(output).index_add(0, groups, tangent * derivative)
        return torch.where(output == 0, 0, result) if ctx.order == 2 else result


def _segment_vector_norm_ragged_dim(
    source: NestedTensor,
    ord_value,
    dim_adj: int | None,
    keepdim: bool,
    *,
    dtype: torch.dtype | None,
) -> NestedTensor | None:
    if dim_adj is not None and not _has_single_packed_ragged_dim(source, dim_adj):
        return None
    if dim_adj is None and not _has_single_packed_ragged_dim(source, 0):
        return None

    ord_float = _resolve_vector_norm_ord(ord_value)
    if ord_float is None or not source.values().dtype.is_floating_point or source.values().dtype.is_complex:
        return None

    # Validate requested dtype with the native API before casting packed values.
    aten.linalg_vector_norm.default(source.values()[:0], ord_value, None, False, dtype=dtype)
    values = source.values() if dtype is None else source.values().to(dtype=dtype)
    groups = source.packed_batch_indices(device=values.device)
    if dim_adj is None and values.dim() > 1:
        width = math.prod(values.shape[1:])
        values = values.reshape(-1)
        groups = groups[:, None].expand(-1, width).reshape(-1)
    out = _GroupedVectorNorm.apply(values, groups, _batch_size(source), ord_float)

    if dim_adj is None and keepdim:
        out = out.reshape(_batch_size(source), *([1] * int(source._physical_shape.size(1))))
    elif dim_adj is not None and keepdim:
        out = out.unsqueeze(1 + dim_adj)
    return _from_uniform_batched_output(source, out)


def _boolean_reduction_kind(func) -> tuple[str, bool] | None:
    if func in (aten.any.dim, aten.any.dims):
        return "amax", False
    if func in (aten.all.dim, aten.all.dims):
        return "amin", True
    return None


def _boolean_values(values: Tensor) -> Tensor:
    truth = values.ne(0)
    return truth.to(values.dtype) if values.dtype == torch.uint8 else truth


def _boolean_scatter_carrier(values: Tensor) -> Tensor:
    r"""Represent logical values with a dtype supported by CUDA ``scatter_reduce``."""
    return values.to(dtype=torch.uint8)


def _packed_boolean_batch_reduction(func, source: NestedTensor, keepdim: bool) -> Tensor | None:
    reduction = _boolean_reduction_kind(func)
    if reduction is None:
        return None
    reduce, identity = reduction
    values = _boolean_values(source.values())
    tail_dims = list(range(1, values.dim()))
    rows = aten.any.dims(values, tail_dims, False) if not identity else aten.all.dims(values, tail_dims, False)
    result_dtype = rows.dtype
    rows = _boolean_scatter_carrier(rows)
    output = rows.new_full((_batch_size(source),), identity)
    output = output.scatter_reduce(0, source.packed_batch_indices(device=rows.device), rows, reduce, include_self=True)
    output = output.to(dtype=result_dtype)
    if keepdim:
        output = output.unsqueeze(_get_batch_dim(source))
    return output


def _tensor_backed_ragged_offsets(
    physical_shape: Tensor,
    ragged_dims: tuple[int, ...],
    *,
    dtype: torch.dtype,
) -> tuple[Tensor, ...]:
    parent_counts = torch.ones(physical_shape.size(0), dtype=torch.long, device=physical_shape.device)
    offsets: list[Tensor] = []
    for level, dim in enumerate(ragged_dims):
        if level == 0:
            width_count = physical_shape.size(0)
        else:
            # Bind the returned offsets' complete length, rather than an
            # intermediate width count whose affine ``u + 1`` cannot be
            # recovered from wrapper children by Dynamo's output binding.
            counts = torch.cat((parent_counts, parent_counts.new_ones(1)))
            offset_count = _ragged_reduction_size_binding(counts).shape[0]
            torch._check(offset_count >= 1)
            width_count = offset_count - 1
        widths = torch.repeat_interleave(physical_shape[:, dim].to(torch.long), parent_counts, output_size=width_count)
        level_offsets = torch.cat((widths.new_zeros(1, dtype=dtype), widths.to(dtype).cumsum(0)))
        offsets.append(level_offsets)
        parent_counts = parent_counts * physical_shape[:, dim].to(torch.long)
    return tuple(offsets)


@torch.library.custom_op("danling::_ragged_reduction_size_binding", mutates_args=())
def _ragged_reduction_size_binding(group_counts: Tensor) -> Tensor:
    total = int(group_counts.sum().item())
    return group_counts.new_empty((total, 0), dtype=torch.long)


@_ragged_reduction_size_binding.register_fake
def _ragged_reduction_size_binding_fake(group_counts: Tensor) -> Tensor:
    total = torch.library.get_ctx().new_dynamic_size(min=0)
    return group_counts.new_empty((total, 0), dtype=torch.long)


def _packed_ragged_group_counts(source: NestedTensor, dim_adj: int) -> Tensor:
    r"""Return how many groups every sample owns once ``dim_adj`` leaves its packed coordinates."""
    remaining_ragged = tuple(dim for dim in source._varying_dims if dim != dim_adj)
    if not remaining_ragged:
        return torch.ones(
            source._physical_shape.size(0),
            dtype=torch.long,
            device=source._physical_shape.device,
        )
    return source._physical_shape[:, list(remaining_ragged)].prod(dim=1)


def _packed_ragged_group_indices(
    source: NestedTensor,
    dim_adj: int,
    group_counts: Tensor,
    *,
    device: torch.device,
) -> Tensor:
    r"""Return the group of every packed row, that is its packed coordinate with ``dim_adj`` dropped."""
    shape_device = source._physical_shape.to(device=device, dtype=torch.long)
    counts = group_counts.to(device=device, dtype=torch.long)
    group_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    batch_idx, local_idx = source._packed_batch_local_indices(device=device, dtype=torch.long)
    varying_coords = source._packed_varying_coords(
        batch_idx,
        local_idx,
        device=device,
        dtype=torch.long,
    )
    local_group = torch.zeros_like(batch_idx)
    for physical_dim, coord in zip(source._varying_dims, varying_coords):
        if physical_dim == dim_adj:
            continue
        radix = shape_device[:, physical_dim].index_select(0, batch_idx)
        local_group = local_group * radix + coord
    return group_offsets.index_select(0, batch_idx) + local_group


def _packed_ragged_reduction_groups(
    source: NestedTensor,
    dim_adj: int,
    *,
    device: torch.device,
) -> tuple[tuple[int, ...], Tensor, Tensor, int]:
    r"""Return retained ragged dims, per-sample group counts, row groups, and output size."""
    remaining_ragged = tuple(dim for dim in source._varying_dims if dim != dim_adj)
    physical_group_counts = _packed_ragged_group_counts(source, dim_adj)
    groups = _packed_ragged_group_indices(source, dim_adj, physical_group_counts, device=device)

    if not remaining_ragged:
        output_size = _batch_size(source)
    elif dim_adj == source._varying_dims[-1]:
        output_size = source._ragged_level_offsets(-1).numel() - 1
    else:
        size_binding = _ragged_reduction_size_binding(physical_group_counts)
        output_size = size_binding.shape[0]
    return remaining_ragged, physical_group_counts, groups, output_size


class _GroupedExtrema(torch.autograd.Function):
    r"""Reduce packed groups with one tie denominator across all selected axes."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values: Tensor, groups: Tensor, output_size: int, largest: bool) -> Tensor:
        result_dtype = values.dtype
        # CUDA scatter_reduce supports uint8, while bool needs an integer carrier.
        if result_dtype == torch.bool:
            values = values.to(torch.uint8)
        output = values.new_full((output_size, *values.shape[1:]), _topk_fill_value(values.dtype, largest))
        index = groups.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
        return output.scatter_reduce(0, index, values, "amax" if largest else "amin", include_self=False).to(
            result_dtype
        )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        values, groups, _, _ = inputs
        ctx.save_for_backward(values, groups, output)
        ctx.save_for_forward(values, groups, output)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        values, groups, output = ctx.saved_tensors
        selected = output.index_select(0, groups)
        mask = values == selected
        counts = torch.zeros_like(output, dtype=torch.long).index_add(0, groups, mask.to(torch.long))
        # Native amax/amin divide before applying their equality mask. A NaN
        # maximum has no equal inputs, so the zero denominator deliberately
        # yields NaN gradients for every member of that reduction group.
        gradient = grad_output.index_select(0, groups) / counts.index_select(0, groups)
        return gradient * mask, None, None, None

    @staticmethod
    def jvp(ctx, tangent, *unused):
        values, groups, output = ctx.saved_tensors
        mask = values == output.index_select(0, groups)
        counts = torch.zeros_like(output, dtype=torch.long).index_add(0, groups, mask.long())
        total = torch.zeros_like(output).index_add(0, groups, torch.where(mask, tangent, 0))
        return total / counts


def _canonical_packed_reduction_dims(source: NestedTensor, dims_adj: Sequence[int]) -> tuple[int, ...]:
    r"""Specialize finite axis choices before using dimensions as metadata keys."""
    rank = int(source._physical_shape.size(1))
    requested_dims = tuple(dims_adj)
    # Axis arguments may arrive as SymInts from a compiled closure. Selecting
    # from the finite physical rank guards that axis choice and leaves ordinary
    # integer coordinates for metadata dictionaries and permutations.
    dims_adj = tuple(dim for dim in range(rank) if dim in requested_dims)
    if len(dims_adj) != len(requested_dims):
        raise RuntimeError("dim appears multiple times in the list of dims")
    return dims_adj


def _packed_reduction_groups(source: NestedTensor, dims_adj: Sequence[int], *, device: torch.device):
    r"""Enumerate retained ragged coordinates and assign one group to every packed row."""
    selected_ragged = tuple(dim for dim in source._varying_dims if dim in dims_adj)
    remaining_ragged = tuple(dim for dim in source._varying_dims if dim not in dims_adj)
    if remaining_ragged:
        group_counts = source._physical_shape[:, list(remaining_ragged)].prod(dim=1)
    else:
        group_counts = source._offsets.new_ones((_batch_size(source),))
    group_offsets = torch.cat((group_counts.new_zeros(1), group_counts.cumsum(0)))
    batch, local = source._packed_batch_local_indices(device=device)
    coordinates = source._packed_varying_coords(batch, local, device=device)
    shape = source._physical_shape.to(device=device)
    local_group = torch.zeros_like(batch)
    for dim, coordinate in zip(source._varying_dims, coordinates):
        if dim in remaining_ragged:
            local_group = local_group * shape[batch, dim] + coordinate
    groups = group_offsets.to(device=device).index_select(0, batch) + local_group
    if not remaining_ragged:
        output_size = _batch_size(source)
    elif not selected_ragged:
        output_size = source.values().shape[0]
    elif remaining_ragged == source._varying_dims[: len(remaining_ragged)]:
        output_size = source._ragged_level_offsets(len(remaining_ragged)).numel() - 1
    else:
        output_size = _ragged_reduction_size_binding(group_counts).shape[0]
    return remaining_ragged, group_counts, group_offsets, groups, output_size


def _packed_extrema_reduction(func, source: NestedTensor, dims_adj: Sequence[int], keepdim: bool):
    r"""Reduce static and ragged coordinates jointly without padded materialization."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    rank = int(source._physical_shape.size(1))
    if rank == 0:
        return func(values.reshape(_batch_size(source), 1), [1], False)
    if values.dtype.is_complex and values.numel():
        # Native kernels accept an empty output even for unsupported complex comparisons.
        return func(values, [0], False)

    selected_ragged = tuple(dim for dim in source._varying_dims if dim in dims_adj)
    remaining_ragged = tuple(dim for dim in source._varying_dims if dim not in dims_adj)
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    remaining_static = tuple(dim for dim in range(rank) if dim not in dims_adj and dim not in remaining_ragged)
    for dim in selected_static:
        if values.shape[1 + source._static_dims.index(dim)] == 0:
            raise IndexError("amax/amin(): Expected reduction dim to have non-zero size.")
    if selected_ragged:
        torch._assert_async(
            torch.all(source._physical_shape[:, list(selected_ragged)] > 0),
            "amax/amin(): Expected reduction dim to have non-zero size.",
        )

    remaining_ragged, _, group_offsets, groups, output_size = _packed_reduction_groups(
        source, dims_adj, device=values.device
    )

    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *remaining_static)))
    ordered = values.permute(order)
    reduction_size = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    kept_shape = ordered.shape[1 + len(selected_static) :]
    contributions = ordered.reshape(ordered.shape[0] * reduction_size, *kept_shape)
    groups = groups[:, None].expand(-1, reduction_size).reshape(-1)
    if values.dtype.is_complex:
        output = values.new_empty((output_size, *kept_shape))
    else:
        output = _GroupedExtrema.apply(contributions, groups, output_size, func is aten.amax.default)
    return _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, group_offsets)


def _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, group_offsets):
    r"""Restore logical static axes and retained packed coordinates after a joint reduction."""
    values = source.values()
    rank = int(source._physical_shape.size(1))
    remaining_static = tuple(dim for dim in range(rank) if dim not in dims_adj and dim not in remaining_ragged)
    if not remaining_ragged:
        if keepdim:
            shape = tuple(
                1 if dim in dims_adj else values.shape[1 + source._static_dims.index(dim)] for dim in range(rank)
            )
            output = output.reshape(_batch_size(source), *shape)
        return _restore_multi_dim_batch_dim(source, output, dims_adj, keepdim)

    if keepdim:
        replacements = dict.fromkeys(dims_adj, 1)
        physical_shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims=replacements)
        logical_shape = source._logical_shape_from_components(replace_dims=replacements)
        ragged_dims = remaining_ragged
        static_dims = tuple(dim for dim in range(rank) if dim not in remaining_ragged)
        tail = tuple(1 if dim in dims_adj else values.shape[1 + source._static_dims.index(dim)] for dim in static_dims)
        output = output.reshape(output.shape[0], *tail)
        permutation = (*ragged_dims, *static_dims)
    else:
        keep_dims = tuple(dim for dim in range(rank) if dim not in dims_adj)
        physical_shape, packed_sizes, element_shapes = source._shape_meta_from_components(keep_dims=keep_dims)
        logical_shape = source._logical_shape_from_components(keep_dims=keep_dims)
        ragged_dims = tuple(keep_dims.index(dim) for dim in remaining_ragged)
        permutation = (*ragged_dims, *(keep_dims.index(dim) for dim in remaining_static))
    offsets = group_offsets.to(dtype=source._offsets.dtype)
    persistent_offsets = source._persistent_ragged_offsets()
    if len(ragged_dims) == 1:
        ragged_offsets = (offsets,)
    elif persistent_offsets is not None and remaining_ragged == source._varying_dims[: len(remaining_ragged)]:
        ragged_offsets = persistent_offsets[: len(remaining_ragged)]
    else:
        ragged_offsets = _tensor_backed_ragged_offsets(physical_shape, ragged_dims, dtype=source._offsets.dtype)
    result = type(source)._from_packed_raw(
        output,
        offsets,
        physical_shape,
        outer_size=logical_shape,
        permutation=permutation,
        ragged_dims=ragged_dims,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        ragged_offsets=ragged_offsets,
        validate=False,
        mark_dynamic=False,
    )
    return result._packed_like_unchecked(output, reuse_wrapper=True)


def _packed_max_min_reduction(
    source: NestedTensor, dims_adj: Sequence[int], keepdim: bool, *, largest: bool, return_values: bool = True
):
    r"""Select the first logical extremum in each group and gather its original value."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    rank = int(source._physical_shape.size(1))
    if rank == 0:
        output, indices = (aten.max.dim if largest else aten.min.dim)(values.reshape(_batch_size(source), 1), 1, False)
        return (output, indices) if return_values else indices
    if values.dtype.is_complex:
        return (aten.max.dim if largest else aten.min.dim)(values, 0, False)
    selected_ragged = tuple(dim for dim in source._varying_dims if dim in dims_adj)
    selected_static = tuple(dim for dim in range(rank) if dim in source._static_dims and dim in dims_adj)
    remaining_static = tuple(dim for dim in range(rank) if dim in source._static_dims and dim not in dims_adj)
    for dim in selected_static:
        if values.shape[1 + source._static_dims.index(dim)] == 0:
            raise IndexError("max/min(): Expected reduction dim to have non-zero size.")
    if selected_ragged:
        nonempty = torch.all(source._physical_shape[:, list(selected_ragged)] > 0)
        if not _is_compiling() and not _is_fake_tensor(source._physical_shape):
            if not bool(nonempty):
                raise IndexError("max/min(): Expected reduction dim to have non-zero size.")
        else:
            torch._assert_async(nonempty, "max/min(): Expected reduction dim to have non-zero size.")
    remaining_ragged, _, offsets, row_groups, output_size = _packed_reduction_groups(
        source, dims_adj, device=values.device
    )
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *remaining_static)))
    ordered = values.permute(order)
    reduction_size = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    contributions = ordered.reshape(ordered.shape[0] * reduction_size, *ordered.shape[1 + len(selected_static) :])
    groups = row_groups[:, None].expand(-1, reduction_size).reshape(-1)
    batch, local = source._packed_batch_local_indices(device=values.device)
    coordinates = source._packed_varying_coords(batch, local, device=values.device)
    if len(dims_adj) == 1 and dims_adj[0] in source._varying_dims:
        local_indices = coordinates[source._varying_dims.index(dims_adj[0])]
    else:
        # Batch-axis max/min flatten each sample in logical element order.
        # Packed row order can permute either static or ragged coordinates.
        shape = source._physical_shape.to(device=values.device).index_select(0, batch)
        static_indices = torch.arange(reduction_size, device=values.device)
        local_indices = torch.zeros((values.shape[0], reduction_size), device=values.device, dtype=torch.long)
        for dim in range(rank):
            if dim in source._varying_dims:
                coordinate = coordinates[source._varying_dims.index(dim)][:, None]
            else:
                position = selected_static.index(dim)
                stride = math.prod(ordered.shape[2 + position : 1 + len(selected_static)])
                coordinate = (static_indices // stride) % values.shape[1 + source._static_dims.index(dim)]
            local_indices = local_indices * shape[:, dim : dim + 1] + coordinate
        local_indices = local_indices.reshape(-1)
    index_shape = (-1, *([1] * (contributions.dim() - 1)))
    local_indices = local_indices.reshape(index_shape).expand_as(contributions)
    scatter_index = groups.reshape(index_shape).expand_as(contributions)
    extrema = _GroupedExtrema.forward(contributions.detach(), groups, output_size, largest)
    matches = _matches_extrema(contributions, extrema.index_select(0, groups))
    sentinel = torch.iinfo(torch.long).max
    candidates = torch.where(matches, local_indices, sentinel)
    indices = torch.full(extrema.shape, sentinel, device=values.device, dtype=torch.long)
    indices = indices.scatter_reduce(0, scatter_index, candidates, "amin", include_self=True)
    if not return_values:
        return _wrap_packed_reduction(source, indices, dims_adj, keepdim, remaining_ragged, offsets)
    selected = matches & (local_indices == indices.index_select(0, groups))
    positions = torch.arange(contributions.shape[0], device=values.device).reshape(index_shape).expand_as(contributions)
    positions = torch.where(selected, positions, sentinel)
    first = torch.full_like(indices, sentinel).scatter_reduce(0, scatter_index, positions, "amin", include_self=True)
    output = contributions.gather(0, first)
    return (
        _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, offsets),
        _wrap_packed_reduction(source, indices, dims_adj, keepdim, remaining_ragged, offsets),
    )


def _packed_aminmax_reduction(source: NestedTensor, dims_adj: Sequence[int], keepdim: bool):
    r"""Compute packed extrema pairs with one tie denominator for each extremum."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    rank = int(source._physical_shape.size(1))
    if rank == 0:
        return aten.aminmax.default(values.reshape(_batch_size(source), 1), dim=1)
    if values.dtype.is_complex:
        return aten.aminmax.default(values, dim=0)
    selected_ragged = tuple(dim for dim in source._varying_dims if dim in dims_adj)
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    remaining_static = tuple(dim for dim in range(rank) if dim in source._static_dims and dim not in dims_adj)
    for dim in selected_static:
        if values.shape[1 + source._static_dims.index(dim)] == 0:
            raise IndexError("aminmax(): Expected reduction dim to have non-zero size.")
    if selected_ragged:
        torch._assert_async(
            torch.all(source._physical_shape[:, list(selected_ragged)] > 0),
            "aminmax(): Expected reduction dim to have non-zero size.",
        )
    remaining_ragged, _, offsets, groups, output_size = _packed_reduction_groups(source, dims_adj, device=values.device)
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *remaining_static)))
    ordered = values.permute(order)
    reduction_size = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    contributions = ordered.reshape(ordered.shape[0] * reduction_size, *ordered.shape[1 + len(selected_static) :])
    groups = groups[:, None].expand(-1, reduction_size).reshape(-1)
    minimum = _GroupedExtrema.apply(contributions, groups, output_size, False)
    maximum = _GroupedExtrema.apply(contributions, groups, output_size, True)
    return (
        _wrap_packed_reduction(source, minimum, dims_adj, keepdim, remaining_ragged, offsets),
        _wrap_packed_reduction(source, maximum, dims_adj, keepdim, remaining_ragged, offsets),
    )


def _wrap_packed_ragged_reduction(
    source: NestedTensor,
    output: Tensor,
    dim_adj: int,
    keepdim: bool,
    remaining_ragged: tuple[int, ...],
    physical_group_counts: Tensor,
) -> Tensor | NestedTensor:
    r"""Rebuild the dense or packed layout produced by one ragged-axis reduction."""
    if not remaining_ragged:
        return _format_permuted_segment_reduction(source, output, dim_adj, keepdim)

    if keepdim:
        physical_shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims={dim_adj: 1})
        logical_shape = source._logical_shape_from_components(replace_dims={dim_adj: 1})
        permutation = (*remaining_ragged, dim_adj, *source._static_dims)
        ragged_dims = remaining_ragged
        output = output.unsqueeze(1)
    else:
        keep_dims = tuple(dim for dim in range(source._physical_shape.size(1)) if dim != dim_adj)
        physical_shape, packed_sizes, element_shapes = source._shape_meta_from_components(keep_dims=keep_dims)
        logical_shape = source._logical_shape_from_components(keep_dims=keep_dims)
        permutation = source._project_permutation(keep_dims=keep_dims)
        ragged_dims = tuple(keep_dims.index(dim) for dim in remaining_ragged)

    offsets = torch.cat(
        (
            source._offsets.new_zeros(1),
            physical_group_counts.to(source._offsets.dtype).cumsum(0),
        )
    )
    ragged_offsets = (
        (offsets,)
        if len(ragged_dims) == 1
        else _tensor_backed_ragged_offsets(physical_shape, ragged_dims, dtype=source._offsets.dtype)
    )
    return type(source)._from_packed_raw(
        output,
        offsets,
        physical_shape,
        permutation=permutation,
        ragged_dims=ragged_dims,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=logical_shape,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        ragged_offsets=ragged_offsets,
        validate=False,
    )


def _packed_boolean_ragged_reduction(
    func,
    source: NestedTensor,
    dim_adj: int,
    keepdim: bool,
) -> Tensor | NestedTensor | None:
    reduction = _boolean_reduction_kind(func)
    if reduction is None or dim_adj not in source._varying_dims:
        return None
    reduce, identity = reduction
    values = _boolean_values(source.values())
    result_dtype = values.dtype
    values = _boolean_scatter_carrier(values)
    remaining_ragged, physical_group_counts, groups, output_size = _packed_ragged_reduction_groups(
        source,
        dim_adj,
        device=values.device,
    )
    output = values.new_full((output_size, *values.shape[1:]), identity)
    scatter_index = groups.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
    output = output.scatter_reduce(0, scatter_index, values, reduce, include_self=True)
    output = output.to(dtype=result_dtype)
    return _wrap_packed_ragged_reduction(
        source,
        output,
        dim_adj,
        keepdim,
        remaining_ragged,
        physical_group_counts,
    )


def _numeric_reduction_values(values: Tensor, dtype: torch.dtype, *, mean: bool) -> Tensor:
    """Prepare reduction inputs without rounding a CPU mean before accumulation."""
    low_precision = dtype in (torch.float16, torch.bfloat16)
    if mean and values.device.type == "cpu" and low_precision:
        return values.float()
    values = values.to(dtype=dtype)
    return values.float() if low_precision else values


def _packed_mean_reduction(
    source: NestedTensor,
    dims_adj: Sequence[int],
    keepdim: bool,
    *,
    dtype: torch.dtype | None = None,
):
    r"""Sum selected static and ragged coordinates with one joint normalization count."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    # Native mean determines the output dtype and rejects integer inputs unless an
    # appropriate dtype was supplied. Accumulate half/bfloat16 sums before rounding.
    sample = aten.mean.dim(values[:0], [0], False, dtype=dtype)
    add_values = _numeric_reduction_values(values, sample.dtype, mean=True)
    remaining_ragged, _, group_offsets, groups, output_size = _packed_reduction_groups(
        source, dims_adj, device=values.device
    )
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    remaining_static = tuple(
        dim for dim in range(source._physical_shape.size(1)) if dim not in dims_adj and dim not in remaining_ragged
    )
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *remaining_static)))
    ordered = add_values.permute(order)
    static_count = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    kept_shape = ordered.shape[1 + len(selected_static) :]
    row_sums = ordered.reshape(ordered.shape[0], static_count, *kept_shape).sum(dim=1)
    output = row_sums.new_zeros((output_size, *kept_shape)).index_add(0, groups, row_sums)
    counts = groups.new_zeros((output_size,)).index_add(0, groups, torch.ones_like(groups)) * static_count
    output = (output / counts.reshape(output_size, *([1] * len(kept_shape)))).to(dtype=sample.dtype)
    return _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, group_offsets)


class _MaskNaNs(torch.autograd.Function):
    r"""Mask NaNs with the native nansum gradient, including an infinite upstream gradient."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values: Tensor) -> Tensor:
        return torch.where(values.isnan(), 0, values)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.save_for_backward(inputs[0])
        ctx.save_for_forward(inputs[0])

    @staticmethod
    def backward(ctx, gradient: Tensor):
        (values,) = ctx.saved_tensors
        return gradient * ~values.isnan()

    @staticmethod
    def jvp(ctx, tangent):
        (values,) = ctx.saved_tensors
        return torch.where(values.isnan(), 0, tangent)


def _packed_additive_reduction(func, source, dims_adj, keepdim, *, dtype=None):
    r"""Reduce native sums or masked sums/counts over actual packed coordinates."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    count_nonzero = func is aten.count_nonzero.dim_IntList
    nanmean = func is aten.nanmean.default
    masked = func in (aten.nanmean.default, aten.nansum.default)
    if count_nonzero:
        result_dtype = torch.long
        add_values = values.ne(0).long()
    else:
        # Validate dtype against the native operator before masking or casting.
        sample = func(values[:0], [0], False, dtype=dtype)
        result_dtype = sample.dtype
        add_values = _MaskNaNs.apply(values) if masked else values
        add_values = _numeric_reduction_values(add_values, result_dtype, mean=nanmean)
        if result_dtype == torch.bool:
            add_values = add_values.long()
    remaining_ragged, _, offsets, groups, output_size = _packed_reduction_groups(source, dims_adj, device=values.device)
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    kept_static = tuple(
        dim for dim in range(source._physical_shape.size(1)) if dim not in dims_adj and dim not in remaining_ragged
    )
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *kept_static)))
    ordered = add_values.permute(order)
    width = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    tail = ordered.shape[1 + len(selected_static) :]
    rows = ordered.reshape(ordered.shape[0], width, *tail).sum(dim=1, dtype=add_values.dtype)
    output = rows.new_zeros((output_size, *tail)).index_add(0, groups, rows)
    if nanmean:
        valid = (~values.isnan()).permute(order).reshape(values.shape[0], width, *tail).long().sum(dim=1)
        counts = valid.new_zeros((output_size, *tail)).index_add(0, groups, valid)
        output = output / counts
    output = output.to(dtype=result_dtype)
    return _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, offsets)


class _GroupedLogsumexp(torch.autograd.Function):
    r"""Stable grouped log-sum-exp with the native rounded-output VJP."""

    generate_vmap_rule = True

    @staticmethod
    def _terms(values, groups, output_size):
        real = values.real if values.dtype.is_complex else values
        maximum = _GroupedExtrema.forward(real, groups, output_size, True)
        shift = torch.where(maximum.abs().isinf(), 0, maximum)
        terms = (values - shift.index_select(0, groups)).exp()
        total = terms.new_zeros((output_size, *terms.shape[1:])).index_add(0, groups, terms)
        return terms, total, shift

    @staticmethod
    def forward(values: Tensor, groups: Tensor, output_size: int) -> Tensor:
        result_dtype = aten.logsumexp.default(values[:0], [0], False).dtype
        accumulation = values.to(dtype=result_dtype)
        if result_dtype in (torch.float16, torch.bfloat16):
            accumulation = accumulation.float()
        _, total, shift = _GroupedLogsumexp._terms(accumulation, groups, output_size)
        return (total.log() + shift).to(dtype=result_dtype)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        values, groups, _ = inputs
        ctx.save_for_backward(values, groups, output)
        ctx.save_for_forward(values, groups, output)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        values, groups, output = ctx.saved_tensors
        weights = (values - output.index_select(0, groups)).conj().exp()
        return gradient.index_select(0, groups) * weights, None, None

    @staticmethod
    def jvp(ctx, tangent, *unused):
        values, groups, output = ctx.saved_tensors
        # Native forward AD normalizes the shifted exponentials directly.
        # The rounded output can lose the entire log correction at large offsets.
        terms, total, _ = _GroupedLogsumexp._terms(values, groups, output.shape[0])
        return torch.zeros_like(output).index_add(0, groups, tangent * terms) / total


def _packed_logsumexp_reduction(source, dims_adj, keepdim):
    r"""Contract all selected static and ragged axes in one stable reduction."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    remaining_ragged, _, offsets, groups, output_size = _packed_reduction_groups(source, dims_adj, device=values.device)
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    kept_static = tuple(
        dim for dim in range(source._physical_shape.size(1)) if dim not in dims_adj and dim not in remaining_ragged
    )
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *kept_static)))
    ordered = values.permute(order)
    width = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    contributions = ordered.reshape(ordered.shape[0] * width, *ordered.shape[1 + len(selected_static) :])
    groups = groups[:, None].expand(-1, width).reshape(-1)
    output = _GroupedLogsumexp.apply(contributions, groups, output_size)
    return _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, offsets)


def _packed_numeric_ragged_reduction(
    func,
    source: NestedTensor,
    dim_adj: int,
    keepdim: bool,
    kwargs,
) -> Tensor | NestedTensor | None:
    r"""Reduce a multi-ragged axis directly over packed row groups."""
    if source._ragged_rank < 2 or dim_adj not in source._varying_dims:
        return None
    if func not in (aten.sum.dim_IntList, aten.mean.dim, aten.amax.default, aten.amin.default):
        return None

    values = source.values()
    remaining_ragged, physical_group_counts, groups, output_size = _packed_ragged_reduction_groups(
        source,
        dim_adj,
        device=values.device,
    )

    if func in (aten.sum.dim_IntList, aten.mean.dim):
        sample = func(values[:0], [0], False, **kwargs)
        add_values = _numeric_reduction_values(values, sample.dtype, mean=func is aten.mean.dim)
        output = add_values.new_zeros((output_size, *sample.shape))
        output = output.index_add(0, groups, add_values)
        if func is aten.mean.dim:
            counts = groups.new_zeros((output_size,))
            counts = counts.index_add(0, groups, torch.ones_like(groups))
            output = output / counts.reshape(-1, *([1] * (output.dim() - 1)))
        output = output.to(dtype=sample.dtype)
    else:
        if values.dtype.is_complex:
            return None
        largest = func is aten.amax.default
        torch._assert_async(
            torch.all(source._physical_shape[:, dim_adj] > 0),
            "amax/amin cannot reduce an empty ragged dimension",
        )
        output = values.new_full(
            (output_size, *values.shape[1:]),
            _topk_fill_value(values.dtype, largest=largest),
        )
        scatter_index = groups.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
        output = output.scatter_reduce(
            0,
            scatter_index,
            values,
            "amax" if largest else "amin",
            include_self=False,
        )

    return _wrap_packed_ragged_reduction(
        source,
        output,
        dim_adj,
        keepdim,
        remaining_ragged,
        physical_group_counts,
    )


def _segment_reduce_ragged_dim(
    func,
    source: NestedTensor,
    dim_adj: int,
    keepdim: bool,
    kwargs,
) -> Tensor | None:
    if not _has_segment_reducible_ragged_dim(source, dim_adj):
        return None

    values = source.values()
    batch_size = _batch_size(source)
    offsets = source.ragged_level_offsets(0, device=values.device, dtype=torch.long)
    lengths = offsets[1:] - offsets[:-1]
    segment_reduce = getattr(torch, "segment_reduce", None)

    if func is aten.sum.dim_IntList:
        dtype = kwargs.get("dtype")
        segment_values = values if dtype is None else values.to(dtype=dtype)
        if (
            segment_reduce is not None
            and segment_values.dtype.is_floating_point
            and not segment_values.dtype.is_complex
        ):
            out = segment_reduce(segment_values, reduce="sum", lengths=lengths)
            return _format_permuted_segment_reduction(source, out, dim_adj, keepdim)
        sample = func(values[:0], [0], False, **kwargs)
        out = sample.new_zeros((batch_size, *sample.shape))
        batch_idx = source.packed_batch_indices(device=values.device)
        add_values = values if values.dtype == out.dtype else values.to(dtype=out.dtype)
        out = out.index_add(0, batch_idx, add_values)
    elif func is aten.mean.dim:
        sample = func(values[:0], [0], False, **kwargs)
        segment_values = _numeric_reduction_values(values, sample.dtype, mean=True)
        if (
            segment_reduce is not None
            and segment_values.dtype.is_floating_point
            and not segment_values.dtype.is_complex
        ):
            out = segment_reduce(segment_values, reduce="mean", lengths=lengths).to(dtype=sample.dtype)
            return _format_permuted_segment_reduction(source, out, dim_adj, keepdim)
        out = segment_values.new_zeros((batch_size, *sample.shape))
        batch_idx = source.packed_batch_indices(device=values.device)
        out = out.index_add(0, batch_idx, segment_values)
        denominator = lengths.reshape(batch_size, *([1] * (out.dim() - 1)))
        out = (out / denominator).to(dtype=sample.dtype)
    elif func in (aten.amax.default, aten.amin.default):
        if values.dtype.is_complex:
            return None
        largest = func is aten.amax.default
        if segment_reduce is not None and values.dtype.is_floating_point:
            out = segment_reduce(values, reduce="max" if largest else "min", lengths=lengths)
            return _format_permuted_segment_reduction(source, out, dim_adj, keepdim)
        fill_value = _topk_fill_value(values.dtype, largest=largest)
        out = values.new_full((batch_size, *values.shape[1:]), fill_value)
        batch_idx = source.packed_batch_indices(device=values.device)
        index = batch_idx.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
        out = out.scatter_reduce(0, index, values, "amax" if largest else "amin", include_self=False)
    else:
        return None

    return _format_permuted_segment_reduction(source, out, dim_adj, keepdim)


def _real_group_products(values: Tensor, groups: Tensor, output_size: int) -> Tensor:
    """Reduce real products in linear work without overflowing intermediate products."""
    # Keep integer powers separate so long sequences of large factors and
    # their reciprocals cancel exactly. Only the bounded fractional part
    # needs a logarithm. Double precision leaves room for rounding its sum.
    mantissa, exponent = torch.frexp(values)
    shape = (output_size, *values.shape[1:])
    power = groups.new_zeros(shape).index_add(0, groups, exponent.long())
    logs = mantissa.abs().double().log2()
    magnitude = (logs.new_zeros(shape).index_add(0, groups, logs) + power).exp2()
    # Count negative zeros too. log2(0) + log2(inf) preserves 0 * inf = NaN.
    negatives = groups.new_zeros(shape).index_add(0, groups, values.signbit().long())
    return torch.where(negatives % 2 == 0, magnitude, -magnitude)


def _sorted_group_products(values: Tensor, groups: Tensor, output_size: int) -> Tensor:
    r"""Restore each group's scale only after multiplying all of its factors."""
    order = torch.argsort(groups, stable=True)
    sorted_groups = groups.index_select(0, order)
    scanned, power = _scaled_product_scan(values.index_select(0, order), sorted_groups)
    positions = torch.arange(groups.shape[0], device=groups.device)
    last = groups.new_full((output_size,), -1).scatter_reduce(0, sorted_groups, positions, "amax", include_self=True)
    # Empty groups read the leading multiplicative identity, without filtering
    # packed positions into another data-dependent output shape.
    padded = torch.cat((values.new_ones((1, *values.shape[1:])), scanned), dim=0)
    powers = torch.cat((torch.zeros_like(padded[:1], dtype=power.dtype), power))
    return _restore_product_scale(padded.index_select(0, last + 1), powers.index_select(0, last + 1))


def _scaled_product_scan(values: Tensor, groups: Tensor) -> tuple[Tensor, Tensor]:
    """Keep each prefix as a significand and a separate binary exponent.

    Prefixes and suffixes can exceed the dtype range in opposite directions.
    Renormalize at each scan step, before either partial product can overflow.
    """
    scale, exponent = _binary_scale(_component_magnitude(values))
    product = values / scale
    step = 1
    while step < values.shape[0]:
        same = (groups[step:] == groups[:-step]).reshape(-1, *([1] * (values.dim() - 1)))
        combined = product[step:] * torch.where(same, product[:-step], 1)
        scale, adjustment = _binary_scale(_component_magnitude(combined))
        product = torch.cat((product[:step], combined / scale))
        increment = torch.where(same, exponent[:-step], 0) + adjustment
        exponent = torch.cat((exponent[:step], exponent[step:] + increment))
        step *= 2
    return product, exponent


def _exclusive_group_products(values: Tensor, groups: Tensor) -> Tensor:
    """Multiply every other group member without dividing by the excluded value."""
    if values.shape[0] == 0:
        return values.clone()
    order = torch.argsort(groups, stable=True)
    sorted_groups = groups.index_select(0, order)
    # An excluded product can overflow before multiplication by a small
    # cotangent. Double backward also applies that scale before undoing it.
    carrier = _wide_reduction_values(values.index_select(0, order))
    forward, left_power = _scaled_product_scan(carrier, sorted_groups)
    reverse, right_power = _scaled_product_scan(carrier.flip(0), sorted_groups.flip(0))
    same = (sorted_groups[1:] == sorted_groups[:-1]).reshape(-1, *([1] * (values.dim() - 1)))

    def exclude(prefix, suffix, identity):
        pad = prefix.new_full((1, *prefix.shape[1:]), identity)
        left = torch.cat((pad, torch.where(same, prefix[:-1], identity)))
        right = torch.cat((torch.where(same, suffix[:-1].flip(0), identity), pad))
        return left, right

    previous, following = exclude(forward, reverse, 1)
    left_power, right_power = exclude(left_power, right_power, 0)
    result = _restore_product_scale(previous * following, left_power + right_power)
    return result.index_select(0, torch.argsort(order))


def _restore_product_scale(product, exponent):
    # Apply normal powers in two steps. Even a very large exponent must keep
    # an exact zero at zero instead of introducing a spurious 0 * infinity.
    limit = int(math.log2(torch.finfo(product.real.dtype).tiny))
    first = exponent.clamp(limit, 1 - limit)
    second = (exponent - first).clamp(limit, 1 - limit)
    ones = torch.ones_like(product.real)
    return product * torch.ldexp(ones, first) * torch.ldexp(ones, second)


class _GroupedProduct(torch.autograd.Function):
    r"""Product VJP with differentiable excluded factors at zeros and infinities."""

    generate_vmap_rule = True

    @staticmethod
    def forward(values: Tensor, groups: Tensor, output_size: int) -> Tensor:
        carrier = _numeric_reduction_values(values, values.dtype, mean=False)
        if carrier.is_complex():
            carrier = _wide_reduction_values(carrier)
        if carrier.dtype == torch.float32 and carrier.device.type != "mps":
            output = _real_group_products(carrier, groups, output_size)
        elif carrier.is_floating_point() or carrier.is_complex():
            output = _sorted_group_products(carrier, groups, output_size)
        else:
            index = groups.reshape(-1, *([1] * (values.dim() - 1))).expand_as(values)
            output = carrier.new_ones((output_size, *values.shape[1:]))
            output = output.scatter_reduce(0, index, carrier, "prod", include_self=True)
        return output.to(values.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        values, groups, ctx.output_size = inputs
        ctx.save_for_backward(values, groups)
        ctx.save_for_forward(values, groups)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        values, groups = ctx.saved_tensors
        products = _exclusive_group_products(values, groups)
        return grad_output.index_select(0, groups) * products.conj(), None, None

    @staticmethod
    def jvp(ctx, tangent, *unused):
        values, groups = ctx.saved_tensors
        products = _exclusive_group_products(values, groups)
        output = products.new_zeros((ctx.output_size, *products.shape[1:]))
        return output.index_add(0, groups, tangent * products).to(values.dtype)


def _packed_prod_reduction(
    source: NestedTensor,
    dims_adj: Sequence[int],
    keepdim: bool,
    *,
    dtype: torch.dtype | None = None,
):
    r"""Reduce products over selected packed coordinates, retaining empty-group identity."""
    dims_adj = _canonical_packed_reduction_dims(source, dims_adj)
    values = source.values()
    sample = aten.prod.default(values[:0], dtype=dtype)
    values = values.to(sample.dtype)
    if source._physical_shape.size(1) == 0:
        # Native scalar prod is an identity even for NaN/Inf gradients; turning
        # it into a length-one vector would invoke the quotient VJP instead.
        return values.reshape(_batch_size(source))
    remaining_ragged, _, offsets, groups, output_size = _packed_reduction_groups(source, dims_adj, device=values.device)
    selected_static = tuple(dim for dim in source._static_dims if dim in dims_adj)
    remaining_static = tuple(
        dim for dim in range(source._physical_shape.size(1)) if dim not in dims_adj and dim not in remaining_ragged
    )
    order = (0, *(1 + source._static_dims.index(dim) for dim in (*selected_static, *remaining_static)))
    ordered = values.permute(order)
    static_count = math.prod(ordered.shape[1 : 1 + len(selected_static)])
    contributions = ordered.reshape(ordered.shape[0] * static_count, *ordered.shape[1 + len(selected_static) :])
    groups = groups[:, None].expand(-1, static_count).reshape(-1)
    output = _GroupedProduct.apply(contributions, groups, output_size)
    return _wrap_packed_reduction(source, output, dims_adj, keepdim, remaining_ragged, offsets)


def _packed_new_ragged_size(
    source: NestedTensor, new_values: Tensor, dim_adj: int, new_ragged_size: int
) -> NestedTensor:
    r"""Rebuild a NestedTensor when its one ragged dim takes a uniform size.

    Reconstructing from a list of elements instead would drop the packed permutation and, for
    an empty batch, take the dtype from ``_meta()`` — which would hand ``topk`` an index tensor
    in the *value* dtype.
    """
    batch_size = source._offsets.size(0) - 1
    # Keep offsets on the same device as the source metadata (CPU by design).
    new_offsets = torch.arange(batch_size + 1, dtype=torch.long, device=source._offsets.device) * new_ragged_size
    new_physical_shape = source._physical_shape.clone()
    if new_physical_shape.numel() > 0:
        new_physical_shape[:, dim_adj] = new_ragged_size
    return _packed_with_shape(
        source,
        new_values,
        new_physical_shape,
        source._logical_shape_from_components(replace_dims={int(dim_adj): int(new_ragged_size)}),
        offsets=new_offsets,
        permutation=source._permutation,
    )


def _packed_to_padded(source: NestedTensor, *, fill_value) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    r"""Convert packed values [sum(L_i), ...] into padded [B, max(L_i), ...] plus gather indices."""
    lengths = source._offsets[1:] - source._offsets[:-1]
    device = source.values().device
    lengths_dev = lengths.to(device=device, dtype=torch.long)
    padded = source._materialize_batch_leading(fill_value)
    batch_idx, local_idx = source._packed_batch_local_indices(device=device)
    max_len = int(padded.size(1)) if padded.dim() > 1 else 0
    return padded, lengths, lengths_dev, batch_idx, local_idx, max_len


def _is_native_attention_layout(nt: NestedTensor) -> bool:
    r"""Return True when attention elements are stored as second-dim ragged packed values."""
    return nt._physical_shape.size(1) == 3 and nt._varying_dims == (1,) and nt._static_dims == (0, 2)


def _sdpa_native_values(nt: NestedTensor) -> Tensor:
    r"""Keep packed strides only when every Flash vector load is 16-byte aligned."""
    values = nt.values()
    alignment = 16 // values.element_size()
    if (
        statically_known_true(values.stride(-1) == 1)
        and statically_known_true(values.storage_offset() % alignment == 0)
        and all(statically_known_true(stride % alignment == 0) for stride in values.stride()[:-1])
    ):
        return values
    # A contiguous slice can still start at an unaligned storage offset, and
    # Inductor can remove a same-layout clone. Materialize an aligned physical
    # row pitch while retaining the original feature extent.
    width = values.shape[-1]
    pitch = ((width + alignment - 1) // alignment + 1) * alignment
    return torch.nn.functional.pad(values, (0, pitch - width))[..., :width]


def _sdpa_pack_native(nt: NestedTensor) -> tuple[Tensor, Tensor, int]:
    r"""
    Return the native varlen layout for ``(heads, seq_i, dim)`` elements:
    ``(sum_seq, heads, dim)`` plus cumulative sequence lengths.
    """
    if not _is_native_attention_layout(nt):
        raise ValueError("Native SDPA fast path requires elements shaped like (heads, seq, dim).")

    cumulative = nt.ragged_level_offsets(0, device=nt.device, dtype=torch.int32)
    if nt._element_shapes is not None and all(
        isinstance(shape[1], int) for shape in nt._element_shapes if len(shape) > 1
    ):
        max_seqlen = max((int(shape[1]) for shape in nt._element_shapes), default=0)
    else:
        # Native elements have shape (heads, sequence, features). The sequence
        # maximum is already part of the logical shape in both batch orders.
        # Preserve its SymInt instead of specializing a tensor-data reduction.
        max_seqlen = nt._logical_shape[-2]
    return _sdpa_native_values(nt), cumulative, max_seqlen


def _sdpa_restore_native(attention: Tensor, query: NestedTensor) -> NestedTensor:
    r"""Restore packed attention values with their native dense stride order."""
    if not _is_native_attention_layout(query):
        raise ValueError("Native SDPA restore requires elements shaped like (heads, seq, dim).")

    tail_sizes = tuple(int(size) for size in attention.shape[2:])
    output_shape, packed_sizes, element_shapes = query._drop_trailing_physical_dims_meta(1, suffix=tail_sizes)
    logical_shape = query._logical_shape[:3] + tail_sizes
    batch = _batch_size(query)
    max_sequence = query._max_physical_dims()[1]
    strides = make_contiguous_strides_for((batch, max_sequence, attention.shape[1], *tail_sizes))
    if query.batch_first:
        logical_strides = (strides[0], strides[2], strides[1], *strides[3:])
    else:
        logical_strides = (strides[2], strides[0], strides[1], *strides[3:])
    return _packed_with_shape(
        query,
        attention.contiguous(),
        output_shape,
        logical_shape,
        permutation=query._permutation_after_replacing_trailing_dims(1, len(tail_sizes)),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
        logical_strides=logical_strides,
    )


def _same_ragged_offsets(lhs: NestedTensor, rhs: NestedTensor) -> bool:
    r"""Return whether two native-attention tensors share the same sequence lengths."""
    if lhs._offsets is rhs._offsets:
        return True
    try:
        return lhs._offsets.data_ptr() == rhs._offsets.data_ptr()
    except RuntimeError:
        return False


def _pad_last_dim_for_flash(tensor: Tensor, alignment_size: int = 8) -> Tensor:
    r"""Pad the last dim for Flash Attention alignment requirements."""
    last_dim = tensor.size(-1)
    if last_dim % alignment_size == 0:
        return tensor
    return torch.nn.functional.pad(tensor, (0, alignment_size - (last_dim % alignment_size)))


def _flash_attention_forward_raw(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    q_cumulative: Tensor,
    k_cumulative: Tensor,
    q_max: int,
    k_max: int,
    *,
    dropout_p: float,
    is_causal: bool,
    return_debug_mask: bool,
    scale: float | None,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
    seqused_k: Tensor | None = None,
    alibi_slopes: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Run the underlying varlen FlashAttention op on packed dense values."""
    original_head_dim = query.size(-1)
    if query.size(-1) != key.size(-1):
        raise ValueError("SDPA query and key feature widths must match")
    # The varlen kernel requires a common head width. Extra Q/K coordinates are
    # zero, so padding all three preserves scores and the original Q scale.
    common_width = ((max(query.size(-1), value.size(-1)) + 7) // 8) * 8
    q_padded = _pad_last_dim_for_flash(query, common_width)
    k_padded = _pad_last_dim_for_flash(key, common_width)
    v_padded = _pad_last_dim_for_flash(value, common_width)
    softmax_scale = scale if scale is not None else original_head_dim**-0.5
    attention, logsumexp, rng_state, unused, debug_mask = aten._flash_attention_forward.default(
        q_padded,
        k_padded,
        v_padded,
        q_cumulative,
        k_cumulative,
        q_max,
        k_max,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=softmax_scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seqused_k=seqused_k,
        alibi_slopes=alibi_slopes,
    )
    if attention.size(-1) != value.size(-1):
        attention = attention[..., : value.size(-1)]
    return attention, logsumexp, rng_state, unused, debug_mask


def _flash_attention_forward_values(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    q_cumulative: Tensor,
    k_cumulative: Tensor,
    q_max: int,
    k_max: int,
    *,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
    alibi_slopes: Tensor | None = None,
) -> Tensor:
    r"""Run varlen FlashAttention directly on packed ``(total_seq, heads, dim)`` values."""
    return _flash_attention_forward_raw(
        query,
        key,
        value,
        q_cumulative,
        k_cumulative,
        q_max,
        k_max,
        dropout_p=dropout_p,
        is_causal=is_causal,
        return_debug_mask=False,
        scale=scale,
        alibi_slopes=alibi_slopes,
    )[0]


def _empty_attention_values(query: Tensor, key: Tensor, value: Tensor, *, scale: float | None = None) -> Tensor:
    """Use native math SDPA when no query-key pair exists."""
    # Q or K is empty, so removing unused K/V entries preserves every valid
    # pair and lets native slice backward return zeros to the original K/V.
    # The literal empty key axis also gives the native operator exact metadata.
    key, value = key[:0], value[:0]
    # The native math primitive avoids the frontend's empty-key zero anchor.
    output, _ = aten._scaled_dot_product_attention_math.default(
        query.transpose(0, 1),
        key.transpose(0, 1),
        value.transpose(0, 1),
        dropout_p=0.0,
        scale=scale,
        enable_gqa=True,
    )
    return output.transpose(0, 1).clone(memory_format=torch.contiguous_format)


@torch.library.custom_op(
    "danling::_conditional_flash_forward", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _conditional_flash_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_offsets: Tensor,
    k_offsets: Tensor,
    max_q: Tensor,
    max_k: Tensor,
    dropout: float,
    causal: bool,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Dispatch native Flash or empty SDPA from runtime tensor shapes."""
    if q.shape[0] == 0 or k.shape[0] == 0:
        output = _empty_attention_values(q, k, v, scale=scale)
        lse = q.new_full((q.shape[0] * q.shape[1],), -float("inf"), dtype=torch.float32)
        return output, lse, q.new_empty((2,), dtype=torch.uint64), q.new_empty((), dtype=torch.uint64)
    output, lse, rng, unused, _ = _flash_attention_forward_raw(
        q,
        k,
        v,
        q_offsets,
        k_offsets,
        int(max_q.item()),
        int(max_k.item()),
        dropout_p=dropout,
        is_causal=causal,
        return_debug_mask=False,
        scale=scale,
    )
    return output, lse.reshape(q.shape[0] * q.shape[1]), rng, unused


@_conditional_flash_forward.register_fake
def _conditional_flash_forward_fake(q, k, v, q_offsets, k_offsets, max_q, max_k, dropout, causal, scale):
    return (
        q.new_empty(q.shape),
        q.new_empty((q.shape[0] * q.shape[1],), dtype=torch.float32),
        q.new_empty((2,), dtype=torch.uint64),
        q.new_empty((), dtype=torch.uint64),
    )


@torch.library.custom_op("danling::_conditional_flash_backward", mutates_args=())
def _conditional_flash_backward(
    grad: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    output: Tensor,
    logsumexp: Tensor,
    q_offsets: Tensor,
    k_offsets: Tensor,
    max_q: Tensor,
    max_k: Tensor,
    dropout: float,
    causal: bool,
    rng: Tensor,
    unused: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reuse actual forward state through native Flash or empty SDPA backward."""
    if q.shape[0] == 0 or k.shape[0] == 0:

        def operation(query, key, value):
            return _empty_attention_values(query, key, value, scale=scale)

        _, pullback = torch.func.vjp(operation, q, k, v)
        return tuple(item.clone(memory_format=torch.contiguous_format) for item in pullback(grad))
    return aten._flash_attention_backward.default(
        grad,
        q,
        k,
        v,
        output,
        logsumexp.reshape(q.shape[1], q.shape[0]),
        q_offsets,
        k_offsets,
        int(max_q.item()),
        int(max_k.item()),
        dropout,
        causal,
        rng,
        unused,
        scale=scale,
    )


@_conditional_flash_backward.register_fake
def _conditional_flash_backward_fake(
    grad, q, k, v, output, logsumexp, q_offsets, k_offsets, max_q, max_k, dropout, causal, rng, unused, scale
):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


class _EmptySafeFlashAttention(torch.autograd.Function):
    """Preserve input aliases while pairing native dispatch with forward state."""

    @staticmethod
    def forward(query, key, value, q_cumulative, k_cumulative, q_max, k_max, dropout_p, is_causal, scale):
        q_max = torch.scalar_tensor(q_max, dtype=torch.int64, device="cpu")
        k_max = torch.scalar_tensor(k_max, dtype=torch.int64, device="cpu")
        output = _conditional_flash_forward(
            query, key, value, q_cumulative, k_cumulative, q_max, k_max, dropout_p, is_causal, scale
        )
        return (*output, q_max, k_max)

    @staticmethod
    def setup_context(ctx, inputs, output):
        query, key, value, q_cumulative, k_cumulative, q_max, k_max, dropout_p, is_causal, scale = inputs
        attention, lse, rng, unused, q_max, k_max = output
        # Keep original aliases and native saved-input version checks.
        ctx.save_for_backward(query, key, value, q_cumulative, k_cumulative, attention, lse, rng, unused, q_max, k_max)
        ctx.dropout_p, ctx.is_causal, ctx.scale = dropout_p, is_causal, scale
        ctx.mark_non_differentiable(lse, rng, unused, q_max, k_max)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, grad_attention, *aux_grads):
        if grad_attention is None:
            return (None,) * 10
        query, key, value, q_cumulative, k_cumulative, attention, lse, rng, unused, q_max, k_max = ctx.saved_tensors
        dq, dk, dv = _conditional_flash_backward(
            grad_attention,
            query,
            key,
            value,
            attention,
            lse,
            q_cumulative,
            k_cumulative,
            q_max,
            k_max,
            ctx.dropout_p,
            ctx.is_causal,
            rng,
            unused,
            ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def _sdpa_flash_values(
    q_values: Tensor,
    k_values: Tensor,
    v_values: Tensor,
    q_cumulative: Tensor,
    k_cumulative: Tensor,
    q_max: int,
    k_max: int,
    *,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
) -> Tensor:
    r"""Run native packed attention without introducing intermediate NT owners."""
    if q_values.dtype != k_values.dtype or q_values.dtype != v_values.dtype:
        raise RuntimeError("SDPA query, key and value must have the same dtype")
    if q_values.shape[-1] != k_values.shape[-1]:
        raise ValueError("SDPA query and key feature widths must match")
    dropout_p = float(dropout_p)
    if not 0.0 <= dropout_p <= 1.0:
        raise RuntimeError("dropout probability must be between 0 and 1")
    empty = (q_values.shape[0] == 0) | (k_values.shape[0] == 0)
    if statically_known_true(empty):
        attention = _empty_attention_values(q_values, k_values, v_values, scale=scale)
    elif statically_known_true((q_values.shape[0] > 0) & (k_values.shape[0] > 0)):
        attention = _flash_attention_forward_values(
            q_values,
            k_values,
            v_values,
            q_cumulative,
            k_cumulative,
            q_max,
            k_max,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
    else:
        # Preserve the original packed autograd edges, including shared Q/K/V.
        # Native dispatch reads aliases without numerical snapshots.
        width = ((max(q_values.shape[-1], v_values.shape[-1]) + 7) // 8) * 8
        q = _pad_last_dim_for_flash(q_values, width)
        k = _pad_last_dim_for_flash(k_values, width)
        v = _pad_last_dim_for_flash(v_values, width)
        factor = float(scale) if scale is not None else float(q_values.shape[-1]) ** -0.5
        attention = _EmptySafeFlashAttention.apply(
            q,
            k,
            v,
            q_cumulative,
            k_cumulative,
            q_max,
            k_max,
            dropout_p,
            is_causal,
            factor,
        )[0][..., : v_values.shape[-1]]
    return attention


def _sdpa_via_native_flash(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    *,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
) -> NestedTensor:
    r"""Run SDPA directly on DanLing storage via varlen Flash Attention kernels."""
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise RuntimeError("SDPA query, key and value must have the same dtype")
    type(key)._meta_tensor_equal(
        key._physical_shape[:, 1],
        value._physical_shape[:, 1],
        "Flash attention key and value sequence lengths must match for every sample",
        runtime_assert=True,
    )
    q_values, q_cumulative, q_max = _sdpa_pack_native(query)
    if query is key:
        k_values, k_cumulative, k_max = q_values, q_cumulative, q_max
    elif _same_ragged_offsets(query, key):
        k_values = _sdpa_native_values(key)
        k_cumulative = q_cumulative
        k_max = q_max
    else:
        k_values, k_cumulative, k_max = _sdpa_pack_native(key)
    if value is query:
        v_values = q_values
    elif value is key:
        v_values = k_values
    else:
        v_values = _sdpa_native_values(value)
    attention = _sdpa_flash_values(
        q_values,
        k_values,
        v_values,
        q_cumulative,
        k_cumulative,
        q_max,
        k_max,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
    )
    return _sdpa_restore_native(attention, query)


def _flash_attention_forward_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether an ``aten._flash_attention_forward`` call stays on the packed native path."""
    from .nested_tensor import NestedTensor

    query = args[0] if len(args) > 0 else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    if not isinstance(query, NestedTensor):
        return True
    cum_seq_q = args[3] if len(args) > 3 else kwargs.get("cum_seq_q")
    cum_seq_k = args[4] if len(args) > 4 else kwargs.get("cum_seq_k")
    max_q = cast(Any, args[5] if len(args) > 5 else kwargs.get("max_q", 0))
    max_k = cast(Any, args[6] if len(args) > 6 else kwargs.get("max_k", 0))
    if cum_seq_q is not None or cum_seq_k is not None:
        return False
    if int(max_q or 0) != 0 or int(max_k or 0) != 0:
        return False
    return (
        isinstance(key, NestedTensor)
        and isinstance(value, NestedTensor)
        and _is_native_attention_layout(query)
        and _is_native_attention_layout(key)
        and _is_native_attention_layout(value)
    )


@NestedTensorAtenRegistry.implement(
    aten._flash_attention_forward.default,
    compile_safe=True,
    compile_guard=_flash_attention_forward_compile_safe_inputs,
)
def flash_attention_forward(_func, args, kwargs):
    r"""Varlen FlashAttention on packed NestedTensors, with optional ALiBi ``alibi_slopes``."""
    from .nested_tensor import NestedTensor

    query = args[0] if len(args) > 0 else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    cum_seq_q = args[3] if len(args) > 3 else kwargs.get("cum_seq_q")
    cum_seq_k = args[4] if len(args) > 4 else kwargs.get("cum_seq_k")
    max_q = args[5] if len(args) > 5 else kwargs.get("max_q", 0)
    max_k = args[6] if len(args) > 6 else kwargs.get("max_k", 0)
    dropout_p = float(args[7] if len(args) > 7 else kwargs.get("dropout_p", 0.0))
    is_causal = bool(args[8] if len(args) > 8 else kwargs.get("is_causal", False))
    return_debug_mask = bool(args[9] if len(args) > 9 else kwargs.get("return_debug_mask", False))
    scale = kwargs.get("scale")
    window_size_left = kwargs.get("window_size_left")
    window_size_right = kwargs.get("window_size_right")
    seqused_k = kwargs.get("seqused_k")
    alibi_slopes = kwargs.get("alibi_slopes")

    if not (isinstance(query, NestedTensor) and isinstance(key, NestedTensor) and isinstance(value, NestedTensor)):
        raise TypeError("DanLing _flash_attention_forward expects NestedTensor query, key, and value together.")
    if cum_seq_q is not None or cum_seq_k is not None or int(max_q or 0) != 0 or int(max_k or 0) != 0:
        raise ValueError("DanLing _flash_attention_forward derives cum_seq/max values from NestedTensor structure.")
    if not (
        _batch_size(query) == _batch_size(key) == _batch_size(value)
        and query.batch_first == key.batch_first == value.batch_first
        and _is_native_attention_layout(query)
        and _is_native_attention_layout(key)
        and _is_native_attention_layout(value)
    ):
        raise ValueError("DanLing _flash_attention_forward requires matching native attention NestedTensors.")

    type(key)._meta_tensor_equal(
        key._physical_shape[:, 1],
        value._physical_shape[:, 1],
        "Flash attention key and value sequence lengths must match for every sample",
        runtime_assert=True,
    )
    q_values, q_cumulative, q_max = _sdpa_pack_native(query)
    if _same_ragged_offsets(query, key):
        k_values = _sdpa_native_values(key)
        k_cumulative = q_cumulative
        k_max = q_max
    else:
        k_values, k_cumulative, k_max = _sdpa_pack_native(key)
    output, logsumexp, rng_state, unused, debug_mask = _flash_attention_forward_raw(
        q_values,
        k_values,
        _sdpa_native_values(value),
        q_cumulative,
        k_cumulative,
        q_max,
        k_max,
        dropout_p=dropout_p,
        is_causal=is_causal,
        return_debug_mask=return_debug_mask,
        scale=scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seqused_k=seqused_k,
        alibi_slopes=alibi_slopes,
    )
    return _sdpa_restore_native(output, query), logsumexp, rng_state, unused, debug_mask


def _topk_fill_value(dtype: torch.dtype, largest: bool):
    if dtype.is_floating_point or dtype.is_complex:
        return float("-inf") if largest else float("inf")
    if dtype == torch.bool:
        return not largest
    info = torch.iinfo(dtype)
    return info.min if largest else info.max


@NestedTensorAtenRegistry.implement(aten.addmm.default)
def addmm(func, args, kwargs):
    r"""Dispatch handler for bias + matrix multiply (NT x dense) on packed _values."""
    from .nested_tensor import NestedTensor

    bias, mat1, mat2 = args[0], args[1], args[2]
    if (
        isinstance(mat1, NestedTensor)
        and not isinstance(mat2, NestedTensor)
        and mat1.values().dim() == 2
        and _has_static_last_axis(mat1)
        and not isinstance(bias, NestedTensor)
    ):
        new_values = func(bias, mat1.values(), mat2, **kwargs)
        return _packed_new_last_dim(mat1, new_values, mat2.shape[1])
    if (
        not isinstance(mat1, NestedTensor)
        and isinstance(mat2, NestedTensor)
        and isinstance(mat1, Tensor)
        and mat1.dim() == 2
        and mat2.values().dim() == 2
    ):
        if 0 not in mat2._varying_dims:
            packed_bias = None
            if isinstance(bias, Tensor):
                if bias.dim() == 0:
                    packed_bias = bias
                elif bias.dim() == 1:
                    if bias.numel() == 1:
                        packed_bias = bias.reshape(1, 1)
                elif bias.dim() == 2 and bias.shape[1] == 1 and bias.shape[0] in (1, mat1.shape[0]):
                    packed_bias = bias.transpose(0, 1)
            if packed_bias is not None:
                new_values = func(packed_bias, mat2.values(), mat1.transpose(0, 1), **kwargs)
                return _packed_new_dim_size(mat2, new_values, 0, int(mat1.shape[0]))
        extents = _uniform_matrix_extents(mat2)
        if extents is not None:
            rhs_batched = mat2.values().view(len(mat2), *extents)
            bias_batched = bias.expand(len(mat2), *bias.shape) if isinstance(bias, Tensor) and bias.dim() >= 1 else bias
            out = torch.baddbmm(
                bias_batched,
                mat1.unsqueeze(0).expand(len(mat2), *mat1.shape),
                rhs_batched,
                alpha=kwargs.get("alpha", 1),
                beta=kwargs.get("beta", 1),
            )
            return _from_uniform_batched_output(mat2, out)
    return per_element_fallback(func, args, kwargs)


def _bmm_static_extent(operand, dim):
    from .nested_tensor import NestedTensor

    if not isinstance(operand, NestedTensor):
        return operand.shape[dim + 1]
    if dim not in operand._static_dims:
        return None
    return operand.values().shape[1 + operand._static_dims.index(dim)]


def _bmm_dense_batch(operand, rows, columns):
    from .nested_tensor import NestedTensor

    if not isinstance(operand, NestedTensor):
        torch._check(operand.shape[1] == rows)
        torch._check(operand.shape[2] == columns)
        return operand
    torch._assert_async(torch.all(operand._physical_shape[:, 0] == rows), "bmm matrix row sizes must match")
    torch._assert_async(torch.all(operand._physical_shape[:, 1] == columns), "bmm matrix column sizes must match")
    sizes = (rows, columns)
    values = operand.values().reshape(_batch_size(operand), *(sizes[dim] for dim in operand._permutation))
    inverse = type(operand)._inverse_permutation(operand._permutation)
    return values.permute(0, *(dim + 1 for dim in inverse))


def _bmm_weighted_rows(values, matrices, batch, offsets):
    r"""Multiply packed rows with bounded matrix replication and row padding."""
    device_type = values.device.type
    floating = (torch.float16, torch.bfloat16, torch.float32)
    if (
        device_type in ("cpu", "cuda")
        and torch.is_autocast_enabled(device_type)
        and values.dtype in floating
        and matrices.dtype in floating
    ):
        dtype = torch.get_autocast_dtype(device_type)
        values, matrices = values.to(dtype), matrices.to(dtype)
    if values.dtype != matrices.dtype:
        raise RuntimeError("bmm operands must have the same dtype")
    use_cpu_metadata = (
        not _is_compiling()
        and type(values) is Tensor
        and _get_current_dispatch_mode() is None
        and not torch._C._are_functorch_transforms_active()
        and not _is_fake_tensor(offsets)
    )
    bounds = offsets.tolist() if use_cpu_metadata else None
    # Compiled tile dimensions use only packed input shapes. A separate ragged
    # maximum is not an input-shape symbol available to the generated backward.
    average_rows = (values.shape[0] + matrices.shape[0] - 1) // torch.sym_max(1, matrices.shape[0])
    feature_rows = torch.sym_max(64, values.shape[1] + matrices.shape[-1])
    rows_per_tile = torch.sym_min(feature_rows, torch.sym_max(64, average_rows))
    if bounds is not None:
        maximum = max((end - start for start, end in zip(bounds[:-1], bounds[1:])), default=0)
        rows_per_tile = max(1, min(maximum, rows_per_tile))
    positions = torch.arange(rows_per_tile, device=values.device)
    if bounds is not None:
        # Canonical CPU offsets can plan exact tiles without CUDA scalar reads
        # or a launch per metadata arithmetic operation.
        metadata = []
        corrections = []
        for sample, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            corrections.append(len(metadata) * rows_per_tile - start)
            metadata.extend((sample, row, min(rows_per_tile, end - row)) for row in range(start, end, rows_per_tile))
        tiles_metadata = torch.tensor(metadata, device=values.device, dtype=torch.long).reshape(-1, 3)
        capacity = tiles_metadata.shape[0]
        owner = tiles_metadata[:, 0]
        rows = torch.where(
            positions < tiles_metadata[:, 2, None],
            tiles_metadata[:, 1, None] + positions,
            values.shape[0],
        )
        correction = torch.tensor(corrections, device=values.device, dtype=torch.long)
    else:
        offsets = offsets.to(device=values.device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        tile_counts = torch.div(lengths + rows_per_tile - 1, rows_per_tile, rounding_mode="floor")
        tile_offsets = torch.cat((tile_counts.new_zeros(1), tile_counts.cumsum(0)))
        # The bound includes partial tiles without reading metadata back from CUDA.
        capacity = (values.shape[0] + matrices.shape[0] * (rows_per_tile - 1)) // rows_per_tile
        tile = torch.arange(capacity, device=values.device)
        owner = torch.bucketize(tile, tile_offsets[1:], right=True).clamp(max=matrices.shape[0] - 1)
        local = (tile - tile_offsets.index_select(0, owner))[:, None] * rows_per_tile + positions
        valid = (tile[:, None] < tile_offsets[-1]) & (local < lengths.index_select(0, owner)[:, None])
        rows = torch.where(valid, offsets.index_select(0, owner)[:, None] + local, values.shape[0])
        correction = tile_offsets[:-1] * rows_per_tile - offsets[:-1]
    # A sentinel row also handles an entirely empty packed batch. Padding is
    # confined to independent matrix rows, so no unused contraction can add
    # zero times a nonfinite value to a valid output or weight gradient.
    padded = torch.cat((values, values.new_zeros((1, values.shape[1]))))
    tiles = padded.index_select(0, rows.reshape(-1)).reshape(capacity, rows_per_tile, values.shape[1])
    with torch.autocast(device_type=device_type, enabled=False):
        output = torch.bmm(tiles, matrices.index_select(0, owner))
    output_row = torch.arange(values.shape[0], device=values.device) + correction.index_select(0, batch)
    return output.reshape(capacity * rows_per_tile, matrices.shape[-1]).index_select(0, output_row)


def _bmm_uniform_result(reference, values):
    batch, rows, columns = values.shape
    column_packed = reference._ragged_dims == (1,)
    packed_size, tail_size = (columns, rows) if column_packed else (rows, columns)
    packed_values = values.transpose(1, 2) if column_packed else values
    offsets = torch.arange(batch + 1, dtype=reference._offsets.dtype, device=reference._offsets.device) * packed_size
    shape = reference._physical_shape.new_empty((batch, 2))
    shape[:, 0], shape[:, 1] = rows, columns
    logical = reference._logical_shape_from_physical_dims((rows, columns))
    return _packed_with_shape(
        reference,
        packed_values.reshape(batch * packed_size, tail_size),
        shape,
        logical,
        offsets=offsets,
        permutation=(1, 0) if column_packed else (0, 1),
        force_explicit_ragged_dims=(1,) if column_packed else (0,),
    )


def _bmm_bias_values(input, result):
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor):
        if _batch_size(input) != _batch_size(result) or input.batch_first != result.batch_first:
            raise RuntimeError("baddbmm bias batch placement and size must match the matrix batch")
        if input._physical_shape.size(1) != 2:
            raise NotImplementedError("NestedTensor baddbmm bias requires per-sample matrices")
        values = _expand_nested_as_values(result, input)
    else:
        if not isinstance(input, Tensor):
            raise TypeError("baddbmm input must be a Tensor")
        rows, columns = result._max_physical_dims()
        shape = (_batch_size(result), rows, columns)
        if torch.broadcast_shapes(input.shape, shape) != shape:
            raise RuntimeError("baddbmm input must be broadcastable to the output matrix batch")
        # baddbmm always reads a dense bias against canonical [B, M, N],
        # even when its shape happens to match the packed numerical buffer.
        # Preserve singleton axes rather than materializing a padded expansion.
        aligned = (1,) * (3 - input.dim()) + tuple(input.shape)
        logical = aligned if result.batch_first else (aligned[1], aligned[0], aligned[2])
        values = _dense_alignment_to_values(result, input, _DenseReading(logical, batch_leads=True))
    if values is None:
        raise RuntimeError("baddbmm input must be broadcastable to every output matrix")
    if values.device != result.device:
        raise RuntimeError("baddbmm operands must be on the same device")
    if values.dtype != result.dtype:
        floating = (torch.float16, torch.bfloat16, torch.float32)
        if torch.is_autocast_enabled(result.device.type) and values.dtype in floating and result.dtype in floating:
            values = values.to(result.dtype)
        else:
            raise RuntimeError("baddbmm operands must have the same dtype")
    return values


def _baddbmm_empty_samples(lhs, rhs):
    from .nested_tensor import NestedTensor

    if lhs.dim() != 3 or rhs.dim() != 3:
        raise RuntimeError("bmm expects 3-D matrix operands")
    batch = _batch_size(lhs) if isinstance(lhs, NestedTensor) else lhs.shape[0]
    other_batch = _batch_size(rhs) if isinstance(rhs, NestedTensor) else rhs.shape[0]
    torch._check(batch == other_batch, lambda: "bmm matrix batch sizes must match without broadcasting")
    rows = (
        lhs._physical_shape[:, 0]
        if isinstance(lhs, NestedTensor)
        else torch.full((batch,), lhs.shape[1], dtype=torch.long, device="cpu")
    )
    columns = (
        rhs._physical_shape[:, 1]
        if isinstance(rhs, NestedTensor)
        else torch.full((batch,), rhs.shape[2], dtype=torch.long, device="cpu")
    )
    return (rows == 0) | (columns == 0)


@torch.library.custom_op("danling::_baddbmm_scalars", mutates_args=())
def _baddbmm_scalars(
    like: Tensor, bias: Tensor, empty: Tensor, alpha: torch.types.Number, beta: torch.types.Number
) -> tuple[Tensor, Tensor]:
    r"""Perform native checked Scalar conversion only when an actual output exists."""
    if bool(empty.all()):
        return like.new_ones(()), like.new_ones(())
    return like.new_full((), alpha), like.new_full((), beta)


@_baddbmm_scalars.register_fake
def _baddbmm_scalars_fake(like, bias, empty, alpha, beta):
    return like.new_empty(()), like.new_empty(())


@_baddbmm_scalars.register_vmap
def _baddbmm_scalars_vmap(info, in_dims, like, bias, empty, alpha, beta):
    # Coefficients depend on represented topology, never numerical values.
    # Both matrix products and bias participate so an empty mapping over any
    # operand can skip validation of unused Scalars, just as native baddbmm.
    if info.batch_size == 0:
        return (like.new_ones(()), like.new_ones(())), (None, None)
    empty_dim = in_dims[2]
    if empty_dim is None:
        return _baddbmm_scalars(like, bias, empty, alpha, beta), (None, None)
    outputs = [_baddbmm_scalars(like, bias, member, alpha, beta) for member in empty.movedim(empty_dim, 0).unbind()]
    return tuple(torch.stack(values) for values in zip(*outputs)), (0, 0)


def _contraction_operands(left, right):
    r"""Round autocast inputs before widening both the products and their adjoints."""
    device = left.device.type
    if device in ("cpu", "cuda") and torch.is_autocast_enabled(device):
        floating = (torch.float16, torch.bfloat16, torch.float32)
        if left.dtype in floating and right.dtype in floating:
            dtype = torch.get_autocast_dtype(device)
            left, right = left.to(dtype), right.to(dtype)
    if left.dtype != right.dtype:
        raise RuntimeError("bmm operands must have the same dtype")
    dtype = left.dtype
    if dtype == torch.bool:
        raise RuntimeError("bmm is not implemented for Bool")
    if dtype in (torch.float16, torch.bfloat16):
        # Convert before gathering repeated rows so index_select backward also
        # accumulates in FP32. A cast after the gather could overflow the VJP.
        left, right = left.float(), right.float()
    return left, right, dtype


def _square_groups(source, *others):
    r"""Group packed positions by matrix order without padding to the largest sample."""
    operands = (source, *others)
    if any(x.dim() != 3 or len(x.ragged_dims) != 2 for x in operands):
        return None
    shapes = source._element_shapes
    if shapes is None:
        if _is_compiling() or _is_fake_tensor(source._physical_shape):
            return None
        shapes = source._physical_shape.tolist()
    groups = {}
    offset = 0
    for rows, columns in shapes:
        if rows != columns:
            return None
        groups.setdefault(rows, []).append(offset)
        offset += rows * columns
    for other in others:
        if source.batch_first != other.batch_first or not _same_batch_meta(source, other):
            return None
        if not _graph_meta_equal(source._physical_shape, other._physical_shape, "matrix sizes must match"):
            return None
    indices = []
    for size, starts in groups.items():
        base = torch.tensor(starts, dtype=torch.long, device=source.device)
        local = torch.arange(size * size, device=source.device).reshape(size, size)
        rows = base[:, None, None] + local
        # A transpose may swap the logical axes without moving packed rows.
        for operand in operands:
            indices.append(rows if operand.ragged_dims == (0, 1) else rows.transpose(-1, -2))
    return tuple(indices)


def _square_matrix_values(operation, groups, *operands):
    r"""Apply a shape-preserving operation in equal-size batches, then restore packed order."""
    width = len(operands)
    results = []
    for start in range(0, len(groups), width):
        matrices = [value[groups[start + i]] for i, value in enumerate(operands)]
        results.append(operation(*matrices).reshape(-1))
    order = torch.cat([group.reshape(-1) for group in groups[::width]])
    return results[0].new_empty(operands[0].shape).scatter(0, order, torch.cat(results))


def _bmm_product_values(left, right, kind, extra, shape=None, column_packed=False):
    r"""Run the selected packed numerical kernel without rebuilding Tensor subclasses."""
    if kind == "rows":
        values = _bmm_weighted_rows(left, right, *extra)
    elif kind == "columns":
        values = _bmm_weighted_rows(right, left, *extra)
    elif kind == "outer":
        query, key = extra
        left, right, dtype = _contraction_operands(left, right)
        values = (left[query] * right[key]).sum(-1, dtype=left.dtype).to(dtype)
    elif kind == "contract":
        query, key = extra
        left, right, dtype = _contraction_operands(left, right)
        products = left.unsqueeze(-1) * right.index_select(0, key)
        values = torch.zeros_like(right).index_add(0, query, products).to(dtype)
    elif kind == "square":
        values = _square_matrix_values(torch.bmm, extra, left, right)
    else:
        values = torch.bmm(left, right)
        if shape is not None:
            if column_packed:
                values = values.transpose(1, 2)
            values = values.reshape(shape)
    return values


def _baddbmm_multiply(values, coefficient):
    r"""Match native derivative multiplication, including the real unit shortcut."""
    return values if coefficient == 1 and not isinstance(coefficient, complex) else values * coefficient


class _BaddbmmValues(torch.autograd.Function):
    r"""Apply Scalar coefficients after the native matrix VJP has reduced its rows."""

    generate_vmap_rule = True

    @staticmethod
    def forward(bias, left, right, product, alpha_value, beta_value, kind, extra, alpha, beta, column_packed, dtype):
        values = product if alpha == 1 else product * alpha_value
        if beta == 0:
            return values.clone()
        return values + (bias if beta == 1 else bias * beta_value)

    @staticmethod
    def setup_context(ctx, inputs, output):
        bias, left, right, product, _, _, ctx.kind, extra, ctx.alpha, ctx.beta, ctx.column_packed, ctx.dtype = inputs
        ctx.compute_dtype = product.dtype
        ctx.shape = product.shape
        ctx.left_meta = (left.shape, left.dtype, left.device)
        ctx.right_meta = (right.shape, right.dtype, right.device)
        ctx.bias_shape = bias.shape
        # A bilinear VJP needs only the opposite matrix. Do not reject legal
        # changes to an operand whose value its requested derivative never reads.
        ctx.save_for_backward(
            left if ctx.needs_input_grad[2] else None, right if ctx.needs_input_grad[1] else None, *extra
        )
        ctx.save_for_forward(left, right, *extra)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return (None,) * 12
        left, right, *extra = ctx.saved_tensors
        # requires_grad controls saved primals; the current engine targets
        # control which derivatives actually run, as for native baddbmm.
        need_bias, need_left, need_right = (
            required and torch._C._will_engine_execute_node(ctx.next_functions[index][0])
            for index, required in enumerate(ctx.needs_input_grad[:3])
        )
        grad_left = grad_right = None

        def product(lhs, rhs):
            return _bmm_product_values(lhs, rhs, ctx.kind, extra, ctx.shape, ctx.column_packed)

        if need_left and need_right:
            _, pullback = torch.func.vjp(product, left, right)
            grad_left, grad_right = pullback(gradient)
        elif need_left:
            shape, dtype, device = ctx.left_meta
            # The requested derivative is linear in this operand. Only the
            # opposite, saved matrix is read by its VJP; never differentiate
            # the unused direction through an uninitialized primal.
            _, pullback = torch.func.vjp(
                lambda lhs: product(lhs, right), torch.empty(shape, dtype=dtype, device=device)
            )
            (grad_left,) = pullback(gradient)
        elif need_right:
            shape, dtype, device = ctx.right_meta
            _, pullback = torch.func.vjp(lambda rhs: product(left, rhs), torch.empty(shape, dtype=dtype, device=device))
            (grad_right,) = pullback(gradient)
        alpha = ctx.alpha.conjugate() if isinstance(ctx.alpha, complex) else ctx.alpha
        if grad_left is not None:
            grad_left = _baddbmm_multiply(grad_left.to(ctx.dtype), alpha)
            grad_left = grad_left.to(torch.promote_types(grad_left.dtype, ctx.compute_dtype))
        if grad_right is not None:
            grad_right = _baddbmm_multiply(grad_right.to(ctx.dtype), alpha)
            grad_right = grad_right.to(torch.promote_types(grad_right.dtype, ctx.compute_dtype))
        beta = ctx.beta.conjugate() if isinstance(ctx.beta, complex) else ctx.beta
        grad_bias = None
        if need_bias:
            # Native low-precision derivatives round the matrix VJP before
            # Scalar multiplication, and the bias product before reduction.
            grad_bias = _baddbmm_multiply(gradient.to(ctx.dtype), beta).sum_to_size(ctx.bias_shape)
            grad_bias = grad_bias.to(torch.promote_types(grad_bias.dtype, ctx.compute_dtype))
        return grad_bias, grad_left, grad_right, None, None, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, bias_tangent, left_tangent, right_tangent, *unused):
        left, right, *extra = ctx.saved_tensors
        # Native baddbmm materializes both matrix directions, even when only
        # the bias carries a dual. A missing bias direction remains absent.
        if left_tangent is None:
            left_tangent = torch.zeros_like(left)
        if right_tangent is None:
            right_tangent = torch.zeros_like(right)
        first = _baddbmm_multiply(
            _bmm_product_values(left_tangent, right, ctx.kind, extra, ctx.shape, ctx.column_packed).to(ctx.dtype),
            ctx.alpha,
        )
        second = _baddbmm_multiply(
            _bmm_product_values(left, right_tangent, ctx.kind, extra, ctx.shape, ctx.column_packed).to(ctx.dtype),
            ctx.alpha,
        )
        if bias_tangent is None:
            product = first + second
            product = product.to(torch.result_type(product, ctx.beta))
        else:
            # Native JVP starts with the bias direction, then adds each matrix
            # direction. Both low-precision rounding and complex nonfinite
            # addition are sensitive to that order.
            product = (_baddbmm_multiply(bias_tangent.to(ctx.dtype), ctx.beta) + first) + second
        return product.to(torch.promote_types(product.dtype, ctx.compute_dtype))


@torch.compiler.allow_in_graph
def _baddbmm_values(
    bias, left, right, product, alpha_value, beta_value, kind, extra, alpha, beta, column_packed, dtype
):
    # Independent native view edges let the engine identify a requested input
    # even when it is a leaf or shared by several operator arguments.
    return _BaddbmmValues.apply(
        bias.view_as(bias),
        left.view_as(left),
        right.view_as(right),
        product,
        alpha_value,
        beta_value,
        kind,
        extra,
        alpha,
        beta,
        column_packed,
        dtype,
    )


@NestedTensorAtenRegistry.implement(aten.baddbmm.default, compile_safe=True)
def baddbmm(func, args, kwargs):
    r"""Batched matrix multiplication with a broadcast bias over the represented sample batch."""
    from .nested_tensor import NestedTensor

    input, lhs, rhs = args[:3]
    beta, alpha = kwargs.get("beta", 1), kwargs.get("alpha", 1)
    if not all(isinstance(operand, Tensor) for operand in (input, lhs, rhs)):
        raise TypeError("baddbmm operands must be Tensors")
    if lhs.dim() != 3 or rhs.dim() != 3:
        raise RuntimeError("bmm expects 3-D matrix operands")
    device_type = lhs.device.type
    floating = (torch.float16, torch.bfloat16, torch.float32)
    autocast = device_type in ("cpu", "cuda") and torch.is_autocast_enabled(device_type)
    if autocast and all(operand.dtype in floating for operand in (input, lhs, rhs)):
        dtype = torch.get_autocast_dtype(device_type)
    else:
        if input.dtype != lhs.dtype or lhs.dtype != rhs.dtype:
            raise RuntimeError("baddbmm operands must have the same dtype")
        dtype = lhs.dtype
    # Native baddbmm adds the bias before rounding its accumulator. Quantize
    # autocast inputs first, then keep low-precision products and bias in FP32
    # until the final output cast.
    compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    with torch.autocast(device_type=device_type, enabled=False):

        def convert(operand):
            values = operand.values() if isinstance(operand, NestedTensor) else operand
            values = values.to(dtype).to(compute_dtype)
            return operand.packed_like(values) if isinstance(operand, NestedTensor) else values

        input, lhs, rhs = (convert(operand) for operand in (input, lhs, rhs))
        contracted = _bmm_static_extent(lhs, 1)
        if contracted is None:
            contracted = _bmm_static_extent(rhs, 0)
        zero_contraction = contracted is not None and contracted == 0
        # Build the plan with autograd enabled: values() may project a wrapper
        # leaf whose raw child intentionally does not require gradients.
        kind, left, right, extra, wrap = _bmm_product_plan(lhs, rhs)
        with torch.no_grad():
            product = _bmm_product_values(left, right, kind, extra)
        result = wrap(product)
        if not isinstance(result, NestedTensor):
            if not isinstance(input, NestedTensor):
                return func(*args, **kwargs)
            result = _bmm_uniform_result(input, result)
        bias = _bmm_bias_values(input, result)
        values = result.values()
        if zero_contraction:
            # Both genuine matrix inputs are empty. Reuse native zero-K
            # baddbmm over packed output coordinates, retaining their source
            # edges and native Scalar validation without padding or copies.
            left_values = lhs.values() if isinstance(lhs, NestedTensor) else lhs
            right_values = rhs.values() if isinstance(rhs, NestedTensor) else rhs
            rows = values.shape[0]
            columns = values.shape[1] if values.dim() == 2 else 1
            packed_bias = torch.broadcast_to(bias, values.shape).to(dtype).reshape(1, rows, columns)
            left = left_values.to(dtype).reshape(1, rows, 0)
            right = right_values.to(dtype).reshape(1, 0, columns)
            output = func(packed_bias, left, right, alpha=alpha, beta=beta)
            return result._packed_like_unchecked(output.reshape(values.shape))
        alpha_value, beta_value = 1, beta
        if alpha != 1 or beta not in (0, 1):
            empty = _baddbmm_empty_samples(lhs, rhs)
            alpha_value, beta_value = _baddbmm_scalars(values.detach(), bias.detach(), empty, alpha, beta)
        bias = torch.broadcast_to(bias, values.shape)
        column_packed = kind == "dense" and result._ragged_dims == (1,)
        values = _baddbmm_values(
            bias, left, right, values, alpha_value, beta_value, kind, extra, alpha, beta, column_packed, dtype
        )
        return result._packed_like_unchecked(values.to(dtype))


def _bmm_jagged_plan(lhs, rhs):
    groups = _square_groups(lhs, rhs)
    if groups:
        return "square", lhs.values(), rhs.values(), groups, lhs._packed_like_unchecked
    meta = _jagged_outer_matmul_meta(lhs, rhs)
    if meta is not None:
        prefix_rank, _ = meta
        pair_indices = _packed_pair_indices(lhs)
        if pair_indices is None:
            query, key, lengths = _packed_pair_indices_from_offsets(lhs)

            def wrap(values):
                result = _restore_complementary_square_prefix(
                    lhs.packed_with_square_lengths(values, lengths), prefix_rank
                )
                return result._packed_like_unchecked(values) if values.requires_grad else result

        else:
            query, key, pair_sizes = pair_indices
            keep_dims = (*range(prefix_rank), prefix_rank, prefix_rank)
            shape, _, element_shapes = lhs._shape_meta_from_components(keep_dims=keep_dims)

            def wrap(values):
                return _packed_with_shape(
                    lhs,
                    values,
                    shape,
                    lhs._logical_shape_from_components(keep_dims=keep_dims),
                    offsets=_offsets_from_packed_sizes(lhs, pair_sizes),
                    permutation=(prefix_rank, prefix_rank + 1, *range(prefix_rank)),
                    packed_sizes=pair_sizes,
                    element_shapes=element_shapes,
                )

        return "outer", lhs.values(), rhs.values(), (query, key), wrap
    if _jagged_contract_matmul_meta(lhs, rhs) is not None:
        pair_indices = _packed_pair_indices(rhs)
        if pair_indices is None:
            query, key = _packed_pair_indices_for_square(rhs, lhs)
        else:
            query, key, _ = pair_indices
        if lhs._varying_dims[0] > lhs._varying_dims[1]:
            query, key = key, query
        return "contract", lhs.values(), rhs.values(), (query, key), rhs._packed_like_unchecked
    return None


def _bmm_product_plan(lhs, rhs):
    r"""Read differentiable packed operands and select their existing numerical kernel."""
    from .nested_tensor import NestedTensor

    if not isinstance(lhs, Tensor) or not isinstance(rhs, Tensor):
        raise TypeError("bmm matrix operands must be Tensors")
    if lhs.dim() != 3 or rhs.dim() != 3:
        raise RuntimeError("bmm expects 3-D matrix operands")
    nested = [operand for operand in (lhs, rhs) if isinstance(operand, NestedTensor)]
    if not nested:
        return "dense", lhs, rhs, (), lambda values: values
    if any(operand._physical_shape.size(1) != 2 for operand in nested):
        raise RuntimeError("bmm expects batches of two-dimensional matrices")
    batches = [
        _batch_size(operand) if isinstance(operand, NestedTensor) else operand.shape[0] for operand in (lhs, rhs)
    ]
    torch._check(batches[0] == batches[1], lambda: "bmm matrix batch sizes must match without broadcasting")
    if len(nested) == 2 and lhs.batch_first != rhs.batch_first:
        raise RuntimeError("bmm NestedTensor batch placement must match")
    if lhs.device != rhs.device:
        raise RuntimeError("bmm operands must be on the same device")
    for index, operand in enumerate((lhs, rhs)):
        if isinstance(operand, NestedTensor):
            if index == 0:
                lhs = _canonical_static_layout(operand)
            else:
                rhs = _canonical_static_layout(operand)
    left_inner, right_inner = _bmm_static_extent(lhs, 1), _bmm_static_extent(rhs, 0)
    if left_inner is None and right_inner is None:
        if isinstance(lhs, NestedTensor) and isinstance(rhs, NestedTensor):
            plan = _bmm_jagged_plan(lhs, rhs)
            if plan is not None:
                return plan
        raise NotImplementedError("packed bmm requires a static contracted feature dimension")
    contracted = left_inner if left_inner is not None else right_inner
    for operand, dim in ((lhs, 1), (rhs, 0)):
        if isinstance(operand, NestedTensor):
            torch._assert_async(
                torch.all(operand._physical_shape[:, dim] == contracted), "bmm contracted dimensions must match"
            )
        else:
            torch._check(operand.shape[dim + 1] == contracted, lambda: "bmm contracted dimensions must match")
    columns = _bmm_static_extent(rhs, 1)
    if isinstance(lhs, NestedTensor) and lhs._ragged_dims == (0,) and columns is not None:
        matrices = _bmm_dense_batch(rhs, contracted, columns)
        batch = lhs.packed_batch_indices(device=lhs.device)
        return (
            "rows",
            lhs.values(),
            matrices,
            (batch, lhs._offsets),
            lambda values: _packed_new_last_dim(lhs, values, columns),
        )
    rows = _bmm_static_extent(lhs, 0)
    if isinstance(rhs, NestedTensor) and rhs._ragged_dims == (1,) and rows is not None:
        matrices = _bmm_dense_batch(lhs, rows, contracted).transpose(1, 2)
        batch = rhs.packed_batch_indices(device=rhs.device)
        return (
            "columns",
            matrices,
            rhs.values(),
            (batch, rhs._offsets),
            lambda values: _packed_new_dim_size(rhs, values, 0, rows),
        )
    if rows is not None and columns is not None:
        left = _bmm_dense_batch(lhs, rows, contracted)
        right = _bmm_dense_batch(rhs, contracted, columns)
        return "dense", left, right, (), lambda values: _bmm_uniform_result(nested[0], values)
    if isinstance(lhs, NestedTensor) and isinstance(rhs, NestedTensor):
        plan = _bmm_jagged_plan(lhs, rhs)
        if plan is not None:
            return plan
    raise NotImplementedError("packed bmm requires a static output dimension on one operand")


@NestedTensorAtenRegistry.implement(aten.bmm.default, compile_safe=True)
def bmm(func, args, kwargs):
    r"""Multiply logical rank-three batches, pairing each sample's two-dimensional matrices."""
    kind, left, right, extra, wrap = _bmm_product_plan(*args[:2])
    return wrap(_bmm_product_values(left, right, kind, extra))


@NestedTensorFuncRegistry.implement(aten.diagonal.default)
def public_diagonal(self, offset=0, dim1=0, dim2=1):
    r"""Use a native view for static axes, and sample coordinates for ragged diagonals."""
    dims = tuple(_translate_non_batch_dim(self, dim, name="diagonal") for dim in (dim1, dim2))
    if all(dim in self._static_dims for dim in dims) and not _uses_packed_view_autograd(self):
        from .nested_tensor import _native_view_grad_fn

        with torch._C.DisableTorchFunctionSubclass():
            result = aten.diagonal.default(self, offset, dim1, dim2)
        _native_view_grad_fn(result)
        return result
    return diagonal(aten.diagonal.default, (self, offset, dim1, dim2), {}, native=False)


@NestedTensorAtenRegistry.implement(aten.diagonal.default)
def diagonal(func, args, kwargs, *, native=True):
    r"""Apply ``diagonal`` on packed values when both selected dims are static per-element dims."""
    source = args[0]
    offset = args[1] if len(args) > 1 else kwargs.get("offset", 0)
    dim1 = args[2] if len(args) > 2 else kwargs.get("dim1", 0)
    dim2 = args[3] if len(args) > 3 else kwargs.get("dim2", 1)
    dim1_adj = _translate_non_batch_dim(source, dim1, name="diagonal")
    dim2_adj = _translate_non_batch_dim(source, dim2, name="diagonal")
    values_dim1 = _physical_to_values_dim(source, dim1_adj)
    values_dim2 = _physical_to_values_dim(source, dim2_adj)
    batch_first = _get_batch_dim(source) == 0 or 0 in (dim1_adj, dim2_adj)
    if values_dim1 is None or values_dim2 is None:
        return _apply_per_element_nested(source, lambda t: func(t, offset, dim1_adj, dim2_adj), batch_first=batch_first)

    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        out_values = func(source.values(), offset, values_dim1, values_dim2)
    keep_dims = tuple(dim for dim in range(source._physical_shape.size(1)) if dim not in (dim1_adj, dim2_adj))
    suffix = (out_values.shape[-1],)
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(keep_dims=keep_dims, suffix=suffix)
    result = _packed_with_shape(
        source,
        out_values,
        shape,
        source._logical_shape_from_components(keep_dims=keep_dims, suffix=suffix, batch_first=batch_first),
        batch_first=batch_first,
        permutation=source._project_permutation(keep_dims=keep_dims, suffix=suffix),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )
    if not native:
        return result
    dim1, dim2 = _normalize_dim(dim1, source.dim()), _normalize_dim(dim2, source.dim())
    strides = source.stride()
    diagonal_stride = strides[dim1] + strides[dim2]
    kept = tuple(stride for axis, stride in enumerate(strides) if axis not in (dim1, dim2))
    shift = abs(offset) * strides[dim2 if offset >= 0 else dim1] if suffix[0] else 0
    return _native_alias_result(
        func,
        args,
        kwargs,
        result,
        view_ops=(("diagonal", (offset, dim1, dim2)),),
        logical_strides=(*kept, diagonal_stride),
        logical_offset=source.storage_offset() + shift,
    )


@NestedTensorAtenRegistry.implement(aten.diagonal_backward.default)
def diagonal_backward(func, args, kwargs):
    r"""Restore packed dimensions from the original view, including permuted static axes."""
    from .nested_tensor import _NATIVE_VIEW_CONTEXT, _view_reference

    node = torch._C._current_autograd_node()
    if node is None or _NATIVE_VIEW_CONTEXT not in node.metadata:
        raise NotImplementedError("NestedTensor diagonal backward needs the original sample layout")
    context = node.metadata[_NATIVE_VIEW_CONTEXT]
    grad, _, offset, dim1, dim2 = args
    source = _view_reference(context)
    values = _expand_nested_as_values(_view_reference(context, True), grad)
    axes = tuple(_physical_to_values_dim(source, _translate_dim(source, dim)) for dim in (dim1, dim2))
    output = func(values, source._packed_values.shape, offset, *axes)
    return source._packed_like_unchecked(output)


@NestedTensorAtenRegistry.implement(aten._linalg_check_errors.default)
def linalg_check_errors(func, args, kwargs):
    r"""Dispatch handler for ``aten._linalg_check_errors`` that preserves its ``None`` return contract."""
    from .nested_tensor import NestedTensor

    info = args[0]
    if isinstance(info, NestedTensor):
        func(info.values(), *args[1:], **kwargs)
        return None
    return func(*args, **kwargs)


@NestedTensorAtenRegistry.implement(aten.linalg_eigh.default)
@NestedTensorAtenRegistry.implement(aten._linalg_eigh.default)
def linalg_eigh(func, args, kwargs):
    r"""Dispatch handler for linalg_eigh with packed fast path for matrix-batched packed values."""
    source = _canonical_static_layout(args[0])
    cls = type(source)
    if not _has_static_matrix_axes(source):
        if _batch_size(source) == 0:
            empty = cls([], **source._meta(include_dtype=True))
            return empty, empty
        eigvals_list, eigvecs_list = [], []
        for t in source._storage:
            eigvals, eigvecs = func(t, *args[1:], **kwargs)
            eigvals_list.append(eigvals)
            eigvecs_list.append(eigvecs)
        return cls(eigvals_list, **source._meta()), cls(eigvecs_list, **source._meta())

    eigvals_values, eigvecs_values = func(source.values(), *args[1:], **kwargs)
    eigvals_shape, eigvals_packed_sizes, eigvals_element_shapes = source._drop_trailing_physical_dims_meta(1)
    return (
        _packed_with_shape(
            source,
            eigvals_values,
            eigvals_shape,
            source._logical_shape_from_components(keep_dims=tuple(range(max(source._physical_shape.size(1) - 1, 0)))),
            permutation=source._permutation_after_dropping_trailing_dims(1),
            packed_sizes=eigvals_packed_sizes,
            element_shapes=eigvals_element_shapes,
        ),
        source._packed_like_unchecked(eigvecs_values),
    )


@NestedTensorAtenRegistry.implement(aten.linalg_qr.default)
def linalg_qr(func, args, kwargs):
    r"""Dispatch handler for linalg_qr with packed fast path for matrix-batched packed values."""
    source = _canonical_static_layout(args[0])
    cls = type(source)
    if not _has_static_matrix_axes(source):
        if _batch_size(source) == 0:
            empty = cls([], **source._meta(include_dtype=True))
            return empty, empty
        q_list, r_list = [], []
        for t in source._storage:
            q, r = func(t, *args[1:], **kwargs)
            q_list.append(q)
            r_list.append(r)
        return cls(q_list, **source._meta()), cls(r_list, **source._meta())

    q_values, r_values = func(source.values(), *args[1:], **kwargs)
    q_shape, q_packed_sizes, q_element_shapes = source._replace_trailing_physical_dims_meta(q_values.shape[-2:])
    r_shape, r_packed_sizes, r_element_shapes = source._replace_trailing_physical_dims_meta(r_values.shape[-2:])
    return (
        _packed_with_shape(
            source,
            q_values,
            q_shape,
            source._logical_shape_from_components(
                replace_dims={
                    max(source._physical_shape.size(1) - 2, 0): int(q_values.shape[-2]),
                    max(source._physical_shape.size(1) - 1, 0): int(q_values.shape[-1]),
                }
            ),
            permutation=source._permutation,
            packed_sizes=q_packed_sizes,
            element_shapes=q_element_shapes,
        ),
        _packed_with_shape(
            source,
            r_values,
            r_shape,
            source._logical_shape_from_components(
                replace_dims={
                    max(source._physical_shape.size(1) - 2, 0): int(r_values.shape[-2]),
                    max(source._physical_shape.size(1) - 1, 0): int(r_values.shape[-1]),
                }
            ),
            permutation=source._permutation,
            packed_sizes=r_packed_sizes,
            element_shapes=r_element_shapes,
        ),
    )


@NestedTensorAtenRegistry.implement(aten.linalg_solve.default)
def linalg_solve(func, args, kwargs):
    r"""Dispatch handler for linalg_solve with packed fast paths when ragged dim remains element-local."""
    from .nested_tensor import NestedTensor

    mat_a, mat_b = args[0], args[1]
    if isinstance(mat_a, NestedTensor):
        mat_a = _canonical_static_layout(mat_a)
    if isinstance(mat_b, NestedTensor):
        mat_b = _canonical_static_layout(mat_b)
    if isinstance(mat_a, NestedTensor):
        if isinstance(mat_b, NestedTensor):
            if _batch_size(mat_a) != _batch_size(mat_b):
                raise ValueError(
                    "linalg.solve: NestedTensor batch length mismatch between input and B: "
                    f"input={_batch_size(mat_a)}, B={_batch_size(mat_b)}"
                )
            if mat_a._has_same_structure(mat_b) and _has_static_matrix_axes(mat_a) and _has_static_matrix_axes(mat_b):
                return _packed_with_tail_from_values(mat_a, func(mat_a.values(), mat_b.values(), *args[2:], **kwargs))
            return per_element_fallback(func, args, kwargs)
        if isinstance(mat_b, Tensor) and _has_static_matrix_axes(mat_a):
            return _packed_with_tail_from_values(mat_a, func(mat_a.values(), mat_b, *args[2:], **kwargs))
        return per_element_fallback(func, args, kwargs)

    if isinstance(mat_b, NestedTensor):
        if isinstance(mat_a, Tensor) and mat_a.dim() == 2 and _has_static_matrix_axes(mat_b):
            return _packed_with_tail_from_values(mat_b, func(mat_a, mat_b.values(), *args[2:], **kwargs))
        return per_element_fallback(func, args, kwargs)

    return func(*args, **kwargs)


@NestedTensorAtenRegistry.implement(aten._linalg_solve_ex.default)
def linalg_solve_ex(func, args, kwargs):
    r"""Dispatch handler for ``aten._linalg_solve_ex`` to support ``linalg_solve`` decomposition paths."""
    from .nested_tensor import NestedTensor

    mat_a, mat_b = args[0], args[1]
    if isinstance(mat_a, NestedTensor):
        mat_a = _canonical_static_layout(mat_a)
    if isinstance(mat_b, NestedTensor):
        mat_b = _canonical_static_layout(mat_b)
    if isinstance(mat_a, NestedTensor):
        if isinstance(mat_b, NestedTensor):
            if _batch_size(mat_a) != _batch_size(mat_b):
                raise ValueError(
                    "linalg.solve: NestedTensor batch length mismatch between input and B: "
                    f"input={_batch_size(mat_a)}, B={_batch_size(mat_b)}"
                )
            if mat_a._has_same_structure(mat_b) and _has_static_matrix_axes(mat_a) and _has_static_matrix_axes(mat_b):
                result, lu, pivots, info = func(mat_a.values(), mat_b.values(), *args[2:], **kwargs)
                return (
                    _packed_with_tail_from_values(mat_a, result),
                    mat_a._packed_like_unchecked(lu),
                    _packed_with_tail_from_values(mat_a, pivots),
                    _packed_with_tail_from_values(mat_a, info),
                )
            return per_element_fallback(func, args, kwargs)
        if isinstance(mat_b, Tensor) and _has_static_matrix_axes(mat_a):
            result, lu, pivots, info = func(mat_a.values(), mat_b, *args[2:], **kwargs)
            return (
                _packed_with_tail_from_values(mat_a, result),
                mat_a._packed_like_unchecked(lu),
                _packed_with_tail_from_values(mat_a, pivots),
                _packed_with_tail_from_values(mat_a, info),
            )
        return per_element_fallback(func, args, kwargs)

    if isinstance(mat_b, NestedTensor):
        return per_element_fallback(func, args, kwargs)

    return func(*args, **kwargs)


@NestedTensorAtenRegistry.implement(aten.linalg_svd.default)
@NestedTensorAtenRegistry.implement(aten._linalg_svd.default)
def linalg_svd(func, args, kwargs):
    r"""Dispatch handler for linalg_svd with packed fast path for matrix-batched packed values."""
    source = _canonical_static_layout(args[0])
    cls = type(source)
    if not _has_static_matrix_axes(source):
        if _batch_size(source) == 0:
            empty = cls([], **source._meta(include_dtype=True))
            return empty, empty, empty
        u_list, s_list, vh_list = [], [], []
        for t in source._storage:
            u, s, vh = func(t, *args[1:], **kwargs)
            u_list.append(u)
            s_list.append(s)
            vh_list.append(vh)
        meta = source._meta()
        return cls(u_list, **meta), cls(s_list, **meta), cls(vh_list, **meta)

    u_values, s_values, vh_values = func(source.values(), *args[1:], **kwargs)
    k = int(s_values.shape[-1])
    u_shape, u_packed_sizes, u_element_shapes = source._replace_trailing_physical_dims_meta(u_values.shape[-2:])
    vh_shape, vh_packed_sizes, vh_element_shapes = source._replace_trailing_physical_dims_meta(vh_values.shape[-2:])
    s_shape, s_packed_sizes, s_element_shapes = source._drop_trailing_physical_dims_meta(2, suffix=(k,))
    return (
        _packed_with_shape(
            source,
            u_values,
            u_shape,
            source._logical_shape_from_components(
                replace_dims={
                    max(source._physical_shape.size(1) - 2, 0): int(u_values.shape[-2]),
                    max(source._physical_shape.size(1) - 1, 0): int(u_values.shape[-1]),
                }
            ),
            permutation=source._permutation,
            packed_sizes=u_packed_sizes,
            element_shapes=u_element_shapes,
        ),
        _packed_with_shape(
            source,
            s_values,
            s_shape,
            source._logical_shape_from_components(
                keep_dims=tuple(range(max(source._physical_shape.size(1) - 2, 0))),
                suffix=(k,),
            ),
            permutation=source._permutation_after_replacing_trailing_dims(2, 1),
            packed_sizes=s_packed_sizes,
            element_shapes=s_element_shapes,
        ),
        _packed_with_shape(
            source,
            vh_values,
            vh_shape,
            source._logical_shape_from_components(
                replace_dims={
                    max(source._physical_shape.size(1) - 2, 0): int(vh_values.shape[-2]),
                    max(source._physical_shape.size(1) - 1, 0): int(vh_values.shape[-1]),
                }
            ),
            permutation=source._permutation,
            packed_sizes=vh_packed_sizes,
            element_shapes=vh_element_shapes,
        ),
    )


@NestedTensorAtenRegistry.implement(aten.matmul.default)
def matmul(func, args, kwargs):
    r"""Dispatch handler for matmul with packed fast paths when ragged dim remains element-local."""
    from .nested_tensor import NestedTensor

    lhs, rhs = args[0], args[1]
    if _matmul_is_exact_bmm(lhs, rhs):
        source = lhs if isinstance(lhs, NestedTensor) else rhs
        rows = _uniform_physical_extent(source._physical_shape, 0)
        columns = _uniform_physical_extent(source._physical_shape, 1)
        if rows is not None and columns is not None:
            left = _bmm_dense_batch(lhs, rows, columns) if isinstance(lhs, NestedTensor) else lhs
            right = _bmm_dense_batch(rhs, rows, columns) if isinstance(rhs, NestedTensor) else rhs
            return _bmm_uniform_result(source, torch.bmm(left, right))
        return bmm(aten.bmm.default, (lhs, rhs), {})
    if isinstance(lhs, NestedTensor):
        lhs = _canonical_static_layout(lhs)
    if isinstance(rhs, NestedTensor):
        rhs = _canonical_static_layout(rhs)

    if isinstance(lhs, NestedTensor):
        if isinstance(rhs, NestedTensor):
            jagged = _packed_jagged_matmul(lhs, rhs)
            if jagged is not None:
                return jagged
            if lhs.values().dim() == rhs.values().dim() == 4:
                square = _binary_complementary_singleton_square(lhs, rhs, torch.bmm, (), kwargs)
                if square is not None:
                    return square
            if lhs._has_same_structure(rhs) and _has_static_matrix_axes(lhs) and _has_static_matrix_axes(rhs):
                return _packed_with_tail_from_values(lhs, func(lhs.values(), rhs.values(), **kwargs))
            return per_element_fallback(func, args, kwargs)
        if isinstance(rhs, Tensor) and _has_static_last_axis(lhs) and lhs.values().dim() >= 2 and rhs.dim() <= 2:
            values = func(lhs.values(), rhs, **kwargs)
            if rhs.dim() == 1:
                return _packed_without_dim(lhs, lhs._physical_shape.size(1) - 1, values)
            return _packed_with_tail_from_values(lhs, values)
        return per_element_fallback(func, args, kwargs)

    if isinstance(rhs, NestedTensor):
        if isinstance(lhs, Tensor) and lhs.dim() == 2 and rhs.values().dim() == 2:
            if 0 not in rhs._varying_dims:
                new_values = torch.mm(rhs.values(), lhs.transpose(0, 1))
                return _packed_new_dim_size(rhs, new_values, 0, int(lhs.shape[0]))
            extents = _uniform_matrix_extents(rhs)
            if extents is not None:
                rhs_batched = rhs.values().view(_batch_size(rhs), *extents)
                return _from_uniform_batched_output(rhs, func(lhs, rhs_batched, **kwargs))
        if isinstance(lhs, Tensor) and lhs.dim() > 2 and rhs.values().dim() == 2:
            extents = _uniform_matrix_extents(rhs)
            if extents is not None:
                rhs_batched = rhs.values().view(_batch_size(rhs), *extents)
                out = func(lhs.unsqueeze(0), rhs_batched.unsqueeze(1), **kwargs)
                return _from_uniform_batched_output(rhs, out.reshape(_batch_size(rhs), *lhs.shape[:-1], extents[1]))
        if isinstance(lhs, Tensor) and lhs.dim() <= 2 and _has_static_matrix_axes(rhs):
            values = func(lhs, rhs.values(), **kwargs)
            if lhs.dim() == 1:
                return _packed_without_dim(rhs, rhs._physical_shape.size(1) - 2, values)
            return _packed_with_tail_from_values(rhs, values)
        return per_element_fallback(func, args, kwargs)

    return func(*args, **kwargs)


@NestedTensorAtenRegistry.implement(aten.det.default)
@NestedTensorAtenRegistry.implement(aten.linalg_det.default)
def matrix_last2_to_scalar(func, args, kwargs):
    r"""Apply determinant-like ops and drop trailing matrix dims in metadata."""
    source = _canonical_static_layout(args[0])
    if not _has_static_matrix_axes(source):
        if source._physical_shape.size(1) == 2:
            torch._assert_async(
                (source._physical_shape[:, 0] == source._physical_shape[:, 1]).all(),
                "linalg.det: A must be batches of square matrices",
            )
        if source._physical_shape.size(1) != 2:
            return _apply_per_element_nested(source, lambda t: func(t, *args[1:], **kwargs))

        device = source.device
        batch = _batch_size(source)
        rows = source._physical_shape[:, 0].to(device=device, dtype=torch.long)
        cols = source._physical_shape[:, 1].to(device=device, dtype=torch.long)
        max_rows, max_cols = source._max_physical_dims()

        padded = source.values().new_zeros((batch, max_rows, max_cols))
        if source.values().numel() > 0:
            padded[source._packed_dense_index(device=device)] = source.values()

        row_coords = torch.arange(max_rows, device=device, dtype=torch.long).view(1, max_rows, 1)
        col_coords = torch.arange(max_cols, device=device, dtype=torch.long).view(1, 1, max_cols)
        inside = (row_coords < rows.view(batch, 1, 1)) & (col_coords < cols.view(batch, 1, 1))
        eye = torch.eye(max_rows, max_cols, dtype=source.values().dtype, device=device).expand(batch, -1, -1)
        values = func(torch.where(inside, padded, eye), *args[1:], **kwargs)
        return source._from_scalar_result_values(values, raw_output=True)
    out_values = func(source.values(), *args[1:], **kwargs)
    out_shape, packed_sizes, element_shapes = source._drop_trailing_physical_dims_meta(2)
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        source._logical_shape_from_components(keep_dims=tuple(range(max(source._physical_shape.size(1) - 2, 0)))),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


@NestedTensorAtenRegistry.implement(aten.triu.default)
@NestedTensorAtenRegistry.implement(aten.tril.default)
@NestedTensorAtenRegistry.implement(aten.matrix_exp.default)
@NestedTensorAtenRegistry.implement(aten.inverse.default)
@NestedTensorAtenRegistry.implement(aten.linalg_inv.default)
@NestedTensorAtenRegistry.implement(aten.linalg_cholesky.default)
def matrix_last2_unary(func, args, kwargs):
    r"""Apply matrix-style unary ops on packed values when ragged dim-0 is a batch axis."""
    source = _canonical_static_layout(args[0])
    if not _has_static_matrix_axes(source):
        return _apply_per_element_nested(source, lambda t: func(t, *args[1:], **kwargs))
    return source._packed_like_unchecked(func(source.values(), *args[1:], **kwargs))


@NestedTensorAtenRegistry.implement(aten.matrix_power.default)
@NestedTensorAtenRegistry.implement(aten.linalg_matrix_power.default)
def matrix_power(func, args, kwargs):
    r"""Apply matrix power on packed values when the ragged leading dim stays element-local."""
    source = _canonical_static_layout(args[0])
    if not _has_static_matrix_axes(source):
        return _apply_per_element_nested(source, lambda t: func(t, *args[1:], **kwargs))
    return source._packed_like_unchecked(func(source.values(), *args[1:], **kwargs))


# See also torch_functions.py::mm for the torch-level handler (mixed-type cases).
@NestedTensorAtenRegistry.implement(aten.mm.default)
def mm(func, args, kwargs):
    r"""Dispatch handler for matrix multiply (NT x dense) on packed _values."""
    from .nested_tensor import NestedTensor

    mat1, mat2 = args[0], args[1]
    if (
        isinstance(mat1, NestedTensor)
        and not isinstance(mat2, NestedTensor)
        and mat1.values().dim() == 2
        and _has_static_last_axis(mat1)
    ):
        new_values = func(mat1.values(), mat2, **kwargs)
        return _packed_new_last_dim(mat1, new_values, mat2.shape[1])
    if (
        not isinstance(mat1, NestedTensor)
        and isinstance(mat2, NestedTensor)
        and isinstance(mat1, Tensor)
        and mat1.dim() == 2
        and mat2.values().dim() == 2
    ):
        if 0 not in mat2._varying_dims:
            new_values = func(mat2.values(), mat1.transpose(0, 1), **kwargs)
            return _packed_new_dim_size(mat2, new_values, 0, int(mat1.shape[0]))
        extents = _uniform_matrix_extents(mat2)
        if extents is not None:
            rhs_batched = mat2.values().view(len(mat2), *extents)
            return _from_uniform_batched_output(mat2, torch.matmul(mat1, rhs_batched))
    return per_element_fallback(func, args, kwargs)


@NestedTensorAtenRegistry.implement(aten.trace.default)
def trace(func, args, kwargs):
    r"""Apply ``trace`` per element to preserve the underlying 2-D tensor semantics."""
    source = args[0]
    return _apply_per_element_nested(source, lambda t: func(t, **kwargs))


# ---------------------------------------------------------------------------
# Normalization ops — operate on packed _values
# ---------------------------------------------------------------------------


@NestedTensorAtenRegistry.implement(aten.native_layer_norm.default)
def native_layer_norm(func, args, kwargs):
    r"""Dispatch handler for layer norm on packed _values."""
    source = args[0]
    output, mean, rstd = func(source.values(), *args[1:], **kwargs)
    return source._packed_like_unchecked(output), mean, rstd


@NestedTensorAtenRegistry.implement(aten.native_layer_norm_backward.default)
def native_layer_norm_backward(func, args, kwargs):
    r"""Dispatch handler for layer norm backward on packed _values."""
    from .nested_tensor import NestedTensor

    grad_out, input_ = args[0], args[1]
    sources = [a for a in (grad_out, input_) if isinstance(a, NestedTensor)]
    if not sources:
        return func(*args, **kwargs)
    if len(sources) == 2 and not sources[0]._has_same_layout(sources[1]):
        return per_element_fallback(func, args, kwargs)
    ref = sources[0]
    g = grad_out.values() if isinstance(grad_out, NestedTensor) else grad_out
    i = input_.values() if isinstance(input_, NestedTensor) else input_
    # args: grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask
    grad_input, grad_weight, grad_bias = func(g, i, *args[2:], **kwargs)
    return ref._packed_like_unchecked(grad_input), grad_weight, grad_bias


# ---------------------------------------------------------------------------
# Random tensor creation ops — same pattern as empty_like/zeros_like
# ---------------------------------------------------------------------------


@NestedTensorAtenRegistry.implement(aten.multinomial.default)
def multinomial(func, args, kwargs):
    r"""Sample static categories independently for every packed probability row."""
    source = args[0]
    if source._ragged_dims != (0,) or source.values().dim() != 2:
        return per_element_fallback(func, args, kwargs)
    values = func(source.values(), *args[1:], **kwargs)
    return _packed_with_static_tail_from_values(source, values)


ATEN_RANDOM_CREATION_OPS = [
    aten.rand_like.default,
    aten.randn_like.default,
    aten.randint_like.default,
    aten.randint_like.low_dtype,
]


# ---------------------------------------------------------------------------
# RNG in-place ops — shape-preserving mutations on _values
# ---------------------------------------------------------------------------

ATEN_INPLACE_RNG_OPS = [
    aten.uniform_.default,
    aten.normal_.default,
]


# ---------------------------------------------------------------------------
# Shape-preserving unary-like ops (extra scalar/keyword args, operate on _values)
# ---------------------------------------------------------------------------

ATEN_UNARY_LIKE_OPS = [
    aten.clamp.default,
    aten.clamp_min.default,
    aten.clamp_max.default,
    aten.nan_to_num.default,
    aten.alpha_dropout.default,
    aten.feature_alpha_dropout.default,
    aten.feature_dropout.default,
    aten.bernoulli.default,
]

# ---------------------------------------------------------------------------
# Shape/view ops — operate on packed _values and update metadata
# ---------------------------------------------------------------------------


def _shape_ragged_offsets(shape: Tensor, ragged_dims: tuple[int, ...], parent_sizes=None) -> tuple[Tensor, ...]:
    r"""Build rectangular row splits using known parent cardinalities when tracing."""
    parents = shape.new_ones((shape.shape[0],))
    offsets = []
    for level, dim in enumerate(ragged_dims):
        if parent_sizes is None:
            if _is_compiling() or _is_fake_tensor(shape):
                _compile_unsupported("NestedTensor batch reshape", "ragged parent cardinalities are unavailable")
            count = int(parents.sum())
        else:
            count = parent_sizes[level]
        widths = torch.repeat_interleave(shape[:, dim], parents, output_size=count)
        offsets.append(torch.cat((widths.new_zeros(1), widths.cumsum(0))))
        parents = parents * shape[:, dim]
    return tuple(offsets)


def _flatten_batch_rows(source: NestedTensor):
    r"""Merge the batch and first element axis using packed coordinates."""
    values = source.values()
    static_position = next((axis for axis, dim in enumerate(source._static_dims) if dim == 0), None)
    levels = source._persistent_ragged_offsets() or source._hierarchical_offsets
    counts = source._physical_shape[:, 0]
    if static_position is not None:
        width = values.shape[static_position + 1]
        batch_size = _batch_size(source) * width
        packed_rows = values.shape[0] * width
        retained_levels = levels
    else:
        width = 1
        packed_rows = values.shape[0]
        if source._varying_dims[0] == 0:
            batch_size = levels[1].numel() - 1 if len(levels) > 1 else packed_rows
            retained_levels = levels[1:]
        else:
            if _is_compiling() or _is_fake_tensor(source._physical_shape):
                _compile_unsupported("torch.flatten", "a nonleading ragged sample axis needs concrete extents")
            batch_size = int(counts.sum())
            retained_levels = ()

    batch = torch.repeat_interleave(
        torch.arange(_batch_size(source), device=counts.device), counts, output_size=batch_size
    )
    starts = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    sample = torch.arange(batch_size, device=counts.device) - starts[batch]
    if not source.batch_first:
        order = (sample * _batch_size(source) + batch).argsort()
        batch, sample = batch[order], sample[order]
    shape = source._physical_shape[:, 1:].index_select(0, batch)
    lengths = source._offsets[1:] - source._offsets[:-1]
    if static_position is None:
        lengths = lengths.div(counts.clamp_min(1), rounding_mode="floor")
    lengths = lengths[batch]
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    output_batch = torch.repeat_interleave(
        torch.arange(batch_size, device=values.device), lengths.to(values.device), output_size=packed_rows
    )
    local = torch.arange(packed_rows, device=values.device) - offsets.to(values.device)[output_batch]
    old_batch = batch.to(values.device)[output_batch]
    coordinates = {0: sample.to(values.device)[output_batch]}
    physical = source._physical_shape.to(values.device)[old_batch]
    for dim in reversed(source._varying_dims):
        if dim != 0:
            extent = physical[:, dim].clamp_min(1)
            coordinates[dim] = local.remainder(extent)
            local = local.div(extent, rounding_mode="floor")
    rows = torch.zeros_like(old_batch)
    for dim in source._varying_dims:
        rows = rows * physical[:, dim] + coordinates[dim]
    rows = rows + source._offsets.to(values.device)[old_batch]
    output = values[(rows, *(coordinates[0] if dim == 0 else slice(None) for dim in source._static_dims))]
    ragged = tuple(dim - 1 for dim in source._varying_dims if dim != 0)
    static = tuple(dim - 1 for dim in source._static_dims if dim != 0)
    if not ragged:
        return output.permute(0, *(1 + static.index(dim) for dim in range(shape.shape[1])))

    ragged_offsets: tuple[Tensor, ...] = (offsets,)
    if len(ragged) > 1:
        parent_sizes = tuple((level.numel() - 1) * width for level in retained_levels) or None
        ragged_offsets = _shape_ragged_offsets(shape, ragged, parent_sizes)
    result = type(source)._from_packed_raw(
        output,
        offsets,
        shape,
        permutation=(*ragged, *static),
        ragged_dims=ragged,
        ragged_offsets=ragged_offsets,
        batch_first=True,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=torch.Size((batch_size, *source._max_physical_dims()[1:])),
        validate=False,
        materialize_python_metadata=False,
    )
    return result._packed_like_unchecked(output, reuse_wrapper=True)


@NestedTensorAtenRegistry.implement(aten.flatten.using_ints, compile_safe=True)
def flatten(func, args, kwargs, *, raw_output=False, values=None):
    r"""Flatten logical axes while retaining only valid packed entries."""
    source = args[0]
    values = source.values() if values is None else values
    kw_start = kwargs.pop("start_dim", _MISSING)
    kw_end = kwargs.pop("end_dim", _MISSING)
    if len(args) > 1:
        if kw_start is not _MISSING:
            raise TypeError("flatten() got multiple values for argument 'start_dim'")
        start_dim = args[1]
    else:
        start_dim = 0 if kw_start is _MISSING else kw_start
    if len(args) > 2:
        if kw_end is not _MISSING:
            raise TypeError("flatten() got multiple values for argument 'end_dim'")
        end_dim = args[2]
    else:
        end_dim = -1 if kw_end is _MISSING else kw_end
    ndims = source.dim()
    start = _normalize_dim(start_dim, ndims)
    end = _normalize_dim(end_dim, ndims)
    if start < 0 or end < 0 or start >= ndims or end >= ndims:
        raise IndexError(f"start_dim and end_dim must be in range [0, {ndims}), got ({start_dim}, {end_dim})")
    if start > end:
        raise ValueError(f"start_dim must be <= end_dim, got ({start_dim}, {end_dim})")
    if start == end:
        return source
    batch_dim = _get_batch_dim(source)
    if start <= batch_dim <= end:
        from .nested_tensor import NestedTensor

        result = source
        if start == 1:
            # Keep the preceding sample axis outside the merge. Moving it behind
            # the merged axes lets the packed row transform retain its true size.
            dimensions = (1, *range(2, end + 1), 0, *range(end + 1, ndims))
            result = _permute_nested(aten.permute.default, (source, dimensions), {})
        merges = end - start
        for step in range(merges):
            if not isinstance(result, NestedTensor):
                result = func(result, 0, merges - step)
                break
            result = _flatten_batch_rows(result)
        if start == 1:
            if isinstance(result, NestedTensor):
                dimensions = (1, 0, *range(2, result.dim()))
                return _permute_nested(aten.permute.default, (result, dimensions), {})
            return result.transpose(0, 1)
        return result

    start_adj = _translate_dim(source, start)
    end_adj = _translate_dim(source, end)
    flattened_dims = tuple(range(start_adj, end_adj + 1))
    if len(flattened_dims) > 1 and all(dim in source._varying_dims for dim in flattened_dims):
        packed_positions = tuple(source._varying_dims.index(dim) for dim in flattened_dims)
        if packed_positions == tuple(range(packed_positions[0], packed_positions[0] + len(flattened_dims))):
            merged = torch.prod(source._physical_shape[:, start_adj : end_adj + 1], dim=1, keepdim=True)
            out_shape = torch.cat(
                (source._physical_shape[:, :start_adj], merged, source._physical_shape[:, end_adj + 1 :]), dim=1
            )
            collapsed_rank = end_adj - start_adj
            out_permutation = tuple(
                dim if dim < start_adj else start_adj if dim == start_adj else dim - collapsed_rank
                for dim in source._permutation
                if not start_adj < dim <= end_adj
            )
            out_element_shapes = None
            if source._element_shapes is not None:
                out_element_shapes = tuple(
                    shape[:start_adj] + (math.prod(shape[start_adj : end_adj + 1]),) + shape[end_adj + 1 :]
                    for shape in source._element_shapes
                )
            max_length_binding = None
            if out_element_shapes:
                physical_dims = tuple(
                    max(shape[dim] for shape in out_element_shapes) for dim in range(len(out_element_shapes[0]))
                )
                out_logical = source._logical_shape_from_physical_dims(physical_dims)
            elif _is_fake_tensor(source._physical_shape) or _is_compiling():
                if not _is_compiling() or not _batch_size(source) or len(flattened_dims) != len(source._varying_dims):
                    return per_element_fallback(func, (source, start_adj, end_adj), kwargs)
                from .nested_tensor import _layout_scalar

                maximum = _layout_scalar(merged.max())
                torch._check_is_size(maximum)
                max_length_binding = merged.new_zeros(()).expand(maximum)
                physical_dims = list(source._max_physical_dims())
                physical_dims[start_adj : end_adj + 1] = [maximum]
                out_logical = source._logical_shape_from_physical_dims(physical_dims)
            elif _batch_size(source):
                out_logical = type(source)._logical_shape_from_physical_shape(
                    out_shape, source._offsets, source.batch_first
                )
            else:
                physical_dims = list(source._max_physical_dims())
                physical_dims[start_adj : end_adj + 1] = [math.prod(physical_dims[start_adj : end_adj + 1])]
                out_logical = source._logical_shape_from_physical_dims(physical_dims)
            result = _packed_with_shape(
                source,
                values,
                out_shape,
                out_logical,
                permutation=out_permutation,
                packed_sizes=source._packed_sizes,
                element_shapes=out_element_shapes,
                raw_output=raw_output,
            )
            if max_length_binding is not None and "_compile_ragged_extents" not in vars(result):
                result._ragged_extents = result._new_ragged_extents()
            return result
    if any(dim not in source._static_dims for dim in flattened_dims):
        if source._ragged_dims_explicit:
            collapsed_rank = end_adj - start_adj
            mapped = (
                dim if dim < start_adj else start_adj if dim <= end_adj else dim - collapsed_rank
                for dim in source._ragged_dims
            )
            out_ragged_dims = tuple(dict.fromkeys(mapped))
            if not _batch_size(source):
                # The packed rows are empty, but the padded extents still
                # describe the merged axis and any remaining static axes.
                sizes = list(source._max_physical_dims())
                sizes[start_adj : end_adj + 1] = [math.prod(sizes[start_adj : end_adj + 1])]
                static = tuple(dim for dim in range(len(sizes)) if dim not in out_ragged_dims)
                return _packed_with_shape(
                    source,
                    values.reshape(0, *(sizes[dim] for dim in static)),
                    source._physical_shape[:, : len(sizes)],
                    source._logical_shape_from_physical_dims(sizes),
                    permutation=out_ragged_dims + static,
                    raw_output=raw_output,
                )
            return _apply_per_element_nested(
                source,
                lambda element: func(element, start_adj, end_adj, **kwargs),
                ragged_dims=out_ragged_dims,
            )
        return per_element_fallback(func, (source, start_adj, end_adj), kwargs)
    packed_positions = tuple(source._static_dims.index(dim) for dim in flattened_dims)
    first_packed_position = packed_positions[0]
    if packed_positions != tuple(range(first_packed_position, first_packed_position + len(flattened_dims))):
        return per_element_fallback(func, (source, start_adj, end_adj), kwargs)

    values_start = 1 + first_packed_position
    values_end = values_start + len(flattened_dims) - 1
    out_values = func(values, values_start, values_end, **kwargs)
    merged = torch.prod(source._physical_shape[:, start_adj : end_adj + 1], dim=1, keepdim=True)
    out_shape = torch.cat(
        (source._physical_shape[:, :start_adj], merged, source._physical_shape[:, end_adj + 1 :]),
        dim=1,
    )
    physical_dims = list(source._max_physical_dims())
    physical_dims[start_adj : end_adj + 1] = [math.prod(physical_dims[start_adj : end_adj + 1])]
    out_packed_sizes = None
    out_element_shapes = None
    if source._element_shapes is not None:
        out_element_shapes = tuple(
            shape[:start_adj] + (math.prod(shape[start_adj : end_adj + 1]),) + shape[end_adj + 1 :]
            for shape in source._element_shapes
        )
        out_packed_sizes = source._packed_sizes_like(out_element_shapes)
    collapsed_rank = end_adj - start_adj
    shifted_permutation: list[int] = []
    flattened_inserted = False
    for physical_dim in source._permutation:
        if physical_dim < start_adj:
            shifted_permutation.append(physical_dim)
        elif physical_dim <= end_adj:
            if not flattened_inserted:
                shifted_permutation.append(start_adj)
                flattened_inserted = True
        else:
            shifted_permutation.append(physical_dim - collapsed_rank)
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        source._logical_shape_from_physical_dims(physical_dims),
        permutation=tuple(shifted_permutation),
        packed_sizes=out_packed_sizes,
        element_shapes=out_element_shapes,
        preserve_ragged_offsets=True,
        raw_output=raw_output,
    )


def _packed_metadata_permute(
    source: NestedTensor,
    tensor_dims: tuple[int, ...],
    *,
    batch_first: bool | None = None,
    native_owner: bool = False,
    logical_strides: tuple[int, ...] | None = None,
) -> NestedTensor | None:
    r"""Relabel a logical per-element permutation when packed storage order is unchanged."""
    rank = int(source._physical_shape.size(1))
    if len(tensor_dims) != rank:
        return None
    out_shape = source._physical_shape[:, tensor_dims]
    out_element_shapes = None
    if source._element_shapes is not None:
        out_element_shapes = tuple(tuple(shape[dim] for dim in tensor_dims) for shape in source._element_shapes)

    old_to_new = {int(old_dim): new_dim for new_dim, old_dim in enumerate(tensor_dims)}
    new_packed_order = tuple(old_to_new[int(dim)] for dim in source._permutation)

    batch_first = source.batch_first if batch_first is None else batch_first
    out_logical = source._logical_shape_from_components(keep_dims=tensor_dims, batch_first=batch_first)
    if native_owner:
        values = source._packed_values
        declared = new_packed_order[: len(source._ragged_dims)] if source._ragged_dims_explicit else None
        state = (
            type(source),
            source._offsets,
            out_shape,
            new_packed_order,
            declared,
            torch.Size(out_logical),
            batch_first,
            source.padding_value,
            source.mask_value,
            source._persistent_ragged_offsets(),
            source._packed_sizes,
            out_element_shapes,
            vars(source).get("_compile_ragged_extents"),
            source._exact_ragged_maxima,
            logical_strides,
        )
        with torch.inference_mode(source.is_inference()):
            result = type(source)._layout_from_state(state, values.detach(), logical_offset=source.storage_offset())
        result._packed_values = values
        source._share_offset_caches(result)
        result._inherit_tensor_backed_dynamic_dims(source)
        return source._inherit_tangent_metadata(result)
    return _packed_with_shape(
        source,
        source.values(),
        out_shape,
        out_logical,
        permutation=new_packed_order,
        packed_sizes=source._packed_sizes,
        element_shapes=out_element_shapes,
        preserve_ragged_offsets=True,
        batch_first=batch_first,
    )


def _native_view_result(
    source: NestedTensor, result: NestedTensor, *, values=None, logical_strides=None, logical_offset=None
) -> NestedTensor:
    r"""Give ATen fresh outer metadata with its input's version-counter kind."""
    values = result._packed_values if values is None else values
    if logical_offset is None:
        with torch._C.DisableTorchFunctionSubclass():
            logical_offset = torch.Tensor.storage_offset(source) * source.dtype.itemsize // values.dtype.itemsize
    with torch.inference_mode(source.is_inference()):
        strides = result.stride() if logical_strides is None else tuple(logical_strides)
        state = (*result._layout_state()[:-1], strides)
        view = type(result)._layout_from_state(state, values.detach(), logical_offset=logical_offset)
    view._packed_values = values
    return result._inherit_tangent_metadata(view)


def _inherited_view_ops(source):
    if vars(source).get("_unflattened_autograd", False) and (_is_compiling() or _is_fake_tensor(source._packed_values)):
        return ()
    return vars(source).get("_view_ops", ())


def _prepare_native_alias_result(
    func, args, kwargs, result, *, view_ops=(), logical_strides=None, logical_offset=None, native_ready=False
):
    r"""Record exact layouts once; serialize only at the formal tensor boundary."""
    from torch._subclasses.functional_tensor import FunctionalTensor
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    from .nested_tensor import (
        _ensure_view_serialized,
        _set_view_records,
        _ViewLayout,
    )

    source = args[0]
    if not native_ready:
        result = _native_view_result(source, result, logical_strides=logical_strides, logical_offset=logical_offset)
    result._gathered_subset = source._gathered_subset
    inherited = _inherited_view_ops(source) if view_ops is not None else ()
    if not view_ops and view_ops is not None:
        # Identity aliases used by tensor conversion preserve the existing ABI.
        # They must not introduce children on a source that has no view record.
        source_ops = vars(source).get("_view_ops", ())
        source_geometry = vars(source).get("_view_current_geometry")
        if source_ops or source_geometry is not None or source._view_bindings():
            encoded = _ensure_view_serialized(source)
            bindings = source._view_bindings()
            geometry = vars(source).get("_view_output_geometry")
            offset = vars(source).get("_view_offset_binding")
            result._view_ops = inherited
            result._view_current_geometry = source_geometry
            result._set_view_bindings(bindings)
            result._view_output_geometry = geometry
            result._view_offset_binding = offset
            result._view_encoding = inherited, source_geometry, encoded if inherited else ()
        else:
            _set_view_records(result, ())
        return result

    def layout(value, packed_layout=None):
        data = value._packed_values
        with torch._C.DisableTorchFunctionSubclass():
            sizes, strides = torch.Tensor.size(value), torch.Tensor.stride(value)
            offset = torch.Tensor.storage_offset(value)
        packed_sizes, packed_strides, packed_offset = (
            (tuple(data.shape), data.stride(), data.storage_offset()) if packed_layout is None else packed_layout
        )
        return _ViewLayout(
            (
                value.batch_first,
                value._permutation,
                value._ragged_dims if value._ragged_dims_explicit else None,
                value._offsets,
                value._physical_shape,
                value._persistent_ragged_offsets(),
                vars(value).get("_compile_ragged_extents"),
                len(sizes),
                data.dim(),
                (*sizes, *strides, *packed_sizes, *packed_strides, offset, packed_offset),
            )
        )

    with torch._C.DisableTorchFunctionSubclass():
        current_geometry = (
            tuple(torch.Tensor.size(result)),
            tuple(torch.Tensor.stride(result)),
            torch.Tensor.storage_offset(result),
        )
    if view_ops is None:
        _set_view_records(result, (), current_geometry)
    else:
        original = inherited[-1][3] if inherited else layout(source)
        original.check()
        packed_layout = None
        if result._packed_values is source._packed_values:
            # A logical relabel leaves the current packed mapping unchanged.
            # Its functional child's history may begin before a copying
            # reshape, so it is not a recipe rooted at this wrapper's layout.
            geometry = original[-1]
            rank, packed_rank = original[-3:-1]
            packed_layout = (
                geometry[2 * rank : 2 * rank + packed_rank],
                geometry[2 * rank + packed_rank : 2 * rank + 2 * packed_rank],
                geometry[-1],
            )
        elif isinstance(result._packed_values, FunctionalTensor):
            from torch._C import _functionalization

            root = original
            root.check()
            geometry = root[-1]
            rank, packed_rank = root[-3:-1]
            packed_sizes = geometry[2 * rank : 2 * rank + packed_rank]
            packed_strides = geometry[2 * rank + packed_rank : 2 * rank + 2 * packed_rank]
            # Functionalization may materialize payload views. Their physical
            # offsets are not the semantic alias mapping saved by native views.
            # Native Meta tensors carry virtual aliases, not graph payloads.
            # Keep symbolic tracing modes present while bypassing tensor dispatch.
            with torch._C._DisableTorchDispatch():
                meta = torch.empty_strided(
                    packed_sizes, packed_strides, device="meta", dtype=source._packed_values.dtype
                )
                meta = meta.as_strided(packed_sizes, packed_strides, geometry[-1])
                sequence = _functionalization.get_view_meta_sequence(result._packed_values.elem)
                if isinstance(source._packed_values, FunctionalTensor):
                    source_sequence = _functionalization.get_view_meta_sequence(source._packed_values.elem)
                    torch._check(len(sequence) >= len(source_sequence))
                    sequence = sequence[len(source_sequence) :]
                meta = _functionalization.apply_view_meta_sequence(meta, sequence)
                packed_layout = tuple(meta.shape), meta.stride(), meta.storage_offset()
        target = layout(result, packed_layout)
        name = view_ops[0][0]
        if name == "view":
            parameters = target[-1][: target[-3]]
        elif name == "squeeze":
            parameters = tuple(op_args[0] for _, op_args in view_ops)
        elif name in ("permute", "unsqueeze", "diagonal"):
            parameters = view_ops[0][1]
        elif name in ("select", "slice"):
            old = view_ops[0][1]
            count = 1 if name == "select" else 3
            parameters = old[0], *old[-1][1][-count:]
        else:
            raise RuntimeError(f"Unsupported exact native view: {name}")
        _set_view_records(result, (*inherited, (name, parameters, original, target)))

    # AOT cotangents are transient layouts. Preserve the view records, but
    # defer binding their virtual strides unless the wrapper is flattened.
    # Other symbolic producers expose formal children before leaving the node.
    if not getattr(source, "_is_aot_tangent", False) and (
        type(result._packed_values) is not Tensor
        or _get_current_dispatch_mode() is not None
        or torch._C._are_functorch_transforms_active()
        or any(
            isinstance(value, torch.SymInt)
            for value in (*current_geometry[0], *current_geometry[1], current_geometry[2])
        )
    ):
        _ensure_view_serialized(result)
    return result


def _native_alias_result(func, args, kwargs, result, **metadata):
    from torch.utils._python_dispatch import return_and_correct_aliasing

    result = _prepare_native_alias_result(func, args, kwargs, result, **metadata)
    return return_and_correct_aliasing(func, args, kwargs, result)


def _uses_packed_view_autograd(source: NestedTensor) -> bool:
    r"""Keep an actual transformed packed owner on its existing derivative graph."""
    if _is_compiling():
        return False
    values = source._packed_values
    if torch._C._functorch.is_functorch_wrapped_tensor(values):
        return True
    if "_transform_leaf" not in vars(source) and not getattr(type(source), "_is_transform_proxy", False):
        return False
    values = source.values()
    return torch._C._functorch.is_functorch_wrapped_tensor(values) or (
        getattr(type(source), "_is_transform_proxy", False)
        and type(values) is Tensor
        and _get_current_dispatch_mode() is None
    )


def _dtype_view_compile_safe(args, kwargs):
    source = args[0] if args else kwargs.get("self", kwargs.get("input"))
    dtype = args[1] if len(args) > 1 else kwargs.get("dtype")
    return not isinstance(dtype, torch.dtype) or (
        source.dtype.itemsize == dtype.itemsize and source.dtype.is_complex == dtype.is_complex
    )


@NestedTensorAtenRegistry.implement(aten.view.dtype, compile_safe=True, compile_guard=_dtype_view_compile_safe)
def view_dtype(func, args, kwargs):
    r"""Retain native wrapper and payload aliases when reinterpreting packed bytes."""
    from .torch_functions import _view_dtype

    source = args[0] if args else kwargs["self"]
    dtype = args[1] if len(args) > 1 else kwargs["dtype"]
    # Dispatch excludes ADInplaceOrView here. The native dense dtype view needs
    # that key to share its payload's version counter with the source.
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        result = _native_view_result(source, _view_dtype(source, dtype))
    return _native_alias_result(func, (source, dtype), {}, result, view_ops=None, native_ready=True)


@NestedTensorFuncRegistry.implement(aten.flatten.using_ints, compile_safe=True)
def public_flatten_native(self, start_dim=0, end_dim=-1):
    r"""Preserve the logical sample axis before native flatten lowers to view."""
    return _shape_view(self, "flatten", (start_dim, end_dim))


@NestedTensorAtenRegistry.implement(aten.permute.default, compile_safe=True)
def permute(func, args, kwargs):
    r"""Permute logical axes through the native view and packed alias owners."""
    source = args[0]
    dims = args[1] if len(args) > 1 else kwargs["dims"]
    normalized = tuple(_normalize_dim(dim, source.dim()) for dim in dims)
    strides = source.stride()
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        result = _permute_nested(
            func,
            args,
            dict(kwargs),
            native_owner=True,
            logical_strides=tuple(strides[dim] for dim in normalized),
        )
    return _native_alias_result(
        func,
        args,
        kwargs,
        result,
        view_ops=(("permute", normalized),),
        logical_strides=tuple(strides[dim] for dim in normalized),
        native_ready=True,
    )


def _permute_nested(func, args, kwargs, *, native_owner=False, logical_strides=None):
    r"""Permute logical dims while retaining the batch at position zero or one."""
    source = args[0]
    kw_dims = kwargs.pop("dims", _MISSING)
    if len(args) > 1:
        if kw_dims is not _MISSING:
            raise TypeError("permute() got multiple values for argument 'dims'")
        dims = args[1]
    else:
        if kw_dims is _MISSING:
            raise ValueError("NestedTensor: permute missing dims")
        dims = kw_dims
    dim_count = source.dim()
    if len(dims) != dim_count:
        raise ValueError(f"Expected {dim_count} dimensions, got {len(dims)}")

    normalized_dims = tuple(_normalize_dim(d, dim_count) for d in dims)
    if set(normalized_dims) != set(range(dim_count)):
        raise ValueError(f"Invalid permutation dims {dims} for shape with {dim_count} dims")

    batch_dim = _get_batch_dim(source)
    output_batch_dim = normalized_dims.index(batch_dim)
    if output_batch_dim > 1:
        raise ValueError("NestedTensor's logical batch dimension must stay at position zero or one.")

    tensor_dims = tuple(_translate_dim(source, d) for d in normalized_dims if d != batch_dim)
    result = _packed_metadata_permute(
        source,
        tensor_dims,
        batch_first=output_batch_dim == 0,
        native_owner=native_owner,
        logical_strides=logical_strides,
    )
    assert result is not None
    return result


def _squeeze_requested_dims(source: NestedTensor, dim) -> tuple[int, ...]:
    r"""Normalize squeeze axes while retaining the logical sample axis."""
    batch_dim = _get_batch_dim(source)
    if dim is None:
        return tuple(axis for axis in range(source.dim()) if axis != batch_dim)
    dims = (dim,) if isinstance(dim, (int, torch.SymInt)) else tuple(dim)
    normalized = []
    for axis in dims:
        if axis < -source.dim() or axis >= source.dim():
            raise IndexError("Dimension out of range")
        axis = _normalize_dim(axis, source.dim())
        if axis == batch_dim:
            raise ValueError("Cannot squeeze the batch dimension for NestedTensor.")
        if axis in normalized:
            raise RuntimeError(f"dim {axis} appears multiple times in the list of dims")
        normalized.append(axis)
    return tuple(sorted(normalized))


def _squeeze_dim_compile_safe(args, kwargs):
    r"""Compile static projections and ragged axes already known to be nonunit."""
    source = args[0] if args else kwargs.get("self", kwargs.get("input"))
    if source is None:
        return False
    dim = args[1] if len(args) > 1 else kwargs.get("dim")
    return all(
        _physical_to_values_dim(source, _translate_dim(source, axis)) is not None or source._logical_shape[axis] != 1
        for axis in _squeeze_requested_dims(source, dim)
    )


@NestedTensorAtenRegistry.implement(aten.squeeze.default, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
def squeeze_default(func, args, kwargs):
    r"""Squeeze logical singletons without removing the packed row axis."""
    return _native_squeeze(func, args[0], None)


@NestedTensorAtenRegistry.implement(aten.squeeze.dim, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
@NestedTensorAtenRegistry.implement(aten.squeeze.dims, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
def squeeze_dim(func, args, kwargs):
    r"""Return fresh native-view metadata after a logical singleton projection."""
    dim = args[1] if len(args) > 1 else kwargs["dim"]
    return _native_squeeze(func, args[0], dim)


def _squeezed_dims(source: NestedTensor, dim) -> tuple[int, ...]:
    removed = []
    for axis in _squeeze_requested_dims(source, dim):
        physical_dim = _translate_dim(source, axis)
        values_dim = _physical_to_values_dim(source, physical_dim)
        if values_dim is not None:
            singleton = source._packed_values.shape[values_dim] == 1
        elif source._logical_shape[axis] != 1:
            singleton = False
        else:
            if _is_compiling() or _is_fake_tensor(source._physical_shape):
                _compile_unsupported("aten.squeeze", "ragged singleton analysis requires concrete extents")
            singleton = bool(source._physical_shape[:, physical_dim].eq(1).all())
        if singleton:
            removed.append(axis)
    return tuple(removed)


def _native_squeeze(func, source: NestedTensor, dim) -> NestedTensor:
    removed = _squeezed_dims(source, dim)
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        result = _squeeze_nested(source, removed)
    args = (source,) if dim is None else (source, dim)
    strides = tuple(stride for axis, stride in enumerate(source.stride()) if axis not in removed)
    return _native_alias_result(
        func,
        args,
        {},
        result,
        view_ops=tuple(("squeeze", (axis, ("metadata", (source.stride()[axis],)))) for axis in reversed(removed)),
        logical_strides=strides,
    )


def _squeeze_nested(source: NestedTensor, dim=None, *, values=None, raw_output=False) -> NestedTensor:
    r"""Remove shared singleton element axes while retaining each sample's domain."""
    result = source
    for logical_dim in reversed(_squeezed_dims(source, dim)):
        dim_adj = _translate_dim(result, logical_dim)
        values_dim = _physical_to_values_dim(result, dim_adj)
        current = result.values() if values is None else values
        output = current if values_dim is None else current.squeeze(values_dim)
        result = _packed_without_dim(result, dim_adj, output, raw_output=raw_output)
        if values is not None:
            values = output
    return result


@NestedTensorFuncRegistry.implement(aten.squeeze.default, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
@NestedTensorFuncRegistry.implement(aten.squeeze.dim, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
@NestedTensorFuncRegistry.implement(aten.squeeze.dims, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
def public_squeeze_native(self, dim=None):
    r"""Let the derivative owner implement every public native squeeze overload."""
    if _uses_packed_view_autograd(self):
        return _squeeze_nested(self, dim)
    if dim is None:
        dim = _squeeze_requested_dims(self, None)
    operation = aten.squeeze.dim if isinstance(dim, (int, torch.SymInt)) else aten.squeeze.dims
    with torch._C.DisableTorchFunctionSubclass():
        return operation(self, dim)


def narrow_nested(source: NestedTensor, dim: int, start, length: int, *, raw_output=False) -> NestedTensor:
    r"""
    Keep ``length`` positions of ``dim``, counting from ``start``.

    ``dim`` numbers the *logical* shape, whose batch dim has no per-element counterpart and
    whose remaining dims are the per-element ones. Handing that number to a dense kernel over
    ``_values`` reads whichever axis happens to sit there, which is a different dimension for
    every layout that is not the canonical leading-ragged one.

    Args:
        source: The NestedTensor to narrow.
        dim: The logical dimension to narrow.
        start: First position to keep. Negative counts from the end of ``dim``.
        length: How many positions to keep.

    Returns:
        NestedTensor: The narrowed result.
    """
    from .nested_tensor import NestedTensor

    if isinstance(start, Tensor):
        if start.numel() != 1:
            raise RuntimeError("narrow(): start must be a scalar")
        start = int(start.item())
    start = int(start)
    length = int(length)
    if length < 0:
        raise RuntimeError(f"narrow(): length must be non-negative, but got {length}")
    dim = _normalize_dim(dim, source.dim())
    if dim < 0 or dim >= source.dim():
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-source.dim()}, {source.dim() - 1}], but got {dim})"
        )
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        batch_size = _batch_size(source)
        if start < 0:
            start += batch_size
        if start < 0 or start + length > batch_size:
            raise RuntimeError(f"start ({start}) + length ({length}) exceeds dimension size ({batch_size}).")
        return _packed_batch_slice(source, start, length, "torch.narrow", raw_output=raw_output)

    dim_adj = _translate_dim(source, dim)
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        extent = int(source.values().shape[values_dim])
        resolved = start + extent if start < 0 else start
        if resolved < 0 or resolved + length > extent:
            raise RuntimeError(f"start ({start}) + length ({length}) exceeds dimension size ({extent}).")
        return _packed_static_slice(source, dim_adj, resolved, length)

    if _packed_sole_ragged_dim(source, dim_adj):
        if source._packed_sizes is None and _is_fake_tensor(source._offsets):
            if start < 0:
                _compile_unsupported("torch.narrow", "a negative start needs each sample's own extent")
            return _packed_uniform_ragged_slice(source, dim_adj, start, length, raw_output=raw_output)
        extents = _resolved_packed_sizes(source, "torch.narrow")
        starts = []
        for position, extent in enumerate(extents):
            resolved = start + extent if start < 0 else start
            if resolved < 0 or resolved + length > extent:
                raise RuntimeError(
                    f"start ({start}) + length ({length}) exceeds dimension size ({extent}) "
                    f"for NestedTensor element {position}."
                )
            starts.append(resolved)
        return _packed_ragged_slice(source, dim_adj, starts, [length] * len(starts), raw_output=raw_output)

    if source._ragged_rank > 1 and dim_adj in source._varying_dims:
        rank = int(source._physical_shape.size(1))
        if source._element_shapes is None or all(len(shape) == rank for shape in source._element_shapes):
            return _packed_multi_ragged_slice(source, dim_adj, start, length)

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "aten_functions.narrow_nested")
    if _is_compiling():
        _compile_unsupported("torch.narrow", "an outer ragged dim has no packed span")
    return NestedTensor(
        [element.narrow(dim_adj, start, length) for element in source._storage],
        **source._meta(),
    )


def _static_subset_compile_safe(args, kwargs):
    source = args[0] if args else kwargs.get("input", kwargs.get("self"))
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    if source is None or not isinstance(dim, (int, torch.SymInt)) or not -source.dim() <= dim < source.dim():
        return False
    dim = _normalize_dim(dim, source.dim())
    return dim != _get_batch_dim(source) and _physical_to_values_dim(source, _translate_dim(source, dim)) is not None


def _select_compile_safe(args, kwargs):
    source = args[0] if args else kwargs.get("input", kwargs.get("self"))
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    return source is not None and isinstance(dim, (int, torch.SymInt)) and -source.dim() <= dim < source.dim()


def _subset_view_op(name, source, old_values, values, dim, physical_dim, parameters):
    metadata = (
        *source.shape,
        *source.stride(),
        *old_values.shape,
        *old_values.stride(),
        source.storage_offset(),
        values.storage_offset() - old_values.storage_offset(),
        *parameters,
    )
    return name, (dim, physical_dim, old_values.dim(), source.batch_first, source._permutation, ("metadata", metadata))


def _static_slice_result(source, physical_dim, values):
    values_dim = _physical_to_values_dim(source, physical_dim)
    replacement = {physical_dim: values.shape[values_dim]}
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims=replacement)
    return _packed_with_shape(
        source,
        values,
        shape,
        source._logical_shape_from_components(replace_dims=replacement),
        permutation=source._permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _static_slice_bound(bound, extent, default):
    if bound is None:
        return default
    position = (
        torch.sym_ite(bound < 0, bound + extent, bound)
        if isinstance(bound, torch.SymInt)
        else bound + extent if bound < 0 else bound
    )
    return torch.sym_min(torch.sym_max(position, 0), extent)


def _slice_compile_safe(args, kwargs):
    if _static_subset_compile_safe(args, kwargs):
        return True
    if not _select_compile_safe(args, kwargs):
        return False
    source = args[0] if args else kwargs.get("self", kwargs.get("input"))
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    bounds = tuple(
        args[index] if len(args) > index else kwargs.get(name)
        for index, name in enumerate(("start", "end", "step"), start=2)
    )
    return _normalize_dim(dim, source.dim()) != _get_batch_dim(source) and all(
        value is None or isinstance(value, (int, torch.SymInt)) for value in bounds
    )


@NestedTensorAtenRegistry.implement(aten.narrow.default)
@NestedTensorAtenRegistry.implement(aten.narrow_copy.default)
def narrow(func, args, kwargs):
    r"""Keep narrow's view and narrow_copy's independent payload contracts."""
    source = args[0]
    dim = args[1] if len(args) > 1 else kwargs["dim"]
    start = args[2] if len(args) > 2 else kwargs["start"]
    length = args[3] if len(args) > 3 else kwargs["length"]
    if func is aten.narrow_copy.default and _static_subset_compile_safe((source, dim), {}):
        physical_dim = _translate_dim(source, _normalize_dim(dim, source.dim()))
        values_dim = _physical_to_values_dim(source, physical_dim)
        return _static_slice_result(source, physical_dim, func(source.values(), values_dim, start, length))
    result = narrow_nested(source, dim, start, length, raw_output=True)
    if func is aten.narrow_copy.default and _normalize_dim(dim, source.dim()) == _get_batch_dim(source):
        return result._packed_like_unchecked(result.values().clone())
    return result


def _select_nested(source: NestedTensor, dim: int, index: int):
    r"""Select a logical axis using packed values and each sample's own extent."""
    if dim < -source.dim() or dim >= source.dim():
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dim, source.dim())
    if dim == _get_batch_dim(source):
        return source._packed_sample(index)

    dim_adj = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is not None:
        return _packed_without_dim(source, dim_adj, source.values().select(values_dim, index))
    result = _packed_ragged_select(source, dim_adj, index)
    result._gathered_subset = True
    return result


def _packed_ragged_select(source: NestedTensor, dim_adj: int, index: int) -> NestedTensor:
    r"""Gather the selected coordinate in each sample and remove its ragged axis."""
    shape = source._physical_shape
    extents, indices = source._ragged_positions(dim_adj, index)
    counts = _packed_ragged_group_counts(source, dim_adj)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(source._offsets.dtype)
    values = source.values()
    device = values.device
    if source._ragged_rank == 1:
        rows = source._offsets[:-1] + indices
    else:
        ragged_dims = source._varying_dims
        suffix_dims = ragged_dims[ragged_dims.index(dim_adj) + 1 :]
        strides = shape[:, list(suffix_dims)].prod(1)
        total = _ragged_reduction_size_binding(counts).shape[0]
        batch = torch.repeat_interleave(
            torch.arange(_batch_size(source), device=device), counts.to(device), output_size=total
        )
        local = torch.arange(total, device=device) - offsets.to(device)[batch]
        stride = strides.to(device)[batch]
        row = local.div(stride, rounding_mode="floor") * extents.to(device)[batch] + indices.to(device)[batch]
        rows = source._offsets.to(device)[batch] + row * stride + local.remainder(stride)
    result = _packed_without_dim(source, dim_adj, values.index_select(0, rows.to(device)), offsets=offsets)
    if _batch_size(source) and result._ragged_rank and not source._exact_ragged_maxima:
        # A newly computed maximum needs a formal child across the graph boundary.
        if getattr(result, "_compile_ragged_extents", None) is None:
            result._ragged_extents = result._new_ragged_extents()
        result._exact_ragged_maxima = True
    return result


def _batch_dim_compile_safe(args, kwargs):
    r"""Admit packed sample extraction without enabling ragged-axis selection."""
    source = args[0] if args else kwargs.get("input", kwargs.get("self"))
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    return (
        source is not None
        and isinstance(dim, int)
        and -source.dim() <= dim < source.dim()
        and _normalize_dim(dim, source.dim()) == _get_batch_dim(source)
    )


@NestedTensorAtenRegistry.implement(aten.select.int, compile_safe=True, compile_guard=_select_compile_safe)
def select(func, args, kwargs):
    from .nested_tensor import NestedTensor

    source = args[0]
    dim = args[1] if len(args) > 1 else kwargs["dim"]
    index = args[2] if len(args) > 2 else kwargs["index"]
    if _static_subset_compile_safe((source, dim), {}):
        dim = _normalize_dim(dim, source.dim())
        physical_dim = _translate_dim(source, dim)
        values_dim = _physical_to_values_dim(source, physical_dim)
        old_values = source.values()
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            values = func(old_values, values_dim, index)
            result = _packed_without_dim(source, physical_dim, values)
        extent = old_values.shape[values_dim]
        normalized = (
            torch.sym_ite(index < 0, index + extent, index)
            if isinstance(index, torch.SymInt)
            else index + extent if index < 0 else index
        )
        strides = source.stride()
        operation = _subset_view_op("select", source, old_values, values, dim, physical_dim, (normalized,))
        return _native_alias_result(
            func,
            args,
            kwargs,
            result,
            view_ops=(operation,),
            logical_strides=tuple(stride for axis, stride in enumerate(strides) if axis != dim),
            logical_offset=source.storage_offset() + normalized * strides[dim],
        )
    result = _select_nested(source, dim, index)
    return result if not isinstance(result, NestedTensor) else _native_view_result(source, result)


@NestedTensorFuncRegistry.implement(torch.select, compile_safe=True, compile_guard=_select_compile_safe)
@NestedTensorFuncRegistry.implement(torch.Tensor.select, compile_safe=True, compile_guard=_select_compile_safe)
def public_select(input: NestedTensor, dim: int, index: int):
    if _static_subset_compile_safe((input, dim), {}) and not _uses_packed_view_autograd(input):
        with torch._C.DisableTorchFunctionSubclass():
            return aten.select.int(input, dim, index)
    return _select_nested(input, dim, index)


@NestedTensorFuncRegistry.implement(aten.select.int, compile_safe=True, compile_guard=_select_compile_safe)
def public_select_native(self, dim: int, index: int):
    return public_select(self, dim, index)


@NestedTensorAtenRegistry.implement(aten.slice.Tensor, compile_safe=True, compile_guard=_slice_compile_safe)
def slice_tensor(func, args, kwargs):
    source = args[0]
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    start = args[2] if len(args) > 2 else kwargs.get("start")
    stop = args[3] if len(args) > 3 else kwargs.get("end")
    step = args[4] if len(args) > 4 else kwargs.get("step", 1)
    if dim < -source.dim() or dim >= source.dim():
        raise IndexError("Dimension out of range")
    if step <= 0:
        raise RuntimeError("slice step must be positive")
    dim = _normalize_dim(dim, source.dim())
    if _static_subset_compile_safe((source, dim), {}):
        physical_dim = _translate_dim(source, dim)
        values_dim = _physical_to_values_dim(source, physical_dim)
        old_values = source.values()
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            values = func(old_values, values_dim, start, stop, step)
            result = _static_slice_result(source, physical_dim, values)
        extent = old_values.shape[values_dim]
        begin = _static_slice_bound(start, extent, 0)
        end = _static_slice_bound(stop, extent, extent)
        operation = _subset_view_op("slice", source, old_values, values, dim, physical_dim, (begin, end, step))
        strides = list(source.stride())
        offset = source.storage_offset() + begin * strides[dim]
        strides[dim] *= step
        return _native_alias_result(
            func, args, kwargs, result, view_ops=(operation,), logical_strides=tuple(strides), logical_offset=offset
        )
    if dim == _get_batch_dim(source):
        begin, end, stride = slice(start, stop, step).indices(_batch_size(source))
        if stride == 1:
            return _packed_batch_slice(source, begin, builtins.max(end - begin, 0), "aten.slice", raw_output=True)
        return source._batch_index(list(range(begin, end, stride)))
    dim_adj = _translate_dim(source, dim)
    if _is_compiling() or _is_fake_tensor(source._physical_shape):
        return _packed_symbolic_ragged_slice(source, {dim_adj: slice(start, stop, step)})
    if _has_single_packed_ragged_dim(source, dim_adj) and step == 1:
        from .nested_tensor import _transform_metadata

        extents = _transform_metadata(source._physical_shape[:, dim_adj]).tolist()
        spans = [slice(start, stop, step).indices(extent) for extent in extents]
        return _packed_ragged_slice(
            source,
            dim_adj,
            [begin for begin, _, _ in spans],
            [builtins.max(end - begin, 0) for begin, end, _ in spans],
            raw_output=True,
        )
    if source._ragged_rank > 1 and dim_adj in source._varying_dims:
        return _packed_multi_ragged_slice(source, dim_adj, slice(start, stop, step))
    return _apply_per_element_nested(source, lambda value: func(value, dim_adj, start, stop, step))


@NestedTensorFuncRegistry.implement(aten.slice.Tensor, compile_safe=True, compile_guard=_slice_compile_safe)
def public_slice_tensor(self, dim=0, start=None, end=None, step=1):
    if _static_subset_compile_safe((self, dim), {}):
        if _uses_packed_view_autograd(self):
            physical_dim = _translate_dim(self, _normalize_dim(dim, self.dim()))
            values_dim = _physical_to_values_dim(self, physical_dim)
            return _static_slice_result(
                self, physical_dim, aten.slice.Tensor(self.values(), values_dim, start, end, step)
            )
        with torch._C.DisableTorchFunctionSubclass():
            return aten.slice.Tensor(self, dim, start, end, step)
    result = slice_tensor(aten.slice.Tensor, (self, dim, start, end, step), {})
    result = result._packed_like_unchecked(result._packed_values, reuse_wrapper=True)
    if _normalize_dim(dim, self.dim()) != _get_batch_dim(self):
        result._gathered_subset = True
    return result


@NestedTensorAtenRegistry.implement(aten.slice_backward.default, compile_safe=True)
def slice_backward(func, args, kwargs):
    r"""Restore a static slice tangent without treating logical sizes as sample sizes."""
    source = args[0]
    input_sizes = args[1] if len(args) > 1 else kwargs["input_sizes"]
    dim = args[2] if len(args) > 2 else kwargs["dim"]
    start = args[3] if len(args) > 3 else kwargs["start"]
    end = args[4] if len(args) > 4 else kwargs["end"]
    step = args[5] if len(args) > 5 else kwargs["step"]
    if dim < -len(input_sizes) or dim >= len(input_sizes):
        raise IndexError("Dimension out of range")
    if step <= 0:
        raise RuntimeError("slice step must be positive")
    dim = _normalize_dim(dim, len(input_sizes))
    logical_shape = tuple(source.shape)
    if len(logical_shape) != len(input_sizes) or any(
        extent != input_sizes[axis] for axis, extent in enumerate(logical_shape) if axis != dim
    ):
        raise NotImplementedError("NestedTensor native slice backward needs matching non-sliced logical dimensions")
    if logical_shape == tuple(input_sizes) and slice(start, end, step).indices(input_sizes[dim]) == (
        0,
        input_sizes[dim],
        1,
    ):
        return source
    if dim == _get_batch_dim(source):
        raise NotImplementedError("NestedTensor native slice backward needs the original batch layout")
    physical_dim = _translate_dim(source, dim)
    values_dim = _physical_to_values_dim(source, physical_dim)
    if values_dim is None:
        raise NotImplementedError("NestedTensor native slice backward needs the original ragged layout")
    packed_shape = list(source.values().shape)
    packed_shape[values_dim] = input_sizes[dim]
    values = func(source.values(), packed_shape, values_dim, start, end, step)
    replacements = {physical_dim: input_sizes[dim]}
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(replace_dims=replacements)
    return _packed_with_shape(
        source,
        values,
        shape,
        input_sizes,
        permutation=source._permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


@NestedTensorAtenRegistry.implement(aten.select_backward.default, compile_safe=True)
def select_backward(func, args, kwargs):
    r"""Insert a consumed static axis into the packed tangent's original logical position."""
    source = args[0]
    input_sizes = args[1] if len(args) > 1 else kwargs["input_sizes"]
    dim = args[2] if len(args) > 2 else kwargs["dim"]
    index = args[3] if len(args) > 3 else kwargs["index"]
    if dim < -len(input_sizes) or dim >= len(input_sizes):
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dim, len(input_sizes))
    batch_dim = _get_batch_dim(source)
    old_batch_dim = batch_dim + (dim <= batch_dim)
    if old_batch_dim > 1:
        raise NotImplementedError("NestedTensor native select backward needs the original batch layout")
    physical_dim = dim - (dim > old_batch_dim)
    size = input_sizes[dim]
    # Any static-axis order describes the same tangent. Append this packed
    # axis and let the receiving packed bridge align the physical axis order.
    values = func(source.values(), (*source.values().shape, size), source.values().dim(), index)
    shape = torch.cat(
        (
            source._physical_shape[:, :physical_dim],
            source._physical_shape.new_full((_batch_size(source), 1), size),
            source._physical_shape[:, physical_dim:],
        ),
        dim=1,
    )
    element_shapes = source._element_shapes
    if element_shapes is not None:
        element_shapes = tuple((*row[:physical_dim], size, *row[physical_dim:]) for row in element_shapes)
    permutation = (*(axis + (axis >= physical_dim) for axis in source._permutation), physical_dim)
    return _packed_with_shape(
        source,
        values,
        shape,
        input_sizes,
        permutation=permutation,
        packed_sizes=source._packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
        batch_first=old_batch_dim == 0,
    )


@NestedTensorAtenRegistry.implement(aten.cat.default, compile_safe=True)
def cat(func, args, kwargs):
    r"""Share public concatenation's logical dense and ragged alignment."""
    from .torch_functions import cat as concatenate

    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    return concatenate(args[0], dim=dim)


@NestedTensorAtenRegistry.implement(aten.stack.default, compile_safe=True)
def stack(func, args, kwargs):
    r"""Stack rectangular logical batches without replaying dense batch axes per element."""
    from .nested_tensor import NestedTensor
    from .torch_functions import stack as stack_nested

    tensors = args[0]
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    nested = [tensor for tensor in tensors if isinstance(tensor, NestedTensor)]
    if all(not tensor._ragged_dims for tensor in nested):
        # Native composite backwards mix complete dense batches and wrappers
        # with no remaining ragged axes. Restore their exact logical axis order
        # before stacking; these rectangular views require no padding.
        values = []
        for tensor in tensors:
            if isinstance(tensor, NestedTensor):
                order = (0, *(1 + tensor._static_dims.index(dim) for dim in range(tensor._physical_shape.size(1))))
                value = tensor.values().permute(order)
                if _get_batch_dim(tensor) == 1:
                    value = value.movedim(0, 1)
                values.append(value)
            else:
                values.append(tensor)
        return func(values, dim)
    return stack_nested(tensors, dim=dim)


@NestedTensorAtenRegistry.implement(aten.transpose.int, compile_safe=True)
def transpose(func, args, kwargs):
    r"""Share native transpose ownership and logical permutation replay."""
    source = args[0]
    rank = source.dim()
    dim0 = _normalize_dim(args[1], rank)
    dim1 = _normalize_dim(args[2], rank)
    if not 0 <= dim0 < rank or not 0 <= dim1 < rank:
        raise IndexError("Dimension out of range")
    dimensions = list(range(rank))
    dimensions[dim0], dimensions[dim1] = dimensions[dim1], dimensions[dim0]
    strides = source.stride()
    logical_strides = tuple(strides[dim] for dim in dimensions)
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        if rank >= 2 and {dim0, dim1} == {0, 1}:
            values = source._packed_values
            with torch.inference_mode(source.is_inference()):
                result = _transpose_batch_layout(
                    source, values, cpp_values=values.detach(), logical_strides=logical_strides
                )
        else:
            result = _permute_nested(
                aten.permute.default,
                (source, dimensions),
                dict(kwargs),
                native_owner=True,
                logical_strides=logical_strides,
            )
    return _native_alias_result(
        func,
        args,
        kwargs,
        result,
        view_ops=(("permute", tuple(dimensions)),),
        logical_strides=logical_strides,
        native_ready=True,
    )


def _transpose_batch_layout(
    source: NestedTensor,
    values: Tensor,
    *,
    cpp_values: Tensor | None = None,
    logical_strides: tuple[int, ...] | None = None,
) -> NestedTensor:
    r"""Swap validated batch placement without rebuilding unchanged packed geometry."""
    logical_shape = list(source._logical_shape)
    logical_shape[0], logical_shape[1] = logical_shape[1], logical_shape[0]
    result = type(source)._compiled_packed_constructor(
        values if cpp_values is None else cpp_values,
        source._offsets,
        source._physical_shape,
        torch.Size(logical_shape),
        source._permutation,
        source._ragged_dims,
        source._ragged_dims_explicit,
        not source.batch_first,
        source.padding_value,
        source.mask_value,
        source._pin_memory,
        source._packed_sizes,
        source._element_shapes,
        source._persistent_ragged_offsets(),
        logical_strides,
        source.storage_offset(),
    )
    result._packed_values = values
    source._share_offset_caches(result)
    result._inherit_tensor_backed_dynamic_dims(source)
    max_length_binding = vars(source).get("_compile_ragged_extents")
    if max_length_binding is not None:
        result._ragged_extents = max_length_binding
    return source._inherit_tangent_metadata(result)


def _transpose_nested(func, args, kwargs):
    r"""Transpose representable logical dims through packed values and metadata."""
    source = args[0]
    dim0 = _normalize_dim(args[1], source.dim())
    dim1 = _normalize_dim(args[2], source.dim())
    if dim0 == dim1:
        return source._packed_like_unchecked(source.values())
    batch_dim = _get_batch_dim(source)
    if dim0 == batch_dim or dim1 == batch_dim:
        other = dim1 if dim0 == batch_dim else dim0
        seq_dim = _logical_dim_for_element_dim(source, 0)
        if other != seq_dim:
            raise ValueError("Cannot transpose the batch dimension with a non-sequence dimension for NestedTensor.")
        return _transpose_batch_layout(source, source.values())

    dimensions = list(range(source.dim()))
    dimensions[dim0], dimensions[dim1] = dimensions[dim1], dimensions[dim0]
    return _permute_nested(aten.permute.default, (source, dimensions), kwargs)


@NestedTensorAtenRegistry.implement(aten.unflatten.int)
def unflatten(func, args, kwargs, *, raw_output=False, values=None):
    r"""Unflatten a static element axis or group compatible packed samples."""
    source = args[0]
    values = source.values() if values is None else values
    dim = args[1]
    if dim < -source.dim() or dim >= source.dim():
        raise IndexError("Dimension out of range")
    dim = _normalize_dim(dim, source.dim())
    sizes = args[2]
    batch_dim = _get_batch_dim(source)
    if dim == batch_dim:
        return _unflatten_packed_batch(source, sizes)
    if dim < batch_dim:
        raise ValueError("unflatten before the batch dimension is not supported for NestedTensor.")

    dim_adj = _translate_dim(source, dim)
    if dim_adj not in source._static_dims:
        # Unflattening a ragged dim can produce shape patterns that may collapse to a
        # plain Tensor when uniform across batch; keep generic fallback semantics.
        return per_element_fallback(func, (source, dim_adj, sizes), kwargs)

    values_dim = 1 + source._static_dims.index(dim_adj)
    out_values = func(values, values_dim, sizes, **kwargs)
    inserted_rank = out_values.dim() - values.dim() + 1
    resolved_sizes = out_values.shape[values_dim : values_dim + inserted_rank]
    inserted = source._physical_shape.new_tensor(resolved_sizes).unsqueeze(0).expand(source._physical_shape.size(0), -1)
    out_shape = torch.cat(
        (source._physical_shape[:, :dim_adj], inserted, source._physical_shape[:, dim_adj + 1 :]),
        dim=1,
    )
    physical_dims = list(source._max_physical_dims())
    physical_dims[dim_adj : dim_adj + 1] = [int(size) for size in resolved_sizes]
    out_packed_sizes = None
    out_element_shapes = None
    if source._element_shapes is not None:
        inserted_sizes = tuple(int(size) for size in resolved_sizes)
        out_element_shapes = tuple(
            shape[:dim_adj] + inserted_sizes + shape[dim_adj + 1 :] for shape in source._element_shapes
        )
        out_packed_sizes = source._packed_sizes_like(out_element_shapes)
    shifted_permutation: list[int] = []
    for physical_dim in source._permutation:
        if physical_dim < dim_adj:
            shifted_permutation.append(physical_dim)
        elif physical_dim == dim_adj:
            shifted_permutation.extend(range(dim_adj, dim_adj + inserted_rank))
        else:
            shifted_permutation.append(physical_dim + inserted_rank - 1)
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        source._logical_shape_from_physical_dims(physical_dims),
        permutation=tuple(shifted_permutation),
        packed_sizes=out_packed_sizes,
        element_shapes=out_element_shapes,
        preserve_ragged_offsets=True,
        raw_output=raw_output,
    )


def _unflatten_packed_batch(source: NestedTensor, sizes) -> NestedTensor:
    r"""Turn equal-shaped members of each group into static element axes."""
    resolved = source._offsets[:-1].unflatten(0, sizes).shape
    if len(resolved) == 1:
        return source
    groups, *member_shape = resolved
    members = math.prod(member_shape)
    rank = source._physical_shape.shape[1]
    if members:
        grouped_shapes = source._physical_shape.reshape(groups, members, rank)
        matches = torch.all(grouped_shapes == grouped_shapes[:, :1])
        if _is_compiling() or _is_fake_tensor(source._physical_shape):
            torch._assert_async(matches, "unflatten requires equal element shapes within each new batch group")
        elif not bool(matches):
            raise ValueError("unflatten requires equal element shapes within each new batch group")
        base_shape = grouped_shapes[:, 0]
        lengths = (source._offsets[1:] - source._offsets[:-1]).reshape(groups, members)[:, 0]
    else:
        base_shape = source._physical_shape.new_tensor(source._max_physical_dims()).expand(groups, rank)
        lengths = base_shape[:, source._ragged_dims].prod(1)

    batch_dim = _get_batch_dim(source)
    inserted = base_shape.new_tensor(member_shape).expand(groups, -1)
    shape = torch.cat((base_shape[:, :batch_dim], inserted, base_shape[:, batch_dim:]), dim=1)
    offsets = torch.cat((source._offsets.new_zeros(1), lengths.cumsum(0)))
    values = source.values()
    total = (
        values.shape[0] // members
        if members
        else groups * math.prod(source._max_physical_dims()[dim] for dim in source._ragged_dims)
    )
    batch = torch.repeat_interleave(
        torch.arange(groups, device=values.device), lengths.to(values.device), output_size=total
    )
    local = torch.arange(total, device=values.device) - offsets.to(values.device)[batch]
    read = (
        source._offsets.to(values.device)[batch * members, None]
        + local[:, None]
        + torch.arange(members, device=values.device) * lengths.to(values.device)[batch, None]
    )
    output = values[read].reshape(total, *member_shape, *values.shape[1:])
    shift = len(member_shape)
    translated = {dim: dim + shift if dim >= batch_dim else dim for dim in range(rank)}
    ragged = tuple(translated[dim] for dim in source._ragged_dims)
    static = (*range(batch_dim, batch_dim + shift), *(translated[dim] for dim in source._static_dims))
    outer_size = (*source.shape[:batch_dim], *resolved, *source.shape[batch_dim + 1 :])
    ragged_offsets: tuple[Tensor, ...] | None = (offsets,) if ragged else None
    if len(ragged) > 1:
        source_levels = source._persistent_ragged_offsets() or source._hierarchical_offsets
        parent_sizes = (
            tuple((level.numel() - 1) // members for level in source_levels)
            if members
            else tuple(
                groups * math.prod(source._max_physical_dims()[dim] for dim in source._ragged_dims[:level])
                for level in range(len(ragged))
            )
        )
        ragged_offsets = _shape_ragged_offsets(shape, ragged, parent_sizes or None)
    result = type(source)._from_packed_raw(
        output,
        offsets,
        shape,
        permutation=(*ragged, *static),
        ragged_dims=ragged,
        ragged_offsets=ragged_offsets,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=outer_size,
        validate=False,
        materialize_python_metadata=False,
    )
    return result._packed_like_unchecked(output, reuse_wrapper=True)


@NestedTensorAtenRegistry.implement(aten.expand.default, compile_safe=True)
def expand(func, args, kwargs):
    r"""Expand logical wrapper dimensions while retaining the true ragged extents."""
    from .torch_functions import expand as expand_nested

    source = args[0]
    sizes = tuple(args[1] if len(args) > 1 else kwargs["size"])
    if sizes == tuple(source.shape):
        values = source.values()
        return source._packed_like_unchecked(func(values, values.shape, implicit=kwargs.get("implicit", False)))
    if len(sizes) == source.dim():
        sizes = list(sizes)
        for physical_dim in source._ragged_dims:
            logical_dim = _logical_dim_for_element_dim(source, physical_dim)
            if sizes[logical_dim] == source.size(logical_dim):
                sizes[logical_dim] = -1
    return expand_nested(source, *sizes)


@NestedTensorFuncRegistry.implement(aten.expand.default, compile_safe=True)
def public_expand_tensor(input, size, *, implicit=False):
    r"""Preserve packed autograd and forward tangents for public native expands."""
    return expand(aten.expand.default, (input, size), {"implicit": implicit})


@NestedTensorAtenRegistry.implement(aten.unsqueeze.default, compile_safe=True)
def unsqueeze(func, args, kwargs):
    r"""Return fresh outer metadata for native unsqueeze's view edge."""
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        result = _unsqueeze_nested(func, args, kwargs)
    source = args[0]
    dim = args[1] % (source.dim() + 1)
    strides = list(source.stride())
    stride = strides[dim] * source._logical_shape[dim] if dim < source.dim() else 1
    strides.insert(dim, stride)
    return _native_alias_result(
        func, args, kwargs, result, view_ops=(("unsqueeze", (dim,)),), logical_strides=tuple(strides)
    )


def _unsqueeze_nested(func, args, kwargs):
    r"""Insert a singleton logical dim and retain the actual owner-axis placement."""
    source = args[0]
    dim = args[1]
    ndims = source.dim()
    if dim < 0:
        dim += ndims + 1
    if dim < 0 or dim > ndims:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-ndims - 1}, {ndims}], but got {dim})")

    batch_dim = _get_batch_dim(source)
    if dim == 0 and batch_dim == 0:
        return _transpose_nested(aten.transpose.int, (_unsqueeze_nested(func, (source, 1), kwargs), 0, 1), {})
    if dim <= batch_dim:
        raise ValueError("Cannot unsqueeze at or before the batch dimension for NestedTensor.")

    dim_adj = dim - 1
    ones = source._physical_shape.new_ones((_batch_size(source), 1))
    out_shape = torch.cat(
        (source._physical_shape[:, :dim_adj], ones, source._physical_shape[:, dim_adj:]),
        dim=1,
    )
    logical_shape = list(source._logical_shape)
    logical_shape.insert(dim, 1)
    shifted_varying = tuple(dim + 1 if dim >= dim_adj else dim for dim in source._varying_dims)
    shifted_static = tuple(dim + 1 if dim >= dim_adj else dim for dim in source._static_dims)
    packed_static = list(shifted_static)
    previous_dim = dim_adj - 1
    following_dim = dim_adj + 1
    if previous_dim in packed_static:
        packed_position = packed_static.index(previous_dim) + 1
    elif following_dim in packed_static:
        packed_position = packed_static.index(following_dim)
    else:
        previous_static = max((static_dim for static_dim in packed_static if static_dim < dim_adj), default=None)
        following_static = min((static_dim for static_dim in packed_static if static_dim > dim_adj), default=None)
        if previous_static is not None:
            packed_position = packed_static.index(previous_static) + 1
        elif following_static is not None:
            packed_position = packed_static.index(following_static)
        else:
            packed_position = 0
    packed_static.insert(packed_position, dim_adj)
    new_static = tuple(packed_static)
    packed_dim = 1 + packed_position
    out_values = func(source.values(), packed_dim, **kwargs)
    out_element_shapes = None
    if source._element_shapes is not None:
        out_element_shapes = tuple(shape[:dim_adj] + (1,) + shape[dim_adj:] for shape in source._element_shapes)
    return _packed_with_shape(
        source,
        out_values,
        out_shape,
        torch.Size(logical_shape),
        permutation=shifted_varying + new_static,
        packed_sizes=source._packed_sizes,
        element_shapes=out_element_shapes,
        preserve_ragged_offsets=True,
        batch_first=batch_dim == 0,
    )


def _view_element_target(
    source: NestedTensor, target: Sequence[int], max_sizes: Sequence[int], *, include_batch=None
) -> list[int]:
    r"""Strip the batch entry from a view-like target, mirroring :meth:`NestedTensor._view_shapes`."""
    batch_dim = _get_batch_dim(source)
    batch_size = _batch_size(source)
    detect_batch = include_batch is None
    include_batch = bool(include_batch)
    if detect_batch and len(target) > batch_dim:
        if len(target) != source.dim() and guard_or_false(target[batch_dim] == batch_size):
            include_batch = True
        elif len(target) == source.dim() and (
            guard_or_false(target[batch_dim] == -1) or guard_or_false(target[batch_dim] == batch_size)
        ):
            non_batch = [dim for dim in range(len(target)) if dim != batch_dim]
            inferred = any(guard_or_false(target[dim] == -1) for dim in non_batch)

            def matches(index, size):
                check = guard_or_false if inferred or index not in source._ragged_dims else statically_known_true
                return check(size == max_sizes[index])

            include_batch = any(
                index < len(max_sizes) and (guard_or_false(target[dim] == -1) or matches(index, target[dim]))
                for index, dim in enumerate(non_batch)
            )
    element_target = list(target)
    if include_batch:
        if element_target[batch_dim] == -1:
            element_target[batch_dim] = batch_size
        if element_target[batch_dim] != batch_size:
            raise ValueError(f"Batch dimension mismatch: expected {batch_size} but got {element_target[batch_dim]}")
        element_target.pop(batch_dim)
    return element_target


def _view_target_columns(
    element_target: Sequence[int], max_sizes: Sequence[int], ragged_dims: Sequence[int]
) -> list[int | None]:
    r"""Map each element-target entry to the source element dim it substitutes, or ``None`` for a constant."""
    inferred_tail = -1 in element_target[1:]
    columns: list[int | None] = []
    available = list(range(len(max_sizes)))
    for index, size in enumerate(element_target):
        if index >= len(max_sizes) or size == -1:
            columns.append(None)
            continue
        # A same-position ragged match can remain a runtime geometry choice.
        # Inferring tails or relocating axes instead chooses a static topology.
        matches = guard_or_false if inferred_tail or index not in ragged_dims else statically_known_true
        if matches(size == max_sizes[index]):
            columns.append(index)
            if index in available:
                available.remove(index)
            continue
        if index in ragged_dims and not inferred_tail and not statically_known_true(size != max_sizes[index]):
            columns.append(None)
            continue
        candidates = [dim for dim in available if guard_or_false(max_sizes[dim] == size)]
        if len(candidates) == 1:
            columns.append(candidates[0])
            available.remove(candidates[0])
        else:
            columns.append(None)
    return columns


def _packed_view_shapes(
    source,
    shapes,
    *,
    ragged_dims=None,
    batch_first=None,
    empty_shape=None,
    logical_shape=None,
    values=None,
    raw_output=False,
):
    r"""Create a true packed view after checking each logical sample's strides."""
    values = source.values() if values is None else values
    shapes = tuple(tuple(shape) for shape in shapes)
    if len(shapes) != _batch_size(source):
        raise RuntimeError("view_as requires matching batch sizes")
    if not shapes:
        if empty_shape is None:
            return source._packed_like_unchecked(values.view(values.shape))
        ragged_dims = tuple(ragged_dims or ())
        static_dims = tuple(axis for axis in range(len(empty_shape)) if axis not in ragged_dims)
        viewed = values.view(0, *(empty_shape[axis] for axis in static_dims))
        output_batch_first = source.batch_first if batch_first is None else batch_first
        logical = source._logical_shape_from_physical_dims(empty_shape, batch_first=output_batch_first)
        return _packed_with_shape(
            source,
            viewed,
            source._physical_shape.new_empty((0, len(empty_shape))),
            logical,
            offsets=source._offsets.new_zeros(1),
            permutation=(*ragged_dims, *static_dims),
            packed_sizes=(),
            element_shapes=(),
            force_explicit_ragged_dims=ragged_dims,
            batch_first=output_batch_first,
            raw_output=raw_output,
        )
    original_shapes = tuple(tuple(shape) for shape in source._original_shapes())
    rank = len(shapes[0])
    if ragged_dims is None:
        ragged_dims = tuple(axis for axis in range(rank) if len({shape[axis] for shape in shapes}) > 1)
        if not ragged_dims and rank and source._ragged_dims:
            ragged_dims = (0,)
    ragged_rank = len(source._ragged_dims)
    static_tail = shapes[0][ragged_rank:]
    if (
        source._ragged_dims == tuple(range(ragged_rank)) == ragged_dims
        and source._permutation == tuple(range(len(original_shapes[0])))
        and (batch_first is None or batch_first == source.batch_first)
        and all(size >= 0 for size in static_tail)
        and all(
            target[:ragged_rank] == original[:ragged_rank]
            and target[ragged_rank:] == static_tail
            and math.prod(original[ragged_rank:]) == math.prod(static_tail)
            for original, target in zip(original_shapes, shapes)
        )
    ):
        # Keep the packed rows fixed and let the native view validate their
        # static strides. Its backward can reshape the tangent directly rather
        # than allocating and copying the whole storage as as_strided does.
        try:
            viewed = values.view(values.shape[0], *static_tail)
        except RuntimeError:
            pass  # Singleton and empty layouts still use the general stride check below.
        else:
            shape, packed_sizes, element_shapes = source._shape_meta_from_components(
                keep_dims=source._ragged_dims, suffix=static_tail
            )
            return _packed_with_shape(
                source,
                viewed,
                shape,
                (
                    logical_shape
                    if logical_shape is not None
                    else source._logical_shape_from_components(keep_dims=source._ragged_dims, suffix=static_tail)
                ),
                permutation=tuple(range(rank)),
                packed_sizes=packed_sizes,
                element_shapes=element_shapes,
                preserve_ragged_offsets=True,
                force_explicit_ragged_dims=ragged_dims,
                raw_output=raw_output,
            )
    view_strides = []
    for original, target in zip(original_shapes, shapes):
        strides = [0] * len(original)
        row_stride = values.stride(0)
        for axis in reversed(source._ragged_dims):
            strides[axis] = row_stride
            row_stride *= original[axis]
        for axis, stride in zip(source._static_dims, values.stride()[1:]):
            strides[axis] = stride
        probe = torch.empty_strided(original, strides, device="meta")
        view_strides.append(probe.view(target).stride())
    # A uniform logical axis may still need packed coordinates when its
    # physical stride depends on another axis's per-sample extent.
    representative = next((index for index, shape in enumerate(shapes) if math.prod(shape)), 0)
    sample_strides = view_strides[representative]
    ragged_dims = tuple(
        axis
        for axis in range(rank)
        if axis in ragged_dims
        or len({shape[axis] for shape in shapes}) > 1
        or len({strides[axis] for shape, strides in zip(shapes, view_strides) if math.prod(shape) and shape[axis] > 1})
        > 1
    )
    static_dims = tuple(axis for axis in range(rank) if axis not in ragged_dims)
    ragged_dims = tuple(sorted(ragged_dims, key=lambda axis: sample_strides[axis], reverse=True))
    static_strides = tuple(sample_strides[axis] for axis in static_dims)
    offsets = source._offsets.tolist()
    counts = tuple(math.prod(shape[axis] for axis in ragged_dims) for shape in shapes)
    row_stride = sample_strides[ragged_dims[-1]] if ragged_dims else (offsets[1] - offsets[0]) * values.stride(0)
    output_offsets = [0]
    for shape, strides, count in zip(shapes, view_strides, counts):
        if not math.prod(shape):
            output_offsets.append(output_offsets[-1] + count)
            continue
        expected_stride = row_stride
        compatible = all(
            shape[axis] <= 1 or strides[axis] == stride for axis, stride in zip(static_dims, static_strides)
        )
        for axis in reversed(ragged_dims):
            compatible &= shape[axis] <= 1 or strides[axis] == expected_stride
            expected_stride *= shape[axis]
        if not compatible or offsets[len(output_offsets) - 1] * values.stride(0) != output_offsets[-1] * row_stride:
            raise RuntimeError(
                "view size is not compatible with the input tensor's size and stride; use reshape instead"
            )
        output_offsets.append(output_offsets[-1] + count)
    packed_shape = (output_offsets[-1], *(shapes[0][axis] for axis in static_dims))
    viewed = values.as_strided(packed_shape, (row_stride, *static_strides), values.storage_offset())
    output_batch_first = source.batch_first if batch_first is None else batch_first
    logical = logical_shape
    if logical is None:
        maxima = [max(shape[axis] for shape in shapes) for axis in range(rank)]
        logical = source._logical_shape_from_physical_dims(maxima, batch_first=output_batch_first)
    return _packed_with_shape(
        source,
        viewed,
        source._physical_shape.new_tensor(shapes).reshape(len(shapes), rank),
        logical,
        offsets=source._offsets.new_tensor(output_offsets),
        permutation=(*ragged_dims, *static_dims),
        force_explicit_ragged_dims=ragged_dims,
        batch_first=output_batch_first,
        raw_output=raw_output,
    )


def _packed_reshape_shapes(
    source,
    shapes,
    ragged_dims,
    batch_first,
    *,
    view_only=False,
    copy=False,
    empty_shape=None,
    values=None,
    raw_output=False,
):
    r"""Restore a known logical shape by a true view or one packed coordinate permutation."""
    if not _batch_size(source) or not shapes:
        result = _packed_view_shapes(
            source,
            shapes,
            ragged_dims=ragged_dims,
            batch_first=batch_first,
            empty_shape=empty_shape,
            values=values,
            raw_output=raw_output,
        )
        return result._packed_like_unchecked(result.values().clone()) if copy else result
    if any(math.prod(old) != math.prod(new) for old, new in zip(source._original_shapes(), shapes)):
        raise RuntimeError("reshape requires the same number of elements in each sample")
    try:
        result = _packed_view_shapes(
            source,
            shapes,
            ragged_dims=ragged_dims,
            batch_first=batch_first,
            values=values,
            raw_output=raw_output,
        )
        return result._packed_like_unchecked(result.values().clone()) if copy else result
    except RuntimeError:
        if view_only:
            raise
    from .torch_functions import _offsets_from_packed_lengths, _packed_flatten_elements, _packed_index_from_element_flat

    shape = source._physical_shape.new_tensor(shapes)
    rank = shape.shape[1]
    ragged_dims = tuple(sorted(set(ragged_dims) | {axis for axis in range(rank) if len({s[axis] for s in shapes}) > 1}))
    static_dims = tuple(axis for axis in range(rank) if axis not in ragged_dims)
    counts = shape[:, list(ragged_dims)].prod(1)
    offsets = _offsets_from_packed_lengths(counts)
    packed_shape = (int(offsets[-1]), *(shapes[0][axis] for axis in static_dims))
    values = source.values() if values is None else values
    flat = values.reshape(-1) if _is_packed_identity(source) else _packed_flatten_elements(source)[0]
    maxima = [max(s[axis] for s in shapes) for axis in range(rank)]
    logical = source._logical_shape_from_physical_dims(maxima, batch_first=batch_first)
    reference = _packed_with_shape(
        source,
        flat.new_empty(packed_shape),
        shape,
        logical,
        offsets=offsets,
        permutation=(*ragged_dims, *static_dims),
        force_explicit_ragged_dims=ragged_dims,
        batch_first=batch_first,
        raw_output=raw_output,
    )
    lengths = shape.prod(1)
    starts = _offsets_from_packed_lengths(lengths).to(flat.device)
    batch = torch.repeat_interleave(
        torch.arange(_batch_size(source), device=flat.device), lengths.to(flat.device), output_size=flat.numel()
    )
    local = torch.arange(flat.numel(), device=flat.device) - starts[batch]
    target = _packed_index_from_element_flat(reference, batch, local)
    output = flat.new_empty(flat.shape).scatter(0, target, flat).reshape(packed_shape)
    if raw_output:
        reference._packed_values = output
        return reference
    return reference._packed_like_unchecked(output, reuse_wrapper=True)


def _tensor_backed_topology_view(func, source, element_target, kwargs, *, values=None, raw_output=False):
    """View canonical per-element logical flats with explicit rectangular geometry."""
    if not _is_packed_identity(source):
        raise RuntimeError("view size is not compatible with the input tensor's size and stride")
    from .nested_tensor import _packed_slice_size_bindings

    rank = len(element_target)
    if not rank:
        raise RuntimeError("a topology view requires at least one element axis")
    inferred = tuple(axis for axis, size in enumerate(element_target) if size == -1)
    if len(inferred) > 1 or any(size < -1 for size in element_target):
        raise RuntimeError("only one dimension can be inferred")
    known = math.prod(tuple(size for size in element_target if size != -1))
    counts = source._physical_shape.prod(1)
    ones = counts.new_ones((_batch_size(source), 1))
    values = func(source.values() if values is None else values, (-1,), **kwargs)
    if inferred:
        torch._check(known != 0, lambda: "cannot infer a dimension with zero known element size")
        torch._assert_async(
            torch.all(counts.remainder(known) == 0), "view target requires exact per-element divisibility"
        )
        extents = counts.div(known, rounding_mode="floor")
        total_binding, maximum = _packed_slice_size_bindings(extents, total=values.numel() // known)
        logical = tuple(maximum.shape[0] if axis == inferred[0] else size for axis, size in enumerate(element_target))
        shape = torch.cat(
            tuple(extents[:, None] if axis == inferred[0] else ones * size for axis, size in enumerate(element_target)),
            1,
        )
    else:
        torch._assert_async(
            torch.all(counts == known), "view target requires the same number of elements in each sample"
        )
        logical = tuple(element_target)
        shape = torch.cat(tuple(ones * size for size in element_target), 1)
    offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(dtype=source._offsets.dtype)
    parents = []
    for level in range(rank):
        if inferred and level > inferred[0]:
            suffix = math.prod(element_target[level:])
            # A zero fixed suffix forces an empty pairing domain. Its parent
            # cardinality is not recoverable from the total value extent.
            torch._check(suffix != 0, lambda: "an inferred dimension cannot precede a zero fixed suffix")
            parents.append(values.numel() // suffix)
        else:
            parents.append(_batch_size(source) * math.prod(element_target[:level]))
    ragged = tuple(range(rank))
    splits = _shape_ragged_offsets(shape, ragged, parent_sizes=tuple(parents))
    result = _packed_with_shape(
        source,
        values,
        shape,
        source._logical_shape_from_physical_dims(logical),
        offsets=offsets,
        permutation=ragged,
        force_explicit_ragged_dims=ragged,
        ragged_offsets=splits,
        raw_output=raw_output,
    )
    if inferred and "_compile_ragged_extents" not in vars(result):
        result._ragged_extents = result._new_ragged_extents()
    return result


def _tensor_backed_view_like(
    func, source: NestedTensor, target: tuple[int, ...], kwargs, *, logical=False, values=None, raw_output=False
) -> NestedTensor:
    r"""Reshape packed values and rectangular geometry without per-element Python shapes.

    Unchanged ragged prefixes retain their packed rows and static feature tails. A changed
    canonical topology is a native logical-flat view with explicit output-axis row splits.
    """
    values = source.values() if values is None else values
    if not _is_packed_identity(source) and set(source._ragged_dims) == set(range(source._ragged_rank)):
        static = tuple(sorted(source._static_dims))
        order = (0, *(1 + source._static_dims.index(axis) for axis in static))
        values = values.permute(order)
        source = _packed_with_shape(
            source,
            values,
            source._physical_shape,
            source._logical_shape,
            permutation=(*source._ragged_dims, *static),
            preserve_ragged_offsets=True,
            raw_output=raw_output,
        )
    elif func is aten.reshape.default and not _is_packed_identity(source):
        from .nested_tensor import _packed_slice_size_bindings
        from .torch_functions import _packed_flatten_elements

        flat, counts = _packed_flatten_elements(source)
        scalar_shape = counts.reshape(-1, 1)
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(dtype=source._offsets.dtype)
        _, maximum = _packed_slice_size_bindings(counts, total=flat.numel())
        source = _packed_with_shape(
            source,
            flat,
            scalar_shape,
            source._logical_shape_from_physical_dims((maximum.shape[0],)),
            offsets=offsets,
            permutation=(0,),
            force_explicit_ragged_dims=(0,),
            raw_output=raw_output,
        )
        source._ragged_extents = source._new_ragged_extents()
        values = flat
    max_sizes = list(source._max_physical_dims())
    element_target = _view_element_target(source, target, max_sizes, include_batch=True if logical else None)
    rank = len(element_target)
    ragged_rank = source._ragged_rank
    columns = (
        [None] * len(element_target)
        if logical and -1 in element_target
        else _view_target_columns(element_target, max_sizes, source._ragged_dims)
    )
    if (
        ragged_rank > 1
        and set(source._ragged_dims) == set(range(ragged_rank))
        and columns[:ragged_rank] == list(range(ragged_rank))
    ):
        tail = element_target[ragged_rank:]
        output = func(values, (values.shape[0], *tail), **kwargs)
        ones = source._physical_shape.new_ones((_batch_size(source), 1))
        shape = torch.cat((source._physical_shape[:, :ragged_rank], *(ones * size for size in output.shape[1:])), 1)
        return _packed_with_shape(
            source,
            output,
            shape,
            source._logical_shape_from_physical_dims((*max_sizes[:ragged_rank], *output.shape[1:])),
            permutation=(*source._ragged_dims, *range(ragged_rank, shape.shape[1])),
            preserve_ragged_offsets=True,
            raw_output=raw_output,
        )
    if rank and source._ragged_rank != 1 and _is_packed_identity(source):
        return _tensor_backed_topology_view(func, source, element_target, kwargs, values=values, raw_output=raw_output)
    if rank == 0 or source._ragged_rank != 1 or not _is_packed_identity(source):
        _compile_unsupported(
            "NestedTensor view/reshape",
            "tensor-backed rebuilds need one leading ragged dimension packed in element order",
        )

    ragged_dim = source._ragged_dims[0]
    columns = (
        [None] * len(element_target)
        if logical and -1 in element_target
        else _view_target_columns(element_target, max_sizes, source._ragged_dims)
    )
    if any(column == ragged_dim for column in columns[1:]):
        return _tensor_backed_topology_view(func, source, element_target, kwargs, values=values, raw_output=raw_output)

    # If the leading target preserves the ragged axis, a single inferred tail
    # dimension depends only on the static feature dimensions. This is the
    # usual transformer projection view (batch, sequence, -1, head_dim).
    inferred_tail = [i for i, size in enumerate(element_target[1:], start=1) if size == -1]
    if inferred_tail:
        if len(inferred_tail) != 1 or columns[0] != ragged_dim:
            return _tensor_backed_topology_view(
                func, source, element_target, kwargs, values=values, raw_output=raw_output
            )
        static_numel = 1
        for dim in source._static_dims:
            static_numel *= max_sizes[dim]
        known_tail_numel = 1
        for i, size in enumerate(element_target[1:], start=1):
            if i != inferred_tail[0]:
                known_tail_numel *= size
        torch._check(known_tail_numel != 0, lambda: "Cannot infer a view dimension with a zero-sized known tail")
        torch._check(static_numel % known_tail_numel == 0, lambda: "View target is incompatible with feature size")
        element_target[inferred_tail[0]] = static_numel // known_tail_numel

    tail_numel = 1
    for size in element_target[1:]:
        tail_numel *= size
    if tail_numel == 0:
        _compile_unsupported("NestedTensor view/reshape", "a zero-sized target tail cannot size the packed rows")

    # The single ragged dim scales every element numel, so its maximum attains the maximum numel.
    static_numel = 1
    for dim in source._static_dims:
        static_numel *= max_sizes[dim]

    ones = torch.ones_like(source._physical_shape[:, :1])
    # An unknown match remains a runtime geometry choice: matching targets
    # name the ragged axis; nonmatching targets fix every sample's length.
    runtime_leading_match = (
        columns[0] is None
        and element_target[0] != -1
        and not statically_known_true(element_target[0] != max_sizes[ragged_dim])
    )
    keeps_rows = columns[0] == ragged_dim or (element_target[0] == -1 and tail_numel == static_numel)
    if keeps_rows:
        lengths = source._physical_shape[:, ragged_dim : ragged_dim + 1]
        max_length = max_sizes[ragged_dim]
        rows = values.shape[0]
    elif element_target[0] == -1:
        lengths = source._physical_shape.prod(dim=1, keepdim=True) // tail_numel
    else:
        lengths = ones * element_target[0]
        if runtime_leading_match:
            matches = (
                torch.scalar_tensor(
                    max_sizes[ragged_dim], dtype=source._physical_shape.dtype, device=source._physical_shape.device
                )
                == element_target[0]
            )
            lengths = torch.where(matches, source._physical_shape[:, ragged_dim : ragged_dim + 1], lengths)
    if not keeps_rows:
        from .nested_tensor import _packed_slice_size_bindings

        torch._assert_async(
            torch.all(source._physical_shape.prod(dim=1, keepdim=True) == lengths * tail_numel),
            "view target requires the same number of elements in each sample",
        )
        known_maximum: int | None
        if source._exact_ragged_maxima:
            # Every sample scales by the same static volume. Its certified
            # maximum therefore follows the same native shape expression.
            known_maximum = max_sizes[ragged_dim] * math.prod(values.shape[1:]) // tail_numel
        elif element_target[0] != -1 and not runtime_leading_match:
            known_maximum = element_target[0]
        else:
            known_maximum = None
        capacity = element_target[0] if runtime_leading_match and not source._exact_ragged_maxima else None
        total, maximum = _packed_slice_size_bindings(
            lengths, total=values.numel() // tail_numel, maximum=known_maximum, capacity=capacity
        )
        rows, max_length = total.shape[0], maximum.shape[0]

    out_physical_shape = torch.cat((lengths, *(ones * size for size in element_target[1:])), dim=1)
    # A static-tail view preserves the already-bound packed row dimension.
    # Inferring it again can introduce an untracked symbolic quotient.
    out_values = func(values, [rows, *element_target[1:]], **kwargs)
    if keeps_rows:
        out_offsets = source._offsets
    else:
        packed_rows = lengths.reshape(-1).to(device=source._offsets.device, dtype=source._offsets.dtype)
        out_offsets = torch.cat((source._offsets.new_zeros((1,)), torch.cumsum(packed_rows, dim=0)))

    result = _packed_with_shape(
        source,
        out_values,
        out_physical_shape,
        source._logical_shape_from_physical_dims([max_length, *element_target[1:]]),
        offsets=out_offsets,
        permutation=tuple(range(rank)),
        raw_output=raw_output,
    )
    result._exact_ragged_maxima = source._exact_ragged_maxima if keeps_rows or runtime_leading_match else True
    if not keeps_rows:
        result._ragged_extents = maximum.transpose(0, 1)
    return result


@torch.compiler.allow_in_graph
def _shape_view(source, kind, arguments):
    from torch._subclasses.fake_tensor import FakeTensor

    from .nested_tensor import NestedTensor

    if kind == "flatten":
        rank = source.dim()
        start, end = (_normalize_dim(dim, rank) for dim in arguments)
        if start == end:
            if start < 0 or start >= rank:
                raise IndexError(f"start_dim and end_dim must be in range [0, {rank}), got ({start}, {end})")
            return source

    def apply():
        packed_owner = _uses_packed_view_autograd(source)
        true_view = kind == "view" or (
            kind == "unflatten" and _normalize_dim(arguments[0], source.dim()) != _get_batch_dim(source)
        )
        values = source._packed_values if true_view and not packed_owner else source.values()
        raw_output = not packed_owner
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            if kind == "flatten":
                result = flatten(
                    aten.flatten.using_ints, (source, *arguments), {}, values=values, raw_output=raw_output
                )
            elif kind == "unflatten":
                result = unflatten(aten.unflatten.int, (source, *arguments), {}, values=values, raw_output=raw_output)
            else:
                result = _view_like_nested(
                    aten.view.default if kind == "view" else aten.reshape.default,
                    (source, arguments[0]),
                    {},
                    values=values,
                    raw_output=raw_output,
                )
        if not isinstance(result, NestedTensor) or packed_owner:
            return result
        with torch._C.DisableTorchFunctionSubclass():
            raw_ready = torch.Tensor.grad_fn.__get__(result) is None and not torch.Tensor.requires_grad.__get__(result)
            # A native tangent already belongs to this wrapper without reverse gradients.
            if raw_ready and torch.autograd.forward_ad._current_level >= 0:
                raw_ready = torch.autograd.forward_ad.unpack_dual(result).tangent is None
        if not torch._C._is_alias_of(source._packed_values, result._packed_values):
            return result._packed_like_unchecked(result._packed_values, reuse_wrapper=True) if raw_ready else result
        return _native_shape_result(source, result, native_ready=raw_ready)

    values = source._packed_values
    if isinstance(values, FakeTensor):
        with values.fake_mode:
            return apply()
    return apply()


def _native_shape_result(source, result, *, native_ready=False):
    from .nested_tensor import _ExactNativeViewMode, _native_view_grad_fn

    target = tuple(result.shape)
    rank = source.dim()
    recipe = (rank, ("metadata", (*source.shape, *source.stride(), *target)))
    prepared = _prepare_native_alias_result(
        aten.view.default,
        (source, target),
        {},
        result,
        view_ops=(("view", recipe),),
        native_ready=native_ready,
    )
    operations = prepared._view_ops
    with (
        _ExactNativeViewMode(aten.view.default, source, operations[-1][2], operations[-1][3], operations, prepared),
        torch._C.DisableTorchFunctionSubclass(),
        torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False),
    ):
        output = aten.view.default(source, target)
    _native_view_grad_fn(output)
    return output


@NestedTensorAtenRegistry.implement(aten.view.default, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.view_copy.default, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.reshape.default, compile_safe=True)
def view_like(func, args, kwargs):
    r"""Retain the native outer edge for shape views and the copy path for reshape."""
    node = torch._C._current_autograd_node()
    from .nested_tensor import _NATIVE_VIEW_CONTEXT, _native_view_pullback

    if isinstance(node, torch._C._functions.ViewBackward0) and _NATIVE_VIEW_CONTEXT in node.metadata:
        return _native_view_pullback(args[0], node.metadata[_NATIVE_VIEW_CONTEXT], func, args, kwargs)
    source = args[0]
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        result = _view_like_nested(
            func,
            args,
            dict(kwargs),
            logical=True,
            values=source._packed_values if func is aten.view.default else None,
            raw_output=func is aten.view.default,
        )
    if func is not aten.view.default:
        return result
    return _native_shape_view(func, args, kwargs, source, result, native_ready=True)


def _native_shape_view(func, args, kwargs, source, result, *, logical_strides=None, native_ready=False):
    if logical_strides is None:
        logical_strides = result.stride()
    rank = source.dim()
    recipe = (rank, ("metadata", (*source._logical_shape, *source.stride(), *args[1])))
    return _native_alias_result(
        func,
        args,
        kwargs,
        result,
        view_ops=(("view", recipe),),
        logical_strides=logical_strides,
        native_ready=native_ready,
    )


@NestedTensorAtenRegistry.implement(aten._reshape_alias.default, compile_safe=True)
def reshape_alias(func, args, kwargs):
    source, target, strides = args
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        result = _view_like_nested(
            aten.view.default,
            (source, target),
            {},
            logical=True,
            values=source._packed_values,
            raw_output=True,
        )
    return _native_shape_view(func, args, kwargs, source, result, logical_strides=strides, native_ready=True)


def _view_like_nested(func, args, kwargs, *, logical=False, values=None, raw_output=False):
    r"""Apply view-like reshapes with packed fastpath when output tails are uniform."""
    source = args[0]
    values = source.values() if values is None else values
    if len(args) > 1:
        target = tuple(args[1])
    elif "size" in kwargs:
        target = tuple(kwargs.pop("size"))
    elif "shape" in kwargs:
        target = tuple(kwargs.pop("shape"))
    else:
        raise ValueError(f"NestedTensor: {func} missing target shape")

    if len(target) == source.dim() and all(statically_known_true(a == b) for a, b in zip(target, source.shape)):
        output = func(values, values.shape, **kwargs)
        if not raw_output:
            return source._packed_like_unchecked(output)
        return _packed_with_shape(
            source,
            output,
            source._physical_shape,
            source._logical_shape,
            permutation=source._permutation,
            packed_sizes=source._packed_sizes,
            element_shapes=source._element_shapes,
            preserve_ragged_offsets=True,
            raw_output=True,
        )
    if (
        not source.batch_first
        and len(target) == source.dim() - 1
        and all(guard_or_false(a == b) for a, b in zip(target, source.shape[1:]))
        and guard_or_false(source.size(0) == 1)
    ):
        return _squeeze_nested(source, 0, values=values, raw_output=raw_output)

    if not _batch_size(source):
        torch._check(target.count(-1) <= 1, lambda: "only one dimension can be inferred")
        empty_shape = _view_element_target(
            source, target, source._max_physical_dims(), include_batch=True if logical else None
        )
        if -1 in empty_shape:
            from torch._prims_common import infer_size

            empty_shape = list(infer_size(empty_shape, 0))
        else:
            for size in empty_shape:
                torch._check(size >= 0, lambda size=size: f"invalid shape dimension {size}")
        return _packed_reshape_shapes(
            source,
            (),
            tuple(dim for dim in source._ragged_dims if dim < len(empty_shape)),
            source.batch_first,
            view_only=func is aten.view.default,
            copy=func is aten.view_copy.default,
            empty_shape=empty_shape,
            values=values,
            raw_output=raw_output,
        )

    if source._element_shapes is None and (_is_compiling() or _is_fake_tensor(source._physical_shape)):
        return _tensor_backed_view_like(
            func,
            source,
            target,
            kwargs,
            logical=logical,
            values=values,
            raw_output=raw_output,
        )

    view_shapes = source._view_shapes(
        target, include_batch=True if logical else None, substitute_ragged=not (logical and -1 in target)
    )
    element_target = _view_element_target(
        source, target, source._max_physical_dims(), include_batch=True if logical else None
    )

    shapes = source._element_shapes
    if shapes is None:
        shapes = tuple(tuple(shape) for shape in source._original_shapes())
    if any(math.prod(old) != math.prod(new) for old, new in zip(shapes, view_shapes)):
        # A flattened ragged axis may be split into new dimensions whose
        # maxima no longer name an old axis. Infer only an unambiguous extent.
        counts = [math.prod(shape) for shape in shapes]
        batch_dim = _get_batch_dim(source)
        if len(target) > batch_dim and target[batch_dim] == _batch_size(source):
            without_batch = [size for dim, size in enumerate(target) if dim != batch_dim]
            if all(size > 0 for size in without_batch) and math.prod(without_batch) == max(counts):
                element_target = without_batch
        if element_target and all(size > 0 for size in element_target):
            candidates = []
            for axis, extent in enumerate(element_target):
                stride = math.prod(element_target[:axis]) * math.prod(element_target[axis + 1 :])
                if all(count % stride == 0 for count in counts) and max(counts) // stride == extent:
                    candidates.append(axis)
            if len(candidates) == 1:
                varying = candidates[0]
                stride = math.prod(element_target[:varying]) * math.prod(element_target[varying + 1 :])
                view_shapes = [
                    tuple(count // stride if axis == varying else size for axis, size in enumerate(element_target))
                    for count in counts
                ]

    # Per-sample sizes determine storage geometry, while explicit target sizes
    # determine the logical capacity. Only an inferred dimension uses their maximum.
    out_logical = source._logical_shape_from_physical_dims(
        tuple(
            max(shape[axis] for shape in view_shapes) if size == -1 else size
            for axis, size in enumerate(element_target)
        )
    )
    if func is aten.view.default and not (_is_compiling() or _is_fake_tensor(source._physical_shape)):
        return _packed_view_shapes(source, view_shapes, logical_shape=out_logical, values=values, raw_output=raw_output)

    def rebuild_per_element():
        _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, f"{func}.view_like_rebuild")
        # Only permuted packings reach this path, so the elements are permuted views of packed
        # rows and a copying reshape is the only way to produce the requested element shapes.
        outputs = [torch.reshape(t, list(s)) for t, s in zip(source._unpack(), view_shapes)]
        # A view chooses new element shapes; their layout is inferred from the results.
        result = type(source)(outputs, **{**source._meta(), "ragged_dims": None})
        return _packed_with_shape(result, result.values(), result._physical_shape, out_logical)

    rank = len(view_shapes[0])
    if any(-1 in s for s in view_shapes):
        return rebuild_per_element()

    if not all(len(s) == rank for s in view_shapes):
        return rebuild_per_element()

    if rank > 0:
        tail = view_shapes[0][1:]
        tails_uniform = all(s[1:] == tail for s in view_shapes[1:])
    else:
        tails_uniform = True

    if not tails_uniform:
        return rebuild_per_element()

    if not _is_packed_identity(source):
        from .torch_functions import _packed_flatten_elements

        values, _ = _packed_flatten_elements(source)
    lengths = [int(s[0]) if rank > 0 else 1 for s in view_shapes]
    total_length = int(sum(lengths))
    packed_shape = [total_length, *view_shapes[0][1:]] if rank > 0 else [len(view_shapes)]
    out_values = func(values, packed_shape, **kwargs)

    if rank > 0:
        out_physical_shape = torch.as_tensor(
            view_shapes,
            dtype=source._physical_shape.dtype,
            device=source._physical_shape.device,
        )
        packed_sizes = tuple(lengths)
        element_shapes = tuple(tuple(shape) for shape in view_shapes)
    else:
        out_physical_shape = torch.empty(
            (len(view_shapes), 0),
            dtype=source._physical_shape.dtype,
            device=source._physical_shape.device,
        )
        packed_sizes = tuple(1 for _ in view_shapes)
        element_shapes = tuple(() for _ in view_shapes)

    lengths_tensor = torch.as_tensor(lengths, dtype=source._offsets.dtype, device=source._offsets.device)
    if packed_sizes == source._packed_sizes or (
        not _is_fake_tensor(source._offsets)
        and source._offsets.numel() == lengths_tensor.numel() + 1
        and torch.equal(lengths_tensor, source._offsets[1:] - source._offsets[:-1])
    ):
        out_offsets = source._offsets
    else:
        out_offsets = torch.empty(
            (lengths_tensor.numel() + 1,), dtype=source._offsets.dtype, device=source._offsets.device
        )
        out_offsets[0] = 0
        if lengths_tensor.numel() > 0:
            out_offsets[1:] = torch.cumsum(lengths_tensor, dim=0)

    return _packed_with_shape(
        source,
        out_values,
        out_physical_shape,
        out_logical,
        offsets=out_offsets,
        permutation=tuple(range(rank)),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        raw_output=raw_output,
    )


# ---------------------------------------------------------------------------
# Softmax / log_softmax — operate on packed _values
# ---------------------------------------------------------------------------


def _binary_unwrap_handler(func, args, kwargs, *, tensor_slots=(0, 1)):
    r"""Align a backward kernel's tensor inputs in one packed coordinate system."""
    from .nested_tensor import NestedTensor

    sources = [args[index] for index in tensor_slots if isinstance(args[index], NestedTensor)]
    if not sources:
        return func(*args, **kwargs)
    if len(sources) == 2 and not sources[0]._has_same_layout(sources[1]):
        return per_element_fallback(func, args, kwargs)
    ref = sources[0]
    values = list(args)
    if func in (aten.hardtanh_backward.default, aten.elu_backward.default) and len(sources) == 1:
        left, right = (values[index] for index in tensor_slots)
        other = right if isinstance(left, NestedTensor) else left
        rank = ref._physical_shape.size(1)
        if isinstance(other, Tensor) and 0 < other.dim() <= rank:
            other = other.reshape((1,) * (rank - other.dim()) + tuple(other.shape))
            # A shared dense operand broadcasts as a whole into each sample.
            # Give both operands real domains before the joint packed resolver
            # chooses the native kernel's output coordinates.
            other = other.to(device=ref.device)
            batched = other.unsqueeze(_get_batch_dim(ref)).expand(ref._logical_shape_from_physical_dims(other.shape))
            aligned = _pack_uniform_logical_dense(ref, batched)
            operands = (ref, aligned) if isinstance(left, NestedTensor) else (aligned, ref)
            singleton = tuple(statically_known_true(other.shape[axis] == 1) for axis in ref._ragged_dims)
            nonsingleton = tuple(statically_known_true(other.shape[axis] != 1) for axis in ref._ragged_dims)
            if all(singleton) or all(nonsingleton):
                target, source = (ref, aligned) if all(singleton) else (aligned, ref)
                source_values = _broadcast_nested_to_values(target, source, allow_target_static_broadcast=True)
                if source_values is not None:
                    pair = (
                        (target.values(), source_values) if operands[0] is target else (source_values, target.values())
                    )
                    values[tensor_slots[0]], values[tensor_slots[1]] = pair
                    result = func(*values, **kwargs)
                    if result.shape[1:] == target._packed_values.shape[1:]:
                        return target._packed_like_unchecked(result)
                    return _packed_with_static_tail_from_values(target, result)

            def apply(left, right):
                packed = list(args)
                packed[tensor_slots[0]], packed[tensor_slots[1]] = left, right
                return func(*packed, **kwargs)

            return _binary_op_maybe_tensor(*operands, apply, _native_owner=True)
    for index in tensor_slots:
        resolved = _resolve_ternary_other(ref, values[index])
        if resolved is _UNRESOLVED:
            return per_element_fallback(func, args, kwargs)
        values[index] = resolved
    return ref._packed_like_unchecked(func(*values, **kwargs))


def _packed_varying_softmax_group_indices(
    source: NestedTensor,
    target_dim: int,
    *,
    device: torch.device,
) -> tuple[Tensor, int] | None:
    r"""Build compact group indices for a softmax over one varying dimension.

    Groups are laid out independently for each element using that element's
    actual non-target varying sizes.  This avoids allocating the batch-wide
    Cartesian product of global maxima for sparse or anti-correlated shapes.
    """
    element_shapes = source._element_shapes
    if element_shapes is None:
        # Tensor-backed layouts carry no Python shape caches: the rows of one softmax group share every
        # packed coordinate but ``target_dim``, so the metadata tensors alone describe the grouping. An
        # element with an empty target extent owns no packed row and must not claim group ids either.
        if _is_fake_tensor(source._physical_shape) and not _is_compiling():
            return None
        counts = _packed_ragged_group_counts(source, target_dim) * (source._physical_shape[:, target_dim] > 0)
        group_idx = _packed_ragged_group_indices(source, target_dim, counts, device=device)
        if target_dim == source._varying_dims[-1]:
            # Reducing the innermost ragged level groups the packed rows by the level above it.
            return group_idx, source._ragged_level_offsets(-1).numel() - 1
        # The group total is data dependent for any other level; the packed row count bounds it, so the
        # segment buffers keep a symbolic extent instead of binding an unbacked one under compile.
        group_count = source.values().shape[0] if _is_compiling() else int(counts.sum())
        return group_idx, group_count

    batch_idx, local_idx = source._packed_batch_local_indices(device=device, dtype=torch.long)
    varying_coords = source._packed_varying_coords(batch_idx, local_idx, device=device, dtype=torch.long)
    excluded = tuple(
        (physical_dim, coord)
        for physical_dim, coord in zip(source._varying_dims, varying_coords)
        if physical_dim != target_dim
    )
    group_offsets = [0]
    for shape in element_shapes:
        target_size = int(shape[target_dim])
        group_count = math.prod(int(shape[physical_dim]) for physical_dim, _ in excluded)
        group_offsets.append(group_offsets[-1] + (group_count if target_size > 0 else 0))

    offsets = torch.tensor(group_offsets[:-1], dtype=batch_idx.dtype, device=batch_idx.device)
    local_group_idx = torch.zeros_like(batch_idx)
    if excluded:
        per_element_radices = torch.tensor(
            [[int(shape[physical_dim]) for physical_dim, _ in excluded] for shape in element_shapes],
            dtype=batch_idx.dtype,
            device=batch_idx.device,
        )
        for index, (_, coord) in enumerate(excluded):
            radix = per_element_radices[:, index].index_select(0, batch_idx)
            local_group_idx = local_group_idx * radix + coord

    return offsets.index_select(0, batch_idx) + local_group_idx, group_offsets[-1]


def _packed_varying_softmax(
    source: NestedTensor,
    target_dim: int,
    *,
    log: bool,
    half_to_float: bool,
) -> NestedTensor | None:
    r"""Apply softmax over one varying dimension without padding or unpacking."""
    varying_dims = source._varying_dims
    if target_dim not in varying_dims:
        return None

    source_values = source.values()
    values = (
        source_values.float()
        if half_to_float or source_values.dtype in (torch.float16, torch.bfloat16)
        else source_values
    )
    if statically_known_true(values.numel() == 0):
        return source._packed_like_unchecked(values if half_to_float else source_values)

    groups = _packed_varying_softmax_group_indices(source, target_dim, device=values.device)
    if groups is None:
        return None
    group_idx, group_count = groups

    tail_rank = values.dim() - 1
    scatter_idx = group_idx.reshape(-1, *([1] * tail_rank)).expand_as(values)
    group_shape = (group_count, *values.shape[1:])
    maxima = values.new_full(group_shape, float("-inf"))
    maxima = maxima.scatter_reduce(0, scatter_idx, values, "amax", include_self=False)
    shifted = values - maxima.index_select(0, group_idx)
    exponentials = shifted.exp()
    sums = values.new_zeros(group_shape).index_add(0, group_idx, exponentials)
    gathered_sums = sums.index_select(0, group_idx)
    out_values = shifted - gathered_sums.log() if log else exponentials / gathered_sums
    if not half_to_float and out_values.dtype != source_values.dtype:
        out_values = out_values.to(dtype=source_values.dtype)
    return source._packed_like_unchecked(out_values)


def _softmax_handler(func, args, kwargs):
    r"""Dispatch handler for softmax/log_softmax that translates the dim argument."""
    source = args[0]
    dim_adj = _translate_dim(source, args[1])
    half_to_float = bool(args[2]) if len(args) > 2 else bool(kwargs.get("half_to_float", False))
    values_dim = _physical_to_values_dim(source, dim_adj)
    if values_dim is None:
        square = _packed_square_softmax(
            source,
            dim_adj,
            log=func is aten._log_softmax.default,
            half_to_float=half_to_float,
        )
        if square is not None:
            return square
        varying = _packed_varying_softmax(
            source,
            dim_adj,
            log=func is aten._log_softmax.default,
            half_to_float=half_to_float,
        )
        if varying is not None:
            return varying
        return _apply_per_element_nested(source, lambda t: func(t, dim_adj, *args[2:], **kwargs))
    return source._packed_like_unchecked(func(source.values(), values_dim, *args[2:], **kwargs))


# ---------------------------------------------------------------------------
# Sorting / cumulative / reordering ops.
# Fast path: N-D packing with non-ragged target dims (operate on _values).
# Fallback: 1-D packing or ragged dim -> per-element path.
# ---------------------------------------------------------------------------


def _packed_static_dim(source: NestedTensor, dim_adj: int) -> int | None:
    r"""Return the packed axis for a static per-element dim, or None when it is ragged.

    A per-element dim is only its own packed axis when the packed permutation is the identity,
    so every handler that runs a dense kernel on ``_values`` has to map through the layout
    rather than reusing ``dim_adj``. The ragged dims collapse into packed axis 0 and get None;
    :func:`_has_single_packed_ragged_dim` decides whether the segmented path may claim them.
    """
    try:
        return _physical_to_values_dim(source, dim_adj)
    except (IndexError, RuntimeError):
        return None


def _sort_like_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether sort/argsort/topk stay on packed compile-safe paths."""
    source = args[0]
    kw_dim = kwargs.get("dim", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            return False
        dim = args[1]
    else:
        dim = -1 if kw_dim is _MISSING else kw_dim
    try:
        dim_adj = _translate_dim(source, dim)
    except (TypeError, ValueError, IndexError):
        return False
    return _packed_static_dim(source, dim_adj) is not None or _has_single_packed_ragged_dim(source, dim_adj)


def _cumulative_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether cumulative ops stay on packed compile-safe paths."""
    source = args[0]
    kw_dim = kwargs.get("dim", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            return False
        dim = args[1]
    else:
        if kw_dim is _MISSING:
            return False
        dim = kw_dim
    try:
        dim_adj = _translate_dim(source, dim)
    except (TypeError, ValueError, IndexError):
        return False
    # The ragged path is a data-dependent log-step loop, so only the static path may compile.
    return _packed_static_dim(source, dim_adj) is not None


def _cumsum_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether cumsum stays on packed compile-safe paths."""
    source = args[0]
    kw_dim = kwargs.get("dim", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            return False
        dim = args[1]
    else:
        if kw_dim is _MISSING:
            return False
        dim = kw_dim
    try:
        dim_adj = _translate_dim(source, dim)
    except (TypeError, ValueError, IndexError):
        return False
    return _packed_static_dim(source, dim_adj) is not None or _has_single_packed_ragged_dim(source, dim_adj)


def _segmented_cumsum_values(source: NestedTensor, *extra_args, **kwargs) -> Tensor:
    r"""Compute native sample-local cumsums without cancellation between samples."""
    from .segmented import segmented_cumsum

    values = source.values()
    dtype = aten.cumsum.default(values[:0], 0, *extra_args, **kwargs).dtype
    return segmented_cumsum(values.to(dtype=dtype), source._offsets.to(dtype=torch.long))


def _cumprod_result_dtype(values_dtype: torch.dtype, dtype: torch.dtype | None) -> torch.dtype:
    r"""Return the dtype in which native per-segment cumprod must accumulate."""
    if dtype is not None:
        return dtype
    if values_dtype.is_floating_point or values_dtype.is_complex:
        return values_dtype
    # aten.cumprod promotes integral and boolean inputs when dtype is omitted.
    return torch.int64


def _flip_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether flip stays on packed compile-safe paths."""
    source = args[0]
    kw_dims = kwargs.get("dims", _MISSING)
    if len(args) > 1:
        if kw_dims is not _MISSING:
            return False
        dims = args[1]
    else:
        dims = () if kw_dims is _MISSING else kw_dims
    if isinstance(dims, int):
        dims = (dims,)
    try:
        dims_adj = tuple(_translate_dim(source, dim) for dim in dims)
    except (TypeError, ValueError, IndexError):
        return False
    varying_dims = tuple(dim for dim in dims_adj if dim in source._varying_dims)
    if not varying_dims:
        return source.values().dim() > 1 and all(dim in source._static_dims for dim in dims_adj)
    # A single packed ragged dim flips through tensor-only index arithmetic on the offsets.
    return (
        len(set(varying_dims)) == 1
        and _has_single_packed_ragged_dim(source, varying_dims[0])
        and all(dim in source._static_dims or dim == varying_dims[0] for dim in dims_adj)
    )


def _topk_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether topk stays on packed compile-safe paths."""
    source = args[0]
    kw_dim = kwargs.get("dim", _MISSING)
    if len(args) > 2:
        if kw_dim is not _MISSING:
            return False
        dim = args[2]
    else:
        dim = -1 if kw_dim is _MISSING else kw_dim
    try:
        dim_adj = _translate_dim(source, dim)
        values_dim = _physical_to_values_dim(source, dim_adj)
    except (TypeError, ValueError, IndexError):
        return False
    return source._ragged_rank <= 1 and values_dim is not None


@NestedTensorAtenRegistry.implement(
    aten.argsort.default,
    compile_safe=True,
    compile_guard=_sort_like_compile_safe,
)
@NestedTensorAtenRegistry.implement(
    aten.argsort.stable,
    compile_safe=True,
    compile_guard=_sort_like_compile_safe,
)
def argsort(func, args, kwargs):
    r"""Return sort indices along a non-ragged dim by operating on packed _values."""
    source = args[0]
    stable_overload = func is aten.argsort.stable
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_descending = kwargs.pop("descending", _MISSING)
    kw_stable = kwargs.pop("stable", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError("argsort() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        dim = -1 if kw_dim is _MISSING else kw_dim
    if len(args) > 2:
        if kw_descending is not _MISSING:
            raise TypeError("argsort() got multiple values for argument 'descending'")
        descending = args[2]
    else:
        descending = False if kw_descending is _MISSING else kw_descending
    if len(args) > 3:
        if kw_stable is not _MISSING:
            raise TypeError("argsort() got multiple values for argument 'stable'")
        stable = args[3]
    else:
        if kw_stable is _MISSING:
            stable = True if stable_overload else None
        else:
            stable = kw_stable

    def _call_argsort(tensor: Tensor, dim_value: int):
        if stable_overload or stable is not None:
            return torch.ops.aten.argsort.stable(
                tensor, stable=bool(stable), dim=dim_value, descending=descending, **kwargs
            )
        return func(tensor, dim_value, descending, **kwargs)

    dim_adj = _translate_dim(source, dim)
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        return source._packed_like_unchecked(_call_argsort(source.values(), values_dim))
    if _has_single_packed_ragged_dim(source, dim_adj):
        # Sort the packed values in place of a padded rectangle; see ``sort`` below for detail.
        from .segmented import segmented_sort_perm

        _, local = segmented_sort_perm(
            source.values(),
            source._offsets,
            source.packed_batch_indices(),
            descending=descending,
        )
        return source._packed_like_unchecked(local)
    if stable_overload or stable is not None:
        return per_element_fallback(
            torch.ops.aten.argsort.stable,
            (source,),
            {"stable": bool(stable), "dim": dim_adj, "descending": descending, **kwargs},
        )
    return per_element_fallback(func, (source, dim_adj, descending), kwargs)


@NestedTensorAtenRegistry.implement(
    aten.cumsum.default,
    compile_safe=True,
    compile_guard=_cumsum_compile_safe,
)
@NestedTensorAtenRegistry.implement(
    aten.cumprod.default,
    compile_safe=True,
    compile_guard=_cumsum_compile_safe,
)
@NestedTensorAtenRegistry.implement(
    aten.logcumsumexp.default,
    compile_safe=True,
    compile_guard=_cumulative_compile_safe,
)
def cumulative(func, args, kwargs):
    r"""Apply cumulative ops on packed _values when the target dim is static."""
    source = args[0]
    kw_dim = kwargs.pop("dim", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError(f"{func._schema.name.split('::')[-1]}() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        if kw_dim is _MISSING:
            raise TypeError(f"{func._schema.name.split('::')[-1]}() missing required argument 'dim'")
        dim = kw_dim
    dim_adj = _translate_dim(source, dim)
    extra_args = args[2:] if len(args) > 2 else ()
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        return source._packed_like_unchecked(func(source.values(), values_dim, *extra_args, **kwargs))
    if _has_single_packed_ragged_dim(source, dim_adj):
        if func is aten.cumsum.default:
            return source._packed_like_unchecked(_segmented_cumsum_values(source, *extra_args, **kwargs))
        # cumsum returned above through its own packed path; only cumprod and logcumsumexp
        # arrive here. Neither has a usable inverse, so they need a real segmented scan rather
        # than the global-scan-and-correct trick cumsum uses.
        dtype = kwargs.pop("dtype", None)
        # Both schemas end at ``dtype``, which is keyword-only, so nothing else should arrive.
        # Refuse rather than drop, so a schema change surfaces here instead of silently.
        if extra_args or kwargs:
            raise TypeError(
                f"{func._schema.name.split('::')[-1]}() got unexpected arguments {extra_args!r}, {kwargs!r}"
            )
        if func is aten.cumprod.default:
            from .segmented import segmented_cumprod

            result_dtype = _cumprod_result_dtype(source.values().dtype, dtype)
            # Cast before accumulating, not after: that is the dense op's contract, and the two
            # orders are not numerically equivalent.
            values = source.values().to(result_dtype)
            return source._packed_like_unchecked(segmented_cumprod(values, source._offsets))
        if _is_compiling():
            _compile_unsupported(
                f"{func._schema.name.split('::')[-1]}",
                "ragged-dimension cumulative ops are eager-only under compile",
            )
        from .segmented import segmented_scan

        result_dtype = source.values().dtype if dtype is None else dtype
        scanned = segmented_scan(source.values().to(result_dtype), source.packed_batch_indices(), torch.logaddexp)
        return source._packed_like_unchecked(scanned)
    return per_element_fallback(func, (source, dim_adj, *extra_args), kwargs)


@NestedTensorAtenRegistry.implement(aten.dropout.default, compile_safe=True)
def dropout(func, args, kwargs):
    r"""Apply aten dropout on packed values, preserving eval-mode identity."""
    source = args[0]
    p = args[1] if len(args) > 1 else kwargs.get("p", 0.5)
    train = args[2] if len(args) > 2 else kwargs.get("train", True)
    if (not bool(train)) or float(p) == 0:
        return source
    return source._packed_like_unchecked(func(source.values(), *args[1:], **kwargs))


@NestedTensorAtenRegistry.implement(
    aten.cummax.default,
    compile_safe=True,
    compile_guard=_cumulative_compile_safe,
)
@NestedTensorAtenRegistry.implement(
    aten.cummin.default,
    compile_safe=True,
    compile_guard=_cumulative_compile_safe,
)
def cumulative_pair(func, args, kwargs):
    r"""Apply cumulative pair ops (cummax/cummin) on packed _values."""
    source = args[0]
    kw_dim = kwargs.pop("dim", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError(f"{func._schema.name.split('::')[-1]}() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        if kw_dim is _MISSING:
            raise TypeError(f"{func._schema.name.split('::')[-1]}() missing required argument 'dim'")
        dim = kw_dim
    dim_adj = _translate_dim(source, dim)
    if source.values().numel() == 0 and source.values().dtype.is_complex:
        return source._packed_like_unchecked(source.values().clone()), source._packed_like_unchecked(
            torch.empty_like(source.values(), dtype=torch.long)
        )
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        vals, idxs = func(source.values(), values_dim, **kwargs)
        return source._packed_like_unchecked(vals), source._packed_like_unchecked(idxs)
    if _has_single_packed_ragged_dim(source, dim_adj):
        if _is_compiling():
            _compile_unsupported(
                f"{func._schema.name.split('::')[-1]}",
                "ragged-dimension cumulative ops are eager-only under compile",
            )
        from .segmented import segmented_arg_scan

        if kwargs:
            # aten.cummax/cummin.default take no keyword arguments besides `dim` (already
            # popped above), so this should be unreachable; raise rather than drop silently.
            raise TypeError(f"{func._schema.name.split('::')[-1]}() got unexpected arguments {kwargs!r}")
        largest = func is aten.cummax.default
        values, indices = segmented_arg_scan(
            source.values(),
            source.packed_batch_indices(),
            source.packed_local_indices(device=source.values().device),
            largest=largest,
        )
        return source._packed_like_unchecked(values), source._packed_like_unchecked(indices)
    return per_element_fallback(func, (source, dim_adj), kwargs)


@NestedTensorAtenRegistry.implement(
    aten.flip.default,
    compile_safe=True,
    compile_guard=_flip_compile_safe,
)
def flip(func, args, kwargs):
    r"""Flip packed values when the requested dims have packed row/tail semantics."""
    source = args[0]
    kw_dims = kwargs.pop("dims", _MISSING)
    if len(args) > 1:
        if kw_dims is not _MISSING:
            raise TypeError("flip() got multiple values for argument 'dims'")
        dims = args[1]
    else:
        dims = () if kw_dims is _MISSING else kw_dims
    if isinstance(dims, int):
        dims = (dims,)
    dims_adj = tuple(_translate_dim(source, dim) for dim in dims)
    varying_dims = tuple(dim for dim in dims_adj if dim in source._varying_dims)
    static_dims = tuple(dim for dim in dims_adj if dim in source._static_dims)
    if len(varying_dims) == 0 and all(dim in source._static_dims for dim in dims_adj):
        packed_dims = tuple(source._static_dims.index(dim) + 1 for dim in static_dims)
        return source._packed_like_unchecked(func(source.values(), packed_dims, **kwargs))
    if len(set(varying_dims)) == 1 and _has_single_packed_ragged_dim(source, varying_dims[0]):
        values = source.values()
        offsets = source.ragged_level_offsets(0, device=values.device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        batch_idx = source.packed_batch_indices(device=values.device)
        local_idx = source.packed_local_indices(device=values.device)
        gather = offsets[batch_idx] + lengths[batch_idx] - 1 - local_idx
        out_values = values.index_select(0, gather)
        if static_dims:
            packed_dims = tuple(source._static_dims.index(dim) + 1 for dim in static_dims)
            out_values = func(out_values, packed_dims, **kwargs)
        return source._packed_like_unchecked(out_values)
    return per_element_fallback(func, (source, dims_adj), kwargs)


@NestedTensorAtenRegistry.implement(aten.roll.default, compile_safe=True)
def roll(func, args, kwargs):
    r"""Roll packed sample coordinates without crossing ragged boundaries."""
    source = args[0]
    kw_shifts = kwargs.pop("shifts", _MISSING)
    kw_dims = kwargs.pop("dims", _MISSING)
    if len(args) > 1:
        if kw_shifts is not _MISSING:
            raise TypeError("roll() got multiple values for argument 'shifts'")
        shifts = args[1]
    else:
        if kw_shifts is _MISSING:
            raise TypeError("roll() missing required argument 'shifts'")
        shifts = kw_shifts
    if len(args) > 2:
        if kw_dims is not _MISSING:
            raise TypeError("roll() got multiple values for argument 'dims'")
        dims = args[2]
    else:
        dims = () if kw_dims is _MISSING else kw_dims
    if isinstance(shifts, (int, torch.SymInt)):
        shifts = [shifts]
    else:
        shifts = list(shifts)

    if isinstance(dims, (int, torch.SymInt)):
        dims = (dims,)
    else:
        dims = tuple(dims)

    from .torch_functions import _packed_roll

    return _packed_roll(source, shifts, dims)


@NestedTensorAtenRegistry.implement(aten.rot90.default, compile_safe=True)
def rot90(func, args, kwargs):
    r"""Rotate logical sample axes while preserving packed coordinate semantics."""
    source = args[0]
    kw_k = kwargs.pop("k", _MISSING)
    kw_dims = kwargs.pop("dims", _MISSING)
    if len(args) > 1:
        if kw_k is not _MISSING:
            raise TypeError("rot90() got multiple values for argument 'k'")
        k = args[1]
    else:
        k = 1 if kw_k is _MISSING else kw_k
    if len(args) > 2:
        if kw_dims is not _MISSING:
            raise TypeError("rot90() got multiple values for argument 'dims'")
        dims = args[2]
    else:
        dims = (0, 1) if kw_dims is _MISSING else kw_dims

    dims = tuple(dims)
    if len(dims) != 2:
        raise ValueError("rot90 dims must be a sequence of two dimensions.")

    from .torch_functions import _packed_rot90

    return _packed_rot90(source, k, dims)


@NestedTensorAtenRegistry.implement(aten.searchsorted.Tensor)
def searchsorted_tensor(func, args, kwargs):
    r"""Apply searchsorted with packed fastpaths for supported NestedTensor layouts."""
    from .nested_tensor import NestedTensor

    sorted_sequence, values = args[0], args[1]

    out_int32 = kwargs.pop("out_int32", False)
    right = kwargs.pop("right", False)
    side = kwargs.pop("side", None)
    sorter = kwargs.pop("sorter", None)
    sorted_is_nt = isinstance(sorted_sequence, NestedTensor)
    values_is_nt = isinstance(values, NestedTensor)
    sorter_is_nt = isinstance(sorter, NestedTensor)

    if sorter_is_nt and not sorted_is_nt:
        raise TypeError("searchsorted: NestedTensor sorter requires sorted_sequence to be a NestedTensor.")

    if sorted_is_nt and values_is_nt:
        if _batch_size(sorted_sequence) != _batch_size(values):
            raise ValueError(
                "searchsorted: NestedTensor batch length mismatch between sorted_sequence and values: "
                f"sorted_sequence={_batch_size(sorted_sequence)}, values={_batch_size(values)}"
            )
        offsets_match = (
            sorted_sequence.values().dim() >= 2
            and values.values().dim() >= 2
            and _offsets_match_identity_if_fake(sorted_sequence._offsets, values._offsets)
        )

        if offsets_match:
            sorter_ok = sorter is None
            sorter_values = None
            if sorter_is_nt:
                if _batch_size(sorter) != _batch_size(sorted_sequence):
                    raise ValueError(
                        "searchsorted: NestedTensor batch length mismatch between sorted_sequence and sorter: "
                        f"sorted_sequence={_batch_size(sorted_sequence)}, sorter={_batch_size(sorter)}"
                    )
                sorter_ok = _offsets_match_identity_if_fake(sorted_sequence._offsets, sorter._offsets)
                if sorter_ok:
                    sorter_values = sorter.values()
            elif isinstance(sorter, Tensor):
                sorter_ok = True
                sorter_values = sorter
            else:
                sorter_ok = False
            if sorter_ok:
                out_values = func(
                    sorted_sequence.values(),
                    values.values(),
                    out_int32=out_int32,
                    right=right,
                    side=side,
                    sorter=sorter_values,
                    **kwargs,
                )
                return values._packed_like_unchecked(out_values)

        if sorter_is_nt:
            if _batch_size(sorter) != _batch_size(sorted_sequence):
                raise ValueError(
                    "searchsorted: NestedTensor batch length mismatch between sorted_sequence and sorter: "
                    f"sorted_sequence={_batch_size(sorted_sequence)}, sorter={_batch_size(sorter)}"
                )
            sorter_storage = sorter._storage
        elif sorter is None or isinstance(sorter, Tensor):
            sorter_storage = [sorter] * _batch_size(sorted_sequence)
        else:
            raise TypeError("searchsorted: sorter must be Tensor, NestedTensor, or None.")
        results = [
            torch.searchsorted(
                s,
                v,
                out_int32=out_int32,
                right=right,
                side=side,
                sorter=sort_i,
                **kwargs,
            )
            for s, v, sort_i in zip(sorted_sequence._storage, values._storage, sorter_storage)
        ]
        return type(values)(results, **values._meta())

    if values_is_nt:
        if sorter_is_nt:
            raise TypeError(
                "searchsorted: NestedTensor sorter is only supported when sorted_sequence is a NestedTensor."
            )
        if (
            isinstance(sorted_sequence, Tensor)
            and sorted_sequence.dim() <= 1
            and (sorter is None or isinstance(sorter, Tensor))
        ):
            out_values = func(
                sorted_sequence,
                values.values(),
                out_int32=out_int32,
                right=right,
                side=side,
                sorter=sorter,
                **kwargs,
            )
            return values._packed_like_unchecked(out_values)

        results = [
            torch.searchsorted(
                sorted_sequence,
                v,
                out_int32=out_int32,
                right=right,
                side=side,
                sorter=sorter,
                **kwargs,
            )
            for v in values._storage
        ]
        return type(values)(results, **values._meta())

    if sorted_is_nt:
        if sorter_is_nt:
            if _batch_size(sorter) != _batch_size(sorted_sequence):
                raise ValueError(
                    "searchsorted: NestedTensor batch length mismatch between sorted_sequence and sorter: "
                    f"sorted_sequence={_batch_size(sorted_sequence)}, sorter={_batch_size(sorter)}"
                )
            sorter_storage = sorter._storage
        elif sorter is None or isinstance(sorter, Tensor):
            sorter_storage = [sorter] * _batch_size(sorted_sequence)
        else:
            raise TypeError("searchsorted: sorter must be Tensor, NestedTensor, or None.")
        results = [
            torch.searchsorted(
                s,
                values,
                out_int32=out_int32,
                right=right,
                side=side,
                sorter=sort_i,
                **kwargs,
            )
            for s, sort_i in zip(sorted_sequence._storage, sorter_storage)
        ]
        return type(sorted_sequence)(results, **sorted_sequence._meta())

    raise RuntimeError(
        "searchsorted: reached NestedTensor aten handler with neither sorted_sequence nor values as NestedTensor."
    )


@NestedTensorAtenRegistry.implement(
    aten.sort.default,
    compile_safe=True,
    compile_guard=_sort_like_compile_safe,
)
@NestedTensorAtenRegistry.implement(
    aten.sort.stable,
    compile_safe=True,
    compile_guard=_sort_like_compile_safe,
)
def sort(func, args, kwargs):
    r"""Sort along a non-ragged dim by operating directly on packed _values."""
    source = args[0]
    stable_overload = func is aten.sort.stable
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_descending = kwargs.pop("descending", _MISSING)
    kw_stable = kwargs.pop("stable", _MISSING)
    if len(args) > 1:
        if kw_dim is not _MISSING:
            raise TypeError("sort() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        dim = -1 if kw_dim is _MISSING else kw_dim
    if len(args) > 2:
        if kw_descending is not _MISSING:
            raise TypeError("sort() got multiple values for argument 'descending'")
        descending = args[2]
    else:
        descending = False if kw_descending is _MISSING else kw_descending
    if len(args) > 3:
        if kw_stable is not _MISSING:
            raise TypeError("sort() got multiple values for argument 'stable'")
        stable = args[3]
    else:
        if kw_stable is _MISSING:
            stable = True if stable_overload else None
        else:
            stable = kw_stable

    def _call_sort(tensor: Tensor, dim_value: int):
        if stable_overload or stable is not None:
            return torch.ops.aten.sort.stable(tensor, stable=stable, dim=dim_value, descending=descending, **kwargs)
        return func(tensor, dim_value, descending, **kwargs)

    dim_adj = _translate_dim(source, dim)
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        vals, idxs = _call_sort(source.values(), values_dim)
        return source._packed_like_unchecked(vals), source._packed_like_unchecked(idxs)
    if _has_single_packed_ragged_dim(source, dim_adj):
        # Sort the packed values in place of a padded rectangle. The segmented permutation is
        # stable, which is what the ``stable=True`` overload asks for and is harmless otherwise.
        from .segmented import segmented_sort_perm

        perm, local = segmented_sort_perm(
            source.values(),
            source._offsets,
            source.packed_batch_indices(),
            descending=descending,
        )
        return source._packed_like_unchecked(torch.gather(source.values(), 0, perm)), source._packed_like_unchecked(
            local
        )
    if stable_overload or stable is not None:
        return per_element_fallback(
            torch.ops.aten.sort.stable,
            (source,),
            {"stable": stable, "dim": dim_adj, "descending": descending, **kwargs},
        )
    return per_element_fallback(func, (source, dim_adj, descending), kwargs)


@NestedTensorAtenRegistry.implement(
    aten.topk.default,
    compile_safe=True,
    compile_guard=_topk_compile_safe,
)
def topk(func, args, kwargs):
    r"""Compute top-k along a non-ragged dim by operating on packed _values."""
    source = args[0]
    kw_k = kwargs.pop("k", _MISSING)
    kw_dim = kwargs.pop("dim", _MISSING)
    kw_largest = kwargs.pop("largest", _MISSING)
    kw_sorted = kwargs.pop("sorted", _MISSING)
    if len(args) > 1:
        if kw_k is not _MISSING:
            raise TypeError("topk() got multiple values for argument 'k'")
        k = args[1]
    else:
        if kw_k is _MISSING:
            raise TypeError("topk() missing required argument 'k'")
        k = kw_k
    if len(args) > 2:
        if kw_dim is not _MISSING:
            raise TypeError("topk() got multiple values for argument 'dim'")
        dim = args[2]
    else:
        dim = -1 if kw_dim is _MISSING else kw_dim
    if len(args) > 3:
        if kw_largest is not _MISSING:
            raise TypeError("topk() got multiple values for argument 'largest'")
        largest = args[3]
    else:
        largest = True if kw_largest is _MISSING else kw_largest
    if len(args) > 4:
        if kw_sorted is not _MISSING:
            raise TypeError("topk() got multiple values for argument 'sorted'")
        sorted_output = args[4]
    else:
        sorted_output = True if kw_sorted is _MISSING else kw_sorted
    dim_adj = _translate_dim(source, dim)
    if source._ragged_rank > 1:
        # Multiple ragged levels collapse into one packed dim in ``_values``; take top-k per element instead.
        return per_element_fallback(func, (source, k, dim_adj, largest, sorted_output), kwargs)
    values_dim = _packed_static_dim(source, dim_adj)
    if values_dim is not None:
        vals, idxs = func(source.values(), k, values_dim, largest, sorted_output, **kwargs)
        return (
            _packed_new_dim_size(source, vals, dim_adj, k),
            _packed_new_dim_size(source, idxs, dim_adj, k),
        )
    if _has_single_packed_ragged_dim(source, dim_adj):
        # Sort the packed segments instead of padding to a rectangle, then keep the first k of
        # each. k is checked against the shortest segment because a per-segment k has no dense
        # meaning. ``topk`` stays eager-only under compile (see ``_topk_compile_safe``) because
        # that check is data-dependent.
        from .segmented import segmented_sort_perm

        offsets = source._offsets.to(device=source.values().device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        k_value = int(k)
        if lengths.numel() > 0 and not (_is_compiling() or _is_fake_tensor(source.values())):
            shortest = int(lengths.min())
            if k_value > shortest:
                raise RuntimeError(f"selected index k out of range: k={k_value} exceeds shortest segment {shortest}")

        perm, local = segmented_sort_perm(
            source.values(), source._offsets, source.packed_batch_indices(), descending=largest
        )
        # Every output segment now has the uniform width k. Selecting the survivors by their
        # offsets keeps the output shape a function of k alone; a boolean mask over the sorted
        # rows would instead make it depend on the data, which no graph can trace.
        keep = (offsets[:-1].view(-1, 1) + torch.arange(k_value, device=perm.device)).reshape(-1)
        return (
            _packed_new_ragged_size(
                source, torch.gather(source.values(), 0, perm).index_select(0, keep), dim_adj, k_value
            ),
            _packed_new_ragged_size(source, local.index_select(0, keep), dim_adj, k_value),
        )
    return per_element_fallback(func, (source, k, dim_adj, largest, sorted_output), kwargs)


# ---------------------------------------------------------------------------
# Structured / shape-changing ops
# ---------------------------------------------------------------------------


@NestedTensorAtenRegistry.implement(aten.is_same_size.default, compile_safe=True)
def is_same_size(func, args, kwargs):
    r"""Compare the complete element geometry rather than a list of booleans."""
    from .nested_tensor import NestedTensor

    left, right = args
    if isinstance(left, NestedTensor) and isinstance(right, NestedTensor):
        return left.shape == right.shape and (
            left._physical_shape is right._physical_shape or torch.equal(left._physical_shape, right._physical_shape)
        )
    return left.shape == right.shape


@NestedTensorAtenRegistry.implement(aten._unsafe_view.default, compile_safe=True)
def unsafe_view(func, args, kwargs):
    r"""Preserve packed geometry in AOT's shape-preserving output alias."""
    source = args[0]
    shape = args[1] if len(args) > 1 else kwargs["size"]
    if tuple(shape) != tuple(source._logical_shape):
        raise NotImplementedError("NestedTensor _unsafe_view requires an unchanged logical shape")
    return alias(aten.alias.default, (source,), {})


def _is_identity_as_strided(source, size, stride, storage_offset):
    return (
        tuple(size) == tuple(source._logical_shape)
        and tuple(stride) == source.stride()
        and (storage_offset is None or storage_offset == source.storage_offset())
    )


@NestedTensorFuncRegistry.implement(torch.as_strided, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.Tensor.as_strided, compile_safe=True)
def public_as_strided(input, size, stride, storage_offset=None):
    r"""Use native alias autograd when logical geometry is unchanged."""
    with torch._C.DisableTorchFunctionSubclass():
        if _is_identity_as_strided(input, size, stride, storage_offset):
            return aten.alias.default(input)
        return aten.as_strided.default(input, size, stride, storage_offset)


@NestedTensorFuncRegistry.implement(aten.as_strided.default, compile_safe=True)
def public_as_strided_native(self, size, stride, storage_offset=None):
    return public_as_strided(self, size, stride, storage_offset)


@NestedTensorAtenRegistry.implement(aten.as_strided.default, compile_safe=True)
def as_strided(func, args, kwargs):
    r"""Preserve a logical identity view through native output alias replay."""
    source = args[0] if args else kwargs["self"]
    size = args[1] if len(args) > 1 else kwargs["size"]
    stride = args[2] if len(args) > 2 else kwargs["stride"]
    storage_offset = args[3] if len(args) > 3 else kwargs.get("storage_offset")
    if _is_identity_as_strided(source, size, stride, storage_offset):
        return alias(aten.alias.default, (source,), {})
    if _is_compiling() or _is_fake_tensor(source._physical_shape):
        _compile_unsupported("NestedTensor as_strided", "logical size, stride and storage offset must be unchanged")
    raise NotImplementedError("NestedTensor as_strided requires unchanged logical size, stride and storage offset")


@NestedTensorAtenRegistry.implement(aten.alias.default, compile_safe=True)
def alias(func, args, kwargs):
    r"""Create an alias of the NestedTensor sharing the same _values storage."""
    source = args[0]
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        values = func(source._packed_values, **kwargs)
    result = _native_view_result(source, source, values=values)
    return _native_alias_result(func, args, kwargs, result, native_ready=True)


@NestedTensorAtenRegistry.implement(aten.size.default, compile_safe=True)
def size(func, args, kwargs):
    r"""Expose logical wrapper sizes for native autograd metadata checks."""
    return list(args[0]._logical_shape)


@NestedTensorAtenRegistry.implement(aten._has_same_storage_numel.default, compile_safe=True)
def has_same_storage_numel(func, args, kwargs):
    r"""Compare numerical storage, excluding the logical wrapper's placeholder."""
    from .nested_tensor import NestedTensor

    left, right = args
    left = left._packed_values if isinstance(left, NestedTensor) else left
    right = right._packed_values if isinstance(right, NestedTensor) else right
    return func(left, right, **kwargs)


@NestedTensorAtenRegistry.implement(aten.clone.default, compile_safe=True)
def clone(func, args, kwargs):
    r"""Clone all internal tensors of a NestedTensor."""
    source = args[0]
    if source._is_pytree_placeholder:
        from .nested_tensor import _transform_placeholder

        return _transform_placeholder(source._transform_leaf, type(source))
    ragged_offsets = source._persistent_ragged_offsets()
    result = type(source)._from_packed_raw(
        source.values().clone(),
        source._offsets.clone(),
        source._physical_shape.clone(),
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=source._logical_shape,
        packed_sizes=source._packed_sizes,
        element_shapes=source._element_shapes,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
        ragged_offsets=tuple(level_offsets.clone() for level_offsets in ragged_offsets) if ragged_offsets else None,
        validate=False,
        logical_strides=source.stride(),
    )
    binding = vars(source).get("_compile_ragged_extents")
    if binding is not None:
        result._ragged_extents = binding
    result._exact_ragged_maxima = source._exact_ragged_maxima
    return source._inherit_tangent_metadata(result)


@NestedTensorAtenRegistry.implement(aten.constant_pad_nd.default)
def constant_pad_nd(func, args, kwargs):
    r"""Pad logical element dimensions, using packed values when their axes align."""
    source = args[0]
    pad = tuple(args[1])
    if len(pad) % 2 != 0:
        return per_element_fallback(func, args, kwargs)

    if len(pad) == 2:
        value = args[2] if len(args) > 2 else kwargs.get("value", 0)
        output = _constant_pad_packed_variable_last_dim(source, pad, value)
        if output is not None:
            return output

    padded_dims = len(pad) // 2
    rank = source._physical_shape.size(1)
    padded_axes = tuple(range(rank - padded_dims, rank))
    if padded_dims and source._static_dims[-padded_dims:] != padded_axes:
        return per_element_fallback(func, args, kwargs)

    out_values = func(source.values(), *args[1:], **kwargs)
    out_physical_shape = source._physical_shape.clone()
    for i in range(padded_dims):
        out_physical_shape[:, -(i + 1)] += pad[2 * i] + pad[2 * i + 1]
    out_logical = list(source._max_physical_dims())
    for i in range(padded_dims):
        out_logical[-(i + 1)] += int(pad[2 * i] + pad[2 * i + 1])
    return _packed_with_shape(
        source,
        out_values,
        out_physical_shape,
        source._logical_shape_from_physical_dims(out_logical),
        permutation=source._permutation,
    )


def _constant_pad_packed_variable_last_dim(source: NestedTensor, pad: tuple[int, int], value) -> NestedTensor | None:
    r"""Pad a packed ragged last physical dimension, adjusting only geometry for empty batches."""
    left, right = int(pad[0]), int(pad[1])
    if (left < 0 or right < 0) and _batch_size(source):
        return None
    if left == 0 and right == 0:
        return source.clone()

    rank = source._physical_shape.size(1)
    if rank < 1:
        return None
    target_dim = rank - 1
    if len(source._permutation) == 0 or int(source._permutation[0]) != target_dim:
        return None
    if source._varying_dims != (target_dim,):
        return None
    if source._element_shapes is not None and any(len(shape) != rank for shape in source._element_shapes):
        return None

    physical_extents = source._max_physical_dims()
    if left < 0 or right < 0:
        # Empty batches retain a logical width; positive padding cannot repair an invalid crop.
        torch._check(
            physical_extents[target_dim] + min(left, 0) + min(right, 0) >= 0,
            lambda: "narrow(): length must be non-negative.",
        )

    pad_width = left + right
    batch_steps = torch.arange(_batch_size(source) + 1, dtype=source._offsets.dtype, device=source._offsets.device)
    new_offsets = source._offsets + batch_steps * pad_width

    old_total = source.values().size(0)
    new_total = old_total + _batch_size(source) * pad_width
    output_values = source.values().new_full((new_total, *source.values().shape[1:]), value)
    batch_indices = source.packed_batch_indices(device=source.values().device)
    source_indices = torch.arange(old_total, device=source.values().device)
    destination_indices = source_indices + batch_indices * pad_width + left
    output_values.index_copy_(0, destination_indices, source.values())

    shape_tensor = source._physical_shape.clone()
    shape_tensor[:, target_dim] += pad_width
    element_shapes = None
    if source._element_shapes is not None:
        element_shapes = tuple(
            (*shape[:target_dim], shape[target_dim] + pad_width, *shape[target_dim + 1 :])
            for shape in source._element_shapes
        )
    if source._packed_sizes is not None:
        packed_sizes = tuple(int(size) + pad_width for size in source._packed_sizes)
    else:
        if _is_compiling() or _is_fake_tensor(source._offsets):
            _compile_unsupported(
                "aten.constant_pad_nd",
                "tensor-backed ragged padding metadata is not implemented",
            )
        packed_sizes = tuple(int(size) for size in (new_offsets[1:] - new_offsets[:-1]).tolist())

    outer_size = list(physical_extents)
    outer_size[-1] += pad_width
    return type(source)._from_packed_raw(
        output_values,
        new_offsets,
        shape_tensor,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=source._pin_memory,
        outer_size=source._logical_shape_from_physical_dims(outer_size),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        validate=False,
    )


@NestedTensorAtenRegistry.implement(aten.detach.default, compile_safe=True)
def detach(func, args, kwargs):
    r"""Detach all internal tensors from the computation graph."""
    source = args[0]
    # Dispatch runs below ADInplaceOrView. Restore only view bookkeeping for
    # this detach so the packed alias shares its storage's version counter.
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        values = source._packed_values.detach()
    # Integer geometry is immutable and has no derivative to detach.
    result = _native_view_result(source, source, values=values)
    return _native_alias_result(func, args, kwargs, result, native_ready=True)


@NestedTensorAtenRegistry.implement(aten.native_dropout.default)
def native_dropout(func, args, kwargs):
    r"""Apply native dropout per element, returning (output, mask) as NestedTensors."""
    source = args[0]
    cls = type(source)
    if _batch_size(source) == 0:
        empty = cls([], **source._meta())
        return empty, empty

    outputs = []
    masks = []
    for t in source._storage:
        out, mask = func(t, *args[1:], **kwargs)
        outputs.append(out)
        masks.append(mask)
    return cls(outputs, **source._meta()), cls(masks, **source._meta())


@NestedTensorAtenRegistry.implement(aten.to.dtype, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.to.device, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.to.other, compile_safe=True)
@NestedTensorAtenRegistry.implement(aten.to.dtype_layout, compile_safe=True)
def to(func, args, kwargs):
    r"""Convert packed values without rebuilding their logical axis order."""
    from .nested_tensor import NestedTensor

    source = args[0]
    values = source.values() if isinstance(source, NestedTensor) else source
    others = tuple(value.values() if isinstance(value, NestedTensor) else value for value in args[1:])
    options = {key: value.values() if isinstance(value, NestedTensor) else value for key, value in kwargs.items()}
    converted = func(values, *others, **options)
    if not isinstance(source, NestedTensor):
        return converted
    return source if converted is values else source.packed_like(converted)


@NestedTensorAtenRegistry.implement(aten._to_copy.default, compile_safe=True)
def to_copy(func, args, kwargs):
    r"""
    Copy _values to a new dtype/device while preserving metadata tensors.

    Note: memory_format is applied to the packed _values buffer, not per-element.
    For non-contiguous formats like channels_last, the result may not have
    meaningful per-element layout since _values is a concatenation of
    variable-length elements.
    """
    from .nested_tensor import NestedTensor

    source = args[0]
    # Offsets and _physical_shape stay on CPU — they are metadata, not compute tensors.
    values = func(source.values(), **kwargs)
    # A CUDA copy preserves packed geometry. The existing layout can therefore
    # be reused without rebuilding it through the validating public factory.
    # Keep pinned-memory and compiled paths on the general implementation.
    if (
        type(source) is NestedTensor
        and type(values) is Tensor
        and not _is_compiling()
        and _get_current_dispatch_mode() is None
        and not torch._is_functional_tensor(values)
        and not torch._C._are_functorch_transforms_active()
        and values.is_cuda
        and not source._pin_memory
    ):
        return source._packed_like_unchecked(values)
    return source.packed_like(values)


# ---------------------------------------------------------------------------
# Tensor creation ops — preserve packing layout with new _values
# See also torch_functions.py for torch-level empty_like/zeros_like/ones_like/full_like.
# ---------------------------------------------------------------------------


ATEN_CREATION_OPS = [
    aten.empty_like.default,
    aten.zeros_like.default,
    aten.ones_like.default,
    aten.full_like.default,
]


@NestedTensorAtenRegistry.implement(aten.new_empty_strided.default, compile_safe=True)
def new_empty_strided(func, args, kwargs):
    r"""Preserve ragged geometry when autograd allocates a matching gradient layout."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    source, size, stride = args[:3]
    if (
        len(size) == source.dim()
        and len(stride) == source.dim()
        and all(statically_known_true(a == b) for a, b in zip(size, source.shape))
        and all(statically_known_true(a == b) for a, b in zip(stride, source.stride()))
    ):
        return source.packed_like(aten.empty_like.default(source._packed_values, **kwargs))
    return func(source._packed_values, *args[1:], **kwargs)


def _creation_like_handler(func, args, kwargs):
    r"""Create packed values while deriving layout and pinning from the actual result."""
    source = args[0]
    return source.packed_like(func(source.values(), *args[1:], **kwargs))


# ---------------------------------------------------------------------------
# Ternary ops — where, addcmul, addcdiv, lerp.Tensor (3 NT tensor args)
# ---------------------------------------------------------------------------


def _ternary_per_element(func, args, kwargs, ref):
    r"""
    Replay a ternary op per element, giving each dense operand the slice that element meets.

    ``per_element_fallback`` substitutes elements for NestedTensors and passes every other
    argument through untouched, which for a dense operand carrying a batch axis hands the whole
    batch to every element and inflates the result's rank. Dense operands are aligned here the
    same way the packed resolver reads them, so the fallback answers what the packed path would.
    """
    from .nested_tensor import NestedTensor

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "aten_functions._ternary_per_element")
    if _is_compiling():
        _compile_unsupported(str(getattr(func, "_schema", func)), "would fall back to per-element eager execution")
    operands = [operand._unpack() if isinstance(operand, NestedTensor) else operand for operand in args[:3]]
    results = []
    for index, anchor in enumerate(ref._unpack()):
        elements = []
        for operand in operands:
            if isinstance(operand, tuple):
                elements.append(operand[index])
            elif isinstance(operand, Tensor):
                # Nothing aligns: hand the operand over untouched so the dense kernel reports
                # the mismatch in its own words rather than inventing a reading for it.
                aligned = _dense_operand_for_element(ref, operand, index, anchor)
                elements.append(operand if aligned is None else aligned)
            else:
                elements.append(operand)
        results.append(func(*elements, *args[3:], **kwargs))
    result_rank = results[0].dim()
    ragged_dims = tuple(
        sorted(
            {
                dim + result_rank - operand._physical_shape.size(1)
                for operand in args[:3]
                if isinstance(operand, NestedTensor)
                for dim in operand._varying_dims
            }
        )
    )
    return type(ref)(
        results,
        ragged_dims=ragged_dims,
        batch_first=ref.batch_first,
        padding_value=ref.padding_value,
        mask_value=ref.mask_value,
    )


def _ternary_handler(func, args, kwargs):
    r"""Dispatch handler for ternary ops (where, addcmul, etc.) on packed _values."""
    # Tensor clamp permits either bound to be absent; native dispatch has
    # already validated the arguments and only omits trailing None defaults.
    a, b, c = (*args[:3], None, None)[:3]
    from .nested_tensor import NestedTensor
    from .ops import _pointwise_tangent_frame

    sources = [x for x in (a, b, c) if isinstance(x, NestedTensor)]
    if not sources:
        return func(*args, **kwargs)
    # A predicate supplies coordinates, not numerical values. In particular,
    # native clamp backward must retain its data gradient's coordinate frame.
    values = (b, c) if func.overloadpacket is aten.where else (a, b, c)
    tangent_frame = _pointwise_tangent_frame(*values)
    value_sources = [x for x in values if isinstance(x, NestedTensor)]
    first_ref = sources[0]
    for other in sources[1:]:
        if _batch_size(other) != _batch_size(first_ref):
            raise ValueError(
                f"NestedTensor batch length mismatch for {func}: "
                f"expected {_batch_size(first_ref)}, got {_batch_size(other)}"
            )

    resolved = None
    ref = first_ref
    candidates = [*value_sources, *sources]
    if tangent_frame is not None:
        candidates.insert(0, tangent_frame)
    for candidate in candidates:
        candidate_values = tuple(_resolve_ternary_other(candidate, operand) for operand in (a, b, c))
        if all(value is not _UNRESOLVED for value in candidate_values):
            ref = candidate
            resolved = candidate_values
            break

    if resolved is None:
        # Preserve dense parity when a packed fast path cannot prove per-element
        # broadcasting semantics for every plain Tensor operand.
        if _batch_size(ref) == 0:
            return per_element_fallback(func, args, kwargs)
        return _ternary_per_element(func, args, kwargs, ref)
    va, vb, vc = resolved
    out_values = func(va, vb, vc, **kwargs)
    if getattr(ref, "_is_aot_tangent", False) != (tangent_frame is not None):
        # Classify a private layout before its autograd bridge publishes it.
        # Never change a numerical input or inherit a predicate's role.
        ref = ref._packed_like_unchecked_raw(ref._packed_values)
        ref._is_aot_tangent = tangent_frame is not None
    if tuple(out_values.shape[1:]) == tuple(ref.values().shape[1:]):
        result = ref._packed_like_unchecked(out_values)
    elif out_values.dim() == ref.values().dim():
        result = _packed_with_static_tail_from_values(ref, out_values)
    else:
        result = _packed_with_tail_from_values(ref, out_values)
    return result


ATEN_TERNARY_OPS = [
    aten.where.self,
    aten.where.ScalarOther,
    aten.where.ScalarSelf,
    aten.where.Scalar,
    aten.addcmul.default,
    aten.addcdiv.default,
    aten.lerp.Tensor,
]


def _random_creation_handler(func, args, kwargs):
    r"""Create random tensors per element to preserve RNG parity with per-element eager calls."""
    source = args[0]
    cls = type(source)
    if _batch_size(source) == 0:
        return cls([], **source._meta())
    return cls([func(t, *args[1:], **kwargs) for t in source._storage], **source._meta())


def _make_dim_reduction_handler(ragged_fill, default_dim, keepdim_kw):
    r"""Factory for table-driven dim reduction handlers."""
    none_dim = [] if default_dim == () else None

    def _handler(func, args, kwargs):
        source, dims, keepdim = _extract_dim_keepdim(args, kwargs, default_dim)
        fill = ragged_fill
        if fill is ...:
            fill = _topk_fill_value(source.values().dtype, largest=(func is aten.amax.default))
        return _dim_reduction_dispatch(
            func, source, dims, keepdim, kwargs, ragged_fill=fill, keepdim_kw=keepdim_kw, none_dim=none_dim
        )

    return _handler


def _make_order_stat_handler(default_dim):
    r"""Factory for table-driven order-stat pair reduction handlers."""

    def _handler(func, args, kwargs):
        return _order_stat_dim_handler(func, args, kwargs, default_dim)

    return _handler


# ---------------------------------------------------------------------------
# Bulk registration — all table-driven op → handler mappings.
# @NestedTensorAtenRegistry.implement(...) decorators above handle 1:1 ops.
# ---------------------------------------------------------------------------

_ATEN_HANDLER_TABLE: list[tuple] = [
    # Native backward kernels whose two tensor arguments share a packed layout.
    *(
        (op, _binary_unwrap_handler)
        for op in [
            aten._softmax_backward_data.default,
            aten._log_softmax_backward_data.default,
            aten.hardtanh_backward.default,
        ]
    ),
    (aten.elu_backward.default, partial(_binary_unwrap_handler, tensor_slots=(0, 5))),
    # _dim_reduction_handler — parameterised dim reductions
    #   args: (ragged_fill, default_dim, keepdim_kw)
    #   ragged_fill=None → per_element_fallback for ragged dim-0
    #   ragged_fill=... → dtype-dependent (amax/amin)
    (aten.amax.default, _make_dim_reduction_handler(..., (), False)),
    (aten.amin.default, _make_dim_reduction_handler(..., (), False)),
    (aten.logsumexp.default, _make_dim_reduction_handler(float("-inf"), (), False)),
    (aten.mean.dim, _make_dim_reduction_handler(None, None, False)),
    (aten.nanmean.default, _make_dim_reduction_handler(None, None, False)),
    (aten.nansum.default, _make_dim_reduction_handler(0, None, False)),
    (aten.std.correction, _make_dim_reduction_handler(None, None, True)),
    (aten.std_mean.correction, _make_dim_reduction_handler(None, None, True)),
    (aten.sum.dim_IntList, _make_dim_reduction_handler(0, None, False)),
    (aten.var.correction, _make_dim_reduction_handler(None, None, True)),
    (aten.var_mean.correction, _make_dim_reduction_handler(None, None, True)),
    # _elementwise_binary_handler
    *((op, _elementwise_binary_handler) for op in ATEN_BINARY_ELEMENTWISE_OPS),
    (aten.clamp_min.Tensor, _elementwise_binary_handler),
    (aten.clamp_max.Tensor, _elementwise_binary_handler),
    (torch.ops.prims.add.default, _elementwise_binary_handler),
    (torch.ops.prims.mul.default, _elementwise_binary_handler),
    # _elementwise_unary_handler
    *((op, _elementwise_unary_handler) for op in ATEN_UNARY_ELEMENTWISE_OPS),
    *((op, _creation_like_handler) for op in ATEN_CREATION_OPS),
    *((op, _elementwise_unary_handler) for op in ATEN_UNARY_LIKE_OPS),
    *(
        (op, _elementwise_unary_handler)
        for op in [aten.bucketize.Tensor, aten.isin.Tensor_Scalar, aten.isin.Tensor_Tensor, aten.rms_norm.default]
    ),
    # _global_reduction_handler
    *((op, _global_reduction_handler) for op in ATEN_GLOBAL_REDUCTION_OPS),
    # _inplace_binary_handler
    *((op, _inplace_binary_handler) for op in ATEN_INPLACE_BINARY_OPS),
    # _inplace_unary_handler
    *((op, _inplace_unary_handler) for op in ATEN_INPLACE_RNG_OPS + ATEN_INPLACE_UNARY_OPS),
    # _masked_fill_handler
    *((op, _masked_fill_handler) for op in [aten.masked_fill.Scalar, aten.masked_fill.Tensor]),
    # _masked_scatter_handler
    (aten.masked_scatter.default, _masked_scatter_handler),
    # _order_stat_handler — parameterised order-stat pair reductions
    (aten.median.dim, _make_order_stat_handler(_MISSING)),
    (aten.mode.default, _make_order_stat_handler(-1)),
    (aten.nanmedian.dim, _make_order_stat_handler(_MISSING)),
    # _random_creation_handler — per-element for RNG parity
    *((op, _random_creation_handler) for op in ATEN_RANDOM_CREATION_OPS),
    # _softmax_handler
    *((op, _softmax_handler) for op in [aten._log_softmax.default, aten._softmax.default]),
    # _ternary_handler
    *((op, _ternary_handler) for op in ATEN_TERNARY_OPS),
    (aten.clamp.Tensor, _ternary_handler),
]

for _op, _handler in _ATEN_HANDLER_TABLE:
    NestedTensorAtenRegistry.register(
        _op,
        _handler,
        compile_safe=_op not in {aten.roll.default, aten.rot90.default, *ATEN_RANDOM_CREATION_OPS},
    )
