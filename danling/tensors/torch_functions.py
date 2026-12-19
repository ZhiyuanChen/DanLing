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
``torch.*`` function overrides for NestedTensor via ``__torch_function__``.

This module is the **Level 2** dispatch layer.  When a ``torch.*`` call
(e.g. ``torch.cat``, ``torch.mean``, ``torch.einsum``) involves a
[NestedTensor][danling.tensors.NestedTensor], ``__torch_function__`` checks
[NestedTensorFuncRegistry][danling.tensors.NestedTensorFuncRegistry] for a
registered handler.

Handlers here use several strategies depending on the op's needs:

* **Packed fast-path** — ops that work directly on the concatenated
  ``concat`` tensor via the internal packed constructor without knowing element
  boundaries.
* **Per-element dispatch** — ops that must be applied to each element
  individually via ``_map_storage_serial``, e.g. when dimension indices need
  translation or output shapes differ per element.

If no handler is registered here, the call falls through to aten
decomposition and then to ``__torch_dispatch__`` (see ``aten_functions``).
"""

from __future__ import annotations

import builtins
import contextlib
import math
import operator
import warnings
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from .aten_functions import (
    ATEN_INPLACE_BINARY_OPS,
    _batch_dim_compile_safe,
    _dtype_view_compile_safe,
    _index_select_compile_safe,
    _squeeze_dim_compile_safe,
    _uses_packed_view_autograd,
)
from .ops import (
    ATEN_BINARY_ELEMENTWISE_OPS,
    TORCH_BINARY_ELEMENTWISE_OPS,
    TORCH_UNARY_ELEMENTWISE_OPS,
    NestedTensorAtenRegistry,
    NestedTensorFuncRegistry,
    _batch_size,
    _binary_op_compile_safe,
    _binary_op_maybe_tensor,
    _bind_fn,
    _check_execution_guard,
    _compile_unsupported,
    _dense_operand_for_element,
    _ExecutionGuardKind,
    _finalize_binary_result,
    _get_batch_dim,
    _is_compiling,
    _logical_dim_for_element_dim,
    _map_storage_serial,
    _normalize_dim,
    _physical_to_values_dim,
    _reduce,
    _reduce_none,
    _run_layer_norm,
    _run_rms_norm,
    _stack_or_nest,
    _translate_dim,
    _translate_non_batch_dim,
    _validate_probability,
)

if TYPE_CHECKING:
    from .nested_tensor import NestedTensor


# nan_to_num falls through to the packed aten unary handler.


@NestedTensorFuncRegistry.implement(torch.clamp, compile_safe=True)
def clamp(input, min=None, max=None, *, out=None):
    r"""Clamp packed coordinates above autograd's per-input shape ownership."""
    if out is not None:
        with torch._C.DisableTorchFunctionSubclass():
            return torch.clamp(input, min, max, out=out)
    operation = (
        torch.ops.aten.clamp.Tensor
        if isinstance(min, Tensor) or isinstance(max, Tensor)
        else torch.ops.aten.clamp.default
    )
    return NestedTensorAtenRegistry[operation](operation, (input, min, max), {})


def _clamp_bound(input, bound, operation, out):
    if out is not None:
        with torch._C.DisableTorchFunctionSubclass():
            return operation(input, bound, out=out)
    overload = operation.Tensor if isinstance(bound, Tensor) else operation.default
    return NestedTensorAtenRegistry[overload](overload, (input, bound), {})


@NestedTensorFuncRegistry.implement(torch.clamp_min, compile_safe=True)
def clamp_min(input, min, *, out=None):
    r"""Preserve each input's gradient frame while applying native clamp_min."""
    return _clamp_bound(input, min, torch.ops.aten.clamp_min, out)


@NestedTensorFuncRegistry.implement(torch.clamp_max, compile_safe=True)
def clamp_max(input, max, *, out=None):
    r"""Preserve each input's gradient frame while applying native clamp_max."""
    return _clamp_bound(input, max, torch.ops.aten.clamp_max, out)


# Attention


def _native_mha_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Apply the packed attention contract to Torch's fused inference signature."""
    from .nn_functions import _mha_compile_safe_inputs

    def argument(index, name, default=None):
        return args[index] if len(args) > index else kwargs.get(name, default)

    if argument(9, "mask") is not None:
        return False
    inputs = tuple(
        argument(index, name) for index, name in enumerate(("query", "key", "value", "embed_dim", "num_head"))
    )
    return _mha_compile_safe_inputs(inputs, {"training": False, "need_weights": argument(10, "need_weights", True)})


def _encoder_layer_compile_safe_inputs(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Admit fused encoder inference when its attention remains on packed storage."""
    from .nn_functions import _mha_compile_safe_inputs

    def argument(index, name, default=None):
        return args[index] if len(args) > index else kwargs.get(name, default)

    if argument(18, "mask") is not None:
        return False
    src = argument(0, "src")
    inputs = (src, src, src, argument(1, "embed_dim"), argument(2, "num_heads"))
    return _mha_compile_safe_inputs(inputs, {"training": False, "need_weights": False})


@NestedTensorFuncRegistry.implement(
    torch._native_multi_head_attention, compile_safe=True, compile_guard=_native_mha_compile_safe_inputs
)
def _native_multi_head_attention(
    query: NestedTensor,
    key: NestedTensor | Tensor,
    value: NestedTensor | Tensor,
    embed_dim: int,
    num_head: int,
    qkv_weight: Tensor,
    qkv_bias: Tensor,
    proj_weight: Tensor,
    proj_bias: Tensor,
    mask: Tensor | None = None,
    need_weights: bool = True,
    average_attn_weights: bool = True,
    mask_type: int | None = None,
):
    r"""
    Dispatch handler for ``torch._native_multi_head_attention``.

    This is the fast path used by ``nn.MultiheadAttention`` for nested tensors.
    Delegates to DanLing's ``F.multi_head_attention_forward`` override so that
    ``nn.MultiheadAttention(nested_tensor, ...)`` works transparently.
    """
    return F.multi_head_attention_forward(
        query,
        key,
        value,
        embed_dim,
        num_head,
        qkv_weight,
        qkv_bias,
        None,  # bias_k
        None,  # bias_v
        False,  # add_zero_attn
        0.0,  # dropout_p
        proj_weight,
        proj_bias,
        training=False,
        key_padding_mask=None,
        need_weights=need_weights,
        attn_mask=None,
        average_attn_weights=average_attn_weights,
    )


@NestedTensorFuncRegistry.implement(
    torch._transformer_encoder_layer_fwd, compile_safe=True, compile_guard=_encoder_layer_compile_safe_inputs
)
def _transformer_encoder_layer_fwd(
    src: NestedTensor,
    embed_dim: int,
    num_heads: int,
    qkv_weight: Tensor,
    qkv_bias: Tensor,
    proj_weight: Tensor,
    proj_bias: Tensor,
    use_gelu: bool,
    norm_first: bool,
    eps: float,
    norm_weight_1: Tensor,
    norm_bias_1: Tensor,
    norm_weight_2: Tensor,
    norm_bias_2: Tensor,
    ffn_weight_1: Tensor,
    ffn_bias_1: Tensor,
    ffn_weight_2: Tensor,
    ffn_bias_2: Tensor,
    mask: Tensor | None = None,
    mask_type: int | None = None,
):
    r"""
    Dispatch handler for ``torch._transformer_encoder_layer_fwd``.

    This is the fused fast path used by ``nn.TransformerEncoderLayer``.
    Decomposes into DanLing's ``F.multi_head_attention_forward`` + FFN + norms
    so the entire encoder layer runs on packed storage.
    """
    activation = F.gelu if use_gelu else F.relu

    def _sa_block(x):
        attn, _ = F.multi_head_attention_forward(
            x,
            x,
            x,
            embed_dim,
            num_heads,
            qkv_weight,
            qkv_bias,
            None,  # bias_k
            None,  # bias_v
            False,  # add_zero_attn
            0.0,  # dropout_p
            proj_weight,
            proj_bias,
            training=False,
            key_padding_mask=None,
            need_weights=False,
        )
        return attn

    def _ff_block(x):
        return F.linear(activation(F.linear(x, ffn_weight_1, ffn_bias_1)), ffn_weight_2, ffn_bias_2)

    x: Tensor = src
    if norm_first:
        x = x + _sa_block(F.layer_norm(x, (embed_dim,), norm_weight_1, norm_bias_1, eps))
        x = x + _ff_block(F.layer_norm(x, (embed_dim,), norm_weight_2, norm_bias_2, eps))
    else:
        x = F.layer_norm(x + _sa_block(x), (embed_dim,), norm_weight_1, norm_bias_1, eps)
        x = F.layer_norm(x + _ff_block(x), (embed_dim,), norm_weight_2, norm_bias_2, eps)
    return x


# Arithmetic


@NestedTensorFuncRegistry.implement(torch.addcdiv, compile_safe=True)
def addcdiv(input, tensor1, tensor2, *, value=1):
    r"""
    Performs the element-wise division of `tensor1` by `tensor2`, multiplies the result by the scalar
    `value` and adds it to `input`.
    See also [torch.addcdiv][].

    Uses the aten ternary handler when operands can be resolved against the packed
    layout, and falls back to the eager per-element path for broader broadcasting.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> t1 = torch.tensor([2.0, 3.0])
        >>> t2 = torch.tensor([4.0, 5.0])
        >>> torch.allclose(torch.addcdiv(nt, t1, t2), torch.addcdiv(nt.tensor, t1, t2))
        True
    """
    from .nested_tensor import NestedTensor
    from .ops import _ternary_op

    ref = next((t for t in (input, tensor1, tensor2) if isinstance(t, NestedTensor)), None)
    if ref is None:
        return torch.addcdiv(input, tensor1, tensor2, value=value)
    from .aten_functions import _ternary_handler

    with suppress(NotImplementedError):
        return _ternary_handler(
            torch.ops.aten.addcdiv.default,
            (input, tensor1, tensor2),
            {"value": value},
        )
    if _is_compiling():
        _compile_unsupported("torch.addcdiv", "operands are not compatible with the packed layout")
    return _ternary_op(ref, input, tensor1, tensor2, torch.addcdiv, value=value)


@NestedTensorFuncRegistry.implement(torch.addcmul, compile_safe=True)
def addcmul(input, tensor1, tensor2, *, value=1):
    r"""
    Performs the element-wise multiplication of `tensor1` by `tensor2`, multiplies the result by the scalar
    `value` and adds it to `input`.
    See also [torch.addcmul][].

    See [addcdiv][] for why the torch-level handler is required.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> t1 = torch.tensor([2.0, 3.0])
        >>> t2 = torch.tensor([4.0, 5.0])
        >>> torch.allclose(torch.addcmul(nt, t1, t2), torch.addcmul(nt.tensor, t1, t2))
        True
    """
    from .nested_tensor import NestedTensor
    from .ops import _ternary_op

    ref = next((t for t in (input, tensor1, tensor2) if isinstance(t, NestedTensor)), None)
    if ref is None:
        return torch.addcmul(input, tensor1, tensor2, value=value)
    from .aten_functions import _ternary_handler

    with suppress(NotImplementedError):
        return _ternary_handler(
            torch.ops.aten.addcmul.default,
            (input, tensor1, tensor2),
            {"value": value},
        )
    if _is_compiling():
        _compile_unsupported("torch.addcmul", "operands are not compatible with the packed layout")
    return _ternary_op(ref, input, tensor1, tensor2, torch.addcmul, value=value)


@NestedTensorFuncRegistry.implement(torch.lerp, compile_safe=True)
def lerp(input, end, weight):
    r"""Linearly interpolate packed values while preserving public autograd semantics."""
    from .aten_functions import _ternary_handler
    from .nested_tensor import NestedTensor
    from .ops import _ternary_op

    ref = next((tensor for tensor in (input, end, weight) if isinstance(tensor, NestedTensor)), None)
    if ref is None:
        return torch.lerp(input, end, weight)
    with suppress(NotImplementedError):
        aten_lerp = torch.ops.aten.lerp.Tensor if isinstance(weight, Tensor) else torch.ops.aten.lerp.Scalar
        return _ternary_handler(aten_lerp, (input, end, weight), {})
    if _is_compiling():
        _compile_unsupported("torch.lerp", "operands are not compatible with the packed layout")
    return _ternary_op(ref, input, end, weight, torch.lerp)


# Comparison


def _compare(input, other, op, **kwargs) -> bool:
    r"""Shared comparison logic for allclose/equal."""
    from .nested_tensor import NestedTensor

    input_is_nested = isinstance(input, NestedTensor)
    other_is_nested = isinstance(other, NestedTensor)

    if op is torch.equal:
        ref = input if input_is_nested else other if other_is_nested else None
        dense = (
            other
            if input_is_nested and not other_is_nested
            else input if other_is_nested and not input_is_nested else None
        )
        if ref is not None and isinstance(dense, Tensor) and ref.shape != dense.shape:
            return False

    if op is torch.allclose and input_is_nested != other_is_nested:
        ref = input if input_is_nested else other
        dense = other if input_is_nested else input
        assert isinstance(ref, NestedTensor)
        assert isinstance(dense, Tensor)
        aligned = ref._maybe_exact_shape_nested_like(dense)
        if aligned is not None:
            if input_is_nested:
                other = aligned
                other_is_nested = True
            else:
                input = aligned
                input_is_nested = True
        else:
            lhs = input.tensor if input_is_nested else input
            rhs = other.tensor if other_is_nested else other
            return op(lhs, rhs, **kwargs)

    if not input_is_nested:
        try:
            input = other.nested_like(input)
        except ValueError:
            if op is torch.equal:
                return False
            raise
    elif not other_is_nested:
        try:
            other = input.nested_like(other)
        except ValueError:
            if op is torch.equal:
                return False
            raise
    if _batch_size(input) != _batch_size(other):
        return False
    if input._has_same_layout(other):
        return op(input.values(), other.values(), **kwargs)
    return all(op(x, y, **kwargs) for x, y in zip(input._storage, other._storage))


def _validate_pairwise_batch_length(
    lhs: NestedTensor, rhs: NestedTensor, *, op_name: str, lhs_name: str, rhs_name: str
) -> None:
    r"""Validate two NestedTensor operands have matching batch lengths."""
    lhs_len = _batch_size(lhs)
    rhs_len = _batch_size(rhs)
    if lhs_len != rhs_len:
        raise ValueError(
            f"{op_name}: NestedTensor batch length mismatch between {lhs_name} and {rhs_name}: "
            f"{lhs_name}={lhs_len}, {rhs_name}={rhs_len}"
        )


@NestedTensorFuncRegistry.implement(torch.allclose)
def allclose(
    input: NestedTensor, other: NestedTensor | Tensor, rtol: float = 1e-05, atol: float = 1e-08, equal_nan: bool = False
) -> bool:
    r"""
    This function checks if `input` and `other` satisfy the condition:
    ``|input_i - other_i| <= atol + rtol * |other_i|`` elementwise, for all
    elements of `input` and `other`. The behaviour of this function is analogous to
    [numpy.allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html).
    See also [torch.allclose][].

    Args:
        input: The first NestedTensor to compare.
        other: The second tensor to compare.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        equal_nan: If True, NaN values are considered equal.

    Returns:
        bool: True if all elements are close, False otherwise.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> torch.allclose(nt, nt.tensor)
        True
    """
    return _compare(input, other, torch.allclose, rtol=rtol, atol=atol, equal_nan=equal_nan)


@NestedTensorFuncRegistry.implement(torch.equal)
def equal(input: NestedTensor, other: NestedTensor | Tensor) -> bool:
    r"""
    ``True`` if two tensors have the same size and elements, ``False`` otherwise.
    See also [torch.equal][].

    Args:
        input: The first NestedTensor to compare.
        other: The second tensor to compare.

    Returns:
        bool: True if both tensors have the same size and elements.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1, 2]), torch.tensor([3, 4]))
        >>> torch.equal(nt, nt.tensor)
        True
    """
    return _compare(input, other, torch.equal)


# Creation
# NOTE: The aten-level handlers in aten_functions.py handle the standard decomposition
# path (preserving packing layout).  These torch-level handlers are reached via
# direct torch.*_like() calls.


# Creation ops (zeros_like, ones_like, etc.) are NOT registered here.
# They fall through to aten decomposition → __torch_dispatch__ →
# _elementwise_unary_handler on concat, which is faster than per-element _map_storage_serial.


# Concatenation & Splitting


def _reject_batch_cat_that_ragged_a_shared_static_dim(operands: Sequence) -> None:
    r"""Refuse a batch concatenation that would vary a dimension none of its operands varies.

    Every other layout disagreement survives the rebuild: the elements are what concatenate,
    and a ragged dim is re-derived from all of them together. A dimension that is static in
    each operand at a different extent is the exception -- no batch holds both widths, so the
    merged shape would be one no operand has and no dense ``torch.cat`` would produce.
    """
    ranks = {int(operand._physical_shape.size(1)) for operand in operands}
    if len(ranks) != 1:
        # Elements of different rank have no common concatenation either; the rebuild says so
        # in the constructor's own words rather than guessing which dimension was meant.
        return
    for element_dim in range(ranks.pop()):
        if any(element_dim in operand._ragged_dims for operand in operands):
            continue
        extents = {int(operand.shape[_logical_dim_for_element_dim(operand, element_dim)]) for operand in operands}
        if len(extents) > 1:
            raise ValueError(
                "torch.cat along the batch dimension cannot make element dimension "
                f"{element_dim} ragged when no operand varies it, but the operands hold it at "
                f"{sorted(extents)}; got shapes {[tuple(operand.shape) for operand in operands]}."
            )


@NestedTensorFuncRegistry.implement(torch.diff, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.Tensor.diff, compile_safe=True)
def diff(
    input: NestedTensor,
    n: int = 1,
    dim: int = -1,
    prepend: Tensor | None = None,
    append: Tensor | None = None,
    *,
    out: Tensor | None = None,
):
    r"""Compute differences using each sample's own extent on the selected axis."""
    n = operator.index(n)
    dim = operator.index(dim)
    if n < 0:
        raise RuntimeError(f"order must be non-negative but got {n}")
    if out is not None:
        if not isinstance(out, Tensor):
            raise TypeError("diff out must be a Tensor")
        if _is_compiling():
            from .nested_tensor import NestedTensor

            if isinstance(out, NestedTensor):
                _compile_unsupported("diff(out=NestedTensor)", "compiled writes do not preserve packed alias versions")
        if (
            n
            and torch.is_grad_enabled()
            and any(isinstance(value, Tensor) and value.requires_grad for value in (input, prepend, append, out))
        ):
            raise RuntimeError("diff(): functions with out=... arguments don't support automatic differentiation")
    scope: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
    if out is not None and _is_compiling():
        from torch._subclasses.fake_tensor import FakeTensor
        from torch.utils._python_dispatch import _detect_infra_mode

        if (
            isinstance(out, FakeTensor)
            and _detect_infra_mode(torch._C._TorchDispatchModeKey.PROXY) is None
            and out.fake_mode.shape_env is not None
        ):
            # Fake propagation of the public out= call returns only the dense
            # destination. Temporary packed extents do not cross that boundary;
            # AOT traces and binds them inside the implementation separately.
            scope = out.fake_mode.shape_env.ignore_fresh_unbacked_symbols()
    with scope:
        result = _diff_result(input, n, dim, prepend, append)
        return result if out is None else _diff_write_out(out, result, n)


def _diff_write_out(out: Tensor, result: NestedTensor, n: int) -> Tensor:
    from .nested_tensor import NestedTensor

    if out.device != result.device:
        raise RuntimeError("diff input and out must be on the same device")
    if (not n and out.dtype != result.dtype) or (n and not torch.can_cast(result.dtype, out.dtype)):
        raise RuntimeError(f"diff result type {result.dtype} can't be cast to output type {out.dtype}")
    if isinstance(out, NestedTensor):
        out._check_subset_write()
        if not out._has_same_layout(result):
            if out._packed_values.numel():
                warnings.warn(
                    "An output with one or more elements was resized by torch.diff", UserWarning, stacklevel=3
                )
            out._resize_output_like(result, allow_autograd_resize=bool(n))
        for actual, expected in zip(out._packed_values.shape, result._packed_values.shape):
            torch._check(actual == expected)
        out.copy_(result)
        return out
    values = result.tensor
    if _is_compiling():
        if out.dim() != values.dim():
            _compile_unsupported("diff(out=Tensor)", "compiled outputs require matching shapes")
        for actual, expected in zip(out.shape, values.shape):
            torch._check(actual == expected, lambda: "diff out must match the result shape during compilation")
    elif out.shape != values.shape:
        if out.numel():
            warnings.warn("An output with one or more elements was resized by torch.diff", UserWarning, stacklevel=3)
        if n:
            with torch._C._AutoDispatchBelowAutograd():
                out.resize_(values.shape)
        else:
            out.resize_(values.shape)
    return out.copy_(values)


def _diff_result(input: NestedTensor, n: int, dim: int, prepend: Tensor | None, append: Tensor | None):
    boundaries = tuple(value for value in (prepend, append) if value is not None)
    if n == 0 and not boundaries:
        return input.clone()
    if not -input.dim() <= dim < input.dim():
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-input.dim()}, {input.dim() - 1}], but got {dim})"
        )
    dim = _normalize_dim(dim, input.dim())
    for boundary in boundaries:
        _validate_diff_boundary(input, boundary, dim)
    if n == 0:
        return input.clone()
    if dim != _get_batch_dim(input):
        from .nested_tensor import NestedTensor

        dim_adj = _translate_dim(input, dim)
        values_dim = _physical_to_values_dim(input, dim_adj)
        if values_dim is not None:
            from .aten_functions import _packed_with_static_tail_from_values

            if any(isinstance(value, NestedTensor) and dim_adj in value._ragged_dims for value in boundaries):
                source = _diff_promote_axis(input, dim_adj)
                return _diff_packed_ragged(source, n, dim_adj, prepend, append)
            parts = tuple(part for part in (prepend, input, append) if part is not None)
            source = torch.cat(parts, dim=dim) if boundaries else input
            return _packed_with_static_tail_from_values(source, torch.diff(source.values(), n=n, dim=values_dim))
        return _diff_packed_ragged(input, n, _translate_dim(input, dim), prepend, append)
    return _diff_batch(input, n, prepend, append)


def _diff_batch_source(input: NestedTensor, prepend: Tensor | None, append: Tensor | None):
    from .nested_tensor import NestedTensor

    reference = input
    for boundary in (prepend, append):
        if isinstance(boundary, NestedTensor):
            for axis in boundary._ragged_dims:
                if axis not in reference._ragged_dims:
                    reference = _diff_promote_axis(reference, axis)
    operands = tuple(value for value in (prepend, reference, append) if value is not None)
    tail = tuple(reference.values().shape[1:])
    pieces, shapes = [], []
    first = 0
    for operand in operands:
        if isinstance(operand, NestedTensor):
            shape = operand._physical_shape
            if math.prod(tail) == 0:
                values = operand.values().reshape(-1)
            elif operand._ragged_dims == reference._ragged_dims:
                order = (0, *(1 + operand._static_dims.index(axis) for axis in reference._static_dims))
                values = operand.values().permute(order)
            else:
                values = _diff_operand_rows(reference, operand, 0)[0]
        else:
            batch_dim = _get_batch_dim(reference)
            batch = operand.shape[batch_dim]
            element = tuple(size for axis, size in enumerate(operand.shape) if axis != batch_dim)
            shape = reference._physical_shape.new_empty((batch, len(element)))
            for axis, size in enumerate(element):
                shape[:, axis] = size
            values = operand.movedim(batch_dim, 0).permute(0, *(1 + axis for axis in reference._permutation))
            values = values.reshape(batch * math.prod(element[axis] for axis in reference._ragged_dims), *tail)
            if math.prod(tail) == 0:
                values = values.reshape(-1)
        if isinstance(operand, NestedTensor) and operand._ragged_dims == reference._ragged_dims:
            offsets = operand._offsets
        else:
            counts = shape[:, list(reference._ragged_dims)].prod(dim=1)
            offsets = F.pad(counts.cumsum(0), (1, 0)).to(dtype=input._offsets.dtype)
        pieces.append((values, shape, offsets, first))
        shapes.append(shape)
        first = first + shape.shape[0]
    dtype = reference.dtype
    if len(pieces) > 1:
        # Preserve native cat promotion, including autocast, without joining
        # the numerical payloads. Cast once before broadcast-gradient sums.
        dtype = torch.cat([values.new_empty((0, *values.shape[1:])) for values, _, _, _ in pieces]).dtype
    pieces = [(values.to(dtype=dtype), shape, offsets, first) for values, shape, offsets, first in pieces]
    return reference, pieces, shapes[0] if len(shapes) == 1 else torch.cat(shapes, dim=0)


def _diff_batch(input: NestedTensor, n: int, prepend: Tensor | None, append: Tensor | None) -> NestedTensor:
    from .aten_functions import _packed_with_shape, _tensor_backed_ragged_offsets
    from .nested_tensor import _layout_scalar

    reference, pieces, shape = _diff_batch_source(input, prepend, append)
    batch_size = shape.shape[0]
    output_batch = torch.sym_max(batch_size - n, 0)
    output_shape = shape
    for _ in range(n):
        left, right = output_shape[:-1], output_shape[1:]
        compatible = (left == right) | (left == 1) | (right == 1)
        torch._assert_async(torch.all(compatible), "diff along the batch axis requires broadcastable adjacent samples")
        output_shape = torch.where(left == 1, right, left)
    ragged = reference._ragged_dims
    counts = output_shape[:, list(ragged)].prod(dim=1)
    offsets = F.pad(counts.cumsum(0), (1, 0)).to(dtype=input._offsets.dtype)
    total = _layout_scalar(counts.sum()) if ragged else output_batch
    torch._check(total >= 0)
    tail = tuple(reference.values().shape[1:])
    if math.prod(tail) == 0:
        flat = torch.cat([values.reshape(-1) for values, _, _, _ in pieces])
        result_values = torch.diff(flat, n=n).reshape(total, *tail)
    else:
        device = reference.device
        output_rows = F.pad(counts, (0, 1))
        owner = torch.repeat_interleave(
            torch.arange(output_batch + 1, device=device), output_rows.to(device), output_size=total
        )
        local = torch.arange(total, device=device) - offsets.to(device).index_select(0, owner)
        coordinates = _diff_coordinates(F.pad(output_shape, (0, 0, 0, 1), value=1), ragged, owner, local)
        prepared = []
        for values, sizes, starts, first in pieces:
            padded = torch.cat((values, values.new_zeros((1, *tail))), dim=0)
            prepared.append(
                (
                    padded,
                    values.shape[0],
                    F.pad(sizes, (0, 0, 0, 1), value=1).to(device),
                    starts.to(device),
                    first,
                    sizes.shape[0],
                )
            )
        terms = []
        for step in range(n + 1):
            sample = owner + step
            term = None
            for values, rows, sizes, starts, first, batch in prepared:
                belongs = (sample >= first) & (sample < first + batch)
                within = torch.where(belongs, sample - first, batch)
                sample_shape = sizes.index_select(0, within)
                row = torch.zeros_like(owner)
                count = torch.ones_like(owner)
                for axis in ragged:
                    width = sample_shape[:, axis]
                    coordinate = torch.minimum(coordinates[axis], (width - 1).clamp_min(0))
                    row = row * width + coordinate
                    count = count * width
                row = starts.index_select(0, within) + row
                row = torch.where(belongs & (count != 0), row, rows)
                values_at_rows = values.index_select(0, row)
                term = (
                    values_at_rows
                    if term is None
                    else torch.where(belongs.reshape(-1, *([1] * len(tail))), values_at_rows, term)
                )
            assert term is not None
            terms.append(term)
        result_values = torch.diff(torch.stack(terms), n=n, dim=0).squeeze(0)
    physical_dims = list(reference._max_physical_dims())
    if ragged:
        maxima = F.pad(output_shape, (0, 0, 0, 1)).amax(dim=0)
        empty = output_shape.new_ones((output_batch,)).sum() == 0
        for axis in ragged:
            maximum = torch.where(empty, maxima.new_full((), physical_dims[axis]), maxima[axis])
            physical_dims[axis] = _layout_scalar(maximum)
            torch._check(physical_dims[axis] >= 0)
    logical = list(physical_dims)
    logical.insert(_get_batch_dim(reference), output_batch)
    splits = _tensor_backed_ragged_offsets(output_shape, ragged, dtype=offsets.dtype) if ragged else ()
    result = _packed_with_shape(
        reference,
        result_values,
        output_shape,
        logical,
        offsets=offsets,
        permutation=reference._permutation,
        force_explicit_ragged_dims=ragged,
        ragged_offsets=splits,
    )
    if physical_dims and "_compile_ragged_extents" not in vars(result):
        result._ragged_extents = result._new_ragged_extents()
    return result


def _diff_promote_axis(input: NestedTensor, dim_adj: int) -> NestedTensor:
    from .aten_functions import _packed_with_shape

    values = input.values()
    axis = 1 + input._static_dims.index(dim_adj)
    order = (0, axis, *(1 + i for i, dim in enumerate(input._static_dims) if dim != dim_adj))
    size = values.shape[axis]
    packed = values.permute(order).flatten(0, 1)
    ragged = (*input._ragged_dims, dim_adj)
    static = tuple(dim for dim in input._static_dims if dim != dim_adj)
    previous = input._persistent_ragged_offsets() or ((input._offsets,) if input._ragged_dims else ())
    last = torch.arange(values.shape[0] + 1, dtype=input._offsets.dtype, device=input._offsets.device) * size
    return _packed_with_shape(
        input,
        packed,
        input._physical_shape,
        input._logical_shape,
        offsets=input._offsets * size,
        permutation=ragged + static,
        force_explicit_ragged_dims=ragged,
        ragged_offsets=(*previous, last),
    )


def _validate_diff_boundary(input: NestedTensor, boundary: Tensor, dim: int) -> None:
    from .nested_tensor import NestedTensor

    if not isinstance(boundary, Tensor):
        raise TypeError("diff prepend and append must be Tensors")
    if boundary.dim() != input.dim():
        raise RuntimeError("diff expects prepend and append to have the same number of dimensions as input")
    if isinstance(boundary, NestedTensor) and boundary.batch_first != input.batch_first:
        raise RuntimeError("diff boundaries require matching batch layouts")
    if dim == _get_batch_dim(input):
        if any(boundary.shape[axis] != input.shape[axis] for axis in range(input.dim()) if axis != dim):
            raise RuntimeError("diff expects matching sizes except in the difference dimension")
        return
    if isinstance(boundary, NestedTensor):
        if _batch_size(boundary) != _batch_size(input):
            raise RuntimeError("diff expects matching batch sizes")
        keep = [axis for axis in range(input._physical_shape.size(1)) if axis != _translate_dim(input, dim)]
        if not type(input)._meta_tensor_equal(
            input._physical_shape[:, keep],
            boundary._physical_shape[:, keep],
            "diff expects matching sizes except in the difference dimension",
            runtime_assert=_is_compiling(),
        ):
            raise RuntimeError("diff expects matching sizes except in the difference dimension")
    elif any(boundary.shape[axis] != input.shape[axis] for axis in range(input.dim()) if axis != dim):
        raise RuntimeError("diff expects matching sizes except in the difference dimension")


def _diff_operand_rows(
    input: NestedTensor, operand: Tensor, dim_adj: int
) -> tuple[Tensor, Tensor, Tensor, dict[int, Tensor], Tensor | None]:
    from .nested_tensor import NestedTensor

    device = input.device
    ragged = input._ragged_dims
    tail = tuple(input.values().shape[1:])
    if isinstance(operand, NestedTensor):
        shape = operand._physical_shape
        if operand._ragged_dims == ragged:
            order = (0, *(1 + operand._static_dims.index(axis) for axis in input._static_dims))
            values = operand.values().permute(order)
            batch, local = operand._packed_batch_local_indices(device=device)
        else:
            # A boundary may declare a different packed schema. Normalize its
            # scalar order, then restore the reference's static feature blocks.
            flat = operand.values().reshape(-1)
            counts = shape.prod(dim=1)
            offsets = F.pad(counts.cumsum(0), (1, 0)).to(device)
            scalar_batch = torch.repeat_interleave(
                torch.arange(_batch_size(operand), device=device), counts.to(device), output_size=flat.numel()
            )
            scalar_local = torch.arange(flat.numel(), device=device) - offsets.index_select(0, scalar_batch)
            coordinates = _diff_coordinates(shape, operand._permutation, scalar_batch, scalar_local)
            positions = _diff_positions(shape, input._permutation, scalar_batch, coordinates)
            positions = positions + offsets.index_select(0, scalar_batch)
            values = torch.empty_like(flat).index_copy(0, positions, flat).reshape(-1, *tail)
            static_count = math.prod(tail)
            batch = scalar_batch.reshape(values.shape[0], static_count)[:, 0]
            row_offsets = torch.div(offsets, static_count, rounding_mode="floor")
            local = torch.arange(values.shape[0], device=device) - row_offsets.index_select(0, batch)
        coordinates = _diff_coordinates(shape, ragged, batch, local)
        valid = None
    else:
        element_shape = tuple(size for axis, size in enumerate(operand.shape) if axis != _get_batch_dim(input))
        count = math.prod(element_shape[axis] for axis in ragged)
        values = operand.movedim(_get_batch_dim(input), 0).permute(0, *(1 + axis for axis in input._permutation))
        values = values.reshape(_batch_size(input) * count, *tail)
        rows = torch.arange(values.shape[0], device=device)
        batch = torch.div(rows, torch.sym_max(count, 1), rounding_mode="floor")
        local = rows - batch * count
        coordinates = {}
        for axis in reversed(ragged):
            width = torch.sym_max(element_shape[axis], 1)
            coordinates[axis] = local.remainder(width)
            local = torch.div(local, width, rounding_mode="floor")
        shape = input._physical_shape.clone()
        shape[:, dim_adj] = element_shape[dim_adj]
        valid = None
        if len(ragged) > 1:
            sizes = shape.to(device).index_select(0, batch)
            valid = torch.ones_like(batch, dtype=torch.bool)
            for axis in ragged:
                valid = valid & (coordinates[axis] < sizes[:, axis])
    return values, shape, batch, coordinates, valid


def _diff_joined_rows(
    input: NestedTensor, dim_adj: int, prepend: Tensor | None, append: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Interleave real operand rows, keeping supplied dense padding at the end."""
    from .nested_tensor import NestedTensor

    operands = tuple(value for value in (prepend, input, append) if value is not None)
    tail = tuple(input.values().shape[1:])
    if math.prod(tail) == 0:
        lengths = [
            (
                value._physical_shape[:, dim_adj]
                if isinstance(value, NestedTensor)
                else input._physical_shape.new_full(
                    (_batch_size(input),), value.shape[_logical_dim_for_element_dim(input, dim_adj)]
                )
            )
            for value in operands
        ]
        shape = input._physical_shape.clone()
        shape[:, dim_adj] = builtins.sum(lengths)
        counts = shape[:, list(input._ragged_dims)].prod(dim=1)
        offsets = F.pad(counts.cumsum(0), (1, 0)).to(dtype=input._offsets.dtype)
        values = torch.cat(
            [value.values().reshape(-1) if isinstance(value, NestedTensor) else value.reshape(-1) for value in operands]
        )
        return values.reshape(0, *tail), shape, offsets

    rows = [_diff_operand_rows(input, value, dim_adj) for value in operands]
    shape = input._physical_shape.clone()
    shape[:, dim_adj] = builtins.sum(item[1][:, dim_adj] for item in rows)
    counts = shape[:, list(input._ragged_dims)].prod(dim=1)
    offsets = F.pad(counts.cumsum(0), (1, 0)).to(dtype=input._offsets.dtype)
    offsets_device = offsets.to(input.device)
    prefix = torch.zeros_like(counts, device=input.device)
    destinations = []
    for _values, operand_shape, batch, coordinates, _valid in rows:
        coordinates[dim_adj] = coordinates[dim_adj] + prefix.index_select(0, batch)
        positions = _diff_positions(shape, input._ragged_dims, batch, coordinates)
        destinations.append(offsets_device.index_select(0, batch) + positions)
        prefix = prefix + operand_shape[:, dim_adj].to(input.device)
    merged = torch.cat([item[0] for item in rows], dim=0)
    destination = torch.cat(destinations)
    if any(item[4] is not None for item in rows):
        valid = torch.cat([torch.ones_like(item[2], dtype=torch.bool) if item[4] is None else item[4] for item in rows])
        invalid_rank = (~valid).to(torch.long).cumsum(0) - 1
        destination = torch.where(valid, destination, offsets_device[-1] + invalid_rank)
    joined = torch.empty_like(merged).index_copy(0, destination, merged)
    return joined, shape, offsets


def _diff_packed_ragged(
    input: NestedTensor, n: int, dim_adj: int, prepend: Tensor | None = None, append: Tensor | None = None
) -> NestedTensor:
    r"""Select each segment's valid windows after one native packed difference."""
    from .aten_functions import _packed_with_shape, _tensor_backed_ragged_offsets
    from .nested_tensor import _layout_scalar

    boundaries = prepend is not None or append is not None
    if boundaries:
        values, shape, source_offsets = _diff_joined_rows(input, dim_adj, prepend, append)
    else:
        values, shape, source_offsets = input.values(), input._physical_shape, input._offsets
    lengths = shape[:, dim_adj]
    physical_shape = shape.clone()
    physical_shape[:, dim_adj] = (lengths - n).clamp_min(0)
    ragged = input._ragged_dims
    counts = physical_shape[:, list(ragged)].prod(dim=1)
    offsets = F.pad(counts.cumsum(0), (1, 0)).to(dtype=input._offsets.dtype)
    device = values.device
    empty_features = math.prod(values.shape[1:]) == 0
    source_offsets = source_offsets.to(device=device, dtype=torch.long)
    order = tuple(dim for dim in ragged if dim != dim_adj) + (dim_adj,)
    batch_size = _batch_size(input)
    if dim_adj != ragged[-1] and batch_size and not empty_features:
        indices = torch.arange(values.shape[0], device=device)
        if boundaries:
            batch = torch.searchsorted(source_offsets[1:], indices, right=True).clamp_max(batch_size - 1)
            local = indices - source_offsets.index_select(0, batch)
        else:
            batch, local = input._packed_batch_local_indices(device=device)
        coordinates = _diff_coordinates(shape, ragged, batch, local)
        positions = _diff_positions(shape, order, batch, coordinates)
        positions = positions + source_offsets.index_select(0, batch)
        positions = torch.where(indices < source_offsets[-1], positions, indices)
        values = torch.empty_like(values).index_copy(0, positions, values)
    # Discard cross-segment windows. Native diff's linear backward does not
    # read their input values, including NaNs in unused dense boundary padding.
    output_values = torch.diff(values, n=n, dim=0)
    if batch_size:
        total = _layout_scalar(counts.sum())
        torch._check(total >= 0)
        if empty_features:
            output_values = output_values.reshape(total, *values.shape[1:])
        else:
            torch._check(total <= values.shape[0])
            batch = torch.repeat_interleave(
                torch.arange(batch_size, device=device), counts.to(device=device), output_size=total
            )
            local = torch.arange(total, device=device) - offsets.to(device=device).index_select(0, batch)
            coordinates = _diff_coordinates(physical_shape, ragged, batch, local)
            rows = _diff_positions(shape, order, batch, coordinates)
            rows = rows + source_offsets.index_select(0, batch)
            # Keep the gather source nonempty when every segment is shorter than n.
            output_values = torch.cat((output_values, output_values.new_zeros((1, *output_values.shape[1:]))), dim=0)
            output_values = output_values.index_select(0, rows)
    physical_dims = list(input._max_physical_dims())
    if boundaries and batch_size:
        maximum = _layout_scalar(physical_shape[:, dim_adj].max())
        torch._check(maximum >= 0)
        physical_dims[dim_adj] = maximum
    else:
        added = 0
        for boundary in (prepend, append):
            if boundary is not None:
                added += boundary.shape[_logical_dim_for_element_dim(input, dim_adj)]
        physical_dims[dim_adj] = torch.sym_max(physical_dims[dim_adj] + added - n, 0)
    splits = (
        (offsets,) if len(ragged) == 1 else _tensor_backed_ragged_offsets(physical_shape, ragged, dtype=offsets.dtype)
    )
    output = _packed_with_shape(
        input,
        output_values,
        physical_shape,
        input._logical_shape_from_physical_dims(physical_dims),
        offsets=offsets,
        permutation=input._permutation,
        force_explicit_ragged_dims=input._ragged_dims,
        ragged_offsets=splits,
    )
    if "_compile_ragged_extents" not in vars(output):
        output._ragged_extents = output._new_ragged_extents()
    return output


def _diff_coordinates(shape: Tensor, order: tuple[int, ...], batch: Tensor, local: Tensor) -> dict[int, Tensor]:
    sizes = shape.to(device=local.device, dtype=torch.long).index_select(0, batch)
    coordinates = {}
    for dim in reversed(order):
        width = sizes[:, dim].clamp_min(1)
        coordinates[dim] = local.remainder(width)
        local = torch.div(local, width, rounding_mode="floor")
    return coordinates


def _diff_positions(shape: Tensor, order: tuple[int, ...], batch: Tensor, coordinates: dict[int, Tensor]) -> Tensor:
    sizes = shape.to(device=batch.device, dtype=torch.long).index_select(0, batch)
    positions = torch.zeros_like(batch)
    for dim in order:
        positions = positions * sizes[:, dim] + coordinates[dim]
    return positions


@NestedTensorFuncRegistry.implement(torch.cat)
def cat(tensors: tuple[Tensor | NestedTensor, ...], dim: int = 0):
    r"""
    Concatenates the given sequence of tensors in `tensors` in the given dimension.
    See also [torch.cat][].

    Args:
        tensors: Sequence of tensors or NestedTensors to concatenate.
        dim: Dimension along which to concatenate.

    Returns:
        Tensor | NestedTensor: The concatenated result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> out = torch.cat((nt, nt), dim=0)
        >>> ref = torch.cat((nt.tensor, nt.tensor), dim=0)
        >>> torch.equal(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    ref = next((t for t in tensors if isinstance(t, NestedTensor)), None)
    if ref is None:
        return torch.cat(tensors, dim=dim)

    # Validate all NestedTensor inputs share structural metadata
    first_idx = next(i for i, t in enumerate(tensors) if isinstance(t, type(ref)))
    first_meta = (ref.batch_first, ref.padding_value, ref.mask_value)
    for idx, t in enumerate(tensors):
        if not isinstance(t, type(ref)):
            continue
        current_meta = (t.batch_first, t.padding_value, t.mask_value)
        if current_meta != first_meta:
            raise ValueError(
                "torch.cat for NestedTensor requires all NestedTensor inputs to share "
                "batch_first, padding_value, and mask_value, but got "
                f"tensors[{first_idx}]=(batch_first={ref.batch_first}, "
                f"padding_value={ref.padding_value}, mask_value={ref.mask_value}) and "
                f"tensors[{idx}]=(batch_first={t.batch_first}, "
                f"padding_value={t.padding_value}, mask_value={t.mask_value})."
            )

    dim = _normalize_dim(dim, ref.dim())
    if not 0 <= dim < ref.dim():
        raise IndexError("Dimension out of range")
    batch_dim = _get_batch_dim(ref)

    def _dense_empty_is_identity(tensor) -> bool:
        if not torch.is_tensor(tensor) or tensor.numel() != 0:
            return False
        if tensor.dim() == 1 and tensor.shape[0] == 0:
            return True
        if dim != batch_dim:
            return False
        if tensor.dim() != ref.dim() or tensor.shape[dim] != 0:
            return False
        return all(axis == dim or tensor.shape[axis] == ref.shape[axis] for axis in range(ref.dim()))

    # Empty operands contribute no samples, but still participate in dtype
    # promotion and autograd. A singleton cat must also allocate fresh storage.
    active, empty = [], []
    for tensor in tensors:
        if isinstance(tensor, NestedTensor):
            if dim == batch_dim and _batch_size(tensor) == 0:
                empty.append(tensor.values().reshape(-1))
                continue
        elif _dense_empty_is_identity(tensor):
            empty.append(tensor.reshape(-1))
            continue
        elif dim == batch_dim:
            tensor = NestedTensor([tensor], **ref._meta())
        active.append(tensor)
    if not active:
        return ref._packed_like_unchecked(torch.cat(empty).reshape(ref.values().shape))
    if empty or len(active) == 1:
        # Include the empty inputs before any lower-precision intermediate
        # can round an integer value. Their gradients flow through this cat.
        position = next(i for i, tensor in enumerate(active) if isinstance(tensor, NestedTensor))
        source = active[position]
        dtype = source.dtype
        for tensor in tensors:
            dtype = torch.promote_types(dtype, tensor.dtype)
        values = torch.cat((source.values().to(dtype), *empty))
        active[position] = source._packed_like_unchecked(values)
        if len(active) == 1:
            return active[0]

    tensors = tuple(active)
    if dim == batch_dim:
        merged = NestedTensor._cat_batch_packed(tensors)
        if merged is not None:
            return merged._packed_like_unchecked(merged.values(), reuse_wrapper=True)
        # The packed merge needs one shared layout; concatenation itself does not. A batch of
        # one, or one whose lengths happen to be equal, infers a ragged dim from nothing, so
        # layouts that disagree only by inference still describe samples that belong in one
        # batch. Rebuild those from the elements. What has no concatenation at all is a
        # dimension every operand holds fixed at conflicting extents -- the result would report
        # a ragged dim no operand has, which is the shape dense torch rejects outright.
        _reject_batch_cat_that_ragged_a_shared_static_dim(tensors)
        _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "torch_functions.cat")
        if _is_compiling():
            _compile_unsupported("torch.cat along the batch dimension", "the operand layouts differ and are rebuilt")
        rebuilt: list = []
        for operand in tensors:
            rebuilt.extend(operand._storage)
        return NestedTensor(rebuilt, **ref._meta())

    first: NestedTensor = ref  # the first NestedTensor input (tensors[0] may be dense)
    nt_lengths = [_batch_size(t) for t in tensors if isinstance(t, NestedTensor)]
    if any(length != _batch_size(first) for length in nt_lengths):
        raise ValueError(
            "NestedTensor cat along non-batch dim requires the same batch length, " f"but got lengths {nt_lengths}."
        )
    dim_logical = _normalize_dim(dim, first.dim())
    for tensor in tensors:
        if isinstance(tensor, NestedTensor):
            continue
        # A dense input is concatenated per element by splitting along the batch dim. Its
        # logical shape must match the NestedTensor on every axis except the batch dim and
        # the concatenation dim (only the padded ragged axes are cropped per element below).
        if tensor.dim() != first.dim():
            raise NotImplementedError(
                f"NestedTensor cat with a dense input requires matching ndim, "
                f"but got dense ndim {tensor.dim()} vs NestedTensor ndim {first.dim()}."
            )
        for axis in range(first.dim()):
            if axis == dim_logical:
                continue  # the concatenation axis may differ in size
            if tensor.shape[axis] != first.shape[axis]:
                raise ValueError(
                    f"NestedTensor cat with a dense input requires matching size at dim {axis}, "
                    f"but got dense {tensor.shape[axis]} vs NestedTensor {first.shape[axis]}."
                )

    dim_adj = _translate_dim(first, dim)
    packed = _cat_packed_non_batch(tensors, first, dim_adj)
    if packed is not None:
        return packed

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "torch_functions.cat")
    if _is_compiling():
        _compile_unsupported("torch.cat", "a dense operand is replayed once per sample")
    varying = set(first._varying_dims)  # element-dim indices that carry ragged padding

    def _element(tensor, i):
        if isinstance(tensor, NestedTensor):
            return tensor._storage[i]
        elem = first._storage[i]
        sub = tensor.select(batch_dim, i)
        index = tuple(
            slice(0, elem.shape[axis]) if (axis in varying and axis != dim_adj) else slice(None)
            for axis in range(sub.dim())
        )
        return sub[index]

    storage = [torch.cat([_element(t, i) for t in tensors], dim=dim_adj) for i in range(_batch_size(first))]
    return NestedTensor(storage, **first._meta())


def _cat_packed_non_batch(tensors, first: NestedTensor, dim_adj: int):
    r"""
    Concatenate along a per-element dim on the packed buffers, or return ``None``.

    A static dim owns one packed axis, so the dense kernel runs on ``concat`` unchanged. The
    sole ragged dim is packed dim 0, where concatenation interleaves the operands: every
    sample's rows from operand 0 come first, then its rows from operand 1, and so on. That
    reordering is one scatter of positions rather than one ``cat`` per sample.
    """
    from .aten_functions import (
        _packed_metadata_permute,
        _packed_sole_ragged_dim,
        _packed_static_dim,
        _packed_with_shape,
    )
    from .nested_tensor import NestedTensor

    if not all(isinstance(tensor, NestedTensor) for tensor in tensors):
        packed_tensors = []
        for tensor in tensors:
            if isinstance(tensor, NestedTensor):
                packed_tensors.append(tensor)
            else:
                packed = _cat_logical_dense_operand(first, tensor, dim_adj)
                if packed is None:
                    return None
                packed_tensors.append(packed)
        tensors = tuple(packed_tensors)
    if any(tensor.batch_first != first.batch_first or tensor.device != first.device for tensor in tensors):
        return None
    ragged_result = _cat_packed_ragged_axis(tensors, dim_adj)
    if ragged_result is not None:
        return ragged_result
    if any(tensor.values().dim() != first.values().dim() for tensor in tensors):
        return None

    aligned_tensors = []
    target_static = first._static_dims
    for tensor in tensors:
        if tensor._permutation == first._permutation:
            aligned_tensors.append(tensor)
            continue
        if tensor._ragged_dims != first._ragged_dims or set(tensor._static_dims) != set(target_static):
            return None
        values_order = (0, *(1 + tensor._static_dims.index(dim) for dim in target_static))
        aligned_tensors.append(
            _packed_with_shape(
                tensor,
                tensor.values().permute(values_order),
                tensor._physical_shape,
                tensor._logical_shape,
                permutation=first._permutation,
                packed_sizes=tensor._packed_sizes,
                element_shapes=tensor._element_shapes,
                preserve_ragged_offsets=True,
            )
        )
    tensors = tuple(aligned_tensors)

    values_dim = _packed_static_dim(first, dim_adj)
    if values_dim is not None:
        if any(not first._has_same_structure(tensor) for tensor in tensors):
            return None
        replacement = {dim_adj: builtins.sum(int(tensor.values().shape[values_dim]) for tensor in tensors)}
        shape, packed_sizes, element_shapes = first._shape_meta_from_components(replace_dims=replacement)
        return _packed_with_shape(
            first,
            torch.cat([tensor.values() for tensor in tensors], dim=values_dim),
            shape,
            first._logical_shape_from_components(replace_dims=replacement),
            permutation=first._permutation,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            preserve_ragged_offsets=True,
        )

    if not _packed_sole_ragged_dim(first, dim_adj) or any(tensor._ragged_rank != 1 for tensor in tensors):
        return None
    if any(tensor._ragged_dims != first._ragged_dims for tensor in tensors):
        return None

    device = first.values().device
    # Offsets are the running sums of the segment lengths, so the output's offsets are the
    # operands' offsets added position by position -- no length has to be read back to Python.
    new_offsets = tensors[0]._offsets.clone()
    for tensor in tensors[1:]:
        new_offsets = new_offsets + tensor._offsets
    packed_values = torch.cat([tensor.values() for tensor in tensors], dim=0)
    total = packed_values.shape[0]
    destinations = []
    prefix = torch.zeros_like(first._offsets[:-1], device=device, dtype=torch.long)
    new_offsets_dev = new_offsets.to(device=device, dtype=torch.long)
    for tensor in tensors:
        offsets = tensor._offsets.to(device=device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        rows = tensor.values().shape[0]
        batch_index = torch.repeat_interleave(
            torch.arange(_batch_size(tensor), device=device, dtype=torch.long), lengths, output_size=rows
        )
        local = torch.arange(rows, device=device, dtype=torch.long) - offsets[:-1][batch_index]
        destinations.append(new_offsets_dev[:-1][batch_index] + prefix[batch_index] + local)
        prefix = prefix + lengths
    destination = torch.cat(destinations, dim=0)
    source = torch.empty((total,), device=device, dtype=torch.long).scatter_(
        0, destination, torch.arange(total, device=device, dtype=torch.long)
    )
    values = packed_values.index_select(0, source)

    physical_shape = first._physical_shape.clone()
    physical_shape[:, dim_adj] = builtins.sum(tensor._physical_shape[:, dim_adj] for tensor in tensors)
    output = first.packed_with_lengths(values, physical_shape[:, dim_adj])
    if first._permutation != tuple(range(len(first._permutation))):
        canonical = output
        order = tuple(first._permutation.index(dim) for dim in range(len(first._permutation)))
        output = cast(NestedTensor, _packed_metadata_permute(canonical, order))
        binding = vars(canonical).get("_compile_ragged_extents")
        if binding is not None:
            output._ragged_extents = binding
    return output


def _cat_packed_ragged_axis(tensors: tuple[NestedTensor, ...], dim_adj: int):
    r"""Concatenate packed rows when only the joining axis changes ragged membership.

    The nonjoining element extents are identical. A static joining axis becomes
    another packed coordinate by a view; all operands then map directly into the
    common output row order, without rebuilding individual elements.
    """
    from .aten_functions import _is_fake_tensor, _packed_with_shape

    reference = next((tensor for tensor in tensors if dim_adj in tensor._ragged_dims), None)
    if reference is None:
        return None
    if _batch_size(reference) and all(
        tensor._ragged_dims == reference._ragged_dims and tensor._ragged_rank == 1 for tensor in tensors
    ):
        return None  # For nonempty batches, segment offsets suffice for a single ragged axis.
    nonjoining_ragged = set(reference._ragged_dims) - {dim_adj}
    rank = int(reference._physical_shape.size(1))
    if any(
        set(tensor._ragged_dims) - {dim_adj} != nonjoining_ragged or int(tensor._physical_shape.size(1)) != rank
        for tensor in tensors
    ):
        return None
    other_dims = [axis for axis in range(rank) if axis != dim_adj]
    runtime_assert = _is_compiling() or _is_fake_tensor(reference._physical_shape)
    for tensor in tensors:
        if not type(reference)._meta_tensor_equal(
            reference._physical_shape[:, other_dims],
            tensor._physical_shape[:, other_dims],
            "Sizes of tensors must match except in the concatenation dimension",
            runtime_assert=runtime_assert,
        ):
            raise RuntimeError("Sizes of tensors must match except in the concatenation dimension")

    physical_shape = reference._physical_shape.clone()
    physical_shape[:, dim_adj] = builtins.sum(tensor._physical_shape[:, dim_adj] for tensor in tensors)
    packed_sizes_tensor = physical_shape[:, list(reference._ragged_dims)].prod(dim=-1)
    offsets = F.pad(packed_sizes_tensor.cumsum(0), (1, 0))
    # Changing true joining lengths changes their padded maximum. Reading that
    # metadata remains the same eager contract as the existing rebuilt cat path.
    if not _batch_size(reference):
        extents = list(reference._max_physical_dims())
        extents[dim_adj] = builtins.sum(tensor._max_physical_dims()[dim_adj] for tensor in tensors)
        outer_size = reference._logical_shape_from_physical_dims(extents)
    elif _is_compiling() or _is_fake_tensor(physical_shape):
        _compile_unsupported("torch.cat", "the new joining-axis padded extent is data-dependent")
    else:
        outer_size = reference._logical_shape_from_physical_dims(physical_shape.amax(dim=0).tolist())
    device = reference.device
    shape_device = physical_shape.to(device=device)
    offsets_device = offsets.to(device=device)
    joining_prefix = torch.zeros_like(physical_shape[:, dim_adj], device=device)
    values = []
    destinations = []
    static_dims = reference._static_dims
    for tensor in tensors:
        batch, local = tensor._packed_batch_local_indices(device=device)
        coordinates = dict(zip(tensor._varying_dims, tensor._packed_varying_coords(batch, local), strict=True))
        if dim_adj in tensor._ragged_dims:
            value_order = (0, *(1 + tensor._static_dims.index(axis) for axis in static_dims))
            operand_values = tensor.values().permute(value_order)
        else:
            joining_values_dim = 1 + tensor._static_dims.index(dim_adj)
            value_order = (0, joining_values_dim, *(1 + tensor._static_dims.index(axis) for axis in static_dims))
            operand_values = tensor.values().permute(value_order)
            joining_size = operand_values.shape[1]
            batch = batch[:, None].expand(-1, joining_size).flatten()
            coordinates = {
                axis: coordinate[:, None].expand(-1, joining_size).flatten() for axis, coordinate in coordinates.items()
            }
            coordinates[dim_adj] = (
                torch.arange(joining_size, device=device).expand(operand_values.shape[0], -1).flatten()
            )
            operand_values = operand_values.flatten(0, 1)
        coordinates[dim_adj] = coordinates[dim_adj] + joining_prefix[batch]
        destination = offsets_device[batch]
        stride = torch.ones_like(destination)
        for axis in reversed(reference._ragged_dims):
            destination = destination + coordinates[axis] * stride
            stride = stride * shape_device[batch, axis]
        destinations.append(destination)
        values.append(operand_values)
        joining_prefix = joining_prefix + tensor._physical_shape[:, dim_adj].to(device=device)

    merged = torch.cat(values, dim=0)
    destination = torch.cat(destinations)
    source = torch.empty_like(destination).scatter_(0, destination, torch.arange(merged.shape[0], device=device))
    return _packed_with_shape(
        reference,
        merged.index_select(0, source),
        physical_shape,
        outer_size,
        offsets=offsets,
        permutation=reference._permutation,
        force_explicit_ragged_dims=reference._ragged_dims,
    )


def _cat_logical_dense_operand(first: NestedTensor, tensor: Tensor, dim_adj: int):
    r"""Pack one logical dense cat operand without treating its joining axis as padding."""
    from .aten_functions import _pack_uniform_logical_dense, _packed_with_shape

    if dim_adj in first._ragged_dims:
        if len(first._ragged_dims) != 1:
            return None
        return _pack_uniform_logical_dense(first, tensor)

    # A static concatenation axis changes only that tail extent. Other ragged
    # coordinates retain the first operand's true topology, so read only those
    # positions from the already-dense operand rather than its padded rows.
    batch_dim = _get_batch_dim(first)
    size = int(tensor.shape[_logical_dim_for_element_dim(first, dim_adj)])
    view = tensor.movedim(batch_dim, 0).permute(0, *(1 + axis for axis in first._permutation))
    if first._ragged_dims:
        batch, local = first._packed_batch_local_indices(device=tensor.device)
        coordinates = first._packed_varying_coords(batch, local, device=tensor.device)
        values = view[(batch, *coordinates)]
    else:
        values = view
    shape, packed_sizes, element_shapes = first._shape_meta_from_components(replace_dims={dim_adj: size})
    return _packed_with_shape(
        first,
        values,
        shape,
        first._logical_shape_from_components(replace_dims={dim_adj: size}),
        permutation=first._permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


# Aliases for torch.cat
for _alias in (torch.concat, torch.concatenate):

    @NestedTensorFuncRegistry.implement(_alias, compile_safe=True)
    def _cat_alias(tensors, dim: int = 0, _fn=_alias):  # noqa: B023 — default binds loop var
        return torch.cat(tuple(tensors), dim=dim)


# ``vstack``/``hstack``/``dstack`` are ``cat`` on a fixed axis of the *logical* shape. Left
# unregistered they decompose per element, where that axis is a different dimension: on a
# ``(B, L, C)`` NestedTensor ``vstack`` would concatenate the ragged dim instead of the batch.


@NestedTensorFuncRegistry.implement(torch.vstack, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.row_stack, compile_safe=True)
def vstack(tensors):
    r"""Concatenate along logical dimension 0. See also [torch.vstack][]."""
    return torch.cat(tuple(tensors), dim=0)


@NestedTensorFuncRegistry.implement(torch.hstack, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.column_stack, compile_safe=True)
def hstack(tensors):
    r"""Concatenate along logical dimension 1. See also [torch.hstack][]."""
    tensors = tuple(tensors)
    return torch.cat(tensors, dim=0 if tensors[0].dim() == 1 else 1)


@NestedTensorFuncRegistry.implement(torch.dstack, compile_safe=True)
def dstack(tensors):
    r"""Concatenate along logical dimension 2. See also [torch.dstack][]."""
    tensors = tuple(tensors)
    if tensors[0].dim() >= 3:
        return torch.cat(tensors, dim=2)
    # ``atleast_3d`` appends the missing axis, so a 2-D logical operand contributes one column.
    return torch.cat(tuple(tensor.unsqueeze(-1) for tensor in tensors), dim=2)


def _broadcast_same_structure_tensors_packed(tensors):
    r"""Broadcast one packed topology and logically aligned dense operands."""
    from .aten_functions import _packed_with_static_tail_from_values
    from .nested_tensor import NestedTensor
    from .ops import _resolve_dense_for_values

    ref = next((tensor for tensor in tensors if isinstance(tensor, NestedTensor)), None)
    if ref is None:
        return None

    nested = tuple(tensor for tensor in tensors if isinstance(tensor, NestedTensor))
    if any(not ref._has_same_structure(tensor) for tensor in nested):
        return None
    common_values = torch.broadcast_tensors(*(tensor.values() for tensor in nested))
    common_ref = ref
    if common_values[0].shape[1:] != ref.values().shape[1:]:
        common_ref = _packed_with_static_tail_from_values(ref, common_values[0])

    values = []
    sources = []
    for tensor in tensors:
        if isinstance(tensor, NestedTensor):
            value = tensor.values()
            source = tensor
        else:
            if tensor.dim() == 0:
                value = tensor
            else:
                value = _resolve_dense_for_values(common_ref, tensor)
                if value is None:
                    return None
            source = ref
        values.append(value)
        sources.append(source)

    broadcast_values = torch.broadcast_tensors(*values)
    return tuple(
        (
            source._packed_like_unchecked(value)
            if value.shape[1:] == source.values().shape[1:]
            else _packed_with_static_tail_from_values(source, value)
        )
        for source, value in zip(sources, broadcast_values)
    )


def _broadcast_nested_tensors_packed(tensors):
    r"""Broadcast same-batch NestedTensor operands directly in packed layout."""
    from .nested_tensor import NestedTensor
    from .ops import _broadcast_layout_reference

    if not tensors or not all(isinstance(t, NestedTensor) for t in tensors):
        return None

    ref = _broadcast_layout_reference(tensors)
    empty = _batch_size(ref) == 0
    if not empty and any(t.device != ref.device for t in tensors):
        return None

    source_shapes = []
    for tensor in tensors:
        if empty:
            source_shapes.append(())
        elif tensor._element_shapes is None:
            from .aten_functions import _is_fake_tensor

            if _is_compiling() or _is_fake_tensor(tensor._physical_shape):
                _compile_unsupported(
                    "torch.broadcast_tensors",
                    "tensor-backed per-element broadcast shape synthesis is not implemented",
                )
            source_shapes.append(tuple(type(tensor)._trim_shape(shape) for shape in tensor._physical_shape.tolist()))
        else:
            source_shapes.append(tensor._element_shapes)

    output_shapes = []
    for index in range(_batch_size(ref)):
        try:
            output_shapes.append(tuple(torch.broadcast_shapes(*(shapes[index] for shapes in source_shapes))))
        except RuntimeError:
            return None
    output_shapes = tuple(output_shapes)
    if empty:
        output_extents = tuple(torch.broadcast_shapes(*(tensor._max_physical_dims() for tensor in tensors)))
        output_rank = len(output_extents)
        inferred_output_varying = ()
    else:
        output_rank = len(output_shapes[0])
        output_extents = tuple(builtins.max(shape[dim] for shape in output_shapes) for dim in range(output_rank))
        inferred_output_varying, _ = type(ref)._pack_layout_from_element_shapes(output_shapes)
    if output_rank == 0 and not empty:
        return None

    declared_orders = []
    for tensor, shapes in zip(tensors, source_shapes):
        if not tensor._ragged_dims_explicit and not empty:
            continue
        source_rank = tensor._physical_shape.size(1) if empty else len(shapes[0])
        align = output_rank - source_rank
        if align < 0:
            return None
        mapped = tuple(align + int(dim) for dim in tensor._ragged_dims)
        if any(dim < 0 or dim >= output_rank for dim in mapped):
            return None
        declared_orders.append(mapped)

    output_ragged_dims = None
    if declared_orders:
        topology_dims = set()
        if not empty:
            reference_shape = output_shapes[0]
            topology_dims.update(
                dim
                for dim in range(output_rank)
                if any(shape[dim] != reference_shape[dim] for shape in output_shapes[1:])
            )
        topology_dims.update(dim for order in declared_orders for dim in order)
        successors = {dim: set() for dim in topology_dims}
        indegree = dict.fromkeys(topology_dims, 0)
        for order in declared_orders:
            for before, after in zip(order, order[1:]):
                if after not in successors[before]:
                    successors[before].add(after)
                    indegree[after] += 1

        ordered = []
        remaining = set(topology_dims)
        while remaining:
            candidate = next(
                (dim for dim in range(output_rank) if dim in remaining and indegree[dim] == 0),
                None,
            )
            if candidate is None:
                if empty:
                    raise ValueError("torch.broadcast_tensors requires compatible ragged axis orders")
                return None
            remaining.remove(candidate)
            ordered.append(candidate)
            for successor in successors[candidate]:
                indegree[successor] -= 1
        output_varying = tuple(ordered)
        output_ragged_dims = output_varying
    else:
        output_varying = inferred_output_varying
    output_static = tuple(dim for dim in range(output_rank) if dim not in output_varying)
    output_permutation = output_varying + output_static
    packed_sizes = tuple(type(ref)._packed_size_from_shape(shape, output_varying) for shape in output_shapes)
    output_offsets = type(ref)._offsets_from_sizes(packed_sizes, dtype=ref._offsets.dtype)
    output_shape = ref._physical_shape.new_tensor(output_shapes).reshape(_batch_size(ref), output_rank)
    output_logical_shape = ref._logical_shape_from_physical_dims(output_extents)

    if empty:
        values_shape = (0, *(output_extents[dim] for dim in output_static))
        return tuple(
            type(tensor).from_packed(
                tensor.values().reshape(values_shape),
                output_offsets,
                output_shape,
                permutation=output_permutation,
                ragged_dims=output_ragged_dims,
                batch_first=ref.batch_first,
                padding_value=tensor.padding_value,
                mask_value=tensor.mask_value,
                pin_memory=tensor._pin_memory,
                outer_size=output_logical_shape,
                packed_sizes=(),
                element_shapes=(),
                validate=False,
            )
            for tensor in tensors
        )

    output_offsets_device = output_offsets.to(device=ref.device, dtype=torch.long)
    flat_idx = torch.arange(int(output_offsets[-1]), device=ref.device, dtype=torch.long)
    batch_idx = torch.searchsorted(output_offsets_device[1:], flat_idx, right=True)
    local_idx = flat_idx - output_offsets_device[batch_idx]
    output_shape_device = output_shape.to(device=ref.device, dtype=torch.long)

    output_coords: dict[int, Tensor] = {}
    if output_varying:
        varying_sizes = output_shape_device[:, list(output_varying)][batch_idx]
        strides = torch.ones_like(varying_sizes)
        running = torch.ones(varying_sizes.size(0), dtype=torch.long, device=ref.device)
        for dim in range(varying_sizes.size(1) - 1, -1, -1):
            strides[:, dim] = running
            running = running * varying_sizes[:, dim]
        remainder = local_idx
        for position, dim in enumerate(output_varying):
            coord = remainder // strides[:, position]
            output_coords[int(dim)] = coord
            remainder = remainder - coord * strides[:, position]

    def _values_for(tensor: NestedTensor, shapes: tuple[tuple[int, ...], ...]) -> Tensor | None:
        source_rank = len(shapes[0])
        align = output_rank - source_rank
        if align < 0:
            return None
        source_varying = tensor._varying_dims
        source_static = tensor._static_dims
        source_shape_device = tensor._physical_shape.to(device=tensor.device, dtype=torch.long)
        source_offsets = tensor._offsets.to(device=tensor.device, dtype=torch.long)

        source_local = torch.zeros_like(local_idx, device=tensor.device)
        if source_varying:
            sizes = source_shape_device[:, list(source_varying)][batch_idx]
            strides = torch.ones_like(sizes)
            running = torch.ones(sizes.size(0), dtype=torch.long, device=tensor.device)
            for dim in range(sizes.size(1) - 1, -1, -1):
                strides[:, dim] = running
                running = running * sizes[:, dim]
            for position, source_dim in enumerate(source_varying):
                output_dim = align + int(source_dim)
                if output_dim not in output_coords:
                    return None
                coord = output_coords[output_dim].to(device=tensor.device)
                coord = torch.where(sizes[:, position] == 1, torch.zeros_like(coord), coord)
                source_local = source_local + coord * strides[:, position]
        source_flat = source_offsets[batch_idx.to(device=tensor.device)] + source_local
        selected = tensor.values()[source_flat]

        kept_static_dims = list(source_static)
        for source_dim in tuple(source_static):
            output_dim = align + int(source_dim)
            if output_dim in output_static:
                continue
            coord = output_coords[output_dim].to(device=tensor.device)
            source_sizes = source_shape_device[:, int(source_dim)][batch_idx]
            coord = torch.where(source_sizes == 1, torch.zeros_like(coord), coord)
            tail_dim = 1 + kept_static_dims.index(int(source_dim))
            index_shape = [selected.shape[0], *([1] * (selected.dim() - 1))]
            gather_shape = list(selected.shape)
            gather_shape[tail_dim] = 1
            gather = coord.reshape(index_shape).expand(gather_shape)
            selected = selected.gather(tail_dim, gather).squeeze(tail_dim)
            kept_static_dims.remove(int(source_dim))

        ordered_existing = [
            output_dim - align
            for output_dim in output_static
            if 0 <= output_dim - align < source_rank and output_dim - align in kept_static_dims
        ]
        if len(ordered_existing) > 1:
            perm = [0, *(1 + kept_static_dims.index(dim) for dim in ordered_existing)]
            selected = selected.permute(perm)

        reshape_tail = []
        for output_dim in output_static:
            source_dim = output_dim - align
            if 0 <= source_dim < source_rank and source_dim in kept_static_dims:
                reshape_tail.append(shapes[0][source_dim])
            else:
                reshape_tail.append(1)
        output_tail = [output_shapes[0][dim] for dim in output_static]
        selected = selected.reshape(selected.shape[0], *reshape_tail)
        return selected.expand(selected.shape[0], *output_tail).contiguous()

    outputs = []
    for tensor, shapes in zip(tensors, source_shapes):
        values = _values_for(tensor, shapes)
        if values is None:
            return None
        result = type(tensor)._from_packed_raw(
            values,
            output_offsets,
            output_shape,
            permutation=output_permutation,
            ragged_dims=output_ragged_dims,
            batch_first=ref.batch_first,
            padding_value=tensor.padding_value,
            mask_value=tensor.mask_value,
            pin_memory=tensor._pin_memory,
            outer_size=output_logical_shape,
            packed_sizes=packed_sizes,
            element_shapes=output_shapes,
            validate=False,
        )
        outputs.append(result._packed_like_unchecked(values, reuse_wrapper=True))
    return tuple(outputs)


@NestedTensorFuncRegistry.implement(torch.broadcast_tensors, compile_safe=True)
def broadcast_tensors(*tensors):
    r"""
    Broadcast a mix of NestedTensors / dense tensors, per element.

    [torch.broadcast_tensors][] computes a single broadcast shape from the operands' shapes,
    which for a NestedTensor would use the padded/max length, so every element would be
    (wrongly) broadcast to the batch maximum. Instead broadcast each element independently to
    its own ragged shape and re-nest. This is what makes a per-sample outer product such as
    ``torch.broadcast_tensors(nt.unsqueeze(1), nt.unsqueeze(2))`` yield ragged ``(L_i, L_i, ...)``
    grids rather than a uniform ``(L_max, L_max, ...)`` one.

    Operands sharing one packed ragged topology broadcast their static axes
    directly. Dense operands use the same logical alignment as binary
    operations, including one scalar or static-tail slab per sample. This path
    also supports tensor-backed layouts without per-element Python shapes and
    fullgraph compilation; constructing a new ragged topology remains eager.
    All results share one owner placement. When input placements differ, the
    highest physical rank supplies that layout, with ties resolved by the
    first NestedTensor; the sample owners still pair independently of their
    displayed logical axis.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor([torch.arange(2.0), torch.arange(3.0)])
        >>> a, b = torch.broadcast_tensors(nt.unsqueeze(1), nt.unsqueeze(2))
        >>> [tuple(x.shape) for x in a]
        [(2, 2), (3, 3)]
        >>> bool((a[0] == torch.tensor([[0.0, 1.0], [0.0, 1.0]])).all())
        True
    """
    from .nested_tensor import NestedTensor
    from .ops import _broadcast_layout_reference

    ref = _broadcast_layout_reference(tensors)
    if ref is None:
        return torch.broadcast_tensors(*tensors)
    n = _batch_size(ref)
    for t in tensors:
        if isinstance(t, NestedTensor) and _batch_size(t) != n:
            raise ValueError(
                "torch.broadcast_tensors requires all NestedTensor operands to share the batch "
                f"length, but got {_batch_size(t)} and {n}."
            )

    if n == 0 and all(isinstance(tensor, NestedTensor) for tensor in tensors):
        return _broadcast_nested_tensors_packed(tensors)

    packed = _broadcast_same_structure_tensors_packed(tensors)
    if packed is None:
        if _is_compiling():
            _compile_unsupported(
                "torch.broadcast_tensors",
                "compile-safe broadcasting requires a common packed topology and alignable dense operands",
            )
        packed = _broadcast_nested_tensors_packed(tensors)
    if packed is not None:
        return packed

    def _element(tensor, index: int):
        if isinstance(tensor, NestedTensor):
            return tensor._storage[index]
        # One reading of a dense operand, shared with the binary and ternary handlers: the batch
        # dimension participates only when the operand carries an axis there, so a shorter
        # operand whose leading extent happens to equal the batch size stays a tail broadcast.
        aligned = _dense_operand_for_element(ref, tensor, index, ref._storage[index])
        return tensor if aligned is None else aligned

    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "broadcast_tensors")
    with torch._C.DisableTorchFunctionSubclass():
        per_element = [torch.broadcast_tensors(*[_element(t, i) for t in tensors]) for i in range(n)]
    outputs = []
    for output_index, tensor in enumerate(tensors):
        meta_source = tensor if isinstance(tensor, NestedTensor) else ref
        metadata = dict(meta_source._meta(), batch_first=ref.batch_first)
        outputs.append(type(meta_source)([per_element[i][output_index] for i in range(n)], **metadata))
    return tuple(outputs)


@NestedTensorFuncRegistry.implement(torch.narrow)
@NestedTensorFuncRegistry.implement(torch.ops.aten.narrow.default)
def narrow(input: NestedTensor, dim: int, start, length: int):
    r"""
    Returns a narrowed selection of the input along one dimension.
    See also [torch.narrow][].

    ``dim`` numbers the logical shape, so the batch dimension selects samples and every other
    dimension selects positions inside each element.

    Args:
        input: The input NestedTensor.
        dim: The logical dimension to narrow.
        start: First position to keep. Negative counts back from the end of ``dim``.
        length: How many positions to keep.

    Returns:
        NestedTensor: The narrowed result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.arange(6.0).reshape(3, 2), torch.arange(10.0).reshape(5, 2))

        The batch dimension selects whole samples:
        >>> [tuple(part.shape) for part in torch.narrow(nt, 0, 0, 1)]
        [(3, 2)]

        A per-element dimension narrows every sample:
        >>> [tuple(part.shape) for part in torch.narrow(nt, 2, 0, 1)]
        [(3, 1), (5, 1)]
    """
    from .aten_functions import _static_subset_compile_safe, narrow_nested

    static = _static_subset_compile_safe((input, dim), {})
    if static and not _uses_packed_view_autograd(input):
        with torch._C.DisableTorchFunctionSubclass():
            return torch.narrow(input, dim, start, length)
    result = narrow_nested(input, dim, start, length)
    if not static and _normalize_dim(dim, input.dim()) != _get_batch_dim(input):
        result._gathered_subset = True
    return result


def _split_spans(extent: int, split_size_or_sections, op_name: str) -> tuple[tuple[int, int], ...]:
    r"""Return the ``(start, length)`` spans ``torch.split`` cuts an axis of ``extent`` into."""
    if isinstance(split_size_or_sections, int):
        if split_size_or_sections <= 0:
            raise ValueError("split_size must be a positive integer.")
        if extent == 0:
            return ((0, 0),)
        return tuple(
            (start, builtins.min(split_size_or_sections, extent - start))
            for start in range(0, extent, split_size_or_sections)
        )
    if not isinstance(split_size_or_sections, (list, tuple)):
        raise TypeError(f"split_size_or_sections must be int or a sequence of ints, got {type(split_size_or_sections)}")
    spans = []
    start = 0
    for section in split_size_or_sections:
        section = int(section)
        if section < 0:
            raise ValueError("split sections must be non-negative.")
        spans.append((start, section))
        start += section
    if start != extent:
        raise ValueError(f"{op_name} sections do not sum to the dimension size {extent}.")
    return tuple(spans)


def _chunk_spans(extent: int, chunks: int) -> tuple[tuple[int, int], ...]:
    r"""Return the ``(start, length)`` spans ``torch.chunk`` cuts an axis of ``extent`` into."""
    if chunks <= 0:
        raise ValueError("chunks must be a positive integer.")
    if extent == 0:
        # An empty axis still yields the requested number of empty chunks, unlike ``split``.
        return ((0, 0),) * chunks
    size = -(-extent // chunks)
    return tuple((start, builtins.min(size, extent - start)) for start in range(0, extent, size))


def _tensor_split_spans(extent: int, indices_or_sections, op_name: str, even: bool) -> tuple[tuple[int, int], ...]:
    r"""Return the ``(start, length)`` spans ``torch.tensor_split`` cuts an axis of ``extent`` into."""
    if isinstance(indices_or_sections, Tensor):
        if indices_or_sections.dim() == 0:
            indices_or_sections = int(indices_or_sections.item())
        else:
            indices_or_sections = [int(index) for index in indices_or_sections.tolist()]
    if isinstance(indices_or_sections, int):
        sections = indices_or_sections
        if sections <= 0:
            raise ValueError(f"{op_name} expects a positive number of sections, but got {sections}.")
        if even and extent % sections:
            raise RuntimeError(
                f"{op_name} attempted to split along dimension of size {extent}, "
                f"which is not divisible by {sections}."
            )
        base, remainder = divmod(extent, sections)
        spans = []
        start = 0
        for index in range(sections):
            length = base + (1 if index < remainder else 0)
            spans.append((start, length))
            start += length
        return tuple(spans)
    cuts = [int(index) for index in indices_or_sections]
    bounds = [0]
    for cut in cuts:
        if cut < 0:
            cut += extent
        bounds.append(builtins.min(builtins.max(cut, 0), extent))
    bounds.append(extent)
    return tuple(
        (bounds[index], builtins.max(bounds[index + 1] - bounds[index], 0)) for index in range(len(bounds) - 1)
    )


def _split_like(input: NestedTensor, dim: int, spans_for, op_name: str):
    r"""
    Cut ``input`` along one logical dim into the spans ``spans_for`` reports for an extent.

    ``split``, ``chunk`` and ``tensor_split`` differ only in where they cut, and the packed
    layout is what decides how a cut is executed. A ragged dim has a different extent in every
    sample, so the spans are recomputed per sample and the parts line up only when every sample
    yields the same number of them -- which is why the uniform-count check lives here rather
    than in any one operator.
    """
    from .aten_functions import (
        _is_fake_tensor,
        _packed_batch_slice,
        _packed_ragged_slice,
        _packed_sole_ragged_dim,
        _packed_static_dim,
        _packed_static_slice,
        _resolved_packed_sizes,
    )
    from .nested_tensor import NestedTensor

    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dim == batch_dim:
        spans = spans_for(_batch_size(input))
        return tuple(_packed_batch_slice(input, start, length, op_name) for start, length in spans)

    dim_adj = _translate_dim(input, dim)
    values_dim = _packed_static_dim(input, dim_adj)
    if values_dim is not None:
        spans = spans_for(int(input.values().shape[values_dim]))
        return tuple(_packed_static_slice(input, dim_adj, start, length) for start, length in spans)

    if _batch_size(input) == 0 and input._ragged_dims_explicit:
        extent = int(input._max_physical_dims()[dim_adj])
        sole_ragged = _packed_sole_ragged_dim(input, dim_adj)
        outputs = []
        for start, length in spans_for(extent):
            output: NestedTensor | None
            if sole_ragged:
                output = type(input)._from_packed_raw(
                    input.values(),
                    input._offsets,
                    input._physical_shape,
                    permutation=input._permutation,
                    ragged_dims=input._ragged_dims,
                    batch_first=input.batch_first,
                    padding_value=input.padding_value,
                    mask_value=input.mask_value,
                    pin_memory=input._pin_memory,
                    outer_size=input._logical_shape_from_components(replace_dims={dim_adj: length}),
                    packed_sizes=(),
                    element_shapes=(),
                    ragged_offsets=(input._offsets,),
                    validate=False,
                )
            else:
                selectors = [slice(None)] * int(input._physical_shape.size(1))
                selectors[dim_adj] = slice(start, start + length)
                output = input._empty_batch_basic_index(tuple(selectors))
            assert output is not None
            outputs.append(output._packed_like_unchecked(output._packed_values, reuse_wrapper=True))
        return tuple(outputs)

    if _packed_sole_ragged_dim(input, dim_adj):
        # Where the cuts fall depends on each sample's own extent, so this is the one axis whose
        # spans have to be recomputed per sample -- and the one a layout without Python metadata
        # cannot answer for at all, which _resolved_packed_sizes says in the operator's name.
        per_sample = [spans_for(extent) for extent in _resolved_packed_sizes(input, op_name)]
        counts = [len(spans) for spans in per_sample]
        if len(set(counts)) > 1:
            raise ValueError(
                f"{op_name} along a ragged dim requires uniform per-element {op_name} counts, "
                f"but got counts {counts}."
            )
        return tuple(
            _packed_ragged_slice(
                input,
                dim_adj,
                [spans[index][0] for spans in per_sample],
                [spans[index][1] for spans in per_sample],
            )
            for index in range(counts[0])
        )

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, f"torch_functions.{op_name}")
    if _is_compiling() or _is_fake_tensor(input._offsets):
        _compile_unsupported(op_name, "an outer ragged dim has no packed span")
    storage = input._storage
    if not storage:
        return (NestedTensor([], **input._meta(include_dtype=True)),)
    per_element = [
        [element.narrow(dim_adj, start, length) for start, length in spans_for(int(element.shape[dim_adj]))]
        for element in storage
    ]
    counts = [len(parts) for parts in per_element]
    if len(set(counts)) > 1:
        raise ValueError(
            f"{op_name} along a ragged dim requires uniform per-element {op_name} counts, but got counts {counts}."
        )
    return tuple(NestedTensor([parts[index] for parts in per_element], **input._meta()) for index in range(counts[0]))


def _chunk_static_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Admit compiled chunk only when its dimension is a packed static axis."""
    from .aten_functions import _packed_static_dim
    from .nested_tensor import NestedTensor

    input = args[0] if args else kwargs.get("input")
    chunks = args[1] if len(args) > 1 else kwargs.get("chunks")
    dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
    if not isinstance(input, NestedTensor) or not isinstance(chunks, int) or not isinstance(dim, int):
        return False
    try:
        logical_dim = _normalize_dim(dim, input.dim())
        if logical_dim == _get_batch_dim(input):
            return False
        physical_dim = _translate_dim(input, logical_dim)
        return _packed_static_dim(input, physical_dim) is not None
    except (AttributeError, TypeError, ValueError, IndexError):
        return False


@NestedTensorFuncRegistry.implement(torch.chunk, compile_safe=True, compile_guard=_chunk_static_compile_safe)
def chunk(input: NestedTensor, chunks: int, dim: int = 0):
    r"""
    Attempts to split a tensor into the specified number of chunks. Each chunk is a view of the input tensor.
    See also [torch.chunk][].

    Args:
        input: The input NestedTensor.
        chunks: Number of chunks to split into.
        dim: Dimension along which to split.

    Returns:
        tuple[NestedTensor, ...]: Tuple of NestedTensor chunks.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor

        Chunk along batch dimension:
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> out = torch.chunk(nt, 2, dim=0)
        >>> ref = (NestedTensor(nt[0]), NestedTensor(nt[1]))
        >>> torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
        True

        Chunk along feature dimension:
        >>> a = torch.randn(3, 6)
        >>> b = torch.randn(5, 6)
        >>> nt = NestedTensor(a, b)
        >>> parts = torch.chunk(nt, 3, dim=-1)
        >>> len(parts)
        3
        >>> parts[0][0].shape
        torch.Size([3, 2])
    """
    if chunks <= 0:
        raise ValueError("chunks must be a positive integer.")
    return _split_like(input, dim, lambda extent: _chunk_spans(extent, chunks), "chunk")


@NestedTensorFuncRegistry.implement(torch.tensor_split)
def tensor_split(input: NestedTensor, indices_or_sections, dim: int = 0):
    r"""
    Splits a tensor into multiple sub-tensors, allowing uneven sections.
    See also [torch.tensor_split][].

    Args:
        input: The input NestedTensor.
        indices_or_sections: Number of sections, or the indices to cut at.
        dim: Logical dimension along which to split.

    Returns:
        tuple[NestedTensor, ...]: Tuple of NestedTensor parts.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.arange(6.0).reshape(3, 2), torch.arange(10.0).reshape(5, 2))
        >>> [len(part) for part in torch.tensor_split(nt, 2, dim=0)]
        [1, 1]
        >>> [tuple(part.shape) for part in torch.tensor_split(nt, 2, dim=2)[0]]
        [(3, 1), (5, 1)]
    """
    return _split_like(
        input,
        dim,
        lambda extent: _tensor_split_spans(extent, indices_or_sections, "tensor_split", even=False),
        "tensor_split",
    )


def _axis_split(input: NestedTensor, indices_or_sections, dim: int, op_name: str, min_dim: int):
    r"""Shared body of ``vsplit``/``hsplit``/``dsplit``, which are ``tensor_split`` on a fixed axis."""
    if input.dim() < min_dim:
        raise RuntimeError(f"torch.{op_name} requires a tensor with at least {min_dim} dimension(s)")
    return _split_like(
        input,
        dim,
        lambda extent: _tensor_split_spans(extent, indices_or_sections, op_name, even=True),
        op_name,
    )


@NestedTensorFuncRegistry.implement(torch.vsplit)
def vsplit(input: NestedTensor, indices_or_sections):
    r"""Split along logical dimension 0. See also [torch.vsplit][]."""
    return _axis_split(input, indices_or_sections, 0, "vsplit", 2)


@NestedTensorFuncRegistry.implement(torch.hsplit)
def hsplit(input: NestedTensor, indices_or_sections):
    r"""Split along logical dimension 1. See also [torch.hsplit][]."""
    return _axis_split(input, indices_or_sections, 0 if input.dim() == 1 else 1, "hsplit", 1)


@NestedTensorFuncRegistry.implement(torch.dsplit)
def dsplit(input: NestedTensor, indices_or_sections):
    r"""Split along logical dimension 2. See also [torch.dsplit][]."""
    return _axis_split(input, indices_or_sections, 2, "dsplit", 3)


@NestedTensorFuncRegistry.implement(torch.split)
def split(input: NestedTensor, split_size_or_sections, dim: int = 0):
    r"""
    Splits the tensor into chunks. Each chunk is a view of the original tensor.
    See also [torch.split][].

    Supports splitting along both the batch dimension and non-batch dimensions.

    Args:
        input: The input NestedTensor.
        split_size_or_sections: Size of each chunk or list of sizes for each chunk.
        dim: Dimension along which to split.

    Returns:
        tuple[NestedTensor, ...]: Tuple of NestedTensor chunks.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor

        Split along batch dimension:
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> out = torch.split(nt, 1, dim=0)
        >>> ref = (NestedTensor(nt[0]), NestedTensor(nt[1]))
        >>> torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
        True

        Split along feature dimension:
        >>> a = torch.randn(3, 6)
        >>> b = torch.randn(5, 6)
        >>> nt = NestedTensor(a, b)
        >>> parts = torch.split(nt, 2, dim=-1)
        >>> len(parts)
        3
        >>> torch.equal(parts[0][0], a[:, :2]) and torch.equal(parts[0][1], b[:, :2])
        True

        Method-style call:
        >>> parts = nt.split(3, dim=-1)
        >>> len(parts)
        2
        >>> torch.equal(parts[0][0], a[:, :3]) and torch.equal(parts[0][1], b[:, :3])
        True
    """
    return _split_like(input, dim, lambda extent: _split_spans(extent, split_size_or_sections, "split"), "split")


@NestedTensorFuncRegistry.implement(torch.stack, compile_safe=True)
def stack(*args, **kwargs):
    r"""
    Concatenates a sequence of tensors along a new dimension.
    See also [torch.stack][].

    Args:
        *args: Positional arguments; first is the sequence of NestedTensors.
        **kwargs: Keyword arguments; supports `dim`.

    Returns:
        NestedTensor: The stacked result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> out = torch.stack((nt, nt), dim=1)
        >>> ref = NestedTensor(
        ...     torch.stack((nt[0], nt[0]), dim=0),
        ...     torch.stack((nt[1], nt[1]), dim=0),
        ... )
        >>> torch.equal(out, ref)
        True

        A leading stack dimension moves the sample batch to position one:
        >>> out = torch.stack((nt, nt), dim=0)
        >>> out.batch_first
        False
        >>> torch.equal(out.unbind(1)[1], torch.stack((nt[1], nt[1])))
        True
    """
    tensors = args[0] if args else kwargs.get("tensors", ())
    if len(args) > 1:
        if "dim" in kwargs:
            raise TypeError("stack() got multiple values for argument 'dim'")
        dim = args[1]
    else:
        dim = kwargs.get("dim", 0)
    if not isinstance(tensors, (tuple, list)) or not tensors:
        raise ValueError("Expected a non-empty sequence of NestedTensor objects.")
    from .nested_tensor import NestedTensor

    if not all(isinstance(t, NestedTensor) for t in tensors):
        raise NotImplementedError("torch.stack for NestedTensor requires all inputs to be NestedTensor.")
    first: NestedTensor = tensors[0]
    if any(
        (t.batch_first != first.batch_first)
        or (t.padding_value != first.padding_value)
        or (t.mask_value != first.mask_value)
        for t in tensors[1:]
    ):
        raise ValueError("All NestedTensor inputs must share batch_first, padding_value, and mask_value to stack.")
    if any(_batch_size(t) != _batch_size(first) for t in tensors[1:]):
        raise ValueError("All NestedTensor inputs must have the same batch length to stack.")
    if any(not first._has_same_structure(t) for t in tensors[1:]):
        raise NotImplementedError("torch.stack for NestedTensor requires all inputs to share the same packed layout.")
    dim = _normalize_dim(int(dim), first.dim() + 1)
    batch_dim = _get_batch_dim(first)
    if dim == 0 and batch_dim == 0:
        return transpose(stack(tensors, dim=1), 0, 1)
    if dim <= batch_dim:
        # Only logical positions zero and one can represent the sample batch.
        raise NotImplementedError(
            f"torch.stack dim {dim} must be after the NestedTensor batch dimension ({batch_dim})."
        )
    storage_dim = dim - 1
    element_rank = int(first._physical_shape.size(1))
    if storage_dim < 0 or storage_dim > element_rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-element_rank - 1}, {element_rank}], "
            f"but got {storage_dim})"
        )
    if all(first._has_same_layout(t) for t in tensors[1:]):
        from .aten_functions import _packed_with_shape

        stack_size = len(tensors)
        shifted_varying = tuple(dim if dim < storage_dim else dim + 1 for dim in first._varying_dims)
        shifted_static = [dim if dim < storage_dim else dim + 1 for dim in first._static_dims]
        insert_at = 0
        for index, dim in enumerate(first._static_dims):
            if dim < storage_dim:
                insert_at = index + 1
        static_dims = (*shifted_static[:insert_at], storage_dim, *shifted_static[insert_at:])
        packed_dim = 1 + insert_at
        new_values = torch.stack([t.values() for t in tensors], dim=packed_dim)
        if first._element_shapes is not None:
            element_shapes = tuple(
                (*shape[:storage_dim], stack_size, *shape[storage_dim:]) for shape in first._element_shapes
            )
            max_ndim = element_rank + 1
            new_physical_shape = first._physical_shape.new_tensor(
                [list(shape) + [0] * (max_ndim - len(shape)) for shape in element_shapes]
            )
            physical_dims = tuple(
                builtins.max((shape[index] if index < len(shape) else 0) for shape in element_shapes)
                for index in range(max_ndim)
            )
            return _packed_with_shape(
                first,
                new_values,
                new_physical_shape,
                first._logical_shape_from_physical_dims(physical_dims),
                permutation=(*shifted_varying, *static_dims),
                packed_sizes=first._packed_sizes,
                element_shapes=element_shapes,
            )
        column = first._physical_shape.new_full((_batch_size(first), 1), stack_size)
        new_physical_shape = torch.cat(
            (first._physical_shape[:, :storage_dim], column, first._physical_shape[:, storage_dim:]),
            dim=1,
        )
        physical_dims = list(first._max_physical_dims())
        physical_dims.insert(storage_dim, stack_size)
        return _packed_with_shape(
            first,
            new_values,
            new_physical_shape,
            first._logical_shape_from_physical_dims(physical_dims),
            permutation=(*shifted_varying, *static_dims),
            packed_sizes=first._packed_sizes,
            element_shapes=None,
        )
    if _is_compiling():
        _compile_unsupported("torch.stack", "only same-layout packed stack is compile-safe")
    state = {
        "batch_first": first.batch_first,
        "padding_value": first.padding_value,
        "mask_value": first.mask_value,
        "pin_memory": first._pin_memory,
        "device": first.device,
        "dtype": first.dtype,
    }
    storage = [torch.stack([t._storage[i] for t in tensors], dim=storage_dim) for i in range(_batch_size(first))]
    return NestedTensor(storage, **state)


@NestedTensorFuncRegistry.implement(torch.unbind, compile_safe=True, compile_guard=_batch_dim_compile_safe)
def unbind(input: NestedTensor, dim: int = 0):
    r"""
    Removes a tensor dimension.
    See also [torch.unbind][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to remove. Must be the batch dimension or a static (non-ragged) one.

    Returns:
        list[Tensor]: Elements of the storage, when unbinding the batch dimension.
        list[NestedTensor]: Slices sharing the original raggedness, for a static dimension.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> out = torch.unbind(nt, dim=0)
        >>> torch.equal(out[0], nt[0]) and torch.equal(out[1], nt[1])
        True
        >>> wide = NestedTensor(torch.ones(2, 3), torch.ones(4, 3))
        >>> [tuple(part.shape) for part in torch.unbind(wide, dim=2)]
        [(2, 4), (2, 4), (2, 4)]
    """
    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dim == batch_dim:
        return input._storage
    # A static dim has the same extent in every element, so it splits into uniform slices that each
    # keep the original raggedness. A ragged dim varies per element and has no such uniform split.
    element_dim = _translate_dim(input, dim)
    if element_dim in input._varying_dims:
        raise NotImplementedError(
            "torch.unbind for NestedTensor supports the batch dimension or a static (non-ragged) dimension, "
            "not a ragged dimension."
        )
    from .aten_functions import _packed_static_dim, _packed_without_dim

    # The dim is static, so it owns one packed axis and unbinding it hands back one packed
    # buffer per position. Each keeps the source's raggedness with that axis removed, which
    # renumbers every declared or inferred dim above it.
    values_dim = _packed_static_dim(input, element_dim)
    if values_dim is None:
        raise RuntimeError("A static element dimension must have a packed axis")
    return [_packed_without_dim(input, element_dim, values) for values in input.values().unbind(values_dim)]


@NestedTensorFuncRegistry.implement(torch.ops.aten.unbind.int, compile_safe=True, compile_guard=_batch_dim_compile_safe)
def _unbind_native(self, dim=0):
    r"""Preserve packed samples for the native operator's ``self`` keyword."""
    return tuple(unbind(self, dim))


# Dropout & Sampling


@NestedTensorFuncRegistry.implement(torch.alpha_dropout)
def alpha_dropout(input: NestedTensor, p: float = 0.5, train: bool = False):
    r"""Applies alpha dropout to the input NestedTensor."""
    _validate_probability(float(p), error_type=RuntimeError)
    if (not train) or p == 0:
        return input

    return input._packed_like_unchecked(torch.ops.aten.alpha_dropout.default(input.values(), p, train))


@NestedTensorFuncRegistry.implement(torch.bernoulli)
def bernoulli(input: NestedTensor, *, generator=None):
    r"""
    Draws binary random numbers (0 or 1) from a Bernoulli distribution.
    See also [torch.bernoulli][].

    Args:
        input: The input NestedTensor of probabilities.
        generator: Optional random number generator.

    Returns:
        NestedTensor: A new NestedTensor with binary samples.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([0.2, 0.8]), torch.tensor([0.6, 0.4, 0.1]))
        >>> out = torch.bernoulli(nt)
        >>> out[0].shape == nt[0].shape and out[1].shape == nt[1].shape
        True
    """

    return input._packed_like_unchecked(torch.ops.aten.bernoulli.default(input.values(), generator=generator))


@NestedTensorFuncRegistry.implement(torch.dropout, compile_safe=True)
def dropout(input: NestedTensor, p: float = 0.5, train: bool = True):
    r"""
    Applies dropout to the input.
    See also [torch.dropout][].

    Args:
        input: The input NestedTensor.
        p: Probability of an element to be zeroed.
        train: Whether the module is in training mode.

    Returns:
        NestedTensor: The result with dropout applied.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> torch.allclose(torch.dropout(nt, p=0.0, train=False), torch.dropout(nt.tensor, p=0.0, train=False))
        True
    """
    _validate_probability(float(p), error_type=RuntimeError)
    if (not train) or p == 0:
        return input

    return input._packed_like_unchecked(torch.ops.aten.dropout.default(input.values(), p, train))


@NestedTensorFuncRegistry.implement(torch.feature_alpha_dropout)
def feature_alpha_dropout(input: NestedTensor, p: float = 0.5, train: bool = False):
    r"""Applies feature alpha dropout to the input NestedTensor."""
    _validate_probability(float(p), error_type=RuntimeError)
    if (not train) or p == 0:
        return input

    return input._packed_like_unchecked(torch.ops.aten.feature_alpha_dropout.default(input.values(), p, train))


# Indexing & Masking


@NestedTensorFuncRegistry.implement(torch.Tensor.__getitem__, compile_safe=True)
def getitem(input: Tensor, index):
    r"""Apply logical indexing or use packed indices to read a dense tensor."""
    from .aten_functions import per_element_fallback
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor):
        return input[index]

    nested_index = index[0] if isinstance(index, tuple) and len(index) == 1 else index
    if (
        isinstance(input, Tensor)
        and input.dim() == 1
        and isinstance(nested_index, NestedTensor)
        and nested_index.dtype not in (torch.bool, torch.uint8)
    ):
        return nested_index._packed_like_unchecked(input[nested_index.values()])
    indices = list(index) if isinstance(index, tuple) else [index]
    if isinstance(nested_index, NestedTensor) and nested_index.dtype == torch.bool:
        op = torch.ops.aten.index.Tensor
        return NestedTensorAtenRegistry[op](op, (input, indices), {})
    return per_element_fallback(torch.ops.aten.index.Tensor, (input, indices), {})


@NestedTensorFuncRegistry.implement(torch.Tensor.__setitem__, compile_safe=True)
def setitem(input: Tensor, index, value):
    r"""Apply logical assignment or write a packed boolean selection to a dense tensor."""
    from .aten_functions import _dense_boolean_index_coordinates
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor):
        input[index] = value
        return None

    indices = list(index) if isinstance(index, tuple) else [index]
    coordinates = _dense_boolean_index_coordinates(input, indices)
    if coordinates is not None:
        index = tuple(coordinates)
        value = value.values() if isinstance(value, NestedTensor) else value
    with torch._C.DisableTorchFunctionSubclass():
        return torch.Tensor.__setitem__(input, index, value)


@NestedTensorFuncRegistry.implement(torch.Tensor.index_put_, compile_safe=True)
def index_put_inplace(input: Tensor, indices, values: Tensor, accumulate: bool = False):
    r"""Write packed boolean selections with native tensor value gradients."""
    from .aten_functions import _dense_boolean_index_coordinates
    from .nested_tensor import NestedTensor

    coordinates = _dense_boolean_index_coordinates(input, indices)
    if coordinates is not None:
        indices = coordinates
        values = values.values() if isinstance(values, NestedTensor) else values
    with torch._C.DisableTorchFunctionSubclass():
        return torch.Tensor.index_put_(input, tuple(indices), values, accumulate=accumulate)


@NestedTensorFuncRegistry.implement(torch.gather)
@NestedTensorFuncRegistry.implement(torch.Tensor.gather)
def gather(input: NestedTensor, dim: int, index, *, sparse_grad: bool = False):
    r"""
    Gathers values along an axis specified by `dim`.
    See also [torch.gather][].

    Args:
        input: The input NestedTensor.
        dim: Dimension along which to gather.
        index: Indices of elements to gather.

    Returns:
        The gathered result. A full logical dense index specifies an ordinary dense
        output of exactly its shape; a nested or shared per-element index retains
        a NestedTensor result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> index = torch.tensor([[0, 1], [1, 0]])
        >>> out = torch.gather(nt, 1, index)
        >>> ref = torch.gather(nt.tensor, 1, index)
        >>> torch.equal(out, ref)
        True
    """
    # Run the packed handler HERE (func level), where ``input.values()`` still carry autograd, rather
    # than delegating to the aten op on the NestedTensor -- that re-enters ``__torch_dispatch__``,
    # where autograd has already detached ``concat``, so the result would drop grad. Mirrors the
    # same treatment in ``log_softmax``/``softmax``. One-dimensional packed values go the same way:
    # a 1-D element is a ragged dim like any other, and splitting it off here only bought a Python
    # loop over ``_storage``.
    from .aten_functions import gather as _aten_gather

    return _aten_gather(torch.ops.aten.gather.default, (input, dim, index), {"sparse_grad": sparse_grad})


def _require_packed_ragged_dim(input: NestedTensor, dim: int | None, name: str) -> None:
    r"""Refuse anything but the ragged dimension of a layout the packed path can serve.

    ``dim`` is optional because the ragged dimension is the only one these operators accept,
    and no fixed default finds it: ``-1`` is the batch dimension under ``batch_first=False``
    and a static dimension under a declared ``ragged_dims=(1,)``.
    """
    from .aten_functions import _has_single_packed_ragged_dim

    ragged_dims = input._ragged_dims
    if len(ragged_dims) != 1:
        raise ValueError(f"{name} applies to the ragged dimension, but {ragged_dims} of them vary")
    ragged_dim = ragged_dims[0]
    if dim is not None and _translate_dim(input, dim) != ragged_dim:
        raise ValueError(f"{name} applies to the ragged dimension")
    if not _has_single_packed_ragged_dim(input, ragged_dim):
        raise ValueError(f"{name} requires the ragged dimension to lead the packed layout")


def inverse_permutation(input: NestedTensor, dim: int | None = None) -> NestedTensor:
    r"""
    Invert a per-sample permutation.

    Given a NestedTensor whose every element is a permutation of ``range(n_i)``, return the
    permutation that undoes it, so ``values[perm][inverse]`` is ``values`` again.

    This is one scatter. Writing it as ``argsort(argsort(x))`` costs two sorts for the same
    result, which is why it is worth its own operator.

    Every element must actually be a permutation of ``range(n_i)``; a repeated, missing or
    negative index is detected and raises ``RuntimeError`` rather than silently returning
    uninitialized memory. An element rank above one is inverted per column, matching how
    ``sort`` and ``argsort`` treat a static tail.

    Args:
        input: Per-sample permutations, one per element. Must have an integer dtype: coercing
            a float index would defeat the bijection check rather than report it.
        dim: The ragged dimension, or None for whichever dimension that is.

    Returns:
        NestedTensor: The inverse permutations, in the input's dtype and structure.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor, inverse_permutation
        >>> perm = NestedTensor(torch.tensor([2, 0, 1]), torch.tensor([1, 0]))
        >>> [element.tolist() for element in inverse_permutation(perm, dim=1)]
        [[1, 2, 0], [1, 0]]
    """
    from .aten_functions import _is_fake_tensor
    from .segmented import align_rows

    _require_packed_ragged_dim(input, dim, "inverse_permutation")
    values = input.values()
    if values.dtype.is_floating_point or values.dtype.is_complex or values.dtype is torch.bool:
        raise TypeError(f"inverse_permutation requires an integer index dtype, got {values.dtype}")
    offsets = input._offsets.to(device=values.device, dtype=torch.long)
    base = align_rows(offsets[input.packed_batch_indices(device=values.device)], values)
    positions = align_rows(input.packed_local_indices(device=values.device), values)
    # A sentinel of -1 turns a repeated (and therefore also a missing) index into a slot that
    # is never written -- an out-of-range index is already caught by scatter_'s own bounds
    # check. A negative index is not: it lands in the segment before its own, where it can
    # fill exactly the slot some other segment overshot, so it is rejected up front.
    inverse = torch.full_like(base, -1)
    inverse.scatter_(0, values.long() + base, positions)
    checkable = inverse.numel() > 0 and not (_is_compiling() or _is_fake_tensor(values))
    if checkable and bool(((inverse < 0) | (values < 0)).any().item()):
        raise RuntimeError("inverse_permutation: input must be a permutation of range(n_i) per sample")
    return input._packed_like_unchecked(inverse.to(values.dtype))


def rank(input: NestedTensor, dim: int | None = None, *, descending: bool = False) -> NestedTensor:
    r"""
    Position of each element within its own sample.

    The inverse of the sample-local argsort: where ``argsort`` answers "which element belongs
    at position i", ``rank`` answers "at which position does element i belong". Rank validation
    asks the second question directly, which is why it gets its own operator.

    Args:
        input: The values to rank.
        dim: The ragged dimension, or None for whichever dimension that is.
        descending: Rank largest first.

    Returns:
        NestedTensor: Per-sample int64 ranks, a permutation of ``range(n_i)`` for every element,
        ranked per column when the elements carry a static tail.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor, rank
        >>> nested = NestedTensor(torch.tensor([3.0, 1.0, 2.0]), torch.tensor([5.0, 4.0]))
        >>> [element.tolist() for element in rank(nested, dim=1)]
        [[2, 0, 1], [1, 0]]
    """
    from .segmented import segmented_sort_perm

    _require_packed_ragged_dim(input, dim, "rank")
    values = input.values()
    _, local = segmented_sort_perm(
        values,
        input._offsets,
        input.packed_batch_indices(device=values.device),
        descending=descending,
    )
    return inverse_permutation(input._packed_like_unchecked(local), dim=dim)


def cumcount(input: NestedTensor, dim: int | None = None) -> NestedTensor:
    r"""
    Ordinal of each element within its own sample.

    A per-sample ``arange``: the position every packed handler derives internally from the
    offsets. There is no torch spelling for it, so callers would otherwise re-derive the
    offsets by hand.

    Args:
        input: Any NestedTensor; only its layout is read.
        dim: The ragged dimension, or None for whichever dimension that is.

    Returns:
        NestedTensor: Per-sample int64 positions, with the input's structure. A static tail
        repeats the row's position across every column, so the result matches the input's rank.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor, cumcount
        >>> nested = NestedTensor(torch.tensor([9.0, 8.0, 7.0]), torch.tensor([6.0, 5.0]))
        >>> [element.tolist() for element in cumcount(nested, dim=1)]
        [[0, 1, 2], [0, 1]]
    """
    from .segmented import align_rows

    _require_packed_ragged_dim(input, dim, "cumcount")
    values = input.values()
    positions = align_rows(input.packed_local_indices(device=values.device), values)
    return input._packed_like_unchecked(positions.clone())


@NestedTensorFuncRegistry.implement(torch.index_add)
def index_add(input: NestedTensor, dim: int, index, source, *, alpha=1):
    r"""Out-of-place version of [torch.index_add][]."""
    from .nested_tensor import NestedTensor

    dim_adj = _translate_non_batch_dim(input, dim, name="index_add")
    if isinstance(index, Tensor) and not isinstance(index, NestedTensor):
        index = index.to(dtype=torch.long)
    aligned_source = input._maybe_exact_shape_nested_like(source)
    if aligned_source is not None:
        source = aligned_source

    if isinstance(source, NestedTensor):
        if _batch_size(source) != _batch_size(input):
            raise ValueError(
                "NestedTensor batch length mismatch between input and source: "
                f"input={_batch_size(input)}, source={_batch_size(source)}"
            )
        if not isinstance(index, NestedTensor):
            # Only the NestedTensor source case preserves per-element boundaries well enough
            # for the aten handler to recover a packed fast path on static dims.
            return torch.ops.aten.index_add.default(input, dim, index, source, alpha=alpha)
    if isinstance(index, NestedTensor) and _batch_size(index) != _batch_size(input):
        raise ValueError(
            "NestedTensor batch length mismatch between input and index: "
            f"input={_batch_size(input)}, index={_batch_size(index)}"
        )

    storage = []
    for i, t in enumerate(input._storage):
        idx = index._storage[i] if isinstance(index, NestedTensor) else index
        src = source._storage[i] if isinstance(source, NestedTensor) else source
        if isinstance(idx, Tensor) and idx.device != t.device:
            idx = idx.to(device=t.device)
        if isinstance(src, Tensor) and src.device != t.device:
            src = src.to(device=t.device)
        storage.append(torch.index_add(t, dim_adj, idx, src, alpha=alpha))
    return NestedTensor(storage, **input._meta())


@NestedTensorFuncRegistry.implement(torch.index_copy)
def index_copy(input: NestedTensor, dim: int, index, source):
    r"""Out-of-place version of [torch.index_copy][]."""
    from .nested_tensor import NestedTensor

    dim_adj = _translate_non_batch_dim(input, dim, name="index_copy")
    if isinstance(index, Tensor) and not isinstance(index, NestedTensor):
        index = index.to(dtype=torch.long)
    aligned_source = input._maybe_exact_shape_nested_like(source)
    if aligned_source is not None:
        source = aligned_source

    if isinstance(source, NestedTensor):
        if _batch_size(source) != _batch_size(input):
            raise ValueError(
                "NestedTensor batch length mismatch between input and source: "
                f"input={_batch_size(input)}, source={_batch_size(source)}"
            )
        if not isinstance(index, NestedTensor):
            # NestedTensor source with plain Tensor index can use the aten fast path.
            return torch.ops.aten.index_copy.default(input, dim, index, source)
    if isinstance(index, NestedTensor) and _batch_size(index) != _batch_size(input):
        raise ValueError(
            "NestedTensor batch length mismatch between input and index: "
            f"input={_batch_size(input)}, index={_batch_size(index)}"
        )

    storage = []
    for i, t in enumerate(input._storage):
        idx = index._storage[i] if isinstance(index, NestedTensor) else index
        src = source._storage[i] if isinstance(source, NestedTensor) else source
        if isinstance(idx, Tensor) and idx.device != t.device:
            idx = idx.to(device=t.device)
        if isinstance(src, Tensor) and src.device != t.device:
            src = src.to(device=t.device)
        storage.append(torch.index_copy(t, dim_adj, idx, src))
    return NestedTensor(storage, **input._meta())


@NestedTensorFuncRegistry.implement(torch.index_put)
def index_put(input: NestedTensor, indices, values, accumulate: bool = False):
    r"""
    Puts values into the input tensor at the specified indices.
    See also [torch.index_put][].

    Args:
        input: The input NestedTensor.
        indices: Tuple of index tensors.
        values: Values to put into the tensor.
        accumulate: Whether to accumulate into self instead of replacing.

    Returns:
        NestedTensor: The result with values placed at indices.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.tensor([1.0, 2.0])
        >>> b = torch.tensor([3.0, 4.0, 5.0])
        >>> nt = NestedTensor(a, b)
        >>> idx = torch.tensor([0])
        >>> values = torch.tensor([9.0])
        >>> out = torch.index_put(nt, (idx,), values)
        >>> ref = NestedTensor(torch.index_put(a, (idx,), values), torch.index_put(b, (idx,), values))
        >>> torch.equal(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    if not isinstance(indices, (tuple, list)):
        indices = (indices,)

    aligned_values = input._maybe_exact_shape_nested_like(values)
    if aligned_values is not None:
        values = aligned_values

    for idx in indices:
        if isinstance(idx, NestedTensor) and _batch_size(idx) != _batch_size(input):
            raise ValueError(
                "NestedTensor batch length mismatch between input and index: "
                f"input={_batch_size(input)}, index={_batch_size(idx)}"
            )
    if isinstance(values, NestedTensor) and _batch_size(values) != _batch_size(input):
        raise ValueError(
            "NestedTensor batch length mismatch between input and values: "
            f"input={_batch_size(input)}, values={_batch_size(values)}"
        )

    if all(isinstance(idx, Tensor) and not isinstance(idx, NestedTensor) for idx in indices) and isinstance(
        values, (Tensor, NestedTensor)
    ):
        # Packed writes are only safe for shared integer-tensor indices over a leading
        # dim prefix. The aten handler validates that layout and falls back otherwise.
        return torch.ops.aten.index_put.default(input, list(indices), values, accumulate)

    storage = []
    for i, t in enumerate(input._storage):
        per_tensor_indices = []
        for idx in indices:
            idx_i = idx._storage[i] if isinstance(idx, NestedTensor) else idx
            if isinstance(idx_i, Tensor) and idx_i.device != t.device:
                idx_i = idx_i.to(device=t.device)
            per_tensor_indices.append(idx_i)
        value_i = values._storage[i] if isinstance(values, NestedTensor) else values
        if isinstance(value_i, Tensor) and value_i.device != t.device:
            value_i = value_i.to(device=t.device)
        storage.append(torch.index_put(t, tuple(per_tensor_indices), value_i, accumulate=accumulate))
    return NestedTensor(storage, **input._meta())


@NestedTensorFuncRegistry.implement(torch.index_select, compile_safe=True, compile_guard=_index_select_compile_safe)
@NestedTensorFuncRegistry.implement(
    torch.Tensor.index_select, compile_safe=True, compile_guard=_index_select_compile_safe
)
def index_select(input: NestedTensor, dim: int, index: Tensor):
    r"""
    Returns a new tensor which indexes the `input` tensor along dimension `dim` using the entries in
    `index` which is a `LongTensor`.
    See also [torch.index_select][].

    Args:
        input: The input NestedTensor.
        dim: Dimension along which to index.
        index: A LongTensor containing the indices to select.

    Returns:
        NestedTensor: A new NestedTensor with selected elements.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> index = torch.tensor([0])
        >>> out = torch.index_select(nt, 1, index)
        >>> ref = torch.index_select(nt.tensor, 1, index)
        >>> torch.equal(out, ref)
        True
    """
    # Run the packed handler here, where ``input.values()`` still carry autograd, rather than
    # re-dispatching the aten op on the NestedTensor. The handler resolves the packed axis for
    # every dimension, so there is nothing left for this level to decide.
    from .aten_functions import index_select as _aten_index_select

    output = _aten_index_select(torch.ops.aten.index_select.default, (input, dim, index), {})
    if _normalize_dim(dim, input.dim()) == _get_batch_dim(input):
        return output._packed_like_unchecked(output._packed_values, reuse_wrapper=True)
    return output


@NestedTensorFuncRegistry.implement(
    torch.ops.aten.index_select.default, compile_safe=True, compile_guard=_index_select_compile_safe
)
def _index_select_native(self, dim, index):
    r"""Preserve packed autograd and accept the native operator's ``self`` keyword."""
    return index_select(self, dim, index)


@NestedTensorFuncRegistry.implement(torch.masked_fill)
def masked_fill(input: NestedTensor, mask, value):
    r"""
    Fills elements of input where mask is True with value.
    See also [torch.masked_fill][].

    Args:
        input: The input NestedTensor.
        mask: Boolean mask tensor.
        value: Value to fill where mask is True.

    Returns:
        NestedTensor: A new NestedTensor with masked positions filled.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> mask = NestedTensor(torch.tensor([True, False]), torch.tensor([False, True, False]))
        >>> out = torch.masked_fill(nt, mask, 0.0)
        >>> ref = NestedTensor(torch.masked_fill(nt[0], mask[0], 0.0), torch.masked_fill(nt[1], mask[1], 0.0))
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import _packed_masked_fill_supported, _plain_filled_by_nested_mask
    from .nested_tensor import NestedTensor

    if not isinstance(input, NestedTensor) and isinstance(mask, NestedTensor):
        return _plain_filled_by_nested_mask(input, mask, value, torch.masked_fill, {})
    aligned_mask = input._maybe_exact_shape_nested_like(mask)
    if aligned_mask is not None:
        mask = aligned_mask
    if isinstance(mask, NestedTensor):
        if _batch_size(input) != _batch_size(mask):
            raise ValueError(
                "NestedTensor batch length mismatch between input and mask: "
                f"input={_batch_size(input)}, mask={_batch_size(mask)}"
            )
        # A mask with the same ragged rows may still broadcast a singleton
        # static tail directly over the packed values.
        masked_fill_op = (
            torch.ops.aten.masked_fill.Tensor if isinstance(value, Tensor) else torch.ops.aten.masked_fill.Scalar
        )
        if _packed_masked_fill_supported(input, mask):
            return masked_fill_op(input, mask, value)
        return NestedTensor(torch.masked_fill(t, m, value) for t, m in zip(input._storage, mask._storage))
    if not isinstance(mask, Tensor):
        mask = torch.as_tensor(mask, dtype=torch.bool, device=input.values().device)
    padded = input.tensor
    return input.nested_like(torch.masked_fill(padded, mask.to(device=padded.device), value))


@NestedTensorFuncRegistry.implement(torch.Tensor.masked_fill, compile_safe=True)
def _packed_masked_fill(input, mask, value):
    r"""Project each input before native autograd owns the packed masked fill."""
    operation = torch.ops.aten.masked_fill.Tensor if isinstance(value, Tensor) else torch.ops.aten.masked_fill.Scalar
    return NestedTensorAtenRegistry[operation](operation, (input, mask, value), {})


@NestedTensorFuncRegistry.implement(torch.masked_scatter)
def masked_scatter(input: NestedTensor, mask, source):
    r"""
    Copies elements from source into input where mask is True.
    See also [torch.masked_scatter][].

    Args:
        input: The input NestedTensor.
        mask: Boolean mask tensor.
        source: Tensor whose elements are scattered into input.

    Returns:
        NestedTensor: A new NestedTensor with scattered values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.tensor([1.0, 2.0])
        >>> b = torch.tensor([3.0, 4.0, 5.0])
        >>> nt = NestedTensor(a, b)
        >>> mask = NestedTensor(torch.tensor([True, False]), torch.tensor([False, True, False]))
        >>> src = NestedTensor(torch.tensor([9.0]), torch.tensor([8.0]))
        >>> out = torch.masked_scatter(nt, mask, src)
        >>> ref = NestedTensor(
        ...     torch.masked_scatter(a, mask[0], src[0]),
        ...     torch.masked_scatter(b, mask[1], src[1]),
        ... )
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import _masked_scatter_handler, _masked_scatter_packed_supported
    from .nested_tensor import NestedTensor

    aligned_mask = input._maybe_exact_shape_nested_like(mask)
    if aligned_mask is not None:
        mask = aligned_mask
    aligned_source = input._maybe_exact_shape_nested_like(source)
    if aligned_source is not None:
        source = aligned_source
    if isinstance(mask, NestedTensor) and _batch_size(input) != _batch_size(mask):
        raise ValueError(
            "NestedTensor batch length mismatch between input and mask: "
            f"input={_batch_size(input)}, mask={_batch_size(mask)}"
        )
    if isinstance(source, NestedTensor) and _batch_size(input) != _batch_size(source):
        raise ValueError(
            "NestedTensor batch length mismatch between input and source: "
            f"input={_batch_size(input)}, source={_batch_size(source)}"
        )

    if (
        isinstance(mask, NestedTensor)
        and isinstance(source, NestedTensor)
        and _masked_scatter_packed_supported(input, mask, source)
    ):
        # Dense Tensor mask or source stay on the fallback path: eager semantics replay them
        # independently for each element rather than consuming one packed stream.
        #
        # Run the packed handler HERE (func level), where ``input.values()`` still carry autograd,
        # rather than delegating to the aten op on the NestedTensor -- that re-enters
        # ``__torch_dispatch__``, where autograd has already detached ``concat``, so the result
        # would drop grad. Mirrors the same treatment in ``gather``.
        return _masked_scatter_handler(torch.ops.aten.masked_scatter.default, (input, mask, source), {})

    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "torch_functions.masked_scatter")
    storage = []
    for i, t in enumerate(input._storage):
        m = mask._storage[i] if isinstance(mask, NestedTensor) else mask
        s = source._storage[i] if isinstance(source, NestedTensor) else source
        if isinstance(m, Tensor) and m.device != t.device:
            m = m.to(device=t.device)
        if isinstance(s, Tensor) and s.device != t.device:
            s = s.to(device=t.device)
        storage.append(torch.masked_scatter(t, m, s))
    return NestedTensor(storage, **input._meta())


@NestedTensorFuncRegistry.implement(torch.masked_select)
def masked_select(input: NestedTensor, mask):
    r"""
    Returns a new 1-D tensor which indexes the `input` tensor according to the boolean mask `mask` which is
    a `BoolTensor`.
    See also [torch.masked_select][].

    Args:
        input: The input NestedTensor.
        mask: Boolean mask tensor selecting elements.

    Returns:
        NestedTensor: A new NestedTensor with selected elements.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.tensor([1.0, 0.0])
        >>> b = torch.tensor([2.0, 3.0, 4.0])
        >>> nt = NestedTensor(a, b)
        >>> mask = NestedTensor(torch.tensor([True, False]), torch.tensor([True, False, True]))
        >>> out = torch.masked_select(nt, mask)
        >>> ref = NestedTensor(torch.masked_select(a, mask[0]), torch.masked_select(b, mask[1]))
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import _is_fake_tensor
    from .nested_tensor import NestedTensor

    aligned_mask = input._maybe_exact_shape_nested_like(mask)
    if aligned_mask is not None:
        mask = aligned_mask
    if isinstance(mask, NestedTensor):
        if _batch_size(input) != _batch_size(mask):
            raise ValueError(
                "NestedTensor batch length mismatch between input and mask: "
                f"input={_batch_size(input)}, mask={_batch_size(mask)}"
            )
        # Packed masked_select is only valid when the mask is exact-shape, has matching
        # packed layout, and we have concrete mask values.
        if input._has_same_layout(mask) and not (_is_fake_tensor(input.values()) or _is_fake_tensor(mask.values())):
            return torch.ops.aten.masked_select.default(input, mask)
        return NestedTensor(torch.masked_select(t, m) for t, m in zip(input._storage, mask._storage))
    storage = []
    for t in input._storage:
        m = mask
        if not isinstance(m, Tensor):
            m = torch.as_tensor(m, dtype=torch.bool, device=t.device)
        else:
            m = m.to(device=t.device)
        storage.append(torch.masked_select(t, m))
    return NestedTensor(storage, **input._meta())


@NestedTensorFuncRegistry.implement(torch.nonzero)
def nonzero(input: NestedTensor, *, out=None, as_tuple: bool = False):
    r"""
    Note: [torch.nonzero][] (default) returns a 2-D tensor where each row is the index for a nonzero value.
    See also [torch.nonzero][].

    Args:
        input: The input NestedTensor.
        out: Not supported for NestedTensor.
        as_tuple: If True, returns a tuple of 1-D tensors per dimension.

    Returns:
        NestedTensor | tuple[NestedTensor, ...]: Indices of nonzero elements.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.tensor([0, 1])
        >>> b = torch.tensor([2, 0, 3])
        >>> nt = NestedTensor(a, b)
        >>> out = torch.nonzero(nt)
        >>> ref = NestedTensor(torch.nonzero(a, as_tuple=False), torch.nonzero(b, as_tuple=False))
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import _is_fake_tensor
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.nonzero(..., out=...) is not supported for NestedTensor.")

    if _batch_size(input) == 0:
        if as_tuple:
            return ()
        return NestedTensor([], device=input.device, dtype=torch.long, **input._meta(include_dtype=False))

    if not as_tuple:
        # The aten fast path matches dense nonzero dtype/shape behavior for the
        # supported packed layouts. Flattened storage and fake-tensor values stay on
        # the explicit per-element fallback path.
        if not _is_fake_tensor(input.values()) and not (
            input._physical_shape.size(1) > 1 and input.values().dim() == 1
        ):
            return torch.ops.aten.nonzero.default(input)
        return NestedTensor((torch.nonzero(t, as_tuple=False) for t in input._storage), **input._meta())

    ndims = {t.dim() for t in input._storage}
    if len(ndims) != 1:
        raise NotImplementedError("torch.nonzero(as_tuple=True) requires all tensors in NestedTensor to share ndim.")
    (ndim,) = ndims
    if ndim == 0:
        return ()
    per_dim: list[list[Tensor]] = [[] for _ in range(ndim)]
    for t in input._storage:
        indices = torch.nonzero(t, as_tuple=True)
        for dim, idx in enumerate(indices):
            per_dim[dim].append(idx)
    return tuple(NestedTensor(per_dim[dim], **input._meta()) for dim in range(ndim))


@NestedTensorFuncRegistry.implement(torch.scatter)
def scatter(input: NestedTensor, dim: int, index, src):
    r"""
    Out-of-place version of [torch.Tensor.scatter_][]
    See also [torch.scatter][].

    Args:
        input: The input NestedTensor.
        dim: Dimension along which to scatter.
        index: Indices of elements to scatter.
        src: Source values to scatter into the input.

    Returns:
        NestedTensor: A new NestedTensor with scattered values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> index = torch.tensor([[0, 1], [1, 0]])
        >>> out = torch.scatter(nt, 1, index, 0.0)
        >>> ref = torch.scatter(nt.tensor, 1, index, 0.0)
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import scatter_src, scatter_value

    if isinstance(src, Tensor):
        return scatter_src(torch.ops.aten.scatter.src, (input, dim, index, src), {})
    return scatter_value(torch.ops.aten.scatter.value, (input, dim, index, src), {})


@NestedTensorFuncRegistry.implement(torch.scatter_add, compile_safe=True)
def scatter_add(input: NestedTensor, dim: int, index, src):
    r"""
    Out-of-place version of [torch.Tensor.scatter_add_][]
    See also [torch.scatter_add][].

    Args:
        input: The input NestedTensor.
        dim: Dimension along which to scatter.
        index: Indices of elements to scatter.
        src: Source values to add into the input.

    Returns:
        NestedTensor: A new NestedTensor with additively scattered values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> index = torch.tensor([[0, 1], [1, 0]])
        >>> src = torch.ones_like(nt.tensor)
        >>> out = torch.scatter_add(nt, 1, index, src)
        >>> ref = torch.scatter_add(nt.tensor, 1, index, src)
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import scatter_add as _aten_scatter_add

    return _aten_scatter_add(torch.ops.aten.scatter_add.default, (input, dim, index, src), {})


if hasattr(torch, "scatter_reduce"):

    @NestedTensorFuncRegistry.implement(torch.scatter_reduce, compile_safe=True)
    def scatter_reduce(input: NestedTensor, dim: int, index, src, reduce: str, *, include_self: bool = True):
        r"""
        Out-of-place version of [torch.Tensor.scatter_reduce_][]
        See also [torch.scatter_reduce][].

        Args:
            input: The input NestedTensor.
            dim: Dimension along which to scatter.
            index: Indices of elements to scatter.
            src: Source values to scatter into the input.
            reduce: Reduction operation (`'sum'`, `'prod'`, `'mean'`, `'amax'`, `'amin'`).
            include_self: Whether to include existing values in the reduction.

        Returns:
            NestedTensor: A new NestedTensor with scatter-reduced values.

        Examples:
            >>> import torch
            >>> from danling.tensors import NestedTensor
            >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
            >>> index = torch.tensor([[0, 1], [1, 0]])
            >>> src = torch.ones_like(nt.tensor)
            >>> out = torch.scatter_reduce(nt, 1, index, src, reduce='sum')
            >>> ref = torch.scatter_reduce(nt.tensor, 1, index, src, reduce='sum')
            >>> torch.equal(out, ref)
            True
        """
        from .aten_functions import scatter_reduce as _aten_scatter_reduce

        return _aten_scatter_reduce(
            torch.ops.aten.scatter_reduce.two, (input, dim, index, src, reduce), {"include_self": include_self}
        )


@NestedTensorFuncRegistry.implement(torch.take, compile_safe=True)
def take(input: NestedTensor, index, *, out=None):
    r"""
    Returns a new tensor with the elements of `input` at the given indices.
    See also [torch.take][].

    Plain Tensor indices address flattened packed values without padding. A
    NestedTensor index addresses each corresponding sample independently.

    Args:
        input: The input NestedTensor.
        index: Indices into the flattened tensor.
        out: Not supported for NestedTensor.

    Returns:
        Tensor | NestedTensor: Elements at the given indices.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1, 2]), torch.tensor([3, 4]))
        >>> index = torch.tensor([0, 3])
        >>> torch.equal(torch.take(nt, index), torch.take(nt.tensor, index))
        True
    """
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.take(..., out=...) is not supported for NestedTensor.")

    if isinstance(index, NestedTensor):
        if _batch_size(input) != _batch_size(index):
            raise ValueError(
                "NestedTensor batch length mismatch between input and index: "
                f"input={_batch_size(input)}, index={_batch_size(index)}"
            )
        return NestedTensor(torch.take(t.reshape(-1), i) for t, i in zip(input._storage, index._storage))

    if index.device != input.values().device:
        index = index.to(input.values().device)
    return torch.take(input.values().reshape(-1), index)


if hasattr(torch, "take_along_dim"):

    @NestedTensorFuncRegistry.implement(torch.take_along_dim)
    @NestedTensorFuncRegistry.implement(torch.Tensor.take_along_dim)
    def take_along_dim(input: NestedTensor, indices, dim=None):
        r"""
        Selects values from `input` at the 1-dimensional indices from `indices` along the given `dim`.
        See also [torch.take_along_dim][].

        Args:
            input: The input NestedTensor.
            indices: Indices to take along the given dimension.
            dim: Dimension to select along. If None, operates on flattened tensors.

        Returns:
            NestedTensor: A new NestedTensor with selected values.

        Examples:
            >>> import torch
            >>> from danling.tensors import NestedTensor
            >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
            >>> indices = torch.tensor([[0, 1], [1, 0]])
            >>> out = torch.take_along_dim(nt, indices, dim=1)
            >>> ref = torch.take_along_dim(nt.tensor, indices, dim=1)
            >>> torch.equal(out, ref)
            True
        """
        from .aten_functions import (
            _gather_equivalent_index,
            _logical_batched_take_along,
            _pack_uniform_logical_dense,
            _packed_static_dim,
            _packed_with_static_tail_from_values,
        )
        from .aten_functions import gather as _aten_gather
        from .nested_tensor import NestedTensor
        from .ops import _dense_alignment_is_valid, _dense_alignment_to_values, _DenseReading

        if not isinstance(input, NestedTensor) and isinstance(indices, NestedTensor):
            if dim is None:
                return indices._packed_like_unchecked(torch.take_along_dim(input, indices.values(), dim=None))
            if input.dim() != indices.dim():
                raise RuntimeError("take_along_dim: input and indices must have the same number of dimensions")
            input = _pack_uniform_logical_dense(indices, input)

        dim_adj = None if dim is None else _translate_non_batch_dim(input, dim, name="take_along_dim")
        if (
            dim_adj is not None
            and len(input._ragged_dims) > 1
            and isinstance(indices, Tensor)
            and not isinstance(indices, NestedTensor)
            and indices.dim() == input.dim()
        ):
            return _logical_batched_take_along(input, dim, dim_adj, indices)
        if (
            dim_adj is not None
            and input._ragged_dims == (dim_adj,)
            and isinstance(indices, Tensor)
            and not isinstance(indices, NestedTensor)
            and indices.dim() == input.dim()
        ):
            source_shape = list(input.shape)
            source_shape[dim % input.dim()] = 1
            shape = list(torch.broadcast_shapes(source_shape, indices.shape))
            shape[dim % input.dim()] = indices.shape[dim % input.dim()]
            return _aten_gather(torch.ops.aten.gather.default, (input, dim, indices.expand(shape)), {})
        aligned_indices = input._maybe_exact_shape_nested_like(indices)
        if aligned_indices is not None:
            indices = aligned_indices
        if isinstance(indices, NestedTensor) and _batch_size(input) != _batch_size(indices):
            raise ValueError(
                "NestedTensor batch length mismatch between input and indices: "
                f"input={_batch_size(input)}, indices={_batch_size(indices)}"
            )

        if (
            dim_adj is not None
            and input._ragged_dims == (dim_adj,)
            and isinstance(indices, NestedTensor)
            and indices._ragged_dims == input._ragged_dims
            and indices._permutation == input._permutation
        ):
            tail = torch.broadcast_shapes(input.values().shape[1:], indices.values().shape[1:])
            input = _packed_with_static_tail_from_values(input, input.values().expand(input.values().shape[0], *tail))
            indices = _packed_with_static_tail_from_values(
                indices, indices.values().expand(indices.values().shape[0], *tail)
            )
            return _aten_gather(torch.ops.aten.gather.default, (input, dim, indices), {})
        if dim_adj is not None and isinstance(indices, Tensor) and not isinstance(indices, NestedTensor):
            values_dim = _packed_static_dim(input, dim_adj)
            if values_dim is not None and indices.dim() == input.dim():
                aligned = tuple(indices.shape)
                checked = list(aligned)
                # Only retained axes broadcast; the selected extent is arbitrary.
                checked[dim % input.dim()] = 1
                checked[_get_batch_dim(input)] = _batch_size(input)
                if aligned[_get_batch_dim(input)] in (1, _batch_size(input)) and _dense_alignment_is_valid(
                    input, tuple(checked)
                ):
                    index_values = _dense_alignment_to_values(
                        input, indices.to(device=input.device), _DenseReading(aligned, False)
                    )
                    values = torch.take_along_dim(input.values(), index_values, dim=values_dim)
                    return _packed_with_static_tail_from_values(input, values)

        # Reading along a dim is gathering along it once the two operands agree everywhere else,
        # so hand the whole packed repertoire of ``gather`` to ``take_along_dim`` instead of
        # keeping a second, loop-only implementation of the same operator.
        if (
            dim_adj is not None
            and isinstance(indices, NestedTensor)
            and _gather_equivalent_index(input, indices, dim_adj)
        ):
            return _aten_gather(torch.ops.aten.gather.default, (input, dim, indices), {})

        _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "torch_functions.take_along_dim")
        if isinstance(indices, NestedTensor):
            return NestedTensor(
                torch.take_along_dim(t, i, dim=dim_adj) for t, i in zip(input._storage, indices._storage)
            )
        indices_device = indices if indices.device == input.device else indices.to(device=input.device)
        return NestedTensor(torch.take_along_dim(t, indices_device, dim=dim_adj) for t in input._storage)


@NestedTensorFuncRegistry.implement(torch.where, compile_safe=True)
def where(condition, input, other):
    r"""
    Return a tensor of elements selected from either `input` or `other`, depending on `condition`.
    See also [torch.where][].

    Args:
        condition: Boolean condition tensor.
        input: Values selected where condition is True.
        other: Values selected where condition is False.

    Returns:
        NestedTensor: A new NestedTensor with elements chosen by condition.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> cond = nt > 2
        >>> out = torch.where(cond, nt, 0.0)
        >>> ref = torch.where(cond.tensor, nt.tensor, 0.0)
        >>> torch.equal(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    def select_aten_where(input_value, other_value):
        # aten.where uses distinct scalar/tensor overloads, so select the schema
        # explicitly instead of relying on implicit casts before __torch_dispatch__.
        input_is_tensor = isinstance(input_value, (Tensor, NestedTensor))
        other_is_tensor = isinstance(other_value, (Tensor, NestedTensor))
        if input_is_tensor and other_is_tensor:
            return torch.ops.aten.where.self
        if input_is_tensor:
            return torch.ops.aten.where.ScalarOther
        if other_is_tensor:
            return torch.ops.aten.where.ScalarSelf
        return torch.ops.aten.where.Scalar

    def to_nested(value, ref: NestedTensor, *, dtype=None) -> NestedTensor:
        if isinstance(value, NestedTensor):
            return cast(NestedTensor, value.to(dtype=dtype)) if dtype is not None else value
        aligned = ref._maybe_exact_shape_nested_like(value)
        if aligned is not None:
            return cast(NestedTensor, aligned.to(dtype=dtype)) if dtype is not None else aligned
        storage = []
        for t in ref._storage:
            if isinstance(value, Tensor):
                vt = value.to(device=t.device)
            else:
                scalar_dtype = dtype if dtype is not None else (t.dtype if t.is_floating_point() else None)
                vt = torch.as_tensor(value, device=t.device, dtype=scalar_dtype)
            if dtype is not None:
                vt = vt.to(dtype)
            try:
                vt = vt.expand_as(t)
            except RuntimeError:
                vt = vt.expand(t.shape)
            storage.append(vt)
        return NestedTensor(storage, **ref._meta())

    ref = next((v for v in (input, other, condition) if isinstance(v, NestedTensor)), None)
    if ref is None:
        return torch.where(condition, input, other)

    if _needs_outer_autograd(condition, input, other):
        # Enter aten through the outer wrappers so AOT owns the differentiable
        # edges. Normalize weak Python scalars to 0-D tensors first: the
        # ScalarOther/ScalarSelf overloads do not preserve that wrapper edge in
        # compiled backward, while ``where.self`` does and has the same promoted
        # result dtype.
        value_tensors = [value for value in (input, other) if isinstance(value, Tensor)]
        if len(value_tensors) == 1:
            anchor = value_tensors[0]
            anchor_values = anchor.values() if isinstance(anchor, NestedTensor) else anchor
            scalar = other if anchor is input else input
            scalar_dtype = torch.result_type(anchor_values, scalar)
            scalar_tensor = torch.scalar_tensor(scalar, dtype=scalar_dtype, device=ref.device)
            if anchor is input:
                other = scalar_tensor
            else:
                input = scalar_tensor
        elif not value_tensors:
            scalar_dtype = torch.result_type(input, other)
            input = torch.scalar_tensor(input, dtype=scalar_dtype, device=ref.device)
            other = torch.scalar_tensor(other, dtype=scalar_dtype, device=ref.device)
        with torch._C.DisableTorchFunctionSubclass():
            return torch.where(condition, input, other)

    from .aten_functions import _ternary_handler

    with suppress(NotImplementedError):
        return _ternary_handler(select_aten_where(input, other), (condition, input, other), {})

    if _is_compiling():
        _compile_unsupported("torch.where", "operands are not compatible with the packed layout")

    cond_nt = to_nested(condition, ref, dtype=torch.bool)
    input_nt = to_nested(input, ref)
    other_nt = to_nested(other, ref)
    for nested in (cond_nt, input_nt, other_nt):
        if _batch_size(nested) != _batch_size(ref):
            raise ValueError(
                "NestedTensor batch length mismatch between ref and nested: "
                f"ref={_batch_size(ref)}, nested={_batch_size(nested)}"
            )
    return NestedTensor(
        (torch.where(c, x, y) for c, x, y in zip(cond_nt._storage, input_nt._storage, other_nt._storage)),
        **ref._meta(),
    )


# Linear Algebra
# NOTE: The common aten-level cases (NT * plain Tensor, matching packed structure) are
# handled by aten_functions.py (aten.mm, aten.bmm, aten.addmm) operating directly on
# concat. These torch-level handlers cover mixed-type cases and mismatched structures.


@NestedTensorFuncRegistry.implement(torch.addmm)
def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    r"""
    Performs a matrix multiplication of the matrices ``mat1`` and ``mat2`` and adds ``input``.
    See also [torch.addmm][].
    """
    from .aten_functions import addmm as _aten_addmm
    from .nested_tensor import NestedTensor

    for operand in (mat1, mat2):
        rank = operand._physical_shape.size(1) if isinstance(operand, NestedTensor) else operand.dim()
        if rank != 2:
            raise RuntimeError("addmm expects 2-D matrix operands")

    if out is not None:
        raise NotImplementedError("torch.addmm(..., out=...) is not supported for NestedTensor.")

    if isinstance(mat1, NestedTensor) and not isinstance(mat2, NestedTensor):
        with contextlib.suppress(NotImplementedError):
            return _aten_addmm(torch.ops.aten.addmm.default, (input, mat1, mat2), {"beta": beta, "alpha": alpha})
    if isinstance(mat1, Tensor) and isinstance(mat2, NestedTensor):
        with contextlib.suppress(NotImplementedError):
            return _aten_addmm(torch.ops.aten.addmm.default, (input, mat1, mat2), {"beta": beta, "alpha": alpha})

    if isinstance(mat1, NestedTensor) or isinstance(mat2, NestedTensor):
        result = torch.matmul(mat1, mat2)
        if alpha != 1:
            result = torch.mul(result, alpha)
        if beta == 0:
            return result
        bias = input if beta == 1 else torch.mul(input, beta)
        return torch.add(result, bias)

    if isinstance(input, NestedTensor):
        from .aten_functions import per_element_fallback

        return per_element_fallback(torch.ops.aten.addmm.default, (input, mat1, mat2), {"alpha": alpha, "beta": beta})

    return torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)


@NestedTensorFuncRegistry.implement(torch.addr)
def addr(input, vec1, vec2, *, beta=1, alpha=1, out=None):
    r"""
    Performs the outer product of ``vec1`` and ``vec2`` and adds it to ``input``.
    See also [torch.addr][].
    """
    from .aten_functions import _packed_with_shape, _packed_with_tail_from_values
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.addr(..., out=...) is not supported for NestedTensor.")

    if isinstance(vec1, NestedTensor) and isinstance(vec2, NestedTensor):
        from .aten_functions import per_element_fallback

        _validate_pairwise_batch_length(vec1, vec2, op_name="addr", lhs_name="vec1", rhs_name="vec2")
        return per_element_fallback(torch.ops.aten.addr.default, (input, vec1, vec2), {"alpha": alpha, "beta": beta})
    if isinstance(input, NestedTensor):
        from .aten_functions import per_element_fallback

        return per_element_fallback(torch.ops.aten.addr.default, (input, vec1, vec2), {"alpha": alpha, "beta": beta})

    if isinstance(vec1, NestedTensor) and not isinstance(vec2, NestedTensor):
        if (
            isinstance(vec2, Tensor)
            and vec1.values().dim() == 1
            and vec2.dim() == 1
            and isinstance(input, Tensor)
            and (
                input.dim() == 0 or (input.dim() == 2 and input.shape[0] == 1 and input.shape[1] in (1, vec2.shape[0]))
            )
        ):
            values = torch.addr(input, vec1.values(), vec2, beta=beta, alpha=alpha)
            return _packed_with_tail_from_values(vec1, values)
        if _is_compiling():
            _compile_unsupported("torch.addr", "only packed NestedTensor-vector outer-product cases are compile-safe")
        return NestedTensor(
            (torch.addr(input, t, vec2, beta=beta, alpha=alpha) for t in vec1.unbind(_get_batch_dim(vec1))),
            **vec1._meta(),
        )
    if isinstance(vec2, NestedTensor) and not isinstance(vec1, NestedTensor):
        if (
            isinstance(vec1, Tensor)
            and vec1.dim() == 1
            and vec2.values().dim() == 1
            and isinstance(input, Tensor)
            and (
                input.dim() == 0 or (input.dim() == 2 and input.shape[1] == 1 and input.shape[0] in (1, vec1.shape[0]))
            )
        ):
            bias_values = input if input.dim() == 0 else input.transpose(0, 1)
            values = torch.addr(bias_values, vec2.values(), vec1, beta=beta, alpha=alpha)
            shape, packed_sizes, element_shapes = vec2._shape_meta_from_components(
                prefix=(int(vec1.shape[0]),),
                keep_dims=(0,),
            )
            return _packed_with_shape(
                vec2,
                values,
                shape,
                vec2._logical_shape_from_components(prefix=(int(vec1.shape[0]),), keep_dims=(0,)),
                permutation=(1, 0),
                preserve_ragged_offsets=True,
                packed_sizes=packed_sizes,
                element_shapes=element_shapes,
            )
        if _is_compiling():
            _compile_unsupported("torch.addr", "only packed vector-with-NestedTensor cases are compile-safe")
        return NestedTensor(
            (torch.addr(input, vec1, t, beta=beta, alpha=alpha) for t in vec2.unbind(_get_batch_dim(vec2))),
            **vec2._meta(),
        )

    return torch.addr(input, vec1, vec2, beta=beta, alpha=alpha)


@NestedTensorFuncRegistry.implement(torch.Tensor.baddbmm, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.baddbmm)
def baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None):
    r"""Multiply logical rank-three matrix batches and add a broadcast bias.

    NestedTensor samples are two-dimensional matrices. Its designated sample
    batch is preserved, including ``batch_first=False``; dense operands always
    use their leading dimension as the batch. Matrix batches do not broadcast.
    """
    from .aten_functions import baddbmm as _aten_baddbmm

    if out is not None:
        raise NotImplementedError("torch.baddbmm(..., out=...) is not supported for NestedTensor.")
    return _aten_baddbmm(torch.ops.aten.baddbmm.default, (input, batch1, batch2), {"beta": beta, "alpha": alpha})


@NestedTensorFuncRegistry.implement(torch.Tensor.bmm, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.bmm)
def bmm(input, mat2, *, out=None):
    r"""Multiply logical rank-three batches, pairing two-dimensional sample matrices.

    A NestedTensor uses its designated sample batch, including when
    ``batch_first=False``. A dense operand uses its leading batch dimension.
    Both operands must have exactly the same batch size; no batch broadcasting
    or extra per-sample batch dimensions are accepted.

    Packed weighted-row products support first-order autograd. Their native
    PyTorch embedding-bag backend currently does not implement double backward.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.arange(8.0).reshape(2, 4)
        >>> b = torch.arange(8.0).reshape(4, 2)
        >>> left, right = NestedTensor(a, a), NestedTensor(b, b)
        >>> output = torch.bmm(left, right)
        >>> torch.allclose(output, NestedTensor(a @ b, a @ b))
        True
    """
    from .aten_functions import bmm as _aten_bmm

    if out is not None:
        raise NotImplementedError("torch.bmm(..., out=...) is not supported for NestedTensor.")
    return _aten_bmm(torch.ops.aten.bmm.default, (input, mat2), {})


def _matrix_last2_to_scalar_public(input, op):
    if input.values().dim() > 2 or input._physical_shape.size(1) != 2:
        return None

    torch._assert_async(
        (input._physical_shape[:, 0] == input._physical_shape[:, 1]).all(),
        "linalg.det: A must be batches of square matrices",
    )
    device = input.device
    batch = _batch_size(input)
    rows = input._physical_shape[:, 0].to(device=device, dtype=torch.long)
    cols = input._physical_shape[:, 1].to(device=device, dtype=torch.long)
    max_rows, max_cols = input._max_physical_dims()

    padded = input.values().new_zeros((batch, max_rows, max_cols))
    if input.values().numel() > 0:
        padded[input._packed_dense_index(device=device)] = input.values()

    row_coords = torch.arange(max_rows, device=device, dtype=torch.long).view(1, max_rows, 1)
    col_coords = torch.arange(max_cols, device=device, dtype=torch.long).view(1, 1, max_cols)
    inside = (row_coords < rows.view(batch, 1, 1)) & (col_coords < cols.view(batch, 1, 1))
    eye = torch.eye(max_rows, max_cols, dtype=input.dtype, device=device).expand(batch, -1, -1)
    values = op(torch.where(inside, padded, eye))
    return input._from_scalar_result_values(values)


@NestedTensorFuncRegistry.implement(torch.det)
def det(input):
    r"""Apply [torch.det][] to each element of a NestedTensor."""
    output = _matrix_last2_to_scalar_public(input, torch.det)
    if output is not None:
        return output
    return torch.ops.aten.det.default(input)


def _packed_index_from_element_flat(source, batch, local):
    r"""Map logical per-element flat positions onto scalar packed storage."""
    values = source.values()
    sizes = source._physical_shape.to(device=batch.device, dtype=torch.long)[batch]
    coordinates = [local] * source._physical_shape.shape[1]
    for dim in range(len(coordinates) - 1, -1, -1):
        coordinates[dim] = local.remainder(sizes[:, dim])
        local = local.div(sizes[:, dim], rounding_mode="floor")
    rows = torch.zeros_like(batch)
    for dim in source._ragged_dims:
        rows = rows * sizes[:, dim] + coordinates[dim]
    indices = source.packed_offsets(device=batch.device)[batch] + rows
    for dim, extent in zip(source._static_dims, values.shape[1:]):
        indices = indices * extent + coordinates[dim]
    return indices


def _packed_flatten_elements(source):
    r"""Flatten each logical element without padding or changing its value order."""
    values = source.values()
    lengths = source._physical_shape.prod(1)
    offsets = _offsets_from_packed_lengths(lengths).to(values.device)
    batch = torch.repeat_interleave(
        torch.arange(_batch_size(source), device=values.device), lengths.to(values.device), output_size=values.numel()
    )
    local = torch.arange(values.numel(), device=values.device) - offsets[batch]
    indices = _packed_index_from_element_flat(source, batch, local)
    return values.reshape(-1).index_select(0, indices), lengths


def _packed_diagflat(input, offset):
    r"""Materialize only the requested per-sample diagonal matrices."""
    flat, lengths = _packed_flatten_elements(input)
    sides = lengths + abs(offset)
    matrix_lengths = sides.square()
    output_size = matrix_lengths.sum().item()
    torch._check(output_size >= 0)
    output = flat.new_zeros((output_size,))
    batch = torch.repeat_interleave(
        torch.arange(_batch_size(input), device=flat.device), lengths.to(flat.device), output_size=flat.numel()
    )
    starts = _offsets_from_packed_lengths(lengths).to(flat.device)
    local = torch.arange(flat.numel(), device=flat.device) - starts[batch]
    side = sides.to(flat.device)[batch]
    positions = _offsets_from_packed_lengths(matrix_lengths).to(flat.device)[batch]
    positions = positions + (local + builtins.max(-offset, 0)) * side + local + builtins.max(offset, 0)
    output = output.scatter(0, positions, flat)
    return input.packed_with_square_lengths(output, sides)


@NestedTensorFuncRegistry.implement(torch.diag, compile_safe=True)
def diag(input, diagonal=0):
    r"""
    Apply [torch.diag][] to each element of a NestedTensor.

    For 1-D elements, returns a 2-D diagonal matrix per element.
    For 2-D elements, returns the diagonal as a 1-D tensor per element.
    """
    rank = input._physical_shape.shape[1]
    if rank == 1:
        return _packed_diagflat(input, diagonal)
    if rank != 2:
        raise RuntimeError("diag(): Supports 1D or 2D tensors only")
    lengths = (input._physical_shape.min(1).values - abs(diagonal)).clamp_min(0)
    if diagonal > 0:
        lengths = torch.minimum(input._physical_shape[:, 0], input._physical_shape[:, 1] - diagonal).clamp_min(0)
    elif diagonal < 0:
        lengths = torch.minimum(input._physical_shape[:, 0] + diagonal, input._physical_shape[:, 1]).clamp_min(0)
    output_size = lengths.sum().item()
    torch._check(output_size >= 0)
    device = input.values().device
    batch = torch.repeat_interleave(
        torch.arange(_batch_size(input), device=device), lengths.to(device), output_size=output_size
    )
    local = torch.arange(output_size, device=device) - _offsets_from_packed_lengths(lengths).to(device)[batch]
    columns = input._physical_shape[:, 1].to(device)[batch]
    element_flat = (local + builtins.max(-diagonal, 0)) * columns + local + builtins.max(diagonal, 0)
    indices = _packed_index_from_element_flat(input, batch, element_flat)
    values = input.values().reshape(-1).index_select(0, indices)
    return input.packed_with_lengths(values, lengths)


@NestedTensorFuncRegistry.implement(torch.diagflat, compile_safe=True)
def diagflat(input, offset=0):
    r"""Apply [torch.diagflat][] to each element of a NestedTensor."""
    return _packed_diagflat(input, offset)


@NestedTensorFuncRegistry.implement(torch.diagonal)
def diagonal(input, offset=0, dim1=0, dim2=1):
    r"""
    Apply [torch.diagonal][] to each element of a NestedTensor.

    Dimensions are translated to skip the batch dimension.
    """
    # The aten handler preserves the packed fast path for static dims and keeps
    # ragged-dim diagonals on the per-element path.
    return torch.ops.aten.diagonal.default(input, offset, dim1, dim2)


def _has_uniform_packed_vector_lengths(source) -> bool:
    r"""Return whether a packed vector batch can reshape to ``[B, -1]`` safely."""
    if _batch_size(source) == 0:
        return False
    if source._packed_sizes is not None:
        return len(set(source._packed_sizes)) == 1

    lengths = source._offsets[1:] - source._offsets[:-1]
    uniform = torch.all(lengths == lengths[:1])
    from .aten_functions import _is_fake_tensor

    if _is_compiling() or _is_fake_tensor(source._offsets):
        torch._assert_async(uniform, "NestedTensor dot requires uniform vector lengths")
        return True
    return bool(uniform)


def _from_per_element_scalar_results(source, results) -> NestedTensor:
    r"""Stack per-element scalar results without forwarding ragged dimensions."""
    values = tuple(results)
    stacked = torch.stack(values) if values else source.values().new_empty((0,))
    return source._from_scalar_result_values(stacked)


@NestedTensorFuncRegistry.implement(torch.dot)
def dot(input, other, *, out=None):
    r"""Compute vector dot products for NestedTensor operands, using packed scalar fast paths for uniform vectors."""
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.dot(..., out=...) is not supported for NestedTensor.")

    if isinstance(input, NestedTensor):
        if isinstance(other, NestedTensor):
            _validate_pairwise_batch_length(input, other, op_name="dot", lhs_name="input", rhs_name="other")
            if (
                input.values().dim() == 1
                and other.values().dim() == 1
                and input._has_same_structure(other)
                and _has_uniform_packed_vector_lengths(input)
            ):
                values = (input.values() * other.values()).view(_batch_size(input), -1).sum(dim=1)
                return input._from_scalar_result_values(values)
            if _is_compiling():
                _compile_unsupported("torch.dot", "only uniform packed NestedTensor vector pairs are compile-safe")
            return _from_per_element_scalar_results(
                input,
                (torch.dot(lhs, rhs) for lhs, rhs in zip(input._storage, other._storage)),
            )
        if _is_compiling():
            _compile_unsupported("torch.dot", "only uniform packed NestedTensor vector pairs are compile-safe")
        return _from_per_element_scalar_results(input, (torch.dot(lhs, other) for lhs in input._storage))
    if isinstance(other, NestedTensor):
        if _is_compiling():
            _compile_unsupported("torch.dot", "only uniform packed NestedTensor vector pairs are compile-safe")
        return _from_per_element_scalar_results(other, (torch.dot(input, rhs) for rhs in other._storage))
    return torch.dot(input, other)


@NestedTensorFuncRegistry.implement(torch.einsum)
def einsum(equation, *operands):
    r"""
    Apply [torch.einsum][] per element of a NestedTensor.

    Equations can describe individual samples with shared dense parameters, or retain
    logical batch axes in an ellipsis. A dense operand spelling out the complete logical
    ellipsis prefix is read at the corresponding batch and ragged coordinates; shorter
    per-element prefixes remain shared across samples. Packed contractions support named
    static tails and leading named ragged axes retained by an explicit output, preserving
    ragged row order and logical static-prefix dimensions.
    """
    from .nested_tensor import NestedTensor

    nt_indices = [i for i, op in enumerate(operands) if isinstance(op, NestedTensor)]
    if not nt_indices:
        raise TypeError("einsum: at least one operand must be a NestedTensor")

    ref_idx = nt_indices[0]
    ref = operands[ref_idx]
    for idx in nt_indices[1:]:
        other = operands[idx]
        _validate_pairwise_batch_length(
            ref, other, op_name="einsum", lhs_name=f"operand[{ref_idx}]", rhs_name=f"operand[{idx}]"
        )

    normalized_equation = equation.replace(" ", "")
    output = _einsum_packed_fastpath(normalized_equation, operands)
    if output is not None:
        return output

    if normalized_equation in {
        "ij,jk->ik",
        "...ij,jk->...ik",
        "...ij,...jk->...ik",
        "ij,...jk->...ik",
        "ij,j->i",
        "...ij,j->...i",
        "...ij,...j->...i",
        "i,ij->j",
        "i,...ij->...j",
        "...i,...ij->...j",
    }:
        lhs, rhs = operands
        # With one shared operand einsum broadcasts singleton contracted
        # axes and preserves any leading axes named only by the dense term.
        terms = normalized_equation.split("->")[0]
        if len(nt_indices) == 1 and ref.dim() == 3:
            names = terms.split(",")
            if ref.ragged_dims == (ref_idx,) and len(names[ref_idx].removeprefix("...")) == 2:
                dense = operands[1 - ref_idx]
                rank = len(names[1 - ref_idx].removeprefix("..."))
                if terms.count("...") == 2 and dense.dim() == rank + 1:
                    # Preserve tiled bmm for ordinary matrix products. Replicating
                    # a full projection matrix for every row can be prohibitive.
                    if (
                        rank == 2
                        and dense.size(0) == _batch_size(ref)
                        and ref.values().size(1) != 1
                        and dense.size(-2 + ref_idx) == ref.values().size(1)
                    ):
                        return torch.matmul(lhs, rhs)
                    # Both ellipses carry the batch. Read the dense operand
                    # at the owner of each packed row or column.
                    if dense.size(0) != 1:
                        torch._check(dense.size(0) == _batch_size(ref), lambda: "einsum batch dimensions must match")
                        dense = dense.index_select(0, ref.packed_batch_indices(device=dense.device))
                    if ref_idx == 0:
                        values = torch.einsum("xi,xi->x" if rank == 1 else "xi,xij->xj", ref.values(), dense)
                    else:
                        values = torch.einsum("xi,xi->x" if rank == 1 else "xij,xj->xi", dense, ref.values())
                elif ref_idx == 0:
                    values = torch.einsum(normalized_equation, lhs.values(), rhs)
                    if values.dim() > 1:
                        values = values.movedim(-2, 0)
                else:
                    values = torch.einsum(normalized_equation, lhs, rhs.values().transpose(0, 1)).movedim(-1, 0)
                return _einsum_projection(ref, values)
        return torch.matmul(lhs, rhs)

    if _is_compiling():
        _compile_unsupported("torch.einsum", f"equation {equation!r} is not on a compile-safe fast path")

    stripped = None
    if "->" in normalized_equation and "..." not in normalized_equation:
        lhs_terms = normalized_equation.split("->")[0].split(",")
        if ref_idx < len(lhs_terms) and len(lhs_terms[ref_idx]) == ref.dim():
            stripped = _einsum_strip_batch(normalized_equation)
    elem_equation, batched = stripped if stripped is not None else (None, None)
    n = _batch_size(ref)
    results = []
    for elem_idx in range(n):
        elem_operands = []
        for op_idx, op in enumerate(operands):
            if isinstance(op, NestedTensor):
                elem_operands.append(op._storage[elem_idx])  # NT operand: drop batch -> element
            elif batched is not None and batched[op_idx] and isinstance(op, Tensor) and op.dim() >= 1:
                if op.shape[0] == n:
                    elem_operands.append(op[elem_idx])  # dense operand carrying the batch dim
                elif op.shape[0] == 1:
                    elem_operands.append(op[0])  # dense operand with a singleton (broadcast) batch
                else:
                    elem_operands.append(op)  # let torch.einsum raise on a genuine mismatch
            else:
                elem_operands.append(op)  # shared/broadcast dense operand (no batch axis)
        results.append(torch.einsum(elem_equation or equation, *elem_operands))
    return NestedTensor(results, **ref._meta())


def _einsum_prefix_layout(ref: NestedTensor, prefix_rank: int, dense_prefixes: tuple, shared_prefixes: tuple):
    r"""Expand singleton packed coordinates retained by a dense ellipsis."""
    from .aten_functions import _packed_with_shape

    logical_rank = prefix_rank + 1
    prefix = tuple(ref.shape[:logical_rank])
    broadcast_prefix = torch.broadcast_shapes(prefix, *dense_prefixes)
    batch_dim = _get_batch_dim(ref)
    batch_size = broadcast_prefix[batch_dim]
    shared_dims = {
        dim: broadcast_prefix[_logical_dim_for_element_dim(ref, dim)]
        for dim in ref.ragged_dims
        if any(prefix[_logical_dim_for_element_dim(ref, dim)] != 1 for prefix in shared_prefixes)
    }
    replacements = {
        dim: broadcast_prefix[_logical_dim_for_element_dim(ref, dim)]
        for dim in ref.ragged_dims
        if prefix[_logical_dim_for_element_dim(ref, dim)] == 1
        and broadcast_prefix[_logical_dim_for_element_dim(ref, dim)] != 1
    }
    if batch_size == _batch_size(ref) and not replacements and not shared_dims:
        return ref

    shape = ref._physical_shape.expand(batch_size, -1).clone() if _batch_size(ref) == 1 else ref._physical_shape.clone()
    factor = batch_size if _batch_size(ref) == 1 else 1
    logical_shape = list(ref.shape)
    logical_shape[batch_dim] = batch_size
    for dim, size in replacements.items():
        shape[:, dim] = torch.where(shape[:, dim] == 1, size, shape[:, dim])
        factor *= size
        logical_shape[_logical_dim_for_element_dim(ref, dim)] = size
    for dim, size in shared_dims.items():
        # A shared per-element operand follows ordinary broadcasting for each
        # sample. Full logical dense operands instead crop their padded axes.
        torch._assert_async(
            torch.all((shape[:, dim] == 1) | (shape[:, dim] == size)),
            "einsum(): shared dense ellipsis dimensions must broadcast with every element",
        )
        shape[:, dim] = size
        logical_shape[_logical_dim_for_element_dim(ref, dim)] = size
    counts = shape[:, list(ref.ragged_dims)].prod(dim=-1)
    offsets = F.pad(counts.cumsum(0), (1, 0))
    if shared_dims:
        if all(dim in shared_dims for dim in ref.ragged_dims):
            rows = batch_size
            for dim in ref.ragged_dims:
                rows *= shared_dims[dim]
        else:
            from .aten_functions import _ragged_reduction_size_binding

            rows = _ragged_reduction_size_binding(counts).shape[0]
    else:
        rows = ref.values().shape[0] * factor
    placeholder = ref.values().new_empty(()).expand(rows, *ref.values().shape[1:])
    return _packed_with_shape(
        ref,
        placeholder,
        shape,
        logical_shape,
        offsets=offsets,
        permutation=ref._permutation,
        force_explicit_ragged_dims=ref.ragged_dims,
    )


def _einsum_prefix_values(source: NestedTensor, layout: NestedTensor):
    r"""Read an operand at the expanded layout's actual packed coordinates."""
    batch, local = layout._packed_batch_local_indices(device=source.device)
    coordinates = layout._packed_varying_coords(batch, local, device=source.device)
    source_batch = torch.zeros_like(batch) if _batch_size(source) == 1 else batch
    shape = source._physical_shape.to(device=source.device).index_select(0, source_batch)
    source_local = torch.zeros_like(local)
    for dim, coordinate in zip(layout.ragged_dims, coordinates):
        size = shape[:, dim]
        source_local = source_local * size + torch.where(size == 1, 0, coordinate)
    offsets = source._offsets.to(device=source.device).index_select(0, source_batch)
    return source.values().index_select(0, offsets + source_local)


def _einsum_static_tail(equation: str, operands: tuple):
    r"""Contract named static tails while retaining a common packed ellipsis prefix."""
    from .aten_functions import _packed_with_shape
    from .nested_tensor import NestedTensor
    from .ops import _has_same_ragged_structure

    if equation.count("->") != 1:
        return None
    inputs, output = equation.split("->")
    terms = inputs.split(",")
    if len(terms) != len(operands) or not output.startswith("..."):
        return None
    output_labels = output[3:]
    if output_labels and not output_labels.isalpha():
        return None
    labels = [term[3:] if term.startswith("...") else term for term in terms]
    if any(label and not label.isalpha() for label in labels):
        return None
    nested = [(index, operand) for index, operand in enumerate(operands) if isinstance(operand, NestedTensor)]
    if not nested:
        return None
    ref_index, ref = nested[0]
    prefix_rank = int(ref._physical_shape.size(1)) - len(labels[ref_index])
    ragged_rank = len(ref.ragged_dims)
    if any(dim >= prefix_rank for dim in ref.ragged_dims) or _get_batch_dim(ref) >= prefix_rank + 1:
        return None
    for index, operand in nested:
        rank = int(operand._physical_shape.size(1))
        if (
            not terms[index].startswith("...")
            or rank - len(labels[index]) != prefix_rank
            or operand.batch_first != ref.batch_first
            or operand.ragged_dims != ref.ragged_dims
        ):
            return None
        if not _has_same_ragged_structure(ref, operand):
            return None
    # The packed ellipsis is one row axis plus every logical static-prefix axis.
    # Read dense ellipses against their ordinary right-aligned logical coordinates, then
    # gather the actual packed batch/ragged positions from that existing dense storage.
    logical_prefix_rank = prefix_rank + 1
    batch_dim = _get_batch_dim(ref)
    dense_prefixes = {}
    shared_prefixes = []
    for index, (term, label, operand) in enumerate(zip(terms, labels, operands)):
        if isinstance(operand, NestedTensor) or not term.startswith("..."):
            continue
        dense_prefix_rank = operand.dim() - len(label)
        if dense_prefix_rank < 0 or dense_prefix_rank > logical_prefix_rank:
            return None
        prefix = tuple(operand.shape[:dense_prefix_rank])
        if dense_prefix_rank <= prefix_rank:
            # An ellipsis no wider than the element prefix describes a shared
            # per-element operand. Insert the configured batch axis explicitly.
            prefix = (1,) * (prefix_rank - dense_prefix_rank) + prefix
            prefix = (*prefix[:batch_dim], 1, *prefix[batch_dim:])
            shared_prefixes.append(prefix)
        dense_prefixes[index] = prefix
    layout = _einsum_prefix_layout(ref, prefix_rank, tuple(dense_prefixes.values()), tuple(shared_prefixes))
    packed_operands = []
    collapsed = [_get_batch_dim(ref), *(_logical_dim_for_element_dim(ref, dim) for dim in ref.ragged_dims)]
    static_prefix = [dim for dim in range(logical_prefix_rank) if dim not in collapsed]
    coordinates = None
    for index, (term, label, operand) in enumerate(zip(terms, labels, operands)):
        if isinstance(operand, NestedTensor):
            # Logical static axes may have been permuted without repacking ragged rows.
            static = tuple(dim for dim in range(int(operand._physical_shape.size(1))) if dim not in operand.ragged_dims)
            order = (0, *(1 + operand._static_dims.index(dim) for dim in static))
            values = operand.values() if layout is ref else _einsum_prefix_values(operand, layout)
            packed_operands.append(values.permute(order))
        elif term.startswith("..."):
            dense_prefix_rank = operand.dim() - len(label)
            aligned = dense_prefixes[index]
            tail = tuple(operand.shape[dense_prefix_rank:])
            order = (*collapsed, *static_prefix, *range(logical_prefix_rank, logical_prefix_rank + len(tail)))
            dense_values = operand.reshape(*aligned, *tail).permute(order)
            if all(aligned[dim] == 1 for dim in collapsed):
                packed_operands.append(dense_values.flatten(0, len(collapsed) - 1))
                continue
            if coordinates is None:
                batch, local = layout._packed_batch_local_indices(device=operand.device, dtype=torch.long)
                coordinates = (
                    batch,
                    *layout._packed_varying_coords(batch, local, device=operand.device, dtype=torch.long),
                )
            indices = tuple(
                coordinate if aligned[dim] != 1 else torch.zeros_like(coordinate)
                for dim, coordinate in zip(collapsed, coordinates)
            )
            # Advanced indexing reads only true packed positions even when the provided
            # dense prefix is strided; flattening it first could copy all padded positions.
            packed_operands.append(dense_values[indices])
        else:
            packed_operands.append(operand)
    values = torch.einsum(equation, *packed_operands)
    ref = layout
    if (
        ragged_rank
        and ref.ragged_dims == tuple(range(ragged_rank))
        and ref.packed_dim_order == tuple(range(len(ref.packed_dim_order)))
    ):
        return ref.packed_with_static_tail(values)
    # Keep all logical prefix positions and ragged row order. Only fixed prefix extents
    # may broadcast; named output axes replace the old static tail.
    prefix_static_dims = tuple(dim for dim in range(prefix_rank) if dim not in ref.ragged_dims)
    prefix_sizes = values.shape[1 : 1 + len(prefix_static_dims)]
    tail = values.shape[1 + len(prefix_static_dims) :]
    replacements = dict(zip(prefix_static_dims, prefix_sizes))
    metadata, packed_sizes, element_shapes = ref._shape_meta_from_components(
        keep_dims=range(prefix_rank),
        suffix=tail,
        replace_dims=replacements,
    )
    permutation = (*ref.ragged_dims, *prefix_static_dims, *range(prefix_rank, prefix_rank + len(tail)))
    return _packed_with_shape(
        ref,
        values,
        metadata,
        ref._logical_shape_from_components(keep_dims=range(prefix_rank), suffix=tail, replace_dims=replacements),
        permutation=permutation,
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        preserve_ragged_offsets=True,
    )


def _einsum_packed_fastpath(equation: str, operands: tuple):
    r"""Handle static-tail contractions and existing batch-aware packed projections."""
    result = _einsum_static_tail(equation, operands)
    if result is not None:
        return result
    result = _einsum_retained_ragged(equation, operands)
    if result is not None:
        return result
    if equation == "bli,bli->bl":
        return _einsum_bli_bli_to_bl(*operands)
    if equation == "blqp,blyq->blyp":
        return _einsum_blqp_blyq_to_blyp(*operands)
    if equation in {"bls,hsk->bhlk", "bls,hsv->bhlv"}:
        return _einsum_bls_hso_to_bhlo(*operands)
    if equation == "bhk,bhlk->bhl":
        return _einsum_bhk_bhlk_to_bhl(*operands)
    if equation == "bhl,bhlv->bhv":
        return _einsum_bhl_bhlv_to_bhv(*operands)
    return None


def _einsum_retained_ragged(equation: str, operands: tuple):
    r"""Move retained leading named ragged axes into the common packed ellipsis."""
    from .nested_tensor import NestedTensor

    if equation.count("->") != 1:
        return None
    inputs, output = equation.split("->")
    terms = inputs.split(",")
    if len(terms) != len(operands) or not output.startswith("..."):
        return None
    ref_index = next((index for index, value in enumerate(operands) if isinstance(value, NestedTensor)), None)
    if ref_index is None or not terms[ref_index].startswith("..."):
        return None
    ref = operands[ref_index]
    names = terms[ref_index][3:]
    prefix_rank = int(ref._physical_shape.size(1)) - len(names)
    if prefix_rank < 0 or _get_batch_dim(ref) >= prefix_rank + 1:
        return None
    retained = "".join(name for axis, name in enumerate(names, start=prefix_rank) if axis in ref.ragged_dims)
    if (
        not retained
        or len(set(retained)) != len(retained)
        or not names.startswith(retained)
        or not output[3:].startswith(retained)
    ):
        return None
    rewritten, packed_operands = [], []
    for term, operand in zip(terms, operands):
        names = term[3:] if term.startswith("...") else term
        present = "".join(name for name in retained if name in names)
        if not names.startswith(present) or any(names.count(name) != 1 for name in present):
            return None
        if isinstance(operand, NestedTensor):
            if not term.startswith("...") or present != retained:
                return None
        elif isinstance(operand, Tensor):
            dense_prefix = operand.dim() - len(names)
            if dense_prefix < 0 or (not term.startswith("...") and dense_prefix):
                return None
            for axis, name in enumerate(retained, start=dense_prefix):
                if name not in present:
                    operand = operand.unsqueeze(axis)
        else:
            return None
        rewritten.append("..." + names[len(present) :])
        packed_operands.append(operand)
    return _einsum_static_tail(",".join(rewritten) + "->..." + output[3 + len(retained) :], tuple(packed_operands))


def _is_standard_rowwise_einsum_pair(lhs, rhs, *, rank: int) -> bool:
    r"""Whether two operands share one canonical leading-ragged packed row topology."""
    from .nested_tensor import NestedTensor

    if not isinstance(lhs, NestedTensor) or not isinstance(rhs, NestedTensor):
        return False
    if not lhs.batch_first or not rhs.batch_first:
        return False
    if lhs.ragged_dims != (0,) or rhs.ragged_dims != (0,):
        return False
    expected_order = tuple(range(rank))
    if lhs.packed_dim_order != expected_order or rhs.packed_dim_order != expected_order:
        return False
    if lhs.values().dim() != rank or rhs.values().dim() != rank:
        return False
    # Structure equality compares only the ragged hierarchy/offsets.  Static
    # tails deliberately differ for ``blqp,blyq->blyp`` and are checked by the
    # equation-specific handler below.
    return lhs._has_same_structure(rhs)


def _einsum_bli_bli_to_bl(lhs, rhs):
    r"""Packed fast path for the LigandMPNN rowwise inner product."""
    if not _is_standard_rowwise_einsum_pair(lhs, rhs, rank=2):
        return None
    if lhs.values().shape != rhs.values().shape:
        return None
    values = torch.einsum("xi,xi->x", lhs.values(), rhs.values())
    return lhs.packed_with_static_tail(values)


def _einsum_blqp_blyq_to_blyp(lhs, rhs):
    r"""Packed fast path for the LigandMPNN rowwise query contraction."""
    if not _is_standard_rowwise_einsum_pair(lhs, rhs, rank=3):
        return None
    if lhs.values().shape[0] != rhs.values().shape[0] or lhs.values().shape[1] != rhs.values().shape[2]:
        return None
    values = torch.einsum("xqp,xyq->xyp", lhs.values(), rhs.values())
    return lhs.packed_with_static_tail(values)


def _einsum_projection(source, values):
    r"""Restore leading output axes before the retained ragged row or column."""
    from .aten_functions import _packed_with_shape

    if source.ragged_dims == (0,) and values.dim() > 1:
        prefix, suffix = tuple(values.shape[1:-1]), (values.shape[-1],)
    else:
        prefix, suffix = tuple(values.shape[1:]), ()
    shape, packed_sizes, element_shapes = source._shape_meta_from_components(
        prefix=prefix, keep_dims=source.ragged_dims, suffix=suffix
    )
    return _packed_with_shape(
        source,
        values,
        shape,
        source._logical_shape_from_components(prefix=prefix, keep_dims=source.ragged_dims, suffix=suffix),
        permutation=(len(prefix), *range(len(prefix)), *range(len(prefix) + 1, values.dim())),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _einsum_bls_hso_to_bhlo(hidden_states, weight):
    r"""Packed fast path for ``bls,hso->bhlo`` projection-style equations."""
    from .nested_tensor import NestedTensor

    if not isinstance(hidden_states, NestedTensor) or not isinstance(weight, Tensor):
        return None
    if hidden_states._physical_shape.size(1) != 2 or weight.dim() != 3:
        return None
    if hidden_states._varying_dims != (0,):
        return None
    if hidden_states.values().shape[-1] != weight.shape[1]:
        return None

    new_values = torch.einsum("ls,hso->lho", hidden_states.values(), weight)
    return _einsum_projection(hidden_states, new_values)


def _einsum_bhk_bhlk_to_bhl(query_states, key_states):
    r"""Packed fast path for global-query scores over ragged sequence keys."""
    from .aten_functions import _contraction_operands, _packed_with_shape
    from .nested_tensor import NestedTensor

    if not isinstance(query_states, Tensor) or isinstance(query_states, NestedTensor):
        return None
    if not isinstance(key_states, NestedTensor):
        return None
    if query_states.dim() != 3 or key_states.values().dim() != 3 or key_states._physical_shape.size(1) != 3:
        return None
    if key_states._varying_dims != (1,):
        return None
    if query_states.shape[0] != _batch_size(key_states):
        return None
    keys = key_states._logical_static_order(key_states.values())
    if query_states.shape[1:] != keys.shape[1:]:
        return None

    batch_idx = key_states.packed_batch_indices(device=keys.device)
    if keys.shape[-1] == 1:
        # A singleton einsum contraction is a pointwise product, including
        # its native promotion and autocast behavior.
        new_values = query_states[..., 0].index_select(0, batch_idx) * keys[..., 0]
    else:
        queries, keys, dtype = _contraction_operands(query_states, keys)
        products = queries.index_select(0, batch_idx) * keys
        new_values = products.sum(dim=-1, dtype=products.dtype).to(dtype)
    new_shape, packed_sizes, element_shapes = key_states._shape_meta_from_components(keep_dims=(0, 1))
    return _packed_with_shape(
        key_states,
        new_values,
        new_shape,
        key_states._logical_shape_from_components(keep_dims=(0, 1)),
        permutation=(1, 0),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _einsum_bhl_bhlv_to_bhv(attention_probs, value_states):
    r"""Packed fast path for reducing ragged sequence values into per-batch global context."""
    from .aten_functions import _contraction_operands, _offsets_match_identity_if_fake, _packed_with_shape
    from .nested_tensor import NestedTensor

    if not isinstance(attention_probs, NestedTensor) or not isinstance(value_states, NestedTensor):
        return None
    batch_size = _batch_size(attention_probs)
    if batch_size != _batch_size(value_states):
        return None
    if not _offsets_match_identity_if_fake(attention_probs._offsets, value_states._offsets):
        return None
    if attention_probs.values().dim() != 2 or value_states.values().dim() != 3:
        return None
    if attention_probs._physical_shape.size(1) != 2 or value_states._physical_shape.size(1) != 3:
        return None
    if attention_probs._varying_dims != (1,) or value_states._varying_dims != (1,):
        return None
    values = value_states._logical_static_order(value_states.values())
    if attention_probs.values().shape[1] != values.shape[1]:
        return None
    if (
        attention_probs._packed_sizes is not None
        and value_states._packed_sizes is not None
        and attention_probs._packed_sizes != value_states._packed_sizes
    ):
        return None

    batch_idx = attention_probs.packed_batch_indices(device=attention_probs.values().device)
    weights = attention_probs.values()
    if attention_probs._max_physical_dims()[1] == 1:
        dtype = torch.result_type(weights, values)
    else:
        weights, values, dtype = _contraction_operands(weights, values)
    weighted_values = weights.unsqueeze(-1) * values
    heads = int(weighted_values.shape[1])
    value_dim = int(weighted_values.shape[2])
    context = weighted_values.new_zeros((batch_size, heads, value_dim))
    context = context.index_add(0, batch_idx, weighted_values).to(dtype)

    new_offsets = (
        torch.arange(
            batch_size + 1,
            dtype=attention_probs._offsets.dtype,
            device=attention_probs._offsets.device,
        )
        * heads
    )
    new_values = context.reshape(batch_size * heads, value_dim)
    new_shape = attention_probs._physical_shape.new_tensor((heads, value_dim)).reshape(1, 2)
    new_shape = new_shape.expand(batch_size, -1).clone()
    element_shapes = tuple((heads, value_dim) for _ in range(batch_size))
    packed_sizes = tuple(heads for _ in range(batch_size))
    return _packed_with_shape(
        attention_probs,
        new_values,
        new_shape,
        attention_probs._logical_shape_from_physical_dims((heads, value_dim)),
        offsets=new_offsets,
        permutation=(0, 1),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
    )


def _einsum_strip_batch(equation: str):
    if "->" not in equation or "..." in equation:
        return None
    lhs, rhs = equation.split("->")
    terms = lhs.split(",")
    if not rhs or any(len(term) == 0 for term in terms):
        return None
    batch = rhs[0]
    if rhs.count(batch) != 1:
        return None
    new_terms, batched = [], []
    for term in terms:
        if term[0] == batch:
            if term.count(batch) != 1:
                return None  # batch subscript repeated within a term — not a clean batch axis
            new_terms.append(term[1:])
            batched.append(True)
        elif batch in term:
            return None  # batch appears non-leading — ambiguous, bail
        else:
            new_terms.append(term)  # shared operand without the batch axis
            batched.append(False)
    if not any(batched):
        return None
    return ",".join(new_terms) + "->" + rhs[1:], tuple(batched)


if hasattr(torch, "ger"):

    @NestedTensorFuncRegistry.implement(torch.ger)
    def ger(input, vec2, *, out=None):
        r"""Alias for [torch.outer][] on older PyTorch builds. See also [torch.ger][]."""
        return torch.outer(input, vec2, out=out)


@NestedTensorFuncRegistry.implement(torch.inner)
def inner(input, other, *, out=None):
    r"""Compute inner products for NestedTensor operands, using packed matmul for vector cases."""
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.inner(..., out=...) is not supported for NestedTensor.")

    if isinstance(input, NestedTensor) and isinstance(other, Tensor) and other.dim() == 1:
        return torch.matmul(input, other)
    if isinstance(other, NestedTensor) and isinstance(input, Tensor) and input.dim() == 1:
        return torch.matmul(other, input)

    if isinstance(input, NestedTensor) and isinstance(other, NestedTensor):
        _validate_pairwise_batch_length(input, other, op_name="inner", lhs_name="input", rhs_name="other")
        if _is_compiling():
            _compile_unsupported("torch.inner", "only vector x NestedTensor matmul-style cases are compile-safe")
        return NestedTensor(
            (torch.inner(lhs, rhs) for lhs, rhs in zip(input._storage, other._storage)), **input._meta()
        )
    if isinstance(input, NestedTensor):
        if _is_compiling():
            _compile_unsupported("torch.inner", "only vector x NestedTensor matmul-style cases are compile-safe")
        return NestedTensor((torch.inner(lhs, other) for lhs in input._storage), **input._meta())
    if isinstance(other, NestedTensor):
        if _is_compiling():
            _compile_unsupported("torch.inner", "only vector x NestedTensor matmul-style cases are compile-safe")
        return NestedTensor((torch.inner(input, rhs) for rhs in other._storage), **other._meta())
    return torch.inner(input, other)


def _matrix_unary(input, operation, *args, **kwargs):
    r"""Keep dense matrix derivatives on values, before ATen flattens the batch."""
    from .aten_functions import _canonical_static_layout, _has_static_matrix_axes, _square_groups, _square_matrix_values

    if _has_static_matrix_axes(input):
        source = _canonical_static_layout(input)
        return source._packed_like_unchecked(operation(source.values(), *args, **kwargs))
    groups = _square_groups(input)
    if groups:
        values = _square_matrix_values(lambda x: operation(x, *args, **kwargs), groups, input.values())
        return input._packed_like_unchecked(values)
    return operation(input, *args, **kwargs)


@NestedTensorFuncRegistry.implement(torch.inverse)
def inverse(input):
    r"""Apply [torch.inverse][] to each element of a NestedTensor."""
    return _matrix_unary(input, torch.ops.aten.inverse.default)


def _packed_cross(input: NestedTensor, other: NestedTensor, dim: int) -> NestedTensor:
    r"""Apply a cross product on one static packed axis for matching layouts."""
    from .aten_functions import per_element_fallback

    dim = _normalize_dim(dim, input.dim())
    if not isinstance(other, type(input)) or not input._has_same_layout(other) or dim == _get_batch_dim(input):
        dim_adj = _translate_dim(input, dim)
        return per_element_fallback(
            torch.ops.aten.linalg_cross.default,
            (input, other),
            {"dim": dim_adj},
        )
    dim_adj = _translate_dim(input, dim)
    values_dim = _physical_to_values_dim(input, dim_adj)
    if values_dim is None:
        return per_element_fallback(
            torch.ops.aten.linalg_cross.default,
            (input, other),
            {"dim": dim_adj},
        )
    return input._packed_like_unchecked(torch.linalg.cross(input.values(), other.values(), dim=values_dim))


@NestedTensorFuncRegistry.implement(torch.cross, compile_safe=True)
def cross(input: NestedTensor, other: NestedTensor, dim: int | None = None, *, out=None) -> NestedTensor:
    r"""Apply :func:`torch.cross` directly to matching packed values."""
    if out is not None:
        raise NotImplementedError("NestedTensor torch.cross does not support out=")
    if dim is None:
        candidates = []
        for physical_dim in input._static_dims:
            values_dim = _physical_to_values_dim(input, physical_dim)
            if values_dim is not None and input.values().shape[values_dim] == 3:
                candidates.append(physical_dim)
        if not candidates:
            raise RuntimeError("no dimension of size 3 in input")
        dim = _logical_dim_for_element_dim(input, candidates[0])
    return _packed_cross(input, other, dim)


@NestedTensorFuncRegistry.implement(torch.linalg.cross, compile_safe=True)
def linalg_cross(input: NestedTensor, other: NestedTensor, *, dim: int = -1, out=None) -> NestedTensor:
    r"""Apply :func:`torch.linalg.cross` directly to matching packed values."""
    if out is not None:
        raise NotImplementedError("NestedTensor torch.linalg.cross does not support out=")
    return _packed_cross(input, other, dim)


@NestedTensorFuncRegistry.implement(torch.linalg.cholesky)
def linalg_cholesky(input, *, upper=False):
    r"""Apply [torch.linalg.cholesky][] to each element of a NestedTensor."""
    return _matrix_unary(input, torch.ops.aten.linalg_cholesky.default, upper=upper)


@NestedTensorFuncRegistry.implement(torch.linalg.det)
def linalg_det(input):
    r"""Apply [torch.linalg.det][] to each element of a NestedTensor."""
    output = _matrix_last2_to_scalar_public(input, torch.linalg.det)
    if output is not None:
        return output
    return torch.ops.aten.linalg_det.default(input)


@NestedTensorFuncRegistry.implement(torch.linalg.eigh)
def linalg_eigh(input, UPLO="L"):
    r"""
    Apply [torch.linalg.eigh][] to each element of a NestedTensor.

    Returns a tuple of two NestedTensors ``(eigenvalues, eigenvectors)``.
    """
    from .aten_functions import linalg_eigh as _aten_eigh

    return _aten_eigh(torch.ops.aten.linalg_eigh.default, (input,), {"UPLO": UPLO})


@NestedTensorFuncRegistry.implement(torch.linalg.inv)
def linalg_inv(input):
    r"""Apply [torch.linalg.inv][] to each element of a NestedTensor."""
    return _matrix_unary(input, torch.ops.aten.linalg_inv.default)


@NestedTensorFuncRegistry.implement(torch.linalg.norm)
def linalg_norm(input, ord=None, dim=None, keepdim=False, *, dtype=None):
    r"""
    Apply [torch.linalg.norm][] to each element of a NestedTensor.

    ``dim`` is translated to skip the batch dimension when specified.
    """
    flattened = input._physical_shape.size(1) > 1 and input.values().dim() == 1
    vector_ord = 2 if ord is None else ord
    # Zero-padding preserves vector-norm semantics for non-negative real ord values
    padding_safe = not isinstance(vector_ord, bool) and isinstance(vector_ord, (int, float)) and float(vector_ord) >= 0
    if not flattened and dim is None:
        if padding_safe and (ord is None or input._physical_shape.size(1) == 1):
            vector_norm_op = torch.ops.aten.linalg_vector_norm.default
            vector_norm_handler = NestedTensorAtenRegistry[vector_norm_op]
            return vector_norm_handler(
                vector_norm_op,
                (input, vector_ord, None, keepdim),
                {"dtype": dtype},
            )
    elif not flattened and isinstance(dim, int):
        dim_adj = _translate_non_batch_dim(input, dim, name="linalg.norm")
        if (dim_adj == 0 and padding_safe) or (
            dim_adj != 0 and isinstance(vector_ord, (int, float)) and not isinstance(vector_ord, bool)
        ):
            vector_norm_op = torch.ops.aten.linalg_vector_norm.default
            vector_norm_handler = NestedTensorAtenRegistry[vector_norm_op]
            return vector_norm_handler(
                vector_norm_op,
                (input, vector_ord, [dim], keepdim),
                {"dtype": dtype},
            )
    elif not flattened:
        dims = tuple(dim)
        if len(dims) == 1:
            dim_adj = _translate_non_batch_dim(input, dims[0], name="linalg.norm")
            if (dim_adj == 0 and padding_safe) or (
                dim_adj != 0 and isinstance(vector_ord, (int, float)) and not isinstance(vector_ord, bool)
            ):
                vector_norm_op = torch.ops.aten.linalg_vector_norm.default
                vector_norm_handler = NestedTensorAtenRegistry[vector_norm_op]
                return vector_norm_handler(
                    vector_norm_op,
                    (input, vector_ord, list(dims), keepdim),
                    {"dtype": dtype},
                )
        elif len(dims) == 2:
            dims_norm = tuple(_normalize_dim(d, input.dim()) for d in dims)
            batch_dim = _get_batch_dim(input)
            if batch_dim in dims_norm:
                raise ValueError("linalg.norm along the batch dimension is not supported for NestedTensor.")
            dims_adj = tuple(_translate_dim(input, d) for d in dims_norm)
            values_dims = tuple(_physical_to_values_dim(input, dim_adj) for dim_adj in dims_adj)
            if all(values_dim is not None for values_dim in values_dims):
                from .aten_functions import _reduce_non_ragged_packed_dims

                matrix_ord = "fro" if ord is None else ord
                out_values = torch.linalg.matrix_norm(
                    input.values(),
                    ord=matrix_ord,
                    dim=tuple(int(values_dim) for values_dim in values_dims if values_dim is not None),
                    keepdim=keepdim,
                    dtype=dtype,
                )
                return _reduce_non_ragged_packed_dims(input, out_values, dims_adj, keepdim)

    if _is_compiling():
        _compile_unsupported(
            "torch.linalg.norm",
            "only vector and matrix norm cases that stay on aten fast paths are compile-safe",
        )

    if dim is not None:
        if isinstance(dim, int):
            dim = _translate_non_batch_dim(input, dim, name="linalg.norm")
        else:
            dim = tuple(_translate_non_batch_dim(input, d, name="linalg.norm") for d in dim)
    return _map_storage_serial(input, lambda t: torch.linalg.norm(t, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype))


@NestedTensorFuncRegistry.implement(torch.linalg.vector_norm)
def linalg_vector_norm(
    input,
    ord=2,
    dim=None,
    keepdim=False,
    *,
    dtype=None,
    out=None,
):
    r"""Apply [torch.linalg.vector_norm][] while keeping autograd on packed values."""
    if out is not None:
        raise NotImplementedError("torch.linalg.vector_norm(..., out=...) is not supported for NestedTensor.")
    vector_norm_op = torch.ops.aten.linalg_vector_norm.default
    vector_norm_handler = NestedTensorAtenRegistry[vector_norm_op]
    return vector_norm_handler(
        vector_norm_op,
        (input, ord, dim, keepdim),
        {"dtype": dtype},
    )


@NestedTensorFuncRegistry.implement(torch.linalg.qr)
def linalg_qr(input, mode="reduced"):
    r"""
    Apply [torch.linalg.qr][] to each element of a NestedTensor.

    Returns a tuple of two NestedTensors ``(Q, R)``.
    """
    from .aten_functions import linalg_qr as _aten_qr

    return _aten_qr(torch.ops.aten.linalg_qr.default, (input,), {"mode": mode})


@NestedTensorFuncRegistry.implement(torch.linalg.solve)
def linalg_solve(input, B):
    r"""
    Apply [torch.linalg.solve][] to each element pair of two NestedTensors.

    ``input`` is the coefficient matrix A, ``B`` is the right-hand side.
    """
    from .aten_functions import _canonical_static_layout, _has_static_matrix_axes, _square_groups, _square_matrix_values
    from .aten_functions import linalg_solve as _aten_solve
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor) and isinstance(B, NestedTensor):
        _validate_pairwise_batch_length(input, B, op_name="linalg.solve", lhs_name="input", rhs_name="B")
        if _has_static_matrix_axes(input) and _has_static_matrix_axes(B):
            left, right = _canonical_static_layout(input), _canonical_static_layout(B)
            if left._has_same_structure(right):
                return _aten_solve(torch.ops.aten.linalg_solve.default, (left, right), {})
        groups = _square_groups(input, B)
        if groups:
            values = _square_matrix_values(torch.linalg.solve, groups, input.values(), B.values())
            return input._packed_like_unchecked(values)
        if not input.batch_first and not B.batch_first:
            result = torch.ops.aten.linalg_solve.default(input.transpose(0, 1), B.transpose(0, 1))
            return result.transpose(0, 1)
    return torch.ops.aten.linalg_solve.default(input, B)


@NestedTensorFuncRegistry.implement(torch.linalg.svd)
def linalg_svd(input, full_matrices=True):
    r"""
    Apply [torch.linalg.svd][] to each element of a NestedTensor.

    Returns a tuple of three NestedTensors ``(U, S, Vh)``.
    """
    from .aten_functions import linalg_svd as _aten_svd

    return _aten_svd(torch.ops.aten.linalg_svd.default, (input,), {"full_matrices": full_matrices})


@NestedTensorFuncRegistry.implement(torch.matmul)
def matmul(input, other, *, out=None):
    r"""
    Matrix product of two tensors.
    See also [torch.matmul][].

    Mixed rank-three matrix batches pair each dense batch entry with its
    NestedTensor sample. Ragged batch products have the autograd limitations
    documented in ``bmm``.

    Args:
        input: The first tensor to multiply.
        other: The second tensor to multiply.
        out: Not supported for NestedTensor.

    Returns:
        NestedTensor: The matrix product.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> other = torch.eye(2)
        >>> torch.allclose(torch.matmul(nt, other), torch.matmul(nt.tensor, other))
        True
    """
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.matmul(..., out=...) is not supported for NestedTensor.")

    if isinstance(input, NestedTensor) or isinstance(other, NestedTensor):
        from .aten_functions import _matmul_has_packed_path, _square_groups, _square_matrix_values
        from .aten_functions import matmul as _aten_matmul

        if isinstance(input, NestedTensor) and isinstance(other, NestedTensor):
            groups = _square_groups(input, other)
            if groups:
                values = _square_matrix_values(torch.bmm, groups, input.values(), other.values())
                return input._packed_like_unchecked(values)
        if _matmul_has_packed_path(input, other):
            return _aten_matmul(torch.ops.aten.matmul.default, (input, other), {})

    if _is_compiling() and (isinstance(input, NestedTensor) or isinstance(other, NestedTensor)):
        _compile_unsupported(
            "torch.matmul",
            "only matched-structure packed matmul and dense-tensor fast paths are compile-safe",
        )

    if isinstance(input, NestedTensor):
        reference = input
        if not isinstance(other, NestedTensor):
            aligned_other = input._maybe_exact_shape_nested_like(other)
            if aligned_other is None:
                return NestedTensor(
                    (torch.matmul(t, other) for t in input.unbind(_get_batch_dim(input))), **input._meta()
                )
            other = aligned_other
    elif isinstance(other, NestedTensor):
        reference = other
        aligned_input = other._maybe_exact_shape_nested_like(input)
        if aligned_input is None:
            return NestedTensor((torch.matmul(input, t) for t in other.unbind(_get_batch_dim(other))), **other._meta())
        input = aligned_input
    else:
        return torch.matmul(input, other)

    _validate_pairwise_batch_length(input, other, op_name="matmul", lhs_name="input", rhs_name="other")
    pairs = zip(input.unbind(_get_batch_dim(input)), other.unbind(_get_batch_dim(other)))
    return NestedTensor((torch.matmul(x, y) for x, y in pairs), **reference._meta())


@NestedTensorFuncRegistry.implement(torch.linalg.matrix_exp, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.matrix_exp)
def matrix_exp(input):
    r"""Apply [torch.matrix_exp][] via aten fastpaths when possible."""
    return _matrix_unary(input, torch.ops.aten.matrix_exp.default)


@NestedTensorFuncRegistry.implement(torch.linalg.matrix_power, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.matrix_power)
def matrix_power(input, n):
    r"""Apply [torch.matrix_power][] to each element of a NestedTensor."""
    if input.values().dim() > 2 or (input.dim() == 3 and len(input.ragged_dims) == 2):
        return _matrix_unary(input, torch.ops.aten.matrix_power.default, n)
    # Eager aten.matrix_power decomposes before our intended dispatch boundary, so
    # the explicit per-element wrapper is still the stable public path here.
    if _is_compiling():
        _compile_unsupported("torch.matrix_power", "only batched matrix fast paths are compile-safe")
    return _map_storage_serial(input, lambda t: torch.matrix_power(t, n))


@NestedTensorFuncRegistry.implement(torch.mm)
def mm(input, mat2, *, out=None):
    r"""
    Performs a matrix multiplication of the matrices `input` and `mat2`.
    See also [torch.mm][].

    Args:
        input: The first matrix.
        mat2: The second matrix.
        out: Not supported for NestedTensor.

    Returns:
        NestedTensor: The matrix multiplication result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        >>> nt = NestedTensor(a, b)
        >>> other = torch.eye(2)
        >>> out = torch.mm(nt, other)
        >>> ref = NestedTensor(torch.mm(a, other), torch.mm(b, other))
        >>> torch.allclose(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    for operand in (input, mat2):
        rank = operand._physical_shape.size(1) if isinstance(operand, NestedTensor) else operand.dim()
        if rank != 2:
            raise RuntimeError("mm expects 2-D matrix operands")

    if out is not None:
        raise NotImplementedError("torch.mm(..., out=...) is not supported for NestedTensor.")

    if isinstance(input, NestedTensor) or isinstance(mat2, NestedTensor):
        return torch.matmul(input, mat2)

    return torch.mm(input, mat2)


@NestedTensorFuncRegistry.implement(torch.mv)
def mv(input, vec, *, out=None):
    r"""Compute matrix-vector products for NestedTensor inputs."""
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.mv(..., out=...) is not supported for NestedTensor.")

    if isinstance(input, NestedTensor):
        if isinstance(vec, Tensor) and vec.dim() == 1:
            return torch.matmul(input, vec)
        if isinstance(vec, NestedTensor):
            _validate_pairwise_batch_length(input, vec, op_name="mv", lhs_name="input", rhs_name="vec")
            if _is_compiling():
                _compile_unsupported("torch.mv", "only NestedTensor-matrix by dense vector cases are compile-safe")
            return NestedTensor((torch.mv(mat, rhs) for mat, rhs in zip(input._storage, vec._storage)), **input._meta())
        if _is_compiling():
            _compile_unsupported("torch.mv", "only NestedTensor-matrix by dense vector cases are compile-safe")
        return NestedTensor((torch.mv(mat, vec) for mat in input._storage), **input._meta())
    if isinstance(input, Tensor) and isinstance(vec, NestedTensor):
        if _is_compiling():
            _compile_unsupported("torch.mv", "only NestedTensor-matrix by dense vector cases are compile-safe")
        return NestedTensor((torch.mv(input, rhs) for rhs in vec._storage), **vec._meta())
    return torch.mv(input, vec)


@NestedTensorFuncRegistry.implement(torch.outer)
def outer(input, vec2, *, out=None):
    r"""Computes the outer product of ``input`` and ``vec2``. See also [torch.outer][]."""
    from .aten_functions import _packed_with_shape, _packed_with_tail_from_values
    from .nested_tensor import NestedTensor

    if out is not None:
        raise NotImplementedError("torch.outer(..., out=...) is not supported for NestedTensor.")

    if isinstance(input, NestedTensor) and isinstance(vec2, NestedTensor):
        from .ops import _binary_joint_ragged_broadcast

        _validate_pairwise_batch_length(input, vec2, op_name="outer", lhs_name="input", rhs_name="vec2")
        if input._physical_shape.size(1) != 1 or vec2._physical_shape.size(1) != 1:
            raise RuntimeError("outer: Expected 1-D argument vectors")
        left_shape, left_sizes, left_elements = input._shape_meta_from_components(suffix=(1,))
        right_shape, right_sizes, right_elements = vec2._shape_meta_from_components(prefix=(1,), keep_dims=(0,))
        left = _packed_with_shape(
            input,
            input.values().unsqueeze(-1),
            left_shape,
            input._logical_shape_from_components(suffix=(1,)),
            permutation=(0, 1),
            packed_sizes=left_sizes,
            element_shapes=left_elements,
            preserve_ragged_offsets=True,
        )
        right = _packed_with_shape(
            vec2,
            vec2.values().unsqueeze(-1),
            right_shape,
            vec2._logical_shape_from_components(prefix=(1,), keep_dims=(0,)),
            permutation=(1, 0),
            packed_sizes=right_sizes,
            element_shapes=right_elements,
            preserve_ragged_offsets=True,
        )
        return _binary_joint_ragged_broadcast(left, right, torch.mul, (), {})

    if isinstance(input, NestedTensor):
        if isinstance(vec2, Tensor) and input.values().dim() == 1 and vec2.dim() == 1:
            return _packed_with_tail_from_values(input, torch.outer(input.values(), vec2))
        if _is_compiling():
            _compile_unsupported("torch.outer", "only packed vector outer-product cases are compile-safe")
        return NestedTensor((torch.outer(t, vec2) for t in input.unbind(_get_batch_dim(input))), **input._meta())
    if isinstance(vec2, NestedTensor):
        if isinstance(input, Tensor) and input.dim() == 1 and vec2.values().dim() == 1:
            values = torch.outer(vec2.values(), input)
            shape, packed_sizes, element_shapes = vec2._shape_meta_from_components(
                prefix=(int(input.shape[0]),),
                keep_dims=(0,),
            )
            return _packed_with_shape(
                vec2,
                values,
                shape,
                vec2._logical_shape_from_components(prefix=(int(input.shape[0]),), keep_dims=(0,)),
                permutation=(1, 0),
                preserve_ragged_offsets=True,
                packed_sizes=packed_sizes,
                element_shapes=element_shapes,
            )
        if _is_compiling():
            _compile_unsupported("torch.outer", "only packed vector outer-product cases are compile-safe")
        return NestedTensor((torch.outer(input, t) for t in vec2.unbind(_get_batch_dim(vec2))), **vec2._meta())

    return torch.outer(input, vec2)


@NestedTensorFuncRegistry.implement(torch.trace)
def trace(input):
    r"""
    Apply [torch.trace][] to each element of a NestedTensor.

    Returns a NestedTensor of scalar tensors (one per element).
    """
    return torch.ops.aten.trace.default(input)


@NestedTensorFuncRegistry.implement(torch.tril)
def tril(input, diagonal=0):
    r"""Apply [torch.tril][] via aten fastpaths when possible."""
    return torch.ops.aten.tril.default(input, diagonal)


@NestedTensorFuncRegistry.implement(torch.triu)
def triu(input, diagonal=0):
    r"""Apply [torch.triu][] via aten fastpaths when possible."""
    return torch.ops.aten.triu.default(input, diagonal)


if hasattr(torch, "vdot"):

    @NestedTensorFuncRegistry.implement(torch.vdot)
    def vdot(input, other, *, out=None):
        r"""Compute vector dot products with conjugation on the first argument."""
        from .nested_tensor import NestedTensor

        if out is not None:
            raise NotImplementedError("torch.vdot(..., out=...) is not supported for NestedTensor.")

        if isinstance(input, NestedTensor):
            if isinstance(other, NestedTensor):
                _validate_pairwise_batch_length(input, other, op_name="vdot", lhs_name="input", rhs_name="other")
                if (
                    input.values().dim() == 1
                    and other.values().dim() == 1
                    and input._has_same_structure(other)
                    and _has_uniform_packed_vector_lengths(input)
                ):
                    values = (torch.conj(input.values()) * other.values()).view(_batch_size(input), -1).sum(dim=1)
                    return input._from_scalar_result_values(values)
                if _is_compiling():
                    _compile_unsupported("torch.vdot", "only uniform packed NestedTensor vector pairs are compile-safe")
                return _from_per_element_scalar_results(
                    input,
                    (torch.vdot(lhs, rhs) for lhs, rhs in zip(input._storage, other._storage)),
                )
            if _is_compiling():
                _compile_unsupported("torch.vdot", "only uniform packed NestedTensor vector pairs are compile-safe")
            return _from_per_element_scalar_results(input, (torch.vdot(lhs, other) for lhs in input._storage))
        if isinstance(other, NestedTensor):
            if _is_compiling():
                _compile_unsupported("torch.vdot", "only uniform packed NestedTensor vector pairs are compile-safe")
            return _from_per_element_scalar_results(other, (torch.vdot(input, rhs) for rhs in other._storage))
        return torch.vdot(input, other)


# Normalization


@NestedTensorFuncRegistry.implement(torch.layer_norm)
def layer_norm(
    input: NestedTensor,
    normalized_shape,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
    cudnn_enable: bool = True,
):
    r"""
    Apply layer normalization. See also [torch.layer_norm][].

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
        >>> torch.allclose(torch.layer_norm(nt, (2,)), torch.layer_norm(nt.tensor, (2,)))
        True
    """
    return _run_layer_norm(
        input,
        normalized_shape,
        weight,
        bias,
        eps,
        op_name="torch.layer_norm",
        fallback=lambda t, normalized, w, b, e: torch.layer_norm(t, normalized, w, b, e, cudnn_enable),
    )


if hasattr(torch, "rms_norm"):

    @NestedTensorFuncRegistry.implement(torch.rms_norm)
    def rms_norm(input: NestedTensor, normalized_shape, weight: Tensor | None = None, eps: float | None = None):
        r"""
        Apply RMS normalization. See also [torch.rms_norm][].

        Examples:
            >>> import torch
            >>> from danling.tensors import NestedTensor
            >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
            >>> torch.allclose(torch.rms_norm(nt, (2,)), torch.rms_norm(nt.tensor, (2,)))
            True
        """
        return _run_rms_norm(
            input,
            normalized_shape,
            weight,
            eps,
            op_name="torch.rms_norm",
            fallback=lambda t, normalized, w, e: torch.rms_norm(t, normalized, w, e),
        )


# Reductions


# Table-driven reductions
TORCH_BOOLEAN_REDUCE_OPS = [torch.all, torch.any]

TORCH_SIMPLE_REDUCE_OPS = [
    (torch.prod, {}),
    (torch.sum, {"fill_value": 0}),
]


def _extrema_values_reduce(input: NestedTensor, dim, keepdim: bool, op, aten_op):
    r"""Share the global and logical-axis value extrema contracts."""
    from .nested_tensor import NestedTensor

    if dim is None:
        return _reduce_none(input, op, keepdim=keepdim)
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    if not dims:
        # An explicit empty sequence retains the per-element global contract.
        dims = [axis for axis in range(input.dim()) if axis != _get_batch_dim(input)] if input.dim() > 1 else []
        output = (
            NestedTensorAtenRegistry[aten_op](aten_op, (input, dims, False), {})
            if dims
            else aten_op(input.values().reshape(_batch_size(input), 1), [1], False)
        )
        if isinstance(output, NestedTensor):
            output = output.values()
        if keepdim:
            shape = [1] * input.dim()
            shape[_get_batch_dim(input)] = _batch_size(input)
            return output.reshape(shape)
        return output
    return NestedTensorAtenRegistry[aten_op](aten_op, (input, dims, keepdim), {})


@NestedTensorFuncRegistry.implement(torch.amax, compile_safe=True)
def amax(input: NestedTensor, dim: int | Sequence[int] | None = None, keepdim: bool = False):
    r"""
    Returns the maximum value of each slice of the `input` tensor in the given dimension(s) `dim`.
    See also [torch.amax][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: The maximum values.

    Global and per-element axis reductions support ``torch.compile(fullgraph=True)``
    on packed values, including joint static and ragged axes. Combining the batch
    axis with other reduction axes remains unsupported.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.amax(nt, dim=1), torch.amax(nt.tensor, dim=1))
        True
    """
    return _extrema_values_reduce(input, dim, keepdim, torch.amax, torch.ops.aten.amax.default)


@NestedTensorFuncRegistry.implement(torch.amin, compile_safe=True)
def amin(input: NestedTensor, dim: int | Sequence[int] | None = None, keepdim: bool = False):
    r"""
    Returns the minimum value of each slice of the `input` tensor in the given dimension(s) `dim`.
    See also [torch.amin][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: The minimum values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.amin(nt, dim=1), torch.amin(nt.tensor, dim=1))
        True
    """
    return _extrema_values_reduce(input, dim, keepdim, torch.amin, torch.ops.aten.amin.default)


@NestedTensorFuncRegistry.implement(torch.aminmax, compile_safe=True)
def aminmax(input: NestedTensor, *, dim: int | None = None, keepdim: bool = False):
    r"""
    Computes the minimum and maximum values of the `input` tensor.
    See also [torch.aminmax][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        tuple[Tensor, Tensor]: A tuple of (min values, max values).

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_min, out_max = torch.aminmax(nt, dim=1)
        >>> ref_min, ref_max = torch.aminmax(nt.tensor, dim=1)
        >>> torch.equal(out_min, ref_min) and torch.equal(out_max, ref_max)
        True
    """
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    aminmax_op = torch.ops.aten.aminmax.default
    output = NestedTensorAtenRegistry[aminmax_op](aminmax_op, (input,), {"dim": dim, "keepdim": keepdim})
    return torch.return_types.aminmax(output)


@NestedTensorFuncRegistry.implement(torch.count_nonzero, compile_safe=True)
def count_nonzero(input: NestedTensor, dim: int | Sequence[int] | None = None):
    r"""
    Counts the number of non-zero values in the tensor `input` along the given `dim`.
    See also [torch.count_nonzero][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, counts over all elements.

    Returns:
        Tensor | NestedTensor: The count of nonzero elements.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([0, 1]), torch.tensor([2, 0]))
        >>> torch.equal(torch.count_nonzero(nt), torch.count_nonzero(nt.tensor))
        True
    """
    if dim is None:
        return torch.count_nonzero(input.values())
    dims = [dim] if isinstance(dim, int) else [int(axis) for axis in dim]
    batch_dim = _get_batch_dim(input)
    for d in dims:
        if _normalize_dim(d, input.dim()) == batch_dim:
            raise ValueError("count_nonzero along the batch dimension is not supported for NestedTensor.")
    count_op = torch.ops.aten.count_nonzero.dim_IntList
    return NestedTensorAtenRegistry[count_op](count_op, (input, dims), {})


@NestedTensorFuncRegistry.implement(torch.dist)
def dist(input: NestedTensor, other: NestedTensor | Tensor, p=2):
    r"""
    Returns the p-norm of (`input` - `other`) The shapes of `input` and `other` must be
    [broadcastable][].
    See also [torch.dist][].

    Args:
        input: The first NestedTensor.
        other: The second tensor to compute distance against.
        p: The order of the norm.

    Returns:
        Tensor: The p-norm distance per batch element.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> a = torch.tensor([1.0, 2.0])
        >>> b = torch.tensor([3.0, 4.0])
        >>> nt = NestedTensor(a, b)
        >>> out = torch.dist(nt, nt)
        >>> ref = torch.stack([torch.dist(a, a), torch.dist(b, b)])
        >>> torch.allclose(out, ref)
        True
    """
    from .nested_tensor import NestedTensor

    if not isinstance(input, NestedTensor):
        input = other.nested_like(input)
    elif not isinstance(other, NestedTensor):
        other = input.nested_like(other)
    if _batch_size(input) != _batch_size(other):
        raise ValueError(
            "NestedTensor batch length mismatch between input and other: "
            f"input={_batch_size(input)}, other={_batch_size(other)}"
        )
    if _batch_size(input) == 0:
        return torch.empty((0,), device=input.device)
    return torch.stack([torch.dist(x, y, p=p) for x, y in zip(input._storage, other._storage)])


@NestedTensorFuncRegistry.implement(torch.logsumexp, compile_safe=True)
def logsumexp(input: NestedTensor, dim: int | Sequence[int], keepdim: bool = False):
    r"""
    Returns the log of summed exponentials of each row of the `input` tensor in the given dimension `dim`.
    The computation is numerically stabilized.
    See also [torch.logsumexp][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: The log-sum-exp result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.logsumexp(nt, dim=1), torch.logsumexp(nt.tensor, dim=1))
        True
    """
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    lse_op = torch.ops.aten.logsumexp.default
    if not dims:
        output = lse_op(input.values(), [], keepdim)
        return output.reshape((1,) * input.dim()) if keepdim else output
    return NestedTensorAtenRegistry[lse_op](lse_op, (input, dims, keepdim), {})


@NestedTensorFuncRegistry.implement(torch.max, compile_safe=True)
def max(input: NestedTensor, dim: int | None = None, keepdim: bool = False):
    r"""
    Returns the maximum value of all elements in the ``input`` tensor.
    See also [torch.max][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, returns the global maximum.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | namedtuple: The maximum value, or (values, indices) when dim is given.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.max(nt, dim=1)
        >>> ref = torch.max(nt.tensor, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    if dim is None:
        max_op = torch.ops.aten.max.default
        return NestedTensorAtenRegistry[max_op](max_op, (input,), {})
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    max_op = torch.ops.aten.max.dim
    values, indices = NestedTensorAtenRegistry[max_op](max_op, (input, dim, keepdim), {})
    return torch.return_types.max((values, indices))


@NestedTensorFuncRegistry.implement(torch.mean, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.Tensor.mean, compile_safe=True)
def mean(
    input,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
):
    r"""
    Note: If the `input` tensor is empty, ``torch.mean()`` returns ``nan``.
    See also [torch.mean][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.
        dtype: Desired data type of the result.

    Returns:
        Tensor | NestedTensor: The mean values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.mean(nt, dim=1), torch.mean(nt.tensor, dim=1))
        True
    """
    if dim is None or isinstance(dim, (list, tuple)) and not dim:
        return _reduce_none(input, torch.mean, dtype=dtype, keepdim=keepdim)
    mean_dim = NestedTensorAtenRegistry[torch.ops.aten.mean.dim]
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    return mean_dim(torch.ops.aten.mean.dim, (input, dims, keepdim), {"dtype": dtype})


@NestedTensorFuncRegistry.implement(torch.min, compile_safe=True)
def min(input: NestedTensor, dim: int | None = None, keepdim: bool = False):
    r"""
    Returns the minimum value of all elements in the `input` tensor.
    See also [torch.min][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, returns the global minimum.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | namedtuple: The minimum value, or (values, indices) when dim is given.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.min(nt, dim=1)
        >>> ref = torch.min(nt.tensor, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    if dim is None:
        min_op = torch.ops.aten.min.default
        return NestedTensorAtenRegistry[min_op](min_op, (input,), {})
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    min_op = torch.ops.aten.min.dim
    values, indices = NestedTensorAtenRegistry[min_op](min_op, (input, dim, keepdim), {})
    return torch.return_types.min((values, indices))


@NestedTensorFuncRegistry.implement(torch.nanmean, compile_safe=True)
def nanmean(
    input: NestedTensor,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
):
    r"""
    Computes the mean of all `non-NaN` elements along the specified dimensions.
    See also [torch.nanmean][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.
        dtype: Desired data type of the result.

    Returns:
        Tensor | NestedTensor: The NaN-ignoring mean.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.nanmean(nt, dim=1), torch.nanmean(nt.tensor, dim=1))
        True
    """
    if dim is None or isinstance(dim, (list, tuple)) and not dim:
        return _reduce_none(input, torch.nanmean, dtype=dtype, keepdim=keepdim)
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    op = torch.ops.aten.nanmean.default
    return NestedTensorAtenRegistry[op](op, (input, dims, keepdim), {"dtype": dtype})


@NestedTensorFuncRegistry.implement(torch.nansum, compile_safe=True)
def nansum(
    input: NestedTensor,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
):
    r"""
    Returns the sum of all elements, treating Not a Numbers (NaNs) as zero.
    See also [torch.nansum][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.
        dtype: Desired data type of the result.

    Returns:
        Tensor | NestedTensor: The NaN-ignoring sum.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.nansum(nt, dim=1), torch.nansum(nt.tensor, dim=1))
        True
    """
    if dim is None or isinstance(dim, (list, tuple)) and not dim:
        return _reduce_none(input, torch.nansum, dtype=dtype, keepdim=keepdim)
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    op = torch.ops.aten.nansum.default
    return NestedTensorAtenRegistry[op](op, (input, dims, keepdim), {"dtype": dtype})


@NestedTensorFuncRegistry.implement(torch.numel, compile_safe=True)
def numel(input: NestedTensor) -> int:
    r"""
    Returns the total number of elements in the `input` tensor.
    See also [torch.numel][].

    Args:
        input: The input NestedTensor.

    Returns:
        int: Total number of elements across all tensors in the storage.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1, 2]), torch.tensor([3, 4]))
        >>> torch.numel(nt) == torch.numel(nt.tensor)
        True
    """
    return input.numel()


@NestedTensorFuncRegistry.implement(torch.prod, compile_safe=True)
def prod(input: NestedTensor, dim: int | None = None, keepdim: bool = False, *, dtype=None):
    r"""Compute products on packed groups, retaining native zero and dtype behavior."""
    if dim is None:
        return _reduce_none(input, torch.prod, dtype=dtype, keepdim=keepdim)
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    op = torch.ops.aten.prod.dim_int
    return NestedTensorAtenRegistry[op](op, (input, dim, keepdim), {"dtype": dtype})


def _moment_reduction(op, input, dim, unbiased, keepdim, correction):
    # The two-argument overload takes a boolean unbiased flag, not an axis.
    if isinstance(dim, bool):
        unbiased, dim = dim, None
    if unbiased is not None:
        if correction is not None:
            raise TypeError("unbiased and correction cannot be specified together")
        correction = int(unbiased)
    if op in (torch.ops.aten.std.correction, torch.ops.aten.var.correction) and (
        dim is None or isinstance(dim, (list, tuple)) and not dim
    ):
        return _reduce_none(input, op, keepdim=keepdim, correction=correction)
    return NestedTensorAtenRegistry[op](op, (input, dim), {"correction": correction, "keepdim": keepdim})


@NestedTensorFuncRegistry.implement(torch.std, compile_safe=True)
def std(
    input: NestedTensor,
    dim: int | Sequence[int] | None = None,
    unbiased: bool | None = None,
    keepdim: bool = False,
    *,
    correction: int | float | None = None,
):
    r"""
    Calculates the standard deviation over the dimensions specified by `dim`.
    See also [torch.std][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        correction: Difference between the sample size and sample degrees of freedom.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: The standard deviation.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.std(nt, dim=1), torch.std(nt.tensor, dim=1))
        True
    """
    return _moment_reduction(torch.ops.aten.std.correction, input, dim, unbiased, keepdim, correction)


@NestedTensorFuncRegistry.implement(torch.sum)
@NestedTensorFuncRegistry.implement(torch.Tensor.sum)
def sum(input: NestedTensor, dim: int | Sequence[int] | None = None, keepdim: bool = False, *, dtype=None):
    r"""Compute sums via aten fastpaths for global and single-dim reductions."""
    if dim is None:
        return _reduce_none(input, torch.sum, dtype=dtype, keepdim=keepdim)
    # Call the aten handler at func level (like ``mean``), where ``input.values()`` still carry autograd;
    # delegating to ``torch.ops.aten.sum`` on the NestedTensor re-enters ``__torch_dispatch__``, where
    # autograd has detached ``concat``, so the result would drop grad (breaking a training loss's reduction).
    sum_dim = NestedTensorAtenRegistry[torch.ops.aten.sum.dim_IntList]
    if isinstance(dim, (list, tuple)):
        if len(dim) == 1:
            dim = dim[0]
        else:
            dims = tuple(_normalize_dim(d, input.dim()) for d in dim)
            # Preserve the previous masked path when reducing batch with other dims.
            if _get_batch_dim(input) in dims:
                return _reduce(input, torch.sum, dim, keepdim, dtype=dtype, fill_value=0)
            return sum_dim(torch.ops.aten.sum.dim_IntList, (input, list(dim), keepdim), {"dtype": dtype})
    return sum_dim(torch.ops.aten.sum.dim_IntList, (input, [dim], keepdim), {"dtype": dtype})


@NestedTensorFuncRegistry.implement(torch.var, compile_safe=True)
def var(
    input: NestedTensor,
    dim: int | Sequence[int] | None = None,
    unbiased: bool | None = None,
    keepdim: bool = False,
    *,
    correction: int | float | None = None,
):
    r"""
    Calculates the variance over the dimensions specified by `dim`. `dim` can be a single dimension, list of
    dimensions, or ``None`` to reduce over all dimensions.
    See also [torch.var][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        correction: Difference between the sample size and sample degrees of freedom.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: The variance.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.var(nt, dim=1), torch.var(nt.tensor, dim=1))
        True
    """
    return _moment_reduction(torch.ops.aten.var.correction, input, dim, unbiased, keepdim, correction)


@NestedTensorFuncRegistry.implement(torch.std_mean, compile_safe=True)
def std_mean(
    input: NestedTensor,
    dim: int | Sequence[int] | None = None,
    unbiased: bool | None = None,
    keepdim: bool = False,
    *,
    correction: int | float | None = None,
):
    r"""Compute standard deviation and mean jointly over the selected logical dimensions."""
    return _moment_reduction(torch.ops.aten.std_mean.correction, input, dim, unbiased, keepdim, correction)


@NestedTensorFuncRegistry.implement(torch.var_mean, compile_safe=True)
def var_mean(
    input: NestedTensor,
    dim: int | Sequence[int] | None = None,
    unbiased: bool | None = None,
    keepdim: bool = False,
    *,
    correction: int | float | None = None,
):
    r"""
    Calculates the variance and mean over the dimensions specified by `dim`.
    See also [torch.var_mean][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, reduces over all elements.
        correction: Difference between the sample size and sample degrees of freedom.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        tuple[Tensor | NestedTensor, Tensor | NestedTensor]: A tuple of (variance, mean).

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out = torch.var_mean(nt, dim=1)
        >>> ref = torch.var_mean(nt.tensor, dim=1)
        >>> torch.allclose(out[0], ref[0]) and torch.allclose(out[1], ref[1])
        True
    """
    return _moment_reduction(torch.ops.aten.var_mean.correction, input, dim, unbiased, keepdim, correction)


# Shape Manipulation


@NestedTensorFuncRegistry.implement(torch.flatten)
def flatten(input: NestedTensor, start_dim: int = 0, end_dim: int = -1):
    r"""
    Flattens `input` by reshaping it into a one-dimensional tensor. If `start_dim` or `end_dim` are
    passed, only dimensions starting with `start_dim` and ending with `end_dim` are flattened.
    See also [torch.flatten][].

    Args:
        input: The input NestedTensor.
        start_dim: First dimension to flatten.
        end_dim: Last dimension to flatten.

    Returns:
        Tensor | NestedTensor: The flattened result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out = torch.flatten(nt, start_dim=1)
        >>> ref = torch.flatten(nt.tensor, start_dim=1)
        >>> torch.equal(out, ref)
        True
    """
    ndims = input.dim()
    start = start_dim if start_dim >= 0 else start_dim + ndims
    end = end_dim if end_dim >= 0 else end_dim + ndims
    if start < 0 or end < 0 or start >= ndims or end >= ndims:
        raise IndexError(f"start_dim and end_dim must be in range [0, {ndims}), got ({start_dim}, {end_dim})")
    if start > end:
        raise ValueError(f"start_dim must be <= end_dim, got ({start_dim}, {end_dim})")

    from .aten_functions import _shape_view

    return _shape_view(input, "flatten", (start, end))


@NestedTensorFuncRegistry.implement(torch.flip)
def flip(input: NestedTensor, dims: Sequence[int]) -> NestedTensor:
    r"""
    Reverse the order of an n-D tensor along given axis in dims.
    See also [torch.flip][].

    Args:
        input: The input NestedTensor.
        dims: Dimensions to flip.

    Returns:
        NestedTensor: A new NestedTensor with flipped dimensions.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        ...     torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
        ... )
        >>> out = torch.flip(nt, dims=(1,))
        >>> ref = NestedTensor(
        ...     torch.flip(nt[0], dims=(0,)),
        ...     torch.flip(nt[1], dims=(0,)),
        ... )
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import flip as _aten_flip

    dims = [int(dim) if isinstance(dim, torch.SymInt) else dim for dim in dims]
    return _aten_flip(torch.ops.aten.flip.default, (input, dims), {})


@NestedTensorFuncRegistry.implement(torch.moveaxis)
def moveaxis(input: NestedTensor, source, destination):
    r"""
    Alias for [torch.movedim][].
    See also [torch.moveaxis][].

    Args:
        input: The input NestedTensor.
        source: Original positions of the dims to move.
        destination: Destination positions for each of the original dims.

    Returns:
        NestedTensor: A new NestedTensor with moved dimensions.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        ...     torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
        ... )
        >>> out = torch.moveaxis(nt, 1, 2)
        >>> ref = torch.moveaxis(nt.tensor, 1, 2)
        >>> torch.equal(out, ref)
        True
    """
    ndims = input.dim()
    src_axes = (source,) if isinstance(source, int) else tuple(source)
    dst_axes = (destination,) if isinstance(destination, int) else tuple(destination)
    if len(src_axes) != len(dst_axes):
        raise ValueError("moveaxis: `source` and `destination` must have the same number of dimensions")

    src_norm = [_normalize_dim(d, ndims) for d in src_axes]
    dst_norm = [_normalize_dim(d, ndims) for d in dst_axes]

    if len(set(src_norm)) != len(src_norm) or len(set(dst_norm)) != len(dst_norm):
        raise ValueError("moveaxis: duplicate dimensions are not allowed")

    order = [i for i in range(ndims) if i not in src_norm]
    for dest, src in sorted(zip(dst_norm, src_norm)):
        order.insert(dest, src)

    return input.permute(*order)


@NestedTensorFuncRegistry.implement(torch.permute)
def permute(input: NestedTensor, dims: Sequence[int]) -> NestedTensor:
    r"""
    Returns a view of the original tensor `input` with its dimensions permuted.
    See also [torch.permute][].

    Args:
        input: The input NestedTensor.
        dims: The desired ordering of dimensions.

    Returns:
        NestedTensor: A new NestedTensor with permuted dimensions.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]))  # noqa: E501
        >>> out = torch.permute(nt, (0, 2, 1))
        >>> ref = torch.permute(nt.tensor, (0, 2, 1))
        >>> torch.equal(out, ref)
        True
    """
    if len(dims) != input.dim():
        raise ValueError(f"Expected {input.dim()} dimensions, got {len(dims)}")

    dim_count = input.dim()
    normalized_dims = tuple(d if d >= 0 else d + dim_count for d in dims)
    batch_dim = _get_batch_dim(input)
    if set(normalized_dims) != set(range(dim_count)):
        raise ValueError(f"Invalid permutation dims {dims} for shape with {dim_count} dims")
    if normalized_dims.index(batch_dim) > 1:
        raise ValueError("NestedTensor's logical batch dimension must stay at position zero or one.")

    if _uses_packed_view_autograd(input):
        from .aten_functions import _permute_nested

        return _permute_nested(torch.ops.aten.permute.default, (input, list(normalized_dims)), {})
    with torch._C.DisableTorchFunctionSubclass():
        return torch.ops.aten.permute.default(input, list(normalized_dims))


def _offsets_from_packed_lengths(lengths: Tensor) -> Tensor:
    r"""Build zero-prefixed packed offsets without reading length values in Python."""
    return F.pad(lengths.cumsum(0), (1, 0))


def _repeat_packed_sample_segments(values: Tensor, sample_offsets: Tensor, repeats: int | Tensor) -> Tensor:
    r"""Repeat complete variable-length sample segments with one packed gather.

    ``repeats`` is either an int applied to every segment or a 1-D tensor of per-segment
    counts. The int form keeps the output size symbolic so the gather stays compile-safe.
    """
    if isinstance(repeats, int) and repeats == 0:
        return values[:0]
    sample_lengths = sample_offsets[1:] - sample_offsets[:-1]
    output_lengths = sample_lengths.repeat_interleave(repeats)
    output_offsets = _offsets_from_packed_lengths(output_lengths)
    source_starts = sample_offsets[:-1].repeat_interleave(repeats)
    adjustments = source_starts - output_offsets[:-1]
    output_size = values.shape[0] * repeats if isinstance(repeats, int) else int(output_offsets[-1])
    if output_size == 0:
        return values[:0]
    gather = torch.arange(output_size, dtype=torch.long, device=values.device)
    gather = gather + torch.repeat_interleave(
        adjustments.to(device=values.device),
        output_lengths.to(device=values.device),
        output_size=output_size,
    )
    return values.index_select(0, gather)


def _repeat_packed_ragged_offsets(
    source_offsets: tuple[Tensor, ...],
    repeats: int | Tensor,
) -> tuple[Tensor, ...]:
    r"""Repeat every sample subtree in a tensor-backed ragged hierarchy."""
    sample_parent_offsets = torch.arange(
        source_offsets[0].numel(),
        dtype=source_offsets[0].dtype,
        device=source_offsets[0].device,
    )
    output_offsets = []
    for level_offsets in source_offsets:
        level_sizes = level_offsets[1:] - level_offsets[:-1]
        output_sizes = _repeat_packed_sample_segments(level_sizes, sample_parent_offsets, repeats)
        output_offsets.append(_offsets_from_packed_lengths(output_sizes))
        sample_parent_offsets = level_offsets.index_select(0, sample_parent_offsets.to(torch.long))
    return tuple(output_offsets)


def _normalize_batch_repeats(input: NestedTensor, repeats) -> tuple[int | Tensor, int]:
    r"""
    Validate batch repeats and report the resulting batch size.

    ``repeats`` is either a non-negative int applied to every element, or a 1-D tensor of
    per-element counts, one per element of the batch. A 0-d tensor is treated as an int.
    """
    if isinstance(repeats, Tensor) and repeats.dim() > 0:
        if _is_compiling():
            # The output batch size is the sum of the counts, so it cannot be known symbolically.
            _compile_unsupported("torch.repeat_interleave", "per-element batch repeats are eager-only")
        # Casting a float or bool tensor to long would round counts away silently, so refuse the
        # dtype the way the dense operator does rather than repeating a truncated number of times.
        if repeats.dtype == torch.bool or repeats.is_floating_point() or repeats.is_complex():
            raise NotImplementedError(f"repeat_interleave is not implemented for repeats of dtype {repeats.dtype}")
        if repeats.numel() != _batch_size(input):
            raise RuntimeError(
                "repeat_interleave: repeats must have the same size as input along dim 0, "
                f"but got {repeats.numel()} and {_batch_size(input)}"
            )
        if bool((repeats < 0).any()):
            raise RuntimeError("Repeats must be non-negative")
        # The packed helpers index offsets and physical shapes that live on the tensor's device,
        # so a repeats vector supplied on another device must be moved before it is used.
        repeats = repeats.to(device=input.values().device, dtype=torch.long)
        return repeats, int(repeats.sum())
    if isinstance(repeats, Tensor):
        if repeats.dtype == torch.bool or repeats.is_floating_point() or repeats.is_complex():
            raise NotImplementedError(f"repeat_interleave is not implemented for repeats of dtype {repeats.dtype}")
        repeats = int(repeats)
    if not isinstance(repeats, int) or isinstance(repeats, bool):
        raise TypeError("NestedTensor batch repeat_interleave requires repeats to be an int or a 1-D tensor")
    if repeats < 0:
        raise RuntimeError("Repeats must be non-negative")
    return repeats, _batch_size(input) * repeats


def _repeat_interleave_packed_batch(
    input: NestedTensor,
    repeats: int | Tensor,
    *,
    output_size: int | None,
) -> NestedTensor:
    r"""Repeat the logical batch axis while keeping every element padding-free."""
    repeats, expected_output_size = _normalize_batch_repeats(input, repeats)
    if output_size is not None and output_size != expected_output_size:
        raise RuntimeError(
            f"repeat_interleave: Invalid output_size, expected {expected_output_size} but got {output_size}"
        )

    source_offsets = input._offsets
    output_values = _repeat_packed_sample_segments(input.values(), source_offsets, repeats)
    packed_lengths = source_offsets[1:] - source_offsets[:-1]
    output_offsets = _offsets_from_packed_lengths(packed_lengths.repeat_interleave(repeats))
    output_shape = input._physical_shape.repeat_interleave(repeats, dim=0)

    source_ragged_offsets = input._persistent_ragged_offsets()
    if source_ragged_offsets is None and input._ragged_rank == 1:
        source_ragged_offsets = (source_offsets,)
    elif source_ragged_offsets is None and input._ragged_rank > 1:
        if _is_compiling():
            _compile_unsupported(
                "torch.repeat_interleave",
                "compiled multi-ragged batch repeats require an explicit tensor-backed layout",
            )
        source_ragged_offsets = input._hierarchical_offsets

    output_ragged_offsets = None
    declared_ragged_dims = None
    if source_ragged_offsets:
        declared_ragged_dims = tuple(int(dim) for dim in input._ragged_dims)
        output_ragged_offsets = _repeat_packed_ragged_offsets(source_ragged_offsets, repeats)
        if len(output_ragged_offsets) == 1:
            output_ragged_offsets = (output_offsets,)
    elif _is_compiling():
        _compile_unsupported(
            "torch.repeat_interleave",
            "compiled batch repeats require at least one ragged dimension",
        )

    logical_shape = list(input._logical_shape)
    logical_shape[_get_batch_dim(input)] = expected_output_size
    result = type(input)._from_packed_raw(
        output_values,
        output_offsets,
        output_shape,
        permutation=input._permutation,
        ragged_dims=declared_ragged_dims,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        pin_memory=input._pin_memory,
        outer_size=torch.Size(logical_shape),
        ragged_offsets=output_ragged_offsets,
        validate=False,
        materialize_python_metadata=False,
    )
    return result._packed_like_unchecked(output_values, reuse_wrapper=True)


@NestedTensorFuncRegistry.implement(torch.repeat_interleave, compile_safe=True)
@NestedTensorFuncRegistry.implement(torch.Tensor.repeat_interleave, compile_safe=True)
def repeat_interleave(input, repeats, dim=None, *, output_size=None):
    r"""
    Apply [torch.repeat_interleave][] to each element of a NestedTensor.

    ``dim=None`` flattens each element before repeating. On the logical batch dimension a
    scalar integer duplicates every packed sample, while a 1-D tensor gives a per-element
    count, so ``repeats=torch.tensor([2, 1])`` keeps the first element twice and the second
    once. Other dimensions are translated to skip the batch dimension.
    """
    from .aten_functions import _packed_new_dim_size

    if dim is None:
        if _is_compiling():
            _compile_unsupported("torch.repeat_interleave", "dim=None flatten semantics are eager-only")
        return _map_storage_serial(
            input, lambda t: torch.repeat_interleave(t, repeats, dim=None, output_size=output_size)
        )
    dim_norm = _normalize_dim(dim, input.dim())
    if dim_norm == _get_batch_dim(input):
        return _repeat_interleave_packed_batch(input, repeats, output_size=output_size)
    dim_adj = _translate_non_batch_dim(input, dim, name="repeat_interleave")
    if dim_adj in input._static_dims and isinstance(repeats, int):
        new_values = torch.repeat_interleave(
            input.values(), repeats, dim=_physical_to_values_dim(input, dim_adj), output_size=output_size
        )
        base_dim_size = int(input._logical_shape[dim_norm])
        return _packed_new_dim_size(input, new_values, dim_adj, base_dim_size * repeats)
    if _is_compiling():
        _compile_unsupported(
            "torch.repeat_interleave",
            "only static non-batch dimensions with integer repeats are compile-safe",
        )
    return _map_storage_serial(
        input, lambda t: torch.repeat_interleave(t, repeats, dim=dim_adj, output_size=output_size)
    )


@NestedTensorFuncRegistry.implement(torch.reshape)
def reshape(input: NestedTensor, shape: Sequence[int]) -> NestedTensor:
    r"""
    Returns a tensor with the same data and number of elements as `input`, but with the specified shape. When
    possible, the returned tensor will be a view of `input`. Otherwise, it will be a copy. Contiguous inputs and
    inputs with compatible strides can be reshaped without copying, but you should not depend on the copying vs. viewing
    behavior.
    See also [torch.reshape][].

    Args:
        input: The input NestedTensor.
        shape: The new shape.

    Returns:
        NestedTensor: A new NestedTensor with the specified shape.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([5.0, 6.0, 7.0, 8.0]))
        >>> out = torch.reshape(nt, (2, 2, 2))
        >>> ref = torch.reshape(nt.tensor, (2, 2, 2))
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import _shape_view

    return _shape_view(input, "reshape", (tuple(shape),))


@NestedTensorFuncRegistry.implement(torch.ops.aten.reshape.default, compile_safe=True)
def _reshape_native(self, shape):
    r"""Dispatch the native reshape signature to the shared packed implementation."""
    return reshape(self, shape)


@NestedTensorFuncRegistry.implement(torch.Tensor.reshape, compile_safe=True)
def _reshape_method(input, *shape, **kwargs):
    if not shape and not kwargs:
        raise TypeError("reshape() missing shape")
    if kwargs:
        if shape or tuple(kwargs) != ("shape",):
            raise TypeError("reshape() received an invalid combination of arguments")
        return reshape(input, kwargs["shape"])
    target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)) else shape
    return reshape(input, target)


@NestedTensorFuncRegistry.implement(torch.ops.aten.view.default, compile_safe=True)
def _view_native(self, size):
    r"""Dispatch the native view signature to the shared packed implementation."""
    from .aten_functions import _shape_view

    return _shape_view(self, "view", (tuple(size),))


@NestedTensorFuncRegistry.implement(torch.Tensor.view, compile_safe=True, compile_guard=_dtype_view_compile_safe)
def _view_method(input, *shape, **kwargs):
    if not shape and not kwargs:
        raise TypeError("view() missing shape")
    if kwargs:
        if shape or len(kwargs) != 1 or not ("size" in kwargs or "dtype" in kwargs):
            raise TypeError("view() received an invalid combination of arguments")
        target = next(iter(kwargs.values()))
    else:
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size, torch.dtype)) else shape
    if isinstance(target, torch.dtype):
        return torch.ops.aten.view.dtype(input, target)
    return _view_native(input, target)


def _view_dtype(input: NestedTensor, dtype: torch.dtype) -> NestedTensor:
    r"""Reinterpret packed storage without treating the dtype as a shape."""
    from .aten_functions import _packed_with_shape, _shape_ragged_offsets

    values = input.values()
    itemsize = values.element_size()
    new_itemsize = torch.empty((), dtype=dtype).element_size()
    if itemsize == new_itemsize:
        return input._packed_like_unchecked_raw(values.view(dtype))
    last = input._physical_shape.shape[1] - 1
    if last < 0:
        raise RuntimeError("view dtype with a different element size requires a dimension")
    value_dim = _physical_to_values_dim(input, last)
    if value_dim is not None:
        moved = values.movedim(value_dim, -1)
        if not input._ragged_dims and _batch_size(input) == 1:
            output = moved.squeeze(0).view(dtype).unsqueeze(0).movedim(-1, value_dim)
        else:
            output = moved.view(dtype).movedim(-1, value_dim)
        shape, packed_sizes, element_shapes = input._shape_meta_from_components(
            replace_dims={last: output.shape[value_dim]}
        )
        return _packed_with_shape(
            input,
            output,
            shape,
            input._logical_shape_from_components(replace_dims={last: output.shape[value_dim]}),
            permutation=input._permutation,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            preserve_ragged_offsets=True,
        )
    strides = {
        dim: input._physical_shape.new_full((_batch_size(input),), values.stride(axis + 1))
        for axis, dim in enumerate(input._static_dims)
    }
    step = input._physical_shape.new_full((_batch_size(input),), values.stride(0))
    for dim in reversed(input._varying_dims):
        strides[dim] = step
        step = step * input._physical_shape[:, dim].clamp_min(1)
    if len(input._varying_dims) > 1:
        # Reshaping an empty packed segment uses contiguous strides in packed order.
        empty = input._physical_shape.prod(1) == 0
        step = input._physical_shape.new_ones((_batch_size(input),))
        for dim in reversed(input._permutation):
            strides[dim] = torch.where(empty, step, strides[dim])
            step = step * input._physical_shape[:, dim].clamp_min(1)
    torch._assert_async(torch.all(strides[last] == 1), "view dtype requires a last-dimension stride of one")
    if new_itemsize > itemsize:
        ratio = new_itemsize // itemsize
        torch._assert_async(
            torch.all(input._physical_shape[:, last].remainder(ratio) == 0),
            "view dtype requires every last dimension to be divisible by the element-size ratio",
        )
        for dim in range(last):
            torch._assert_async(
                torch.all(strides[dim].remainder(ratio) == 0),
                "view dtype requires non-last strides divisible by the element-size ratio",
            )
        shape = input._physical_shape.clone()
        shape[:, last] = shape[:, last].div(ratio, rounding_mode="floor")
        offsets = input._offsets.div(ratio, rounding_mode="floor")
        maximum = input._max_physical_dims()[last] // ratio
    else:
        ratio = itemsize // new_itemsize
        shape = input._physical_shape.clone()
        shape[:, last] = shape[:, last] * ratio
        offsets = input._offsets * ratio
        maximum = input._max_physical_dims()[last] * ratio
    if values.numel() == 0:
        flat = values.as_strided((0,), (1,))
    else:
        flat = values
        for _ in input._static_dims:
            flat = flat.select(1, 0)
    viewed = flat.view(dtype)
    static_strides = tuple(
        stride // ratio if new_itemsize > itemsize else stride * ratio for stride in values.stride()[1:]
    )
    rows = values.shape[0] // ratio if new_itemsize > itemsize else values.shape[0] * ratio
    output = viewed.as_strided((rows, *values.shape[1:]), (1, *static_strides))
    levels = input._persistent_ragged_offsets() or input._hierarchical_offsets
    changed_level = input._varying_dims.index(last)
    parent_sizes = tuple(
        (
            (level.numel() - 1)
            if axis <= changed_level
            else (level.numel() - 1) // ratio if new_itemsize > itemsize else (level.numel() - 1) * ratio
        )
        for axis, level in enumerate(levels)
    )
    return _packed_with_shape(
        input,
        output,
        shape,
        input._logical_shape_from_components(replace_dims={last: maximum}),
        offsets=offsets,
        permutation=input._permutation,
        force_explicit_ragged_dims=input._ragged_dims,
        ragged_offsets=_shape_ragged_offsets(shape, input._ragged_dims, parent_sizes),
    )


@NestedTensorFuncRegistry.implement(torch.Tensor.reshape_as, compile_safe=True)
def reshape_as(input, other):
    from .aten_functions import _is_packed_identity

    r"""Reshape each sample to its reference shape without padded extents."""
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor) and isinstance(other, NestedTensor):
        torch._check(
            _batch_size(input) == _batch_size(other),
            lambda: "reshape_as requires matching batch sizes",
        )
    if isinstance(input, NestedTensor) and not isinstance(other, NestedTensor):
        return reshape(input, other.shape)
    if isinstance(input, NestedTensor) and isinstance(other, NestedTensor) and _is_packed_identity(other):
        from .aten_functions import _native_shape_result

        lengths = input._physical_shape.prod(1)
        torch._assert_async(
            torch.all(lengths == other._physical_shape.prod(1)),
            "reshape_as requires the same number of elements in each sample",
        )
        flat = input.values().reshape(-1) if _is_packed_identity(input) else _packed_flatten_elements(input)[0]
        values = flat.reshape(other._packed_values.shape)
        result = other.packed_like(values)
        result.padding_value = input.padding_value
        result.mask_value = input.mask_value
        if torch._C._is_alias_of(input._packed_values, result._packed_values):
            return _native_shape_result(input, result)
        return result
    if isinstance(input, NestedTensor):
        flat, lengths = _packed_flatten_elements(input)
    else:
        batch_dim = _get_batch_dim(other)
        if input.dim() <= batch_dim or input.shape[batch_dim] != _batch_size(other):
            raise RuntimeError("reshape_as requires matching batch sizes")
        batched = input.movedim(batch_dim, 0)
        flat = batched.reshape(-1)
        lengths = other._physical_shape.new_full((_batch_size(other),), math.prod(batched.shape[1:]))

    if lengths.shape != other._physical_shape.shape[:1]:
        raise RuntimeError("reshape_as requires the same number of elements in each sample")
    torch._assert_async(
        torch.all(lengths == other._physical_shape.prod(1)),
        "reshape_as requires the same number of elements in each sample",
    )
    offsets = _offsets_from_packed_lengths(lengths).to(flat.device)
    batch = torch.repeat_interleave(
        torch.arange(_batch_size(other), device=flat.device), lengths.to(flat.device), output_size=flat.numel()
    )
    local = torch.arange(flat.numel(), device=flat.device) - offsets[batch]
    target = _packed_index_from_element_flat(other, batch, local)
    values = flat.new_empty(flat.shape).scatter(0, target, flat).reshape(other.values().shape)
    result = other.packed_like(values)
    if isinstance(input, NestedTensor):
        result.padding_value = input.padding_value
        result.mask_value = input.mask_value
    return result


@NestedTensorFuncRegistry.implement(torch.ops.aten.reshape_as.default, compile_safe=True)
def _reshape_as_native(self, other):
    r"""Accept the native operator's ``self`` keyword."""
    return reshape_as(self, other)


@NestedTensorFuncRegistry.implement(torch.Tensor.view_as, compile_safe=True)
def view_as(input, other):
    from .aten_functions import _is_packed_identity

    r"""View each sample with the reference shape while preserving storage aliases."""
    from .aten_functions import _packed_view_shapes, _shape_view
    from .nested_tensor import NestedTensor

    if isinstance(input, NestedTensor) and isinstance(other, NestedTensor):
        torch._check(
            _batch_size(input) == _batch_size(other),
            lambda: "view_as requires matching batch sizes",
        )
    if (
        isinstance(input, NestedTensor)
        and isinstance(other, NestedTensor)
        and _is_packed_identity(other)
        and _is_packed_identity(input)
    ):
        from .aten_functions import _native_shape_result, _uses_packed_view_autograd

        torch._assert_async(
            torch.all(input._physical_shape.prod(1) == other._physical_shape.prod(1)),
            "view_as requires the same number of elements in each sample",
        )
        values = input.values().view(other._packed_values.shape)
        result = other.packed_like(values)
        result.padding_value = input.padding_value
        result.mask_value = input.mask_value
        return result if _uses_packed_view_autograd(input) else _native_shape_result(input, result)
    if not isinstance(input, NestedTensor):
        batch_dim = _get_batch_dim(other)
        batch_size = _batch_size(other)
        if input.dim() <= batch_dim or input.shape[batch_dim] != batch_size:
            raise RuntimeError("view_as requires matching batch sizes")
        batched = input.movedim(batch_dim, 0)
        shape = tuple(batched.shape[1:])
        rows = shape[0] if shape else 1
        values = batched.view(batch_size * rows, *shape[1:])
        input = type(other)._from_packed_raw(
            values,
            other._offsets.new_tensor(range(batch_size + 1)) * rows,
            other._physical_shape.new_tensor(shape).reshape(1, -1).expand(batch_size, -1).clone(),
            permutation=tuple(range(len(shape))),
            ragged_dims=(0,) if shape else (),
            batch_first=other.batch_first,
            validate=False,
        )
        input = input._packed_like_unchecked(values, reuse_wrapper=True)
    if not isinstance(other, NestedTensor):
        return _shape_view(input, "view", (tuple(other.shape),))
    result = _packed_view_shapes(
        input,
        tuple(tuple(shape) for shape in other._original_shapes()),
        ragged_dims=other.ragged_dims,
        batch_first=other.batch_first,
        empty_shape=other._max_physical_dims(),
        logical_shape=other.shape,
    )
    from .aten_functions import _native_shape_result, _uses_packed_view_autograd

    return result if _uses_packed_view_autograd(input) else _native_shape_result(input, result)


@NestedTensorFuncRegistry.implement(torch.ops.aten.view_as.default, compile_safe=True)
def _view_as_native(self, other):
    r"""Accept the native operator's self keyword before its composite view lowering."""
    return view_as(self, other)


def _packed_reindex_ragged(source, *, shifts=None, flips=()):
    r"""Gather ragged coordinates within each sample, preserving its packed layout."""
    values = source.values()
    batch, local = source._packed_batch_local_indices(device=values.device)
    coordinates = source._packed_varying_coords(batch, local, device=values.device)
    sizes = source._physical_shape.to(values.device)[batch]
    rows = torch.zeros_like(local)
    for dim, coordinate in zip(source._ragged_dims, coordinates):
        extent = sizes[:, dim]
        if shifts is not None and dim in shifts:
            coordinate = (coordinate - shifts[dim]).remainder(extent)
        if dim in flips:
            coordinate = extent - 1 - coordinate
        rows = rows * extent + coordinate
    gather = rows + source.packed_offsets(device=values.device)[batch]
    return values.index_select(0, gather)


def _packed_roll(source, shifts, dims):
    r"""Roll logical axes using packed gathers and native static-axis rolls."""
    values = source.values()
    if not dims:
        if len(shifts) != 1:
            raise RuntimeError("shifts and dimensions must align. shifts: 1, dims: 0")
        flat = torch.arange(values.numel(), device=values.device)
        static_volume = math.prod(values.shape[1:])
        rows = flat.div(builtins.max(static_volume, 1), rounding_mode="floor")
        batch = source.packed_batch_indices(device=values.device)[rows]
        local_rows = rows - source.packed_offsets(device=values.device)[batch]
        ragged_coordinates = source._packed_varying_coords(batch, local_rows, device=values.device)
        coordinates = dict(zip(source._ragged_dims, ragged_coordinates))
        tail = flat.remainder(builtins.max(static_volume, 1))
        for dim, extent in reversed(tuple(zip(source._static_dims, values.shape[1:]))):
            coordinates[dim] = tail.remainder(builtins.max(extent, 1))
            tail = tail.div(builtins.max(extent, 1), rounding_mode="floor")
        sizes = source._physical_shape.to(values.device)[batch]
        element_flat = torch.zeros_like(flat)
        for dim in range(source._physical_shape.shape[1]):
            element_flat = element_flat * sizes[:, dim] + coordinates[dim]
        shifted = (element_flat - shifts[0]).remainder(sizes.prod(1))
        gather = _packed_index_from_element_flat(source, batch, shifted)
        return source._packed_like_unchecked(values.reshape(-1).index_select(0, gather).reshape(values.shape))
    if len(shifts) != len(dims):
        raise RuntimeError("shifts and dimensions must align")
    physical_dims = tuple(int(_translate_non_batch_dim(source, dim, name="roll")) for dim in dims)
    ragged_shifts = {}
    static_shifts, static_axes = [], []
    for dim, shift in zip(physical_dims, shifts):
        if dim in source._ragged_dims:
            ragged_shifts[dim] = ragged_shifts.get(dim, 0) + shift
        else:
            static_shifts.append(shift)
            static_axes.append(_physical_to_values_dim(source, dim))
    if ragged_shifts:
        values = _packed_reindex_ragged(source, shifts=ragged_shifts)
    if static_axes:
        values = torch.roll(values, static_shifts, static_axes)
    return source._packed_like_unchecked(values)


def _packed_rot90(source, k, dims):
    r"""Rotate a logical plane by flipping coordinates and relabeling its axes."""
    if len(dims) != 2:
        raise ValueError("rot90 dims must be a sequence of two dimensions.")
    physical_dims = tuple(int(_translate_non_batch_dim(source, dim, name="rot90")) for dim in dims)
    if physical_dims[0] == physical_dims[1]:
        raise RuntimeError("expected rotation dims to be different")
    rotations = k % 4
    flips = physical_dims if rotations == 2 else ((physical_dims[1],) if rotations == 1 else (physical_dims[0],))
    if rotations == 0:
        return source._packed_like_unchecked(source.values().clone())
    ragged_flips = tuple(dim for dim in flips if dim in source._ragged_dims)
    values = _packed_reindex_ragged(source, flips=ragged_flips) if ragged_flips else source.values()
    static_flips = tuple(_physical_to_values_dim(source, dim) for dim in flips if dim in source._static_dims)
    if static_flips:
        values = torch.flip(values, static_flips)
    output = source._packed_like_unchecked(values)
    if rotations % 2:
        from .aten_functions import _packed_metadata_permute

        permutation = list(range(source._physical_shape.shape[1]))
        first, second = physical_dims
        permutation[first], permutation[second] = permutation[second], permutation[first]
        output = _packed_metadata_permute(output, tuple(permutation))
    return output


@NestedTensorFuncRegistry.implement(torch.roll, compile_safe=True)
def roll(input: NestedTensor, shifts, dims=None):
    r"""
    Roll the tensor `input` along the given dimension(s). Elements that are shifted beyond the last position are
    re-introduced at the first position. If `dims` is `None`, the tensor will be flattened before rolling and then
    restored to the original shape.
    See also [torch.roll][].

    Args:
        input: The input NestedTensor.
        shifts: Number of places by which elements are shifted.
        dims: Dimensions along which to roll. If None, flattens before rolling.

    Returns:
        NestedTensor: A new NestedTensor with rolled elements.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        ...     torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
        ... )
        >>> out = torch.roll(nt, shifts=1, dims=1)
        >>> ref = NestedTensor(
        ...     torch.roll(nt[0], shifts=1, dims=0),
        ...     torch.roll(nt[1], shifts=1, dims=0),
        ... )
        >>> torch.equal(out, ref)
        True
    """
    if isinstance(shifts, (int, torch.SymInt)):
        shifts = [shifts]
    else:
        shifts = list(shifts)

    if dims is None:
        return _packed_roll(input, shifts, ())
    if isinstance(dims, (int, torch.SymInt)):
        dims = [dims]
    else:
        dims = list(dims)
    return _packed_roll(input, shifts, dims)


@NestedTensorFuncRegistry.implement(torch.rot90, compile_safe=True)
def rot90(input: NestedTensor, k: int = 1, dims: Sequence[int] = (0, 1)) -> NestedTensor:
    r"""
    Rotate an n-D tensor by 90 degrees in the plane specified by dims axis.
    See also [torch.rot90][].

    Args:
        input: The input NestedTensor.
        k: Number of times to rotate by 90 degrees.
        dims: Axes that define the plane of rotation (must be length 2).

    Returns:
        NestedTensor: A new NestedTensor rotated by 90*k degrees.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        ...     torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
        ... )
        >>> out = torch.rot90(nt, k=1, dims=(1, 2))
        >>> ref = torch.rot90(nt.tensor, k=1, dims=(1, 2))
        >>> torch.equal(out, ref)
        True
    """
    if len(dims) != 2:
        raise ValueError("rot90 dims must be a sequence of two dimensions.")
    return _packed_rot90(input, k, dims)


@NestedTensorFuncRegistry.implement(torch.squeeze, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
@NestedTensorFuncRegistry.implement(torch.Tensor.squeeze, compile_safe=True, compile_guard=_squeeze_dim_compile_safe)
def squeeze(input: NestedTensor, dim=None):
    r"""
    Returns a tensor with all specified dimensions of `input` of size `1` removed.
    See also [torch.squeeze][].

    Args:
        input: The input NestedTensor.
        dim: If given, only squeezes that specific dimension.

    Returns:
        NestedTensor: A new NestedTensor with size-1 dimensions removed.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0], [2.0]]), torch.tensor([[3.0], [4.0], [5.0]]))
        >>> out = torch.squeeze(nt, dim=2)
        >>> ref = torch.squeeze(nt.tensor, dim=2)
        >>> torch.equal(out, ref)
        True
    """
    from .aten_functions import public_squeeze_native

    return public_squeeze_native(input, dim)


@NestedTensorFuncRegistry.implement(torch.swapaxes, compile_safe=True)
def swapaxes(input: NestedTensor, axis0: int, axis1: int):
    r"""
    Alias for [torch.transpose][].
    See also [torch.swapaxes][].

    Args:
        input: The input NestedTensor.
        axis0: First axis to swap.
        axis1: Second axis to swap.

    Returns:
        NestedTensor: A new NestedTensor with swapped axes.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        ...     torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
        ... )
        >>> out = torch.swapaxes(nt, 1, 2)
        >>> ref = torch.swapaxes(nt.tensor, 1, 2)
        >>> torch.equal(out, ref)
        True
    """
    axis0 = _normalize_dim(axis0, input.dim())
    axis1 = _normalize_dim(axis1, input.dim())
    batch_dim = _get_batch_dim(input)
    if axis0 == batch_dim or axis1 == batch_dim:
        raise ValueError("Cannot swap the batch dimension for NestedTensor.")
    return transpose(input, axis0, axis1)


# swapdims is an alias for swapaxes and must preserve compile policy metadata.
NestedTensorFuncRegistry.register(
    torch.swapdims,
    NestedTensorFuncRegistry[torch.swapaxes],
    compile_safe=NestedTensorFuncRegistry.is_compile_safe(torch.swapaxes),
)


@NestedTensorFuncRegistry.implement(torch.Tensor.expand, compile_safe=True)
def expand(input: NestedTensor, *sizes) -> NestedTensor:
    r"""
    Expand singleton static element axes directly on packed storage.

    The batch and ragged axes retain the existing topology (use ``-1`` or their
    current logical extent). Static axes follow ordinary dense ``expand`` rules,
    so only singleton axes may grow. A batch-first input may add one leading
    static axis, retaining its sample axis at logical position one.
    """
    from .aten_functions import _packed_with_shape

    if len(sizes) == 1 and isinstance(sizes[0], (list, tuple, torch.Size)):
        sizes = tuple(sizes[0])
    if len(sizes) == input.dim() + 1 and input.batch_first:
        from .aten_functions import unsqueeze as _aten_unsqueeze

        if sizes[0] < 0:
            raise RuntimeError("a new leading expand dimension must have a non-negative size")
        expanded = _aten_unsqueeze(torch.ops.aten.unsqueeze.default, (input, 0), {})
        targets = list(sizes)
        for dim in expanded._ragged_dims:
            logical_dim = dim + (dim >= 1)
            if targets[logical_dim] == expanded.size(logical_dim):
                targets[logical_dim] = -1
        return expand(expanded, *targets)
    if len(sizes) != input.dim():
        raise NotImplementedError(
            f"NestedTensor.expand expects {input.dim()} sizes (matching ndim) but got {len(sizes)}; "
            "adding new leading dimensions is not supported."
        )
    batch_dim = _get_batch_dim(input)
    if sizes[batch_dim] != -1 and sizes[batch_dim] != _batch_size(input):
        raise RuntimeError(
            f"NestedTensor.expand cannot change the batch dimension (size {_batch_size(input)}) "
            f"to {sizes[batch_dim]}; pass -1 or {_batch_size(input)} for the batch dim."
        )
    elem_sizes = tuple(size for index, size in enumerate(sizes) if index != batch_dim)
    ragged_dims = set(input._varying_dims)
    for dim in ragged_dims:
        target = elem_sizes[dim]
        # Naming the current logical extent preserves every sample's true
        # length, matching the native expand handler's interpretation of -1.
        logical_dim = _logical_dim_for_element_dim(input, dim)
        if target != -1 and target != input.size(logical_dim):
            raise RuntimeError(
                "NestedTensor.expand cannot change a ragged dimension; "
                f"dim {dim} is ragged, got target {target}. Pass -1 or its current logical size."
            )

    packed_targets = [-1]
    for dim in input._static_dims:
        packed_targets.append(elem_sizes[dim])
    output_values = input.values().expand(*packed_targets)
    replacements = {
        int(dim): output_values.shape[1 + packed_axis] for packed_axis, dim in enumerate(input._static_dims)
    }

    # Explicit layouts already carry every row split needed by a graph-safe
    # rebuild. An inferred single-ragged layout can be promoted because its
    # sample offsets are the complete topology. Keep arbitrary inferred
    # multi-ragged eager layouts on their existing Python metadata contract.
    tensor_backed = input._ragged_dims_explicit or len(input._ragged_dims) == 1
    if tensor_backed:
        output_shape = input._physical_shape.clone()
        for dim, size in replacements.items():
            output_shape[:, dim] = size
        output_packed_sizes = None
        output_element_shapes = None
        explicit_ragged_dims = input._ragged_dims
    else:
        output_shape, output_packed_sizes, output_element_shapes = input._shape_meta_from_components(
            replace_dims=replacements
        )
        explicit_ragged_dims = None

    return _packed_with_shape(
        input,
        output_values,
        output_shape,
        input._logical_shape_from_components(replace_dims=replacements),
        permutation=input._permutation,
        packed_sizes=output_packed_sizes,
        element_shapes=output_element_shapes,
        preserve_ragged_offsets=True,
        force_explicit_ragged_dims=explicit_ragged_dims,
    )


def _uniform_expand_as_target(source: NestedTensor, shape: torch.Size) -> NestedTensor:
    r"""Describe a uniform dense target without reading or repacking its values."""
    import math

    batch_dim = _get_batch_dim(source)
    batch_size = _batch_size(source)
    if len(shape) != source.dim() or shape[batch_dim] != batch_size:
        raise RuntimeError("expand_as(): dense target must have matching logical rank and batch extent")
    element_shape = tuple(size for dim, size in enumerate(shape) if dim != batch_dim)
    count = math.prod(element_shape[dim] for dim in source._ragged_dims)
    physical_shape = source._physical_shape.new_tensor(element_shape).reshape(1, len(element_shape))
    physical_shape = physical_shape.expand(batch_size, -1).clone()
    offsets = torch.arange(batch_size + 1, dtype=source._offsets.dtype, device=source._offsets.device) * count
    levels = []
    parents = batch_size
    for dim in source._ragged_dims:
        width = element_shape[dim]
        levels.append(torch.arange(parents + 1, dtype=offsets.dtype, device=offsets.device) * width)
        parents *= width
    packed_shape = (batch_size * count, *(element_shape[dim] for dim in source._static_dims))
    placeholder = source.values().new_empty(()).expand(packed_shape)
    return type(source)._from_packed_raw(
        placeholder,
        offsets,
        physical_shape,
        permutation=source._permutation,
        ragged_dims=source._ragged_dims if source._ragged_dims_explicit else None,
        ragged_offsets=tuple(levels) if levels else None,
        outer_size=shape,
        batch_first=source.batch_first,
        padding_value=source.padding_value,
        mask_value=source.mask_value,
        pin_memory=False,
        packed_sizes=(count,) * batch_size,
        element_shapes=(element_shape,) * batch_size,
        validate=False,
        mark_dynamic=False,
    )


@NestedTensorFuncRegistry.implement(torch.Tensor.expand_as, compile_safe=True)
def expand_as(input, other):
    r"""Expand to each true target element shape, retaining its packed coordinates."""
    from .nested_tensor import NestedTensor
    from .ops import _dense_alignment, _dense_alignment_to_values, _expand_nested_as_values, _resolve_dense_for_values

    if not isinstance(other, Tensor):
        raise TypeError("expand_as(): argument 'other' must be a Tensor")
    if not isinstance(other, NestedTensor):
        if not isinstance(input, NestedTensor):
            return input.expand_as(other)
        target = _uniform_expand_as_target(input, other.shape)
    else:
        target = other
    if isinstance(input, NestedTensor):
        values = _expand_nested_as_values(target, input)
        configuration = input
    else:
        values = input if input.dim() == 0 else _resolve_dense_for_values(target, input)
        if values is None:
            # Empty target batches have no packed-value resolver, but logical
            # singleton/static-tail alignment still determines an empty view.
            reading = _dense_alignment(target, input)
            values = None if reading is None else _dense_alignment_to_values(target, input, reading)
        if values is None:
            raise RuntimeError("expand_as(): dense input cannot expand to the NestedTensor target shape")
        values = values.expand(target._packed_values.shape)
        configuration = target
    result = type(configuration)._from_packed_raw(
        values,
        target._offsets,
        target._physical_shape,
        permutation=target._permutation,
        ragged_dims=target._ragged_dims if target._ragged_dims_explicit else None,
        ragged_offsets=target._persistent_ragged_offsets(),
        outer_size=target.shape,
        batch_first=target.batch_first,
        padding_value=configuration.padding_value,
        mask_value=configuration.mask_value,
        pin_memory=configuration._pin_memory,
        packed_sizes=target._packed_sizes,
        element_shapes=target._element_shapes,
        validate=False,
        mark_dynamic=False,
    )
    if not _is_compiling() and target._same_row_splits(result):
        target._share_offset_caches(result)
    result = result._packed_like_unchecked(result._packed_values, reuse_wrapper=True)
    binding = vars(target).get("_compile_ragged_extents")
    if binding is not None:
        result._ragged_extents = binding
    return result


def _normalize_new_size(shape: tuple, kwargs: dict | None = None) -> tuple:
    r"""
    Normalize ``new_*`` size arguments.

    The dense methods accept the shape as varargs ints, as a single sequence, or by the
    ``size=`` keyword, so all three have to resolve to the same tuple here. ``kwargs`` is
    consumed in place when the shape arrived by keyword.
    """
    if not shape and kwargs is not None and "size" in kwargs:
        shape = (kwargs.pop("size"),)
    if len(shape) == 1 and isinstance(shape[0], (list, tuple, torch.Size)):
        return tuple(int(dim) for dim in shape[0])
    return tuple(int(dim) for dim in shape)


@NestedTensorFuncRegistry.implement(torch.Tensor.new_zeros, compile_safe=True)
def new_zeros(input: NestedTensor, *shape, **kwargs) -> Tensor:
    r"""
    Create a plain tensor of the given size with this NestedTensor's dtype and device.
    See also [torch.Tensor.new_zeros][].

    The ``new_*`` family takes a fully specified shape of plain ints, which can never express
    raggedness, so the result is an ordinary tensor and never a NestedTensor. Without this the
    default path returns a degenerate subclass instance -- ``nt.new_zeros(())`` came back as a
    NestedTensor of the batch length rather than a scalar, quietly turning scalar accumulators
    into ragged tensors that drop grad.
    """
    return input.values().new_zeros(_normalize_new_size(shape, kwargs), **kwargs)


@NestedTensorFuncRegistry.implement(torch.Tensor.new_ones, compile_safe=True)
def new_ones(input: NestedTensor, *shape, **kwargs) -> Tensor:
    r"""Plain-tensor counterpart of [torch.Tensor.new_ones][]. See [new_zeros][] for why."""
    return input.values().new_ones(_normalize_new_size(shape, kwargs), **kwargs)


@NestedTensorFuncRegistry.implement(torch.Tensor.new_empty, compile_safe=True)
def new_empty(input: NestedTensor, *shape, **kwargs) -> Tensor:
    r"""Plain-tensor counterpart of [torch.Tensor.new_empty][]. See [new_zeros][] for why."""
    return input.values().new_empty(_normalize_new_size(shape, kwargs), **kwargs)


@NestedTensorFuncRegistry.implement(torch.Tensor.new_full, compile_safe=True)
def new_full(input: NestedTensor, size=None, fill_value=None, **kwargs) -> Tensor:
    r"""Plain-tensor counterpart of [torch.Tensor.new_full][]. See [new_zeros][] for why."""
    if fill_value is None:
        fill_value = kwargs.pop("fill_value")
    resolved = _normalize_new_size(() if size is None else (size,), kwargs)
    return input.values().new_full(resolved, fill_value, **kwargs)


@NestedTensorFuncRegistry.implement(torch.Tensor.new_empty_strided, compile_safe=True)
def new_empty_strided(input: NestedTensor, size=None, stride=None, **kwargs) -> Tensor:
    r"""Plain-tensor counterpart of [torch.Tensor.new_empty_strided][]. See [new_zeros][] for why."""
    if stride is None:
        stride = kwargs.pop("stride")
    resolved = _normalize_new_size(() if size is None else (size,), kwargs)
    return input.values().new_empty_strided(resolved, tuple(int(s) for s in stride), **kwargs)


def _has_packed_cdist_layout(value) -> bool:
    r"""Return whether cdist can stay on canonical tensor-backed packed storage."""
    from .nested_tensor import NestedTensor

    return (
        isinstance(value, NestedTensor)
        and value._ragged_dims_explicit
        and value.ragged_dims == (0,)
        and value.packed_dim_order == (0, 1)
        and value.values().dim() == 2
    )


_CDIST_COMPUTE_MODES = (
    "use_mm_for_euclid_dist_if_necessary",
    "use_mm_for_euclid_dist",
    "donot_use_mm_for_euclid_dist",
)


def _validate_packed_cdist_operands(
    x1: NestedTensor,
    x2: NestedTensor,
    p: float,
    compute_mode: str,
) -> float:
    r"""Validate the static part of dense cdist's runtime contract."""
    if compute_mode not in _CDIST_COMPUTE_MODES:
        raise ValueError(f"{compute_mode} is not a valid value for compute_mode")
    p_value = float(p)
    if not p_value >= 0:
        raise RuntimeError("cdist only supports non-negative p values")
    if x1.values().device != x2.values().device:
        raise RuntimeError(
            "X1 and X2 must be on the same device, " f"but got {x1.values().device} and {x2.values().device}"
        )
    left_dtype = x1.values().dtype
    right_dtype = x2.values().dtype
    if not left_dtype.is_floating_point:
        raise RuntimeError(f"cdist only supports floating-point dtypes, X1 got: {left_dtype}")
    if not right_dtype.is_floating_point:
        raise RuntimeError(f"cdist only supports floating-point dtypes, X2 got: {right_dtype}")
    autocast_to_fp32 = (
        torch.is_autocast_enabled(x1.values().device.type)
        and left_dtype != torch.float64
        and right_dtype != torch.float64
    )
    if left_dtype != right_dtype and not autocast_to_fp32:
        raise RuntimeError("X1 and X2 must have the same dtype, " f"but got {left_dtype} and {right_dtype}")
    if x1.values().shape[-1] != x2.values().shape[-1]:
        raise RuntimeError(
            "X1 and X2 must have the same number of columns, "
            f"but got {x1.values().shape[-1]} and {x2.values().shape[-1]}"
        )
    return p_value


def _eager_segmented_cdist(
    left: Tensor,
    right: Tensor,
    row_lengths: Tensor,
    column_lengths: Tensor,
    p: float,
    compute_mode: str,
) -> Tensor:
    r"""Use native differentiable cdist calls without custom-op dispatch overhead."""
    rows = [int(length) for length in row_lengths.tolist()]
    columns = [int(length) for length in column_lengths.tolist()]
    parts = []
    left_start = right_start = 0
    for row_count, column_count in zip(rows, columns):
        parts.append(
            torch.cdist(
                left[left_start : left_start + row_count],
                right[right_start : right_start + column_count],
                p=p,
                compute_mode=compute_mode,
            ).reshape(-1)
        )
        left_start += row_count
        right_start += column_count
    return torch.cat(parts)


def _packed_cdist_nested(x1: NestedTensor, x2: NestedTensor, p: float, compute_mode: str) -> NestedTensor:
    r"""Compute canonical per-sample cdist without iteration, padding, or cross-sample pairs."""
    left_batch = _batch_size(x1)
    right_batch = _batch_size(x2)
    if left_batch != right_batch:
        raise ValueError(f"NestedTensor batch length mismatch in cdist: {left_batch} vs {right_batch}")
    p_value = _validate_packed_cdist_operands(x1, x2, p, compute_mode)

    from .aten_functions import _is_fake_tensor
    from .segmented import segmented_cdist

    row_lengths = x1.element_sizes()[:, 0]
    column_lengths = x2.element_sizes()[:, 0]
    left = x1.values()
    right = x2.values()
    # Cdist is an FP32 autocast op. Keep this policy dtype-generic so new
    # low-precision floating formats do not require an allowlist update.
    if torch.is_autocast_enabled(left.device.type) and left.dtype != torch.float64:
        left = left.float()
        right = right.float()
    if left_batch == 1:
        distances = torch.cdist(left, right, p=p_value, compute_mode=compute_mode).reshape(-1)
    elif not _is_compiling() and not _is_fake_tensor(left) and left_batch > 0:
        distances = _eager_segmented_cdist(
            left,
            right,
            row_lengths,
            column_lengths,
            p_value,
            compute_mode,
        )
    else:
        mode = _CDIST_COMPUTE_MODES.index(compute_mode)
        distances = segmented_cdist(left, right, row_lengths, column_lengths, p_value, mode)
    return x1.packed_with_rectangular_lengths(distances, row_lengths, column_lengths)


@NestedTensorFuncRegistry.implement(torch.cdist, compile_safe=True)
def cdist(x1, x2, p: float = 2.0, compute_mode: str = "use_mm_for_euclid_dist_if_necessary"):
    r"""
    Pairwise p-distances computed per element. See also [torch.cdist][].

    Each element ``x1_i [.., P_i, M]`` against ``x2_i [.., R_i, M]`` gives ``[.., P_i, R_i]``, so when
    both P and R are ragged the result is doubly ragged, as in an ``[N_token, N_token]`` distance map.
    Two explicit canonical ``(P_i, M)`` / ``(R_i, M)`` operands use native cdist directly for a single
    sample and one registered segmented operation for larger compiled batches, followed by rectangular packed
    reconstruction: no graph-unrolled sample loop, padding, dense repack, cross-sample matrix, or
    feature-expanded Cartesian gather is created, and one dynamic fullgraph serves different P/R distributions.
    Eager execution uses the same per-sample native calls without custom-op dispatch overhead; other eager layouts
    retain the per-element compatibility path.
    Runtime dtype support follows dense ``torch.cdist``;
    low-precision support therefore depends on device, shape, and ``compute_mode``, while autocast
    follows the dense operator's FP32 execution policy rather than adding an implicit eager promotion.
    ``NestedTensor.cdist`` is the traceable training entry point; ``torch.cdist`` remains the eager
    compatibility spelling because Dynamo treats the built-in function itself as an opaque graph leaf.
    """
    from .nested_tensor import NestedTensor

    x1_nested = isinstance(x1, NestedTensor)
    x2_nested = isinstance(x2, NestedTensor)
    reference = x1 if x1_nested else x2
    if x1_nested and x2_nested and _has_packed_cdist_layout(x1) and _has_packed_cdist_layout(x2):
        return _packed_cdist_nested(x1, x2, p, compute_mode)
    if _is_compiling():
        _compile_unsupported(
            "torch.cdist",
            "fullgraph requires two explicit canonical NestedTensor operands with (P_i, M) elements",
        )
    if x1_nested and x2_nested:
        if _batch_size(x1) != _batch_size(x2):
            raise ValueError(f"NestedTensor batch length mismatch in cdist: {_batch_size(x1)} vs {_batch_size(x2)}")
        parts = [torch.cdist(a, b, p, compute_mode) for a, b in zip(x1._unpack(), x2._unpack())]
    elif x1_nested:
        parts = [torch.cdist(a, x2, p, compute_mode) for a in x1._unpack()]
    else:
        parts = [torch.cdist(x1, b, p, compute_mode) for b in x2._unpack()]
    if not parts:
        return _empty_cdist_fallback(x1, x2, p, compute_mode, reference)
    meta = dict(reference._meta())
    meta["ragged_dims"] = _cdist_ragged_dims(x1, x2, parts)
    return NestedTensor(parts, **meta)


@NestedTensorFuncRegistry.implement(torch.cumprod, compile_safe=True)
def cumprod(input: NestedTensor, dim: int, *, dtype: torch.dtype | None = None):
    r"""Compute cumulative products, dispatching ragged dimensions without padding.

    ``NestedTensor.cumprod`` is the traceable training spelling; this built-in spelling keeps
    eager behavior and autograd aligned with it.
    """
    return input.cumprod(dim, dtype=dtype)


def _empty_cdist_element(value: NestedTensor) -> Tensor:
    r"""Build one graph-connected representative element for an empty logical batch."""
    batch_dim = _get_batch_dim(value)
    element_shape = list(value.shape)
    element_shape.pop(batch_dim)
    for dim in value.ragged_dims:
        element_shape[dim] = 0
    if 0 in element_shape:
        return value.values().reshape(element_shape)
    return value.values().new_zeros(element_shape) + value.values().sum()


def _empty_cdist_fallback(x1, x2, p: float, compute_mode: str, reference: NestedTensor) -> NestedTensor:
    r"""Project an eager outer-empty batch through one dense shape prototype."""
    from .nested_tensor import NestedTensor

    left = _empty_cdist_element(x1) if isinstance(x1, NestedTensor) else x1
    right = _empty_cdist_element(x2) if isinstance(x2, NestedTensor) else x2
    prototype = torch.cdist(left, right, p=p, compute_mode=compute_mode)
    meta = dict(reference._meta())
    meta["dtype"] = prototype.dtype
    meta["device"] = prototype.device
    meta["ragged_dims"] = _cdist_ragged_dims(x1, x2, (prototype,))
    return cast(NestedTensor, NestedTensor([prototype], **meta)[:0])


def _cdist_ragged_dims(x1, x2, parts) -> tuple[int, ...] | None:
    r"""
    Project a declared topology through ``cdist``.

    Each element ``(.., P_i, M)`` against ``(.., R_i, M)`` becomes ``(.., P_i, R_i)``: the rank
    is unchanged, ``P`` keeps its position, and ``R`` lands where ``M`` was. Dimensions before
    ``P`` are untouched. Returning ``None`` lets the topology be inferred, which is what an
    operand without a declared one already implies.
    """
    from .nested_tensor import NestedTensor

    nested_1 = isinstance(x1, NestedTensor)
    nested_2 = isinstance(x2, NestedTensor)
    declared_1 = tuple(x1._ragged_dims) if nested_1 and x1._ragged_dims_explicit else None
    declared_2 = tuple(x2._ragged_dims) if nested_2 and x2._ragged_dims_explicit else None
    if declared_1 is None and declared_2 is None:
        return None
    rank = parts[0].dim()
    rank_1 = int(x1.element_sizes().shape[1]) if nested_1 else x1.dim()
    rank_2 = int(x2.element_sizes().shape[1]) if nested_2 else x2.dim()
    ragged: set[int] = set()
    if declared_1 is not None:
        left_shift = rank - rank_1
        ragged.update(dim + left_shift for dim in declared_1 if dim < rank_1 - 2)
        if rank_1 - 2 in declared_1:
            ragged.add(rank - 2)
    if declared_2 is not None:
        right_shift = rank - rank_2
        ragged.update(dim + right_shift for dim in declared_2 if dim < rank_2 - 2)
        if rank_2 - 2 in declared_2:
            ragged.add(rank - 1)
    return tuple(sorted(ragged)) or None


@NestedTensorFuncRegistry.implement(torch.transpose)
def transpose(input: NestedTensor, dim0: int, dim1: int) -> NestedTensor:
    r"""
    Returns a tensor that is a transposed version of `input`.
    See also [torch.transpose][].

    Args:
        input: The input NestedTensor.
        dim0: First dimension to transpose.
        dim1: Second dimension to transpose.

    Returns:
        NestedTensor: A new NestedTensor with transposed dimensions.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(
        ...     torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        ...     torch.tensor([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
        ... )
        >>> out = torch.transpose(nt, 1, 2)
        >>> ref = torch.transpose(nt.tensor, 1, 2)
        >>> torch.equal(out, ref)
        True
    """
    ndims = input.dim()
    if dim0 < 0:
        dim0 += ndims
    if dim1 < 0:
        dim1 += ndims

    if dim0 < 0 or dim0 >= ndims or dim1 < 0 or dim1 >= ndims:
        raise IndexError(f"Dimension out of range for NestedTensor with {ndims} dims: ({dim0}, {dim1})")

    batch_dim = _get_batch_dim(input)
    if dim0 != dim1 and (dim0 == batch_dim or dim1 == batch_dim):
        other = dim1 if dim0 == batch_dim else dim0
        seq_dim = _logical_dim_for_element_dim(input, 0)
        if other != seq_dim:
            raise ValueError("Cannot transpose the batch dimension with a non-sequence dimension for NestedTensor.")
    if _uses_packed_view_autograd(input):
        from .aten_functions import _transpose_nested

        return _transpose_nested(torch.ops.aten.transpose.int, (input, dim0, dim1), {})
    with torch._C.DisableTorchFunctionSubclass():
        return torch.ops.aten.transpose.int(input, dim0, dim1)


@NestedTensorFuncRegistry.implement(torch.unflatten)
def unflatten(input: NestedTensor, dim: int, sizes):
    r"""
    Expands a dimension of the input tensor over multiple dimensions.
    See also [torch.unflatten][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to unflatten.
        sizes: New shape for the unflattened dimension.

    Returns:
        NestedTensor: A new NestedTensor with the dimension expanded.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        >>> out = torch.unflatten(nt, 1, (1, 2))
        >>> ref = torch.unflatten(nt.tensor, 1, (1, 2))
        >>> torch.equal(out, ref)
        True
    """
    dim = _normalize_dim(dim, input.dim())
    from .aten_functions import _shape_view

    return _shape_view(input, "unflatten", (dim, sizes))


@NestedTensorFuncRegistry.implement(torch.ops.aten.unflatten.int, compile_safe=True)
def _unflatten_native(self, dim, sizes):
    r"""Accept the native operator's ``self`` keyword."""
    return unflatten(self, dim, sizes)


@NestedTensorFuncRegistry.implement(torch.unsqueeze)
def unsqueeze(input: NestedTensor, dim: int):
    r"""
    Returns a new tensor with a dimension of size one inserted at the specified position.
    See also [torch.unsqueeze][].

    Args:
        input: The input NestedTensor.
        dim: Position at which to insert the singleton dimension.

    Returns:
        NestedTensor: A new NestedTensor with an added dimension.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
        >>> out = torch.unsqueeze(nt, dim=2)
        >>> ref = torch.unsqueeze(nt.tensor, dim=2)
        >>> torch.equal(out, ref)
        True
    """
    ndims = input.dim()
    if dim < 0:
        dim += ndims + 1
    if dim < 0 or dim > ndims:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-ndims - 1}, {ndims}], but got {dim})")

    batch_dim = _get_batch_dim(input)
    if dim <= batch_dim and not (dim == 0 and batch_dim == 0):
        raise ValueError("Cannot unsqueeze at or before the batch dimension for NestedTensor.")
    # Transformed packed values own their derivatives and hidden batch axes.
    if _uses_packed_view_autograd(input):
        from .aten_functions import _unsqueeze_nested

        return _unsqueeze_nested(torch.ops.aten.unsqueeze.default, (input, dim), {})
    with torch._C.DisableTorchFunctionSubclass():
        return torch.ops.aten.unsqueeze.default(input, dim)


# Softmax


@NestedTensorFuncRegistry.implement(torch.log_softmax)
def log_softmax(input: NestedTensor, dim: int, dtype: torch.dtype | None = None) -> NestedTensor:
    r"""
    Applies log-softmax over the specified dimension. See also [torch.log_softmax][].

    Args:
        input: The input NestedTensor.
        dim: Dimension along which log-softmax is computed.
        dtype: Desired data type of the result.

    Returns:
        NestedTensor: The log-softmax result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]]))
        >>> out = torch.log_softmax(nt, dim=-1)
        >>> ref = torch.log_softmax(nt.tensor, dim=-1)
        >>> torch.allclose(out, ref)
        True
    """
    from .aten_functions import _softmax_handler

    source = input if dtype is None else input._packed_like_unchecked(input.values().to(dtype=dtype))
    # Run the packed handler HERE (func level), where ``source.values()`` still carry autograd, rather than
    # delegating to the aten op on the NestedTensor -- that re-enters ``__torch_dispatch__``, where autograd
    # has already detached ``concat``, so the result would drop grad (breaking a training loss's log_softmax).
    return _softmax_handler(torch.ops.aten._log_softmax.default, (source, dim, False), {})


@NestedTensorFuncRegistry.implement(torch.softmax)
def softmax(input: NestedTensor, dim: int, dtype: torch.dtype | None = None) -> NestedTensor:
    r"""
    Applies a softmax function over the specified dimension. See also [torch.softmax][].

    Args:
        input: The input NestedTensor.
        dim: Dimension along which softmax is computed.
        dtype: Desired data type of the result.

    Returns:
        NestedTensor: The softmax result.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]]))
        >>> out = torch.softmax(nt, dim=-1)
        >>> ref = torch.softmax(nt.tensor, dim=-1)
        >>> torch.allclose(out, ref)
        True
    """
    from .aten_functions import _softmax_handler

    source = input if dtype is None else input._packed_like_unchecked(input.values().to(dtype=dtype))
    # See ``log_softmax``: run the packed handler at func level so autograd on ``concat`` is preserved
    # instead of being detached by a re-entry into ``__torch_dispatch__``.
    return _softmax_handler(torch.ops.aten._softmax.default, (source, dim, False), {})


# Sorting & Selection


@NestedTensorFuncRegistry.implement(torch.argmax, compile_safe=True)
def argmax(input: NestedTensor, dim: int | None = None, keepdim: bool = False):
    r"""
    Returns the indices of the maximum value of all elements in the `input` tensor.
    See also [torch.argmax][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, returns indices into the flattened tensor.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: Indices of the maximum values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.equal(torch.argmax(nt, dim=1), torch.argmax(nt.tensor, dim=1))
        True
    """
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    op = torch.ops.aten.argmax.default
    return NestedTensorAtenRegistry[op](op, (input, dim, keepdim), {})


@NestedTensorFuncRegistry.implement(torch.argmin, compile_safe=True)
def argmin(input: NestedTensor, dim: int | None = None, keepdim: bool = False):
    r"""
    Returns the indices of the minimum value(s) of the flattened tensor or along a dimension This is the second value
    returned by [torch.min][]. See its documentation for the exact semantics of this method.
    See also [torch.argmin][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, returns indices into the flattened tensor.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | NestedTensor: Indices of the minimum values.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.equal(torch.argmin(nt, dim=1), torch.argmin(nt.tensor, dim=1))
        True
    """
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    op = torch.ops.aten.argmin.default
    return NestedTensorAtenRegistry[op](op, (input, dim, keepdim), {})


@NestedTensorFuncRegistry.implement(torch.argsort)
def argsort(input: NestedTensor, dim: int = -1, descending: bool = False, stable: bool | None = None):
    r"""
    Returns the indices that sort a tensor along a given dimension in ascending order by value.
    See also [torch.argsort][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to sort along.
        descending: If True, sorts in descending order.
        stable: If True, preserves the relative order of equal elements.

    Returns:
        NestedTensor: Indices that would sort the tensor.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.equal(torch.argsort(nt, dim=1), torch.argsort(nt.tensor, dim=1))
        True
    """
    if stable is None:
        return torch.ops.aten.argsort.default(input, dim, descending)
    return torch.ops.aten.argsort.stable(input, stable=stable, dim=dim, descending=descending)


@NestedTensorFuncRegistry.implement(torch.kthvalue)
def kthvalue(input: NestedTensor, k: int, dim: int = -1, keepdim: bool = False):
    r"""
    Returns a namedtuple ``(values, indices)`` where ``values`` is the `k` th smallest element of each row of the
    `input` tensor in the given dimension `dim`. And ``indices`` is the index location of each element
    found.
    See also [torch.kthvalue][].

    Args:
        input: The input NestedTensor.
        k: The k-th smallest element to find.
        dim: Dimension to reduce along.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        namedtuple: A (values, indices) namedtuple.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.kthvalue(nt, k=1, dim=1)
        >>> ref = torch.kthvalue(nt.tensor, k=1, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    return torch.return_types.kthvalue(torch.ops.aten.kthvalue.default(input, k, dim, keepdim))


@NestedTensorFuncRegistry.implement(torch.median)
def median(input: NestedTensor, dim: int | None = None, keepdim: bool = False):
    r"""
    Returns the median of the values in `input`.
    See also [torch.median][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, computes the global median.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | namedtuple: The median value, or (values, indices) when dim is given.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.median(nt, dim=1)
        >>> ref = torch.median(nt.tensor, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    if dim is None:
        return torch.ops.aten.median.default(input)
    return torch.return_types.median(torch.ops.aten.median.dim(input, dim, keepdim))


@NestedTensorFuncRegistry.implement(torch.mode)
def mode(input: NestedTensor, dim: int = -1, keepdim: bool = False):
    r"""
    Returns a namedtuple ``(values, indices)`` where ``values`` is the mode value of each row of the `input`
    tensor in the given dimension `dim`, i.e. a value which appears most often in that row, and ``indices`` is the
    index location of each mode value found.
    See also [torch.mode][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce along.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        namedtuple: A (values, indices) namedtuple.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.mode(nt, dim=1)
        >>> ref = torch.mode(nt.tensor, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    return torch.return_types.mode(torch.ops.aten.mode.default(input, dim, keepdim))


@NestedTensorFuncRegistry.implement(torch.nanmedian)
def nanmedian(input: NestedTensor, dim: int | None = None, keepdim: bool = False):
    r"""
    Returns the median of the values in `input`, ignoring ``NaN`` values.
    See also [torch.nanmedian][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to reduce. If None, computes the global median.
        keepdim: Whether to retain the reduced dimension.

    Returns:
        Tensor | namedtuple: The median value, or (values, indices) when dim is given.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.nanmedian(nt, dim=1)
        >>> ref = torch.nanmedian(nt.tensor, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    if dim is None:
        return torch.ops.aten.nanmedian.default(input)
    return torch.return_types.nanmedian(torch.ops.aten.nanmedian.dim(input, dim, keepdim))


def _quantile(input: NestedTensor, op, q, dim, keepdim, interpolation):
    r"""Shared implementation for quantile and nanquantile."""

    def _apply_quantile(t: Tensor, *, reduce_dim: int, keepdim_: bool):
        return op(t, q, dim=reduce_dim, keepdim=keepdim_, interpolation=interpolation)

    if dim is None:
        flat = torch.cat([t.reshape(-1) for t in input._storage]) if input._storage else input.tensor.reshape(-1)
        output = _apply_quantile(flat, reduce_dim=0, keepdim_=False)
        if keepdim:
            output = output.reshape(tuple(output.shape) + (1,) * input.dim())
        return output

    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dim == batch_dim:
        ret = [_apply_quantile(t.reshape(-1), reduce_dim=0, keepdim_=False) for t in input._storage]
        output = torch.stack(ret)
        if keepdim:
            output = output.unsqueeze(batch_dim)
        return output

    dim_adj = _translate_dim(input, dim)
    ret = [_apply_quantile(t, reduce_dim=dim_adj, keepdim_=keepdim) for t in input._storage]
    return _stack_or_nest(ret, input)


@NestedTensorFuncRegistry.implement(torch.nanquantile)
def nanquantile(input: NestedTensor, q, dim: int | None = None, keepdim: bool = False, interpolation: str = "linear"):
    r"""
    This is a variant of [torch.quantile][] that "ignores" ``NaN`` values, computing the quantiles `q` as if
    ``NaN`` values in `input` did not exist. If all values in a reduced row are ``NaN`` then the quantiles for
    that reduction will be ``NaN``. See the documentation for [torch.quantile][].
    See also [torch.nanquantile][].

    Args:
        input: The input NestedTensor.
        q: Quantile value(s) in [0, 1].
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.
        interpolation: Interpolation method when quantile lies between two data points.

    Returns:
        Tensor | NestedTensor: The computed quantile(s).

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.nanquantile(nt, q=0.5, dim=1), torch.nanquantile(nt.tensor, q=0.5, dim=1))
        True
    """
    return _quantile(input, torch.nanquantile, q, dim, keepdim, interpolation)


@NestedTensorFuncRegistry.implement(torch.quantile)
def quantile(
    input: NestedTensor,
    q,
    dim: int | None = None,
    keepdim: bool = False,
    interpolation: str = "linear",
):
    r"""
    Computes the q-th quantiles of each row of the `input` tensor along the dimension `dim`.
    See also [torch.quantile][].

    Args:
        input: The input NestedTensor.
        q: Quantile value(s) in [0, 1].
        dim: Dimension to reduce. If None, reduces over all elements.
        keepdim: Whether to retain the reduced dimension.
        interpolation: Interpolation method when quantile lies between two data points.

    Returns:
        Tensor | NestedTensor: The computed quantile(s).

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> torch.allclose(torch.quantile(nt, q=0.5, dim=1), torch.quantile(nt.tensor, q=0.5, dim=1))
        True
    """
    return _quantile(input, torch.quantile, q, dim, keepdim, interpolation)


@NestedTensorFuncRegistry.implement(torch.searchsorted)
def searchsorted(sorted_sequence, values, *, out_int32=False, right=False, side=None, sorter=None):
    r"""Apply [torch.searchsorted][] using aten fastpaths when available."""
    from .nested_tensor import NestedTensor

    sorted_is_nt = isinstance(sorted_sequence, NestedTensor)
    values_is_nt = isinstance(values, NestedTensor)
    sorter_is_nt = isinstance(sorter, NestedTensor)

    if sorter_is_nt and not sorted_is_nt:
        raise TypeError("searchsorted: NestedTensor sorter requires sorted_sequence to be a NestedTensor.")

    if not isinstance(values, (NestedTensor, Tensor)):
        if sorted_is_nt:
            if sorter_is_nt:
                if _batch_size(sorter) != _batch_size(sorted_sequence):
                    raise ValueError(
                        "searchsorted: NestedTensor batch length mismatch between sorted_sequence and sorter: "
                        f"sorted_sequence={_batch_size(sorted_sequence)}, sorter={_batch_size(sorter)}"
                    )
                return NestedTensor(
                    (
                        torch.searchsorted(t, values, out_int32=out_int32, right=right, side=side, sorter=s)
                        for t, s in zip(sorted_sequence._storage, sorter._storage)
                    ),
                    **sorted_sequence._meta(),
                )
            return _map_storage_serial(
                sorted_sequence,
                lambda t: torch.searchsorted(t, values, out_int32=out_int32, right=right, side=side, sorter=sorter),
            )
        return torch.searchsorted(sorted_sequence, values, out_int32=out_int32, right=right, side=side, sorter=sorter)

    if sorted_is_nt and values_is_nt:
        _validate_pairwise_batch_length(
            sorted_sequence, values, op_name="searchsorted", lhs_name="sorted_sequence", rhs_name="values"
        )
        return torch.ops.aten.searchsorted.Tensor(
            sorted_sequence, values, out_int32=out_int32, right=right, side=side, sorter=sorter
        )

    if values_is_nt or sorted_is_nt:
        return torch.ops.aten.searchsorted.Tensor(
            sorted_sequence, values, out_int32=out_int32, right=right, side=side, sorter=sorter
        )

    return torch.searchsorted(sorted_sequence, values, out_int32=out_int32, right=right, side=side, sorter=sorter)


@NestedTensorFuncRegistry.implement(torch.sort)
def sort(input: NestedTensor, dim: int = -1, descending: bool = False, stable: bool | None = None):
    r"""
    Sorts the elements of the `input` tensor along a given dimension in ascending order by value.
    See also [torch.sort][].

    Args:
        input: The input NestedTensor.
        dim: Dimension to sort along.
        descending: If True, sorts in descending order.
        stable: If True, preserves the relative order of equal elements.

    Returns:
        namedtuple: A (values, indices) namedtuple.

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.sort(nt, dim=1)
        >>> ref = torch.sort(nt.tensor, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    if stable is None:
        values, indices = torch.ops.aten.sort.default(input, dim, descending)
    else:
        values, indices = torch.ops.aten.sort.stable(input, stable=stable, dim=dim, descending=descending)
    return torch.return_types.sort((values, indices))


@NestedTensorFuncRegistry.implement(torch.topk)
def topk(input: NestedTensor, k, dim: int | None = None, largest: bool = True, sorted: bool = True):
    r"""
    Returns the `k` largest elements of the given `input` tensor along a given dimension.
    See also [torch.topk][].

    Args:
        input: The input NestedTensor.
        k: Number of top elements to return.
        dim: Dimension to sort along. Defaults to the last dimension.
        largest: If True, returns the k largest; otherwise the k smallest.
        sorted: If True, the returned elements are sorted.

    Returns:
        tuple[NestedTensor, NestedTensor]: A tuple of (values, indices).

    Examples:
        >>> import torch
        >>> from danling.tensors import NestedTensor
        >>> nt = NestedTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
        >>> out_vals, out_idx = torch.topk(nt, k=1, dim=1)
        >>> ref = torch.topk(nt.tensor, k=1, dim=1)
        >>> torch.equal(out_vals, ref.values) and torch.equal(out_idx, ref.indices)
        True
    """
    dim = -1 if dim is None else dim
    topk_op = torch.ops.aten.topk.default
    values, indices = NestedTensorAtenRegistry[topk_op](
        topk_op,
        (input, k, dim, largest, sorted),
        {},
    )
    return torch.return_types.topk((values, indices))


# ---------------------------------------------------------------------------
# Handler functions for table-driven registrations
# ---------------------------------------------------------------------------


def _elementwise_unary_handler(input, *args, _fn=None, **kwargs):
    r"""Apply a unary op while preserving wrapper-owned compiled autograd edges."""

    if _needs_outer_autograd(input):
        with torch._C.DisableTorchFunctionSubclass():
            return _fn(input, *args, **kwargs)
    return input._packed_like_unchecked(_fn(input.values(), *args, **kwargs))


def _elementwise_binary_handler(input, other, *args, _fn=None, **kwargs):
    r"""Apply a binary elementwise op handling NT+NT, NT+scalar, and NT+dense conversions."""
    if _needs_outer_autograd(input, other):
        with torch._C.DisableTorchFunctionSubclass():
            result = _fn(input, other, *args, **kwargs)
        return _finalize_binary_result(input, other, result)
    return _binary_op_maybe_tensor(input, other, _fn, *args, **kwargs)


def _needs_outer_autograd(*operands) -> bool:
    r"""Whether a wrapper owns an autograd edge that its raw child does not."""
    from .nested_tensor import NestedTensor

    return (_is_compiling() or torch.is_grad_enabled()) and any(
        isinstance(operand, NestedTensor) and operand.requires_grad and not operand.values().requires_grad
        for operand in operands
    )


def _commutative_mul_handler(input, other, *args, **kwargs):
    r"""Handle multiplication while preserving scalar operand order.

    The aten redispatch lets Autograd attach the multiplication edge to the
    wrapper itself.  Calling the packed helper directly is numerically correct
    in eager mode, but leaves a wrapper-only AOT output disconnected from its
    packed values.
    """
    from .nested_tensor import NestedTensor

    if (
        not isinstance(input, NestedTensor)
        and isinstance(other, NestedTensor)
        and isinstance(input, Tensor)
        and input.dim() > 0
    ):
        input, other = other, input
    if _needs_outer_autograd(input, other):
        with torch._C.DisableTorchFunctionSubclass():
            result = torch.mul(input, other, *args, **kwargs)
        return _finalize_binary_result(input, other, result)
    return _binary_op_maybe_tensor(input, other, torch.mul, *args, **kwargs)


for _mul_entrypoint in (
    torch.mul,
    torch.Tensor.mul,
    torch.Tensor.__mul__,
    torch.Tensor.__rmul__,
):
    NestedTensorFuncRegistry.register(
        _mul_entrypoint,
        _commutative_mul_handler,
        compile_safe=True,
        compile_guard=_binary_op_compile_safe,
    )


def _make_public_aten_binary_handler(operation):
    r"""Bind the public overload before crossing its native autograd owner."""
    names = tuple(argument.name for argument in operation._schema.arguments)
    operand_names = names[:2]

    def handler(*args, **kwargs):
        supplied = builtins.min(len(args), 2)
        if (
            any(name in kwargs for name in operand_names[:supplied])
            or any(name not in kwargs for name in operand_names[supplied:])
            or any(name not in names for name in kwargs)
        ):
            # Schema binding remains the authority for malformed calls.
            with torch._C.DisableTorchFunctionSubclass():
                return operation(*args, **kwargs)
        remaining = dict(kwargs)
        operands = (*args[:2], *(remaining.pop(name) for name in operand_names[supplied:]))
        return _elementwise_binary_handler(*operands, *args[2:], _fn=operation, **remaining)

    return handler


for _aten_binary_entrypoint in ATEN_BINARY_ELEMENTWISE_OPS:
    NestedTensorFuncRegistry.register(
        _aten_binary_entrypoint,
        _make_public_aten_binary_handler(_aten_binary_entrypoint),
        compile_safe=True,
        compile_guard=_binary_op_compile_safe,
    )


def _make_public_packed_aten_handler(operation):
    r"""Normalize a public overload with Torch's schema before packed dispatch."""
    from torch.fx.operator_schemas import get_signature_for_torch_op

    (signature,) = get_signature_for_torch_op(operation)
    # FX exposes a Python-style ``input`` name for ATEN's ``self`` argument.
    # Public OpOverload calls must retain the actual schema's keyword names.
    signature = signature.replace(
        parameters=[
            parameter.replace(name=argument.name)
            for parameter, argument in zip(signature.parameters.values(), operation._schema.arguments)
        ]
    )

    @torch.compiler.allow_in_graph
    def handler(*args, **kwargs):
        try:
            torch._C._check_schema_allow_fake_script_object(operation._schema, *args, **kwargs)
            bound = signature.bind(*args, **kwargs)
        except (RuntimeError, TypeError):
            with torch._C.DisableTorchFunctionSubclass():
                return operation(*args, **kwargs)
        bound.apply_defaults()
        return NestedTensorAtenRegistry[operation](operation, bound.args, bound.kwargs)

    return handler


_PACKED_ATEN_POINTWISE_OPS = tuple(
    operation
    for packet in (torch.ops.aten.clamp, torch.ops.aten.clamp_min, torch.ops.aten.clamp_max)
    for operation in (packet.default, packet.Tensor)
) + (
    torch.ops.aten.masked_fill.Scalar,
    torch.ops.aten.masked_fill.Tensor,
    torch.ops.aten.hardtanh_backward.default,
    torch.ops.aten.elu_backward.default,
)
_PUBLIC_ATEN_POINTWISE_OPS = (*ATEN_BINARY_ELEMENTWISE_OPS, *_PACKED_ATEN_POINTWISE_OPS)
for _packed_operation in (
    *_PACKED_ATEN_POINTWISE_OPS,
    torch.ops.aten.std_mean.correction,
    torch.ops.aten.var_mean.correction,
):
    NestedTensorFuncRegistry.register(
        _packed_operation, _make_public_packed_aten_handler(_packed_operation), compile_safe=True
    )


def _make_public_aten_packet_handler(packet):
    r"""Use Torch's packet schema matching before crossing native autograd."""
    operations = tuple(getattr(packet, name) for name in packet.overloads())

    @torch.compiler.allow_in_graph
    def handler(*args, **kwargs):
        for operation in operations:
            try:
                torch._C._check_schema_allow_fake_script_object(operation._schema, *args, **kwargs)
            except RuntimeError:
                continue
            if operation in _PUBLIC_ATEN_POINTWISE_OPS and not operation._schema.is_mutable:
                return NestedTensorFuncRegistry[operation](*args, **kwargs)
            with torch._C.DisableTorchFunctionSubclass():
                return operation(*args, **kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            return packet(*args, **kwargs)

    return handler


for _packet in dict.fromkeys(operation.overloadpacket for operation in _PUBLIC_ATEN_POINTWISE_OPS):
    NestedTensorFuncRegistry.register(_packet, _make_public_aten_packet_handler(_packet), compile_safe=True)


def _make_simple_reduce_handler(extra_kwargs):
    r"""Factory for simple reduction handlers that delegate to _reduce."""

    def _handler(input, dim=None, keepdim=False, *, _fn=None, **kwargs):
        return _reduce(input, _fn, dim, keepdim, **kwargs, **extra_kwargs)

    return _handler


def _boolean_reduce_handler(input, dim=None, keepdim=False, *, _fn=None, **kwargs):
    r"""Route public boolean reductions through the packed aten dispatcher."""
    out = kwargs.pop("out", None)
    if out is not None:
        raise NotImplementedError(f"NestedTensor: {_fn.__name__} with out= is not supported")
    if kwargs:
        names = ", ".join(sorted(kwargs))
        raise TypeError(f"NestedTensor: {_fn.__name__} got unexpected keyword argument(s): {names}")
    if dim is None:
        return _reduce_none(input, _fn, keepdim=keepdim)
    if isinstance(dim, torch.SymInt):
        dim = int(dim)
    if not isinstance(dim, int) and len(dim) == 0:
        truth = input.values().ne(0)
        values = truth.to(input.values().dtype) if input.values().dtype == torch.uint8 else truth
        return input._packed_like_unchecked(values)
    dims = [dim] if isinstance(dim, int) else list(dim)
    normalized_dims = [_normalize_dim(item, input.dim()) for item in dims]
    if len(set(normalized_dims)) != len(normalized_dims):
        raise RuntimeError("dim appears multiple times in the list of dims")
    if len(normalized_dims) > 1 and _get_batch_dim(input) in normalized_dims:
        fill_value = _fn is not torch.any
        return _reduce(input, _fn, normalized_dims, keepdim, fill_value=fill_value)
    op = torch.ops.aten.any.dims if _fn is torch.any else torch.ops.aten.all.dims
    if len(normalized_dims) == 1:
        return op(input, normalized_dims, keepdim)
    result = input
    for item in sorted(normalized_dims, reverse=True):
        result = op(result, [item], keepdim)
    return result


def _inplace_binary_torch_handler(self, other, *args, _fn=None, **kwargs):
    r"""Align operands before native autograd owns the wrapper mutation."""
    from .nested_tensor import NestedTensor

    if isinstance(other, Tensor) and other.dim() > 0 and other is not self:
        if (
            isinstance(other, NestedTensor)
            and self._packed_values is other._packed_values
            and len(self._permutation) == len(other._permutation)
            and self._permutation != other._permutation
        ):
            moved = [left for left, right in zip(self._permutation, other._permutation) if left != right]
            torch._assert_async(
                torch.all(self._physical_shape[:, moved] <= 1),
                "unsupported operation: input and written tensor have overlapping memory",
            )
        other = other.expand_as(self)
    if not _is_compiling():
        from .nested_tensor import _transform_delegate

        result = _transform_delegate(_fn, (self, other, *args), kwargs)
        if result is not NotImplemented:
            return result
    from .nested_tensor import _native_view_inplace

    return _native_view_inplace(self, _fn, (other, *args), kwargs)


# ---------------------------------------------------------------------------
# Constant tables
# ---------------------------------------------------------------------------

# Python dunder wrappers → torch.func (e.g. __floordiv__ doesn't go through C++ method)
# NOTE: Do NOT register __rsub__, __rtruediv__, __rmod__, __rfloordiv__ here —
# their reversed semantics require their dedicated registrations.
TORCH_DUNDER_WRAPPER_TO_FUNC = {
    torch.Tensor.__floordiv__: torch.floor_divide,
}

# In-place Tensor.method_ variants that need operand conversion before aten dispatch
TORCH_INPLACE_METHOD_MAP = {
    torch.Tensor.add_: torch.Tensor.add_,
    torch.Tensor.sub_: torch.Tensor.sub_,
    torch.Tensor.mul_: torch.Tensor.mul_,
    torch.Tensor.div_: torch.Tensor.div_,
    torch.Tensor.remainder_: torch.Tensor.remainder_,
    torch.Tensor.floor_divide_: torch.Tensor.floor_divide_,
    torch.Tensor.pow_: torch.Tensor.pow_,
    torch.Tensor.fmod_: torch.Tensor.fmod_,
    torch.Tensor.__iadd__: torch.Tensor.__iadd__,
    torch.Tensor.__isub__: torch.Tensor.__isub__,
    torch.Tensor.__imul__: torch.Tensor.__imul__,
    torch.Tensor.__itruediv__: torch.Tensor.__itruediv__,
    torch.Tensor.__ifloordiv__: torch.Tensor.__ifloordiv__,
    torch.Tensor.__imod__: torch.Tensor.__imod__,
    torch.Tensor.__ipow__: torch.Tensor.__ipow__,
}


# ---------------------------------------------------------------------------
# Bulk registration — all table-driven op → handler mappings.
# @NestedTensorFuncRegistry.implement(...) decorators above handle 1:1 ops.
# ---------------------------------------------------------------------------

_TENSOR_UNARY_ELEMENTWISE_METHODS = tuple(
    dict.fromkeys(
        method for op in TORCH_UNARY_ELEMENTWISE_OPS if (method := getattr(torch.Tensor, op.__name__, None)) is not None
    )
)

_TORCH_HANDLER_TABLE: list[tuple] = [
    # _elementwise_binary_handler — bypasses aten decomposition for direct packed operation
    *((op, _elementwise_binary_handler) for op in TORCH_BINARY_ELEMENTWISE_OPS if op not in NestedTensorFuncRegistry),
    # _elementwise_unary_handler — bypasses aten decomposition for direct packed operation
    *((op, _elementwise_unary_handler) for op in TORCH_UNARY_ELEMENTWISE_OPS if op not in NestedTensorFuncRegistry),
    *(
        (op, _elementwise_unary_handler)
        for op in _TENSOR_UNARY_ELEMENTWISE_METHODS
        if op not in NestedTensorFuncRegistry
    ),
    # _inplace_binary_torch_handler — converts operands before aten in-place dispatch
    *((op, _inplace_binary_torch_handler) for op, _ in TORCH_INPLACE_METHOD_MAP.items()),
    *(
        (op, _inplace_binary_torch_handler)
        for op in ATEN_INPLACE_BINARY_OPS
        if str(op._schema.arguments[1].type) == "Tensor"
    ),
    # _make_simple_reduce_handler — simple reductions delegating to _reduce
    *((op, _boolean_reduce_handler) for op in TORCH_BOOLEAN_REDUCE_OPS if op not in NestedTensorFuncRegistry),
    *(
        (op, _make_simple_reduce_handler(extra))
        for op, extra in TORCH_SIMPLE_REDUCE_OPS
        if op not in NestedTensorFuncRegistry
    ),
]

TORCH_TIER1_COMPILE_SAFE_OPS: tuple = (
    torch.addmm,
    torch.addr,
    torch.baddbmm,
    torch.bmm,
    torch.det,
    torch.diagonal,
    torch.dot,
    torch.einsum,
    torch.inner,
    torch.inverse,
    torch.linalg.cholesky,
    torch.linalg.det,
    torch.linalg.eigh,
    torch.linalg.inv,
    torch.linalg.norm,
    torch.linalg.vector_norm,
    torch.linalg.qr,
    torch.linalg.solve,
    torch.linalg.svd,
    torch.matmul,
    torch.matrix_exp,
    torch.matrix_power,
    torch.mm,
    torch.mv,
    torch.outer,
    torch.layer_norm,
    torch.log_softmax,
    torch.softmax,
    torch.argsort,
    torch.sort,
    torch.topk,
    # Packed layout/reduction/indexing paths exercised by the compile tests; the
    # method registrations are listed explicitly because the gate keys on the
    # dispatched function object.
    torch.unsqueeze,
    torch.Tensor.unsqueeze,
    torch.squeeze,
    torch.Tensor.squeeze,
    torch.transpose,
    torch.Tensor.transpose,
    torch.permute,
    torch.Tensor.permute,
    # torch.movedim is registered below as an alias of torch.moveaxis and inherits its flag.
    torch.moveaxis,
    torch.flatten,
    torch.Tensor.flatten,
    torch.unflatten,
    torch.Tensor.unflatten,
    torch.reshape,
    torch.Tensor.reshape,
    torch.flip,
    torch.Tensor.flip,
    torch.narrow,
    torch.Tensor.narrow,
    torch.split,
    torch.Tensor.split,
    torch.cat,
    torch.min,
    torch.Tensor.min,
    torch.max,
    torch.Tensor.max,
    torch.mean,
    torch.Tensor.mean,
    torch.sum,
    torch.Tensor.sum,
    torch.gather,
    torch.Tensor.gather,
    torch.take_along_dim,
    torch.Tensor.take_along_dim,
    torch.scatter,
    torch.Tensor.scatter,
    torch.masked_fill,
    torch.Tensor.masked_fill,
    torch.masked_scatter,
    torch.Tensor.masked_scatter,
)

for _op, _handler in _TORCH_HANDLER_TABLE:
    NestedTensorFuncRegistry.register(
        _op,
        _bind_fn(_handler, _op),
        compile_safe=True,
        compile_guard=_binary_op_compile_safe if _op in TORCH_BINARY_ELEMENTWISE_OPS else None,
    )

# Covered torch.* model paths stay enabled under compile. Mixed handlers below
# either stay on aten fast paths or raise explicitly before entering eager-only code.
for _op in TORCH_TIER1_COMPILE_SAFE_OPS:
    if _op in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.set_compile_safe(_op, True)

if hasattr(torch, "rms_norm") and torch.rms_norm in NestedTensorFuncRegistry:
    NestedTensorFuncRegistry.set_compile_safe(torch.rms_norm, True)
if hasattr(torch, "ger") and torch.ger in NestedTensorFuncRegistry:
    NestedTensorFuncRegistry.set_compile_safe(torch.ger, True)
# Alias registrations — these point to already-registered handlers, not new handlers.
for _method, _func in TORCH_DUNDER_WRAPPER_TO_FUNC.items():
    if _func in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.register(
            _method,
            NestedTensorFuncRegistry[_func],
            compile_safe=NestedTensorFuncRegistry.is_compile_safe(_func),
            compile_guard=NestedTensorFuncRegistry.get_compile_guard(_func),
        )
# Tensor.method → torch.func aliases, plus torch.movedim → torch.moveaxis alias
for _alias_method, _alias_func in (
    (torch.clip, torch.clamp),
    (torch.Tensor.clip, torch.clamp),
    (torch.Tensor.clamp, torch.clamp),
    (torch.Tensor.clamp_min, torch.clamp_min),
    (torch.Tensor.clamp_max, torch.clamp_max),
    (torch.Tensor.addcdiv, torch.addcdiv),
    (torch.Tensor.addcmul, torch.addcmul),
    (torch.Tensor.split, torch.split),
    (torch.Tensor.chunk, torch.chunk),
    (torch.Tensor.narrow, torch.narrow),
    (torch.Tensor.diagonal, torch.diagonal),
    (torch.Tensor.tensor_split, torch.tensor_split),
    (torch.Tensor.vsplit, torch.vsplit),
    (torch.Tensor.hsplit, torch.hsplit),
    (torch.Tensor.dsplit, torch.dsplit),
    (torch.Tensor.unbind, torch.unbind),
    (torch.Tensor.lerp, torch.lerp),
    (torch.Tensor.matmul, torch.matmul),
    (torch.Tensor.softmax, torch.softmax),
    (torch.Tensor.log_softmax, torch.log_softmax),
    (torch.Tensor.amax, torch.amax),
    (torch.Tensor.amin, torch.amin),
    (torch.Tensor.aminmax, torch.aminmax),
    (torch.Tensor.argmax, torch.argmax),
    (torch.Tensor.argmin, torch.argmin),
    (torch.Tensor.nanmean, torch.nanmean),
    (torch.Tensor.nansum, torch.nansum),
    (torch.Tensor.logsumexp, torch.logsumexp),
    (torch.Tensor.count_nonzero, torch.count_nonzero),
    (torch.Tensor.var, torch.var),
    (torch.Tensor.std, torch.std),
    (torch.Tensor.prod, torch.prod),
    (torch.Tensor.max, torch.max),
    (torch.Tensor.min, torch.min),
    (torch.Tensor.topk, torch.topk),
    (torch.movedim, torch.moveaxis),
):
    if _alias_func in NestedTensorFuncRegistry:
        NestedTensorFuncRegistry.register(
            _alias_method,
            NestedTensorFuncRegistry[_alias_func],
            compile_safe=NestedTensorFuncRegistry.is_compile_safe(_alias_func),
            compile_guard=NestedTensorFuncRegistry.get_compile_guard(_alias_func),
        )


@NestedTensorFuncRegistry.implement(torch.Tensor.tanh_, compile_safe=True)
def _native_tanh_inplace(input):
    from .nested_tensor import _native_view_inplace, _transform_delegate

    if not _is_compiling():
        result = _transform_delegate(torch.Tensor.tanh_, (input,), {})
        if result is not NotImplemented:
            return result
    return _native_view_inplace(input, torch.Tensor.tanh_, (), {})
