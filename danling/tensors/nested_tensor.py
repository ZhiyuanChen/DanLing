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
Core [NestedTensor][] class: packed variable-length tensor with
``__torch_function__`` / ``__torch_dispatch__`` integration.

This module defines the storage contract (``concat``, ``_offsets``,
``_physical_shape``, ``_permutation``), construction, metadata management,
materialization (``.tensor``, ``.mask``, ``.values()``), serialization,
and dispatch entry points.
"""

# pylint: disable=protected-access
from __future__ import annotations

import hashlib
import inspect
import math
import operator
import weakref
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Iterable,
    SupportsFloat,
    SupportsIndex,
    TypeVar,
    cast,
    overload,
)

import torch
from torch import Tensor
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .aten_functions import _find_nested, _is_fake_tensor, per_element_fallback
from .ops import (
    NestedTensorAtenRegistry,
    NestedTensorFuncRegistry,
    _batch_leading_valid_mask_from_sizes,
    _check_execution_guard,
    _compile_unsupported,
    _ExecutionGuardKind,
    _is_compiling,
    _physical_to_values_dim,
)

try:
    from typing import Self  # type: ignore[attr-defined]
except ImportError:
    from typing_extensions import Self

from torch import nested

if TYPE_CHECKING:
    from torch._C import _Index

_NestedTensorT = TypeVar("_NestedTensorT", bound="NestedTensor")
_PackedConstructor = Callable[
    [
        Tensor,
        Tensor,
        Tensor,
        torch.Size,
        tuple[int, ...],
        tuple[int, ...],
        bool,
        bool,
        float,
        bool,
        bool,
        tuple[int, ...] | None,
        tuple[tuple[int, ...], ...] | None,
        tuple[Tensor, ...] | None,
        tuple[int, ...] | None,
        int,
    ],
    "NestedTensor",
]

_INT64_MAX = torch.iinfo(torch.int64).max
_INT64_SQUARE_ROOT_MAX = math.isqrt(_INT64_MAX)


def _admit_layout_tensors(tensors):
    """Keep canonical CPU geometry versioned without changing ordinary aliases."""
    admitted = {}

    def admit(tensor):
        if tensor is None:
            return None
        if isinstance(tensor, tuple):
            return tuple(admit(value) for value in tensor)
        if not tensor.is_inference():
            return tensor
        key = id(tensor)
        if key not in admitted:
            with torch.inference_mode(False):
                admitted[key] = tensor.clone()
        return admitted[key]

    return tuple(admit(tensor) for tensor in tensors)


def _admit_layout_children(children):
    names = [name for name in children if name not in ("_packed_values", "_flatten_sentinel")]
    values = _admit_layout_tensors(tuple(children[name] for name in names))
    return {**children, **dict(zip(names, values))}


@torch.compiler.allow_in_graph
def _transform_metadata(tensor: Tensor) -> Tensor:
    r"""Keep integer topology independent of a reverse-mode transform's lifetime."""
    while torch._C._functorch.is_gradtrackingtensor(tensor):
        tensor = torch._C._functorch.get_unwrapped(tensor)
    return tensor


def _uses_custom_op_fallback(func, tensor_type: type[Tensor], args: tuple, kwargs: dict) -> bool:
    r"""Select unregistered custom operators before entering their autograd kernel."""
    if isinstance(func, torch._ops.OpOverloadPacket):
        # Use the same schema matching as Torch's Python packet dispatcher.
        for name in func.overloads():
            op = getattr(func, name)
            if op.namespace == "aten":
                return False
            try:
                torch._C._check_schema_allow_fake_script_object(op._schema, *args, **kwargs)
            except RuntimeError:
                continue
            func = op
            break
        else:
            return False
    if not isinstance(func, torch._ops.OpOverload):
        return False
    if func.namespace == "aten" or func in NestedTensorAtenRegistry:
        return False

    from torch._library import simple_registry

    find_rule = getattr(simple_registry, "find_torch_dispatch_rule", None)
    return find_rule is None or find_rule(func, tensor_type) is None


def _transform_base(tensor: Tensor) -> Tensor:
    r"""Inspect a transform's underlying layout without discarding its numerical edge."""
    while torch._C._functorch.is_gradtrackingtensor(tensor) or torch._C._functorch.is_batchedtensor(tensor):
        tensor = torch._C._functorch.get_unwrapped(tensor)
    return tensor


def _is_pinned(tensor: Tensor) -> bool:
    r"""Inspect storage pinning without batching a metadata-only query."""
    if tensor.device.type != "cpu":
        return False
    if not _is_compiling() and torch._C._are_functorch_transforms_active():
        tensor = _transform_base(tensor)
    return tensor.is_pinned()


def _transform_batch_dims(tensor: Tensor) -> tuple[int, ...]:
    r"""Locate vectorized axes in the underlying wrapper's logical coordinates."""
    if torch._C._functorch.is_gradtrackingtensor(tensor):
        return _transform_batch_dims(torch._C._functorch.get_unwrapped(tensor))
    if torch._C._functorch.is_batchedtensor(tensor):
        dim = torch._C._functorch.maybe_get_bdim(tensor)
        inner = _transform_batch_dims(torch._C._functorch.get_unwrapped(tensor))
        for hidden in sorted(inner):
            if hidden <= dim:
                dim += 1
        return (*inner, dim)
    return ()


def _needs_packed_bridge(values: Tensor) -> bool:
    r"""Transform wrappers must be lifted even when their current derivative is constant."""
    if (
        not _is_compiling()
        and torch._C._are_functorch_transforms_active()
        and (torch._C._functorch.is_gradtrackingtensor(values) or torch._C._functorch.is_batchedtensor(values))
    ):
        return False
    if torch.is_grad_enabled() and values.requires_grad:
        return True
    # Forward tangents need the same wrapper bridge without reverse gradients.
    if torch.autograd.forward_ad._current_level >= 0:
        return True
    if not _is_compiling() and torch._C._functorch.is_gradtrackingtensor(values):
        interpreter = torch._C._functorch.peek_interpreter_stack()
        return interpreter is not None and interpreter.key() == torch._C._functorch.TransformType.Grad
    return False


def _validate_concrete_square_lengths(lengths: Tensor) -> None:
    r"""Reject square metadata that cannot be represented by signed int64."""
    concrete_lengths = lengths.tolist()
    if any(length < 0 for length in concrete_lengths):
        raise ValueError("lengths must be non-negative")
    if any(length > _INT64_SQUARE_ROOT_MAX for length in concrete_lengths):
        raise ValueError("each squared length must fit in torch.int64")
    if sum(length * length for length in concrete_lengths) > _INT64_MAX:
        raise ValueError("the cumulative sum of squared lengths must fit in torch.int64")


@torch.compiler.allow_in_graph
def _layout_scalar(value: Tensor) -> int:
    r"""Read CPU layout scalars through every fake-propagation pass of their graph."""
    from torch._subclasses.fake_tensor import maybe_get_fake_mode

    mode = maybe_get_fake_mode(value)
    if mode is None or mode.shape_env is None or mode.shape_env.allow_scalar_outputs:
        return cast(int, value.item())
    # AOT and Inductor replay the captured item node with this same mode.
    # Its opt-in must last for the graph, rather than just this Python call.
    mode.allow_scalar_outputs = True
    return cast(int, value.item())


@torch.library.custom_op("danling::_metadata_tensors_equal", mutates_args=())
def _metadata_tensors_equal(lhs: Tensor, rhs: Tensor) -> Tensor:
    r"""Compare metadata tensors opaquely, including shape and values."""
    return lhs.new_tensor(torch.equal(lhs, rhs), dtype=torch.bool)


@_metadata_tensors_equal.register_fake
def _metadata_tensors_equal_fake(lhs: Tensor, rhs: Tensor) -> Tensor:
    del rhs
    return lhs.new_empty((), dtype=torch.bool)


@torch.library.custom_op("danling::_packed_slice_size_bindings", mutates_args=())
def _packed_slice_size_bindings(
    lengths: Tensor,
    total: int | None = None,
    maximum: int | None = None,
    capacity: int | None = None,
    row_counts: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Bind packed rows and either their actual maximum or a retained capacity."""
    if maximum is not None and capacity is not None:
        raise ValueError("packed layout cannot supply both an exact maximum and a retained capacity")
    actual_total = int((lengths if row_counts is None else row_counts).sum().item())
    if total is not None and total != actual_total:
        raise RuntimeError("packed layout lengths must sum to the supplied total")
    actual_maximum = int(lengths.max().item()) if lengths.numel() else 0
    if maximum is not None and maximum != actual_maximum:
        raise RuntimeError("packed layout lengths must match the supplied maximum")
    bound_maximum = actual_maximum if capacity is None else capacity
    if bound_maximum < actual_maximum:
        raise RuntimeError("packed layout lengths must not exceed the retained capacity")
    return lengths.new_empty((actual_total, 0)), lengths.new_empty((bound_maximum, 0))


@_packed_slice_size_bindings.register_fake
def _packed_slice_size_bindings_fake(
    lengths: Tensor,
    total: int | None = None,
    maximum: int | None = None,
    capacity: int | None = None,
    row_counts: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    if maximum is not None and capacity is not None:
        raise ValueError("packed layout cannot supply both an exact maximum and a retained capacity")
    ctx = torch.library.get_ctx()
    if total is None:
        total = ctx.new_dynamic_size(min=0)
    else:
        torch._check(total >= 0)
    if capacity is not None:
        maximum = capacity
    if maximum is None:
        maximum = ctx.new_dynamic_size(min=0)
    else:
        torch._check(maximum >= 0)
    return lengths.new_empty((total, 0)), lengths.new_empty((maximum, 0))


def _packed_slice_bounds(lengths: Tensor, selector: slice) -> tuple[Tensor, Tensor]:
    r"""Normalize positive-step Python slices independently for tensor-backed lengths."""
    # Negative bounds and empty spans must not wrap in the metadata dtype.
    lengths = lengths.to(torch.long)
    step = 1 if selector.step is None else selector.step
    if not isinstance(step, torch.SymInt):
        step = min(slice(None, None, step).indices(0)[2], _INT64_MAX)

    def bound(value, default):
        if value is None:
            return default
        if isinstance(value, torch.SymInt):
            scalar = torch.scalar_tensor(value, dtype=lengths.dtype, device=lengths.device)
            position = torch.where(scalar < 0, lengths + scalar, scalar)
        else:
            value = max(-_INT64_MAX, min(_INT64_MAX, operator.index(value)))
            position = lengths + value if value < 0 else torch.full_like(lengths, value)
        return torch.minimum(position.clamp_min(0), lengths)

    starts = bound(selector.start, torch.zeros_like(lengths))
    stops = bound(selector.stop, lengths)
    span = (stops - starts).clamp_min(0)
    sizes = torch.div(span - 1, step, rounding_mode="floor") + 1
    return starts, sizes


@torch.library.custom_op("danling::_square_row_splits", mutates_args=())
def _square_row_splits(lengths: Tensor) -> Tensor:
    r"""Build the innermost CSR row splits for square ragged elements."""
    # Keep the allocation boundary independently guarded. Under torch.compile this
    # custom op executes with concrete tensors, while its fake implementation below
    # only describes the output. The duplicate check therefore prevents backend
    # scheduling from reaching repeat_interleave before the graph assertions run.
    _validate_concrete_square_lengths(lengths)
    row_widths = torch.repeat_interleave(lengths, lengths)
    return torch.nn.functional.pad(row_widths.cumsum(0), (1, 0))


@_square_row_splits.register_fake
def _square_row_splits_fake(lengths: Tensor) -> Tensor:
    ctx = torch.library.get_ctx()
    row_splits_size = ctx.new_dynamic_size(min=1)
    return lengths.new_empty((row_splits_size,))


@torch.library.custom_op("danling::_rectangular_row_splits", mutates_args=())
def _rectangular_row_splits(row_lengths: Tensor, column_lengths: Tensor) -> Tensor:
    r"""Build innermost CSR row splits for rectangular ragged elements."""
    row_widths = torch.repeat_interleave(column_lengths, row_lengths)
    return torch.nn.functional.pad(row_widths.cumsum(0), (1, 0))


@_rectangular_row_splits.register_fake
def _rectangular_row_splits_fake(row_lengths: Tensor, column_lengths: Tensor) -> Tensor:
    del column_lengths
    ctx = torch.library.get_ctx()
    row_splits_size = ctx.new_dynamic_size(min=1)
    return row_lengths.new_empty((row_splits_size,))


class ConcatenatedShapes(tuple):
    r"""Element shapes together with their concatenated packed-axis layout.

    This remains a tuple of ``torch.Size`` objects for existing consumers.
    Converting it to an ordinary tuple discards ``ragged_dims`` and
    ``packed_dim_order`` and opts into canonical reconstruction instead.
    """

    packed_dim_order: tuple[int, ...]
    ragged_dims: tuple[int, ...]

    def __new__(cls, shapes, packed_dim_order, ragged_dims):
        result = super().__new__(cls, shapes)
        result.packed_dim_order = tuple(packed_dim_order)
        result.ragged_dims = tuple(ragged_dims)
        return result

    def __getnewargs__(self):
        return tuple(self), self.packed_dim_order, self.ragged_dims


class _PackedShape(torch.Tensor):
    r"""Expose packed dimensions as native AOT subclass inputs, without storage.

    AOT promotes wrapper dimensions to scalar arguments, but leaves dimensions
    of an ordinary Tensor child implicit. Reductions can otherwise save only a
    product of packed dimensions whose underlying symbols have no cache input.
    This empty CPU child gives every packed dimension its own formal ABI slot.
    Its zero strides avoid computing a product even for very large dimensions.
    """

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, buffer, outer_stride=None):
        result = torch.Tensor._make_wrapper_subclass(
            cls,
            buffer.shape,
            strides=buffer.stride() if outer_stride is None else outer_stride,
            storage_offset=buffer.storage_offset(),
            dtype=buffer.dtype,
            device=buffer.device,
            requires_grad=False,
        )
        result.buffer = buffer
        return result

    def __repr__(self):
        return "_PackedShape()"

    def __tensor_flatten__(self):
        return ["buffer"], None

    @classmethod
    def __tensor_unflatten__(cls, values, context, outer_size, outer_stride):
        # Physical sizes come from the sole child; transforms preserve the
        # wrapper's virtual strides while rebasing the empty buffer.
        return cls(values["buffer"], outer_stride)

    def _stable_hash_for_caching(self):
        return repr(NestedTensor._tensor_metadata_for_caching(self.buffer))

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        from torch.utils._python_dispatch import return_and_correct_aliasing
        from torch.utils._pytree import tree_map

        def unwrap(value):
            return value.buffer if isinstance(value, cls) else value

        output = func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs or {}))
        result = tree_map(
            lambda value: cls(value) if isinstance(value, torch.Tensor) else value,
            output,
        )
        return return_and_correct_aliasing(func, args, kwargs or {}, result)


class NestedTensor(torch.Tensor):
    r"""
    A container for variable-length tensors that enables efficient batch operations.

    `NestedTensor` solves a fundamental problem in deep learning: handling sequences of different lengths
    in batch operations. Instead of excessive padding or complex bucketing, `NestedTensor` provides an
    elegant solution that maintains both efficiency and usability.

    Packed autograd bridges support reverse-mode differentiation, forward AD,
    and function transforms. Operator and transform coverage is described in
    the tensor README; direct ragged ``jacfwd`` still meets PyTorch's
    rectangular standard-basis assumption.

    The class provides three main views of the data:
    - `.tensor`: A padded tensor with zeros (or other value) in place of missing elements
    - `.mask`: A boolean mask indicating which elements are real vs padding
    - `.values()`: The packed tensor containing all elements concatenated without padding

    When indexing a `NestedTensor`, the behavior depends on the index type:
    1. Integer index (`nt[0]`): Returns a single tensor without padding
    2. Slice index (`nt[:]`): Returns a new `NestedTensor` containing the selected batch elements
    3. Tuple index (`nt[:, 1:]`): Returns a new `NestedTensor` with the specified sliced shape

    Attributes:
        _packed_values: Packed tensor data
        _offsets: Top-level cumulative element counts, shape (B+1,)
        _permutation: Canonical logical-to-packed dimension permutation
        _physical_shape: Per-element physical shapes, shape (B, max_ndim)
        batch_first: Whether the first dimension is the batch dimension (B, N, *)
            If `False`, the first dimension is the sequence dimension (N, B, *)
        padding_value: Value used for padding in the padded tensor
        mask_value: Boolean fill value for padding positions in generated masks.
            - ``mask_value=False`` (default): valid positions are ``True`` and padding is ``False``.
            - ``mask_value=True``: padding positions are ``True`` and valid positions are ``False``.

    Examples:
        Basic usage:
        >>> nested_tensor = NestedTensor(torch.tensor([1, 2, 3]), torch.tensor([4, 5]))
        >>> nested_tensor.shape
        torch.Size([2, 3])
        >>> nested_tensor.tensor  # Padded representation
        tensor([[1, 2, 3],
                [4, 5, 0]])
        >>> nested_tensor.mask  # Mask showing real vs padding values
        tensor([[ True,  True,  True],
                [ True,  True, False]])
        >>> nested_tensor.values()  # Concatenated version (no padding)
        tensor([1, 2, 3, 4, 5])

        Indexing:
        >>> nested_tensor[0]  # First tensor (no padding)
        tensor([1, 2, 3])
        >>> nested_tensor[:2]  # Returns a NestedTensor slice
        NestedTensor([
            [1, 2, 3],
            [4, 5]
        ])
        >>> nested_tensor[:, 1:]  # Slice operations return a new NestedTensor
        NestedTensor([
            [2, 3],
            [5]
        ])

        Type conversion:
        >>> nested_tensor.to(torch.float).tensor
        tensor([[1., 2., 3.],
                [4., 5., 0.]])
        >>> nested_tensor.half().tensor
        tensor([[1., 2., 3.],
                [4., 5., 0.]], dtype=torch.float16)

        Conversion to Python types:
        >>> nested_tensor.tolist()
        [[1, 2, 3], [4, 5]]

        Creating from Python lists:
        >>> NestedTensor(*[[1, 2, 3], [4, 5]])
        NestedTensor([
            [1, 2, 3],
            [4, 5]
        ])
    """

    _compiled_packed_constructor: ClassVar[_PackedConstructor]
    _packed_values: Tensor
    _offsets: Tensor
    _permutation: tuple[int, ...]
    _physical_shape: Tensor
    _is_pytree_placeholder = False
    _gathered_subset = False
    _flatten_sentinel: Tensor = torch.empty(0)
    _compile_ragged_extents: Tensor
    _logical_shape: torch.Size
    _ragged_dims: tuple[int, ...]
    _ragged_dims_explicit: bool
    _batch_first: bool
    _padding_value: float
    _mask_value: bool
    _pin_memory: bool
    _packed_sizes: tuple[int, ...] | None
    _element_shapes: tuple[tuple[int, ...], ...] | None
    _cached_storage: tuple[tuple[int, ...], tuple[Tensor, ...]] | None
    _cached_packed_projection: tuple[tuple[int, ...], Tensor] | None
    _cached_hierarchical_offsets: tuple[Tensor, ...] | None
    _cached_tensor_view: tuple[bool, float, tuple[int, ...], Tensor] | None
    _cached_mask_view: tuple[bool, bool, tuple[int, ...], Tensor] | None
    _cached_packed_batch_indices: dict[tuple[str, torch.dtype, tuple[int, ...]], Tensor] | None
    _cached_packed_local_indices: dict[tuple[int, str, torch.dtype, tuple[int, ...]], Tensor] | None
    _cached_packed_offsets: dict[tuple[str, torch.dtype, tuple[int, ...]], Tensor] | None
    _cached_element_sizes: dict[tuple[str, torch.dtype, tuple[int, ...]], Tensor] | None
    _cached_ragged_level_offsets: dict[tuple[int, str, torch.dtype, tuple[int, ...]], Tensor] | None
    _unflattened_autograd: bool
    _wrapper_grad_leaf: bool
    _is_aot_tangent: bool
    _view_ops: tuple[tuple[str, tuple], ...]
    _ragged_maxima_proof: tuple[Tensor, int, bool] | None
    _VIEW_BINDING_PREFIX = "_view_binding_"
    _RAGGED_OFFSETS_PREFIX = "_ragged_offsets_"

    # Construction & Initialization

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._compiled_packed_constructor = staticmethod(_make_nested_tensor_from_packed_constructor(cls))
        if not getattr(cls, "_is_transform_proxy", False):
            _register_transform_type(cls)

    @staticmethod
    def __new__(
        cls,
        *tensors: Iterable[Tensor],
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        requires_grad: bool | None = None,
        pin_memory: bool = False,
        ragged_dims: tuple[int, ...] | None = None,
        batch_first: bool = True,
        padding_value: SupportsFloat = 0.0,
        mask_value: bool = False,
        _lenient_layout: bool = False,
    ):
        r"""
        Construct packed storage from individual tensors or an iterable of elements.

        Args:
            *tensors (Tensor | Iterable): Individual tensors or one iterable of elements.
                Non-tensor elements are converted with ``torch.tensor``.
            dtype: Optional common dtype. If omitted, input dtypes are promoted together.
            device: Optional target device. If omitted, inputs must already share a device.
            requires_grad: Whether converted inputs require gradients. ``None`` preserves
                each tensor's existing gradient requirement.
            pin_memory: Whether to pin CPU storage for host-to-device transfers.
            ragged_dims: Ordered element dimensions that remain ragged even when their
                sizes happen to be equal. ``None`` infers them from the input shapes.
            batch_first: Whether the logical batch axis precedes the element dimensions.
            padding_value: Fill value for padded tensor views.
            mask_value: Fill value for padding positions in masks; valid positions use its inverse.

        Returns:
            (NestedTensor): The packed batch, preserving differentiable tensor inputs.

        Raises:
            ValueError: If the input is not iterable, element ranks differ, devices differ
                without an explicit target device, or declared ragged dimensions are invalid.
        """
        if len(tensors) == 1 and not isinstance(tensors[0], Tensor):
            if isinstance(tensors[0], Iterable):
                tensors = tuple(tensors[0])  # type: ignore
            else:
                raise ValueError(f"tensors must be an Iterable, but got {type(tensors[0])}.")

        # Validate and convert tensors
        validated = cls._coerce_tensors(
            tensors, dtype=dtype, device=device, requires_grad=requires_grad, pin_memory=pin_memory
        )

        # Determine dtype/device from validated tensors or fallbacks
        out_dtype = validated[0].dtype if validated else (dtype or torch.get_default_dtype())
        out_device = validated[0].device if validated else (device or torch.device("cpu"))

        if _is_compiling() and validated and validated[0].dim() > 0 and ragged_dims != () and not _lenient_layout:
            rank = validated[0].dim()
            symbolic_shapes = [tensor.shape for tensor in validated]
            if ragged_dims is None:
                from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

                if any(has_free_unbacked_symbols(tensor) for tensor in validated):
                    raise torch._dynamo.exc.Unsupported(
                        "Inferring ragged axes from data-dependent sizes requires a graph boundary; "
                        "pass ragged_dims explicitly for fullgraph compilation"
                    )
                varying_dims, static_dims = cls._pack_layout_from_element_shapes(tuple(symbolic_shapes))
            else:
                varying_dims = cls._normalize_ragged_dims(ragged_dims, rank)
                static_dims = tuple(dim for dim in range(rank) if dim not in varying_dims)
            permutation = varying_dims + static_dims
            for shape in symbolic_shapes[1:]:
                for dim in static_dims:
                    torch._check(shape[dim] == symbolic_shapes[0][dim])
            packed = [
                tensor.permute(permutation).reshape(
                    math.prod([shape[dim] for dim in varying_dims]), *(shape[dim] for dim in static_dims)
                )
                for tensor, shape in zip(validated, symbolic_shapes)
            ]
            values = cls._maybe_pin_values(torch.cat(packed, dim=0), pin_memory)
            shape_tensor = torch.stack(
                [
                    torch.stack([torch.scalar_tensor(size, dtype=torch.long, device="cpu") for size in shape])
                    for shape in symbolic_shapes
                ]
            )
            counts = shape_tensor[:, list(varying_dims)].prod(1)
            offsets = cls._offsets_from_sizes(counts)
            level_offsets = []
            for level, dim in enumerate(varying_dims):
                widths = torch.cat(
                    [
                        torch.full(
                            (math.prod([shape[axis] for axis in varying_dims[:level]]),),
                            shape[dim],
                            dtype=torch.long,
                            device="cpu",
                        )
                        for shape in symbolic_shapes
                    ]
                )
                level_offsets.append(torch.cat((widths.new_zeros(1), widths.cumsum(0))))
            maxima = list(symbolic_shapes[0])
            for shape in symbolic_shapes[1:]:
                maxima = [torch.sym_max(left, right) for left, right in zip(maxima, shape)]
            maxima.insert(0 if batch_first else 1, len(validated))
            # The wrapper carries geometry until the packed bridge owns its derivative edge.
            result = cls._from_packed_raw(
                values.detach(),
                offsets,
                shape_tensor,
                permutation=permutation,
                ragged_dims=varying_dims,
                ragged_offsets=tuple(level_offsets),
                outer_size=tuple(maxima),
                batch_first=batch_first,
                padding_value=float(padding_value),
                mask_value=mask_value,
                pin_memory=pin_memory,
                validate=False,
                materialize_python_metadata=False,
                mark_dynamic=False,
            )
            result._exact_ragged_maxima = True
            return result._packed_like_unchecked(values, reuse_wrapper=True)

        if ragged_dims is not None and _lenient_layout:
            # A rebuild from per-element results carries its source's declaration only where the
            # results still fit it; otherwise the layout is inferred again from the results.
            shapes = tuple(tuple(int(size) for size in tensor.shape) for tensor in validated)
            if not shapes or any(len(shape) != len(shapes[0]) for shape in shapes):
                ragged_dims = None
            else:
                try:
                    cls._pack_layout_from_declared_ragged_dims(shapes, ragged_dims)
                except ValueError:
                    ragged_dims = None
        # Pack into values, offsets, tensor-shape metadata, and Python metadata.
        values, offsets, shape_tensor, packed_sizes, element_shapes = cls._pack(
            validated,
            dtype=out_dtype,
            device=out_device,
            ragged_dims=ragged_dims,
        )
        values = cls._maybe_pin_values(values, pin_memory)
        if ragged_dims is None:
            resolved_ragged_dims, static_dims = cls._pack_layout_from_element_shapes(element_shapes)
        else:
            resolved_ragged_dims, static_dims = cls._pack_layout_from_declared_ragged_dims(element_shapes, ragged_dims)
        permutation = resolved_ragged_dims + static_dims

        # Compute logical shape
        logical_shape = cls._compute_logical_shape(validated, batch_first)
        if requires_grad is not None and values.requires_grad != requires_grad:
            values.requires_grad_(requires_grad)
        # A layout inferred from this batch is declared from here on, exactly as if the caller
        # had passed ``ragged_dims``: later batches with coincidentally equal extents keep the
        # same schema, and the wrapper stays tensor-backed for compilation.
        declared = ragged_dims is not None or bool(resolved_ragged_dims)
        ragged_offsets = cls._resolve_persistent_ragged_offsets(
            offsets,
            shape_tensor,
            permutation=permutation,
            ragged_dims=resolved_ragged_dims if declared else None,
            element_shapes=element_shapes,
        )
        # A tensor-backed layout is completely described by its metadata tensors; the
        # per-element Python shape caches stay off it in eager exactly as under compile.
        # They still validate this construction from user tensors below.
        # Standalone FakeTensor execution keeps them: fake values leave no other source of sizes.
        keep_python_metadata = not resolved_ragged_dims or ragged_offsets is None or _is_fake_tensor(values)
        needs_bridge = _needs_packed_bridge(values)
        cls._validate_packed_metadata(
            values,
            offsets,
            shape_tensor,
            permutation=permutation,
            ragged_dims=resolved_ragged_dims,
            logical_shape=logical_shape,
            batch_first=batch_first,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            ragged_offsets=ragged_offsets,
        )
        # A graph boundary must not expose an unused differentiable geometry wrapper.
        result = cls._compiled_packed_constructor(
            values.detach() if needs_bridge else values,
            offsets,
            shape_tensor,
            logical_shape,
            permutation,
            resolved_ragged_dims,
            declared,
            batch_first,
            float(padding_value),
            mask_value,
            bool(pin_memory and _is_pinned(values)),
            packed_sizes if keep_python_metadata else None,
            element_shapes if keep_python_metadata else None,
            ragged_offsets,
            None,
            0,
        )
        result._exact_ragged_maxima = True
        if _is_compiling():
            return result._packed_like_unchecked(values, reuse_wrapper=True)
        result._mark_tensor_backed_dynamic_dims()
        if needs_bridge:
            return _PackedLikeAutograd.apply(values, _PackedStructureReference(result, mark_dynamic=True))
        return result

    def __init__(self, *args, **kwargs):
        pass  # All init in __new__

    # ------------------------------------------------------------------
    # Packed representation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_tensors(
        tensors: tuple,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        requires_grad: bool | None = None,
        pin_memory: bool = False,
    ) -> tuple[Tensor, ...]:
        if not isinstance(tensors, Iterable):
            raise ValueError(f"tensors must be an Iterable, but got {type(tensors)}.")
        if isinstance(tensors, Tensor) and hasattr(tensors, "unbind"):
            tensors = tensors.unbind()

        result: list[Tensor] = []
        common_device: torch.device | None = None
        common_ndim: int | None = None
        # Only track dtype promotion when the caller did not specify an explicit dtype.
        # When dtype is given, t.to(device, dtype=dtype) already handles casting in
        # the first pass, so the promotion loop and second pass are both unnecessary.
        needs_promotion = dtype is None
        common_dtype: torch.dtype | None = None

        for t in tensors:
            if not isinstance(t, Tensor):
                t = torch.tensor(t, dtype=dtype, device=device, pin_memory=pin_memory)
            else:
                t = t.to(device, dtype=dtype)
            if requires_grad is not None:
                t.requires_grad_(requires_grad)

            if common_device is None:
                common_device = t.device
            elif t.device != common_device:
                raise ValueError(
                    f"All tensors in NestedTensor must be on the same device, but got {common_device} and {t.device}"
                )

            if needs_promotion:
                if common_dtype is None:
                    common_dtype = t.dtype
                else:
                    common_dtype = torch.promote_types(common_dtype, t.dtype)

            if common_ndim is None:
                common_ndim = t.ndim
            elif t.ndim != common_ndim:
                raise ValueError(
                    f"All tensors must have the same number of dimensions, got ndim {common_ndim} and {t.ndim}. "
                    "If using a DataLoader with drop_last=False, squeeze the last batch before constructing "
                    "NestedTensor."
                )

            result.append(t)

        if not result:
            return ()

        # Second pass only when dtype=None AND promotion actually changed the dtype.
        if needs_promotion and common_dtype is not None and any(t.dtype != common_dtype for t in result):
            return tuple(t.to(dtype=common_dtype) for t in result)
        return tuple(result)

    @staticmethod
    def _pack(
        tensors: tuple[Tensor, ...],
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        permutation: tuple[int, ...] | None = None,
        ragged_dims: tuple[int, ...] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[int, ...], tuple[tuple[int, ...], ...]]:
        r"""Pack a sequence of tensors into values, offsets, tensor metadata, and Python metadata."""
        if not tensors:
            return (
                torch.empty(0, dtype=dtype or torch.get_default_dtype(), device=device),
                torch.zeros(1, dtype=torch.long),
                torch.empty(0, 0, dtype=torch.long),
                (),
                (),
            )

        max_ndim = max(t.ndim for t in tensors)
        element_shapes = tuple(tuple(int(dim) for dim in t.shape) for t in tensors)
        declared_layout = None
        if ragged_dims is not None:
            declared_layout = NestedTensor._pack_layout_from_declared_ragged_dims(element_shapes, ragged_dims)

        # Offsets and shape_tensor are metadata - always on CPU to avoid CUDA syncs.
        shape_tensor = torch.tensor([list(t.shape) + [0] * (max_ndim - t.ndim) for t in tensors], dtype=torch.long)
        if max_ndim == 0:
            values = torch.stack(tensors)
            sizes = torch.ones(len(tensors), dtype=torch.long)
            packed_sizes = tuple(1 for _ in tensors)
        else:
            if permutation is None:
                if declared_layout is None:
                    varying_dims, static_dims = NestedTensor._pack_layout_from_element_shapes(element_shapes)
                else:
                    varying_dims, static_dims = declared_layout
                permutation = varying_dims + static_dims
            else:
                permutation = tuple(int(dim) for dim in permutation)
                if len(permutation) != max_ndim or tuple(sorted(permutation)) != tuple(range(max_ndim)):
                    raise ValueError(f"Invalid permutation dims {permutation} for tensors with rank {max_ndim}")
                if declared_layout is None:
                    ragged_rank = len(NestedTensor._hierarchical_level_sizes_from_element_shapes(element_shapes))
                    varying_dims = permutation[:ragged_rank]
                    static_dims = permutation[ragged_rank:]
                else:
                    varying_dims, _ = declared_layout
                    if permutation[: len(varying_dims)] != varying_dims:
                        raise ValueError(
                            "permutation must begin with ragged_dims in the declared order, "
                            f"got permutation={permutation} and ragged_dims={varying_dims}"
                        )
                    static_dims = permutation[len(varying_dims) :]
            packed = []
            packed_sizes_list = []
            identity_permutation = tuple(range(max_ndim))
            for tensor, shape in zip(tensors, element_shapes):
                packed_size = NestedTensor._packed_size_from_shape(shape, varying_dims)
                packed_sizes_list.append(packed_size)
                packed_tensor = tensor if permutation == identity_permutation else tensor.permute(permutation)
                suffix_shape = tuple(shape[dim] for dim in static_dims)
                packed.append(packed_tensor.reshape((packed_size, *suffix_shape) if suffix_shape else (packed_size,)))
            values = torch.cat(packed, dim=0)
            sizes = torch.tensor(packed_sizes_list, dtype=torch.long)
            packed_sizes = tuple(packed_sizes_list)
        offsets = torch.zeros(len(tensors) + 1, dtype=torch.long)
        torch.cumsum(sizes, dim=0, out=offsets[1:])

        return values, _transform_metadata(offsets), _transform_metadata(shape_tensor), packed_sizes, element_shapes

    @staticmethod
    def _normalize_ragged_dims(ragged_dims: tuple[int, ...], physical_rank: int) -> tuple[int, ...]:
        if not isinstance(ragged_dims, tuple):
            raise TypeError(f"ragged_dims must be a tuple of ints or None, got {type(ragged_dims).__name__}")
        normalized: list[int] = []
        for dim in ragged_dims:
            if isinstance(dim, torch.SymInt):
                # AOTAutograd can round-trip literal layout dimensions through
                # wrapper-subclass metadata as constant SymInts.  Layout axes are
                # structural integers, never data-dependent sizes, so normalize
                # those constants before applying the public type/range contract.
                dim = int(dim)
            if not isinstance(dim, int) or isinstance(dim, bool):
                raise TypeError(f"ragged_dims must contain only ints, got {type(dim).__name__}")
            normalized_dim = dim + physical_rank if dim < 0 else dim
            if normalized_dim < 0 or normalized_dim >= physical_rank:
                raise ValueError(f"ragged_dims contains dim {dim} outside element rank {physical_rank}")
            if normalized_dim in normalized:
                raise ValueError(f"ragged_dims must not contain duplicate dimensions, got {ragged_dims}")
            normalized.append(normalized_dim)
        return tuple(normalized)

    @staticmethod
    def _is_tensor_backed_layout(
        permutation: tuple[int, ...] | None,
        ragged_dims: tuple[int, ...] | None,
    ) -> bool:
        r"""Return whether tensor metadata fully encodes an explicit packed-prefix layout."""
        if ragged_dims is None or permutation is None:
            return False
        ragged_rank = len(ragged_dims)
        return tuple(permutation[:ragged_rank]) == tuple(ragged_dims)

    @classmethod
    def _ragged_offset_names(cls, ragged_rank: int) -> tuple[str, ...]:
        r"""Return stable wrapper-child names for persistent multi-level row splits."""
        if ragged_rank <= 1:
            return ()
        return tuple(f"{cls._RAGGED_OFFSETS_PREFIX}{level}" for level in range(ragged_rank))

    @classmethod
    def _build_explicit_ragged_offsets(
        cls,
        shape_tensor: Tensor,
        ragged_dims: tuple[int, ...],
        *,
        dtype: torch.dtype,
    ) -> tuple[Tensor, ...]:
        r"""Build CSR row splits for an explicit packed-prefix ragged hierarchy."""
        if _is_fake_tensor(shape_tensor):
            raise RuntimeError("Cannot derive explicit multi-ragged offsets from data-less FakeTensor shape metadata.")
        batch_size = int(shape_tensor.size(0))
        parent_counts = torch.ones(batch_size, dtype=torch.long, device=shape_tensor.device)
        offsets: list[Tensor] = []
        for dim in ragged_dims:
            widths = torch.repeat_interleave(shape_tensor[:, dim].to(torch.long), parent_counts)
            offsets.append(cls._offsets_from_sizes(widths, dtype=dtype).contiguous())
            parent_counts = parent_counts * shape_tensor[:, dim].to(torch.long)
        return tuple(offsets)

    @classmethod
    def _resolve_persistent_ragged_offsets(
        cls,
        offsets: Tensor,
        shape_tensor: Tensor,
        *,
        permutation: tuple[int, ...] | None,
        ragged_dims: tuple[int, ...] | None,
        ragged_offsets: tuple[Tensor, ...] | None = None,
        element_shapes: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple[Tensor, ...] | None:
        r"""Resolve persistent row splits for an explicit packed-prefix ragged layout."""
        if not cls._is_tensor_backed_layout(permutation, ragged_dims):
            if ragged_offsets is not None:
                raise ValueError("ragged_offsets require an explicit layout whose packed order begins with ragged_dims")
            return None
        assert ragged_dims is not None
        ragged_rank = len(ragged_dims)
        if ragged_rank == 0:
            if ragged_offsets:
                raise ValueError("Uniform layouts do not have ragged offsets")
            return ()
        if ragged_rank == 1:
            if ragged_offsets is not None:
                if len(ragged_offsets) != 1:
                    raise ValueError(f"Expected one ragged offset tensor, got {len(ragged_offsets)}")
                supplied = ragged_offsets[0]
                if (
                    supplied is not offsets
                    and not (_is_fake_tensor(supplied) or _is_fake_tensor(offsets))
                    and not torch.equal(supplied, offsets)
                ):
                    raise ValueError("The supplied single-level ragged offsets must match offsets")
            return (offsets,)
        if ragged_offsets is not None:
            if len(ragged_offsets) != ragged_rank:
                raise ValueError(f"Expected {ragged_rank} ragged offset tensors, got {len(ragged_offsets)}")
            return tuple(ragged_offsets)
        if _is_fake_tensor(shape_tensor):
            if element_shapes is None:
                _compile_unsupported(
                    "NestedTensor.from_packed",
                    "explicit multi-ragged FakeTensor rebuilds require concrete element shapes or persistent offsets",
                )
            assert element_shapes is not None
            level_sizes = cls._hierarchical_level_sizes_from_element_shapes(element_shapes, ragged_dims)
            return tuple(offsets.new_empty((len(sizes) + 1,), dtype=offsets.dtype) for sizes in level_sizes)
        if _is_compiling():
            _compile_unsupported(
                "NestedTensor.from_packed",
                "explicit multi-ragged rebuilds require persistent ragged offset tensors",
            )
        return cls._build_explicit_ragged_offsets(shape_tensor, ragged_dims, dtype=offsets.dtype)

    @classmethod
    def _install_persistent_ragged_offsets(
        cls,
        result: Self,
        ragged_offsets: tuple[Tensor, ...] | None,
    ) -> None:
        r"""Install persistent multi-level row splits as traceable wrapper children."""
        instance_attrs = vars(result)
        if f"{cls._RAGGED_OFFSETS_PREFIX}0" in instance_attrs:
            for name in tuple(instance_attrs):
                if name.startswith(cls._RAGGED_OFFSETS_PREFIX):
                    delattr(result, name)
        if ragged_offsets is None or len(ragged_offsets) <= 1:
            return
        for name, level_offsets in zip(cls._ragged_offset_names(len(ragged_offsets)), ragged_offsets):
            setattr(result, name, _transform_metadata(level_offsets))

    def _persistent_ragged_offsets(self) -> tuple[Tensor, ...] | None:
        r"""Return tensor-backed row splits when this instance owns a complete topology."""
        offsets = getattr(self, "_offsets", None)
        permutation = getattr(self, "_permutation", None)
        ragged_dims = getattr(self, "_ragged_dims", None)
        explicit = getattr(self, "_ragged_dims_explicit", None)
        if offsets is None or permutation is None or ragged_dims is None or explicit is None:
            return None
        if not type(self)._is_tensor_backed_layout(permutation, ragged_dims if explicit else None):
            return None
        ragged_rank = len(ragged_dims)
        if ragged_rank == 1:
            # Every explicit single-ragged layout is already packed with that ragged
            # dimension first. Its row splits and physical-shape tensor completely
            # describe the topology, including the ordinary leading-ragged case. Do not
            # retain legacy per-element Python shape caches in the compile contract.
            return (offsets,)
        names = type(self)._ragged_offset_names(ragged_rank)
        offsets = tuple(getattr(self, name, None) for name in names)
        if any(offset is None for offset in offsets):
            return None
        return cast(tuple[Tensor, ...], offsets)

    @classmethod
    def _pack_layout_from_declared_ragged_dims(
        cls,
        element_shapes: tuple[tuple[int, ...], ...],
        ragged_dims: tuple[int, ...],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        physical_rank = len(element_shapes[0]) if element_shapes else 0
        varying_dims = cls._normalize_ragged_dims(ragged_dims, physical_rank)
        static_dims = tuple(dim for dim in range(physical_rank) if dim not in varying_dims)
        if element_shapes:
            reference = element_shapes[0]
            for dim in static_dims:
                if any(len(shape) != physical_rank or shape[dim] != reference[dim] for shape in element_shapes[1:]):
                    raise ValueError(
                        "Dimensions not listed in ragged_dims must have identical sizes across elements, "
                        f"but dim {dim} varies for shapes {element_shapes}"
                    )
        return varying_dims, static_dims

    def _project_declared_ragged_dims(
        self,
        *,
        prefix: Sequence[int] = (),
        keep_dims: Sequence[int] | None = None,
    ) -> tuple[int, ...] | None:
        r"""Remap declared ragged dimensions through a basic physical-dimension projection."""
        if not self._ragged_dims_explicit:
            return None
        if keep_dims is None:
            keep_dims = tuple(range(self._physical_shape.size(1)))
        old_to_new = {int(dim): len(prefix) + index for index, dim in enumerate(keep_dims)}
        return tuple(old_to_new[dim] for dim in self._ragged_dims if dim in old_to_new)

    def _project_permutation(
        self,
        *,
        prefix: Sequence[int] = (),
        keep_dims: Sequence[int] | None = None,
        suffix: Sequence[int] = (),
    ) -> tuple[int, ...]:
        r"""Remap packed dimension order through a projection with dense prefix/suffix dimensions."""
        if keep_dims is None:
            keep_dims = tuple(range(self._physical_shape.size(1)))
        keep_dims = tuple(int(dim) for dim in keep_dims)
        prefix_rank = len(prefix)
        old_to_new = {dim: prefix_rank + index for index, dim in enumerate(keep_dims)}
        retained = tuple(old_to_new[dim] for dim in self._permutation if dim in old_to_new)
        prefix_dims = tuple(range(prefix_rank))
        suffix_start = prefix_rank + len(keep_dims)
        suffix_dims = tuple(range(suffix_start, suffix_start + len(suffix)))
        retained_set = set(retained)
        added_static = tuple(dim for dim in (*prefix_dims, *suffix_dims) if dim not in retained_set)
        return retained + added_static

    @classmethod
    def _ragged_dims_from_packed_layout(
        cls,
        values: Tensor,
        physical_rank: int,
        permutation: tuple[int, ...],
        ragged_dims: tuple[int, ...] | None,
    ) -> tuple[int, ...]:
        if ragged_dims is not None:
            resolved = cls._normalize_ragged_dims(ragged_dims, physical_rank)
            if permutation[: len(resolved)] != resolved:
                raise ValueError(
                    "permutation must begin with ragged_dims in the declared order, "
                    f"got permutation={permutation} and ragged_dims={resolved}"
                )
            return resolved
        ragged_rank = physical_rank - max(values.dim() - 1, 0)
        if ragged_rank < 0 or ragged_rank > physical_rank:
            raise ValueError(
                "Packed values rank is inconsistent with the element rank, "
                f"got values rank {values.dim()} and element rank {physical_rank}"
            )
        return permutation[:ragged_rank]

    @staticmethod
    def _maybe_pin_values(values: Tensor, pin_memory: bool) -> Tensor:
        r"""Pin packed storage when requested and the values live on CPU."""
        if pin_memory and values.device.type == "cpu" and not _is_pinned(values):
            if not _is_compiling() and torch._C._are_functorch_transforms_active():
                return _PinMemoryAutograd.apply(values)
            return values.pin_memory()
        return values

    @staticmethod
    def _trim_shape(shape: Sequence[int]) -> tuple[int, ...]:
        end = len(shape)
        while end > 0 and shape[end - 1] == 0:
            end -= 1
        return tuple(int(shape[i]) for i in range(end))

    @staticmethod
    def _shape_numel(shape: tuple[int, ...]) -> int:
        size = 1
        for dim in shape:
            size *= int(dim)
        return size

    @classmethod
    def _permutation_from_element_shapes(cls, element_shapes: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
        varying_dims, static_dims = cls._pack_layout_from_element_shapes(element_shapes)
        return varying_dims + static_dims

    @classmethod
    def _permutation_from_physical_shape(
        cls,
        physical_shape: Tensor,
        element_shapes: tuple[tuple[int, ...], ...] | None,
    ) -> tuple[int, ...]:
        varying_dims, static_dims = cls._pack_layout_meta(physical_shape, element_shapes)
        return varying_dims + static_dims

    @staticmethod
    def _offsets_from_sizes(sizes: Tensor | Sequence[int], *, dtype: torch.dtype = torch.long) -> Tensor:
        sizes_tensor = sizes if isinstance(sizes, Tensor) else torch.tensor(sizes, dtype=dtype)
        if sizes_tensor.dtype != dtype:
            sizes_tensor = sizes_tensor.to(dtype)
        if sizes_tensor.numel() == 0:
            return torch.zeros((1,), dtype=dtype, device=sizes_tensor.device)
        return torch.cat([sizes_tensor.new_zeros((1,)), torch.cumsum(sizes_tensor, dim=0)])

    @staticmethod
    def _meta_tensor_equal(
        lhs: Tensor,
        rhs: Tensor,
        message: str = "NestedTensor metadata must match",
        *,
        runtime_assert: bool = False,
    ) -> bool:
        if lhs is rhs:
            return True
        if lhs.dim() != rhs.dim():
            return False
        if _is_compiling() or _is_fake_tensor(lhs) or _is_fake_tensor(rhs):
            from torch.fx.experimental.symbolic_shapes import statically_known_true

            if any(statically_known_true(lhs_size != rhs_size) for lhs_size, rhs_size in zip(lhs.shape, rhs.shape)):
                return False
            if (
                not runtime_assert
                and not _is_compiling()
                and all(statically_known_true(lhs_size == rhs_size) for lhs_size, rhs_size in zip(lhs.shape, rhs.shape))
            ):
                # Standalone FakeTensor execution has nowhere to retain a runtime
                # value assertion. Preserve the conservative eager-Fake contract
                # when the shapes are already known; an unbacked shape still takes
                # the opaque assertion path used by compiled reconstruction.
                return False
            torch._assert_async(_metadata_tensors_equal(lhs, rhs), message)
            return True
        if lhs.shape != rhs.shape:
            return False
        if runtime_assert:
            torch._assert_async(torch.all(lhs == rhs), message)
            return True
        return bool(torch.equal(lhs, rhs))

    @classmethod
    def _hierarchical_level_sizes_from_element_shapes(
        cls,
        element_shapes: tuple[tuple[int, ...], ...],
        ragged_dims: tuple[int, ...] | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        if not element_shapes:
            return ()
        if ragged_dims is None:
            varying_dims, _ = cls._pack_layout_from_element_shapes(element_shapes)
        else:
            varying_dims, _ = cls._pack_layout_from_declared_ragged_dims(element_shapes, ragged_dims)
        if not varying_dims:
            return ()

        level_sizes: list[tuple[int, ...]] = []
        prefix_products = [1] * len(element_shapes)
        for dim in varying_dims:
            sizes: list[int] = []
            next_prefix_products: list[int] = []
            for shape, prefix in zip(element_shapes, prefix_products):
                dim_size = int(shape[dim])
                sizes.extend([dim_size] * prefix)
                next_prefix_products.append(prefix * dim_size)
            level_sizes.append(tuple(sizes))
            prefix_products = next_prefix_products
        return tuple(level_sizes)

    @classmethod
    def _hierarchical_level_sizes_from_physical_shape(
        cls,
        physical_shape: Tensor,
        element_shapes: tuple[tuple[int, ...], ...] | None = None,
        ragged_dims: tuple[int, ...] | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        if physical_shape.numel() == 0:
            return ()
        if element_shapes is not None:
            return cls._hierarchical_level_sizes_from_element_shapes(element_shapes, ragged_dims)
        if _is_fake_tensor(physical_shape):
            return ()

        if ragged_dims is None:
            varying_dims, _ = cls._pack_layout_meta(physical_shape, None)
        else:
            varying_dims = cls._normalize_ragged_dims(ragged_dims, int(physical_shape.size(1)))
        if not varying_dims:
            return ()

        shape_rows = tuple(cls._trim_shape(row) for row in physical_shape.tolist())
        level_sizes: list[tuple[int, ...]] = []
        prefix_products = [1] * len(shape_rows)
        for dim in varying_dims:
            sizes: list[int] = []
            next_prefix_products: list[int] = []
            for shape, prefix in zip(shape_rows, prefix_products):
                dim_size = int(shape[dim]) if dim < len(shape) else 0
                sizes.extend([dim_size] * prefix)
                next_prefix_products.append(prefix * dim_size)
            level_sizes.append(tuple(sizes))
            prefix_products = next_prefix_products
        return tuple(level_sizes)

    @staticmethod
    def _inverse_permutation(permutation: tuple[int, ...]) -> tuple[int, ...]:
        inverse = [0] * len(permutation)
        for index, dim in enumerate(permutation):
            inverse[dim] = index
        return tuple(inverse)

    @classmethod
    def _pack_layout_from_element_shapes(
        cls,
        element_shapes: tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if not element_shapes:
            return (), ()
        ndim = len(element_shapes[0])
        if ndim == 0:
            return (), ()
        reference = element_shapes[0]
        static_dims = [
            dim
            for dim in range(ndim)
            if all(len(shape) == ndim and shape[dim] == reference[dim] for shape in element_shapes[1:])
        ]
        if len(static_dims) == ndim:
            static_dims = list(range(1, ndim))
        static_dims_tuple = tuple(static_dims)
        varying_dims = tuple(dim for dim in range(ndim) if dim not in static_dims_tuple)
        return varying_dims, static_dims_tuple

    @classmethod
    def _pack_layout_meta(
        cls,
        physical_shape: Tensor,
        element_shapes: tuple[tuple[int, ...], ...] | None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if element_shapes is not None and (element_shapes or int(physical_shape.size(1)) == 0):
            return cls._pack_layout_from_element_shapes(element_shapes)
        ndim = int(physical_shape.size(1))
        if ndim == 0:
            return (), ()
        if physical_shape.size(0) == 0:
            return (0,), tuple(range(1, ndim))
        static_dims = tuple(
            dim
            for dim in range(ndim)
            if bool(torch.equal(physical_shape[:, dim], physical_shape[:1, dim].expand(physical_shape.size(0))))
        )
        if len(static_dims) == ndim:
            static_dims = tuple(range(1, ndim))
        varying_dims = tuple(dim for dim in range(ndim) if dim not in static_dims)
        return varying_dims, static_dims

    @staticmethod
    def _packed_size_from_shape(shape: tuple[int, ...], varying_dims: tuple[int, ...]) -> int:
        if not shape or not varying_dims:
            return 1
        size = 1
        for dim in varying_dims:
            size *= int(shape[dim])
        return size

    @classmethod
    def _python_meta_from_packed(
        cls,
        values: Tensor,
        offsets: Tensor,
        shape_tensor: Tensor,
        *,
        packed_sizes: tuple[int, ...] | None = None,
        element_shapes: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        if packed_sizes is None:
            packed_sizes = tuple(int(size) for size in (offsets[1:] - offsets[:-1]).tolist())
        if element_shapes is None:
            element_shapes = tuple(cls._trim_shape(shape) for shape in shape_tensor.tolist())
        return packed_sizes, element_shapes

    @classmethod
    @torch._dynamo.disable
    def _infer_python_meta_from_packed(
        cls,
        values: Tensor,
        offsets: Tensor,
        shape_tensor: Tensor,
        *,
        packed_sizes: tuple[int, ...] | None = None,
        element_shapes: tuple[tuple[int, ...], ...] | None = None,
    ) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        return cls._python_meta_from_packed(
            values,
            offsets,
            shape_tensor,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
        )

    @staticmethod
    def _compute_logical_shape(tensors: tuple[Tensor, ...], batch_first: bool) -> torch.Size:
        r"""Compute the logical shape [B, max_d0, max_d1, ...] from individual tensors."""
        if not tensors:
            return torch.Size((0,))
        if max(t.dim() for t in tensors) == 0:
            return torch.Size((len(tensors),))
        ndim = max(t.dim() for t in tensors)
        size = [max(t.shape[i] if i < len(t.shape) else 0 for t in tensors) for i in range(ndim)]
        size.insert(0 if batch_first else 1, len(tensors))
        return torch.Size(size)

    @staticmethod
    def _logical_shape_from_physical_shape(physical_shape: Tensor, offsets: Tensor, batch_first: bool) -> torch.Size:
        r"""Compute logical shape from packed metadata without unpacking elements."""
        batch_size = len(offsets) - 1
        physical_rank = physical_shape.size(1)
        if physical_rank == 0:
            return torch.Size((batch_size,))
        size = [int(physical_shape[:, d].max().item()) if batch_size else 0 for d in range(physical_rank)]
        size.insert(0 if batch_first else 1, batch_size)
        return torch.Size(size)

    @staticmethod
    def _batch_dim_from_logical_shape(logical_shape: torch.Size, batch_first: bool) -> int:
        r"""Return the batch dimension index for a logical NestedTensor shape."""
        return 0 if len(logical_shape) <= 1 or batch_first else 1

    @classmethod
    def _validate_packed_metadata(
        cls,
        values: Tensor,
        offsets: Tensor,
        shape_tensor: Tensor,
        *,
        permutation: tuple[int, ...],
        ragged_dims: tuple[int, ...],
        logical_shape: torch.Size,
        batch_first: bool,
        packed_sizes: tuple[int, ...] | None,
        element_shapes: tuple[tuple[int, ...], ...] | None,
        ragged_offsets: tuple[Tensor, ...] | None,
    ) -> None:
        r"""Validate that packed storage and metadata describe a coherent NestedTensor layout."""
        if offsets.device.type != "cpu":
            raise ValueError(f"offsets must be on CPU, got {offsets.device}")
        if shape_tensor.device.type != "cpu":
            raise ValueError(f"shape_tensor must be on CPU, got {shape_tensor.device}")
        if offsets.dim() != 1:
            raise ValueError(f"offsets must be 1-D, got shape {tuple(offsets.shape)}")
        if shape_tensor.dim() != 2:
            raise ValueError(f"shape_tensor must be 2-D, got shape {tuple(shape_tensor.shape)}")
        if offsets.dtype.is_floating_point or offsets.dtype.is_complex or offsets.dtype == torch.bool:
            raise ValueError(f"offsets must use an integer dtype, got {offsets.dtype}")
        if shape_tensor.dtype.is_floating_point or shape_tensor.dtype.is_complex or shape_tensor.dtype == torch.bool:
            raise ValueError(f"shape_tensor must use an integer dtype, got {shape_tensor.dtype}")

        batch_size = int(shape_tensor.size(0))
        if offsets.numel() != batch_size + 1:
            raise ValueError(
                "offsets length must equal batch size + 1, got "
                f"offsets.numel()={offsets.numel()}, batch_size={batch_size}"
            )

        physical_rank = int(shape_tensor.size(1))
        if len(logical_shape) != physical_rank + 1:
            raise ValueError(
                "logical shape rank must equal physical rank + 1, got "
                f"logical rank={len(logical_shape)}, physical rank={physical_rank}"
            )
        batch_dim = cls._batch_dim_from_logical_shape(logical_shape, batch_first)
        logical_batch = logical_shape[batch_dim]
        if logical_batch != batch_size:
            raise ValueError(f"logical batch size {logical_batch} does not match metadata batch size {batch_size}")

        if len(permutation) != physical_rank or tuple(sorted(int(dim) for dim in permutation)) != tuple(
            range(physical_rank)
        ):
            raise ValueError(f"Invalid permutation dims {permutation} for shape with {physical_rank} dims")
        normalized_ragged_dims = cls._normalize_ragged_dims(ragged_dims, physical_rank)
        if permutation[: len(normalized_ragged_dims)] != normalized_ragged_dims:
            raise ValueError(
                "permutation must begin with ragged_dims in the declared order, "
                f"got permutation={permutation} and ragged_dims={normalized_ragged_dims}"
            )
        static_dims = tuple(int(dim) for dim in permutation[len(normalized_ragged_dims) :])
        expected_values_rank = 1 + len(static_dims)
        if values.dim() != expected_values_rank:
            raise ValueError(
                "Packed values rank is inconsistent with ragged_dims, "
                f"got values rank {values.dim()}, expected {expected_values_rank} for "
                f"physical rank {physical_rank} and ragged_dims={normalized_ragged_dims}"
            )

        tensor_backed_layout = cls._is_tensor_backed_layout(permutation, normalized_ragged_dims)
        if ragged_offsets is not None:
            if not tensor_backed_layout:
                raise ValueError("ragged_offsets require an explicit layout whose packed order begins with ragged_dims")
            if len(ragged_offsets) != len(normalized_ragged_dims):
                raise ValueError(
                    f"Expected {len(normalized_ragged_dims)} ragged offset tensors, got {len(ragged_offsets)}"
                )
            for level, level_offsets in enumerate(ragged_offsets):
                if level_offsets.device.type != "cpu":
                    raise ValueError(f"ragged_offsets[{level}] must be on CPU, got {level_offsets.device}")
                if level_offsets.dim() != 1:
                    raise ValueError(
                        f"ragged_offsets[{level}] must be one-dimensional, got shape {tuple(level_offsets.shape)}"
                    )
                if (
                    level_offsets.dtype.is_floating_point
                    or level_offsets.dtype.is_complex
                    or level_offsets.dtype == torch.bool
                ):
                    raise ValueError(f"ragged_offsets[{level}] must use an integer dtype, got {level_offsets.dtype}")

        if packed_sizes is not None:
            if len(packed_sizes) != batch_size:
                raise ValueError(
                    f"packed_sizes must have one entry per element, got {len(packed_sizes)} for batch size {batch_size}"
                )
            if any(int(size) < 0 for size in packed_sizes):
                raise ValueError("packed_sizes must be non-negative")
            if sum(int(size) for size in packed_sizes) != int(values.shape[0]):
                raise ValueError("packed_sizes must sum to the packed values length")

        if element_shapes is not None:
            if len(element_shapes) != batch_size:
                raise ValueError(
                    "element_shapes must have one entry per element, got "
                    f"{len(element_shapes)} for batch size {batch_size}"
                )
            normalized_shapes = tuple(tuple(int(dim) for dim in shape) for shape in element_shapes)
            if any(len(shape) != physical_rank for shape in normalized_shapes):
                raise ValueError(
                    f"element_shapes rank must match physical rank {physical_rank}, got {normalized_shapes}"
                )
            if any(any(dim < 0 for dim in shape) for shape in normalized_shapes):
                raise ValueError("element_shapes must be non-negative")
            if not _is_fake_tensor(shape_tensor):
                shape_rows = tuple(tuple(int(size) for size in row) for row in shape_tensor.tolist())
                if normalized_shapes != shape_rows:
                    raise ValueError("element_shapes must match shape_tensor exactly")
            # The packed leading dimension is the product of declared ragged
            # dimensions.  Every remaining dimension is represented directly
            # in the packed value tail and therefore must be uniform.
            if normalized_shapes:
                cls._pack_layout_from_declared_ragged_dims(normalized_shapes, normalized_ragged_dims)
            expected_packed_sizes = tuple(
                cls._packed_size_from_shape(shape, normalized_ragged_dims) for shape in normalized_shapes
            )
            if packed_sizes is not None and tuple(int(size) for size in packed_sizes) != expected_packed_sizes:
                raise ValueError(
                    "packed_sizes must equal the product of ragged dimensions for every element, "
                    f"got {packed_sizes} and expected {expected_packed_sizes}"
                )
            if normalized_shapes:
                expected_tail = tuple(normalized_shapes[0][dim] for dim in static_dims)
                if tuple(values.shape[1:]) != expected_tail:
                    raise ValueError(
                        "Packed values tail must match static dimensions in permutation order, "
                        f"got {tuple(values.shape[1:])} and expected {expected_tail}"
                    )

        if _is_fake_tensor(offsets) or _is_fake_tensor(shape_tensor):
            return

        for dim in static_dims:
            if batch_size and not bool((shape_tensor[:, dim] == values.size(1 + static_dims.index(dim))).all()):
                raise ValueError("Packed values tail must match static dimensions in permutation order")
        if bool((shape_tensor < 0).any()):
            raise ValueError("shape_tensor must be non-negative")
        if int(offsets[0].item()) != 0:
            raise ValueError("offsets must start at 0")
        deltas = offsets[1:] - offsets[:-1]
        if bool((deltas < 0).any()):
            raise ValueError("offsets must be monotonically non-decreasing")
        if not normalized_ragged_dims and bool((deltas != 1).any()):
            raise ValueError("Uniform packed layouts require one row per batch element")
        if packed_sizes is not None:
            delta_sizes = tuple(int(size) for size in deltas.tolist())
            normalized_packed_sizes = tuple(int(size) for size in packed_sizes)
            if delta_sizes != normalized_packed_sizes:
                raise ValueError(
                    "offset deltas must match packed_sizes exactly, " f"got {delta_sizes} and {normalized_packed_sizes}"
                )
        if packed_sizes is None and int(offsets[-1].item()) != int(values.shape[0]):
            raise ValueError(
                f"offsets[-1] must equal packed values length, got offsets[-1]={int(offsets[-1].item())} "
                f"and values.shape[0]={int(values.shape[0])}"
            )
        if ragged_offsets is not None and normalized_ragged_dims:
            expected_ragged_offsets = cls._build_explicit_ragged_offsets(
                shape_tensor,
                normalized_ragged_dims,
                dtype=offsets.dtype,
            )
            for level, (actual, expected) in enumerate(zip(ragged_offsets, expected_ragged_offsets)):
                if not torch.equal(actual, expected):
                    raise ValueError(f"ragged_offsets[{level}] does not match physical_shape")
            sample_leaf_offsets = ragged_offsets[0]
            for level_offsets in ragged_offsets[1:]:
                sample_leaf_offsets = level_offsets.index_select(0, sample_leaf_offsets.to(torch.long))
            if not torch.equal(sample_leaf_offsets.to(offsets.dtype), offsets):
                raise ValueError("ragged_offsets do not reproduce the packed sample offsets")
            if int(ragged_offsets[-1][-1].item()) != int(values.shape[0]):
                raise ValueError("Final ragged offsets must cover the packed values leading dimension")

    def _validate_metadata(self) -> None:
        r"""Validate the current packed storage and metadata."""
        type(self)._validate_packed_metadata(
            self.values(),
            self._offsets,
            self._physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims,
            logical_shape=self._logical_shape,
            batch_first=self.batch_first,
            packed_sizes=self._packed_sizes,
            element_shapes=self._element_shapes,
            ragged_offsets=self._persistent_ragged_offsets(),
        )

    @staticmethod
    def _coerce_batch_first(value: bool) -> bool:
        if not isinstance(value, bool):
            raise TypeError(f"batch_first must be a bool, got {type(value).__name__}")
        return value

    @staticmethod
    def _coerce_mask_value(value: bool) -> bool:
        if not isinstance(value, bool):
            raise TypeError(f"mask_value must be a bool, got {type(value).__name__}")
        return value

    @staticmethod
    def _coerce_padding_value(value: SupportsFloat) -> float:
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"padding_value must be float-convertible, got {type(value).__name__}") from exc

    def _set_runtime_config(
        self,
        *,
        batch_first: bool,
        padding_value: SupportsFloat,
        mask_value: bool,
    ) -> None:
        self._batch_first = type(self)._coerce_batch_first(batch_first)
        self._padding_value = type(self)._coerce_padding_value(padding_value)
        self._mask_value = type(self)._coerce_mask_value(mask_value)

    def _invalidate_transient_caches(self) -> None:
        r"""Drop all lazily materialized views derived from packed storage."""
        self._cached_storage = None
        self._cached_packed_projection = None
        self._cached_hierarchical_offsets = None
        self._cached_tensor_view = None
        self._cached_mask_view = None
        self._cached_packed_batch_indices = None
        self._cached_packed_local_indices = None
        self._cached_packed_offsets = None
        self._cached_element_sizes = None
        self._cached_ragged_level_offsets = None
        self._unflattened_autograd = False

    def _same_row_splits(self, other: NestedTensor) -> bool:
        r"""Return whether both wrappers address rows through the very same split tensors."""
        if self._offsets is not other._offsets:
            return False
        mine = self._persistent_ragged_offsets()
        theirs = other._persistent_ragged_offsets()
        if mine is None or theirs is None:
            # Inferred hierarchies are derived from the shape tensor as well.
            return mine is theirs and self._physical_shape is other._physical_shape
        return len(mine) == len(theirs) and all(lhs is rhs for lhs, rhs in zip(mine, theirs))

    def _share_offset_caches(self, result: NestedTensor) -> None:
        r"""Let ``result`` reuse this wrapper's derived-offset caches.

        Callers must have established :meth:`_same_row_splits`. The cached conversions depend
        only on the row-split tensors and their version counters; numerical and autograd views
        are never inherited. Missing dictionaries are created here so that every wrapper derived
        later fills and reads one shared cache instead of converting (and synchronising) again.
        """
        if _is_fake_tensor(self._offsets):
            return
        if self._cached_packed_offsets is None:
            self._cached_packed_offsets = {}
        if self._cached_ragged_level_offsets is None:
            self._cached_ragged_level_offsets = {}
        result._cached_hierarchical_offsets = self._cached_hierarchical_offsets
        result._cached_packed_offsets = self._cached_packed_offsets
        if self._physical_shape is result._physical_shape:
            if self._cached_element_sizes is None:
                self._cached_element_sizes = {}
            result._cached_element_sizes = self._cached_element_sizes
        result._cached_ragged_level_offsets = self._cached_ragged_level_offsets

    def _layout_state(self) -> tuple:
        r"""Return the metadata a storage-free layout wrapper is rebuilt from (see ``_PackedLikeAutograd``)."""
        splits = self._persistent_ragged_offsets()
        tensor_backed_compile = _is_compiling() and splits is not None
        with torch._C.DisableTorchFunctionSubclass():
            logical_strides = self.stride()
        return (
            type(self),
            self._offsets,
            self._physical_shape,
            self._permutation,
            self._ragged_dims if self._ragged_dims_explicit else None,
            self._logical_shape,
            self.batch_first,
            self.padding_value,
            self.mask_value,
            splits,
            None if tensor_backed_compile else self._packed_sizes,
            None if tensor_backed_compile else self._element_shapes,
            getattr(self, "_compile_ragged_extents", None),
            (self._cache_version(self._physical_shape), True) if self._exact_ragged_maxima else False,
            logical_strides,
        )

    @staticmethod
    def _layout_from_state(
        state: tuple, like: Tensor, packed_shape: torch.Size | None = None, *, logical_offset=0
    ) -> NestedTensor:
        r"""Wrap fresh values in saved geometry, or create a metadata-only reference of the requested shape."""
        (
            cls,
            offsets,
            shape_tensor,
            permutation,
            ragged_dims,
            logical_shape,
            batch_first,
            padding,
            mask,
            splits,
            packed_sizes,
            element_shapes,
            ragged_extents,
            exact_ragged_maxima,
            logical_strides,
        ) = state
        if exact_ragged_maxima is not False and exact_ragged_maxima is not True:
            version, exact = exact_ragged_maxima
            exact_ragged_maxima = exact and cls._cache_version(shape_tensor) == version
        if (
            packed_shape is None
            and cls is NestedTensor
            and type(like) is Tensor
            and not (_is_fake_tensor(offsets) or _is_fake_tensor(shape_tensor))
            and not (
                _is_compiling()
                or _get_current_dispatch_mode() is not None
                or torch._C._are_functorch_transforms_active()
            )
        ):
            rank = shape_tensor.size(1) - max(like.dim() - 1, 0)
            result = cls._compiled_packed_constructor(
                like,
                offsets,
                shape_tensor,
                logical_shape,
                permutation,
                permutation[:rank] if ragged_dims is None else ragged_dims,
                ragged_dims is not None,
                batch_first,
                padding,
                mask,
                _is_pinned(like),
                packed_sizes,
                element_shapes,
                splits,
                logical_strides,
                logical_offset,
            )
            if ragged_extents is not None:
                result._ragged_extents = ragged_extents
            result._exact_ragged_maxima = exact_ragged_maxima
            return result
        result = cls._from_packed_raw(
            like if packed_shape is None else like.new_empty(()).expand(packed_shape),
            offsets,
            shape_tensor,
            permutation=permutation,
            ragged_dims=ragged_dims,
            batch_first=batch_first,
            padding_value=padding,
            mask_value=mask,
            outer_size=logical_shape,
            ragged_offsets=splits,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            validate=False,
            mark_dynamic=False,
            logical_strides=logical_strides,
            logical_offset=logical_offset,
        )
        if ragged_extents is not None:
            result._ragged_extents = ragged_extents
        result._exact_ragged_maxima = exact_ragged_maxima
        return result

    def _mark_tensor_backed_dynamic_dims(self, *, mark_values: bool = True) -> None:
        r"""Mark packed and logical ragged extents dynamic without guarded user state.

        Factories and eager operator results retain these hints before entering a compiled
        region. Automatic dynamic shapes alone can duck-size an unmarked ragged extent with
        an unrelated, equally sized metadata dimension and then specialize both. Operators
        already inside a compiled region preserve their symbolic extents without remarking.
        """
        ragged_offsets = self._persistent_ragged_offsets()
        if ragged_offsets is None:
            return

        # Go through the public marker rather than writing the private attribute behind it, so
        # the mark keeps working if PyTorch renames its bookkeeping. This is the same call
        # torch's own jagged NestedTensor makes for its ragged dim: a hint that a dimension may
        # vary, which lets a NestedTensor cross a graph boundary without specializing its ragged
        # or packed extent. The stricter `mark_dynamic` is wrong here because it asserts the
        # dimension really is dynamic, and layouts whose ragged extent is fixed would fail it.
        from torch._dynamo import maybe_mark_dynamic

        # The marker only inspects wrapper metadata and annotates dimensions.
        # Avoid routing its native Tensor descriptors through our generic
        # __torch_function__ fallback repeatedly. Our Python dim()/size()
        # methods still report the exact logical shape inside this context.
        with torch._C.DisableTorchFunctionSubclass():
            for physical_dim in self._ragged_dims:
                logical_dim = physical_dim + 1 if self.batch_first or physical_dim > 0 else physical_dim
                maybe_mark_dynamic(self, logical_dim)
            if mark_values:
                maybe_mark_dynamic(self.values(), 0)
            for level_offsets in ragged_offsets:
                maybe_mark_dynamic(level_offsets, 0)

    def _inherit_tensor_backed_dynamic_dims(self, source: NestedTensor) -> None:
        r"""Carry factory dynamism onto a fresh eager operator result before attaching autograd."""
        ragged_offsets = self._persistent_ragged_offsets()
        if ragged_offsets is None:
            return
        source_attrs = vars(source)
        if (
            type(self) is not NestedTensor
            or type(self._packed_values) is not Tensor
            or _get_current_dispatch_mode() is not None
            or _is_fake_tensor(self._offsets)
            or _is_fake_tensor(self._physical_shape)
            or not isinstance(source_attrs.get("_dynamo_weak_dynamic_indices"), set)
            or source_attrs.get("_has_dynamo_dim_marking") is not True
        ):
            self._mark_tensor_backed_dynamic_dims()
            return

        # maybe_mark_dynamic installed these annotations on the source factory result.
        # Propagate its weak-mark protocol, remapping logical axes and owning a fresh set.
        # Recalling the public marker on a wrapper repeatedly flattens all its children;
        # plain packed/offset tensors below do not have that overhead. Missing weak-mark
        # metadata and tensor subclasses retain the public path above.
        self._dynamo_weak_dynamic_indices = {
            dim + 1 if self.batch_first or dim > 0 else dim for dim in self._ragged_dims
        }
        self._has_dynamo_dim_marking = True
        from torch._dynamo import maybe_mark_dynamic

        # This wrapper is still private: querying its raw child's metadata cannot add an
        # unused projection to a checkpoint's saved-tensor sequence.
        maybe_mark_dynamic(self._packed_values, 0)
        for level_offsets in ragged_offsets:
            maybe_mark_dynamic(level_offsets, 0)
        # The public wrapper marker also annotates children with the same rank. For 1-D
        # elements this includes the 2-D physical shape table.
        if len(self._logical_shape) == self._physical_shape.dim():
            for dim in self._dynamo_weak_dynamic_indices:
                maybe_mark_dynamic(self._physical_shape, dim)

    def _shape_cache_token(self) -> tuple[int, ...] | None:
        r"""Return a token only for real metadata with observable mutations."""
        from torch._subclasses.fake_tensor import FakeTensor

        splits = self._persistent_ragged_offsets()
        metadata = (self._offsets, self._physical_shape)
        if splits is not None and not (len(splits) == 1 and splits[0] is self._offsets):
            metadata += splits
        if any(isinstance(tensor, FakeTensor) or tensor.is_inference() for tensor in metadata):
            return None
        return tuple(self._cache_version(tensor) for tensor in metadata)

    @property
    def _exact_ragged_maxima(self) -> bool:
        r"""Whether retained ragged extents are proven current sample maxima."""
        metadata = getattr(self, "_physical_shape", None)
        if metadata is None or metadata.is_inference():
            return False
        version = self._cache_version(metadata)
        proof = getattr(self, "_ragged_maxima_proof", None)
        if proof is not None and proof[0] is metadata and proof[1] == version:
            return proof[2]
        if (
            torch.compiler.is_dynamo_compiling()
            or type(metadata) is not Tensor
            or metadata.device.type != "cpu"
            or metadata.dim() != 2
            or metadata.dtype.is_floating_point
            or metadata.dtype.is_complex
            or metadata.dtype == torch.bool
            or torch._is_functional_tensor(metadata)
            or torch._C._functorch.is_functorch_wrapped_tensor(metadata)
            or not hasattr(self, "_logical_shape")
            or not hasattr(self, "_ragged_dims")
        ):
            return False
        retained = self._max_physical_dims()
        axes = self._ragged_dims
        if any(axis >= len(retained) or not isinstance(retained[axis], int) for axis in axes):
            return False
        # Formal eager admission can read canonical CPU metadata directly,
        # including while converting a real wrapper into FakeTensor. Cache
        # both outcomes so construction and validation choices do not affect
        # which native shape expressions compilation can retain.
        shapes = metadata.tolist()
        exact = all(retained[axis] == max((shape[axis] for shape in shapes), default=0) for axis in axes)
        self._ragged_maxima_proof = (metadata, version, exact)
        return exact

    @_exact_ragged_maxima.setter
    def _exact_ragged_maxima(self, exact: bool) -> None:
        if not exact:
            self._ragged_maxima_proof = None
        else:
            metadata = self._physical_shape
            self._ragged_maxima_proof = (
                (metadata, self._cache_version(metadata), True) if not metadata.is_inference() else None
            )

    @staticmethod
    def _cache_version(tensor: Tensor) -> int:
        try:
            return int(tensor._version)
        except RuntimeError as exc:
            if "Inference tensors do not track version counter" not in str(exc):
                raise
            return id(tensor)

    @staticmethod
    def _offset_conversion_device_key(device: torch.device) -> str | None:
        r"""Return an unambiguous per-device cache key for derived offsets.

        An index-less non-CPU device follows PyTorch's current-device semantics.
        Its concrete target can therefore change between calls, so it must not
        participate in the conversion cache.  CPU has no per-process current
        index and remains safely cacheable.
        """
        if device.type != "cpu" and device.index is None:
            return None
        return str(device)

    def _metadata_cache_token(self) -> tuple[int, ...] | None:
        r"""Cache only real metadata whose mutations have observable version counters.

        Dispatch modes must observe derived tensors themselves; in particular, a FakeTensor
        must neither read an eager tensor from nor write a fake tensor into the shared
        eager cache. Inference metadata can legally change in inference mode without
        changing a version counter, so results derived from it cannot be cached.
        """
        if _is_compiling() or _get_current_dispatch_mode() is not None or torch._C._are_functorch_transforms_active():
            return None
        return self._shape_cache_token()

    @staticmethod
    def _convert_offsets(offsets: Tensor, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        r"""Create reusable structural metadata independently of inference mode.

        Integer offsets can become saved tensors in an ordinary autograd operation.
        A conversion warmed in inference mode must therefore still be safe to reuse
        later outside it, including during CUDA graph capture.
        """
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False):
                return offsets.to(device=device, dtype=dtype)
        return offsets.to(device=device, dtype=dtype)

    @classmethod
    def from_packed(
        cls,
        values: Tensor,
        offsets: Tensor,
        shape_tensor: Tensor,
        *,
        permutation: tuple[int, ...] | None = None,
        ragged_dims: tuple[int, ...] | None = None,
        batch_first: bool = True,
        padding_value: float = 0.0,
        mask_value: bool = False,
        pin_memory: bool = False,
        outer_size: torch.Size | tuple | None = None,
        packed_sizes: tuple[int, ...] | None = None,
        element_shapes: tuple[tuple[int, ...], ...] | None = None,
        ragged_offsets: tuple[Tensor, ...] | None = None,
        validate: bool = True,
        materialize_python_metadata: bool = True,
        mark_dynamic: bool = True,
        mark_values_dynamic: bool = True,
    ) -> Self:
        r"""Construct a NestedTensor sharing packed storage and its autograd history.

        Inference-mode metadata is normalized to versioned CPU tensors; use
        :meth:`packed_offsets` and :meth:`element_sizes` to mutate the canonical layout.

        ``mark_dynamic`` hints Dynamo that the ragged extents may vary. Public factories and
        eager operator results need it; operator intermediates already inside a compiled
        region pass ``False`` (see :meth:`_mark_tensor_backed_dynamic_dims`).
        """
        values = cls._maybe_pin_values(values, pin_memory)
        needs_bridge = _is_compiling() or _needs_packed_bridge(values)
        result = cls._from_packed_raw(
            values.detach() if needs_bridge else values,
            offsets,
            shape_tensor,
            permutation=permutation,
            ragged_dims=ragged_dims,
            batch_first=batch_first,
            padding_value=padding_value,
            mask_value=mask_value,
            pin_memory=pin_memory,
            outer_size=outer_size,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            ragged_offsets=ragged_offsets,
            validate=validate,
            materialize_python_metadata=materialize_python_metadata,
            mark_dynamic=False,
            mark_values_dynamic=mark_values_dynamic,
        )
        if needs_bridge:
            result = result._packed_like_unchecked(values)
        if mark_dynamic:
            result._mark_tensor_backed_dynamic_dims(mark_values=mark_values_dynamic)
        return result

    @classmethod
    def _from_packed_raw(
        cls,
        values: Tensor,
        offsets: Tensor,
        shape_tensor: Tensor,
        *,
        permutation: tuple[int, ...] | None = None,
        ragged_dims: tuple[int, ...] | None = None,
        batch_first: bool = True,
        padding_value: float = 0.0,
        mask_value: bool = False,
        pin_memory: bool = False,
        outer_size: torch.Size | tuple | None = None,
        packed_sizes: tuple[int, ...] | None = None,
        element_shapes: tuple[tuple[int, ...], ...] | None = None,
        ragged_offsets: tuple[Tensor, ...] | None = None,
        validate: bool = True,
        materialize_python_metadata: bool = True,
        mark_dynamic: bool = True,
        mark_values_dynamic: bool = True,
        logical_strides: tuple[int, ...] | None = None,
        logical_offset: int = 0,
    ) -> Self:
        r"""Build complete geometry without attaching a packed autograd edge."""
        # offsets and shape_tensor MUST live on CPU to avoid implicit CUDA syncs
        # when handlers call .item() / .tolist() on them.
        if offsets.device.type != "cpu":
            raise ValueError(f"offsets must be on CPU, got {offsets.device}")
        if shape_tensor.device.type != "cpu":
            raise ValueError(f"shape_tensor must be on CPU, got {shape_tensor.device}")

        compiling = _is_compiling()
        offsets = _transform_metadata(offsets)
        shape_tensor = _transform_metadata(shape_tensor)
        if validate and compiling:
            _compile_unsupported("NestedTensor.from_packed", "metadata validation is eager-only")
        if outer_size is not None:
            logical_shape = torch.Size(outer_size)
        elif compiling:
            _compile_unsupported("NestedTensor.from_packed", "outer_size must be provided for compile-safe rebuilds")
        else:
            logical_shape = cls._logical_shape_from_physical_shape(shape_tensor, offsets, batch_first)
        # An omitted permutation is resolved to ``ragged_dims`` followed by the static dims, which
        # is tensor-backed by construction; an omitted ``ragged_dims`` is inferred below and then
        # declared, so its layout is tensor-backed as well unless it turns out to be empty.
        tensor_backed_layout = ragged_dims is None or (
            permutation is None or cls._is_tensor_backed_layout(permutation, ragged_dims)
        )
        if tensor_backed_layout:
            # A tensor-backed layout is completely described by its metadata tensors; the
            # per-element Python shape caches stay off it in eager exactly as under compile.
            materialize_python_metadata = False
        if packed_sizes is None and materialize_python_metadata and not _is_fake_tensor(offsets):
            packed_sizes = tuple(int(size) for size in (offsets[1:] - offsets[:-1]).tolist())
        if element_shapes is None and materialize_python_metadata and not _is_fake_tensor(shape_tensor):
            element_shapes = tuple(cls._trim_shape(shape) for shape in shape_tensor.tolist())

        physical_rank = int(shape_tensor.size(1))
        batch_dim = 0 if batch_first or len(logical_shape) == 1 else 1
        batch_size = logical_shape[batch_dim]
        # Declared extents keep metadata dimensions consistently literal or symbolic
        # across AOT's fake and joint passes, without replacing canonical aliases.
        if (
            offsets.dim() == 1
            and isinstance(offsets.shape[0], torch.SymInt)
            and not isinstance(batch_size, torch.SymInt)
        ):
            offsets = offsets.view(batch_size + 1)
        if shape_tensor.dim() == 2 and any(
            isinstance(actual, torch.SymInt) and not isinstance(expected, torch.SymInt)
            for actual, expected in zip(shape_tensor.shape, (batch_size, physical_rank))
        ):
            shape_tensor = shape_tensor.view(batch_size, physical_rank)
        if permutation is None:
            if ragged_dims is None:
                resolved_permutation = cls._permutation_from_physical_shape(shape_tensor, element_shapes)
            else:
                resolved_ragged_dims = cls._normalize_ragged_dims(ragged_dims, physical_rank)
                resolved_permutation = resolved_ragged_dims + tuple(
                    dim for dim in range(physical_rank) if dim not in resolved_ragged_dims
                )
        else:
            resolved_permutation = tuple(int(dim) for dim in permutation)
        resolved_ragged_dims = cls._ragged_dims_from_packed_layout(
            values,
            physical_rank,
            resolved_permutation,
            ragged_dims,
        )
        if outer_size is None and shape_tensor.size(0) == 0:
            physical_sizes = [0] * physical_rank
            for packed_dim, physical_dim in enumerate(resolved_permutation[len(resolved_ragged_dims) :], 1):
                physical_sizes[physical_dim] = values.size(packed_dim)
            physical_sizes.insert(0 if batch_first or physical_rank == 0 else 1, 0)
            logical_shape = torch.Size(physical_sizes)
        # An inferred layout is declared once resolved (see ``__new__``).
        ragged_dims_explicit = ragged_dims is not None or bool(resolved_ragged_dims)
        resolved_ragged_offsets = cls._resolve_persistent_ragged_offsets(
            offsets,
            shape_tensor,
            permutation=resolved_permutation,
            ragged_dims=resolved_ragged_dims if ragged_dims_explicit else None,
            ragged_offsets=ragged_offsets,
            element_shapes=element_shapes,
        )
        # The caller's Python metadata still validates the rebuild below; only the stored
        # wrapper drops it for a tensor-backed layout.
        stored_packed_sizes: tuple[int, ...] | None = packed_sizes
        stored_element_shapes: tuple[tuple[int, ...], ...] | None = element_shapes
        if resolved_ragged_offsets is not None:
            # Standalone FakeTensor execution keeps them: fake values leave no other source of sizes.
            if resolved_ragged_dims and not compiling and not _is_fake_tensor(values):
                stored_packed_sizes = None
                stored_element_shapes = None
        elif compiling and physical_rank > 0 and (packed_sizes is None or element_shapes is None):
            _compile_unsupported(
                "NestedTensor.from_packed",
                "per-element Python metadata may be omitted only for a tensor-backed layout",
            )

        if (
            not compiling
            and _is_fake_tensor(values)
            and not (_is_fake_tensor(offsets) and _is_fake_tensor(shape_tensor))
        ):
            from torch._subclasses.fake_tensor import maybe_get_fake_mode

            fake_mode = maybe_get_fake_mode(values)
            if fake_mode is not None:
                # Standalone FakeTensor execution has no shape environment to express
                # data-dependent sizes, so the concrete row splits read here before the
                # conversion stay on the wrapper as Python metadata.
                if not _is_fake_tensor(offsets):
                    if stored_packed_sizes is None:
                        # ``tolist`` reads memory directly; a sliced difference would dispatch a
                        # real tensor through the active fake mode.
                        splits = offsets.tolist()
                        stored_packed_sizes = tuple(int(end - start) for start, end in zip(splits[:-1], splits[1:]))
                    offsets = fake_mode.from_tensor(offsets, static_shapes=True, trace=False)
                if not _is_fake_tensor(shape_tensor):
                    if stored_element_shapes is None:
                        rows = shape_tensor.tolist()
                        stored_element_shapes = (
                            tuple(tuple(int(size) for size in row) for row in rows)
                            if resolved_ragged_offsets is not None
                            else tuple(cls._trim_shape(row) for row in rows)
                        )
                    shape_tensor = fake_mode.from_tensor(shape_tensor, static_shapes=True, trace=False)
                if resolved_ragged_offsets is not None:
                    if len(resolved_ragged_offsets) == 1:
                        resolved_ragged_offsets = (offsets,)
                    else:
                        resolved_ragged_offsets = tuple(
                            (
                                level_offsets
                                if _is_fake_tensor(level_offsets)
                                else fake_mode.from_tensor(level_offsets, static_shapes=True, trace=False)
                            )
                            for level_offsets in resolved_ragged_offsets
                        )

        values = cls._maybe_pin_values(values, pin_memory)
        result = cls._compiled_packed_constructor(
            values,
            offsets,
            shape_tensor,
            logical_shape,
            resolved_permutation,
            resolved_ragged_dims,
            ragged_dims_explicit,
            bool(batch_first),
            float(padding_value),
            bool(mask_value),
            bool(pin_memory and _is_pinned(values)),
            stored_packed_sizes,
            stored_element_shapes,
            resolved_ragged_offsets,
            logical_strides,
            logical_offset,
        )
        if mark_dynamic:
            result._mark_tensor_backed_dynamic_dims(mark_values=mark_values_dynamic)
        if validate:
            cls._validate_packed_metadata(
                result.values(),
                result._offsets,
                result._physical_shape,
                permutation=result._permutation,
                ragged_dims=result._ragged_dims,
                logical_shape=result._logical_shape,
                batch_first=result.batch_first,
                packed_sizes=packed_sizes,
                element_shapes=element_shapes,
                ragged_offsets=resolved_ragged_offsets,
            )
        result._exact_ragged_maxima = outer_size is None
        return result

    # ------------------------------------------------------------------
    # torch.compile support
    # ------------------------------------------------------------------

    @staticmethod
    def _tensor_metadata_for_caching(tensor: Tensor) -> tuple[Any, ...]:
        r"""Return tensor metadata, including hints for hidden symbolic dimensions.

        AOT's cache guards top-level symbolic inputs without recursively guarding
        wrapper children. A backend can specialize a child's symbolic dimension
        while lowering its backward, so the expression alone is insufficient to
        identify that specialization on the next lookup. Preserve each backed
        symbol with its existing guarding hint without creating a new guard.
        Unbacked dimensions retain their expression and no hint. Tensor contents
        and storage addresses never participate in the key.
        """

        def dimension(value: int | torch.SymInt) -> int | tuple[str, str, int | None]:
            if isinstance(value, torch.SymInt):
                hint = value.node.hint
                return "SymInt", str(value), hint if type(hint) is int else None
            return value

        return (
            str(tensor.dtype),
            tensor.device.type,
            tensor.device.index,
            str(tensor.layout),
            tuple(dimension(size) for size in tensor.shape),
            tuple(dimension(stride) for stride in tensor.stride()),
            dimension(tensor.storage_offset()),
            bool(tensor.requires_grad),
            bool(tensor.is_conj()),
            bool(tensor.is_neg()),
            bool(tensor.is_inference()),
        )

    def _stable_hash_for_caching(self) -> str:
        r"""Identify an AOTAutograd cache entry by wrapper and child metadata.

        Offsets and row-split contents are excluded, so layouts with equal tensor
        metadata can share a cache entry even when sample partitions differ.
        Hidden symbolic dimensions include their backed hints to distinguish
        backend specializations when Dynamo retraces. Already compiled dynamic
        graphs continue to run directly without another AOT cache lookup.
        Legacy Python shape tuples remain part of their static flatten context.
        """
        inner_tensor_names, context = self.__tensor_flatten__()
        tensor_metadata = type(self)._tensor_metadata_for_caching
        payload = (
            "danling.NestedTensor.aot_autograd",
            type(self).__module__,
            type(self).__qualname__,
            tensor_metadata(self),
            tuple((name, tensor_metadata(getattr(self, name))) for name in inner_tensor_names),
            tuple(context.items()),
        )
        return hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=16).hexdigest()

    def _new_ragged_extents(self) -> Tensor:
        r"""Bind every current ragged-axis maximum in one zero-storage child."""
        physical = self._max_physical_dims()
        extents = self._offsets.new_empty((0, *(physical[axis] for axis in self._ragged_dims)))
        if not _is_compiling() and not _is_fake_tensor(extents):
            from torch._dynamo import maybe_mark_dynamic

            # Flattened children are symbolized independently of the outer wrapper.
            for index in range(1, extents.dim()):
                maybe_mark_dynamic(extents, index)
        return extents

    @property
    def _ragged_extents(self) -> Tensor:
        r"""Return the optional child for the current ordered ragged-axis maxima."""
        return self._compile_ragged_extents

    @_ragged_extents.setter
    def _ragged_extents(self, binding: Tensor) -> None:
        (binding,) = _admit_layout_tensors((binding,))
        torch._check(binding.dim() == len(self._ragged_dims) + 1)
        torch._check(binding.shape[0] == 0)
        physical = self._max_physical_dims()
        for index, axis in enumerate(self._ragged_dims, start=1):
            torch._check(binding.shape[index] == physical[axis])
        self._compile_ragged_extents = binding

    def _refresh_packed_shape(self):
        r"""Create the formal shape child in its completed owner's tensor domain."""
        from torch._subclasses.functional_tensor import mb_unwrap_functional_tensor
        from torch.utils._python_dispatch import _detect_infra_mode

        values = self._packed_values
        factory = self._offsets
        while torch._C._functorch.is_functorch_wrapped_tensor(factory):
            factory = torch._C._functorch.get_unwrapped(factory)
        if _detect_infra_mode(torch._C._TorchDispatchModeKey.FUNCTIONAL) is None:
            factory = mb_unwrap_functional_tensor(factory)
        with torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext():
            binding = factory.new_empty_strided((0, *values.shape), (0,) * (values.dim() + 1))
            # The native factory already constructs this exact geometry. Keep
            # validation in the setter for externally supplied ABI children.
            self._packed_shape_binding = _PackedShape(binding)

    @property
    def _packed_shape(self):
        r"""Return owned geometry without allocating during framework inspection."""
        return self._packed_shape_binding

    @_packed_shape.setter
    def _packed_shape(self, binding):
        values = self._packed_values
        torch._check(binding.dim() == values.dim() + 1)
        torch._check(binding.shape[0] == 0)
        for actual, expected in zip(binding.shape[1:], values.shape):
            torch._check(actual == expected)
        self._packed_shape_binding = binding

    def __tensor_flatten__(self):
        if self._is_pytree_placeholder:
            return ["_flatten_sentinel"], {"transform_placeholder": self._transform_leaf}
        encoded_view_ops = _ensure_view_serialized(self)
        # During tracing, wrapper instances can be inspected while being built.
        # Only expose tensor attrs that already exist so Dynamo/FakeTensor can
        # inspect partially constructed wrapper subclasses safely.
        instance_attrs = vars(self)
        inner_tensors = [name for name in ("_offsets", "_physical_shape") if name in instance_attrs]
        if "_compile_ragged_extents" in instance_attrs:
            inner_tensors.append("_ragged_extents")
        view_bindings = self._view_bindings()
        inner_tensors.extend(f"{self._VIEW_BINDING_PREFIX}{index}" for index in range(len(view_bindings)))
        # One numerical child participates in the formal subclass protocol.
        # Projection into the public wrapper is an eager autograd operation,
        # not part of tensor flattening.
        if "_packed_values" in instance_attrs:
            if "_packed_shape_binding" in instance_attrs:
                inner_tensors.append("_packed_shape")
            inner_tensors.append("_packed_values")
        if not inner_tensors:
            inner_tensors = ["_flatten_sentinel"]
        permutation = getattr(self, "_permutation", ())
        ragged_dims = getattr(self, "_ragged_dims", ()) if getattr(self, "_ragged_dims_explicit", False) else None
        ragged_offsets = self._persistent_ragged_offsets() if "_offsets" in instance_attrs else None
        if ragged_offsets is not None and len(ragged_offsets) > 1:
            inner_tensors.extend(type(self)._ragged_offset_names(len(ragged_offsets)))
        tensor_backed_layout = ragged_offsets is not None
        packed_sizes = None if tensor_backed_layout else getattr(self, "_packed_sizes", ())
        element_shapes = None if tensor_backed_layout else getattr(self, "_element_shapes", ())
        if tensor_backed_layout and not _is_compiling():
            from torch._subclasses.fake_tensor import FakeTensorMode

            mode = _get_current_dispatch_mode()
            if isinstance(mode, FakeTensorMode) and mode.shape_env is None:
                # Standalone FakeTensor cannot represent a new data-derived
                # packed extent. Read the original CPU metadata before fake
                # conversion and keep it only in that conversion's context.
                packed_sizes = getattr(self, "_packed_sizes", None)
                element_shapes = getattr(self, "_element_shapes", None)
                if packed_sizes is None and not _is_fake_tensor(self._offsets):
                    splits = self._offsets.tolist()
                    packed_sizes = tuple(end - start for start, end in zip(splits[:-1], splits[1:]))
                if (
                    element_shapes is None
                    and "_physical_shape" in instance_attrs
                    and not _is_fake_tensor(self._physical_shape)
                ):
                    element_shapes = tuple(tuple(row) for row in self._physical_shape.tolist())
        return inner_tensors, {
            "requires_grad": self.requires_grad,
            "is_aot_tangent": vars(self).get("_is_aot_tangent", False),
            "gathered_subset": self._gathered_subset,
            "view_ops": encoded_view_ops,
            "view_binding_count": len(view_bindings),
            "view_offset_binding": vars(self).get("_view_offset_binding"),
            "view_output_geometry": vars(self).get("_view_output_geometry"),
            "has_ragged_extents": "_compile_ragged_extents" in instance_attrs,
            "exact_ragged_maxima": self._exact_ragged_maxima,
            "batch_first": getattr(self, "batch_first", True),
            "padding_value": getattr(self, "padding_value", 0.0),
            "mask_value": getattr(self, "mask_value", False),
            "pin_memory": getattr(self, "_pin_memory", False),
            "packed_sizes": packed_sizes,
            "element_shapes": element_shapes,
            "permutation": permutation,
            "ragged_dims": ragged_dims,
        }

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, ctx, outer_size, outer_stride):
        if "transform_placeholder" in ctx:
            sentinel = inner_tensors["_flatten_sentinel"]
            result = torch.Tensor._make_wrapper_subclass(
                cls, outer_size, strides=outer_stride, dtype=sentinel.dtype, device=sentinel.device
            )
            object.__setattr__(result, "_is_pytree_placeholder", True)
            object.__setattr__(result, "_transform_leaf", ctx["transform_placeholder"])
            object.__setattr__(result, "_flatten_sentinel", sentinel)
            return result
        inner_tensors = _admit_layout_children(inner_tensors)
        values = inner_tensors.get("_packed_values", inner_tensors.get("_flatten_sentinel"))
        if values is None:
            raise RuntimeError("NestedTensor requires packed values during tensor unflatten.")
        from torch._subclasses.fake_tensor import FakeTensor
        from torch._subclasses.functional_tensor import FunctionalTensor

        native_rebuild = bool(ctx.get("view_ops")) and not (
            isinstance(values, (FakeTensor, FunctionalTensor))
            or torch._C._functorch.is_functorch_wrapped_tensor(values)
        )
        metadata_values = values.detach() if native_rebuild else values
        ctx = dict(ctx)
        wrapper_requires_grad = bool(ctx.pop("requires_grad", values.requires_grad))
        is_aot_tangent = bool(ctx.pop("is_aot_tangent", False))
        gathered_subset = ctx.pop("gathered_subset", False)
        encoded_view_ops = ctx.pop("view_ops", ())
        view_binding_count = ctx.pop("view_binding_count", 0)
        view_bindings = tuple(
            inner_tensors[f"{cls._VIEW_BINDING_PREFIX}{index}"] for index in range(view_binding_count)
        )
        view_offset_binding = ctx.pop("view_offset_binding", None)
        view_output_geometry = ctx.pop("view_output_geometry", None)
        view_ops = _decode_view_records(encoded_view_ops, view_bindings)
        if view_output_geometry is None:
            view_current_geometry = None
        else:
            size_refs, stride_refs, offset_ref = view_output_geometry
            view_current_geometry = (
                tuple(_view_binding_value(view_bindings, ref) for ref in size_refs),
                tuple(_view_binding_value(view_bindings, ref) for ref in stride_refs),
                _view_binding_value(view_bindings, offset_ref),
            )
        has_ragged_extents = ctx.pop("has_ragged_extents", False)
        exact_ragged_maxima = ctx.pop("exact_ragged_maxima", False)
        if has_ragged_extents != ("_ragged_extents" in inner_tensors):
            raise RuntimeError("NestedTensor ragged-extent child must match its tensor metadata schema")
        logical_offset = (
            _view_binding_value(view_bindings, view_offset_binding) if view_offset_binding is not None else 0
        )

        offsets = inner_tensors.get("_offsets")
        shape_tensor = inner_tensors.get("_physical_shape")
        if offsets is not None and shape_tensor is not None:
            outer = tuple(outer_size)
            strides = tuple(outer_stride)
            batch_dim = 0 if ctx.get("batch_first", True) or len(outer) == 1 else 1
            # These are identities of the layout, including when its extents
            # are symbolic. Keep their constraints through AOT reconstruction.
            torch._check(
                offsets.numel() == shape_tensor.shape[0] + 1,
                lambda: "NestedTensor offsets must have one more entry than the batch size",
            )
            torch._check(
                outer[batch_dim] == shape_tensor.shape[0],
                lambda: "NestedTensor outer batch axis must match its element shapes",
            )
            max_length_binding = inner_tensors.get("_ragged_extents")
            preserve_tensor_metadata = (
                cls._is_tensor_backed_layout(ctx.get("permutation"), ctx.get("ragged_dims"))
                and ctx.get("packed_sizes") is None
                and ctx.get("element_shapes") is None
            )
            ragged_rank = len(ctx.get("ragged_dims") or ())
            if preserve_tensor_metadata and ragged_rank > 1:
                names = cls._ragged_offset_names(ragged_rank)
                missing = tuple(name for name in names if name not in inner_tensors)
                if missing:
                    raise RuntimeError(
                        "NestedTensor tensor-backed multi-ragged unflatten is missing row-split children: "
                        + ", ".join(missing)
                    )
                ragged_offsets = tuple(inner_tensors[name] for name in names)
            elif preserve_tensor_metadata and ragged_rank == 1:
                ragged_offsets = (offsets,)
            elif (
                ragged_rank > 1
                and cls._is_tensor_backed_layout(ctx.get("permutation"), ctx.get("ragged_dims"))
                and all(name in inner_tensors for name in cls._ragged_offset_names(ragged_rank))
            ):
                # Standalone fake geometry adds Python shape caches, but its
                # supplied row-split children still own the same topology.
                ragged_offsets = tuple(inner_tensors[name] for name in cls._ragged_offset_names(ragged_rank))
            else:
                ragged_offsets = None
            if native_rebuild:
                state = (
                    cls,
                    offsets,
                    shape_tensor,
                    ctx["permutation"],
                    ctx["ragged_dims"],
                    torch.Size(outer),
                    ctx["batch_first"],
                    ctx["padding_value"],
                    ctx["mask_value"],
                    ragged_offsets,
                    ctx["packed_sizes"],
                    ctx["element_shapes"],
                    inner_tensors.get("_ragged_extents"),
                    exact_ragged_maxima,
                    strides,
                )
                result = NestedTensor._layout_from_state(state, metadata_values, logical_offset=logical_offset)
                result._pin_memory = ctx["pin_memory"]
            else:
                result = cls._from_packed_raw(
                    metadata_values,
                    offsets,
                    shape_tensor,
                    outer_size=outer,
                    validate=False,
                    materialize_python_metadata=not preserve_tensor_metadata,
                    ragged_offsets=ragged_offsets,
                    logical_strides=strides,
                    logical_offset=logical_offset,
                    **ctx,
                )
            result._packed_values = values
            result._exact_ragged_maxima = exact_ragged_maxima
            if not native_rebuild and torch.Tensor.requires_grad.__get__(result) != wrapper_requires_grad:
                torch.Tensor.requires_grad.__set__(result, wrapper_requires_grad)
            if max_length_binding is not None:
                result._ragged_extents = max_length_binding
            result._is_aot_tangent = is_aot_tangent
            result._gathered_subset = gathered_subset
            result._unflattened_autograd = True
            if "_packed_shape" in inner_tensors:
                result._packed_shape = inner_tensors["_packed_shape"]
            result._set_view_bindings(view_bindings)
            result._view_offset_binding = view_offset_binding
            result._view_output_geometry = view_output_geometry
            result._view_ops = view_ops
            result._view_current_geometry = view_current_geometry
            result._view_encoding = view_ops, view_current_geometry, encoded_view_ops
            return _replay_view_ops(result, view_ops, wrapper_requires_grad)

        result = torch.Tensor._make_wrapper_subclass(
            cls,
            torch.Size(outer_size),
            strides=outer_stride,
            storage_offset=logical_offset if outer_stride is not None else None,
            dtype=values.dtype,
            device=values.device,
            requires_grad=wrapper_requires_grad,
        )
        result._packed_values = values
        if offsets is not None:
            result._offsets = offsets
        if shape_tensor is not None:
            result._physical_shape = shape_tensor
        result._logical_shape = torch.Size(outer_size)
        result._set_runtime_config(
            batch_first=ctx["batch_first"],
            padding_value=ctx["padding_value"],
            mask_value=ctx["mask_value"],
        )
        result._pin_memory = ctx["pin_memory"]
        result._packed_sizes = ctx["packed_sizes"]
        result._element_shapes = ctx["element_shapes"]
        result._permutation = tuple(int(dim) for dim in ctx["permutation"])
        declared_ragged_dims = ctx.get("ragged_dims")
        result._ragged_dims = cls._ragged_dims_from_packed_layout(
            values,
            len(result._permutation),
            result._permutation,
            declared_ragged_dims,
        )
        result._ragged_dims_explicit = declared_ragged_dims is not None or bool(result._ragged_dims)
        ragged_rank = len(result._ragged_dims)
        names = cls._ragged_offset_names(ragged_rank)
        ragged_offsets = tuple(inner_tensors[name] for name in names if name in inner_tensors)
        if ragged_rank == 1 and ctx.get("packed_sizes") is None and ctx.get("element_shapes") is None:
            ragged_offsets = (offsets,) if offsets is not None else ()
        cls._install_persistent_ragged_offsets(result, ragged_offsets or None)
        max_length_binding = inner_tensors.get("_ragged_extents")
        if max_length_binding is not None:
            result._ragged_extents = max_length_binding
        result._invalidate_transient_caches()
        result._exact_ragged_maxima = exact_ragged_maxima
        result._is_aot_tangent = is_aot_tangent
        result._gathered_subset = gathered_subset
        result._unflattened_autograd = True
        if "_packed_shape" in inner_tensors:
            result._packed_shape = inner_tensors["_packed_shape"]
        elif offsets is not None:
            result._refresh_packed_shape()
        result._mark_tensor_backed_dynamic_dims()
        result._set_view_bindings(view_bindings)
        result._view_offset_binding = view_offset_binding
        result._view_output_geometry = view_output_geometry
        result._view_ops = view_ops
        result._view_current_geometry = view_current_geometry
        result._view_encoding = view_ops, view_current_geometry, encoded_view_ops
        return _replay_view_ops(result, view_ops, wrapper_requires_grad)

    @property
    def grad_fn(self):
        return _native_view_grad_fn(self)

    @property
    def is_leaf(self):
        _native_view_grad_fn(self)
        with torch._C.DisableTorchFunctionSubclass():
            return torch.Tensor.is_leaf.__get__(self)

    def _view_bindings(self) -> tuple[Tensor, ...]:
        count = vars(self).get("_view_binding_count", 0)
        return tuple(getattr(self, f"{self._VIEW_BINDING_PREFIX}{index}") for index in range(count))

    def _set_view_bindings(self, bindings: tuple[Tensor, ...]) -> None:
        for index in range(vars(self).get("_view_binding_count", 0)):
            delattr(self, f"{self._VIEW_BINDING_PREFIX}{index}")
        self._view_binding_count = len(bindings)
        for index, binding in enumerate(bindings):
            setattr(self, f"{self._VIEW_BINDING_PREFIX}{index}", binding)

    def _view_func(self, new_base):
        operations = vars(self).get("_view_ops", ())
        if not operations:
            return torch.Tensor._view_func(self, new_base)
        return _apply_native_view_ops(new_base, operations)

    def _view_func_unsafe(self, new_base, symint_visitor_fn=None, tensor_visitor_fn=None):
        r"""Rebuild a fake native view from its exact mapped layout descriptor."""
        _ensure_view_serialized(self)
        geometry = vars(self).get("_view_output_geometry")
        if (
            geometry is None
            or tensor_visitor_fn is None
            or not isinstance(new_base, NestedTensor)
            or not _is_fake_tensor(new_base._packed_values)
        ):
            return torch.Tensor._view_func_unsafe(self, new_base, symint_visitor_fn, tensor_visitor_fn)
        from torch.utils._python_dispatch import TorchDispatchMode, return_and_correct_aliasing

        names, metadata = self.__tensor_flatten__()
        children = {name: tensor_visitor_fn(getattr(self, name)) for name in names}
        bindings = tuple(children[f"{self._VIEW_BINDING_PREFIX}{index}"] for index in range(len(self._view_bindings())))
        size_refs, stride_refs, offset_ref = geometry
        operations = vars(self).get("_view_ops", ())
        if operations and all(name == "permute" for name, *_ in operations):
            # The base keeps each axis's symbolic source even when equal concrete
            # extents share one symbol in the serialized geometry carriers.
            sizes, strides = tuple(new_base.shape), new_base.stride()
            mapped = []

            def logical_layout(layout, sizes, strides):
                rank = layout[-3]
                geometry = (*sizes, *strides, *layout[-1][2 * rank :])
                return _ViewLayout((*layout[:-1], geometry))

            for name, axes, before, after in _decode_view_records(metadata["view_ops"], bindings):
                before = logical_layout(before, sizes, strides)
                sizes = tuple(sizes[axis] for axis in axes)
                strides = tuple(strides[axis] for axis in axes)
                mapped.append((name, axes, before, logical_layout(after, sizes, strides)))
            # AOT must bind these same outer symbols through formal children
            # when its runtime wrapper reconstructs an autograd view.
            encoded, bindings, geometry, offset_ref = _encode_view_records(tuple(mapped), None, children["_offsets"])
            children = {
                name: value for name, value in children.items() if not name.startswith(self._VIEW_BINDING_PREFIX)
            }
            children.update({f"{self._VIEW_BINDING_PREFIX}{index}": value for index, value in enumerate(bindings)})
            metadata = {
                **metadata,
                "view_ops": encoded,
                "view_binding_count": len(bindings),
                "view_output_geometry": geometry,
                "view_offset_binding": offset_ref,
            }
        else:
            sizes = tuple(_view_binding_value(bindings, reference) for reference in size_refs)
            strides = tuple(_view_binding_value(bindings, reference) for reference in stride_refs)
        offset = _view_binding_value(bindings, offset_ref)
        metadata = {**metadata, "requires_grad": False}
        values = children["_packed_values"]
        result = type(self).__tensor_unflatten__(
            {**children, "_packed_values": values.detach()}, metadata, sizes, strides
        )
        result._packed_values = values

        class MetadataViewMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if func is torch.ops.aten.as_strided.default and args[0] is new_base:
                    return return_and_correct_aliasing(func, args, kwargs, result)
                return func(*args, **kwargs)

        # This one metadata operation establishes the native outer view edge.
        # Its packed child is the visitor's exact output, not a numerical replay.
        with (
            MetadataViewMode(),
            torch._C.DisableTorchFunctionSubclass(),
            torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False),
        ):
            return torch.ops.aten.as_strided.default(new_base, sizes, strides, offset)

    def __coerce_tangent_metadata__(self):
        r"""Classify this wrapper as a tangent through tracing and runtime layout coercion."""
        result = self
        if (
            vars(self).get("_view_ops")
            or self._view_bindings()
            or vars(self).get("_view_output_geometry") is not None
            or vars(self).get("_view_offset_binding") is not None
        ):
            # A cotangent has this layout, independently of the forward view's
            # ancestry. The packed bridge preserves higher-order derivative edges;
            # the fresh placeholder also gives it its own zero logical offset.
            result = self._packed_like_unchecked(self.values())
        result._is_aot_tangent = True
        return result

    def __coerce_same_metadata_as_tangent__(self, expected_meta, expected_type=None):
        r"""Apply the tangent classification expected by AOT's compiled backward."""
        if expected_type is Tensor and expected_meta is None:
            # AOT can require a logical strided tangent after input mutation.
            # Invalid entries are zero gradients, independent of display padding.
            dense = self._materialize_batch_leading(0)
            return dense if self.batch_first or dense.dim() <= 1 else dense.movedim(0, 1)
        if expected_type is not None and expected_type is not type(self):
            if getattr(expected_type, "_is_transform_proxy", False) and type(self) is expected_type._public_type:
                result = expected_type._from_packed_raw(
                    self.values(),
                    self._offsets,
                    self._physical_shape,
                    permutation=self._permutation,
                    ragged_dims=self._ragged_dims,
                    batch_first=self.batch_first,
                    padding_value=self.padding_value,
                    mask_value=self.mask_value,
                    outer_size=self._logical_shape,
                    ragged_offsets=self._persistent_ragged_offsets(),
                    packed_sizes=self._packed_sizes,
                    element_shapes=self._element_shapes,
                    validate=False,
                    mark_dynamic=False,
                )
                binding = vars(self).get("_compile_ragged_extents")
                if binding is not None:
                    result._ragged_extents = binding
                result._is_aot_tangent = bool(expected_meta.get("is_aot_tangent", False))
                return result._coerce_tangent_binding(expected_meta)
            return None
        result = self.__coerce_tangent_metadata__()
        result._is_aot_tangent = bool(expected_meta.get("is_aot_tangent", False))
        return result._coerce_tangent_binding(expected_meta)

    def _coerce_tangent_binding(self, expected_meta):
        r"""Normalize the optional geometry child on a fresh cotangent wrapper."""
        expected = bool(expected_meta.get("has_ragged_extents", False))
        binding = vars(self).get("_compile_ragged_extents")
        if expected == (binding is not None):
            return self
        result = self._packed_like_unchecked(self.values())
        result._is_aot_tangent = vars(self).get("_is_aot_tangent", False)
        if expected:
            result._ragged_extents = result._new_ragged_extents()
        else:
            vars(result).pop("_compile_ragged_extents", None)
        return result

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None) -> Any:
        if kwargs is None:
            kwargs = {}

        if not _is_compiling():
            result = _transform_delegate(func, args, kwargs, only_opaque=not kwargs.get("inplace", False))
            if result is not NotImplemented:
                return result

        # Handle size() specially to avoid infinite recursion
        if func is torch.Tensor.size:
            self = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
            return self.size(dim)
        if func is torch.Tensor.stride:
            self = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
            return self.stride(dim)

        if func is torch._VF._make_dual and all(isinstance(arg, cls) for arg in args[:2]):
            from .ops import _broadcast_nested_to_values, _can_broadcast_nested_to

            primal, tangent = args[:2]
            message = "NestedTensor forward tangent topology must match the primal"
            if (
                primal.batch_first != tangent.batch_first
                or primal.shape != tangent.shape
                or not cls._meta_tensor_equal(
                    primal._physical_shape, tangent._physical_shape, message, runtime_assert=True
                )
            ):
                raise RuntimeError(message)
            primal_values = primal.values()
            tangent_values = tangent.values()
            if primal._ragged_dims != tangent._ragged_dims or primal._permutation != tangent._permutation:
                if tangent_values.numel() == 0:
                    if not _can_broadcast_nested_to(primal, tangent):
                        raise RuntimeError("NestedTensor could not align the forward tangent's packed layout")
                    tangent_values = tangent_values.reshape(primal_values.shape)
                else:
                    tangent_values = _broadcast_nested_to_values(primal, tangent)
                    if tangent_values is None:
                        raise RuntimeError("NestedTensor could not align the forward tangent's packed layout")
            values = func(primal_values, tangent_values, **kwargs)
            # A native packed dual must become the logical leaf's dual as well.
            return _PackedLikeAutograd.apply(values, _PackedStructureReference(primal))
        if func is torch._VF._unpack_dual and isinstance(args[0], cls):
            source = args[0]
            primal, tangent = func(source.values(), **kwargs)
            return torch.return_types._unpack_dual(
                (
                    source._packed_like_unchecked(primal),
                    source._packed_like_unchecked(tangent) if tangent is not None else None,
                )
            )

        if _is_compiling():
            transform_source = _find_nested(args, *kwargs.values())
            if (
                isinstance(transform_source, NestedTensor)
                and not isinstance(transform_source, _TransformTensor)
                and getattr(transform_source, "_transform_leaf", None) is not None
            ):
                result = _transform_delegate(func, args, kwargs)
                if result is not NotImplemented:
                    return result

        handler = NestedTensorFuncRegistry.get(func)
        if handler is not None:
            if _is_compiling() and not NestedTensorFuncRegistry.is_compile_safe(func, args, kwargs):
                name = getattr(func, "__qualname__", getattr(func, "__name__", repr(func)))
                _compile_unsupported(name, "handler is marked eager-only")
            return handler(*args, **kwargs)

        if not _is_compiling():
            result = _transform_delegate(func, args, kwargs)
            if result is not NotImplemented:
                return result
            if _uses_custom_op_fallback(func, cls, args, kwargs):
                # Each dense sample must enter the operator's native autograd
                # kernel, so shared dense inputs accumulate dense gradients.
                return per_element_fallback(func, args, kwargs)

        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @staticmethod
    def __torch_dispatch__(  # type: ignore[override]
        func: torch._ops.OpOverload,
        types: Iterable[type],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        # Tensor's stub treats its C dispatch sentinel as an instance method;
        # the runtime protocol passes the operator first, without an instance.
        if kwargs is None:
            kwargs = {}

        if isinstance(func, torch._ops.OpOverload) and func._schema.is_mutable:
            for i, arg in enumerate(func._schema.arguments):
                if arg.alias_info is None or not arg.alias_info.is_write:
                    continue
                target = args[i] if i < len(args) else kwargs.get(arg.name)
                for tensor in target if isinstance(target, (tuple, list)) else (target,):
                    if isinstance(tensor, NestedTensor):
                        tensor._check_subset_write()
        rebase_result = _native_rebase_dispatch(func, args, kwargs)
        if rebase_result is not NotImplemented:
            return rebase_result

        if func in NestedTensorAtenRegistry:
            if _is_compiling() and not NestedTensorAtenRegistry.is_compile_safe(func, args, kwargs):
                name = getattr(func, "name", None)
                if callable(name):
                    name = name()
                _compile_unsupported(name or repr(func), "aten handler is marked eager-only")
            source = _find_nested(args, *kwargs.values())
            if isinstance(source, NestedTensor):
                _native_view_grad_fn(source)
            values = getattr(source, "_packed_values", None)
            if _is_fake_tensor(values):
                from torch._subclasses.fake_tensor import maybe_get_fake_mode

                fake_mode = maybe_get_fake_mode(values)
                if fake_mode is not None:
                    with fake_mode:
                        return NestedTensorAtenRegistry[func](func, args, kwargs)
            return NestedTensorAtenRegistry[func](func, args, kwargs)

        if _is_compiling():
            name = getattr(func, "name", None)
            if callable(name):
                name = name()
            _compile_unsupported(name or repr(func), "would fall back to per-element eager execution")
        return per_element_fallback(func, args, kwargs)

    # ------------------------------------------------------------------
    # Layout & Metadata Helpers
    # ------------------------------------------------------------------

    def _packed_sample(self, index: int, values: Tensor | None = None) -> Tensor:
        r"""View one sample using packed spans, keeping data-derived extents symbolic."""
        index = operator.index(index)
        size = len(self)
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise IndexError(f"NestedTensor batch index {index} is out of range for batch size {size}")
        if values is None:
            values = self.values()
        permutation = self._permutation
        ragged_rank = len(self._ragged_dims)
        if ragged_rank == 0:
            output = values.select(0, index)
        else:
            extents = []
            if ragged_rank > 1:
                for dim in permutation[:ragged_rank]:
                    extent = (
                        self._element_shapes[index][dim]
                        if self._element_shapes is not None
                        else _layout_scalar(self._physical_shape[index, dim])
                    )
                    torch._check_is_size(extent)
                    extents.append(extent)
                length = math.prod(extents)
                torch._assert_async(self._offsets[index + 1] - self._offsets[index] == length)
            if self._packed_sizes is not None:
                start = sum(self._packed_sizes[:index])
                if ragged_rank == 1:
                    length = self._packed_sizes[index]
            else:
                start = _layout_scalar(self._offsets[index])
                if ragged_rank == 1:
                    length = _layout_scalar(self._offsets[index + 1] - self._offsets[index])
                torch._check_is_size(start)
                torch._check_is_size(length)
                torch._check(start <= values.shape[0])
                # Narrow checks the endpoint directly; separate bounds do not
                # propagate through products of symbolic ragged extents.
                torch._check(start + length >= 0)
                torch._check(start + length <= values.shape[0])
            output = values.narrow(0, start, length)
            if ragged_rank > 1:
                output = output.view(*extents, *values.shape[1:])
        if permutation != tuple(range(len(permutation))):
            return output.permute(type(self)._inverse_permutation(permutation))
        return output

    def _unpack(self) -> tuple[Tensor, ...]:
        r"""Reconstruct individual tensors from packed representation."""
        _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "NestedTensor._unpack")
        batch_size = len(self._offsets) - 1
        if batch_size == 0:
            return ()

        packed_sizes = self._packed_sizes
        if packed_sizes is None and (_is_compiling() or _is_fake_tensor(self._offsets)):
            values = self.values()
            return tuple(self._packed_sample(index, values) for index in range(batch_size))
        if packed_sizes is None:
            packed_sizes = tuple(int(size) for size in (self._offsets[1:] - self._offsets[:-1]).tolist())

        element_shapes = self._element_shapes
        if element_shapes is None:
            element_shapes = tuple(tuple(int(dim) for dim in shape) for shape in self._original_shapes())

        splits = self.values().split(packed_sizes, dim=0)
        permutation = self._permutation
        if permutation:
            varying_dims = self._varying_dims
            static_dims = self._static_dims
        else:
            varying_dims, static_dims = type(self)._pack_layout_meta(self._physical_shape, element_shapes)
            permutation = varying_dims + static_dims
        inverse_permutation = type(self)._inverse_permutation(permutation)

        result = []
        for chunk, shape in zip(splits, element_shapes):
            if not shape:
                result.append(chunk[0])
            else:
                packed_shape = tuple(shape[dim] for dim in varying_dims) + tuple(shape[dim] for dim in static_dims)
                unpacked = chunk.reshape(packed_shape)
                if permutation != tuple(range(len(shape))):
                    unpacked = unpacked.permute(inverse_permutation)
                result.append(unpacked)
        return tuple(result)

    def _repack(self, tensors: Sequence) -> None:
        r"""
        Re-pack from already-validated tensors. Skips coercion — callers must ensure
        tensors share device, dtype, and ndim (which is always true for internal paths
        since tensors originate from _unpack or __setitem__ validation)."""
        self._invalidate_transient_caches()
        tensors = tuple(tensors) if not isinstance(tensors, tuple) else tensors
        if tensors and len(self._permutation) != tensors[0].ndim:
            raise RuntimeError(
                "NestedTensor._repack received tensors with rank "
                f"{tensors[0].ndim} but current permutation has rank {len(self._permutation)}"
            )
        if self._ragged_dims_explicit and tensors:
            # Keep the declaration only where the new elements still fit it.
            shapes = tuple(tuple(int(size) for size in tensor.shape) for tensor in tensors)
            try:
                type(self)._pack_layout_from_declared_ragged_dims(shapes, self._ragged_dims)
            except ValueError:
                self._ragged_dims_explicit = False
        values, offsets, shape_tensor, packed_sizes, element_shapes = self._pack(
            tensors,
            permutation=self._permutation if tensors else None,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
        )
        values = type(self)._maybe_pin_values(values, self._pin_memory)
        self._packed_values = values
        self._offsets = offsets
        self._physical_shape = shape_tensor
        self._logical_shape = self._compute_logical_shape(tensors, self.batch_first)
        if not self._ragged_dims_explicit:
            self._ragged_dims = type(self)._ragged_dims_from_packed_layout(
                values,
                int(shape_tensor.size(1)),
                self._permutation,
                None,
            )
            self._ragged_dims_explicit = bool(self._ragged_dims)
        ragged_offsets = type(self)._resolve_persistent_ragged_offsets(
            offsets,
            shape_tensor,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
        )
        self._packed_sizes = None if ragged_offsets is not None else packed_sizes
        self._element_shapes = None if ragged_offsets is not None else element_shapes
        type(self)._install_persistent_ragged_offsets(self, ragged_offsets)
        self._refresh_packed_shape()
        self._mark_tensor_backed_dynamic_dims()
        self._validate_metadata()
        self._refresh_mutated_wrapper()
        self._exact_ragged_maxima = True

    def _refresh_mutated_wrapper(self) -> None:
        r"""Align wrapper metadata and its edge with newly assigned packed storage."""
        # A wrapper's native storage is only a logical size placeholder. Share
        # a fresh placeholder rather than resizing or allocating padded data.
        layout = torch.Tensor._make_wrapper_subclass(
            type(self),
            self._logical_shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
        )
        with torch.no_grad(), torch._C.DisableTorchFunctionSubclass(), torch._C._DisableTorchDispatch():
            torch.Tensor.set_(self, layout)
        self._invalidate_transient_caches()
        # Preserve this existing wrapper's autograd metadata and version
        # history. Only a fresh alias of the repacked child may be detached.
        self._packed_values = _share_repacked_version_counter(self, self._packed_values)
        if (
            torch.is_grad_enabled()
            and self._packed_values.requires_grad
            and not vars(self).get("_wrapper_grad_leaf", False)
        ):
            _PackedLikeAutograd.apply(self._packed_values, _PackedStructureReference(self, reuse_wrapper=True))

    def _resize_output_like(self, result: Self, *, allow_autograd_resize: bool) -> None:
        r"""Prepare an output's geometry without replacing its storage or copying values.

        The caller validates the public operation's dtype, device, and autograd
        contract, then finishes through native ``copy_`` so both wrapper and
        packed aliases observe its version update.
        """
        if _is_compiling():
            _compile_unsupported("NestedTensor out resize", "changing output metadata is eager-only")

        values = self._packed_values
        packed_shape = result._packed_values.shape
        logical_shape = result._logical_shape
        resize_values = values.shape != packed_shape
        with torch._C.DisableTorchFunctionSubclass():
            resize_outer = torch.Tensor.size(self) != logical_shape
            requires_grad = self.requires_grad or values.requires_grad
        if requires_grad and (not allow_autograd_resize or torch.is_grad_enabled()):
            raise RuntimeError("cannot resize variables that require grad")

        with torch.no_grad(), torch._C._AutoDispatchBelowAutograd():
            if resize_values:
                values.resize_(packed_shape)
            if resize_outer:
                with torch._C.DisableTorchFunctionSubclass(), torch._C._DisableTorchDispatch():
                    torch.Tensor.resize_(self, logical_shape)
        self._packed_shape = result._packed_shape
        self._offsets = result._offsets
        self._physical_shape = result._physical_shape
        self._logical_shape = logical_shape
        self._permutation = result._permutation
        self._ragged_dims = result._ragged_dims
        self._ragged_dims_explicit = result._ragged_dims_explicit
        self._batch_first = result.batch_first
        self._element_shapes = result._element_shapes
        self._packed_sizes = result._packed_sizes
        type(self)._install_persistent_ragged_offsets(self, result._persistent_ragged_offsets())
        self._invalidate_transient_caches()
        self._exact_ragged_maxima = result._exact_ragged_maxima
        _set_view_records(self, ())
        self.__dict__.pop("_compile_ragged_extents", None)
        binding = vars(result).get("_compile_ragged_extents")
        if binding is not None:
            self._ragged_extents = binding
        self._dynamo_weak_dynamic_indices = set()
        self._inherit_tensor_backed_dynamic_dims(result)

    @property
    def _hierarchical_offsets(self) -> tuple[Tensor, ...]:
        persistent = self._persistent_ragged_offsets()
        if persistent is not None:
            return persistent
        if self._cached_hierarchical_offsets is None:
            level_sizes = type(self)._hierarchical_level_sizes_from_physical_shape(
                self._physical_shape,
                self._element_shapes,
                self._ragged_dims,
            )
            if not level_sizes:
                if self._element_shapes is None and self._packed_sizes is not None:
                    self._cached_hierarchical_offsets = (
                        type(self)._offsets_from_sizes(self._packed_sizes, dtype=self._offsets.dtype),
                    )
                elif self._element_shapes is None and _is_fake_tensor(self._physical_shape):
                    self._cached_hierarchical_offsets = (self._offsets,)
                else:
                    self._cached_hierarchical_offsets = ()
            elif len(level_sizes) == 1:
                self._cached_hierarchical_offsets = (self._offsets,)
            else:
                self._cached_hierarchical_offsets = tuple(
                    type(self)._offsets_from_sizes(level_sizes[level], dtype=self._offsets.dtype)
                    for level in range(len(level_sizes))
                )
        return self._cached_hierarchical_offsets

    @property
    def _ragged_rank(self) -> int:
        return len(self._ragged_dims)

    def _ragged_level_offsets(self, level: int = -1) -> Tensor:
        offsets = self._hierarchical_offsets
        if not offsets:
            return self._offsets
        return offsets[level]

    def packed_offsets(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        r"""Return logical-batch boundaries in the packed leading dimension.

        The returned offsets delimit each logical batch element in ``concat``.
        This differs from :meth:`ragged_level_offsets` for multi-ragged layouts:
        ``packed_offsets`` always addresses complete per-sample packed chunks,
        while ragged-level offsets address rows within the ragged hierarchy.
        Device and dtype conversions are shared by wrappers with the same row splits
        when their metadata tracks mutations and no dispatch mode is active.
        """
        offsets = self._offsets
        target_device = offsets.device if device is None else torch.device(device)
        target_dtype = offsets.dtype if dtype is None else dtype
        if offsets.device == target_device and offsets.dtype == target_dtype:
            return offsets
        device_key = type(self)._offset_conversion_device_key(target_device)
        token = self._metadata_cache_token() if device_key is not None else None
        key = None if device_key is None or token is None else (device_key, target_dtype, token)
        if key is not None and self._cached_packed_offsets is not None:
            cached = self._cached_packed_offsets.get(key)
            if cached is not None:
                return cached
        elif key is not None:
            self._cached_packed_offsets = {}
        converted = type(self)._convert_offsets(offsets, device=target_device, dtype=target_dtype)
        if key is not None and self._cached_packed_offsets is not None:
            self._cached_packed_offsets[key] = converted
        return converted

    def element_sizes(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        r"""Return every logical element shape as an integer tensor.

        Rows follow logical batch order and columns follow logical element
        dimension order, independent of ``batch_first`` and physical packed
        storage order. By default, the canonical CPU ``(batch_size, element_rank)``
        metadata is returned without a copy. Device and dtype conversions are
        cached while the layout metadata tracks mutations and no dispatch mode
        is active.
        """
        sizes = self._physical_shape
        target_device = sizes.device if device is None else torch.device(device)
        target_dtype = sizes.dtype if dtype is None else dtype
        if sizes.device == target_device and sizes.dtype == target_dtype:
            return sizes
        device_key = type(self)._offset_conversion_device_key(target_device)
        token = self._metadata_cache_token() if device_key is not None else None
        key = None if device_key is None or token is None else (device_key, target_dtype, token)
        if key is not None and self._cached_element_sizes is not None:
            cached = self._cached_element_sizes.get(key)
            if cached is not None:
                return cached
        elif key is not None:
            self._cached_element_sizes = {}
        converted = type(self)._convert_offsets(sizes, device=target_device, dtype=target_dtype)
        if key is not None and self._cached_element_sizes is not None:
            self._cached_element_sizes[key] = converted
        return converted

    def ragged_level_offsets(
        self,
        level: int = -1,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        r"""Return ragged-level offsets, caching device and dtype conversions."""
        offsets = self._ragged_level_offsets(level)
        target_device = offsets.device if device is None else torch.device(device)
        target_dtype = offsets.dtype if dtype is None else dtype
        if offsets.device == target_device and offsets.dtype == target_dtype:
            return offsets
        device_key = type(self)._offset_conversion_device_key(target_device)
        token = self._metadata_cache_token() if device_key is not None else None
        key = None if device_key is None or token is None else (int(level), device_key, target_dtype, token)
        if key is not None and self._cached_ragged_level_offsets is not None:
            cached = self._cached_ragged_level_offsets.get(key)
            if cached is not None:
                return cached
        elif key is not None:
            self._cached_ragged_level_offsets = {}
        converted = type(self)._convert_offsets(offsets, device=target_device, dtype=target_dtype)
        if key is not None and self._cached_ragged_level_offsets is not None:
            self._cached_ragged_level_offsets[key] = converted
        return converted

    def _ragged_level_sizes(self, level: int = -1) -> Tensor:
        offsets = self._ragged_level_offsets(level)
        return offsets[1:] - offsets[:-1]

    def packed_local_indices(
        self,
        level: int = 0,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.long,
    ) -> Tensor:
        r"""Return local coordinates within the selected packed ragged level."""
        target_device = self.device if device is None else torch.device(device)
        level = int(level)
        device_key = type(self)._offset_conversion_device_key(target_device)
        token = self._metadata_cache_token() if device_key is not None else None
        key = None if device_key is None or token is None else (level, device_key, dtype, token)
        if key is not None and self._cached_packed_local_indices is not None:
            cached = self._cached_packed_local_indices.get(key)
            if cached is not None:
                return cached
        elif key is not None:
            self._cached_packed_local_indices = {}

        packed_sizes = self._packed_sizes
        if (
            level == 0
            and self._ragged_rank == 1
            and packed_sizes is not None
            and (_is_compiling() or _is_fake_tensor(self._offsets))
        ):
            lengths_tuple = tuple(int(size) for size in packed_sizes)
            starts_tuple: list[int] = []
            running = 0
            for length in lengths_tuple:
                starts_tuple.append(running)
                running += length
            lengths = torch.tensor(lengths_tuple, dtype=torch.long, device=target_device)
            starts_source = torch.tensor(starts_tuple, dtype=dtype, device=target_device)
            total = running
        else:
            hierarchical_offsets = self._hierarchical_offsets
            if hierarchical_offsets:
                normalized_level = level if level >= 0 else len(hierarchical_offsets) + level
                if normalized_level < 0 or normalized_level >= len(hierarchical_offsets):
                    raise IndexError(f"ragged level {level} is out of range for rank {len(hierarchical_offsets)}")
                offsets = hierarchical_offsets[normalized_level]
                is_last_level = normalized_level == len(hierarchical_offsets) - 1
            else:
                normalized_level = 0
                offsets = self._offsets
                is_last_level = True
            lengths = offsets[1:] - offsets[:-1]
            # A cache miss must not project an autograd edge just to inspect shape:
            # checkpoint replay can reuse these indices and skip that projection's save.
            total = (
                self._packed_values.shape[0]
                if is_last_level
                else hierarchical_offsets[normalized_level + 1].numel() - 1
            )
            starts_source = offsets[:-1].to(device=target_device, dtype=dtype)
        positions = torch.arange(total, dtype=dtype, device=target_device)
        starts = torch.repeat_interleave(starts_source, lengths.to(target_device), output_size=total)
        local_indices = positions - starts
        if key is not None and self._cached_packed_local_indices is not None:
            self._cached_packed_local_indices[key] = local_indices
        return local_indices

    def packed_batch_indices(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.long,
    ) -> Tensor:
        r"""Return batch coordinates for packed values."""
        target_device = self.device if device is None else torch.device(device)
        device_key = type(self)._offset_conversion_device_key(target_device)
        token = self._metadata_cache_token() if device_key is not None else None
        key = None if device_key is None or token is None else (device_key, dtype, token)
        if key is not None and self._cached_packed_batch_indices is not None:
            cached = self._cached_packed_batch_indices.get(key)
            if cached is not None:
                return cached
        elif key is not None:
            self._cached_packed_batch_indices = {}

        packed_sizes = self._packed_sizes
        if packed_sizes is not None and (_is_compiling() or _is_fake_tensor(self._offsets)):
            lengths_tuple = tuple(int(size) for size in packed_sizes)
            lengths = torch.tensor(lengths_tuple, dtype=torch.long, device=target_device)
            total = sum(lengths_tuple)
            batch_source = torch.arange(len(lengths_tuple), dtype=dtype, device=target_device)
        else:
            offsets = self._offsets
            lengths = offsets[1:] - offsets[:-1]
            # Keep cached integer metadata independent of the autograd save sequence.
            total = self._packed_values.shape[0]
            batch_source = torch.arange(offsets.numel() - 1, dtype=dtype, device=target_device)
        batch_indices = torch.repeat_interleave(batch_source, lengths.to(target_device), output_size=total)
        if key is not None and self._cached_packed_batch_indices is not None:
            self._cached_packed_batch_indices[key] = batch_indices
        return batch_indices

    @property
    def _varying_dims(self) -> tuple[int, ...]:
        return self._ragged_dims

    @property
    def _static_dims(self) -> tuple[int, ...]:
        return tuple(int(dim) for dim in self._permutation[len(self._ragged_dims) :])

    def _has_same_structure(self, other: Self) -> bool:
        if (
            self.batch_first != other.batch_first
            or self._permutation != other._permutation
            or self._ragged_dims != other._ragged_dims
        ):
            return False
        if self._element_shapes is not None and other._element_shapes is not None:
            lhs_levels = type(self)._hierarchical_level_sizes_from_element_shapes(
                self._element_shapes,
                self._ragged_dims,
            )
            rhs_levels = type(self)._hierarchical_level_sizes_from_element_shapes(
                other._element_shapes,
                other._ragged_dims,
            )
            if lhs_levels or rhs_levels:
                return lhs_levels == rhs_levels
            return len(self) == len(other)
        lhs_offsets = self._hierarchical_offsets
        rhs_offsets = other._hierarchical_offsets
        if len(lhs_offsets) != len(rhs_offsets):
            return False
        runtime_assert = _is_compiling() or _is_fake_tensor(self._offsets) or _is_fake_tensor(other._offsets)
        if lhs_offsets:
            return all(
                type(self)._meta_tensor_equal(
                    lhs,
                    rhs,
                    "NestedTensor ragged offsets must match",
                    runtime_assert=runtime_assert,
                )
                for lhs, rhs in zip(lhs_offsets, rhs_offsets)
            )
        return type(self)._meta_tensor_equal(
            self._offsets,
            other._offsets,
            "NestedTensor ragged offsets must match",
            runtime_assert=runtime_assert,
        )

    def _has_same_layout(self, other: Self) -> bool:
        if not self._has_same_structure(other):
            return False
        if self._element_shapes is not None and other._element_shapes is not None:
            if self._element_shapes != other._element_shapes:
                return False
            if self._packed_sizes is not None and other._packed_sizes is not None:
                return self._packed_sizes == other._packed_sizes
            return True
        if (
            self._packed_sizes is not None
            and other._packed_sizes is not None
            and self._packed_sizes != other._packed_sizes
        ):
            return False
        runtime_assert = _is_compiling() or _is_fake_tensor(self._offsets) or _is_fake_tensor(other._offsets)
        if not type(self)._meta_tensor_equal(
            self._physical_shape,
            other._physical_shape,
            "NestedTensor physical shapes must match",
            runtime_assert=runtime_assert,
        ):
            return False
        return type(self)._meta_tensor_equal(
            self._offsets,
            other._offsets,
            "NestedTensor ragged offsets must match",
            runtime_assert=runtime_assert,
        )

    def _packed_flat_index(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.long,
    ) -> Tensor:
        target_device = self.device if device is None else device
        leading = self.values().size(0) if self.values().dim() > 0 else self.values().numel()
        return torch.arange(leading, device=target_device, dtype=dtype)

    def _packed_batch_local_indices(
        self,
        flat_idx: Tensor | None = None,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.long,
    ) -> tuple[Tensor, Tensor]:
        target_device = self.device if device is None else device
        if flat_idx is None:
            flat_idx = self._packed_flat_index(device=target_device, dtype=dtype)
            batch_idx = self.packed_batch_indices(device=target_device, dtype=dtype)
            offsets = self._offsets.to(device=target_device, dtype=dtype)
            lookup_idx = batch_idx if batch_idx.dtype == torch.long else batch_idx.to(dtype=torch.long)
            return batch_idx, flat_idx - offsets[lookup_idx]
        offsets = self._offsets.to(device=target_device, dtype=dtype)
        batch_idx = torch.searchsorted(offsets[1:], flat_idx, right=True)
        local_idx = flat_idx - offsets[batch_idx]
        return batch_idx, local_idx

    def _packed_varying_coords(
        self,
        batch_idx: Tensor,
        local_idx: Tensor,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.long,
    ) -> tuple[Tensor, ...]:
        target_device = self.device if device is None else device
        varying_dims = self._varying_dims
        if not varying_dims:
            return ()

        varying_sizes = self._physical_shape[:, list(varying_dims)].to(device=target_device, dtype=dtype)[batch_idx]
        strides = torch.ones_like(varying_sizes)
        running = torch.ones(varying_sizes.size(0), dtype=dtype, device=target_device)
        for dim in range(varying_sizes.size(1) - 1, -1, -1):
            strides[:, dim] = running
            running = running * varying_sizes[:, dim]

        coords: list[Tensor] = []
        remainder = local_idx
        for dim in range(varying_sizes.size(1)):
            coord = remainder // strides[:, dim]
            coords.append(coord)
            remainder = remainder - coord * strides[:, dim]
        return tuple(coords)

    def _packed_dense_index(
        self,
        flat_idx: Tensor | None = None,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.long,
        match_static: bool = False,
    ) -> tuple[Tensor | slice, ...]:
        target_device = self.device if device is None else device
        batch_idx, local_idx = self._packed_batch_local_indices(flat_idx, device=target_device, dtype=dtype)
        varying_dims = self._varying_dims
        coords = self._packed_varying_coords(batch_idx, local_idx, device=target_device, dtype=dtype)
        coord_by_dim = dict(zip(varying_dims, coords))

        dense_index: list[Tensor | slice] = [batch_idx]
        for dim in range(self._physical_shape.size(1)):
            if dim in coord_by_dim:
                dense_index.append(coord_by_dim[dim])
            elif match_static:
                # The padded canvas may reserve more space than the packed tail.
                dense_index.append(slice(None, self._packed_values.size(1 + self._static_dims.index(dim))))
            else:
                dense_index.append(slice(None))
        return tuple(dense_index)

    def _physical_shape_like_batch_dense(self, batch_dense_shape: Sequence[int | torch.SymInt]) -> Tensor:
        r"""Return per-element shapes for a batch-leading dense tensor with this NestedTensor's ragged structure."""
        expected_ndim = self._physical_shape.size(1) + 1
        if len(batch_dense_shape) != expected_ndim:
            raise ValueError(
                "Batch-leading dense tensor rank does not match NestedTensor layout, "
                f"expected {expected_ndim}, got {len(batch_dense_shape)}"
            )
        shape, _, _ = self._shape_meta_from_components(
            replace_dims={int(dim): batch_dense_shape[dim + 1] for dim in self._static_dims}
        )
        return shape

    def _element_shapes_like_batch_dense(
        self,
        batch_dense_shape: Sequence[int | torch.SymInt],
    ) -> tuple[tuple[int, ...], ...] | None:
        r"""Return Python element-shape metadata for a batch-leading dense tensor with this NestedTensor's layout."""
        expected_ndim = self._physical_shape.size(1) + 1
        if len(batch_dense_shape) != expected_ndim:
            raise ValueError(
                "Batch-leading dense tensor rank does not match NestedTensor layout, "
                f"expected {expected_ndim}, got {len(batch_dense_shape)}"
            )
        _, _, element_shapes = self._shape_meta_from_components(
            replace_dims={int(dim): batch_dense_shape[dim + 1] for dim in self._static_dims}
        )
        return element_shapes

    def _shape_meta_from_components(
        self,
        *,
        prefix: Sequence[int | torch.SymInt] = (),
        keep_dims: Sequence[int] | None = None,
        suffix: Sequence[int | torch.SymInt] = (),
        replace_dims: Mapping[int, int | torch.SymInt] | None = None,
    ) -> tuple[Tensor, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:
        r"""Build packed shape metadata while preserving symbolic dimension values."""
        if keep_dims is None:
            keep_dims = tuple(range(self._physical_shape.size(1)))
        keep_dims = tuple(int(dim) for dim in keep_dims)
        # Axes are structural integers; size values may carry captured symbols.
        prefix = tuple(prefix)
        suffix = tuple(suffix)
        updates = {int(dim): size for dim, size in (replace_dims or {}).items()}

        if self._element_shapes:
            element_shapes_list: list[tuple[int, ...]] = []
            for element_shape in self._element_shapes:
                projected = [*prefix, *(element_shape[dim] for dim in keep_dims), *suffix]
                for dim, size in updates.items():
                    projected[dim] = size
                element_shapes_list.append(tuple(projected))
            element_shapes = tuple(element_shapes_list)
            if not any(isinstance(size, torch.SymInt) for shape in element_shapes for size in shape):
                max_ndim = max(len(shape) for shape in element_shapes)
                shape = torch.tensor(
                    [list(shape) + [0] * (max_ndim - len(shape)) for shape in element_shapes],
                    dtype=torch.long,
                )
                output_ragged_dims = None
                if self._ragged_dims_explicit:
                    output_ragged_dims = tuple(
                        len(prefix) + keep_dims.index(dim) for dim in self._ragged_dims if dim in keep_dims
                    )
                return shape, self._packed_sizes_like(element_shapes, output_ragged_dims), element_shapes

        parts: list[Tensor] = []
        batch_size = len(self)

        def size_columns(sizes):
            columns = self._physical_shape.new_empty((batch_size, len(sizes)))
            for dim, size in enumerate(sizes):
                columns[:, dim] = size
            return columns

        if prefix:
            parts.append(size_columns(prefix))
        if keep_dims == tuple(range(self._physical_shape.size(1))):
            parts.append(self._physical_shape.clone(memory_format=torch.contiguous_format))
        elif keep_dims:
            parts.append(self._physical_shape[:, list(keep_dims)].clone(memory_format=torch.contiguous_format))
        if suffix:
            parts.append(size_columns(suffix))
        if parts:
            shape = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        else:
            shape = self._physical_shape.new_empty((batch_size, 0))
        for dim, size in updates.items():
            shape[:, dim] = size
        return shape, None, None

    def _max_physical_dims(self) -> tuple[int, ...]:
        r"""Return the maximum per-element size for each physical dimension (excluding batch)."""
        batch_dim = type(self)._batch_dim_from_logical_shape(self._logical_shape, self.batch_first)
        return tuple(size for index, size in enumerate(self._logical_shape) if index != batch_dim)

    def _logical_shape_from_physical_dims(self, physical_dims: Sequence[int]) -> torch.Size:
        r"""Build a logical outer shape from non-batch physical-dimension sizes."""
        physical_dims = tuple(physical_dims)
        batch_dim = type(self)._batch_dim_from_logical_shape(self._logical_shape, self.batch_first)
        batch_size = self._logical_shape[batch_dim]
        if self.batch_first:
            return torch.Size((batch_size, *physical_dims))
        if not physical_dims:
            return torch.Size((batch_size,))
        return torch.Size((physical_dims[0], batch_size, *physical_dims[1:]))

    def _logical_shape_from_components(
        self,
        *,
        prefix: Sequence[int] = (),
        keep_dims: Sequence[int] | None = None,
        suffix: Sequence[int] = (),
        replace_dims: Mapping[int, int] | None = None,
    ) -> torch.Size:
        r"""Build a logical outer shape by projecting the current physical-dimension extents."""
        physical_dims = list(self._max_physical_dims())
        if keep_dims is None:
            keep_dims = tuple(range(len(physical_dims)))
        projected = [*prefix, *(physical_dims[int(dim)] for dim in keep_dims)]
        projected.extend(suffix)
        for dim, size in (replace_dims or {}).items():
            projected[int(dim)] = size
        return self._logical_shape_from_physical_dims(projected)

    def _leading_dim_preserving_meta(
        self,
        suffix: Sequence[int],
    ) -> tuple[Tensor, torch.Size, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:
        r"""Build metadata for ops that preserve the first per-element dim and replace all trailing dims uniformly."""
        keep_dims = (0,) if self._physical_shape.size(1) > 0 else ()
        shape, packed_sizes, element_shapes = self._shape_meta_from_components(keep_dims=keep_dims, suffix=suffix)
        return shape, self._leading_dim_preserving_outer_size(suffix), packed_sizes, element_shapes

    def _leading_dim_preserving_outer_size(self, suffix: Sequence[int]) -> torch.Size:
        r"""Return logical outer size for ops that preserve per-element dim-0 and replace trailing dims uniformly."""
        suffix = tuple(int(size) for size in suffix)
        batch_size = len(self)
        batch_dim = 0 if self.batch_first else 1
        logical = list(self._logical_shape)
        non_batch = [int(logical[index]) for index in range(len(logical)) if index != batch_dim]

        new_non_batch: list[int] = []
        if self._physical_shape.size(1) > 0 and non_batch:
            new_non_batch.append(non_batch[0])
        new_non_batch.extend(suffix)

        if self.batch_first:
            return torch.Size((batch_size, *new_non_batch))
        if not new_non_batch:
            return torch.Size((batch_size,))
        return torch.Size((new_non_batch[0], batch_size, *new_non_batch[1:]))

    def _drop_trailing_physical_dims_meta(
        self,
        count: int,
        *,
        suffix: Sequence[int] = (),
    ) -> tuple[Tensor, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:
        r"""Build metadata after dropping trailing per-element dims and optionally appending a dense suffix."""
        keep_dims = tuple(range(max(len(self._permutation) - int(count), 0)))
        return self._shape_meta_from_components(keep_dims=keep_dims, suffix=suffix)

    def _replace_trailing_physical_dims_meta(
        self,
        trailing_sizes: Sequence[int],
    ) -> tuple[Tensor, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:
        r"""Build metadata after replacing the last physical dims with uniform sizes."""
        trailing_sizes = tuple(int(size) for size in trailing_sizes)
        if not trailing_sizes:
            return self._shape_meta_from_components()
        ndim = len(self._permutation)
        if len(trailing_sizes) > ndim:
            raise ValueError(f"Cannot replace {len(trailing_sizes)} trailing dims for per-element rank {ndim}")
        start = ndim - len(trailing_sizes)
        return self._shape_meta_from_components(
            replace_dims={start + index: size for index, size in enumerate(trailing_sizes)}
        )

    def _permutation_after_dropping_trailing_dims(self, count: int) -> tuple[int, ...]:
        r"""Return the canonical permutation after dropping trailing physical dims."""
        count = int(count)
        new_rank = max(len(self._permutation) - count, 0)
        if not self._permutation:
            return tuple(range(new_rank))
        return tuple(int(dim) for dim in self._permutation if dim < new_rank)

    def _permutation_after_replacing_trailing_dims(self, removed_count: int, added_count: int) -> tuple[int, ...]:
        r"""Return the canonical permutation after replacing trailing physical dims with a new suffix."""
        removed_count = int(removed_count)
        added_count = int(added_count)
        retained_rank = max(len(self._permutation) - removed_count, 0)
        retained = self._permutation_after_dropping_trailing_dims(removed_count)
        appended = tuple(range(retained_rank, retained_rank + added_count))
        return retained + appended

    def _scalar_result_meta(
        self,
    ) -> tuple[Tensor, Tensor, torch.Size, tuple[int, ...] | None, tuple[tuple[int, ...], ...] | None]:
        r"""Build metadata for one-scalar-per-element outputs."""
        shape, packed_sizes, element_shapes = self._shape_meta_from_components(keep_dims=())
        offsets = torch.arange(len(self) + 1, dtype=self._offsets.dtype, device=self._offsets.device)
        logical_shape = type(self)._logical_shape_from_physical_shape(shape, self._offsets, self.batch_first)
        return offsets, shape, logical_shape, packed_sizes, element_shapes

    def _from_scalar_result_values(self, values: Tensor, *, raw_output=False) -> Self:
        r"""Wrap one scalar per element using the canonical scalar-result metadata."""
        cls = type(self)
        offsets, shape, outer_size, packed_sizes, element_shapes = self._scalar_result_meta()
        result = cls._from_packed_raw(
            values,
            offsets,
            shape,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=outer_size,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            validate=False,
        )
        return result if raw_output else result._packed_like_unchecked(values, reuse_wrapper=True)

    @classmethod
    def _cat_batch_packed(cls, tensors: Sequence[Self]) -> Self | None:
        r"""Merge batch-dim concatenation directly from packed storage when layouts are compatible."""
        if not tensors:
            raise ValueError("Expected at least one NestedTensor to concatenate.")

        ref = tensors[0]
        packed_rank = ref.values().dim()
        packed_tail = ref.values().shape[1:]
        reference_permutation = ref._permutation
        for tensor in tensors[1:]:
            if tensor.values().dim() != packed_rank:
                return None
            if tensor._permutation != reference_permutation:
                return None
            if packed_rank > 1 and tensor.values().shape[1:] != packed_tail:
                return None

        new_values = torch.cat([tensor.values() for tensor in tensors], dim=0)

        # Rebasing each operand's offsets on the running row total is tensor arithmetic; reading
        # that total back with ``.item()`` makes the rebase depend on a value, which is what
        # stopped batch concatenation from tracing while the slower non-batch path traced fine.
        offset_parts = [tensors[0]._offsets]
        for tensor in tensors[1:]:
            offset_parts.append(tensor._offsets[1:] + offset_parts[-1][-1])
        new_offsets = torch.cat(offset_parts, dim=0)

        max_cols = max(tensor._physical_shape.size(1) for tensor in tensors)
        if max_cols > 0:
            padded_shapes = []
            for tensor in tensors:
                physical_shape = tensor._physical_shape
                if physical_shape.size(1) < max_cols:
                    physical_shape = torch.nn.functional.pad(physical_shape, (0, max_cols - physical_shape.size(1)))
                padded_shapes.append(physical_shape)
            new_physical_shape = torch.cat(padded_shapes, dim=0)
        else:
            new_physical_shape = torch.empty(len(new_offsets) - 1, 0, dtype=torch.long)

        batch_dim = 0 if ref.batch_first else 1
        out_logical = list(ref._logical_shape)
        if len(out_logical) <= batch_dim:
            out_logical.extend(0 for _ in range(batch_dim + 1 - len(out_logical)))
        out_logical[batch_dim] = sum(len(tensor) for tensor in tensors)
        for logical_dim in range(len(out_logical)):
            if logical_dim == batch_dim:
                continue
            out_logical[logical_dim] = max(
                int(tensor._logical_shape[logical_dim]) if logical_dim < len(tensor._logical_shape) else 0
                for tensor in tensors
            )

        packed_sizes = None
        if all(tensor._packed_sizes is not None for tensor in tensors):
            packed_sizes = tuple(size for tensor in tensors for size in cast(tuple[int, ...], tensor._packed_sizes))
        element_shapes = None
        if all(tensor._element_shapes is not None for tensor in tensors):
            element_shapes = tuple(
                shape for tensor in tensors for shape in cast(tuple[tuple[int, ...], ...], tensor._element_shapes)
            )

        return cls._from_packed_raw(
            new_values,
            new_offsets,
            new_physical_shape,
            permutation=reference_permutation,
            ragged_dims=ref._ragged_dims if ref._ragged_dims_explicit else None,
            batch_first=ref.batch_first,
            padding_value=ref.padding_value,
            mask_value=ref.mask_value,
            pin_memory=ref._pin_memory,
            outer_size=tuple(out_logical),
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            validate=False,
        )

    @property
    def _storage(self) -> tuple[Tensor, ...]:
        token = self._materialized_view_cache_token()
        if token is None:
            return self._unpack()
        cached = self._cached_storage
        if cached is None or cached[0] != token or self._storage_cache_dropped_grad(cached[1]):
            cached = (token, self._unpack())
            self._cached_storage = cached
        return cached[1]

    @_storage.setter
    def _storage(self, tensors: Sequence) -> None:
        self._repack(tensors)

    def _storage_cache_dropped_grad(self, cached: tuple[Tensor, ...]) -> bool:
        r"""
        Report whether a cached unpack predates the autograd graph now on ``concat``.

        ``_cached_storage`` keeps whatever the first access produced, so a cache filled
        under ``no_grad`` (or below the autograd layer inside ``__torch_dispatch__``) holds
        detached views. Serving those later would silently cut the graph for every consumer
        that reads elements instead of ``concat``.
        """
        return torch.is_grad_enabled() and bool(cached) and self.values().requires_grad and cached[0].grad_fn is None

    def _materialized_view_cache_token(self) -> tuple[int, ...] | None:
        r"""Cache versioned layouts without retaining a graph that saves this wrapper."""
        # Inference tensors can mutate without a version counter. A numerical
        # materialization cannot be cached across accesses to that storage.
        token = self._metadata_cache_token()
        if token is None or self._packed_values.is_inference():
            return None
        if torch.is_grad_enabled():
            wrapper_owned = vars(self).get("_unflattened_autograd", False) or vars(self).get(
                "_wrapper_grad_leaf", False
            )
            if (wrapper_owned and self.requires_grad) or self.grad_fn is not None:
                return None
        return token

    # ------------------------------------------------------------------
    # Cached materialized views
    # ------------------------------------------------------------------

    def _tensor_cached_view(self) -> Tensor:
        shape_token = self._materialized_view_cache_token()
        cacheable = shape_token is not None
        cached = self._cached_tensor_view if cacheable else None
        token = (self._cache_version(self.values()), *shape_token) if shape_token is not None else ()
        if (
            cached is not None
            and cached[0] is self.batch_first
            and cached[1] == self.padding_value
            and cached[2] == token
            and not self._storage_cache_dropped_grad((cached[3],))
        ):
            return cached[3]
        batch_leading = self._materialize_batch_leading(self.padding_value)
        tensor = batch_leading if self.batch_first or batch_leading.dim() <= 1 else batch_leading.movedim(0, 1)
        if cacheable:
            self._cached_tensor_view = (self.batch_first, self.padding_value, token, tensor)
        return tensor

    def _mask_cached_view(self) -> Tensor:
        token = self._metadata_cache_token()
        cached = self._cached_mask_view if token is not None else None
        if cached is not None and cached[0] is self.batch_first and cached[1] is self.mask_value and cached[2] == token:
            return cached[3]
        mask = self._materialize_mask()
        if token is not None:
            self._cached_mask_view = (self.batch_first, self.mask_value, token, mask)
        return mask

    @property
    def tensor_mask(self) -> tuple[Tensor, Tensor]:
        r"""
        Return a tuple of padded tensor and mask tensor.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.tensor_mask
            (tensor([[1, 2, 3],
                    [4, 5, 0]]), tensor([[ True,  True,  True],
                    [ True,  True, False]]))
        """
        return self._tensor_cached_view(), self._mask_cached_view()

    @property
    def tensor(self) -> Tensor:
        r"""
        Return a single tensor by padding all the tensors.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.tensor
            tensor([[1, 2, 3],
                    [4, 5, 0]])
        """
        return self._tensor_cached_view()

    @property
    def mask(self) -> Tensor:
        r"""
        Padding mask of `tensor`.

        `mask_value` controls which boolean value denotes padding in this mask.
        With the default `mask_value=False`, `True` means valid data.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.mask
            tensor([[ True,  True,  True],
                    [ True,  True, False]])
        """
        return self._mask_cached_view()

    def _mask_squeezes_channel(self) -> bool:
        return self._physical_shape.size(1) > 1 and (self._physical_shape.size(1) - 1) in self._static_dims

    def _materialize_mask(self) -> Tensor:
        batch_size = len(self)
        logical_shape = self._logical_shape
        squeeze_channel = self._mask_squeezes_channel()

        if batch_size == 0:
            mask_shape = logical_shape[:-1] if squeeze_channel else logical_shape
            return torch.empty(mask_shape, dtype=torch.bool, device=self.device)

        if self._physical_shape.size(1) == 0:
            return torch.full((batch_size,), not self.mask_value, dtype=torch.bool, device=self.device)

        effective_shape = logical_shape[:-1] if squeeze_channel else logical_shape
        batch_dim = 0 if self.batch_first else 1
        non_batch_sizes = [effective_shape[i] for i in range(len(effective_shape)) if i != batch_dim]

        sizes = self._physical_shape[:, :-1] if squeeze_channel else self._physical_shape
        sizes = sizes.to(device=self.device, dtype=torch.long)

        valid = _batch_leading_valid_mask_from_sizes(
            sizes,
            non_batch_sizes,
            device=self.device,
        )

        if not self.batch_first:
            valid = valid.movedim(0, 1)
        return valid if not self.mask_value else ~valid

    def _materialize_batch_leading(self, fill_value) -> Tensor:
        r"""Materialize a padded dense tensor with the batch dimension in front."""
        _check_execution_guard(_ExecutionGuardKind.PADDED_MATERIALIZATION, "NestedTensor._materialize_batch_leading")
        logical_shape = self._logical_shape
        batch_size = len(self)
        if self._physical_shape.size(1) == 0:
            return self.values().reshape((batch_size,))

        tensor_shape = list(logical_shape)
        tensor_shape.pop(0 if self.batch_first else 1)
        batch_leading = self.values().new_full((batch_size, *tensor_shape), fill_value)
        # Empty index assignments preserve the same value and gradient contract
        # without a Python guard on a data-derived packed extent.
        static_order = tuple(sorted(self._static_dims))
        values_order = (0, *(1 + self._static_dims.index(dim) for dim in static_order))
        values = self.values().permute(values_order)
        batch_leading[self._packed_dense_index(device=batch_leading.device)] = values
        return batch_leading

    def _original_shapes(self) -> tuple[torch.Size, ...]:
        if self._element_shapes is not None:
            return tuple(torch.Size(shape) for shape in self._element_shapes)
        if not _is_fake_tensor(self._physical_shape):
            if self._persistent_ragged_offsets() is not None:
                # Tensor-backed explicit layouts have a fixed, exact physical
                # rank.  Their trailing zeros are real dimensions rather than
                # padding columns (for example an empty square is ``(0, 0)``).
                return tuple(torch.Size(row) for row in self._physical_shape.tolist())
            return tuple(torch.Size(type(self)._trim_shape(row)) for row in self._physical_shape.tolist())
        raise RuntimeError("NestedTensor shape metadata is unavailable for this instance.")

    def values(self) -> Tensor:
        r"""Return differentiable packed values without padded entries."""
        return _read_packed_values(self)

    @property
    def concat(self) -> Tensor:
        r"""
        Flatten elements and concatenate along the ragged dimension (no padding).

        This is particularly useful when calculating loss or passing `Linear` to avoid unnecessary computation.
        Use `values()` to read packed values inside `torch.compile`.

        Examples:
            >>> nested_tensor = NestedTensor([torch.randn(9, 8), torch.randn(11, 8)])
            >>> nested_tensor.values().shape
            torch.Size([20, 8])
            >>> nested_tensor = NestedTensor([torch.randn(9, 9, 8), torch.randn(11, 11, 8)])
            >>> nested_tensor.values().shape
            torch.Size([202, 8])
            >>> nested_tensor = NestedTensor([torch.randn(9, 9, 8, 6), torch.randn(11, 11, 8, 6)])
            >>> nested_tensor.values().shape
            torch.Size([202, 8, 6])
            >>> nested_tensor = NestedTensor([torch.randn(9, 9, 8, 7), torch.randn(11, 11, 8, 6)])
            >>> nested_tensor.values().shape
            torch.Size([1293, 8])
            >>> nested_tensor = NestedTensor([torch.randn(1, 9, 9, 5), torch.randn(1, 11, 11, 5)])
            >>> nested_tensor.values().shape
            torch.Size([202, 1, 5])
        """
        return _read_packed_values(self)

    @concat.setter
    def concat(self, values: Tensor) -> None:
        raise AttributeError("NestedTensor.values() is read-only")

    @property
    def packed_dim_order(self) -> tuple[int, ...]:
        r"""Logical element dimensions in physical packed-storage order.

        The tuple is a read-only structural descriptor.  Identity order means
        packed storage follows the element's logical dimension order; operations
        that permute logical dimensions may retain the same packed values while
        changing this mapping.
        """
        return self._permutation

    @property
    def ragged_dims(self) -> tuple[int, ...]:
        r"""Logical element dimensions represented by packed ragged levels.

        The order is stable when ``ragged_dims`` was declared at construction,
        even when all elements in a particular batch happen to have equal sizes.
        """
        return self._ragged_dims

    def concatenate(self) -> tuple[Tensor, tuple[torch.Size, ...]]:
        r"""
        Concatenate tensors in padding dimension and return structural information for reconstruction.

        Returns:
            A tuple containing:
            - concat_tensor: The concatenated tensor (same as .values() property)
            - shapes: Tuple of original tensor shapes carrying ``ragged_dims`` and
              ``packed_dim_order`` for lossless reconstruction. Converting it to a
              plain tuple discards the packed layout and requests canonical reconstruction.

        Examples:
            >>> nested_tensor = NestedTensor([torch.randn(9, 8), torch.randn(11, 8)])
            >>> concat_tensor, shapes = nested_tensor.concatenate()
            >>> concat_tensor.shape
            torch.Size([20, 8])
            >>> shapes
            (torch.Size([9, 8]), torch.Size([11, 8]))
            >>> reconstructed = NestedTensor.from_concatenated(concat_tensor, shapes)
            >>> torch.equal(nested_tensor.tensor, reconstructed.tensor)
            True
        """
        batch_size = len(self._offsets) - 1
        if batch_size == 0:
            return torch.empty(0, dtype=self.values().dtype, device=self.device), ()
        return self.values(), ConcatenatedShapes(self._original_shapes(), self._permutation, self._ragged_dims)

    # ------------------------------------------------------------------
    # Container protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        r"""Return the number of tensors in the batch."""
        if not hasattr(self, "_offsets"):
            with torch._C.DisableTorchFunctionSubclass():
                full_size = torch.Tensor.size(self)
            if len(full_size) == 0:
                return 0
            batch_dim = 0 if getattr(self, "batch_first", True) else (1 if len(full_size) > 1 else 0)
            return int(full_size[batch_dim])
        return len(self._offsets) - 1

    def __repr__(self):
        r"""Return a human-readable string representation of the NestedTensor."""
        if torch._dynamo.is_compiling():
            try:
                shape = tuple(self.size())
            except Exception:
                shape = "?"
            return (
                f"{self.__class__.__name__}(shape={shape}, dtype={self.dtype}, "
                f"device={self.device}, batch_first={getattr(self, 'batch_first', True)})"
            )

        try:
            from torch._subclasses.fake_tensor import is_fake

            for name in ("_packed_values", "_offsets", "_physical_shape"):
                value = self.__dict__.get(name)
                if isinstance(value, Tensor) and is_fake(value):
                    shape = tuple(self.size())
                    return (
                        f"{self.__class__.__name__}(shape={shape}, dtype={self.dtype}, "
                        f"device={self.device}, batch_first={getattr(self, 'batch_first', True)})"
                    )
        except Exception:
            pass

        if not all(name in self.__dict__ for name in ("_packed_values", "_offsets", "_physical_shape")):
            try:
                shape = tuple(self.size())
            except Exception:
                shape = "?"
            return (
                f"{self.__class__.__name__}(shape={shape}, dtype={self.dtype}, "
                f"device={self.device}, batch_first={getattr(self, 'batch_first', True)})"
            )

        if len(self) == 0:
            return self.__class__.__name__ + "()"

        storage = self._storage
        truncated = len(storage) > 10
        if truncated:
            storage = storage[:5]

        indent = "    "

        # Strip "tensor(" wrapper from each element's repr,
        # keeping PyTorch's internal number formatting (precision, alignment).
        data_parts = []
        for t in storage:
            s = repr(t)
            paren_idx = s.index("(")
            data = s[paren_idx + 1 : -1]  # noqa: E203
            # Re-indent continuation lines for multi-line element reprs (e.g. 2D tensors)
            if "\n" in data:
                lines = data.split("\n")
                data = lines[0] + "\n" + "\n".join(indent + " " + line.lstrip() for line in lines[1:])
            data_parts.append(data)

        result_lines = [self.__class__.__name__ + "(["]
        for i, part in enumerate(data_parts):
            suffix = "," if i < len(data_parts) - 1 or truncated else ""
            result_lines.append(indent + part + suffix)
        if truncated:
            result_lines.append(indent + f"... ({len(self)} tensors)")
        result_lines.append("])")
        return "\n".join(result_lines)

    def __bool__(self) -> bool:
        r"""NestedTensor follows tensor-style truthiness and never acts like a Python container."""
        raise RuntimeError(
            "Boolean value of NestedTensor is ambiguous. Use .numel(), .any(), .all(), or an explicit reduction."
        )

    def __iter__(self):
        r"""Iterate over the tensors in the batch."""
        _check_execution_guard(_ExecutionGuardKind.ITERATION, "NestedTensor.__iter__")
        return iter(self._storage)

    @staticmethod
    def _operator_result(op, *args):
        try:
            return op(*args)
        except TypeError:
            return NotImplemented

    def __add__(self, other):
        return self._operator_result(torch.add, self, other)

    def __radd__(self, other):
        return self._operator_result(torch.add, other, self)

    def __sub__(self, other):
        return self._operator_result(torch.sub, self, other)

    def __rsub__(self, other):
        return self._operator_result(torch.sub, other, self)

    def __mul__(self, other):
        return self._operator_result(torch.mul, self, other)

    def __rmul__(self, other):
        return self._operator_result(torch.mul, other, self)

    def __truediv__(self, other):
        return self._operator_result(torch.true_divide, self, other)

    def __rtruediv__(self, other):
        return self._operator_result(torch.true_divide, other, self)

    def __floordiv__(self, other):
        return self._operator_result(torch.floor_divide, self, other)

    def __rfloordiv__(self, other):
        return self._operator_result(torch.floor_divide, other, self)

    def __mod__(self, other):
        return self._operator_result(torch.remainder, self, other)

    def __rmod__(self, other):
        return self._operator_result(torch.remainder, other, self)

    def __pow__(self, other):
        return self._operator_result(torch.pow, self, other)

    def __rpow__(self, other):
        return self._operator_result(torch.pow, other, self)

    def __matmul__(self, other):
        return self._operator_result(torch.matmul, self, other)

    def __rmatmul__(self, other):
        return self._operator_result(torch.matmul, other, self)

    def __neg__(self):
        return self._operator_result(torch.neg, self)

    def __abs__(self):
        return self._operator_result(torch.abs, self)

    def __eq__(self, other):  # type: ignore[override]
        r"""Element-wise equality comparison."""
        try:
            return torch.eq(self, other)
        except TypeError:
            return NotImplemented

    def __ne__(self, other):  # type: ignore[override]
        r"""Element-wise inequality comparison."""
        try:
            return torch.ne(self, other)
        except TypeError:
            return NotImplemented

    # Python sets __hash__ = None when __eq__ is overridden in a subclass.
    # Preserve Tensor's identity hash so AOT/torch.compile memoization works.
    __hash__ = Tensor.__hash__

    # ------------------------------------------------------------------
    # Conversion & Factory Methods
    # ------------------------------------------------------------------

    @classmethod
    def from_concatenated(cls, concat_tensor: Tensor, shapes: tuple[torch.Size, ...], **kwargs) -> Self:
        r"""
        Reconstruct a NestedTensor from a concatenated tensor and shape information.

        Args:
            concat_tensor: The concatenated tensor returned by concatenate()
            shapes: Shapes returned by ``concatenate()``, including their packed layout.
                An ordinary shape tuple describes canonical packed-axis order.
            **kwargs (object): Keyword options forwarded to ``NestedTensor.__new__``,
                including dtype, device, gradient, pinning, ragged-dimension and padding options.

        Returns:
            Reconstructed NestedTensor

        Examples:
            >>> nested_tensor = NestedTensor([torch.randn(9, 9, 8), torch.randn(11, 11, 8)])
            >>> concat_tensor, shapes = nested_tensor.concatenate()
            >>> reconstructed = NestedTensor.from_concatenated(concat_tensor, shapes)
            >>> concat_tensor.shape
            torch.Size([202, 8])
            >>> reconstructed.shape
            torch.Size([2, 11, 11, 8])
            >>> torch.equal(nested_tensor.tensor, reconstructed.tensor)
            True
        """
        if not shapes:
            if "dtype" not in kwargs:
                kwargs["dtype"] = concat_tensor.dtype
            if "device" not in kwargs:
                kwargs["device"] = concat_tensor.device
            return cls([], **kwargs)

        num_elements = [shape.numel() for shape in shapes]
        element_shapes = tuple(tuple(int(dim) for dim in shape) for shape in shapes)
        declared_ragged_dims = kwargs.get("ragged_dims")
        if isinstance(shapes, ConcatenatedShapes):
            if declared_ragged_dims is not None and tuple(declared_ragged_dims) != shapes.ragged_dims:
                raise ValueError("ragged_dims must match the concatenated packed layout")
            declared_ragged_dims = shapes.ragged_dims
            kwargs["ragged_dims"] = declared_ragged_dims
            permutation = shapes.packed_dim_order
            varying_dims = declared_ragged_dims
            static_dims = permutation[len(varying_dims) :]
        else:
            if declared_ragged_dims is None:
                varying_dims, static_dims = cls._pack_layout_from_element_shapes(element_shapes)
            else:
                varying_dims, static_dims = cls._pack_layout_from_declared_ragged_dims(
                    element_shapes, declared_ragged_dims
                )
            permutation = varying_dims + static_dims
        identity_permutation = tuple(range(len(element_shapes[0]))) if element_shapes and element_shapes[0] else ()

        # The common sequence layout is already packed in its final order.
        # Retain construction's copy semantics, but avoid slicing it into a
        # Python list only to concatenate those views back into the same shape.
        # In backward this also avoids one scatter per input sequence.
        if (
            cls is NestedTensor
            and type(concat_tensor) is Tensor
            and not _is_compiling()
            and set(kwargs) == {"ragged_dims"}
            and declared_ragged_dims == (0,)
            and all(shape and all(size >= 0 for size in shape) for shape in element_shapes)
            and tuple(concat_tensor.shape) == (sum(shape[0] for shape in element_shapes), *element_shapes[0][1:])
            and _get_current_dispatch_mode() is None
        ):
            sizes = tuple(shape[0] for shape in element_shapes)
            offsets = torch.zeros(len(sizes) + 1, dtype=torch.long)
            torch.cumsum(torch.tensor(sizes, dtype=torch.long), dim=0, out=offsets[1:])
            shape_tensor = torch.tensor(element_shapes, dtype=torch.long)
            values = concat_tensor.clone(memory_format=torch.contiguous_format)
            result = cls._from_packed_raw(
                values,
                offsets,
                shape_tensor,
                permutation=permutation,
                ragged_dims=declared_ragged_dims,
                outer_size=torch.Size((len(sizes), max(sizes), *element_shapes[0][1:])),
                packed_sizes=sizes,
                element_shapes=element_shapes,
                ragged_offsets=(offsets,),
            )
            if _needs_packed_bridge(values):
                return _PackedLikeAutograd.apply(values, _PackedStructureReference(result, mark_dynamic=True))
            return result

        if len(set(shapes)) == 1 and permutation == identity_permutation:
            uniform_shape = shapes[0]
            total_elements = sum(num_elements)
            if concat_tensor.numel() == total_elements:
                try:
                    reshaped = concat_tensor.reshape(len(shapes), *uniform_shape)
                except (RuntimeError, ValueError):
                    # The reshape fast path is opportunistic; a normal unpack fallback
                    # is expected for non-view-compatible inputs.
                    pass
                else:
                    tensors = [t.reshape(uniform_shape) for t in reshaped.unbind(0)]
                    return cls(tensors, **kwargs)

        packed_sizes = tuple(cls._packed_size_from_shape(shape, varying_dims) for shape in element_shapes)
        total_expected = sum(num_elements)
        num_provided = concat_tensor.numel()
        if num_provided != total_expected:
            raise ValueError(
                f"Concatenated tensor has {num_provided} elements "
                f"but expected {total_expected} based on shapes {shapes}"
            )

        tensors = []
        start = 0
        inverse_permutation = cls._inverse_permutation(permutation)
        for shape, packed_size in zip(element_shapes, packed_sizes):
            end = start + packed_size
            chunk = concat_tensor.narrow(0, start, packed_size)
            packed_shape = tuple(shape[dim] for dim in varying_dims) + tuple(shape[dim] for dim in static_dims)
            tensor_data = chunk.reshape(packed_shape)
            if permutation != tuple(range(len(shape))):
                tensor_data = tensor_data.permute(inverse_permutation)
            tensors.append(tensor_data)
            start = end

        return cls(tensors, **kwargs)

    @classmethod
    def from_tensor_mask(cls, tensor: Tensor, mask: Tensor, *, batched: bool = False, **kwargs):
        r"""
        Build a `NestedTensor` object from a padded `Tensor` and corresponding mask `Tensor`.

        Args:
            tensor: Padded Tensor.
            mask: Tensor Mask.
                The mask uses the same convention as ``mask_value``:
                padding positions equal ``mask_value`` and valid positions equal ``not mask_value``.
            batched: When ``True`` and ``mask.ndim == 1``, treat ``mask`` as a per-batch-element
                selector (each ``True`` entry selects a row from ``tensor``) rather than a
                contiguous-prefix length indicator.

        Examples:
            >>> padded_tensor = torch.tensor([[1, 2, 3, 0, 0],
            ...                                [4, 5, 0, 0, 0],
            ...                                [6, 7, 8, 9, 0]])
            >>> mask_tensor = torch.tensor([[1, 1, 1, 0, 0],
            ...                             [1, 1, 0, 0, 0],
            ...                             [1, 1, 1, 1, 0]])
            >>> nested_tensor = NestedTensor.from_tensor_mask(padded_tensor, mask_tensor)
            >>> nested_tensor
            NestedTensor([
                [1, 2, 3],
                [4, 5],
                [6, 7, 8, 9]
            ])
        """
        mask = mask.to(dtype=torch.bool)
        mask_value = kwargs.get("mask_value", False)
        effective_mask = ~mask if mask_value else mask
        kwargs.setdefault("dtype", tensor.dtype)
        batch_first = kwargs.get("batch_first", True)

        if mask.ndim == 1:
            if batched:
                batch_dim = 0 if tensor.dim() <= 1 or batch_first else 1
                if mask.numel() != tensor.size(batch_dim):
                    raise ValueError("Tensor/mask batch dimension mismatch")
                indices = effective_mask.nonzero(as_tuple=False).flatten()
                return cls([tensor.select(batch_dim, int(i)) for i in indices], **kwargs)
            return cls(tensor[effective_mask], **kwargs)
        # ndim >= 2: batch setup is shared, per-element trim differs by rank
        tensor_iter = tensor if batch_first else tensor.transpose(0, 1)
        mask_iter = effective_mask if batch_first else effective_mask.transpose(0, 1)
        if tensor_iter.size(0) != mask_iter.size(0):
            raise ValueError("Tensor/mask batch dimension mismatch: " f"{tensor_iter.size(0)} vs {mask_iter.size(0)}")
        trimmed = []

        if mask.ndim == 2:
            # 1-D per-element mask: only contiguous-prefix masks can be reconstructed
            # via slicing without changing dense semantics.
            counts = mask_iter.sum(dim=1, dtype=torch.long)
            prefix = torch.arange(mask_iter.size(1), device=mask_iter.device, dtype=torch.long).unsqueeze(0)
            prefix = prefix < counts.unsqueeze(1)
            if not torch.equal(mask_iter, prefix):
                raise ValueError(
                    "from_tensor_mask() with 2-D masks requires each row to be a valid prefix mask; "
                    "interior False gaps are not supported."
                )
            for t, count in zip(tensor_iter, counts.tolist()):
                trimmed.append(t[:count])
        else:
            # Each element is a rectangular tensor: holes or unequal child
            # prefixes cannot be retained as validity metadata.
            extents = torch.zeros((mask_iter.size(0), mask_iter.dim() - 1), dtype=torch.long, device=mask_iter.device)
            nonzero = mask_iter.nonzero(as_tuple=False)
            if nonzero.numel() > 0:
                batch_index = nonzero[:, :1].expand(-1, extents.size(1))
                extents.scatter_reduce_(0, batch_index, nonzero[:, 1:] + 1, reduce="amax", include_self=False)
            extent_rows = extents.cpu().tolist()
            for t, em, sizes in zip(tensor_iter, mask_iter, extent_rows):
                coordinates = [torch.arange(extent, device=em.device) for extent in em.shape]
                rectangle = torch.ones_like(em)
                for dim, (coordinate, size) in enumerate(zip(coordinates, sizes)):
                    view_shape = [1] * em.dim()
                    view_shape[dim] = coordinate.numel()
                    rectangle = rectangle & (coordinate < size).view(view_shape)
                if not torch.equal(em, rectangle):
                    raise ValueError(
                        "from_tensor_mask() requires each element mask to be a rectangular prefix; "
                        "nonrectangular validity domains cannot be represented."
                    )
                slices = tuple(slice(0, size) for size in sizes)
                t_slice = t[slices]
                trimmed.append(t_slice)
        return cls(trimmed, **kwargs)

    def _dense_to_packed_values(self, tensor: Tensor) -> Tensor | None:
        r"""
        Convert a batch-aligned dense tensor to ``self``'s packed ``concat`` layout.

        Returns ``None`` when the dense tensor does not cover the current logical
        padded extents and we must fall back to per-element slicing/repacking.
        """
        batch_leading = tensor.to(device=self.device)
        if self.dim() > 1 and not self.batch_first:
            batch_leading = batch_leading.movedim(1, 0)

        logical_shape = list(self.shape)
        if logical_shape:
            batch_dim = 0 if self.dim() <= 1 or self.batch_first else 1
            logical_shape.pop(batch_dim)
        if batch_leading.dim() != len(logical_shape) + 1:
            return None

        dense_sizes = tuple(batch_leading.size(dim + 1) for dim in range(batch_leading.dim() - 1))
        if any(dense_sizes[dim] < size for dim, size in enumerate(logical_shape)):
            return None

        if logical_shape:
            batch_leading = batch_leading[(slice(None), *[slice(0, size) for size in logical_shape])]

        if batch_leading.dim() <= 1:
            return batch_leading.contiguous()

        values = batch_leading[self._packed_dense_index(device=batch_leading.device)]
        static_order = tuple(sorted(self._static_dims))
        packed_order = (0, *(1 + static_order.index(dim) for dim in self._static_dims))
        return values.permute(packed_order).contiguous()

    def _packed_sizes_like(
        self,
        element_shapes: tuple[tuple[int, ...], ...],
        ragged_dims: tuple[int, ...] | None = None,
    ) -> tuple[int, ...]:
        if ragged_dims is None:
            varying_dims, _ = type(self)._pack_layout_from_element_shapes(element_shapes)
        else:
            varying_dims, _ = type(self)._pack_layout_from_declared_ragged_dims(element_shapes, ragged_dims)
        return tuple(type(self)._packed_size_from_shape(shape, varying_dims) for shape in element_shapes)

    def _inherit_tangent_metadata(self, result: Self) -> Self:
        r"""Preserve the native tangent role when rebuilding its coordinate frame."""
        result._is_aot_tangent = getattr(self, "_is_aot_tangent", False)
        return result

    def _packed_like_unchecked_raw(self, packed_values: Tensor) -> Self:
        r"""Rebuild directly when the caller already proved shape compatibility."""
        # The ordinary eager path already owns a validated, unchanged layout.
        # Re-resolving its permutation, ragged axes and persistent offsets for
        # every pointwise operation is unnecessary. Keep tracing/subclass modes
        # on the general constructor, which performs their metadata conversion.
        if (
            type(self) is NestedTensor
            and type(packed_values) is Tensor
            and not _is_compiling()
            and _get_current_dispatch_mode() is None
            and not (_is_fake_tensor(self._offsets) or _is_fake_tensor(self._physical_shape))
        ):
            values = type(self)._maybe_pin_values(packed_values, self._pin_memory)
            result = type(self)._compiled_packed_constructor(
                values,
                self._offsets,
                self._physical_shape,
                self._logical_shape,
                self._permutation,
                self._ragged_dims,
                self._ragged_dims_explicit,
                self.batch_first,
                self.padding_value,
                self.mask_value,
                bool(self._pin_memory and _is_pinned(values)),
                self._packed_sizes,
                self._element_shapes,
                self._persistent_ragged_offsets(),
                self.stride(),
                0,
            )
            self._share_offset_caches(result)
            result._inherit_tensor_backed_dynamic_dims(self)
            binding = vars(self).get("_compile_ragged_extents")
            if binding is not None:
                result._ragged_extents = binding
            result._exact_ragged_maxima = self._exact_ragged_maxima
            return self._inherit_tangent_metadata(result)
        result = type(self)._from_packed_raw(
            packed_values,
            self._offsets,
            self._physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=self._logical_shape,
            packed_sizes=self._packed_sizes,
            element_shapes=self._element_shapes,
            ragged_offsets=self._persistent_ragged_offsets(),
            validate=False,
            logical_strides=self.stride(),
        )
        if (
            self._cached_hierarchical_offsets is not None
            and result._offsets is self._offsets
            and result._physical_shape is self._physical_shape
        ):
            result._cached_hierarchical_offsets = self._cached_hierarchical_offsets
        binding = vars(self).get("_compile_ragged_extents")
        if binding is not None:
            result._ragged_extents = binding
        result._exact_ragged_maxima = self._exact_ragged_maxima
        return self._inherit_tangent_metadata(result)

    @torch.compiler.allow_in_graph
    def _packed_like_unchecked(self, packed_values: Tensor, *, reuse_wrapper: bool = False) -> Self:
        r"""Rebuild from compatible packed values, preserving compiled autograd edges."""
        # torch.func already owns the numerical child; rebuilding its geometry
        # must not introduce a second wrapper-owned derivative edge.
        if torch._C._are_functorch_transforms_active() and (
            torch._C._functorch.is_gradtrackingtensor(packed_values)
            or torch._C._functorch.is_batchedtensor(packed_values)
        ):
            return self._packed_like_unchecked_raw(packed_values)
        # A layout-changing handler has just constructed a private wrapper with
        # these exact values. Attach its autograd edge in place rather than
        # constructing another identical wrapper. Callers must never request
        # reuse for an already exposed input or output.
        if (
            reuse_wrapper
            and not _is_compiling()
            and type(self) is NestedTensor
            and type(packed_values) is Tensor
            and packed_values is self._packed_values
            and _get_current_dispatch_mode() is None
            and not (_is_fake_tensor(self._offsets) or _is_fake_tensor(self._physical_shape))
            and torch._C._autograd._top_saved_tensors_default_hooks(True) is None
        ):
            if _needs_packed_bridge(packed_values):
                return _PackedLikeAutograd.apply(packed_values, _PackedStructureReference(self, reuse_wrapper=True))
            return self
        if _is_compiling() or _needs_packed_bridge(packed_values):
            return _PackedLikeAutograd.apply(packed_values, _PackedStructureReference(self))
        return self._packed_like_unchecked_raw(packed_values)

    def packed_like(self, packed_values: Tensor) -> Self:
        r"""Wrap packed values with this ``NestedTensor``'s structure.

        ``packed_values`` must have exactly the same shape as :attr:`concat`.
        The returned ``NestedTensor`` shares ``packed_values`` directly, so its
        dtype, device, strides, pinning, and autograd history all come from the
        supplied tensor.  Ragged offsets, element shapes, permutation, logical
        shape, and runtime configuration are inherited from ``self``.

        Args:
            packed_values: Dense packed storage for the returned
                ``NestedTensor``.

        Returns:
            A ``NestedTensor`` with ``self``'s structure and
            ``packed_values`` as its packed storage.

        Raises:
            TypeError: If ``packed_values`` is not a dense ``Tensor``.
            ValueError: If its shape differs from ``self.values().shape``.

        Examples:
            >>> reference = NestedTensor([torch.randn(2, 3), torch.randn(4, 3)])
            >>> values = torch.ones_like(reference.values())
            >>> output = reference.packed_like(values)
            >>> output.values() is values
            True
            >>> output.shape == reference.shape
            True
        """
        if (
            not isinstance(packed_values, Tensor)
            or isinstance(packed_values, NestedTensor)
            or packed_values.is_nested
            or packed_values.layout != torch.strided
        ):
            raise TypeError(
                "packed_values must be a dense Tensor with torch.strided layout, "
                f"got {type(packed_values).__name__} with layout "
                f"{getattr(packed_values, 'layout', None)}"
            )
        if packed_values.shape != self.values().shape:
            raise ValueError(
                "packed_values must have exactly the same shape as the reference packed storage, "
                f"got {packed_values.shape} and expected {self.values().shape}"
            )
        pin_memory = _is_pinned(packed_values)
        result = type(self)._from_packed_raw(
            packed_values,
            self._offsets,
            self._physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=pin_memory,
            outer_size=self._logical_shape,
            packed_sizes=self._packed_sizes,
            element_shapes=self._element_shapes,
            ragged_offsets=self._persistent_ragged_offsets(),
            validate=False,
        )
        if not _is_compiling() and self._same_row_splits(result):
            self._share_offset_caches(result)
        if (
            self._cached_hierarchical_offsets is not None
            and result._offsets is self._offsets
            and result._physical_shape is self._physical_shape
        ):
            result._cached_hierarchical_offsets = self._cached_hierarchical_offsets
        binding = vars(self).get("_compile_ragged_extents")
        if binding is not None:
            result._ragged_extents = binding
        result._exact_ragged_maxima = self._exact_ragged_maxima
        self._inherit_tangent_metadata(result)
        if _is_compiling() or _needs_packed_bridge(packed_values):
            result = result._packed_like_unchecked(packed_values, reuse_wrapper=True)
            if not _is_compiling():
                result._mark_tensor_backed_dynamic_dims()
        return result

    def packed_with_static_tail(self, packed_values: Tensor) -> Self:
        r"""Wrap packed values after replacing this tensor's static tail.

        This operation preserves every declared ragged level and replaces all
        static element dimensions with ``packed_values.shape[1:]``.  A
        canonical reference may change the number of static dimensions.  An
        explicit tensor-backed reference with one non-leading logical ragged
        dimension may instead replace its existing static dimensions in packed
        order, but must keep the same static rank.  This preserves where those
        dimensions appear in the logical element layout.  The returned tensor
        shares ``packed_values`` directly.

        Args:
            packed_values: Dense packed storage whose leading dimension equals
                ``self.values().shape[0]``.  Remaining dimensions become the new
                static tail.

        Returns:
            A ``NestedTensor`` preserving the declared ragged topology and
            supported packed layout, with ``packed_values`` as its packed
            storage.

        Raises:
            TypeError: If ``packed_values`` is not a dense strided tensor.
            ValueError: If the reference has no ragged dimensions, is neither
                canonical nor a supported tensor-backed non-leading layout,
                changes the static rank of such a non-leading layout, or has a
                mismatched packed leading dimension.

        Examples:
            >>> atoms = NestedTensor([torch.zeros(2), torch.zeros(4)])
            >>> values = torch.randn(6, 3)
            >>> output = atoms.packed_with_static_tail(values)
            >>> [tuple(element.shape) for element in output]
            [(2, 3), (4, 3)]
            >>> output.values() is values
            True
        """
        if (
            not isinstance(packed_values, Tensor)
            or isinstance(packed_values, NestedTensor)
            or packed_values.is_nested
            or packed_values.layout != torch.strided
        ):
            raise TypeError(
                "packed_values must be a dense Tensor with torch.strided layout, "
                f"got {type(packed_values).__name__} with layout "
                f"{getattr(packed_values, 'layout', None)}"
            )
        if packed_values.dim() == 0:
            raise ValueError("packed_values must have a leading packed dimension")

        ragged_rank = len(self._ragged_dims)
        canonical_ragged_dims = tuple(range(ragged_rank))
        canonical_order = tuple(range(len(self._permutation)))
        if ragged_rank == 0:
            raise ValueError("packed_with_static_tail requires at least one ragged dimension")
        canonical_layout = self._ragged_dims == canonical_ragged_dims and self._permutation == canonical_order
        nonleading_tensor_backed_layout = (
            self._ragged_dims_explicit
            and ragged_rank == 1
            and self._ragged_dims[0] != 0
            and self._permutation[0] == self._ragged_dims[0]
            and self._persistent_ragged_offsets() is not None
        )
        if not canonical_layout and not nonleading_tensor_backed_layout:
            raise ValueError(
                "packed_with_static_tail requires canonical packed order or an explicit tensor-backed "
                "single non-leading ragged dimension, "
                f"got ragged_dims={self._ragged_dims} and packed_dim_order={self._permutation}"
            )
        if _is_compiling():
            from torch.fx.experimental.symbolic_shapes import statically_known_true

            if not statically_known_true(packed_values.shape[0] == self.values().shape[0]):
                # An opaque CPU comparison preserves the check through AOT and keeps errors on the host.
                packed_length = torch.scalar_tensor(packed_values.shape[0], dtype=torch.int64, device="cpu")
                reference_length = torch.scalar_tensor(self.values().shape[0], dtype=torch.int64, device="cpu")
                torch._assert_async(
                    _metadata_tensors_equal(packed_length, reference_length),
                    "packed_values leading dimension must equal the reference packed length",
                )
        elif _is_fake_tensor(packed_values):
            torch._check_value(
                packed_values.shape[0] == self.values().shape[0],
                lambda: "packed_values leading dimension must equal the reference packed length",
            )
        elif packed_values.shape[0] != self.values().shape[0]:
            raise ValueError(
                "packed_values leading dimension must equal the reference packed length, "
                f"got {packed_values.shape[0]} and expected {self.values().shape[0]}"
            )

        static_tail = tuple(packed_values.shape[1:])
        pin_memory = _is_pinned(packed_values)
        if (
            not _is_compiling()
            and type(self) is NestedTensor
            and type(packed_values) is Tensor
            and _get_current_dispatch_mode() is None
            and not torch._C._are_functorch_transforms_active()
            and not (_is_fake_tensor(self._offsets) or _is_fake_tensor(self._physical_shape))
            and torch._C._autograd._top_saved_tensors_default_hooks(True) is None
            and self._pin_memory == pin_memory
            and packed_values.shape == self._packed_values.shape
        ):
            strides, running = [], 1
            for size in reversed(self._logical_shape):
                strides.append(running)
                running *= max(size, 1)
            if self.stride() == tuple(reversed(strides)):
                return self._packed_like_unchecked(packed_values)
        if canonical_layout:
            physical_shape, packed_sizes, element_shapes = self._shape_meta_from_components(
                keep_dims=self._ragged_dims,
                suffix=static_tail,
            )
            permutation = tuple(range(ragged_rank + len(static_tail)))
            ragged_dims = canonical_ragged_dims
            outer_size = self._logical_shape_from_components(
                keep_dims=self._ragged_dims,
                suffix=static_tail,
            )
        else:
            static_dims = self._static_dims
            if len(static_tail) != len(static_dims):
                raise ValueError(
                    "packed_with_static_tail requires a non-leading ragged layout to keep the same "
                    "number of packed static dimensions, "
                    f"got {len(static_tail)} and expected {len(static_dims)}"
                )
            replacements = dict(zip(static_dims, static_tail))
            # This is the production packed path: update the fixed-rank tensor metadata
            # directly instead of rebuilding one Python shape tuple per sample.  Dropping
            # those legacy caches also ensures that outputs remain layout-dynamic when an
            # eager reference enters a compiled graph.
            physical_shape = self._physical_shape
            if _is_fake_tensor(packed_values) and not _is_fake_tensor(physical_shape):
                from torch._subclasses.fake_tensor import maybe_get_fake_mode

                fake_mode = maybe_get_fake_mode(packed_values)
                if fake_mode is not None:
                    physical_shape = fake_mode.from_tensor(physical_shape, static_shapes=True, trace=False)
            physical_shape = physical_shape.clone()
            for dim, size in replacements.items():
                physical_shape[:, dim] = size
            packed_sizes = None
            element_shapes = None
            permutation = self._permutation
            ragged_dims = self._ragged_dims
            outer_size = self._logical_shape_from_components(replace_dims=replacements)
        if len(self) == 0:
            packed_sizes = ()
            element_shapes = ()
        result = type(self)._from_packed_raw(
            packed_values,
            self._offsets,
            physical_shape,
            permutation=permutation,
            ragged_dims=ragged_dims,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=pin_memory,
            outer_size=outer_size,
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            ragged_offsets=self._persistent_ragged_offsets(),
            validate=False,
        )
        result._exact_ragged_maxima = self._exact_ragged_maxima
        self._inherit_tangent_metadata(result)
        if _is_compiling() or _needs_packed_bridge(packed_values):
            return result._packed_like_unchecked(packed_values)
        return result

    def packed_with_lengths(self, packed_values: Tensor, lengths: Tensor) -> Self:
        r"""Wrap packed values with new leading ragged lengths.

        ``lengths`` defines one canonical leading ragged dimension and
        ``packed_values.shape[1:]`` defines the static tail.  The reference
        supplies only the batch size, subclass, and runtime configuration; its
        existing ragged lengths are replaced.  Both packed values and their
        autograd history are shared without copying. Compiled reconstruction
        keeps offsets and element shapes as tensor-backed graph data, so fixed
        batch sizes do not create per-element Python output metadata.

        Args:
            packed_values: Dense packed storage with shape
                ``(sum(lengths), *static_tail)``.
            lengths: One-dimensional CPU integer tensor with one non-negative
                length per batch element.

        Returns:
            A canonical one-ragged-dimension ``NestedTensor`` backed directly
            by ``packed_values``.

        Raises:
            TypeError: If either tensor has an unsupported type, dtype, or
                layout.
            ValueError: If ``lengths`` is not valid one-dimensional CPU
                metadata, has the wrong batch size, contains a negative value,
                or does not sum to the packed leading dimension.

        Examples:
            >>> reference = NestedTensor([torch.zeros(4, 2), torch.zeros(6, 2)])
            >>> lengths = torch.tensor([2, 3])
            >>> values = torch.randn(5, 7)
            >>> output = reference.packed_with_lengths(values, lengths)
            >>> [tuple(element.shape) for element in output]
            [(2, 7), (3, 7)]
            >>> output.values() is values
            True
        """
        if (
            not isinstance(packed_values, Tensor)
            or isinstance(packed_values, NestedTensor)
            or packed_values.is_nested
            or packed_values.layout != torch.strided
        ):
            raise TypeError(
                "packed_values must be a dense Tensor with torch.strided layout, "
                f"got {type(packed_values).__name__} with layout "
                f"{getattr(packed_values, 'layout', None)}"
            )
        if packed_values.dim() == 0:
            raise ValueError("packed_values must have a leading packed dimension")
        if (
            not isinstance(lengths, Tensor)
            or isinstance(lengths, NestedTensor)
            or lengths.is_nested
            or lengths.layout != torch.strided
        ):
            raise TypeError(
                "lengths must be a dense Tensor with torch.strided layout, "
                f"got {type(lengths).__name__} with layout {getattr(lengths, 'layout', None)}"
            )
        if lengths.device.type != "cpu":
            raise ValueError(f"lengths must be on CPU, got {lengths.device}")
        if lengths.dtype.is_floating_point or lengths.dtype.is_complex or lengths.dtype == torch.bool:
            raise TypeError(f"lengths must use an integer dtype, got {lengths.dtype}")
        if lengths.dim() != 1:
            raise ValueError(f"lengths must be one-dimensional, got shape {tuple(lengths.shape)}")
        if lengths.numel() != len(self):
            raise ValueError(
                "lengths must contain one value per batch element, "
                f"got {lengths.numel()} values for batch size {len(self)}"
            )
        symbolic_lengths = _is_fake_tensor(lengths)
        if symbolic_lengths:
            if not _is_fake_tensor(packed_values):
                raise ValueError(
                    "FakeTensor lengths require FakeTensor packed_values; "
                    "pass concrete CPU lengths for standalone FakeTensor reconstruction"
                )
            torch._assert_async(torch.all(lengths >= 0), "lengths must be non-negative")
            torch._assert_async(
                lengths.sum() == packed_values.shape[0],
                "lengths must sum to the packed values leading dimension",
            )
        else:
            if bool(torch.any(lengths < 0)):
                raise ValueError("lengths must be non-negative")
            packed_length = int(lengths.sum().item())
            if packed_length != packed_values.shape[0]:
                raise ValueError(
                    "lengths must sum to the packed values leading dimension, "
                    f"got sum {packed_length} and packed length {packed_values.shape[0]}"
                )

        static_tail = tuple(packed_values.shape[1:])
        physical_rank = 1 + len(static_tail)
        if lengths.numel():
            tail_shape = lengths.new_empty((lengths.numel(), len(static_tail)), dtype=torch.long)
            for dim, size in enumerate(static_tail):
                tail_shape[:, dim] = size
            physical_shape = torch.cat((lengths.to(dtype=torch.long).reshape(-1, 1), tail_shape), dim=1)
        else:
            physical_shape = lengths.new_empty((0, physical_rank), dtype=torch.long)
        offsets = torch.nn.functional.pad(lengths.to(dtype=torch.long).cumsum(0), (1, 0))
        max_length = cast(int, lengths.max().item()) if lengths.numel() else 0
        if self.batch_first:
            logical_shape = torch.Size((len(self), max_length, *static_tail))
        else:
            logical_shape = torch.Size((max_length, len(self), *static_tail))
        pin_memory = _is_pinned(packed_values)
        result = type(self)._from_packed_raw(
            packed_values,
            offsets,
            physical_shape,
            permutation=tuple(range(physical_rank)),
            ragged_dims=(0,),
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=pin_memory,
            outer_size=logical_shape,
            packed_sizes=None,
            element_shapes=None,
            validate=False,
            materialize_python_metadata=False,
        )
        # New lengths own new maxima in both real and symbolic output schemas.
        result._exact_ragged_maxima = True
        result._ragged_extents = result._new_ragged_extents()
        if _is_compiling() or _needs_packed_bridge(packed_values):
            return result._packed_like_unchecked(packed_values)
        return result

    def packed_with_square_lengths(self, packed_values: Tensor, lengths: Tensor) -> Self:
        r"""Wrap packed values as canonical square ragged elements.

        ``lengths`` defines two canonical ragged dimensions with equal sizes,
        so batch element ``i`` has shape
        ``(lengths[i], lengths[i], *packed_values.shape[1:])``.  The reference
        supplies only the batch size, subclass, and runtime configuration; its
        existing topology is not retained.  The returned tensor shares
        ``packed_values`` and its autograd history directly.

        Args:
            packed_values: Dense packed storage with shape
                ``(sum(lengths.square()), *static_tail)``.
            lengths: One-dimensional CPU integer tensor with one non-negative
                length per batch element.

        Returns:
            A canonical two-ragged-dimension ``NestedTensor`` backed directly
            by ``packed_values``.

        Raises:
            TypeError: If either tensor has an unsupported type, dtype, or
                layout.
            ValueError: If ``lengths`` is not valid one-dimensional CPU
                metadata, has the wrong batch size, contains a negative value,
                its squared sizes or their cumulative sum exceed the int64
                metadata range, or they do not sum to the packed leading
                dimension.

        Examples:
            >>> reference = NestedTensor([torch.zeros(1), torch.zeros(1)])
            >>> lengths = torch.tensor([2, 3])
            >>> values = torch.randn(13, 4)
            >>> output = reference.packed_with_square_lengths(values, lengths)
            >>> [tuple(element.shape) for element in output]
            [(2, 2, 4), (3, 3, 4)]
            >>> output.values() is values
            True
        """
        if (
            not isinstance(packed_values, Tensor)
            or isinstance(packed_values, NestedTensor)
            or packed_values.is_nested
            or packed_values.layout != torch.strided
        ):
            raise TypeError(
                "packed_values must be a dense Tensor with torch.strided layout, "
                f"got {type(packed_values).__name__} with layout "
                f"{getattr(packed_values, 'layout', None)}"
            )
        if packed_values.dim() == 0:
            raise ValueError("packed_values must have a leading packed dimension")
        if (
            not isinstance(lengths, Tensor)
            or isinstance(lengths, NestedTensor)
            or lengths.is_nested
            or lengths.layout != torch.strided
        ):
            raise TypeError(
                "lengths must be a dense Tensor with torch.strided layout, "
                f"got {type(lengths).__name__} with layout {getattr(lengths, 'layout', None)}"
            )
        if lengths.device.type != "cpu":
            raise ValueError(f"lengths must be on CPU, got {lengths.device}")
        if lengths.dtype.is_floating_point or lengths.dtype.is_complex or lengths.dtype == torch.bool:
            raise TypeError(f"lengths must use an integer dtype, got {lengths.dtype}")
        if lengths.dim() != 1:
            raise ValueError(f"lengths must be one-dimensional, got shape {tuple(lengths.shape)}")
        if lengths.numel() != len(self):
            raise ValueError(
                "lengths must contain one value per batch element, "
                f"got {lengths.numel()} values for batch size {len(self)}"
            )

        long_lengths = lengths.to(dtype=torch.long)
        symbolic_lengths = _is_fake_tensor(lengths)
        if symbolic_lengths:
            if not _is_fake_tensor(packed_values):
                raise ValueError(
                    "FakeTensor lengths require FakeTensor packed_values; "
                    "pass concrete CPU lengths for standalone FakeTensor reconstruction"
                )
            torch._assert_async(torch.all(long_lengths >= 0), "lengths must be non-negative")
            torch._assert_async(
                torch.all(long_lengths <= _INT64_SQUARE_ROOT_MAX),
                "each squared length must fit in torch.int64",
            )
        else:
            _validate_concrete_square_lengths(long_lengths)

        packed_sizes = long_lengths.square()
        packed_prefix = packed_sizes.cumsum(0)
        if symbolic_lengths:
            torch._assert_async(
                torch.all(packed_prefix >= 0),
                "the cumulative sum of squared lengths must fit in torch.int64",
            )
            torch._assert_async(
                packed_sizes.sum() == packed_values.shape[0],
                "squared lengths must sum to the packed values leading dimension",
            )
        else:
            packed_length = int(packed_sizes.sum().item())
            if packed_length != packed_values.shape[0]:
                raise ValueError(
                    "squared lengths must sum to the packed values leading dimension, "
                    f"got sum {packed_length} and packed length {packed_values.shape[0]}"
                )

        static_tail = tuple(packed_values.shape[1:])
        physical_rank = 2 + len(static_tail)
        if lengths.numel():
            square_shape = long_lengths.reshape(-1, 1).expand(-1, 2)
            tail_shape = long_lengths.new_empty((lengths.numel(), len(static_tail)))
            for dim, size in enumerate(static_tail):
                tail_shape[:, dim] = size
            physical_shape = torch.cat((square_shape, tail_shape), dim=1)
        else:
            physical_shape = long_lengths.new_empty((0, physical_rank))

        outer_offsets = torch.nn.functional.pad(packed_prefix, (1, 0))
        level_zero_offsets = torch.nn.functional.pad(long_lengths.cumsum(0), (1, 0))
        level_one_offsets = _square_row_splits(long_lengths)
        max_length = cast(int, long_lengths.max().item()) if lengths.numel() else 0
        if self.batch_first:
            logical_shape = torch.Size((len(self), max_length, max_length, *static_tail))
        else:
            logical_shape = torch.Size((max_length, len(self), max_length, *static_tail))
        pin_memory = _is_pinned(packed_values)
        # Both ragged axes and their offsets already carry the dynamic shape contract. Marking
        # caller-owned packed storage here would mutate a compiled graph input after Dynamo has
        # installed its guards, forcing an otherwise unnecessary second compilation.
        result = type(self)._from_packed_raw(
            packed_values,
            outer_offsets,
            physical_shape,
            permutation=tuple(range(physical_rank)),
            ragged_dims=(0, 1),
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=pin_memory,
            outer_size=logical_shape,
            packed_sizes=None,
            element_shapes=None,
            ragged_offsets=(level_zero_offsets, level_one_offsets),
            validate=False,
            materialize_python_metadata=False,
            mark_values_dynamic=False,
        )
        result._exact_ragged_maxima = True
        result._ragged_extents = result._new_ragged_extents()
        if _is_compiling() or _needs_packed_bridge(packed_values):
            return result._packed_like_unchecked(packed_values)
        return result

    def packed_with_rectangular_lengths(
        self,
        packed_values: Tensor,
        row_lengths: Tensor,
        column_lengths: Tensor,
    ) -> Self:
        r"""Wrap packed values as canonical rectangular ragged elements.

        Batch element ``i`` has shape
        ``(row_lengths[i], column_lengths[i], *packed_values.shape[1:])``.
        Both ragged axes and their hierarchical row splits remain tensor-backed,
        so a fixed outer batch can reuse one dynamic fullgraph across different
        rectangular layouts. The returned tensor shares ``packed_values`` and
        its autograd history directly.

        Args:
            packed_values: Dense storage with leading length
                ``sum(row_lengths * column_lengths)``.
            row_lengths: One-dimensional CPU integer row counts.
            column_lengths: One-dimensional CPU integer column counts.

        Returns:
            A canonical two-ragged-dimension ``NestedTensor``.

        Examples:
            >>> reference = NestedTensor([torch.zeros(1), torch.zeros(1)])
            >>> rows, columns = torch.tensor([2, 3]), torch.tensor([4, 1])
            >>> values = torch.randn(11, 5)
            >>> output = reference.packed_with_rectangular_lengths(values, rows, columns)
            >>> [tuple(element.shape) for element in output]
            [(2, 4, 5), (3, 1, 5)]
            >>> output.values() is values
            True
        """
        if (
            not isinstance(packed_values, Tensor)
            or isinstance(packed_values, NestedTensor)
            or packed_values.is_nested
            or packed_values.layout != torch.strided
        ):
            raise TypeError(
                "packed_values must be a dense Tensor with torch.strided layout, "
                f"got {type(packed_values).__name__} with layout "
                f"{getattr(packed_values, 'layout', None)}"
            )
        if packed_values.dim() == 0:
            raise ValueError("packed_values must have a leading packed dimension")

        batch_size = self._physical_shape.shape[0]
        for name, lengths in (("row_lengths", row_lengths), ("column_lengths", column_lengths)):
            if (
                not isinstance(lengths, Tensor)
                or isinstance(lengths, NestedTensor)
                or lengths.is_nested
                or lengths.layout != torch.strided
            ):
                raise TypeError(
                    f"{name} must be a dense Tensor with torch.strided layout, "
                    f"got {type(lengths).__name__} with layout {getattr(lengths, 'layout', None)}"
                )
            if lengths.device.type != "cpu":
                raise ValueError(f"{name} must be on CPU, got {lengths.device}")
            if lengths.dtype.is_floating_point or lengths.dtype.is_complex or lengths.dtype == torch.bool:
                raise TypeError(f"{name} must use an integer dtype, got {lengths.dtype}")
            if lengths.dim() != 1:
                raise ValueError(f"{name} must be one-dimensional, got shape {tuple(lengths.shape)}")
            if lengths.numel() != batch_size:
                raise ValueError(
                    f"{name} must contain one value per batch element, "
                    f"got {lengths.numel()} values for batch size {batch_size}"
                )

        long_rows = row_lengths.to(dtype=torch.long)
        long_columns = column_lengths.to(dtype=torch.long)
        packed_sizes = long_rows * long_columns
        symbolic_lengths = _is_fake_tensor(row_lengths) or _is_fake_tensor(column_lengths)
        if symbolic_lengths:
            if not (
                _is_fake_tensor(row_lengths) and _is_fake_tensor(column_lengths) and _is_fake_tensor(packed_values)
            ):
                raise ValueError(
                    "FakeTensor rectangular lengths require FakeTensor packed_values and matching FakeTensor metadata"
                )
            torch._assert_async(torch.all(long_rows >= 0), "row_lengths must be non-negative")
            torch._assert_async(torch.all(long_columns >= 0), "column_lengths must be non-negative")
            torch._assert_async(
                packed_sizes.sum() == packed_values.shape[0],
                "rectangular lengths must cover the packed values leading dimension",
            )
        else:
            if bool(torch.any(long_rows < 0)):
                raise ValueError("row_lengths must be non-negative")
            if bool(torch.any(long_columns < 0)):
                raise ValueError("column_lengths must be non-negative")
            packed_length = int(packed_sizes.sum().item())
            if packed_length != packed_values.shape[0]:
                raise ValueError(
                    "row_lengths * column_lengths must sum to the packed values leading dimension, "
                    f"got sum {packed_length} and packed length {packed_values.shape[0]}"
                )

        static_tail = tuple(packed_values.shape[1:])
        physical_rank = 2 + len(static_tail)
        if row_lengths.numel():
            rectangular_shape = torch.stack((long_rows, long_columns), dim=1)
            tail_shape = long_rows.new_empty((row_lengths.numel(), len(static_tail)))
            for dim, size in enumerate(static_tail):
                tail_shape[:, dim] = size
            physical_shape = torch.cat((rectangular_shape, tail_shape), dim=1)
        else:
            physical_shape = long_rows.new_empty((0, physical_rank))

        outer_offsets = torch.nn.functional.pad(packed_sizes.cumsum(0), (1, 0))
        level_zero_offsets = torch.nn.functional.pad(long_rows.cumsum(0), (1, 0))
        level_one_offsets = _rectangular_row_splits(long_rows, long_columns)
        max_rows = cast(int, long_rows.max().item()) if row_lengths.numel() else 0
        max_columns = cast(int, long_columns.max().item()) if column_lengths.numel() else 0
        if self.batch_first:
            logical_shape = torch.Size((batch_size, max_rows, max_columns, *static_tail))
        else:
            logical_shape = torch.Size((max_rows, batch_size, max_columns, *static_tail))
        pin_memory = _is_pinned(packed_values)
        result = type(self)._from_packed_raw(
            packed_values,
            outer_offsets,
            physical_shape,
            permutation=tuple(range(physical_rank)),
            ragged_dims=(0, 1),
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=pin_memory,
            outer_size=logical_shape,
            packed_sizes=None,
            element_shapes=None,
            ragged_offsets=(level_zero_offsets, level_one_offsets),
            validate=False,
            materialize_python_metadata=False,
        )
        # Both independent data-derived maxima belong to the current layout.
        result._exact_ragged_maxima = True
        result._ragged_extents = result._new_ragged_extents()
        if _is_compiling() or _needs_packed_bridge(packed_values):
            return result._packed_like_unchecked(packed_values)
        return result

    def nested_like(self, tensor: Tensor, strict: bool = True) -> NestedTensor:
        r"""
        Create a new `NestedTensor` from a `Tensor`.
        The newly created `NestedTensor` will have the same shape as current `NestedTensor`.

        Args:
            tensor: The tensor to be converted to `NestedTensor`.
            strict: Check if the shape of `tensor` is the same as the current `NestedTensor`.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> (nested_tensor == nested_tensor.nested_like(nested_tensor)).all()
            tensor(True)
            >>> tensor = nested_tensor.tensor
            >>> (nested_tensor == nested_tensor.nested_like(tensor)).all()
            tensor(True)
            >>> f = nested_tensor.nested_like(torch.randn(2, 2))
            Traceback (most recent call last):
            ...
            ValueError: The shape of NestedTensor and input tensor does not match, ...
            >>> p = nested_tensor.nested_like(torch.randn(2, 2), False)
            >>> p = nested_tensor.nested_like(torch.randn(3, 3), False)
            Traceback (most recent call last):
            ...
            ValueError: The batch size of NestedTensor and input tensor does not match, 2 != 3
        """

        if isinstance(tensor, NestedTensor):
            if len(self) != len(tensor):
                raise ValueError(
                    "The batch size of NestedTensor and input tensor does not match, " f"{len(self)} != {len(tensor)}"
                )
            if strict and (
                self.shape != tensor.shape
                or self.batch_first != tensor.batch_first
                or not torch.equal(self._physical_shape, tensor._physical_shape)
            ):
                raise ValueError("The shape of NestedTensor and input tensor does not match")
            return cast(NestedTensor, tensor.clone())

        if strict and self.shape != tensor.shape:
            raise ValueError(
                f"The shape of NestedTensor and input tensor does not match, {self.shape} != {tensor.shape}"
            )
        batch_dim = 0 if self.dim() <= 1 or self.batch_first else 1
        if len(self) != tensor.size(batch_dim):
            raise ValueError(
                "The batch size of NestedTensor and input tensor does not match, "
                f"{len(self)} != {tensor.size(batch_dim)}"
            )
        values = self._dense_to_packed_values(tensor)
        if values is not None:
            element_shapes = self._element_shapes
            result = self.__class__._from_packed_raw(
                values,
                self._offsets,
                self._physical_shape,
                permutation=self._permutation,
                ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
                batch_first=self.batch_first,
                padding_value=self.padding_value,
                mask_value=self.mask_value,
                pin_memory=self._pin_memory,
                outer_size=self._logical_shape,
                packed_sizes=self._packed_sizes,
                element_shapes=element_shapes,
                validate=False,
            )
            if _is_compiling() or _needs_packed_bridge(values):
                return result._packed_like_unchecked(values)
            return result
        dense_tensor = tensor.to(device=self.device)
        element_shapes = self._original_shapes()
        new_storage = []
        slices: tuple[int | slice, ...]
        for idx, shape in enumerate(element_shapes):
            if self.batch_first:
                slices = (idx, *[slice(0, int(dim)) for dim in shape])
            else:
                if len(shape) == 0:
                    slices = (idx,)
                else:
                    slices = (slice(0, int(shape[0])), idx, *[slice(0, int(dim)) for dim in shape[1:]])
            # .contiguous() ensures storage elements don't inherit non-trivial
            # strides from the padded tensor (e.g. after transpose).
            new_storage.append(dense_tensor[slices].contiguous())
        return self.__class__(new_storage, dtype=tensor.dtype, **self._meta(include_dtype=False))

    @property
    def occupancy(self) -> float:
        r"""
        Occupancy of the NestedTensor.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6])])
            >>> nested_tensor.occupancy
            0.75
        """
        if len(self) == 0:
            return 0.0
        denom = self.shape.numel()  # type: ignore[union-attr]
        if denom == 0:
            return 0.0
        return self.numel() / denom  # type: ignore[union-attr]

    def to_torch_nested(self) -> Tensor:
        r"""
        Create a `torch.nested.nested_tensor` object from `self`.

        Examples:
            >>> nested_tensor = NestedTensor([[2, 3, 5], [7, 8]])
            >>> nt = nested_tensor.to_torch_nested()
            >>> nt.layout == torch.jagged
            True
            >>> nt.values()
            tensor([2, 3, 5, 7, 8])
        """
        storage = list(self._storage)
        if not storage or all(t.dim() > 0 for t in storage):
            return nested.nested_tensor(storage, layout=torch.jagged)
        return nested.nested_tensor(storage)

    def unbind(self, dim: int = 0) -> tuple[Tensor, ...]:
        r"""
        Unbind the NestedTensor.
        """
        return torch.unbind(self, dim=dim)

    def _maybe_exact_shape_nested_like(self, tensor: object) -> NestedTensor | None:
        r"""
        Convert an exact-shape dense tensor to this NestedTensor's layout.

        This is the shared policy boundary for dense-to-nested alignment used by
        operator helpers: only non-scalar dense tensors with logical shape exactly
        matching ``self.shape`` are converted, and the conversion always uses
        ``nested_like(..., strict=False)``.
        """
        if not isinstance(tensor, Tensor) or isinstance(tensor, type(self)):
            return None
        if tensor.dim() == 0 or tensor.shape != self.shape:
            return None
        return self.nested_like(tensor, strict=False)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def _batch_select_static_position(self, position: int | torch.SymInt, tail_index: tuple = ()) -> Tensor | None:
        r"""Select one ragged position from every batch element without unpacking storage."""
        if self._varying_dims != (0,):
            return None
        if len(self) == 0:
            extent = int(self._max_physical_dims()[0])
            normalized_position = int(position)
            if normalized_position < 0:
                normalized_position += extent
            if normalized_position < 0 or normalized_position >= extent:
                raise IndexError(f"index {position} is out of bounds for dimension 0 with size {extent}")
            return self.values().narrow(0, 0, 0)[(slice(None), *tail_index)]

        if self._packed_sizes is not None:
            lengths = self._packed_sizes
        elif _is_compiling() or _is_fake_tensor(self._offsets):
            if self._permutation != tuple(range(self._physical_shape.size(1))):
                return None
            lengths_tensor = self._offsets[1:] - self._offsets[:-1]
            position_tensor = torch.scalar_tensor(position, dtype=lengths_tensor.dtype, device=lengths_tensor.device)
            local_positions = torch.where(position_tensor < 0, lengths_tensor + position_tensor, position_tensor)
            torch._assert_async(
                torch.all((local_positions >= 0) & (local_positions < lengths_tensor)),
                "index is out of bounds for at least one NestedTensor element",
            )
            offsets = self.packed_offsets(device=self.values().device, dtype=torch.long)
            local_positions = local_positions.to(device=offsets.device, dtype=offsets.dtype)
            selected = self.values().index_select(0, offsets[:-1] + local_positions)
            return selected[(slice(None), *tail_index)] if tail_index else selected
        else:
            lengths = tuple(int(size) for size in (self._offsets[1:] - self._offsets[:-1]).tolist())

        idx = int(position)
        if idx >= 0:
            if any(idx >= int(length) for length in lengths):
                raise IndexError(f"index {position} is out of bounds for at least one NestedTensor element")
            local: Tensor | int = idx
        else:
            normalized: list[int] = []
            for length in lengths:
                idx = int(position)
                idx += int(length)
                if idx < 0 or idx >= int(length):
                    raise IndexError(f"index {position} is out of bounds for at least one NestedTensor element")
                normalized.append(idx)
            local = torch.as_tensor(normalized, dtype=torch.long, device=self.values().device)

        offsets = self._offsets[:-1].to(device=self.values().device, dtype=torch.long)
        selected = self.values().index_select(0, offsets + local)
        if tail_index:
            selected = selected[(slice(None), *tail_index)]
        return selected

    def _packed_paired_index(self, index: tuple) -> Tensor | None:
        r"""Select per-sample points through packed rows for paired integer indices."""
        if (
            not self.batch_first
            or self._physical_shape.size(1) != 2
            or self._ragged_dims != (0,)
            or self._permutation != (0, 1)
            or len(index) < 2
        ):
            return None
        batch, points = index[:2]
        if any(
            not isinstance(item, Tensor)
            or isinstance(item, NestedTensor)
            or item.dtype not in (torch.int32, torch.int64)
            for item in (batch, points)
        ) or any(item is not None and not isinstance(item, slice) and type(item) is not int for item in index[2:]):
            return None
        values = self.values()
        if any(item.device.type != "cpu" and item.device != values.device for item in (batch, points)):
            return None
        batch, points = torch.broadcast_tensors(
            batch.to(device=values.device, dtype=torch.long), points.to(device=values.device, dtype=torch.long)
        )
        shape = (*batch.shape, values.shape[1])
        batch = batch.reshape(-1)
        batch = torch.where(batch < 0, batch + len(self), batch)
        offsets = self.packed_offsets(device=values.device, dtype=torch.long)
        lengths = (offsets[1:] - offsets[:-1]).index_select(0, batch)
        points = points.reshape(-1)
        points = torch.where(points < 0, points + lengths, points)
        rows = offsets[:-1].index_select(0, batch) + points
        # An invalid local point must fail native indexing, rather than read a
        # neighbouring sample or a padded value.
        rows = torch.where((points >= 0) & (points < lengths), rows, values.shape[0])
        result = values.index_select(0, rows).reshape(shape)
        return result[(slice(None),) * (len(shape) - 1) + index[2:]]

    def _packed_physical_slice(self, rest: tuple) -> Self | None:
        r"""Slice packed physical dims when the batch dim is untouched."""
        physical_rank = int(self._physical_shape.size(1))
        if len(rest) > physical_rank:
            return None
        index = tuple(rest) + (slice(None),) * (physical_rank - len(rest))
        if not all(isinstance(selector, slice) for selector in index):
            return None
        if any(selector.step is not None and selector.step <= 0 for selector in index):
            raise ValueError("step must be greater than zero")

        if all(index[dim] == slice(None) for dim in self._varying_dims):
            result = self
            for physical_dim, selector in enumerate(index):
                if selector != slice(None):
                    batch_dim = 0 if result.batch_first or result.dim() == 1 else 1
                    logical_dim = physical_dim + (physical_dim >= batch_dim)
                    result = torch.ops.aten.slice.Tensor(
                        result,
                        logical_dim,
                        selector.start,
                        selector.stop,
                        1 if selector.step is None else selector.step,
                    )
            return result
        if not self.batch_first:
            return None

        static_dims = self._static_dims
        static_lookup = {dim: axis for axis, dim in enumerate(static_dims)}
        varying_dims = self._varying_dims
        if len(varying_dims) > 1 and any(index[dim] != slice(None) for dim in varying_dims):
            if self._element_shapes is not None and any(len(shape) != physical_rank for shape in self._element_shapes):
                return None
            result = self
            if _is_compiling() or _is_fake_tensor(self._physical_shape):
                from .aten_functions import _packed_symbolic_ragged_slice

                selectors = {dim: index[dim] for dim in varying_dims if index[dim] != slice(None)}
                result = _packed_symbolic_ragged_slice(self, selectors)
                result = result._packed_like_unchecked(result._packed_values, reuse_wrapper=True)
                result._gathered_subset = True
                index = tuple(slice(None) if dim in selectors else selector for dim, selector in enumerate(index))
            for dim, selector in enumerate(index, start=1):
                if selector != slice(None):
                    result = torch.ops.aten.slice.Tensor(result, dim, selector.start, selector.stop, selector.step or 1)
            return result
        physical_dims = list(self._max_physical_dims())
        value_index: list[slice] = [slice(None)] * self.values().dim()
        replace_dims: dict[int, int] = {}
        ragged_selector: tuple[int, slice] | None = None
        changed = False
        for dim, selector in enumerate(index):
            axis = static_lookup.get(dim)
            if axis is None:
                if selector.start is None and selector.stop is None and selector.step is None:
                    continue
                if len(varying_dims) != 1 or dim != varying_dims[0] or ragged_selector is not None:
                    return None
                ragged_selector = (dim, selector)
                changed = True
            else:
                size = int(physical_dims[dim])
                start, stop, step = selector.indices(size)
                new_size = len(range(start, stop, step))
                value_index[1 + axis] = slice(start, stop, step)
                replace_dims[dim] = new_size
                physical_dims[dim] = new_size
                changed = changed or start != 0 or stop != size or step != 1
        if not changed:
            return self

        packed_sizes = self._packed_sizes
        offsets = self._offsets
        values = self.values()[tuple(value_index)]
        max_length_binding = vars(self).get("_compile_ragged_extents")
        new_sizes = None
        if ragged_selector is not None:
            ragged_dim, selector = ragged_selector
            if not _is_compiling() and _is_fake_tensor(self._offsets) and self._packed_sizes is not None:
                return None
            lengths = (self._offsets[1:] - self._offsets[:-1]).to(dtype=torch.long)
            _, new_sizes = _packed_slice_bounds(lengths, selector)
            if len(self):
                size_binding, max_length_binding = _packed_slice_size_bindings(new_sizes)
                total = size_binding.shape[0]
            else:
                # Empty batches still retain a logical extent to slice.
                max_length_binding = self._offsets.new_empty(()).expand(physical_dims[ragged_dim])[selector]
                total = values.shape[0]
            torch._check(total <= values.shape[0])
            offsets = torch.nn.functional.pad(new_sizes.cumsum(0), (1, 0)).to(dtype=self._offsets.dtype)
            physical_dims[ragged_dim] = max_length_binding.shape[0]
            replace_dims[ragged_dim] = max_length_binding.shape[0]
            step = min(selector.indices(0)[2], _INT64_MAX)
            offsets_dev = self.packed_offsets(device=values.device, dtype=torch.long)
            starts_dev, sizes_dev = _packed_slice_bounds(offsets_dev[1:] - offsets_dev[:-1], selector)
            new_offsets_dev = torch.nn.functional.pad(sizes_dev.cumsum(0), (1, 0))
            batch_idx = torch.repeat_interleave(
                torch.arange(len(self), device=values.device), sizes_dev, output_size=total
            )
            local_rank = torch.arange(total, device=values.device) - new_offsets_dev.index_select(0, batch_idx)
            gather = offsets_dev.index_select(0, batch_idx) + starts_dev.index_select(0, batch_idx) + local_rank * step
            values = values[gather]
            packed_sizes = None

        element_shapes = None
        if ragged_selector is None and self._element_shapes is not None:
            if any(len(shape) != physical_rank for shape in self._element_shapes):
                return None
            rows = []
            for shape in self._element_shapes:
                row = []
                for dim, size in enumerate(shape):
                    row.append(replace_dims.get(dim, int(size)))
                rows.append(tuple(row))
            element_shapes = tuple(rows)

        new_physical_shape = self._physical_shape.clone()
        for dim, size in replace_dims.items():
            if ragged_selector is not None and dim == ragged_selector[0]:
                new_physical_shape[:, dim] = new_sizes
            else:
                new_physical_shape[:, dim] = size
        result = type(self)._from_packed_raw(
            values,
            offsets,
            new_physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit or ragged_selector is not None else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=self._logical_shape_from_physical_dims(physical_dims),
            packed_sizes=packed_sizes,
            element_shapes=element_shapes,
            ragged_offsets=self._persistent_ragged_offsets() if ragged_selector is None else (offsets,),
            validate=False,
            mark_dynamic=not _is_compiling(),
        )
        if max_length_binding is not None:
            result._ragged_extents = max_length_binding if ragged_selector is None else result._new_ragged_extents()
        result = result._packed_like_unchecked(values, reuse_wrapper=True)
        result._gathered_subset = ragged_selector is not None
        return result

    def _packed_integer_index(self, rest: tuple) -> Self | None:
        r"""Apply basic selections that leave a packed ragged axis."""
        physical_rank = int(self._physical_shape.size(1))
        if len(rest) > physical_rank:
            return None
        selectors = tuple(rest) + (slice(None),) * (physical_rank - len(rest))
        if not any(type(selector) is int for selector in selectors):
            return None
        if any(type(selector) is not int and not isinstance(selector, slice) for selector in selectors):
            return None
        ragged = [selectors[dim] for dim in self._varying_dims if selectors[dim] != slice(None)]
        if ragged and (len(ragged) != 1 or type(ragged[0]) is not int or self._ragged_rank == 1):
            return None
        if any(
            isinstance(selector, slice) and selector.step is not None and selector.step <= 0 for selector in selectors
        ):
            raise ValueError("step must be greater than zero")
        result = self
        removed = 0
        for physical_dim, selector in enumerate(selectors):
            if selector == slice(None):
                continue
            current_dim = physical_dim - removed
            batch_dim = 0 if result.batch_first or result.dim() == 1 else 1
            logical_dim = current_dim + (current_dim >= batch_dim)
            if type(selector) is int:
                result = torch.select(result, logical_dim, selector)
                removed += 1
            else:
                result = torch.ops.aten.slice.Tensor(
                    result, logical_dim, selector.start, selector.stop, 1 if selector.step is None else selector.step
                )
        return cast(Self, result)

    def _packed_newaxis_index(self, rest: tuple) -> Self | None:
        r"""Insert basic ``None`` axes without unpacking an untouched batch."""
        if not self.batch_first or not any(selector is None for selector in rest):
            return None
        physical_rank = int(self._physical_shape.size(1))
        consumed = sum(selector is not None for selector in rest)
        if consumed > physical_rank:
            return None
        selectors = tuple(rest) + (slice(None),) * (physical_rank - consumed)
        if any(
            selector is not None
            and not (
                isinstance(selector, slice)
                and selector.start is None
                and selector.stop is None
                and selector.step is None
            )
            for selector in selectors
        ):
            return None

        result = self
        for logical_dim, selector in enumerate(selectors, start=1):
            if selector is None:
                result = result.unsqueeze(logical_dim)
        return result

    def _empty_batch_like(self) -> Self:
        r"""Return a source-derived empty batch without discarding element-rank topology."""
        outer_size = list(self._logical_shape)
        batch_dim = type(self)._batch_dim_from_logical_shape(self._logical_shape, self.batch_first)
        outer_size[batch_dim] = 0
        result = type(self).from_packed(
            self.values().narrow(0, 0, 0),
            self._offsets.new_zeros((1,)),
            self._physical_shape[:0],
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=torch.Size(outer_size),
            packed_sizes=(),
            element_shapes=(),
            validate=False,
        )
        binding = vars(self).get("_compile_ragged_extents")
        if binding is not None:
            result._ragged_extents = binding
        return result

    def _empty_batch_basic_index(self, rest: tuple) -> Self | None:
        r"""Project a source-derived empty batch through basic element indexing.

        With no physical rows, ``_physical_shape`` cannot report the output
        extents. ``_empty_batch_like`` deliberately retains those maxima in the
        logical shape, so use them as structural extents and rebuild metadata
        without inventing a representative element.
        """
        if len(self) != 0 or not self._ragged_dims_explicit:
            return None

        physical_rank = int(self._physical_shape.size(1))
        selectors: list[tuple[int | None, object]] = []
        old_dim = 0
        for selector in rest:
            if selector is None:
                selectors.append((None, selector))
                continue
            if old_dim >= physical_rank:
                raise IndexError(f"too many indices for NestedTensor with element rank {physical_rank}")
            selectors.append((old_dim, selector))
            old_dim += 1
        while old_dim < physical_rank:
            selectors.append((old_dim, slice(None)))
            old_dim += 1

        if any(
            type(selector) is not int and not isinstance(selector, slice) and selector is not None
            for _, selector in selectors
        ):
            return None

        physical_extents = self._max_physical_dims()
        static_lookup = {dim: axis for axis, dim in enumerate(self._static_dims)}
        static_selectors: dict[int, int | slice] = {}
        old_to_new: dict[int, int] = {}
        inserted_dims: list[int] = []
        projected_extents: list[int] = []

        for dim, selector in selectors:
            if dim is None:
                inserted_dims.append(len(projected_extents))
                projected_extents.append(1)
                continue

            extent = int(physical_extents[dim])
            if type(selector) is int:
                index = int(selector)
                if index < 0:
                    index += extent
                if index < 0 or index >= extent:
                    raise IndexError(f"index {selector} is out of bounds for dimension {dim} with size {extent}")
                if dim in static_lookup:
                    static_selectors[dim] = index
                continue

            assert isinstance(selector, slice)
            if selector.step is not None and selector.step <= 0:
                raise ValueError("step must be greater than zero")
            start, stop, step = selector.indices(extent)
            old_to_new[dim] = len(projected_extents)
            projected_extents.append(len(range(start, stop, step)))
            if dim in static_lookup:
                static_selectors[dim] = slice(start, stop, step)

        values_index = (slice(None), *(static_selectors.get(dim, slice(None)) for dim in self._static_dims))
        values = self.values()[values_index]
        packed_static_dims = [old_to_new[dim] for dim in self._static_dims if dim in old_to_new]
        for dim in inserted_dims:
            values = values.unsqueeze(-1)
            packed_static_dims.append(dim)

        ragged_dims = tuple(old_to_new[dim] for dim in self._ragged_dims if dim in old_to_new)
        static_dims = tuple(dim for dim in range(len(projected_extents)) if dim not in ragged_dims)
        values = values.permute((0, *(1 + packed_static_dims.index(dim) for dim in static_dims)))
        offsets = self._offsets.new_zeros((1,))
        physical_shape = self._physical_shape.new_empty((0, len(projected_extents)))
        ragged_offsets = tuple(offsets for _ in ragged_dims) if ragged_dims else None
        return type(self)._from_packed_raw(
            values,
            offsets,
            physical_shape,
            permutation=ragged_dims + static_dims,
            ragged_dims=ragged_dims,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=self._logical_shape_from_physical_dims(projected_extents),
            packed_sizes=(),
            element_shapes=(),
            ragged_offsets=ragged_offsets,
            validate=False,
        )

    def _meta_after_basic_index(self, rest: tuple, *, include_dtype: bool = True) -> Mapping:
        r"""Return reconstruction metadata after basic indexing of physical element dimensions."""
        meta = dict(self._meta(include_dtype=include_dtype))
        if not self._ragged_dims_explicit:
            return meta

        old_to_new: dict[int, int] = {}
        old_dim = 0
        new_dim = 0
        for selector in rest:
            if selector is None:
                new_dim += 1
                continue
            if old_dim >= self._physical_shape.size(1):
                meta["ragged_dims"] = None
                return meta
            if isinstance(selector, int):
                old_dim += 1
                continue
            if not isinstance(selector, slice):
                # Advanced indexing can reorder dimensions; without explicit
                # provenance it is safer to drop the declaration than guess.
                meta["ragged_dims"] = None
                return meta
            old_to_new[old_dim] = new_dim
            old_dim += 1
            new_dim += 1
        while old_dim < self._physical_shape.size(1):
            old_to_new[old_dim] = new_dim
            old_dim += 1
            new_dim += 1
        meta["ragged_dims"] = tuple(old_to_new[dim] for dim in self._ragged_dims if dim in old_to_new)
        return meta

    def __getitem__(self, index: _Index | tuple[_Index, ...]) -> Tensor | NestedTensor:
        r"""Retrieve element(s) by index, slice, list, tuple, or tensor mask."""
        if not _is_compiling() and _transform_opaque(self):
            return _transform_delegate(torch.Tensor.__getitem__, (self, index), {})
        if isinstance(index, (int, torch.SymInt)):
            if self._packed_sizes is None and (_is_compiling() or _is_fake_tensor(self._offsets)):
                return self._packed_sample(index)
            return self._storage[index]
        if isinstance(index, (slice, list)):
            if isinstance(index, list) and index and all(isinstance(i, bool) for i in index):
                if len(index) != len(self):
                    raise IndexError(f"Boolean index has length {len(index)} but batch size is {len(self)}")
                index = [i for i, flag in enumerate(index) if flag]
            storage = tuple(self._storage[index] if isinstance(index, slice) else [self._storage[i] for i in index])
            if not storage and self._ragged_dims_explicit:
                return self._empty_batch_like()
            return self.__class__(storage, **self._meta(include_dtype=True))
        if isinstance(index, tuple):
            if len(index) == 0:
                return self

            # Expand Ellipsis: ``nt[..., :2]`` on a 4-D NestedTensor becomes
            # ``nt[:, :, :, :2]``.  The batch dim is consumed first, so Ellipsis
            # fills the gap between the number of explicit indices and the total
            # number of logical dimensions.
            if index.count(Ellipsis) > 1:
                raise IndexError("an index can only have a single ellipsis ('...')")
            if Ellipsis in index:
                eidx = index.index(Ellipsis)
                n_explicit = sum(1 for entry in index if entry is not Ellipsis and entry is not None)
                n_expand = self.dim() - n_explicit
                index = index[:eidx] + (slice(None),) * n_expand + index[eidx + 1 :]

            # Python's 0::1 and : spell the same full slice on every axis,
            # including ragged ones whose extents are not known during tracing.
            index = tuple(
                (
                    slice(None)
                    if isinstance(entry, slice)
                    and (entry.start is None or (isinstance(entry.start, int) and entry.start == 0))
                    and entry.stop is None
                    and (entry.step is None or (isinstance(entry.step, int) and entry.step == 1))
                    else entry
                )
                for entry in index
            )

            paired_output = self._packed_paired_index(index)
            if paired_output is not None:
                return paired_output

            batch_index, *rest = index

            symbolic_tensor_metadata = self._packed_sizes is None and (
                _is_compiling() or _is_fake_tensor(self._offsets) or _is_fake_tensor(self._physical_shape)
            )
            if symbolic_tensor_metadata and batch_index == slice(None) and rest:
                newaxis_output = self._packed_newaxis_index(tuple(rest))
                if newaxis_output is not None:
                    return newaxis_output
                integer_output = self._packed_integer_index(tuple(rest))
                if integer_output is not None:
                    return integer_output
                slice_output = self._packed_physical_slice(tuple(rest))
                if slice_output is not None:
                    return slice_output
                first_selector = rest[0]
                if isinstance(first_selector, (int, torch.SymInt)):
                    if self.batch_first:
                        selected = self._batch_select_static_position(first_selector, tuple(rest[1:]))
                        if selected is not None:
                            return selected
                    _compile_unsupported(
                        "NestedTensor select",
                        "tensor-backed per-element index bounds are not implemented",
                    )
                if isinstance(first_selector, slice) and first_selector != slice(None):
                    _compile_unsupported(
                        "NestedTensor slice",
                        "tensor-backed ragged slice metadata is not implemented",
                    )

            if isinstance(batch_index, (Tensor, NestedTensor)):
                return self.tensor[index]

            if isinstance(batch_index, list) and batch_index and all(isinstance(i, bool) for i in batch_index):
                if len(batch_index) != len(self):
                    raise IndexError(f"Boolean index has length {len(batch_index)} but batch size is {len(self)}")
                batch_index = [i for i, flag in enumerate(batch_index) if flag]

            if isinstance(batch_index, (int, torch.SymInt)):
                tensor = self._packed_sample(batch_index) if symbolic_tensor_metadata else self._storage[batch_index]
                if rest:
                    return tensor[tuple(rest)]
                return tensor
            elif isinstance(batch_index, (slice, list)):
                if (
                    self.batch_first
                    and isinstance(batch_index, slice)
                    and batch_index == slice(None)
                    and rest
                    and isinstance(rest[0], int)
                ):
                    static_position = self._batch_select_static_position(rest[0], tuple(rest[1:]))
                    if static_position is not None:
                        return static_position
                if isinstance(batch_index, slice) and batch_index == slice(None) and rest:
                    newaxis_output = self._packed_newaxis_index(tuple(rest))
                    if newaxis_output is not None:
                        return newaxis_output
                    integer_output = self._packed_integer_index(tuple(rest))
                    if integer_output is not None:
                        return integer_output
                    slice_output = self._packed_physical_slice(tuple(rest))
                    if slice_output is not None:
                        return slice_output
                    empty_output = self._empty_batch_basic_index(tuple(rest))
                    if empty_output is not None:
                        return empty_output
                if isinstance(batch_index, slice):
                    selected = self._storage[batch_index]
                else:
                    selected = tuple(self._storage[i] for i in batch_index)
                if rest:
                    rest_tuple = tuple(rest)
                    selected = tuple(t[rest_tuple] for t in selected)
                    meta = self._meta_after_basic_index(rest_tuple, include_dtype=True)
                else:
                    meta = self._meta(include_dtype=True)
                if not selected and self._ragged_dims_explicit:
                    empty = self._empty_batch_like()
                    if not rest:
                        return empty
                    rest_tuple = tuple(rest)
                    projected = empty._empty_batch_basic_index(rest_tuple)
                    if projected is not None:
                        return projected
                return self.__class__(selected, **meta)
            raise ValueError(f"Unsupported batch index type {type(batch_index)}")
        if isinstance(index, NestedTensor):
            if len(self) != len(index):
                raise ValueError(
                    "NestedTensor batch length mismatch between self and index: "
                    f"self={len(self)}, index={len(index)}"
                )
            if (
                index.dtype == torch.bool
                and self.values().dim() == 1
                and self._permutation == tuple(range(self._physical_shape.size(1)))
                and self._has_same_layout(index)
            ):
                op = torch.ops.aten.masked_select.default
                return NestedTensorAtenRegistry[op](op, (self, index), {})
            return self.__class__(
                [t[i] for t, i in zip(self._storage, index._storage)], **self._meta(include_dtype=True)
            )
        if isinstance(index, Tensor):
            if index.dim() == 0 and index.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                return self._storage[int(index.item())]
            if index.dim() == 1:
                if index.dtype in (torch.bool, torch.uint8):
                    if index.numel() != len(self):
                        raise IndexError(f"Boolean index has length {index.numel()} but batch size is {len(self)}")
                    selected = tuple(self._storage[i] for i, flag in enumerate(index.tolist()) if bool(flag))
                    if not selected and self._ragged_dims_explicit:
                        return self._empty_batch_like()
                    return self.__class__(selected, **self._meta(include_dtype=True))
                if index.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                    if index.numel() == 0 and self._ragged_dims_explicit:
                        return self._empty_batch_like()
                    return self.__class__(
                        [self._storage[int(i)] for i in index.tolist()],
                        **self._meta(include_dtype=True),
                    )
            index = self.nested_like(index, strict=False)
            return self.__class__(
                [t[i] for t, i in zip(self._storage, index._storage)], **self._meta(include_dtype=True)
            )
        raise ValueError(f"Unsupported index type {type(index)}")

    def _check_subset_write(self) -> None:
        if self._gathered_subset:
            raise RuntimeError("Cannot modify a gathered ragged selection in place. Use clone() for a writable copy.")

    def __setitem__(self, index: _Index | tuple[_Index, ...], value: Tensor | int | float | bool) -> None:
        r"""
        Set values in the NestedTensor at the specified index.

        Args:
            index: The index to modify. Can be an integer, slice, list, or tuple.
            value: The new value to set. Can be a Tensor or NestedTensor.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor[0] = torch.tensor([6, 7, 8])
            >>> nested_tensor[0]
            tensor([6, 7, 8])
            >>> nested_tensor[1] = torch.tensor([9, 10, 11, 12])
            >>> nested_tensor.shape
            torch.Size([2, 4])
        """
        self._check_subset_write()
        if isinstance(index, int):
            self._invalidate_transient_caches()
            if isinstance(value, NestedTensor):
                if len(value._storage) != 1:
                    raise ValueError(
                        f"When setting with an integer index, value must have a single tensor, but got {len(value)}"
                    )
                value = value._storage[0]
            if not isinstance(value, Tensor):
                value = torch.tensor(value, device=self.device, dtype=self.dtype)
            else:
                value = value.to(device=self.device, dtype=self.dtype)
            if self.requires_grad:
                value.requires_grad_(True)

            # Normalize negative index
            idx = index + len(self) if index < 0 else index
            if idx < 0 or idx >= len(self):
                raise IndexError(f"index {index} is out of range for NestedTensor with {len(self)} elements")
            expected_ndim = self._physical_shape.size(1)
            if value.dim() != expected_ndim:
                raise ValueError(
                    f"Assigned tensor ndim must match existing ndim {expected_ndim}, but got {value.dim()}"
                )

            old_start = int(self._offsets[idx].item())
            old_end = int(self._offsets[idx + 1].item())
            old_size = old_end - old_start
            new_shape_row = torch.tensor(list(value.shape), dtype=self._physical_shape.dtype)

            permutation = self._permutation
            identity_permutation = tuple(range(expected_ndim))
            varying_dims = self._varying_dims
            static_dims = self._static_dims
            packed_size = type(self)._packed_size_from_shape(tuple(int(dim) for dim in value.shape), varying_dims)
            packed_value = value if permutation == identity_permutation else value.permute(permutation)
            suffix_shape = tuple(int(value.shape[dim]) for dim in static_dims)
            new_payload = packed_value.reshape((packed_size, *suffix_shape) if suffix_shape else (packed_size,))
            new_size = packed_size

            if self.values().dim() > 1 and new_payload.shape[1:] != self.values().shape[1:]:
                storage_list = list(self._storage)
                storage_list[idx] = value
                candidate = self.__class__(storage_list, **self._meta())
            else:
                # Derived wrappers share immutable layout tensors. Build and validate
                # replacement metadata before touching numerical storage or aliases.
                shape_tensor = self._physical_shape.clone()
                shape_tensor[idx] = new_shape_row
                offsets = self._offsets.clone()
                offsets[idx + 1 :] += new_size - old_size  # noqa: E203
                values = self._packed_values
                if new_size != old_size:
                    values = torch.cat([self.values()[:old_start], new_payload, self.values()[old_end:]], dim=0)
                candidate = self.__class__._from_packed_raw(
                    values,
                    offsets,
                    shape_tensor,
                    permutation=permutation,
                    ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
                    batch_first=self.batch_first,
                    padding_value=self.padding_value,
                    mask_value=self.mask_value,
                    pin_memory=self._pin_memory,
                )
                if new_size == old_size:
                    self._packed_values[old_start:old_end] = new_payload
            self._packed_values = candidate._packed_values
            self._offsets = candidate._offsets
            self._physical_shape = candidate._physical_shape
            self._logical_shape = candidate._logical_shape
            self._permutation = candidate._permutation
            self._ragged_dims = candidate._ragged_dims
            self._ragged_dims_explicit = candidate._ragged_dims_explicit
            self._element_shapes = candidate._element_shapes
            self._packed_sizes = candidate._packed_sizes
            type(self)._install_persistent_ragged_offsets(self, candidate._persistent_ragged_offsets())
            self._packed_shape = candidate._packed_shape
            self._refresh_mutated_wrapper()
            self._exact_ragged_maxima = candidate._exact_ragged_maxima
        elif isinstance(index, (slice, list)):
            if isinstance(index, list) and index and all(isinstance(i, bool) for i in index):
                if len(index) != len(self):
                    raise IndexError(f"Boolean index has length {len(index)} but batch size is {len(self)}")
                index = [i for i, flag in enumerate(index) if flag]

            if not isinstance(value, Tensor):
                raise TypeError("Replacing complete batch elements requires tensor values")
            if not isinstance(value, NestedTensor):
                if value.dim() > 1 and value.size(0) > 1:
                    value = self.__class__(value.unbind(0), **self._meta())
                else:
                    value = self.__class__([value], **self._meta())

            if isinstance(index, slice):
                start, stop, step = index.indices(len(self))
                indices = range(start, stop, step)
            else:
                indices = index  # type: ignore[assignment]

            if len(indices) != len(value._storage):
                raise ValueError(
                    f"Size mismatch: tried to assign {len(value._storage)} values to {len(indices)} indices"
                )

            storage_list = list(self._storage)
            for i, idx in enumerate(indices):
                storage_list[idx] = value._storage[i]
            self._storage = tuple(storage_list)
        elif isinstance(index, tuple):
            if len(index) == 0:
                return
            # Expand Ellipsis (e.g. ``nt[..., 0] = 0``) the same way __getitem__ does:
            # the batch dim is consumed first, so Ellipsis fills the gap between the
            # explicit indices and the total number of logical dimensions.
            if index.count(Ellipsis) > 1:
                raise IndexError("an index can only have a single ellipsis ('...')")
            if Ellipsis in index:
                eidx = index.index(Ellipsis)
                n_explicit = sum(1 for entry in index if entry is not Ellipsis and entry is not None)
                n_expand = self.dim() - n_explicit
                index = index[:eidx] + (slice(None),) * n_expand + index[eidx + 1 :]
            if len(index) == 1:
                self[index[0]] = value
                return

            first_idx, rest_idx = index[0], index[1:]
            batch_indices: list[int]
            if isinstance(first_idx, int):
                batch_indices = [first_idx]
            elif isinstance(first_idx, (slice, list)):
                if isinstance(first_idx, list) and first_idx and all(isinstance(i, bool) for i in first_idx):
                    if len(first_idx) != len(self):
                        raise IndexError(f"Boolean index has length {len(first_idx)} but batch size is {len(self)}")
                    batch_indices = [i for i, flag in enumerate(first_idx) if flag]
                elif isinstance(first_idx, slice):
                    start, stop, step = first_idx.indices(len(self))
                    batch_indices = list(range(start, stop, step))
                else:
                    batch_indices = list(first_idx)  # type: ignore[arg-type]
            else:
                raise ValueError(f"Unsupported first index type {type(first_idx)}")

            assigned_values: list[Tensor | int | float | bool]
            if isinstance(value, NestedTensor):
                if len(batch_indices) != len(value._storage):
                    raise ValueError(
                        f"Size mismatch: tried to assign {len(value._storage)} values to {len(batch_indices)} indices"
                    )
                assigned_values = list(value._storage)
            else:
                assigned_values = [value] * len(batch_indices)

            elems = list(self._storage)
            for position, idx in enumerate(batch_indices):
                elem = elems[idx].clone()
                elem[rest_idx] = assigned_values[position]
                elems[idx] = elem
            self._storage = tuple(elems)
        else:
            raise ValueError(f"Unsupported index type {type(index)}")

    # ------------------------------------------------------------------
    # Properties: runtime config, dtype, device, requires_grad
    # ------------------------------------------------------------------

    @property
    def batch_first(self) -> bool:
        r"""Whether the logical outer shape uses ``(B, ...)`` instead of ``(..., B, ...)``."""
        return self._batch_first

    @batch_first.setter
    def batch_first(self, value: bool):
        new_value = type(self)._coerce_batch_first(value)
        old_value = getattr(self, "_batch_first", None)
        if old_value is None or old_value == new_value:
            self._batch_first = new_value
            return
        if hasattr(self, "_logical_shape") and len(self._logical_shape) > 1:
            # Keep TensorImpl sizes and its autograd edge aligned with the
            # public layout. The packed payload itself does not move.
            with torch._C.DisableTorchFunctionSubclass(), torch._C._DisableTorchDispatch():
                if self.is_leaf:
                    with torch.no_grad():
                        torch.Tensor.transpose_(self, 0, 1)
                else:
                    torch.Tensor.transpose_(self, 0, 1)
            shape = self._logical_shape
            self._logical_shape = torch.Size((shape[1], shape[0], *shape[2:]))
            # Outer strides describe the logical wrapper, not packed storage.
            # Keep its conventional contiguous metadata so leaf accumulation
            # allocates the same layout as structure-preserving gradients.
            stride: list[int] = []
            running = 1
            for size in reversed(self._logical_shape):
                stride.insert(0, running)
                running *= max(size, 1)
            with torch.no_grad(), torch._C.DisableTorchFunctionSubclass(), torch._C._DisableTorchDispatch():
                torch.Tensor.as_strided_(self, self._logical_shape, stride)
        self._batch_first = new_value
        if hasattr(self, "_cached_tensor_view"):
            self._invalidate_transient_caches()

    @property
    def padding_value(self) -> float:
        r"""Padding fill value used when materializing dense views."""
        return self._padding_value

    @padding_value.setter
    def padding_value(self, value: SupportsFloat):
        new_value = type(self)._coerce_padding_value(value)
        old_value = getattr(self, "_padding_value", None)
        self._padding_value = new_value
        if old_value is None or old_value == new_value:
            return
        if hasattr(self, "_cached_tensor_view"):
            self._cached_tensor_view = None

    @property
    def mask_value(self) -> bool:
        r"""Boolean value used to denote padding positions in generated masks."""
        return self._mask_value

    @mask_value.setter
    def mask_value(self, value: bool):
        new_value = type(self)._coerce_mask_value(value)
        old_value = getattr(self, "_mask_value", None)
        self._mask_value = new_value
        if old_value is None or old_value == new_value:
            return
        if hasattr(self, "_cached_mask_view"):
            self._cached_mask_view = None

    @property
    def dtype(self) -> torch.dtype:  # type: ignore[override]
        r"""Data type of the underlying tensor elements."""
        values = vars(self).get("_packed_values")
        if isinstance(values, Tensor):
            return values.dtype
        return super().dtype

    @dtype.setter
    def dtype(self, value: torch.dtype | None):
        r"""`dtype` is read-only; use `.to(dtype=...)` to convert."""
        raise AttributeError("NestedTensor.dtype is read-only; use .to(dtype=...) to create a converted tensor.")

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        r"""Device on which the underlying tensor data resides."""
        values = vars(self).get("_packed_values")
        if isinstance(values, Tensor):
            return values.device
        return torch.Tensor.device.__get__(self)

    @device.setter
    def device(self, value: torch.device | None):
        r"""`device` is read-only; use `.to(device=...)` to move tensors."""
        raise AttributeError("NestedTensor.device is read-only; use .to(device=...) to create a moved tensor.")

    @property
    def requires_grad(self) -> bool:  # type: ignore[override]
        r"""Whether gradient computation is enabled for this tensor."""
        return super().requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool):
        r"""Enable or disable gradient computation for this tensor."""
        values = vars(self).get("_packed_values")
        if super().requires_grad == value:
            if value and self.is_leaf and isinstance(values, Tensor) and values.is_leaf:
                self._wrapper_grad_leaf = True
            return
        if not self.is_leaf:
            raise RuntimeError("you can only change requires_grad flags of leaf variables")
        if isinstance(values, Tensor) and values.requires_grad != value and not values.is_leaf:
            raise RuntimeError("you can only change requires_grad flags of leaf variables")
        torch.Tensor.requires_grad.__set__(self, value)  # type: ignore[attr-defined]
        if isinstance(values, Tensor) and values.requires_grad != value:
            values.requires_grad_(value)
        # Explicitly enabled leaves own their public autograd edge. Factories
        # wrapping an existing values graph retain that graph's original owner.
        self._wrapper_grad_leaf = value and isinstance(values, Tensor) and values.is_leaf

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _meta(self, *, include_dtype: bool | None = None) -> Mapping:
        r"""Metadata used for structure-preserving reconstruction."""
        if include_dtype is None:
            # Empty reconstructions cannot infer dtype from storage; include it by default.
            include_dtype = self.values().numel() == 0
        if include_dtype:
            return {
                "batch_first": self.batch_first,
                "padding_value": self.padding_value,
                "mask_value": self.mask_value,
                "pin_memory": self._pin_memory,
                "ragged_dims": self._ragged_dims if self._ragged_dims_explicit else None,
                "_lenient_layout": True,
                "device": self.values().device,
                "dtype": self.dtype,
            }
        return {
            "batch_first": self.batch_first,
            "padding_value": self.padding_value,
            "mask_value": self.mask_value,
            "pin_memory": self._pin_memory,
            "ragged_dims": self._ragged_dims if self._ragged_dims_explicit else None,
            "_lenient_layout": True,
            "device": self.values().device,
        }

    def __getstate__(self) -> dict:
        return {
            "_packed_values": self.values(),
            "_offsets": self._offsets,
            "_permutation": self._permutation,
            "_ragged_dims": self._ragged_dims if self._ragged_dims_explicit else None,
            "_physical_shape": self._physical_shape,
            "_logical_shape": self._logical_shape,
            "batch_first": self.batch_first,
            "padding_value": self.padding_value,
            "mask_value": self.mask_value,
            "_pin_memory": self._pin_memory,
            "_packed_sizes": self._packed_sizes,
            "_element_shapes": self._element_shapes,
            "_ragged_offsets": self._persistent_ragged_offsets(),
            "_wrapper_grad_leaf": vars(self).get("_wrapper_grad_leaf", False),
        }

    def __setstate__(self, state: Mapping) -> None:
        self._packed_values = state["_packed_values"]
        self._offsets = state["_offsets"].cpu()
        self._permutation = tuple(int(dim) for dim in state["_permutation"])
        declared_ragged_dims = state["_ragged_dims"]
        self._ragged_dims = type(self)._ragged_dims_from_packed_layout(
            self._packed_values,
            len(self._permutation),
            self._permutation,
            declared_ragged_dims,
        )
        self._ragged_dims_explicit = declared_ragged_dims is not None or bool(self._ragged_dims)
        self._physical_shape = state["_physical_shape"].cpu()
        self._logical_shape = state["_logical_shape"]
        self._set_runtime_config(
            batch_first=state["batch_first"],
            padding_value=state["padding_value"],
            mask_value=state["mask_value"],
        )
        self._pin_memory = bool(
            state["_pin_memory"] and self._packed_values.device.type == "cpu" and self._packed_values.is_pinned()
        )
        self._packed_sizes = state["_packed_sizes"]
        self._element_shapes = state["_element_shapes"]
        serialized_ragged_offsets = state["_ragged_offsets"]
        if serialized_ragged_offsets is not None:
            serialized_ragged_offsets = tuple(level_offsets.cpu() for level_offsets in serialized_ragged_offsets)
        ragged_offsets = type(self)._resolve_persistent_ragged_offsets(
            self._offsets,
            self._physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            ragged_offsets=serialized_ragged_offsets,
        )
        if ragged_offsets is not None:
            self._packed_sizes = None
            self._element_shapes = None
        type(self)._install_persistent_ragged_offsets(self, ragged_offsets)
        # Serialized state intentionally excludes transient caches.
        self._invalidate_transient_caches()
        # A legacy native rebuild also restores a fresh leaf: its original
        # autograd owner is not part of the checkpoint.
        self._wrapper_grad_leaf = self.requires_grad
        self._refresh_packed_shape()
        self._mark_tensor_backed_dynamic_dims()
        self._validate_metadata()
        _share_packed_version_counter(self, self._packed_values)

    def __reduce__(self):
        return (self.__class__._from_state, (self.__getstate__(),))

    def __reduce_ex__(self, _protocol: SupportsIndex):
        r"""Rebuild a canonical outer wrapper while retaining the packed child's layout.

        The numerical child's strides and storage offset survive serialization;
        the old wrapper's view base and virtual storage do not.
        """
        return self.__reduce__()

    @classmethod
    def _from_state(cls, state: dict) -> Self:
        serialized_ragged_offsets = state["_ragged_offsets"]
        if serialized_ragged_offsets is not None:
            serialized_ragged_offsets = tuple(level_offsets.cpu() for level_offsets in serialized_ragged_offsets)
        result = cls._from_packed_raw(
            state["_packed_values"],
            state["_offsets"].cpu(),
            state["_physical_shape"].cpu(),
            permutation=tuple(int(dim) for dim in state["_permutation"]),
            ragged_dims=state["_ragged_dims"],
            batch_first=state["batch_first"],
            padding_value=state["padding_value"],
            mask_value=state["mask_value"],
            pin_memory=state["_pin_memory"],
            outer_size=state["_logical_shape"],
            packed_sizes=state["_packed_sizes"],
            element_shapes=state["_element_shapes"],
            ragged_offsets=serialized_ragged_offsets,
        )
        # Serialization drops the original graph: the restored wrapper owns
        # its fresh leaf instead of the serialized view's former base.
        result._wrapper_grad_leaf = result.requires_grad
        return result

    def __copy__(self):
        r"""Shallow copy: share storage while preserving independent leaf ownership."""
        wrapper_leaf = vars(self).get("_wrapper_grad_leaf", False)
        values = self._packed_values.detach().requires_grad_(self.requires_grad) if wrapper_leaf else self.values()
        result = self.__class__._from_packed_raw(
            values,
            self._offsets,
            self._physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=self._logical_shape,
            packed_sizes=self._packed_sizes,
            element_shapes=self._element_shapes,
            ragged_offsets=self._persistent_ragged_offsets(),
            validate=False,
        )
        result._wrapper_grad_leaf = wrapper_leaf
        return result if wrapper_leaf else result._packed_like_unchecked(values, reuse_wrapper=True)

    def __deepcopy__(self, memo):
        r"""Deep copy: clone storage and preserve independent leaf ownership."""
        wrapper_leaf = vars(self).get("_wrapper_grad_leaf", False)
        values = (
            self._packed_values.detach().clone().requires_grad_(self.requires_grad)
            if wrapper_leaf
            else self.values().clone()
        )
        result = self.__class__._from_packed_raw(
            values,
            self._offsets.clone(),
            self._physical_shape.clone(),
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=self._pin_memory,
            outer_size=self._logical_shape,
            packed_sizes=self._packed_sizes,
            element_shapes=self._element_shapes,
            ragged_offsets=(
                tuple(level_offsets.clone() for level_offsets in self._persistent_ragged_offsets() or ()) or None
            ),
            validate=False,
        )
        result._wrapper_grad_leaf = wrapper_leaf
        if not wrapper_leaf:
            result = result._packed_like_unchecked(values, reuse_wrapper=True)
        memo[id(self)] = result
        return result

    # ------------------------------------------------------------------
    # Tensor-like methods
    # ------------------------------------------------------------------

    def all(self, dim: int | tuple[int, ...] | list[int] | None = None, keepdim: bool = False) -> Tensor:
        r"""
        Tests if all elements in NestedTensor evaluate to True.

        Examples:
            >>> nested_tensor = NestedTensor([torch.ones(2, 4, dtype=torch.bool), torch.ones(3, 5, dtype=torch.bool)])
            >>> nested_tensor.all()
            tensor(True)
            >>> nested_tensor.all(dim=0)
            tensor([True, True])
            >>> nested_tensor.all(dim=0, keepdim=True)
            tensor([[True, True]])
            >>> nested_tensor.all(dim=1)
            NestedTensor([
                [True, True, True, True],
                [True, True, True, True, True]
            ])
            >>> nested_tensor.all(dim=1, keepdim=True)
            NestedTensor([
                [[True, True, True, True]],
                [[True, True, True, True, True]]
            ])
            >>> nested_tensor.batch_first = False
            >>> nested_tensor.all(dim=1)
            tensor([True, True])
            >>> nested_tensor.all(dim=0)
            NestedTensor([
                [True, True, True, True],
                [True, True, True, True, True]
            ])
            >>> nested_tensor.all(dim=-2)
            tensor([True, True])
        """
        return torch.all(self, dim=dim, keepdim=keepdim)

    def any(self, dim: int | tuple[int, ...] | list[int] | None = None, keepdim: bool = False) -> Tensor:
        r"""
        Tests if any elements in NestedTensor evaluate to True.

        Examples:
            >>> nested_tensor = NestedTensor([torch.zeros(2, dtype=torch.bool), torch.ones(3, dtype=torch.bool)])
            >>> nested_tensor.any()
            tensor(True)
            >>> nested_tensor.any(dim=0)
            tensor([False,  True])
        """
        return torch.any(self, dim=dim, keepdim=keepdim)

    def dim(self) -> int:
        r"""
        Number of dimension of the NestedTensor.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.dim()
            2
        """
        if not _is_compiling() and _transform_opaque(self):
            with torch._C.DisableTorchFunctionSubclass():
                return torch.Tensor.dim(vars(self)["_transform_leaf"])
        if not hasattr(self, "_logical_shape"):
            with torch._C.DisableTorchFunctionSubclass():
                return len(torch.Tensor.size(self))
        return len(self._logical_shape)

    def mean(
        self,
        dim: int | tuple[int, ...] | list[int] | None = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,  # type: ignore[name-defined]
    ) -> Tensor | NestedTensor:
        r"""Return the mean value, optionally along a given dimension."""
        return torch.mean(self, dim=dim, keepdim=keepdim, dtype=dtype)

    @property
    def mT(self) -> Self:  # type: ignore[override]
        r"""Matrix transpose over the last two per-element dimensions."""
        ndims = self.dim()
        batch_dim = 0 if self.batch_first else 1
        elem_dims = [d for d in range(ndims) if d != batch_dim]
        if len(elem_dims) < 2:
            raise RuntimeError(
                f"tensor.mT is only supported on matrices or batches of matrices. Got {len(elem_dims)}-D tensor."
            )
        return cast(Self, torch.transpose(self, elem_dims[-2], elem_dims[-1]))

    def numel(self) -> int:
        r"""
        Number of elements in the NestedTensor.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.numel()
            5
        """
        return self.values().numel()

    def permute(self, *dims) -> Self:
        r"""
        Apply permutation to each tensor in the NestedTensor.

        Args:
            *dims (int): The desired ordering of logical dimensions, including the batch dimension.

        Returns:
            NestedTensor: A new NestedTensor with each tensor permuted.

        Examples:
            >>> nested_tensor = NestedTensor([torch.randn(3, 4, 5), torch.randn(2, 4, 5)])
            >>> permuted = nested_tensor.permute(0, 3, 1, 2)
            >>> permuted.shape
            torch.Size([2, 5, 3, 4])
        """
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        return cast(Self, torch.permute(self, dims))

    def moveaxis(self, source, destination) -> Self:
        r"""Move per-element dimensions to new positions."""
        return cast(Self, torch.moveaxis(self, source, destination))

    def movedim(self, source, destination) -> Self:
        r"""Alias for `moveaxis()`."""
        return cast(Self, torch.movedim(self, source, destination))

    # to(), clone(), detach(), contiguous(), half(), float(), double(), etc.
    # are all handled by aten dispatch in aten_functions.py (aten._to_copy, aten.clone,
    # aten.detach). No custom Python methods needed.

    def pin_memory(self, device: torch.device | str | int | None = None) -> Self:
        r"""Pin the underlying tensor memory for faster host-to-device transfer."""
        return type(self).from_packed(
            self.values().pin_memory(device=device),
            self._offsets,
            self._physical_shape,
            permutation=self._permutation,
            ragged_dims=self._ragged_dims if self._ragged_dims_explicit else None,
            batch_first=self.batch_first,
            padding_value=self.padding_value,
            mask_value=self.mask_value,
            pin_memory=True,
            outer_size=self._logical_shape,
            packed_sizes=self._packed_sizes,
            element_shapes=self._element_shapes,
            ragged_offsets=self._persistent_ragged_offsets(),
            validate=False,
        )

    def prod(
        self,
        dim: int | None = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,  # type: ignore[name-defined]
    ) -> Tensor | NestedTensor:
        r"""Return the product of elements, optionally along a given dimension."""
        if dim is None:
            return torch.prod(self, dtype=dtype)
        return torch.prod(self, dim=dim, keepdim=keepdim, dtype=dtype)

    def requires_grad_(self, requires_grad: bool = True):
        r"""Enable gradients in-place; explicit leaves accumulate them in ``self.grad``."""
        self.requires_grad = requires_grad
        return self

    def reshape(self, *shape, **kwargs) -> Self:
        r"""
        Reshape each tensor in the NestedTensor.

        The target also accepts the native ``shape=`` keyword.

        Args:
            *shape (int | tuple[int, ...] | list[int] | torch.Size): Target sizes as separate
                integers or one tuple, list or ``torch.Size``. ``-1`` infers a dimension size.

        Returns:
            NestedTensor: A new NestedTensor with each tensor reshaped.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])])
            >>> reshaped = nested_tensor.reshape(4)
            >>> reshaped.shape
            torch.Size([2, 4])
        """
        from .torch_functions import _reshape_method

        return cast(Self, _reshape_method(self, *shape, **kwargs))

    def repeat_batch(self, repeats: int, *, output_size: int | None = None) -> Self:
        r"""Repeat complete logical batch elements in interleaved order."""
        from .torch_functions import _repeat_interleave_packed_batch

        return cast(Self, _repeat_interleave_packed_batch(self, repeats, output_size=output_size))

    def flatten(self, start_dim: int = 0, end_dim: int = -1):
        r"""Flatten each tensor in the NestedTensor."""
        return torch.flatten(self, start_dim=start_dim, end_dim=end_dim)

    @property
    def shape(self) -> torch.Size:  # type: ignore[override, name-defined]
        r"""
        Alias for `size()`.
        """
        return self.size()

    @overload
    def size(self, dim: None = None) -> torch.Size: ...

    @overload
    def size(self, dim: int) -> int: ...

    def size(self, dim: int | None = None) -> torch.Size | int:
        r"""
        Returns the size of the self `NestedTensor`.

        The returned shape contains logical padded maxima, with ordinary integer
        dimensions in eager execution. Use ``element_sizes()`` to inspect each
        sample's extent or ``reshape_as(reference)`` to restore a ragged layout.

        Args:
            dim: If not specified, the returned value is a `torch.Size`, a subclass of `tuple`.
                If specified, returns an `int` holding the size of that dimension.
                Defaults to `None`.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.size()
            torch.Size([2, 3])
            >>> nested_tensor.size(0)
            2
            >>> nested_tensor[1] = torch.tensor([4, 5, 6, 7])
            >>> nested_tensor.shape
            torch.Size([2, 4])
            >>> nested_tensor.size(1)
            4
        """
        if not _is_compiling() and _transform_opaque(self):
            with torch._C.DisableTorchFunctionSubclass():
                leaf = vars(self)["_transform_leaf"]
                return torch.Tensor.size(leaf) if dim is None else torch.Tensor.size(leaf, dim)
        if hasattr(self, "_logical_shape"):
            full_size = self._logical_shape
        else:
            with torch._C.DisableTorchFunctionSubclass():
                full_size = torch.Tensor.size(self)
        if dim is not None and not -len(full_size) <= dim < len(full_size):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-len(full_size)}, "
                f"{len(full_size) - 1}], but got {dim})"
            )
        if dim is not None:
            return full_size[dim]
        return full_size

    @overload
    def stride(self, dim: None = None) -> tuple[int, ...]: ...

    @overload
    def stride(self, dim: int) -> int: ...

    def stride(self, dim: int | None = None) -> tuple[int, ...] | int:
        r"""Return the native wrapper's logical strides."""
        with torch._C.DisableTorchFunctionSubclass():
            strides = torch.Tensor.stride(self)
        if dim is not None:
            if not -len(strides) <= dim < len(strides):
                raise IndexError(
                    f"Dimension out of range (expected to be in range of [{-len(strides)}, "
                    f"{len(strides) - 1}], but got {dim})"
                )
            return strides[dim]
        return strides

    def sum(
        self,
        dim: int | Sequence[int] | None = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,  # type: ignore[name-defined]
    ) -> Tensor | NestedTensor:
        r"""
        Returns the sum of each tensor over the given dimension(s).

        Args:
            dim: The dimension or dimensions to reduce. If None, sum over all dimensions.
                Supports int, Sequence[int], or None. Negative dimensions are supported.
            keepdim: Whether to retain reduced dimensions with size 1.
            dtype: The desired data type of returned tensor.

        Returns:
            Tensor or NestedTensor depending on the dimensions being reduced.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.sum()
            tensor(15)
            >>> nested_tensor.sum(dim=0)  # when dim=0, sum across batch dimension
            tensor([6, 9])
            >>> nested_tensor.sum(dim=1)
            tensor([6, 9])
            >>> nested_tensor.sum(dim=[0, 1])
            tensor(15)
            >>> nested_tensor.sum(dim=0, keepdim=True)
            tensor([[6, 9]])
            >>> nested_tensor.sum(dtype=torch.float32)
            tensor(15.)
        """
        dims = tuple(dim) if dim is not None and not isinstance(dim, int) else dim
        return torch.sum(self, dim=dims, keepdim=keepdim, dtype=dtype)

    @property
    def T(self) -> Self:  # type: ignore[override]
        r"""Transpose: reverse per-element dims while keeping batch dim fixed."""
        ndims = self.dim()
        if ndims <= 1:
            return self
        batch_dim = 0 if self.batch_first else 1
        elem_dims = [d for d in range(ndims) if d != batch_dim]
        order = list(reversed(elem_dims))
        order.insert(batch_dim, batch_dim)
        return cast(Self, torch.permute(self, tuple(order)))

    def tolist(self) -> list:
        r"""
        Convert a NestedTensor to a list of lists of values.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.tolist()
            [[1, 2, 3], [4, 5]]
        """
        return [t.tolist() for t in self._storage]

    def transpose(self, dim0: int, dim1: int) -> Self:  # type: ignore[valid-type]
        r"""
        Transpose dimensions dim0 and dim1 for each tensor in the NestedTensor.

        Args:
            dim0: First dimension to transpose (in NestedTensor coordinate system).
            dim1: Second dimension to transpose (in NestedTensor coordinate system).

        Returns:
            NestedTensor: A new NestedTensor with each tensor transposed.

        Examples:
            >>> nested_tensor = NestedTensor([torch.randn(3, 4), torch.randn(2, 4)])
            >>> # NestedTensor shape is [2, 3, 4], underlying tensors are [3, 4] and [2, 4]
            >>> transposed = nested_tensor.transpose(1, 2)  # transpose dims 1 and 2
            >>> transposed.shape  # batch dimension is still first
            torch.Size([2, 4, 3])
        """
        return cast(Self, torch.transpose(self, dim0, dim1))

    def swapaxes(self, axis0: int, axis1: int) -> Self:
        r"""Alias for `transpose()`."""
        return cast(Self, torch.swapaxes(self, axis0, axis1))

    def swapdims(self, dim0: int, dim1: int) -> Self:
        r"""Alias for `swapaxes()`."""
        return cast(Self, torch.swapdims(self, dim0, dim1))

    def unsqueeze(self, dim: int) -> Self:  # type: ignore[valid-type]
        r"""
        Unsqueeze each tensor in the NestedTensor by adding a singleton dimension at the specified position.

        Args:
            dim: The dimension at which to add the singleton dimension. This is in the NestedTensor's
                coordinate system (where dim 0 is the batch dimension).

        Returns:
            NestedTensor: A new NestedTensor with each tensor unsqueezed at the specified dimension.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> # Original shape: [2, 3] (batch_size=2, max_seq_len=3)
            >>> unsqueezed = nested_tensor.unsqueeze(1)
            >>> unsqueezed.shape
            torch.Size([2, 1, 3])
            >>> # Now each underlying tensor has shape [1, seq_len] instead of [seq_len]

            >>> nested_tensor_2d = NestedTensor([torch.randn(3, 4), torch.randn(2, 4)])
            >>> # Original shape: [2, 3, 4] (batch_size=2, max_len1=3, max_len2=4)
            >>> unsqueezed_2d = nested_tensor_2d.unsqueeze(2)
            >>> unsqueezed_2d.shape
            torch.Size([2, 3, 1, 4])
            >>> # Now each underlying tensor has shape [len1, 1, len2] instead of [len1, len2]
        """
        return cast(Self, torch.unsqueeze(self, dim))

    def unflatten(self, dim: int, sizes) -> Self:  # type: ignore[valid-type]
        r"""Unflatten one dimension of each tensor in the NestedTensor."""
        return cast(Self, torch.unflatten(self, dim, sizes))

    def roll(self, shifts, dims=None) -> Self:
        r"""Roll each tensor in the NestedTensor along the given dimensions."""
        return cast(Self, torch.roll(self, shifts, dims=dims))

    def rot90(self, k: int = 1, dims: Sequence[int] = (0, 1)) -> Self:
        r"""Rotate each tensor in the NestedTensor by 90 degrees in the given plane."""
        return cast(Self, torch.rot90(self, k, tuple(dims)))

    def view(self, *shape, **kwargs) -> Self:
        r"""
        View each tensor in the NestedTensor with a different shape.

        The native ``size=`` and ``dtype=`` overloads share this entry point.

        Args:
            *shape (int | tuple[int, ...] | list[int] | torch.Size): Target sizes as separate
                integers or one tuple, list or ``torch.Size``. ``-1`` infers a dimension size.

        Returns:
            NestedTensor: A new NestedTensor with each tensor viewed with the new shape.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])])
            >>> viewed = nested_tensor.view(4)  # View each 2x2 tensor as 4
            >>> viewed.shape
            torch.Size([2, 4])
            >>> type(viewed).__name__
            'NestedTensor'
        """
        from .torch_functions import _view_method

        return cast(Self, _view_method(self, *shape, **kwargs))

    def _view_shapes(
        self,
        shape,
        *,
        include_batch=None,
        substitute_ragged=True,
    ) -> list[tuple[int, ...]]:  # type: ignore[valid-type]
        r"""
        Compute per-element view shapes, adjusting ragged dimensions.

        Batch-dim detection rules:
        1. If ``shape[batch_dim]`` does not match the batch size, batch dim is NOT included.
        2. If ``len(shape) != self.dim()``, batch dim IS included (unambiguous).
        3. If ``len(shape) == self.dim()`` (ambiguous), batch dim is included only when
           at least one other dimension matches max_sizes or is -1.

        For ragged dimensions, each target dimension that matches the corresponding
        max size is substituted with the element's actual size. When a target dimension
        matches a max size at a different position (e.g. after inserting a dim), a
        single-candidate search resolves the mapping.
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
            shape = tuple(shape[0])

        batch_dim = 0 if self.batch_first else 1
        batch_size = len(self)

        # Step 1: Determine if batch dim is in the target shape
        detect_batch = include_batch is None
        include_batch = bool(include_batch)
        if detect_batch and len(shape) > batch_dim:
            if shape[batch_dim] == batch_size and len(shape) != self.dim():
                include_batch = True
            elif shape[batch_dim] in (-1, batch_size) and len(shape) == self.dim():
                # Ambiguous: same dim count → confirm via dimension matching
                max_sizes = list(self.size())  # type: ignore[arg-type]
                if max_sizes:
                    max_sizes.pop(batch_dim)
                non_batch = [i for i in range(len(shape)) if i != batch_dim]
                include_batch = any(
                    j < len(max_sizes) and (shape[d] == -1 or shape[d] == max_sizes[j]) for j, d in enumerate(non_batch)
                )

        # Step 2: Strip batch dim from target shape
        target = list(shape)
        if include_batch:
            if target[batch_dim] == -1:
                target[batch_dim] = batch_size
            if target[batch_dim] != batch_size:
                raise ValueError(f"Batch dimension mismatch: expected {batch_size} but got {target[batch_dim]}")
            target.pop(batch_dim)

        # Step 3: Per-element shape adjustment (ragged dim substitution)
        max_sizes = list(self.size())  # type: ignore[arg-type]
        if max_sizes:
            max_sizes.pop(batch_dim)

        element_shapes = self._element_shapes
        if element_shapes is None:
            if _is_compiling() or _is_fake_tensor(self._physical_shape):
                _compile_unsupported(
                    "NestedTensor view/reshape",
                    "tensor-backed per-element view shape remapping is not implemented",
                )
            element_shapes = tuple(tuple(shape) for shape in self._original_shapes())

        view_shapes = []
        for element_shape in element_shapes:
            adjusted = list(target)
            available = list(range(len(max_sizes)))
            for i in range(len(adjusted) if substitute_ragged else 0):
                if adjusted[i] == -1:
                    continue
                # Direct match: same position in max_sizes
                if i < len(max_sizes) and adjusted[i] == max_sizes[i]:
                    adjusted[i] = element_shape[i]
                    if i in available:
                        available.remove(i)
                    continue
                # Indirect match: search remaining positions for unique candidate
                candidates = [j for j in available if max_sizes[j] == adjusted[i]]
                if len(candidates) == 1:
                    j = candidates[0]
                    adjusted[i] = element_shape[j]
                    available.remove(j)
            if adjusted.count(-1) == 1:
                missing = adjusted.index(-1)
                known = 1
                for dim in adjusted:
                    if dim != -1:
                        known *= dim
                element_numel = type(self)._shape_numel(element_shape)
                if known != 0 and element_numel % known == 0:
                    adjusted[missing] = element_numel // known
            view_shapes.append(tuple(adjusted))
        return view_shapes

    def where(self, condition: Tensor, other: Tensor | int | float | complex | bool) -> Self:
        r"""
        Return a NestedTensor of elements selected from either self or other, depending on condition.

        Examples:
            >>> nested_tensor = NestedTensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
            >>> nested_tensor.where(nested_tensor > 2, torch.tensor([[6, 5, 4], [3, 2, 1]]))
            NestedTensor([
                [6, 5, 3],
                [4, 5]
            ])
            >>> nested_tensor.where(nested_tensor > 2, NestedTensor([[6, 5, 4], [3, 2]]))
            NestedTensor([
                [6, 5, 3],
                [4, 5]
            ])
            >>> nested_tensor.where(torch.tensor(True), NestedTensor([[6, 5, 4], [3, 2]]))
            NestedTensor([
                [1, 2, 3],
                [4, 5]
            ])
        """
        return cast(Self, torch.where(condition, self, other))

    def cdist(
        self,
        other: Tensor | NestedTensor,
        p: float = 2.0,
        compute_mode: str = "use_mm_for_euclid_dist_if_necessary",
    ) -> NestedTensor:
        r"""Compute per-sample pairwise distances through the traceable packed path.

        This method shares :func:`torch.cdist`'s ``p`` and ``compute_mode``
        contract. Unlike the built-in spelling, Dynamo can inline this explicit
        NestedTensor handler, so AOT/Inductor preserve gradients to prebuilt
        packed leaves when the result is consumed inside the compiled region.
        Wrapper-only compiled outputs retain their outer autograd edge, and
        :attr:`concat` projects that edge back to packed values without padding.
        """
        from .torch_functions import cdist

        return cdist(self, other, p, compute_mode)

    def cumprod(self, dim: int, *, dtype: torch.dtype | None = None) -> NestedTensor:
        r"""Compute cumulative products through the traceable packed segmented path.

        The explicit method keeps gradients connected to prebuilt packed leaves
        across AOTAutograd/Inductor, including wrapper-only compiled outputs.
        """
        op = torch.ops.aten.cumprod.default
        kwargs = {} if dtype is None else {"dtype": dtype}
        return NestedTensorAtenRegistry[op](op, (self, dim), kwargs)


class _PinMemoryAutograd(torch.autograd.Function):
    r"""Pin transformed CPU storage as one dense batch with identity derivatives."""

    @staticmethod
    def forward(values: Tensor) -> Tensor:
        return values.pin_memory()

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, gradient):
        return gradient

    @staticmethod
    def jvp(ctx, tangent):
        return tangent

    @staticmethod
    def vmap(info, in_dims, values):
        return _PinMemoryAutograd.apply(values), in_dims[0]


class _PackedStructureReference:
    r"""Forward-only carrier for layout metadata used by the packed autograd bridge.

    ``mark_dynamic`` flags a public factory result, which keeps Dynamo's dynamic-dim hints
    (see :meth:`NestedTensor._mark_tensor_backed_dynamic_dims`).
    ``logical_input`` retains the original dense autograd edge across packing, including
    sparse gradients whose coordinates must be restored without a sparse reshape.
    """

    __slots__ = ("value", "reuse_wrapper", "mark_dynamic", "logical_input")

    def __init__(
        self,
        value: NestedTensor,
        *,
        reuse_wrapper: bool = False,
        mark_dynamic: bool = False,
        logical_input: bool = False,
    ) -> None:
        self.value = value
        self.reuse_wrapper = reuse_wrapper
        self.mark_dynamic = mark_dynamic
        self.logical_input = logical_input


class _PackedLikeAutograd(torch.autograd.Function):
    r"""Attach a derived packed tensor to a wrapper produced inside a compiled graph."""

    @staticmethod
    def forward(packed_values: Tensor, structure: _PackedStructureReference) -> NestedTensor:
        reference = structure.value
        max_length_binding = getattr(reference, "_compile_ragged_extents", None)
        result = reference if structure.reuse_wrapper else reference._packed_like_unchecked_raw(packed_values)
        if structure.logical_input:
            object.__setattr__(result, "_logical_input", True)
        if max_length_binding is not None and vars(result).get("_compile_ragged_extents") is not max_length_binding:
            result._ragged_extents = max_length_binding
        if structure.mark_dynamic:
            result._mark_tensor_backed_dynamic_dims()
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        packed_values, structure = inputs
        reference = structure.value
        ctx.logical_input = structure.logical_input
        ctx.is_aot_tangent = getattr(reference, "_is_aot_tangent", False)
        ctx.packed_shape = reference._packed_values.shape if structure.logical_input else packed_values.shape
        ctx.jvp_layout = reference._layout_state()
        # Reverse and forward derivatives need geometry, not numerical storage
        # or the version counter of a wrapper that may subsequently be mutated.
        ctx.layout_state = ctx.jvp_layout
        ctx.axes = (reference._ragged_dims, reference._static_dims)

    @staticmethod
    def jvp(ctx, values_tangent, structure_tangent):
        del structure_tangent
        if values_tangent is None:
            return None
        if ctx.logical_input:
            permutation, batch_first = ctx.jvp_layout[3], ctx.jvp_layout[6]
            values_tangent = values_tangent.movedim(0 if batch_first else 1, 0)
            values_tangent = values_tangent.permute(0, *(1 + axis for axis in permutation)).reshape(ctx.packed_shape)
        layout = NestedTensor._layout_from_state(ctx.jvp_layout, values_tangent, ctx.packed_shape)
        layout._is_aot_tangent = ctx.is_aot_tangent
        return _PackedLikeAutograd.apply(values_tangent, _PackedStructureReference(layout))

    @staticmethod
    def vmap(info, in_dims, packed_values, structure):
        values_dim, _ = in_dims
        if values_dim is None:
            return _PackedLikeAutograd.apply(packed_values, structure), None
        reference = structure.value
        rank = reference._physical_shape.size(1)
        shape = torch.cat(
            (reference._physical_shape, reference._physical_shape.new_full((len(reference), 1), info.batch_size)),
            dim=1,
        )
        values = packed_values.movedim(values_dim, -1)
        logical_values = values
        if structure.logical_input:
            batch_dim = 0 if reference.batch_first else 1
            values = values.movedim(batch_dim, 0).permute(
                0, *(1 + axis for axis in reference._permutation), values.dim() - 1
            )
            values = values.reshape(*reference._packed_values.shape, info.batch_size).detach()
        layout = type(reference)._from_packed_raw(
            values,
            reference._offsets,
            shape,
            permutation=(*reference._permutation, rank),
            ragged_dims=reference._ragged_dims if reference._ragged_dims_explicit else None,
            batch_first=reference.batch_first,
            padding_value=reference.padding_value,
            mask_value=reference.mask_value,
            pin_memory=_is_pinned(values),
            outer_size=(*reference.shape, info.batch_size),
            ragged_offsets=reference._persistent_ragged_offsets(),
            validate=False,
        )
        reference._inherit_tangent_metadata(layout)
        output = _PackedLikeAutograd.apply(
            logical_values if structure.logical_input else values,
            _PackedStructureReference(
                layout, reuse_wrapper=structure.logical_input, logical_input=structure.logical_input
            ),
        )
        return output, reference.dim()

    @staticmethod
    def backward(ctx, grad_output: NestedTensor):
        if ctx.logical_input:
            if isinstance(grad_output, NestedTensor):
                from .aten_functions import _uniform_logical_from_values

                layout = NestedTensor._layout_from_state(ctx.layout_state, grad_output.values(), ctx.packed_shape)
                return _uniform_logical_from_values(layout, grad_output.values()), None
            return grad_output, None
        state = ctx.layout_state
        reference_ragged, reference_static = ctx.axes
        tangent_layout = grad_output if _is_compiling() else _transform_base(grad_output)
        nested_tangent = isinstance(tangent_layout, NestedTensor)
        values_grad = (
            grad_output.values()
            if isinstance(grad_output, NestedTensor)
            else _project_packed_values(grad_output) if nested_tangent else grad_output
        )
        if nested_tangent:
            grad_static = tangent_layout._static_dims
            grad_ragged = tangent_layout._ragged_dims
            tangent_shapes = tangent_layout._physical_shape
            if not _is_compiling():
                batch_dim = 0 if tangent_layout.batch_first else 1
                for logical_dim in sorted(_transform_batch_dims(grad_output), reverse=True):
                    physical_dim = logical_dim - (logical_dim > batch_dim)
                    if logical_dim == batch_dim or physical_dim not in grad_static:
                        raise RuntimeError("NestedTensor tangent vectorization must use static per-element axes")
                    keep = tuple(dim for dim in range(tangent_shapes.size(1)) if dim != physical_dim)
                    tangent_shapes = _transform_metadata(tangent_shapes[:, keep])
                    grad_static = tuple(dim - (dim > physical_dim) for dim in grad_static if dim != physical_dim)
                    grad_ragged = tuple(dim - (dim > physical_dim) for dim in grad_ragged)
                    batch_dim -= logical_dim < batch_dim
            packed_tangent = grad_ragged == reference_ragged and set(grad_static) == set(reference_static)
            reference_shapes = state[2]
            reference_offsets = state[1]
            message = "NestedTensor tangent topology must match the output"
            if not NestedTensor._meta_tensor_equal(tangent_shapes, reference_shapes, message, runtime_assert=True):
                raise RuntimeError(message)
            if not packed_tangent:
                from .ops import _expand_nested_as_values

                reference = NestedTensor._layout_from_state(state, values_grad, ctx.packed_shape)
                values_grad = _expand_nested_as_values(reference, grad_output)
                return values_grad, None
            if not NestedTensor._meta_tensor_equal(
                tangent_layout._offsets, reference_offsets, message, runtime_assert=True
            ):
                raise RuntimeError(message)
        else:
            grad_static = ()
            packed_tangent = False
        if packed_tangent:
            if grad_static != reference_static:
                packed_order = (0, *(1 + grad_static.index(dim) for dim in reference_static))
                values_grad = values_grad.permute(packed_order)
        else:
            reference = NestedTensor._layout_from_state(state, values_grad, ctx.packed_shape)
            packed_grad = reference._dense_to_packed_values(values_grad)
            if packed_grad is None:
                raise RuntimeError(
                    "NestedTensor could not project the wrapper tangent back to packed values: "
                    f"got tangent shape {tuple(values_grad.shape)} for packed shape {tuple(ctx.packed_shape)}"
                )
            values_grad = packed_grad
        return values_grad, None


class _PackedValuesAutograd(torch.autograd.Function):
    r"""Project a wrapper-owned autograd edge back onto its packed values."""

    @staticmethod
    def forward(input: NestedTensor) -> Tensor:
        # Returning the child itself would attach this node to the wrapper's
        # own backing tensor and create a reference cycle through the saved
        # layout. A fresh view preserves storage and version aliases.
        # A storage-only base keeps AOT from treating the public projection as
        # an unsafe intermediate view with an independent version counter.
        # Alias also retains noncanonical empty strides.
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            return torch.ops.aten.alias.default(input._packed_values.detach())

    @staticmethod
    def setup_context(ctx, inputs, output):
        (input,) = inputs
        layout = _transform_base(input) if torch._C._are_functorch_transforms_active() else input
        if torch._C._are_functorch_transforms_active():
            layout = _transform_projection_layout(input, output, layout)
        ctx.layout_state = layout._layout_state()
        ctx.logical_input = getattr(layout, "_logical_input", False)
        ctx.layout = None
        if ctx.logical_input:
            # Logical dense and sparse inputs need a coordinate reference.
            # Packed projections rebuild directly from their complete layout state.
            values = output.new_empty((), device="meta").expand(output.shape)
            ctx.layout = layout._packed_like_unchecked_raw(values)

    @staticmethod
    def jvp(ctx, input_tangent):
        del ctx
        if input_tangent is None:
            return None
        return (
            input_tangent.values() if isinstance(input_tangent, NestedTensor) else _project_packed_values(input_tangent)
        )

    @staticmethod
    def vmap(info, in_dims, input):
        del info
        (logical_dim,) = in_dims
        if logical_dim is None:
            return _PackedValuesAutograd.apply(input), None
        physical_dim = logical_dim - (logical_dim > (0 if input.batch_first else 1))
        values_dim = _physical_to_values_dim(input, physical_dim)
        if logical_dim == (0 if input.batch_first else 1) or values_dim is None:
            raise RuntimeError("A packed projection can only vmap over a static per-element dimension")
        return _PackedValuesAutograd.apply(input), values_dim

    @staticmethod
    def backward(ctx, grad_values: Tensor):
        if ctx.layout is None:
            layout = NestedTensor._layout_from_state(ctx.layout_state, grad_values).__coerce_tangent_metadata__()
            return layout._packed_like_unchecked(grad_values, reuse_wrapper=True)
        if ctx.logical_input:
            if grad_values.layout == torch.sparse_coo:
                gradient = grad_values.coalesce()
                indices = gradient.indices()
                coordinates = list(ctx.layout._packed_dense_index(indices[0], device=indices.device))
                for axis, coordinate in zip(ctx.layout._static_dims, indices[1:]):
                    coordinates[axis + 1] = coordinate
                if not ctx.layout.batch_first:
                    coordinates.insert(1, coordinates.pop(0))
                return torch.sparse_coo_tensor(
                    torch.stack(tuple(cast(Tensor, coordinate) for coordinate in coordinates)),
                    gradient.values(),
                    size=ctx.layout.shape,
                    check_invariants=torch.sparse.check_sparse_tensor_invariants.is_enabled(),
                )
            from .aten_functions import _uniform_logical_from_values

            return _uniform_logical_from_values(ctx.layout, grad_values)
        return ctx.layout.__coerce_tangent_metadata__()._packed_like_unchecked(grad_values)


# PyTorch binds setup_context-style Function arguments with inspect.signature on
# every apply. These forward signatures are fixed, so cache the same signatures
# once without changing argument binding or the autograd bridge.
cast(Any, _PackedLikeAutograd.forward).__signature__ = inspect.signature(_PackedLikeAutograd.forward)
cast(Any, _PackedValuesAutograd.forward).__signature__ = inspect.signature(_PackedValuesAutograd.forward)


@torch.compiler.allow_in_graph
def _project_packed_values(input: NestedTensor) -> Tensor:
    r"""Give Dynamo an explicit source for the wrapper-to-packed projection."""
    leaf = getattr(input, "_transform_leaf", None)
    source = input if leaf is None else leaf
    if not _is_compiling() and torch._C._are_functorch_transforms_active() and isinstance(source, NestedTensor):
        from torch._subclasses.functional_tensor import FunctionalTensor

        wrapped = torch._C._functorch.is_functorch_wrapped_tensor
        values = source._packed_values
        if not (wrapped(source) or wrapped(values) or _is_fake_tensor(values) or isinstance(values, FunctionalTensor)):
            from torch._functorch.autograd_function import enable_single_level_autograd_function
            from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack

            # A captured owner has no active transform dimension. Project it
            # before func.Function's no-grad PyTree conversion can detach its
            # existing autograd edge, using the same native storage alias.
            with (
                temporarily_clear_interpreter_stack(),
                torch._C._DisableFuncTorch(),
                enable_single_level_autograd_function(),
            ):
                return _PackedValuesAutograd.apply(source)
    return _PackedValuesAutograd.apply(source)


@torch.compiler.allow_in_graph
def _read_packed_values(self: NestedTensor) -> Tensor:
    leaf = getattr(self, "_transform_leaf", None)
    if leaf is not None:
        return _project_packed_values(leaf)
    values = self._packed_values
    native_forward = (
        torch.autograd.forward_ad._current_level >= 0
        and torch.autograd.forward_ad._is_fwd_grad_enabled()
        and not torch._C._are_functorch_transforms_active()
    )
    if not torch.is_grad_enabled() and not native_forward:
        return values
    # Attribute reads on the wrapper itself would each re-enter ``__torch_function__``.
    with torch._C.DisableTorchFunctionSubclass():
        if vars(self).get("_view_ops") or vars(self).get("_pending_native_rebase") is not None:
            grad_fn = _native_view_grad_fn(self)
        else:
            grad_fn = torch.Tensor.grad_fn.__get__(self)
        wrapper_requires_grad = torch.Tensor.requires_grad.__get__(self)
        wrapper_version = self._cache_version(self)
    if getattr(self, "_unflattened_autograd", False) or getattr(self, "_wrapper_grad_leaf", False):
        needs_projection = wrapper_requires_grad
    else:
        # Saved-tensor hooks can restore this wrapper's autograd edge while
        # leaving its packed child detached. Ownership must remain the same
        # on the original forward and checkpoint recomputation.
        needs_projection = grad_fn is not None
    if not (needs_projection or native_forward):
        return values
    from torch._subclasses.functional_tensor import FunctionalTensor

    # Dynamo's alias guards require a stable child object. A nonleaf
    # projection can be cached because its backward saves a detached layout,
    # not this owner. Leaf projections would retain their owner through
    # AccumulateGrad, and functional tracing must build its own graph.
    # Saved-tensor hooks must observe each projection on both the original
    # forward and recomputation, so never reuse a graph across their scope.
    # Real projections must stay stable during Dynamo's alias checks;
    # only conversions and materialized views use the eager-context gate.
    metadata_token = self._shape_cache_token() if grad_fn is not None else None
    cacheable = (
        metadata_token is not None
        and not values.is_inference()
        and not native_forward
        and not _is_fake_tensor(values)
        and not isinstance(values, FunctionalTensor)
        and (_is_compiling() or not torch._C._are_functorch_transforms_active())
        and torch._C._autograd._top_saved_tensors_default_hooks(True) is None
    )
    # Eager factory results must keep the wrapper edge visible to
    # autograd.grad, retain_grad, and hooks just like compiled outputs.
    token = (
        (id(values), wrapper_version, self._cache_version(values), *metadata_token)
        if metadata_token is not None
        else ()
    )
    cached = vars(self).get("_cached_packed_projection") if cacheable else None
    if cached is not None and cached[0] == token:
        return cached[1]
    projected = _project_packed_values(self)
    if cacheable:
        self._cached_packed_projection = (token, projected)
    return projected


_values_eager = NestedTensor.values


@torch.compiler.substitute_in_graph(_values_eager)
def _traceable_values(self: NestedTensor) -> Tensor:
    r"""Trace packed projection as an operation instead of tensor metadata."""
    return _read_packed_values(self)


NestedTensor.values = _traceable_values  # type: ignore[method-assign]


_cdist_eager = NestedTensor.cdist


@torch.compiler.substitute_in_graph(_cdist_eager)
def _traceable_cdist(
    self: NestedTensor,
    other: Tensor | NestedTensor,
    p: float = 2.0,
    compute_mode: str = "use_mm_for_euclid_dist_if_necessary",
) -> NestedTensor:
    r"""Preserve packed-leaf autograd while tracing the explicit method."""
    from .torch_functions import cdist

    return cdist(self, other, p, compute_mode)


# Wrapper-subclass inputs need the decorated replacement to be the bound
# method itself; registering the substitution without assigning it lets AOT
# build a backward graph but disconnects pre-existing packed leaves.
NestedTensor.cdist = _traceable_cdist  # type: ignore[method-assign]


_reshape_eager = NestedTensor.reshape


@torch.compiler.substitute_in_graph(_reshape_eager)
def _traceable_reshape(self: NestedTensor, *shape, **kwargs) -> NestedTensor:
    r"""Trace the shared reshape implementation for wrapper-subclass inputs."""
    from .torch_functions import _reshape_method

    return _reshape_method(self, *shape, **kwargs)


NestedTensor.reshape = _traceable_reshape  # type: ignore[method-assign]


_view_eager = NestedTensor.view


@torch.compiler.substitute_in_graph(_view_eager)
def _traceable_view(self: NestedTensor, *shape, **kwargs) -> NestedTensor:
    r"""Trace the shared view implementation for wrapper-subclass inputs."""
    from .torch_functions import _view_method

    return _view_method(self, *shape, **kwargs)


NestedTensor.view = _traceable_view  # type: ignore[method-assign]


_cumprod_eager = NestedTensor.cumprod


@torch.compiler.substitute_in_graph(_cumprod_eager)
def _traceable_cumprod(
    self: NestedTensor,
    dim: int,
    *,
    dtype: torch.dtype | None = None,
) -> NestedTensor:
    r"""Preserve packed-leaf autograd while tracing segmented cumprod."""
    op = torch.ops.aten.cumprod.default
    kwargs = {} if dtype is None else {"dtype": dtype}
    return NestedTensorAtenRegistry[op](op, (self, dim), kwargs)


NestedTensor.cumprod = _traceable_cumprod  # type: ignore[method-assign]


_repeat_batch_eager = NestedTensor.repeat_batch


@torch.compiler.substitute_in_graph(_repeat_batch_eager)
def _traceable_repeat_batch(self: _NestedTensorT, repeats: int, *, output_size: int | None = None) -> _NestedTensorT:
    r"""Repeat complete logical batch elements in interleaved order."""
    from .torch_functions import _repeat_interleave_packed_batch

    return cast(_NestedTensorT, _repeat_interleave_packed_batch(self, repeats, output_size=output_size))


NestedTensor.repeat_batch = _traceable_repeat_batch  # type: ignore[method-assign]


def _literal_wrapper_dimension(value: int | torch.SymInt) -> int | torch.SymInt:
    r"""Normalize literal symbols without changing AOT's captured dynamic slots."""
    if isinstance(value, torch.SymInt):
        from torch.fx.experimental.symbolic_shapes import guard_or_false

        # Specialize native empty/singleton metadata before AOT records its
        # symbolic output slots, rather than after a later native view guard.
        for literal in (0, 1):
            if guard_or_false(value == literal):
                return literal
        expression = value.node.expr
        # Native tensor metadata specializes zero and one. Other symbols must
        # retain their ABI slots when later ShapeEnv guards make them constant.
        if value.node._expr.is_Integer:
            return int(expression)
    return value


class _PackedVersionCounterMode(torch.utils._python_dispatch.TorchDispatchMode):
    r"""Let native detach attach its input counter to a fresh result."""

    def __init__(self, source: Tensor, result: Tensor):
        super().__init__()
        self.source = source
        self.result = result

    @classmethod
    def _should_skip_dynamo(cls):
        # This mode is entered only for eager native version-counter sharing.
        # Its callback does not need a per-detach Dynamo disable/enable scope.
        return False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.detach.default and args[0] is self.source:
            return self.result
        return func(*args, **(kwargs or {}))


def _can_share_packed_version_counter(wrapper: NestedTensor, values: Tensor) -> bool:
    return (
        not _is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and type(values) is Tensor
        and not values.is_inference()
        and not wrapper.is_inference()
        and not torch._is_functional_tensor(values)
    )


def _attach_packed_version_counter(source: Tensor, result: Tensor) -> Tensor:
    r"""Attach a native counter to a fresh result, clearing only that result's metadata."""
    with (
        torch._C.DisableTorchFunctionSubclass(),
        torch._C._AutoDispatchBelowAutograd(),
        torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False),
        _PackedVersionCounterMode(source, result),
    ):
        return torch.ops.aten.detach.default(source)


def _share_packed_version_counter(wrapper: NestedTensor, values: Tensor) -> NestedTensor:
    r"""Attach packed mutation tracking to a newly allocated outer wrapper.

    Native saved variables can hold the outer wrapper while a public packed
    alias writes its child. Detach's non-differentiable-view kernel shares the
    input counter without installing ``_base`` or retaining its autograd graph.
    The output must be fresh: detach clears its existing autograd metadata.
    """
    with torch._C.DisableTorchFunctionSubclass():
        # Eligibility and ownership are native Tensor metadata. Inspecting the
        # wrapper must not dispatch through the public NT operation registry.
        if not _can_share_packed_version_counter(wrapper, values):
            return wrapper
        requires_grad = torch.Tensor.requires_grad.__get__(wrapper)
        result = _attach_packed_version_counter(values, wrapper)
        # Detach clears this flag; preserve the constructor/owner's contract,
        # including a differentiable factory called in no_grad.
        torch.Tensor.requires_grad.__set__(result, requires_grad)
    result._packed_version_counter_child = weakref.ref(values)
    return result


class _RepackedValuesAutograd(torch.autograd.Function):
    r"""Connect a fresh packed alias to its values without touching its existing owner."""

    @staticmethod
    def forward(values: Tensor, structure: _PackedStructureReference) -> Tensor:
        return _attach_packed_version_counter(structure.value, values.detach())

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None

    @staticmethod
    def jvp(ctx, values_tangent, structure_tangent):
        return values_tangent


def _share_repacked_version_counter(wrapper: NestedTensor, values: Tensor) -> Tensor:
    if not _can_share_packed_version_counter(wrapper, values):
        return values
    # Same-sized assignment can retain the original packed tensor, including
    # its leaf/view restrictions. Its counter already belongs to this owner.
    shared_child = getattr(wrapper, "_packed_version_counter_child", None)
    if shared_child is not None and shared_child() is values:
        return values
    result = _RepackedValuesAutograd.apply(values, _PackedStructureReference(wrapper))
    wrapper._packed_version_counter_child = weakref.ref(result)
    return result


def _make_nested_tensor_from_packed_impl(
    nested_tensor_cls: type[NestedTensor],
    values: Tensor,
    offsets: Tensor,
    shape_tensor: Tensor,
    logical_shape: torch.Size,
    permutation: tuple[int, ...],
    ragged_dims: tuple[int, ...],
    ragged_dims_explicit: bool,
    batch_first: bool,
    padding_value: float,
    mask_value: bool,
    pin_memory: bool,
    packed_sizes: tuple[int, ...] | None,
    element_shapes: tuple[tuple[int, ...], ...] | None,
    ragged_offsets: tuple[Tensor, ...] | None,
    logical_strides: tuple[int, ...] | None = None,
    logical_offset: int = 0,
) -> NestedTensor:
    offsets, shape_tensor, ragged_offsets = _admit_layout_tensors((offsets, shape_tensor, ragged_offsets))
    logical_shape = torch.Size(_literal_wrapper_dimension(size) for size in logical_shape)
    if logical_strides is not None:
        logical_strides = tuple(_literal_wrapper_dimension(stride) for stride in logical_strides)
    else:
        torch._check(logical_offset == 0, lambda: "setting storage offset without stride is not supported")
    if not getattr(nested_tensor_cls, "_is_transform_proxy", False):
        from torch._subclasses.functional_tensor import FunctionalTensor

        if isinstance(values, FunctionalTensor):
            nested_tensor_cls = _TRANSFORM_TYPES[nested_tensor_cls]
    result = torch.Tensor._make_wrapper_subclass(
        nested_tensor_cls,
        logical_shape,
        strides=logical_strides,
        storage_offset=_literal_wrapper_dimension(logical_offset) if logical_strides is not None else None,
        dtype=values.dtype,
        device=values.device,
        requires_grad=values.requires_grad,
    )
    vars(result).update(
        {
            "_packed_values": values,
            "_offsets": offsets,
            "_permutation": tuple(int(dim) for dim in permutation),
            "_ragged_dims": tuple(int(dim) for dim in ragged_dims),
            "_ragged_dims_explicit": ragged_dims_explicit,
            "_physical_shape": shape_tensor,
            "_logical_shape": logical_shape,
            "_batch_first": type(result)._coerce_batch_first(batch_first),
            "_padding_value": type(result)._coerce_padding_value(padding_value),
            "_mask_value": type(result)._coerce_mask_value(mask_value),
            "_pin_memory": pin_memory,
            "_packed_sizes": packed_sizes,
            "_element_shapes": element_shapes,
        }
    )
    nested_tensor_cls._install_persistent_ragged_offsets(result, ragged_offsets)
    result._invalidate_transient_caches()
    result._refresh_packed_shape()
    return _share_packed_version_counter(result, values)


def _make_nested_tensor_from_packed(
    values: Tensor,
    offsets: Tensor,
    shape_tensor: Tensor,
    logical_shape: torch.Size,
    permutation: tuple[int, ...],
    ragged_dims: tuple[int, ...],
    ragged_dims_explicit: bool,
    batch_first: bool,
    padding_value: float,
    mask_value: bool,
    pin_memory: bool,
    packed_sizes: tuple[int, ...] | None,
    element_shapes: tuple[tuple[int, ...], ...] | None,
    ragged_offsets: tuple[Tensor, ...] | None,
    logical_strides: tuple[int, ...] | None = None,
    logical_offset: int = 0,
) -> NestedTensor:
    r"""Construct the base wrapper through a stable module-level graph target."""
    return _make_nested_tensor_from_packed_impl(
        NestedTensor,
        values,
        offsets,
        shape_tensor,
        logical_shape,
        permutation,
        ragged_dims,
        ragged_dims_explicit,
        batch_first,
        padding_value,
        mask_value,
        pin_memory,
        packed_sizes,
        element_shapes,
        ragged_offsets,
        logical_strides,
        logical_offset,
    )


if hasattr(torch, "compiler") and hasattr(torch.compiler, "allow_in_graph"):
    _make_nested_tensor_from_packed = torch.compiler.allow_in_graph(_make_nested_tensor_from_packed)


def _make_nested_tensor_from_packed_constructor(nested_tensor_cls: type[NestedTensor]):
    r"""Capture a concrete wrapper class without passing its type through FX."""

    def constructor(*args) -> NestedTensor:
        return _make_nested_tensor_from_packed_impl(nested_tensor_cls, *args)

    if hasattr(torch, "compiler") and hasattr(torch.compiler, "allow_in_graph"):
        constructor = torch.compiler.allow_in_graph(constructor)
    return constructor


NestedTensor._compiled_packed_constructor = staticmethod(_make_nested_tensor_from_packed)


def _restore_subset_view(value, physical_dim, packed_rank, batch_first, permutation, metadata, *, selected):
    r"""Restore the native base of a static subset from shared storage and geometry."""
    rank = len(permutation) + 1
    logical_shape = metadata[:rank]
    logical_strides = metadata[rank : 2 * rank]
    packed_shape = metadata[2 * rank : 2 * rank + packed_rank]
    packed_strides = metadata[2 * rank + packed_rank : 2 * rank + 2 * packed_rank]
    logical_offset, displacement = metadata[-2:]
    values = value._packed_values.as_strided(
        packed_shape, packed_strides, value._packed_values.storage_offset() - displacement
    )
    logical_dim = physical_dim + int(batch_first or physical_dim > 0)
    extent = logical_shape[logical_dim]
    shape = value._physical_shape
    if selected:
        column = shape.new_full((len(value), 1), extent)
        shape = torch.cat((shape[:, :physical_dim], column, shape[:, physical_dim:]), 1)
    else:
        shape = shape.clone()
        shape[:, physical_dim] = extent
    element_shapes = value._element_shapes
    if element_shapes is not None:
        element_shapes = tuple(
            part[:physical_dim] + (extent,) + part[physical_dim + (not selected) :] for part in element_shapes
        )
    return type(value)._from_packed_raw(
        values,
        value._offsets,
        shape,
        permutation=permutation,
        ragged_dims=permutation[: value._ragged_rank],
        batch_first=batch_first,
        padding_value=value.padding_value,
        mask_value=value.mask_value,
        pin_memory=value._pin_memory,
        outer_size=logical_shape,
        packed_sizes=value._packed_sizes,
        element_shapes=element_shapes,
        ragged_offsets=value._persistent_ragged_offsets(),
        logical_strides=logical_strides,
        logical_offset=logical_offset,
        validate=False,
        mark_dynamic=False,
    )


def _view_binding_value(bindings, reference):
    r"""Read a symbolic view parameter from its zero-storage geometry tensor."""
    if reference == -1:
        return -1
    index, axis = reference
    return bindings[index].shape[axis]


def _encode_view_records(operations, current_geometry, like):
    r"""Serialize one immutable view program into formal metadata children."""
    bindings = []
    pending = []

    def flush():
        if pending:
            shape = (0, *pending)
            if _is_fake_tensor(like):
                carrier = like.new_empty_strided(shape, (0,) * len(shape), dtype=torch.uint8)
            else:
                from torch.utils._python_dispatch import _disable_current_modes

                with _disable_current_modes():
                    carrier = like.new_empty_strided(shape, (0,) * len(shape), dtype=torch.uint8)
            bindings.append(carrier)
            pending.clear()

    def scalars(values):
        references = []
        for value in values:
            value = _literal_wrapper_dimension(value)
            if value == -1:
                references.append(-1)
                continue
            if len(pending) == 63:
                flush()
            references.append((len(bindings), len(pending) + 1))
            pending.append(value)
        return tuple(references)

    def tensor(value):
        for index, existing in enumerate(bindings):
            if existing is value:
                return index
        flush()
        bindings.append(value)
        return len(bindings) - 1

    def layout(value):
        bf, permutation, ragged, offsets, shape, splits, extents, rank, packed_rank, geometry = value
        # Metadata tensors are registered before dimensions so adjacent geometry
        # groups can share their zero-storage carrier.
        offsets, shape = tensor(offsets), tensor(shape)
        splits = None if splits is None else tuple(tensor(item) for item in splits)
        extents = None if extents is None else tensor(extents)
        return bf, permutation, ragged, offsets, shape, splits, extents, rank, packed_rank, scalars(geometry)

    encoded = []
    for name, parameters, before, after in operations:
        before, after = layout(before), layout(after)
        if name == "view":
            parameters = after[-1][: after[-3]]
        elif name in ("select", "slice"):
            parameters = (parameters[0], *scalars(parameters[1:]))
        encoded.append((name, parameters, before, after))
    if encoded:
        output = encoded[-1][3]
        rank, geometry = output[-3], output[-1]
        output_geometry = geometry[:rank], geometry[rank : 2 * rank], geometry[-2]
    elif current_geometry is not None:
        sizes, strides, offset = current_geometry
        geometry = scalars((*sizes, *strides, offset))
        rank = len(sizes)
        output_geometry = geometry[:rank], geometry[rank : 2 * rank], geometry[-1]
    else:
        output_geometry = None
    flush()
    offset = None if output_geometry is None else output_geometry[-1]
    return tuple(encoded), tuple(bindings), output_geometry, offset


def _decode_view_records(operations, bindings):
    r"""Recover the same canonical layouts from their formal tensor children."""
    shapes = tuple(tensor.shape for tensor in bindings)

    def scalar(reference):
        return -1 if reference == -1 else shapes[reference[0]][reference[1]]

    def layout(value):
        bf, permutation, ragged, offsets, shape, splits, extents, rank, packed_rank, geometry = value
        return _ViewLayout(
            (
                bf,
                permutation,
                ragged,
                bindings[offsets],
                bindings[shape],
                None if splits is None else tuple(bindings[index] for index in splits),
                None if extents is None else bindings[extents],
                rank,
                packed_rank,
                tuple(scalar(ref) for ref in geometry),
            )
        )

    decoded = []
    for name, parameters, before, after in operations:
        if name == "view":
            parameters = tuple(scalar(ref) for ref in parameters)
        elif name in ("select", "slice"):
            parameters = (parameters[0], *(scalar(ref) for ref in parameters[1:]))
        decoded.append((name, parameters, layout(before), layout(after)))
    return tuple(decoded)


def _ensure_view_serialized(value):
    r"""Materialize metadata only at the formal tensor serialization boundary."""
    operations = vars(value).get("_view_ops", ())
    geometry = vars(value).get("_view_current_geometry")
    for _, _, before, after in operations:
        before.check()
        after.check()
    cached = vars(value).get("_view_encoding")
    if cached is not None and cached[0] is operations and cached[1] is geometry:
        return cached[2]
    encoded, bindings, output_geometry, offset = _encode_view_records(
        operations,
        geometry,
        vars(value).get("_offsets"),
    )
    value._set_view_bindings(bindings)
    value._view_output_geometry = output_geometry
    value._view_offset_binding = offset
    value._view_encoding = operations, geometry, encoded
    return encoded


def _set_view_records(value, operations, current_geometry=None):
    value._view_ops = operations
    value._view_current_geometry = current_geometry
    vars(value).pop("_view_encoding", None)
    value._set_view_bindings(())
    value._view_output_geometry = None
    value._view_offset_binding = None


class _ExactNativeViewMode(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self, function, source, source_layout, descriptor, operations, output=None):
        super().__init__()
        self.function = function
        self.source = source
        self.source_layout = source_layout
        self.descriptor = descriptor
        self.operations = operations
        self.output = output

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        from torch.utils._python_dispatch import return_and_correct_aliasing

        kwargs = {} if kwargs is None else kwargs
        if function is self.function and args and isinstance(args[0], NestedTensor):
            source = args[0]
            output = self.output if source is self.source else None
            if source is not self.source:
                if function is not torch.ops.aten.view.default:
                    return function(*args, **kwargs)
                from .aten_functions import _native_alias_result, _packed_view_shapes

                descriptor = self.descriptor
                descriptor.check()
                rank = descriptor[-3]
                sizes = descriptor[-1][:rank]
                batch_dim = 0 if descriptor[0] or rank <= 1 else 1
                physical_max = tuple(size for axis, size in enumerate(sizes) if axis != batch_dim)
                shapes = tuple(tuple(row) for row in descriptor[4].tolist())
                with torch.no_grad():
                    output = _packed_view_shapes(
                        source,
                        shapes,
                        ragged_dims=descriptor.effective_ragged_dims,
                        batch_first=descriptor[0],
                        empty_shape=physical_max,
                        logical_shape=sizes,
                    )
                    output._ragged_dims_explicit = descriptor[2] is not None
                # Native forward AD replays this view on the tangent payload.
                # Its virtual outer layout must match the recorded primal.
                return _native_alias_result(
                    function,
                    args,
                    kwargs,
                    output,
                    view_ops=(("view", ()),),
                    logical_strides=descriptor[-1][rank : 2 * rank],
                    logical_offset=descriptor[-1][-2],
                )
            if output is None:
                output = _exact_layout(
                    source,
                    source._packed_values,
                    self.descriptor,
                    source_layout=self.source_layout,
                )
                _set_view_records(output, self.operations)
            elif output.is_inference() != source.is_inference():
                from .aten_functions import _native_view_result

                output = _native_view_result(
                    source,
                    output,
                    logical_strides=output.stride(),
                    logical_offset=output.storage_offset(),
                )
                _set_view_records(output, self.operations)
            return return_and_correct_aliasing(function, args, kwargs, output)
        return function(*args, **kwargs)


def _exact_layout(reference, storage, descriptor, *, source_layout=None, logical_offset=None, inference=None):
    r"""Materialize one exact layout without inferring its sample topology."""
    descriptor.check()
    bf, permutation, ragged, offsets, shape, splits, extents, rank, packed_rank, geometry = descriptor
    sizes, strides = geometry[:rank], geometry[rank : 2 * rank]
    data_sizes = geometry[2 * rank : 2 * rank + packed_rank]
    data_strides = geometry[2 * rank + packed_rank : 2 * rank + 2 * packed_rank]
    recorded_logical, data_offset = geometry[-2:]
    if source_layout is not None:
        source_layout.check()
        with torch._C.DisableTorchFunctionSubclass():
            actual_logical = torch.Tensor.storage_offset(reference)
        data_offset += storage.storage_offset() - source_layout[-1][-1]
        if logical_offset is None:
            logical_offset = actual_logical + recorded_logical - source_layout[-1][-2]
    elif logical_offset is None:
        logical_offset = recorded_logical
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        data = storage.as_strided(data_sizes, data_strides, data_offset)
    state = (
        NestedTensor,
        offsets,
        shape,
        permutation,
        ragged,
        torch.Size(sizes),
        bf,
        reference.padding_value,
        reference.mask_value,
        splits,
        None,
        None,
        extents,
        False,
        strides,
    )

    def construct():
        return NestedTensor._layout_from_state(state, data.detach(), logical_offset=logical_offset)

    inference = reference.is_inference() if inference is None else inference
    if inference == torch.is_inference_mode_enabled():
        result = construct()
    else:
        with torch.inference_mode(inference):
            result = construct()
    result._packed_values = data
    return reference._inherit_tangent_metadata(result)


def _apply_native_view_ops(base, operations):
    r"""Run the original native view owners using their exact recorded layouts."""
    prefix_count, full_operations = _merge_native_prefix(base, operations)
    current = base
    for position, (name, arguments, before, after) in enumerate(full_operations[prefix_count:]):
        before.check()
        after.check()
        source = current
        if name == "permute":
            function, parameters = torch.ops.aten.permute.default, (arguments,)
        elif name == "view":
            function, parameters = torch.ops.aten.view.default, (arguments,)
        elif name == "unsqueeze":
            function, parameters = torch.ops.aten.unsqueeze.default, arguments
        elif name == "squeeze":
            function, parameters = torch.ops.aten.squeeze.dims, (arguments,)
        elif name == "select":
            function, parameters = torch.ops.aten.select.int, arguments
        elif name == "slice":
            function, parameters = torch.ops.aten.slice.Tensor, arguments
        else:
            raise RuntimeError(f"Unsupported exact native view: {name}")
        prefix = full_operations[: prefix_count + position + 1]
        with (
            _ExactNativeViewMode(function, source, before, after, prefix),
            torch._C.DisableTorchFunctionSubclass(),
            torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False),
        ):
            current = function(source, *parameters)
        _copy_view_fields(current, prefix)
        current._unflattened_autograd = True
    _native_view_grad_fn(current)
    return current


def _replay_view_ops(value, operations, requires_grad=None):
    r"""Seed a real ABI view; the alias epilogue replays on its actual source."""
    if not operations:
        return value
    from torch._subclasses.fake_tensor import FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor

    data = value._packed_values
    value._view_ops = operations
    if (
        isinstance(data, (FakeTensor, FunctionalTensor))
        or getattr(type(value), "_is_transform_proxy", False)
        or torch._C._functorch.is_functorch_wrapped_tensor(data)
    ):
        return value
    for _, _, before, after in operations:
        before.check()
        after.check()
    with torch.inference_mode(False), torch.no_grad(), torch._C.DisableTorchFunctionSubclass():
        base = _exact_layout(value, data, operations[0][2], inference=False)
        torch.Tensor.requires_grad.__set__(base, value.requires_grad if requires_grad is None else requires_grad)
        with (
            _ExactNativeViewMode(
                torch.ops.aten.as_strided.default,
                base,
                operations[0][2],
                operations[-1][3],
                operations,
                value,
            ),
            torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False),
        ):
            result = torch.ops.aten.as_strided.default(base, value.shape, value.stride(), value.storage_offset())
    result._packed_values = data
    result._unflattened_autograd = True
    return result


_NATIVE_VIEW_CONTEXT = "danling_native_view_layout"


class _ViewLayout:
    __slots__ = ("_fields", "_metadata_versions")

    def __init__(self, fields):
        object.__setattr__(self, "_fields", tuple(fields))
        tensors = (self._fields[3], self._fields[4], *(self._fields[5] or ()), self._fields[6])
        guards = []
        for tensor in tensors:
            if tensor is None or any(current is tensor for current, _ in guards):
                continue
            if tensor.device.type != "cpu" or tensor.is_inference():
                raise RuntimeError("NestedTensor view geometry must use versioned CPU metadata")
            guards.append((tensor, tensor._version))
        object.__setattr__(self, "_metadata_versions", tuple(guards))

    def __setattr__(self, name, value):
        raise AttributeError("NestedTensor view layout descriptors are immutable")

    def __len__(self):
        return len(self._fields)

    def __iter__(self):
        return iter(self._fields)

    def __getitem__(self, index):
        return self._fields[index]

    @property
    def effective_ragged_dims(self):
        r"""Return the recorded topology, including axes implicit in the packed rank."""
        declared = self._fields[2]
        return self._fields[1][: self._fields[-3] - self._fields[-2]] if declared is None else declared

    def check(self):
        if any(tensor._version != version for tensor, version in self._metadata_versions):
            raise RuntimeError("NestedTensor view layout metadata was modified in-place after the view was created")


_NATIVE_REBASE_CONTEXT = "danling_native_rebase_layout"


def _view_context(value, before, after):
    return before, after, type(value), value.dtype, value.padding_value, value.mask_value


def _view_geometry(context, target=False):
    descriptor = context[1 if target else 0]
    descriptor.check()
    rank, packed_rank = descriptor[-3:-1]
    geometry = descriptor[-1]
    return (
        descriptor,
        geometry[:rank],
        geometry[rank : 2 * rank],
        geometry[2 * rank : 2 * rank + packed_rank],
        geometry[2 * rank + packed_rank : 2 * rank + 2 * packed_rank],
        geometry[-2],
        geometry[-1],
    )


def _view_reference(context, target=False, like=None):
    from torch._prims_common import make_contiguous_strides_for

    _, _, cls, dtype, padding, mask = context
    descriptor, sizes, _, packed_sizes, _, _, _ = _view_geometry(context, target)
    bf, permutation, ragged, offsets, shape, splits, extents, *_ = descriptor
    state = (
        cls,
        offsets,
        shape,
        permutation,
        ragged,
        torch.Size(sizes),
        bf,
        padding,
        mask,
        splits,
        None,
        None,
        extents,
        False,
        make_contiguous_strides_for(sizes),
    )
    data = (
        torch.empty((), device="meta", dtype=dtype).expand(packed_sizes)
        if like is None
        else like.detach().as_strided(packed_sizes, (0,) * len(packed_sizes), like.storage_offset())
    )
    return NestedTensor._layout_from_state(state, data)


def _view_needs_flat_cotangent(context):
    return any(layout[1] != tuple(range(len(layout[1]))) for layout in context[:2])


def _flat_view_cotangent(context, target, values, *, attach_autograd):
    from torch._prims_common import make_contiguous_strides_for

    from .aten_functions import _shape_ragged_offsets

    descriptor, sizes, _, packed_sizes, _, _, _ = _view_geometry(context, target)
    bf, permutation, declared, offsets, shape, splits, extents, rank, packed_rank, _ = descriptor
    ragged = descriptor.effective_ragged_dims
    prefix = max(ragged, default=-1) + 1
    canonical_ragged = tuple(range(prefix))
    static = permutation[len(ragged) :]
    static_sizes = dict(zip(static, packed_sizes[1:]))
    tail = tuple(static_sizes[axis] for axis in range(prefix, len(permutation)))
    promoted = tuple(axis for axis in canonical_ragged if axis not in ragged)
    rows = packed_sizes[0] * math.prod(static_sizes[axis] for axis in promoted)
    values = values.reshape(rows, *tail)
    parents = []
    for level in canonical_ragged:
        retained = tuple(axis for axis in ragged if axis < level)
        count = len(retained)
        if set(ragged[:count]) == set(retained) and (count == 0 or splits is not None):
            base = shape.shape[0] if count == 0 else splits[count].shape[0] - 1
            parents.append(base * math.prod(static_sizes[axis] for axis in range(level) if axis not in ragged))
        else:
            binding, _ = _packed_slice_size_bindings(shape[:, :level].prod(1))
            parents.append(binding.shape[0])
    if tuple(ragged) == canonical_ragged and splits is not None:
        canonical_splits = splits
    else:
        canonical_splits = _shape_ragged_offsets(shape, canonical_ragged, parent_sizes=tuple(parents))
    if set(ragged) != set(canonical_ragged):
        counts = shape[:, :prefix].prod(1)
        offsets = NestedTensor._offsets_from_sizes(counts, dtype=offsets.dtype)
    state = (
        context[2],
        offsets,
        shape,
        tuple(range(len(permutation))),
        canonical_ragged,
        torch.Size(sizes),
        bf,
        context[4],
        context[5],
        canonical_splits,
        None,
        None,
        extents if tuple(ragged) == canonical_ragged else None,
        False,
        make_contiguous_strides_for(sizes),
    )
    result = NestedTensor._layout_from_state(state, values.detach())
    result._packed_values = values
    result._is_aot_tangent = True
    if extents is not None and tuple(ragged) != canonical_ragged:
        result._ragged_extents = result._new_ragged_extents()
    return result._packed_like_unchecked(values, reuse_wrapper=True) if attach_autograd else result


def _normalize_view_cotangent(grad, context):
    r"""Give native view replay contiguous packed values and explicit logical strides."""
    from torch._prims_common import is_contiguous_or_false, make_contiguous_strides_for

    if grad is None:
        return None
    descriptor, sizes, _, packed_sizes, _, _, _ = _view_geometry(context, True)
    bf, permutation, declared, _, shape, *_ = descriptor
    ragged = tuple(permutation[: descriptor[-3] - descriptor[-2]]) if declared is None else declared
    needs_flat = _view_needs_flat_cotangent(context)
    reference = None
    if isinstance(grad, NestedTensor):
        if not NestedTensor._meta_tensor_equal(
            grad._physical_shape, shape, "view cotangent geometry must match the forward output", runtime_assert=True
        ):
            raise RuntimeError("view cotangent geometry must match the forward output")
        same_schema = grad.batch_first == bf and grad._permutation == permutation and grad._ragged_dims == ragged
        if same_schema:
            values = grad.values()
            # A normalized cotangent already has the native replay geometry.
            # Keep its existing derivative edge instead of constructing the
            # same layout and packed bridge again.
            if (
                type(grad) is context[2]
                and not _is_compiling()
                and type(values) is Tensor
                and not torch._C._are_functorch_transforms_active()
                and getattr(grad, "_is_aot_tangent", False)
                and not needs_flat
                and tuple(values.shape) == tuple(packed_sizes)
                and is_contiguous_or_false(values)
                and tuple(grad.shape) == tuple(sizes)
                and grad.stride() == make_contiguous_strides_for(sizes)
                and grad.storage_offset() == 0
                and not vars(grad).get("_view_ops")
                and not grad._view_bindings()
                and vars(grad).get("_view_output_geometry") is None
                and vars(grad).get("_view_offset_binding") is None
            ):
                return grad
        elif not needs_flat:
            from .ops import _expand_nested_as_values

            reference = _view_reference(context, True, grad._packed_values)
            values = _expand_nested_as_values(reference, grad)
    else:
        reference = _view_reference(context, True, grad)
        values = reference._dense_to_packed_values(grad)
        if values is None:
            raise RuntimeError("cannot align a dense view cotangent with the forward geometry")
    if needs_flat:
        from .torch_functions import _packed_flatten_elements

        if not isinstance(grad, NestedTensor):
            grad = reference.packed_like(values)
        flat = (
            grad.values().reshape(-1)
            if grad._permutation == tuple(range(len(grad._permutation)))
            else _packed_flatten_elements(grad)[0]
        )
        if not is_contiguous_or_false(flat):
            flat = flat.clone(memory_format=torch.contiguous_format)
        return _flat_view_cotangent(context, True, flat, attach_autograd=True)
    if tuple(values.shape) != tuple(packed_sizes):
        values = values.reshape(packed_sizes)
    # Native contiguous checks can require knowing whether symbolic rows are
    # empty. Use Torch's conservative stride proof and native clone policy.
    if not is_contiguous_or_false(values):
        values = values.clone(memory_format=torch.contiguous_format)
    if reference is None:
        reference = _view_reference(context, True, grad._packed_values if isinstance(grad, NestedTensor) else grad)
    return reference.__coerce_tangent_metadata__().packed_like(values)


def _native_view_pullback(grad, context, func, args, kwargs):
    from torch._prims_common import make_contiguous_strides_for

    from .aten_functions import _native_alias_result

    if _view_needs_flat_cotangent(context):
        result = _flat_view_cotangent(context, False, grad._packed_values.view(-1), attach_autograd=False)
        return _native_alias_result(func, args, kwargs, result, view_ops=(("view", ()),), native_ready=True)
    descriptor, sizes, strides, source_sizes, _, _, _ = _view_geometry(context, False)
    bf, permutation, ragged, offsets, shape, splits, extents, *_ = descriptor
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        # The cotangent is contiguous. Bind its native strides explicitly so
        # implicit C++ stride expressions do not escape the subclass boundary.
        data = grad._packed_values.as_strided(source_sizes, make_contiguous_strides_for(source_sizes))
    state = (
        context[2],
        offsets,
        shape,
        permutation,
        ragged,
        torch.Size(sizes),
        bf,
        context[4],
        context[5],
        splits,
        None,
        None,
        extents,
        False,
        strides,
    )
    result = NestedTensor._layout_from_state(state, data.detach())
    result._packed_values = data
    result._is_aot_tangent = True
    return _native_alias_result(func, args, kwargs, result, view_ops=(("view", ()),), native_ready=True)


_NATIVE_VIEW_NODES = {
    "view": (torch._C._functions.ViewBackward0,),
    "permute": (torch._C._functions.PermuteBackward0, torch._C._functions.TransposeBackward0),
    "unsqueeze": (torch._C._functions.UnsqueezeBackward0,),
    "squeeze": tuple(
        getattr(torch._C._functions, name)
        for name in ("SqueezeBackward0", "SqueezeBackward1", "SqueezeBackward2")
        if hasattr(torch._C._functions, name)
    ),
    "select": (torch._C._functions.SelectBackward0,),
    "slice": (torch._C._functions.SliceBackward0,),
}


_NATIVE_VIEW_OPERATORS = {
    "view": (torch.ops.aten.view.default, torch.ops.aten._reshape_alias.default),
    "permute": (torch.ops.aten.permute.default, torch.ops.aten.transpose.int),
    "unsqueeze": (torch.ops.aten.unsqueeze.default,),
    "squeeze": (torch.ops.aten.squeeze.dim, torch.ops.aten.squeeze.dims, torch.ops.aten.squeeze.default),
    "select": (torch.ops.aten.select.int,),
    "slice": (torch.ops.aten.slice.Tensor,),
}


def _bind_native_view_nodes(value, node=None):
    operations = vars(value).get("_view_ops", ())
    if not operations:
        return
    if node is None:
        with torch._C.DisableTorchFunctionSubclass():
            node = torch.Tensor.grad_fn.__get__(value)
    for name, _arguments, before, after in reversed(operations):
        while isinstance(node, torch._C._functions.AliasBackward0):
            node = node.next_functions[0][0]
        if not isinstance(node, _NATIVE_VIEW_NODES[name]):
            break
        if name == "view" and _NATIVE_VIEW_CONTEXT not in node.metadata:
            context = _view_context(value, before, after)
            node.metadata[_NATIVE_VIEW_CONTEXT] = context
            node.register_prehook(
                lambda gradients, context=context: (_normalize_view_cotangent(gradients[0], context),)
            )
        node = node.next_functions[0][0]


class _NativeReplayMode(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self, operations):
        super().__init__()
        self.operations = operations
        self.positions = {}

    def __torch_dispatch__(self, operator, types, args=(), kwargs=None):
        from torch.utils._python_dispatch import return_and_correct_aliasing

        kwargs = {} if kwargs is None else kwargs
        if args and isinstance(args[0], NestedTensor):
            source = args[0]
            position = self.positions.get(id(source), (source, 0))[1]
            if position < len(self.operations):
                name, parameters, before, after = self.operations[position]
                before.check()
                after.check()
                if operator in _NATIVE_VIEW_OPERATORS[name]:
                    output = _exact_layout(source, source._packed_values, after, source_layout=before)
                    _copy_view_fields(output, self.operations[: position + 1])
                    self.positions[id(output)] = output, position + 1
                    return return_and_correct_aliasing(operator, args, kwargs, output)
        return operator(*args, **kwargs)


def _native_view_grad_fn(value, operation=None):
    operations = vars(value).get("_view_ops", ())
    if not operations:
        with torch._C.DisableTorchFunctionSubclass():
            if operation is not None:
                function, args, kwargs = operation
                return function(value, *args, **kwargs)
            node = torch.Tensor.grad_fn.__get__(value)
        _bind_native_rebase(value, node)
        return node
    with torch._C.DisableTorchFunctionSubclass():
        base = torch.Tensor._base.__get__(value)
    if isinstance(base, NestedTensor):
        _bind_native_rebase(base)

    with _NativeReplayMode(operations), torch._C.DisableTorchFunctionSubclass():
        if operation is not None:
            function, args, kwargs = operation
            result = function(value, *args, **kwargs)
            _native_view_grad_fn(result)
            return result
        node = torch.Tensor.grad_fn.__get__(value)
    _bind_native_view_nodes(value, node)
    _bind_native_rebase(value, node)
    return node


def _bind_native_rebase(value, node=None):
    pending = vars(value).get("_pending_native_rebase")
    if pending is None:
        return
    if node is None:
        with torch._C.DisableTorchFunctionSubclass():
            node = torch.Tensor.grad_fn.__get__(value)
    if type(node).__name__ == "CopySlices":
        if _NATIVE_REBASE_CONTEXT not in node.metadata:
            node.metadata[_NATIVE_REBASE_CONTEXT] = pending
            operations, cls, dtype, padding, mask = pending
            context = operations[0][2], operations[0][2], cls, dtype, padding, mask
            node.register_prehook(
                lambda gradients, context=context: (_normalize_view_cotangent(gradients[0], context),)
            )
        vars(value).pop("_pending_native_rebase", None)


def _record_native_rebase(view, operands=()):
    _bind_native_rebase(view)
    if not torch.is_grad_enabled() or not (
        view.requires_grad or any(isinstance(value, torch.Tensor) and value.requires_grad for value in operands)
    ):
        return
    operations = vars(view).get("_view_ops", ())
    if not operations:
        return
    with torch._C.DisableTorchFunctionSubclass():
        base = torch.Tensor._base.__get__(view)
    if isinstance(base, NestedTensor):
        _bind_native_rebase(base)
        base._pending_native_rebase = operations, type(view), view.dtype, view.padding_value, view.mask_value


def _copy_view_fields(value, operations):
    _set_view_records(value, operations)


def _native_rebase_dispatch(func, args, kwargs):
    node = torch._C._current_autograd_node()
    if type(node).__name__ != "CopySlices" or _NATIVE_REBASE_CONTEXT not in node.metadata:
        return NotImplemented
    operations, cls, dtype, padding, mask = node.metadata[_NATIVE_REBASE_CONTEXT]
    root = operations[0][2]
    root.check()
    context = root, root, cls, dtype, padding, mask
    if func is torch.ops.aten.copy_.default:
        dest, source = args[:2]
        if isinstance(source, NestedTensor) and not dest._has_same_layout(source):
            from .aten_functions import _mutate_packed_values
            from .ops import _expand_nested_as_values

            values = _expand_nested_as_values(dest, source)
            return _mutate_packed_values(dest, func, (values, *args[2:]), kwargs)
        return NestedTensorAtenRegistry[func](func, args, kwargs)
    if func is torch.ops.aten.new_empty_strided.default:
        source = args[0]
        _, sizes, _, packed_sizes, packed_strides, _, _ = _view_geometry(context)
        data = source._packed_values.new_empty_strided(packed_sizes, packed_strides)
        bf, permutation, ragged, offsets, shape, splits, extents, *_ = root
        state = (
            cls,
            offsets,
            shape,
            permutation,
            ragged,
            torch.Size(sizes),
            bf,
            padding,
            mask,
            splits,
            None,
            None,
            extents,
            False,
            tuple(args[2]),
        )
        result = NestedTensor._layout_from_state(state, data)
        result._native_rebase_program = operations
        return result
    source = args[0] if args else None
    if not isinstance(source, NestedTensor) or "_native_rebase_program" not in vars(source):
        return NotImplemented
    position = len(vars(source).get("_view_ops", ()))
    if func in (torch.ops.aten.alias.default, torch.ops.aten.detach.default):
        result = NestedTensorAtenRegistry[func](func, args, kwargs)
        result._native_rebase_program = operations
        return result
    if position >= len(operations):
        return NotImplemented
    name, parameters, before, after = operations[position]
    before.check()
    after.check()
    if func not in _NATIVE_VIEW_OPERATORS[name]:
        return NotImplemented
    from torch.utils._python_dispatch import return_and_correct_aliasing

    result = _exact_layout(source, source._packed_values, after, source_layout=before)
    _copy_view_fields(result, operations[: position + 1])
    result._native_rebase_program = operations
    return return_and_correct_aliasing(func, args, kwargs, result)


@torch.compiler.allow_in_graph
def _native_view_inplace(value, function, args, kwargs):
    return _native_view_grad_fn(value, (function, args, kwargs))


def _merge_native_prefix(source, operations):
    prefix = vars(source).get("_view_ops", ())
    if not prefix:
        return 0, operations
    from torch._subclasses.fake_tensor import FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor

    if isinstance(
        source._packed_values, (FakeTensor, FunctionalTensor)
    ) or torch._C._functorch.is_functorch_wrapped_tensor(source._packed_values):
        return 0, operations
    return len(prefix), (*prefix, *operations)


class _TransformTensor(NestedTensor):
    """Opaque tensor leaf retaining logical batching axes and packed autograd."""

    _is_transform_proxy = True
    _public_type = NestedTensor

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, metadata, outer_size, outer_stride):
        from torch._subclasses.fake_tensor import FakeTensor
        from torch._subclasses.functional_tensor import FunctionalTensor

        data = inner_tensors.get("_packed_values", inner_tensors.get("_flatten_sentinel"))
        if not isinstance(data, (FakeTensor, FunctionalTensor)) and not torch._C._functorch.is_functorch_wrapped_tensor(
            data
        ):
            return cls._public_type.__tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride)
        result = super().__tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride)
        from torch._subclasses.fake_tensor import FakeTensor
        from torch._subclasses.functional_tensor import FunctionalTensor

        values = result._packed_values
        if (
            not isinstance(values, (FunctionalTensor, FakeTensor))
            and not torch._C._functorch.is_gradtrackingtensor(values)
            and not torch._C._functorch.is_batchedtensor(values)
        ):
            public = _transform_rebuild(result, cls._public_type)
            return _replay_view_ops(public, vars(result).get("_view_ops", ()))
        return result

    def _packed_like_unchecked(self, packed_values, *, reuse_wrapper=False):
        if not _is_compiling() and (
            torch._C._functorch.is_gradtrackingtensor(packed_values)
            or torch._C._functorch.is_batchedtensor(packed_values)
        ):
            return _PackedLikeAutograd.apply(packed_values, _PackedStructureReference(self))
        return super()._packed_like_unchecked(packed_values, reuse_wrapper=reuse_wrapper)


def _transform_rebuild(value, cls, packed_values=None):
    if packed_values is None:
        packed_values = value._packed_values
    with torch._C.DisableTorchFunctionSubclass():
        logical_offset = torch.Tensor.storage_offset(value)
    result = cls._from_packed_raw(
        packed_values,
        value._offsets,
        value._physical_shape,
        permutation=value._permutation,
        ragged_dims=value._ragged_dims,
        batch_first=value.batch_first,
        padding_value=value.padding_value,
        mask_value=value.mask_value,
        outer_size=value._logical_shape,
        packed_sizes=value._packed_sizes,
        element_shapes=value._element_shapes,
        ragged_offsets=value._persistent_ragged_offsets(),
        validate=False,
        mark_dynamic=False,
        # AOT counts symbolic-constant strides as separate ABI inputs.
        logical_strides=value.stride(),
        logical_offset=logical_offset,
    )
    with torch._C.DisableTorchFunctionSubclass():
        if value.requires_grad and not result.requires_grad:
            torch.Tensor.requires_grad.__set__(result, True)
    for name in ("_unflattened_autograd", "_is_aot_tangent", "_wrapper_grad_leaf"):
        if vars(value).get(name, False):
            object.__setattr__(result, name, True)
    result._view_ops = vars(value).get("_view_ops", ())
    result._view_current_geometry = vars(value).get("_view_current_geometry")
    result._set_view_bindings(value._view_bindings())
    result._view_offset_binding = vars(value).get("_view_offset_binding")
    result._view_output_geometry = vars(value).get("_view_output_geometry")
    encoding = vars(value).get("_view_encoding")
    if encoding is not None:
        result._view_encoding = encoding
    binding = vars(value).get("_compile_ragged_extents")
    if binding is not None:
        result._ragged_extents = binding
    result._exact_ragged_maxima = value._exact_ragged_maxima
    return result


def _transform_autograd_bridge(value, cls, *, project=True):
    """Cross the PyTree boundary once without re-entering the active transform."""
    from torch._functorch.autograd_function import enable_single_level_autograd_function
    from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack

    with temporarily_clear_interpreter_stack(), torch._C._DisableFuncTorch(), enable_single_level_autograd_function():
        values = _PackedValuesAutograd.apply(value) if project else value._packed_values
        reference = _transform_rebuild(value, cls, values.detach())
        return _PackedLikeAutograd.apply(values, _PackedStructureReference(reference))


@torch.compiler.allow_in_graph
def _transform_flatten_leaf(value):
    """Expose one logical tensor leaf without moving layout into static TreeSpec context."""
    attrs = vars(value)
    if "_transform_leaf" in attrs:
        return attrs["_transform_leaf"]
    if torch._C._functorch.is_gradtrackingtensor(value) or torch._C._functorch.is_batchedtensor(value):
        return value
    values = value._packed_values
    from torch._subclasses.fake_tensor import FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor

    transform_cls = type(value) if isinstance(value, _TransformTensor) else _TRANSFORM_TYPES[type(value)]
    # Functional tracing differentiates the owner. Fake propagation only needs
    # geometry and must not introduce an aliasing autograd output.
    if isinstance(values, FunctionalTensor):
        return _transform_autograd_bridge(value, transform_cls)
    if isinstance(values, FakeTensor):
        return _transform_rebuild(value, transform_cls)
    transformed = torch._C._functorch.is_gradtrackingtensor(values) or torch._C._functorch.is_batchedtensor(values)
    if transformed:
        reference = _transform_rebuild(value, transform_cls, values.detach())
        leaf = _PackedLikeAutograd.apply(values, _PackedStructureReference(reference))
    else:
        with torch._C.DisableTorchFunctionSubclass():
            owned = (
                value.requires_grad
                if attrs.get("_unflattened_autograd", False) or attrs.get("_wrapper_grad_leaf", False)
                else value.grad_fn is not None
            )
        leaf = _transform_autograd_bridge(value, transform_cls, project=owned)
    return leaf


def _transform_flatten(value):
    # Only the public class belongs to the static PyTree context.
    if value._is_pytree_placeholder:
        return [value._transform_leaf], type(value)
    return [_transform_flatten_leaf(value)], type(value)


def _transform_unflatten_impl(leaves, cls, *, preserve_leaf=False):
    """Restore the public wrapper around the exact leaf selected by the transform."""
    (leaf,) = leaves
    if not isinstance(leaf, torch.Tensor):
        return _transform_placeholder(leaf, cls)
    raw = _transform_base(leaf)
    from torch._subclasses.fake_tensor import FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor

    # A hidden NT batch axis leaves a native sample tensor. With the batch
    # axis visible, preserve its owner and expose the visible NT geometry.
    if preserve_leaf and (
        isinstance(raw._packed_values, (FunctionalTensor, FakeTensor))
        or torch._C._functorch.is_gradtrackingtensor(leaf)
        or torch._C._functorch.is_batchedtensor(leaf)
    ):
        if torch._C._functorch.is_gradtrackingtensor(leaf):
            with torch._C._DisableTorchDispatch():
                result = leaf.as_subclass(cls)
            layout = _transform_unflatten_impl([leaf], cls) if _transform_batch_dims(leaf) else raw
            for name, value in vars(layout).items():
                object.__setattr__(result, name, value)
            object.__setattr__(result, "_transform_leaf", leaf)
            return result
        if not torch._C._functorch.is_batchedtensor(leaf) or (
            (0 if raw.batch_first else 1) in _transform_batch_dims(leaf)
        ):
            return leaf
    if (
        not torch._C._functorch.is_gradtrackingtensor(leaf)
        and not torch._C._functorch.is_batchedtensor(leaf)
        and not isinstance(raw._packed_values, (FunctionalTensor, FakeTensor))
    ):
        return _transform_autograd_bridge(leaf, cls)
    hidden = _transform_batch_dims(leaf)
    batch_dim = 0 if raw.batch_first else 1
    if batch_dim in hidden:
        result = _transform_rebuild(raw, cls)
        object.__setattr__(result, "_transform_leaf", leaf)
        object.__setattr__(result, "_transform_opaque", True)
        return result
    if not hidden:
        result = _transform_rebuild(raw, cls)
    else:
        hidden_physical = tuple(dim - (dim > batch_dim) for dim in hidden)
        keep = tuple(dim for dim in range(raw._physical_shape.size(1)) if dim not in hidden_physical)
        shape = raw._physical_shape[:, keep]
        mapping = {old: new for new, old in enumerate(keep)}
        permutation = tuple(mapping[dim] for dim in raw._permutation if dim in mapping)
        ragged = tuple(mapping[dim] for dim in raw._ragged_dims)
        values = _PackedValuesAutograd.apply(leaf)
        result = cls._from_packed_raw(
            values,
            raw._offsets,
            shape,
            permutation=permutation,
            ragged_dims=ragged,
            batch_first=batch_dim - sum(dim < batch_dim for dim in hidden) == 0,
            padding_value=raw.padding_value,
            mask_value=raw.mask_value,
            outer_size=tuple(leaf.shape),
            ragged_offsets=raw._persistent_ragged_offsets(),
            validate=False,
            mark_dynamic=False,
        )
    raw._inherit_tangent_metadata(result)
    object.__setattr__(result, "_transform_leaf", leaf)
    return result


def _transform_placeholder(leaf, cls):
    # PyTree can rebuild the logical node with dimension integers or other
    # Python leaves. Its empty meta child supports structural fake conversion.
    result = torch.Tensor._make_wrapper_subclass(cls, (0,), device="meta")
    object.__setattr__(result, "_is_pytree_placeholder", True)
    object.__setattr__(result, "_transform_leaf", leaf)
    object.__setattr__(result, "_flatten_sentinel", torch.empty(0, device="meta"))
    return result


def _transform_unflatten(leaves, cls):
    (leaf,) = leaves
    if _is_compiling():
        return _TRANSFORM_UNFLATTEN[cls](leaf)
    return _transform_unflatten_impl(leaves, cls)


def _make_transform_unflatten(cls):
    # Capture the class instead of passing TensorMeta through FX as an argument.
    @torch.compiler.allow_in_graph
    def unflatten(leaf):
        return _transform_unflatten_impl([leaf], cls, preserve_leaf=True)

    return unflatten


def _transform_opaque(value):
    return (
        isinstance(value, NestedTensor)
        and not isinstance(value, _TransformTensor)
        and getattr(value, "_transform_opaque", False)
    )


def _transform_lift(value):
    attrs = vars(value)
    leaf = attrs.get("_transform_leaf")
    if isinstance(leaf, torch.Tensor):
        return leaf
    values = attrs.get("_packed_values")
    if not isinstance(values, torch.Tensor):
        return None
    if not (torch._C._functorch.is_gradtrackingtensor(values) or torch._C._functorch.is_batchedtensor(values)):
        return None
    leaf = _transform_flatten(value)[0][0]
    object.__setattr__(value, "_transform_leaf", leaf)
    return leaf


def _map_transform_args(fn, value):
    from torch.utils._pytree import tree_map

    return tree_map(fn, value, is_leaf=lambda item: isinstance(item, Tensor))


def _transform_is_contiguous(input, *, memory_format=torch.contiguous_format):
    from torch._prims_common import is_contiguous_for_memory_format

    if memory_format is torch.preserve_format:
        memory_format = torch.contiguous_format
    return is_contiguous_for_memory_format(input, memory_format=memory_format)


@torch.compiler.allow_in_graph
def _transform_delegate(func, args, kwargs, only_opaque=False):
    """Keep native autograd, metadata queries, and hidden-batch operations on their owner."""
    if not torch._C._are_functorch_transforms_active():
        return NotImplemented
    original = {}
    public_class = None

    def convert(value):
        nonlocal public_class
        if isinstance(value, NestedTensor) and not isinstance(value, _TransformTensor):
            if only_opaque and not _transform_opaque(value):
                return value
            leaf = _transform_lift(value)
            if leaf is not None:
                original.setdefault(id(leaf), value)
                if public_class is None:
                    public_class = type(value)
                return leaf
        return value

    converted_args = _map_transform_args(convert, args)
    converted_kwargs = _map_transform_args(convert, kwargs)
    if not original:
        return NotImplemented
    with torch._C.DisableTorchFunctionSubclass():
        if func is torch.Tensor.is_contiguous:
            result = _transform_is_contiguous(*converted_args, **converted_kwargs)
        else:
            result = func(*converted_args, **converted_kwargs)

    def restore(value):
        if id(value) in original:
            return original[id(value)]
        if isinstance(value, torch.Tensor):
            raw = _transform_base(value)
            if isinstance(raw, NestedTensor):
                return _transform_unflatten([value], public_class)
        return value

    return _map_transform_args(restore, result)


def _transform_projection_layout(leaf, output, raw):
    """Save visible geometry; mapped static axes are owned by the enclosing vmap rule."""
    hidden = _transform_batch_dims(leaf)
    if not hidden:
        return raw
    batch_dim = 0 if raw.batch_first else 1
    if batch_dim in hidden:
        return raw
    hidden_physical = tuple(dim - (dim > batch_dim) for dim in hidden)
    keep = tuple(dim for dim in range(raw._physical_shape.size(1)) if dim not in hidden_physical)
    mapping = {old: new for new, old in enumerate(keep)}
    values = torch.empty((), device="meta", dtype=output.dtype).expand(output.shape)
    return type(raw)._from_packed_raw(
        values,
        raw._offsets,
        raw._physical_shape[:, keep],
        permutation=tuple(mapping[d] for d in raw._permutation if d in mapping),
        ragged_dims=tuple(mapping[d] for d in raw._ragged_dims),
        batch_first=batch_dim - sum(d < batch_dim for d in hidden) == 0,
        padding_value=raw.padding_value,
        mask_value=raw.mask_value,
        outer_size=tuple(leaf.shape),
        ragged_offsets=raw._persistent_ragged_offsets(),
        validate=False,
        mark_dynamic=False,
    )


_TRANSFORM_TYPES = {NestedTensor: _TransformTensor}
_TRANSFORM_UNFLATTEN: dict[type[NestedTensor], Callable[[Tensor], NestedTensor]] = {}


def _register_transform_type(cls):
    from torch.utils._pytree import register_pytree_node

    if cls not in _TRANSFORM_TYPES:
        _TRANSFORM_TYPES[cls] = type(
            f"_Transform{cls.__name__}",
            (_TransformTensor, cls),
            {"_public_type": cls, "__module__": __name__},
        )
    _TRANSFORM_UNFLATTEN[cls] = _make_transform_unflatten(cls)
    register_pytree_node(cls, _transform_flatten, _transform_unflatten)


_register_transform_type(NestedTensor)
