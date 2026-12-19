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
r"""Internal helpers shared across NestedTensor function registrations."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import Enum, auto
from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .nested_tensor import NestedTensor


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


_MISSING = object()  # Sentinel for 'argument not provided', distinct from None.


class _ExecutionGuardKind(Enum):
    ITERATION = auto()
    STORAGE_MAP = auto()
    EAGER_FALLBACK = auto()
    PADDED_MATERIALIZATION = auto()
    DENSE_REPACK = auto()


# Consider add `slots=True` when we deprecate Python 3.9
@dataclass(frozen=True)
class _ExecutionGuard:
    forbid_iteration: bool = False
    forbid_storage_map: bool = False
    forbid_eager_fallback: bool = False
    forbid_padded_materialization: bool = False
    forbid_dense_repack: bool = False


_EXECUTION_GUARD: ContextVar[_ExecutionGuard | None] = ContextVar("_EXECUTION_GUARD", default=None)


def _check_execution_guard(kind: _ExecutionGuardKind, detail: str) -> None:
    r"""Raise when a guarded slow path is touched inside ``nested_execution_guard``."""
    guard = _EXECUTION_GUARD.get()
    if guard is None:
        return
    if kind is _ExecutionGuardKind.ITERATION and guard.forbid_iteration:
        raise RuntimeError(f"NestedTensor hot path unexpectedly iterated storage via {detail}")
    if kind is _ExecutionGuardKind.STORAGE_MAP and guard.forbid_storage_map:
        raise RuntimeError(f"NestedTensor hot path unexpectedly used storage mapping via {detail}")
    if kind is _ExecutionGuardKind.EAGER_FALLBACK and guard.forbid_eager_fallback:
        raise RuntimeError(f"NestedTensor hot path unexpectedly entered eager fallback via {detail}")
    if kind is _ExecutionGuardKind.PADDED_MATERIALIZATION and guard.forbid_padded_materialization:
        raise RuntimeError(f"NestedTensor hot path unexpectedly materialized padded storage via {detail}")
    if kind is _ExecutionGuardKind.DENSE_REPACK and guard.forbid_dense_repack:
        raise RuntimeError(f"NestedTensor hot path unexpectedly repacked from dense storage via {detail}")


@contextmanager
def nested_execution_guard(
    *,
    forbid_iteration: bool = False,
    forbid_storage_map: bool = False,
    forbid_eager_fallback: bool = False,
    forbid_padded_materialization: bool = False,
    forbid_dense_repack: bool = False,
):
    r"""
    Temporarily forbid selected slow paths while exercising NestedTensor hot paths.

    This is intended for transformer-critical regression checks, where falling
    back to Python loops or padded materialization is considered a bug.
    """
    current = _EXECUTION_GUARD.get()
    merged = _ExecutionGuard(
        forbid_iteration=forbid_iteration or (current.forbid_iteration if current is not None else False),
        forbid_storage_map=forbid_storage_map or (current.forbid_storage_map if current is not None else False),
        forbid_eager_fallback=forbid_eager_fallback
        or (current.forbid_eager_fallback if current is not None else False),
        forbid_padded_materialization=forbid_padded_materialization
        or (current.forbid_padded_materialization if current is not None else False),
        forbid_dense_repack=forbid_dense_repack or (current.forbid_dense_repack if current is not None else False),
    )
    token: Token[_ExecutionGuard | None] = _EXECUTION_GUARD.set(merged)
    try:
        yield
    finally:
        _EXECUTION_GUARD.reset(token)


if hasattr(getattr(torch, "compiler", None), "is_compiling"):
    _torch_is_compiling = torch.compiler.is_compiling
else:  # pragma: no cover - PyTorch releases without torch.compiler

    def _torch_is_compiling() -> bool:
        return torch._dynamo.is_compiling()


def _is_compiling() -> bool:
    r"""Return whether a ``torch.compile``/``torch.export`` session is active.

    The session flag also covers Python that runs for real on fake tensors outside
    Dynamo-traced frames: ``__torch_function__`` handlers during fake propagation and
    ``__torch_dispatch__`` during AOTAutograd. ``is_dynamo_compiling()`` is only rewritten
    to ``True`` inside traced frames and would leave the compile-safety gates dormant there.
    """
    return bool(_torch_is_compiling())


def _compile_unsupported(op_name: str, detail: str | None = None) -> None:
    r"""Raise a clear error for NestedTensor paths that are intentionally eager-only under compile."""
    suffix = f": {detail}" if detail else ""
    raise NotImplementedError(f"NestedTensor compile-safe path not implemented for {op_name}{suffix}")


def _per_element_unsupported(nested: NestedTensor, op_name: str) -> None:
    r"""Reject a per-sample replay whose packed sizes cannot be recovered under tracing."""
    # Dynamo fake-propagates eager-only handlers outside traced frames, where
    # _is_compiling() is False; tensor-backed fake layouts carry no Python packed sizes.
    from .aten_functions import _is_fake_tensor

    if _is_compiling() or (nested._packed_sizes is None and _is_fake_tensor(nested._offsets)):
        _compile_unsupported(op_name, "the per-element fallback replays the operator once per sample")


def _static_channels_match(physical_shape: Tensor, channels: int) -> bool:
    r"""Return whether every element has ``channels`` leading entries; ``False`` when metadata is not concrete."""
    from .aten_functions import _is_fake_tensor

    # Comparing fake metadata is data-dependent; callers treat False as "packed path ineligible".
    if _is_compiling() or _is_fake_tensor(physical_shape):
        return False
    return bool(torch.equal(physical_shape[:, 0], torch.full_like(physical_shape[:, 0], int(channels))))


def _uniform_physical_extent(physical_shape: Tensor, dim: int) -> int | None:
    r"""Return the size every element shares along physical ``dim``; ``None`` if they differ or are not concrete."""
    from .aten_functions import _is_fake_tensor

    if _is_compiling() or _is_fake_tensor(physical_shape) or physical_shape.size(0) == 0:
        return None
    column = physical_shape[:, dim]
    extent = int(column[0])
    return extent if bool(torch.equal(column, torch.full_like(column, extent))) else None


class TorchFuncRegistry(dict):
    r"""
    Plain dict mapping functions/ops to their NestedTensor handlers.

    Uses ``dict`` directly for O(1) lookup with minimal overhead (~30 ns)
    instead of chanfig.Registry (~700-2300 ns).

    Used for both ``__torch_function__`` (torch/nn ops) and
    ``__torch_dispatch__`` (aten ops) dispatch tables.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._compile_safe: dict[Callable, bool] = {}
        self._compile_guard: dict[Callable, Callable[[tuple, dict[str, object]], bool]] = {}

    def register(
        self,
        func: Callable,
        handler: Callable,
        *,
        compile_safe: bool = False,
        compile_guard: Callable[[tuple, dict[str, object]], bool] | None = None,
    ) -> Callable:
        r"""Register *handler* for *func* and record whether the path is compile-safe by default."""
        self[func] = handler
        self._compile_safe[func] = bool(compile_safe)
        if compile_guard is not None:
            self._compile_guard[func] = compile_guard
        else:
            self._compile_guard.pop(func, None)
        return handler

    def implement(
        self,
        func: Callable,
        *,
        compile_safe: bool = False,
        compile_guard: Callable[[tuple, dict[str, object]], bool] | None = None,
    ) -> Callable:
        r"""Decorator to register a handler for *func*."""

        def wrapper(handler: Callable) -> Callable:
            return self.register(func, handler, compile_safe=compile_safe, compile_guard=compile_guard)

        return wrapper

    def is_compile_safe(
        self, func: Callable, args: tuple | None = None, kwargs: dict[str, object] | None = None
    ) -> bool:
        r"""Return whether *func* is allowed to run while ``torch.compile`` is tracing."""
        if not bool(self._compile_safe.get(func, False)):
            return False
        guard = self._compile_guard.get(func)
        if guard is None or args is None:
            return True
        return bool(guard(args, kwargs or {}))

    def set_compile_safe(self, func: Callable, compile_safe: bool = True) -> None:
        r"""Update compile policy for an already-registered handler."""
        if func not in self:
            raise KeyError(f"{func} is not registered")
        self._compile_safe[func] = bool(compile_safe)

    def set_compile_guard(self, func: Callable, guard: Callable[[tuple, dict[str, object]], bool] | None) -> None:
        r"""Set or clear the runtime compile guard for an already-registered handler."""
        if func not in self:
            raise KeyError(f"{func} is not registered")
        if guard is None:
            self._compile_guard.pop(func, None)
        else:
            self._compile_guard[func] = guard

    def get_compile_guard(self, func: Callable) -> Callable[[tuple, dict[str, object]], bool] | None:
        r"""Return the runtime compile guard for *func*, if any."""
        return self._compile_guard.get(func)


def _bind_fn(handler: Callable, fn: Callable) -> Callable:
    r"""Bind ``_fn`` into a handler closure for table-driven registration."""

    def _bound(*args, **kwargs):
        return handler(*args, _fn=fn, **kwargs)

    name = getattr(fn, "__qualname__", getattr(fn, "__name__", None))
    _bound.__name__ = getattr(fn, "__name__", handler.__name__)
    _bound.__qualname__ = getattr(fn, "__qualname__", handler.__qualname__)
    _bound.__doc__ = f"NestedTensor override for ``{name}``. See the original for argument docs."
    _bound.__wrapped__ = fn  # type: ignore[attr-defined]
    return _bound


#: ``__torch_function__`` dispatch table for ``torch.*`` and ``F.*`` ops.
NestedTensorFuncRegistry = TorchFuncRegistry()

#: ``__torch_dispatch__`` dispatch table for aten ops.
NestedTensorAtenRegistry = TorchFuncRegistry()


# Binary & Ternary Operations


def _as_tensor_like(value, ref: Tensor) -> Tensor:
    r"""Convert value to a tensor on the same device as ref."""
    if isinstance(value, Tensor):
        return value.to(device=ref.device)
    return torch.as_tensor(value, device=ref.device, dtype=torch.result_type(ref, value))


def _broadcast_layout_reference(tensors: Sequence[Tensor]) -> NestedTensor | None:
    r"""Choose one owner placement for per-element broadcast results.

    Matching placements retain the existing first-operand convention. When
    placements differ, the highest physical rank supplies the result layout;
    ties retain the first NestedTensor. This depends on axis descriptors, not
    dimension extents, and also covers per-owner scalars.
    """
    from .nested_tensor import NestedTensor

    nested = tuple(tensor for tensor in tensors if isinstance(tensor, NestedTensor))
    if not nested:
        return None
    reference = nested[0]
    if all(tensor.batch_first == reference.batch_first for tensor in nested[1:]):
        return reference
    for tensor in nested[1:]:
        if tensor._physical_shape.size(1) > reference._physical_shape.size(1):
            reference = tensor
    return reference


def _ensure_nested_input(input, other, cls):
    r"""Ensure at least one argument is a NestedTensor, converting if needed."""
    if isinstance(input, cls):
        return input
    if isinstance(other, cls):
        return other.nested_like(input)
    raise ValueError("At least one argument must be a NestedTensor.")


def _maybe_align_dense_to_nested(ref: NestedTensor, value) -> NestedTensor | None:
    r"""
    Convert an exact-shape dense tensor to ``ref``'s NestedTensor layout.

    This is the shared policy boundary for dense-to-nested alignment:
    only dense tensors with logical shape exactly matching ``ref.shape`` are
    converted via ``_maybe_exact_shape_nested_like``.
    """
    cls = type(ref)
    if isinstance(value, cls):
        return value
    return ref._maybe_exact_shape_nested_like(value)


def _logical_dim_for_element_dim(nt: NestedTensor, element_dim: int) -> int:
    r"""Map a per-element dimension to its position in the logical (padded) shape."""
    return element_dim if element_dim < _get_batch_dim(nt) else element_dim + 1


def _packed_static_extents(nt: NestedTensor) -> tuple[tuple[int, int], ...]:
    r"""Pair every static per-element dim with the extent its packed axis carries."""
    return tuple((dim, int(nt._packed_values.shape[1 + axis])) for axis, dim in enumerate(nt._static_dims))


def _padded_ragged_extent(nt: NestedTensor, element_dim: int) -> int | None:
    r"""Return the padded extent of a ragged per-element dim, or None when it is unavailable."""
    from .aten_functions import _is_fake_tensor

    if nt._element_shapes is not None:
        return max(int(shape[element_dim]) for shape in nt._element_shapes)
    if _is_compiling() or _is_fake_tensor(nt._offsets):
        from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

        extent = nt.shape[_logical_dim_for_element_dim(nt, element_dim)]
        return None if has_free_unbacked_symbols(extent) else extent
    return int(nt.shape[_logical_dim_for_element_dim(nt, element_dim)])


def _dense_alignment_is_valid(nt: NestedTensor, aligned: tuple[int, ...]) -> bool:
    r"""Return whether a logical-shape alignment can be replayed on the packed values."""
    for dim, extent in _packed_static_extents(nt):
        size = aligned[_logical_dim_for_element_dim(nt, dim)]
        if size != 1 and extent != 1 and size != extent:
            return False
    for dim in nt._ragged_dims:
        size = aligned[_logical_dim_for_element_dim(nt, dim)]
        if size == 1:
            continue
        # A non-singleton extent addresses positions *along* a ragged axis, which is only a
        # meaning when the operand also spells out the batch it is positioned within: a purely
        # positional broadcast such as ``nt[B, ragged, H] + dense[1, L, H]`` is refused. Reading
        # it per packed row uses that sample's coordinates along every ragged axis.
        if aligned[_get_batch_dim(nt)] != _batch_size(nt):
            return False
        if size != _padded_ragged_extent(nt, dim):
            return False
    return True


def _logical_dense_alignment(nt: NestedTensor, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    r"""
    Right-align a dense shape the way torch broadcasts, and say where the batch axis fell.

    An operand carries a batch axis only at full logical rank; anything shorter right-aligns
    onto the *per-element* dimensions and broadcasts identically into every sample. Those two
    coincide while the batch leads, and part company under ``batch_first=False``, where the
    logical shape holds the batch between element dims and a shorter operand would otherwise
    have to land on it.
    """
    batch_dim = _get_batch_dim(nt)
    rank = nt.dim()
    while len(shape) > rank and shape[0] == 1:
        shape = shape[1:]
    if len(shape) > rank:
        return None
    if len(shape) == rank:
        return shape if shape[batch_dim] in (1, _batch_size(nt)) else None
    aligned = list((1,) * (rank - 1 - len(shape)) + shape)
    aligned.insert(batch_dim, 1)
    return tuple(aligned)


def _metadata_dense_alignment(nt: NestedTensor, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    r"""Read a dense shape as one static-tail slab per sample, expressed as a logical alignment.

    The reading exists only to let an operand address the batch, so it requires an axis that
    actually does: one leading axis of extent ``B`` on top of the static tail. Without that the
    reading would just be right-alignment with the ragged dims skipped, which is not a meaning
    any caller asked for and would collide with the logical reading on every shorter operand.
    A bare vector is a tail and never one scalar per sample, however its length compares to the
    batch size -- that collision is the cheapest one to make by accident. An operand at full
    logical rank has already named every dimension, so there is nothing left for this reading to
    supply and it steps aside rather than competing with what the caller spelled out.
    """
    static_dims = sorted(nt._static_dims)
    if len(shape) == nt.dim() or len(shape) < 2:
        return None
    if len(shape) <= len(static_dims) or shape[0] != _batch_size(nt):
        return None
    tail = shape[1:]
    # Singleton axes between the batch axis and the tail carry no positional information.
    while len(tail) > len(static_dims) and tail[0] == 1:
        tail = tail[1:]
    if len(tail) > len(static_dims):
        return None
    aligned = [1] * nt.dim()
    aligned[_get_batch_dim(nt)] = shape[0]
    tail = (1,) * (len(static_dims) - len(tail)) + tail
    for position, dim in enumerate(static_dims):
        aligned[_logical_dim_for_element_dim(nt, dim)] = tail[position]
    return tuple(aligned)


class _DenseReading(NamedTuple):
    r"""What a dense operand means against a NestedTensor.

    ``aligned`` places the operand's extents on the *logical* dimensions. ``batch_leads`` says
    the operand spells the batch first in its own buffer, which is what the one-slab-per-sample
    reading always does however the layout orders its dimensions: reaching logical order from
    there is a move, not a reinterpretation.
    """

    aligned: tuple[int, ...]
    batch_leads: bool


def _dense_alignment(nt: NestedTensor, other: Tensor) -> _DenseReading | None:
    r"""
    Decide what a dense operand means against ``nt``, or refuse when it means two things.

    Two readings can fit the same dense shape. The **logical** reading right-aligns the operand
    onto ``nt.shape`` exactly as :func:`torch.broadcast_shapes` would, so its leading axis lands
    on the batch dimension only when the operand carries an axis there. The **metadata** reading
    treats a rank-deficient operand as one static-tail slab per sample, which is how a
    ``[B, H, D]`` bias against ``[B, ragged, H, D]`` values is meant to be read; a ragged axis
    has no fixed extent, so this reading never places anything on one.

    Where the two agree there is nothing to decide. Where only one of them describes a shape the
    packed values can serve, that one is the answer. Where both describe different results the
    operand is genuinely ambiguous -- a ``[2, 1, D]`` operand against elements ``[H, ragged, D]``
    whose ``H`` is also 2 puts its leading axis on the batch under one reading and on ``H`` under
    the other -- and guessing is how a silently wrong answer gets produced, so it raises instead.
    """
    shape = tuple(int(size) for size in other.shape)
    logical = _logical_dense_alignment(nt, shape)
    if logical is not None and not _dense_alignment_is_valid(nt, logical):
        logical = None
    metadata = _metadata_dense_alignment(nt, shape)
    if metadata is not None and not _dense_alignment_is_valid(nt, metadata):
        metadata = None
    if logical is not None and metadata is not None and logical != metadata:
        raise NotImplementedError(
            f"NestedTensor: dense operand of shape {shape} is ambiguous against logical shape "
            f"{tuple(nt.shape)}: it right-aligns as {logical} and also reads as one slab per "
            f"sample {metadata}. Reshape the operand to the reading you mean."
        )
    if logical is not None:
        return _DenseReading(logical, False)
    return None if metadata is None else _DenseReading(metadata, True)


def _dense_reading_batch_first(nt: NestedTensor, reading: _DenseReading, other: Tensor) -> Tensor:
    r"""View an aligned dense operand as ``[batch, *element dims]``, in element order.

    The logical alignment is the operand's own axes with singletons inserted, so a reshape
    reaches it -- *except* under the one-slab-per-sample reading of a layout whose batch is not
    the leading logical dimension. There the alignment holds a static extent in front of the
    batch while the operand holds the batch in front of everything, and reinterpreting the
    buffer would hand each sample the slab of whichever sample shares its column.
    """
    aligned = reading.aligned
    batch_dim = _get_batch_dim(nt)
    batch_first = (aligned[batch_dim], *aligned[:batch_dim], *aligned[batch_dim + 1 :])
    if reading.batch_leads:
        return other.reshape(batch_first)
    return other.reshape(aligned).movedim(batch_dim, 0)


def _dense_alignment_to_values(nt: NestedTensor, other: Tensor, reading: _DenseReading) -> Tensor | None:
    r"""Rewrite an aligned dense operand into the packed axis order of ``nt.values()``."""
    view = _dense_reading_batch_first(nt, reading, other)
    view = view.permute((0, *(1 + dim for dim in nt._permutation)))
    ragged_rank = len(nt._ragged_dims)
    batch_extent = int(view.shape[0])
    ragged_extents = tuple(int(size) for size in view.shape[1 : 1 + ragged_rank])
    tail = tuple(int(size) for size in view.shape[1 + ragged_rank :])
    if all(extent == 1 for extent in ragged_extents):
        view = view.reshape(batch_extent, *tail)
        if batch_extent == 1:
            return view
        return view.index_select(0, nt.packed_batch_indices(device=other.device))
    if ragged_rank != 1:
        batch, local = nt._packed_batch_local_indices(device=other.device)
        coordinates = nt._packed_varying_coords(batch, local, device=other.device)
        # Index the existing dense view directly: flattening permuted ragged
        # axes could copy a complete padded operand before selecting its rows.
        index = (
            batch if batch_extent != 1 else 0,
            *(coordinate if extent != 1 else 0 for coordinate, extent in zip(coordinates, ragged_extents)),
        )
        return view[index]
    ragged_extent = ragged_extents[0]
    rows = nt.packed_local_indices(0, device=other.device)
    if batch_extent != 1:
        rows = nt.packed_batch_indices(device=other.device) * ragged_extent + rows
    return view.reshape(batch_extent * ragged_extent, *tail).index_select(0, rows)


def _resolve_dense_for_values(nt: NestedTensor, other) -> Tensor | None:
    r"""
    Resolve a dense tensor into a form that can operate directly with ``_values``.

    The packed axes are the per-element dims permuted, with every ragged dim collapsed into axis
    0, so a dense operand cannot be handed to a kernel running on ``_values`` as it stands: it
    has to be read against the *logical* shape first and only then rewritten into packed order.
    :func:`_dense_alignment` does the reading and refuses ambiguous shapes; this function does
    the rewriting, one permutation plus at most one ``index_select``, for any packed layout.

    For ragged layouts, a dense operand shaped exactly like the packed values is elementwise
    on them, which is what a danling op that concatenated this same tensor produces (e.g.
    ``F.cross_entropy`` with ``reduction="none"``). That match covers a data-dependent packed
    row count. Rectangular layouts instead use logical alignment: their batch and static
    extents can coincide while their logical and packed axes differ.

    Returns ``None`` when no reading applies; raises when more than one does.
    """
    if not isinstance(other, Tensor) or other.dim() == 0:
        return None

    packed_shape = nt._packed_values.shape
    if _batch_size(nt) == 0 or not packed_shape:
        return None

    from torch.fx.experimental.symbolic_shapes import statically_known_true

    # A data-derived packed row count cannot be compared with a dense batch
    # extent in Python. Use this shortcut only when equality is already known;
    # otherwise resolve the operand through its logical/sample alignment.
    packed_match = other.dim() == len(packed_shape) and all(
        statically_known_true(dense == packed) for dense, packed in zip(other.shape, packed_shape)
    )
    if nt._ragged_dims and packed_match:
        return other

    reading = _dense_alignment(nt, other)
    if reading is None:
        return other if packed_match else None
    return _dense_alignment_to_values(nt, other, reading)


def _dense_operand_for_element(input: NestedTensor, other: Tensor, index: int, element: Tensor) -> Tensor | None:
    r"""
    Align a dense operand to one element: pick that sample, then trim its padded ragged axes.

    This is the per-element counterpart of :func:`_dense_alignment` and reads a dense shape the
    same way: the batch dimension participates only when the operand carries an axis there, and
    an axis whose extent is the padded maximum of a ragged dim names positions along it, so the
    element takes the leading slice of that axis. A ``[B, *static_tail]`` operand is one slab per
    sample here too -- it is the same contract, and ``torch.broadcast_tensors`` reaching this
    helper rather than the packed resolver must not make it a different one. Returns ``None``
    when nothing aligns.
    """
    batch_dim = _get_batch_dim(input)
    reading = _dense_alignment(input, other)
    if reading is not None and reading.batch_leads:
        other = _dense_reading_batch_first(input, reading, other).select(0, index)
    if other.dim() == input.dim():
        extent = other.shape[batch_dim]
        if extent == _batch_size(input):
            other = other.select(batch_dim, index)
        elif extent == 1:
            other = other.select(batch_dim, 0)
        else:
            return None
    elif other.dim() > input.dim():
        return None
    if other.dim() != element.dim():
        return other
    trimmed = []
    for dim, (size, extent) in enumerate(zip(other.shape, element.shape)):
        if size == extent or size == 1:
            trimmed.append(slice(None))
        elif dim in input._varying_dims and size == _padded_ragged_extent(input, dim):
            trimmed.append(slice(0, int(extent)))
        else:
            return None
    return other[tuple(trimmed)]


def _nested_like_elements(input: NestedTensor, elements) -> NestedTensor:
    r"""
    Rebuild a NestedTensor from per-element results without losing a declared topology.

    ``ragged_dims`` is a *declaration*, not an observation: a batch whose samples happen to have
    equal extents, or a batch of one, offers nothing to re-infer it from, so rebuilding without
    it silently moves the ragged dim onto whichever dim leads the element shapes. Carry the
    declaration across whenever the results still have the rank it describes.
    """
    cls = type(input)
    elements = tuple(elements)
    rank = int(input._physical_shape.size(1))
    ragged_dims = (
        input._ragged_dims
        if input._ragged_dims_explicit and all(element.dim() == rank for element in elements)
        else None
    )
    return cls(
        elements,
        batch_first=input.batch_first,
        padding_value=input.padding_value,
        mask_value=input.mask_value,
        ragged_dims=ragged_dims,
    )


def _binary_per_element_dense(
    input,
    other,
    op,
    reverse,
    extra_args,
    extra_kwargs,
):
    r"""Apply a dense binary op per logical element (layout-correct for permuted NTs).

    Aligns ``other`` to each element by slicing its batch dim (or broadcasting when it has
    size 1 / no batch dim), then relies on standard tensor broadcasting against the element.
    Returns ``None`` (caller falls back) if shapes are incompatible or the op would change an
    element's shape.
    """
    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "ops._binary_per_element_dense")
    results = []
    for i, elem in enumerate(input._unpack()):
        other_i = _dense_operand_for_element(input, other, i, elem)
        if other_i is None:
            return None
        try:
            result = (
                op(other_i, elem, *extra_args, **extra_kwargs)
                if reverse
                else op(elem, other_i, *extra_args, **extra_kwargs)
            )
        except RuntimeError:
            return None
        if not isinstance(result, Tensor) or result.shape != elem.shape:
            return None
        results.append(result)
    return _nested_like_elements(input, results)


def _binary_dense_padded_broadcast(input, other, op, reverse, extra_args, extra_kwargs):
    r"""Apply a binary op when ``input`` broadcasts its singleton dims up to a dense ``other``.

    This is the symmetric counterpart of the exact-shape dense path: there a dense tensor whose
    logical shape *equals* ``input.shape`` is nested via ``nested_like``; here ``input`` carries
    size-1 dims (e.g. a ``[B, L, 1]`` mask) and ``other`` is the full padded shape it broadcasts
    up to (e.g. ``[B, L, H]``), so the result element shape is the broadcast ``[L, H]``.

    The gate ``broadcast_shapes(input.shape, other.shape) == other.shape`` is what keeps this from
    re-enabling *positional* dense broadcast (e.g. ``nt[B, ragged, H] + dense[1, L, H]``, which
    danling deliberately rejects): there ``other`` broadcasts on the batch dim, so it is not the
    full shape and the gate fails. Used only as a last resort, so the hot paths are unaffected.
    Returns ``None`` when ``other`` is not unambiguously alignable.
    """
    if not isinstance(other, Tensor) or other.dim() == 0:
        return None
    if input.dim() == 0 or other.dim() != input.dim():
        return None
    # Only the NestedTensor may broadcast up: `other` must be the full broadcast shape.
    try:
        broadcast_shape = torch.broadcast_shapes(tuple(input.shape), tuple(other.shape))
    except RuntimeError:
        return None
    if tuple(broadcast_shape) != tuple(other.shape):
        return None
    batch_dim = _get_batch_dim(input)
    if other.shape[batch_dim] != _batch_size(input):
        return None
    _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "ops._binary_dense_padded_broadcast")
    varying_dims = input._varying_dims
    results = []
    for i, elem in enumerate(input._unpack()):
        other_i = other.select(batch_dim, i)
        if other_i.dim() != elem.dim():
            return None
        slices = []
        for dim, (size, elem_size) in enumerate(zip(other_i.shape, elem.shape)):
            if dim in varying_dims:
                if size == elem_size:
                    slices.append(slice(None))
                elif size > elem_size:
                    slices.append(slice(0, int(elem_size)))  # trim the ragged dim to this element
                else:
                    return None
            elif size == elem_size or elem_size == 1:
                slices.append(slice(None))  # static dim: equal, or element broadcasts up
            else:
                return None
        other_i = other_i[tuple(slices)]
        try:
            result = (
                op(other_i, elem, *extra_args, **extra_kwargs)
                if reverse
                else op(elem, other_i, *extra_args, **extra_kwargs)
            )
        except RuntimeError:
            return None
        if not isinstance(result, Tensor):
            return None
        results.append(result)
    return _nested_like_elements(input, results)


def _can_broadcast_nested_to(
    target: NestedTensor,
    source: NestedTensor,
    *,
    allow_target_static_broadcast: bool = False,
) -> bool:
    r"""Return whether ``source`` can be aligned to ``target`` in packed coordinates.

    The supported layouts include an ordinary per-element broadcast such as
    ``(M_i, N_i, C) + (1, N_i, C)`` and an equal-rank view whose ragged axes
    have a different packed order, such as ``pair + pair.transpose(-2, -3)``.
    ``source`` may replace one or more ragged levels with singleton static
    dimensions, retain a ragged level whose per-sample extent is one, or retain
    every ragged dimension in another order. Its remaining static dimensions may be
    singleton. Binary operators may also
    opt into broadcasting singleton static dimensions in ``target``, for
    example a unit-sample ``(1, N_i, 1)`` target and ``(1, N_i, C)`` source
    broadcasting to sampled ``(S, N_i, C)`` coordinates.
    Tensor-backed size equality is validated by
    :func:`_broadcast_nested_to_values`; this predicate intentionally uses only
    static layout descriptors so it is safe in a compile guard.
    """
    if target.batch_first != source.batch_first:
        return False
    if target._physical_shape.size(1) != source._physical_shape.size(1):
        return False

    target_ragged = target._ragged_dims
    source_ragged = source._ragged_dims
    if not source_ragged or len(source_ragged) > len(target_ragged):
        return False
    source_ragged_set = set(source_ragged)
    retained_target_ragged = tuple(dim for dim in target_ragged if dim in source_ragged_set)
    if len(source_ragged) == len(target_ragged):
        if source_ragged_set != set(target_ragged):
            return False
    elif retained_target_ragged != source_ragged:
        return False

    omitted_ragged = tuple(dim for dim in target_ragged if dim not in source_ragged_set)
    source_static = source._static_dims
    if any(dim not in source_static for dim in omitted_ragged):
        return False

    from torch.fx.experimental.symbolic_shapes import statically_known_true

    # These are layout-only checks. Reading shape from the backing tensor
    # avoids constructing an autograd projection for metadata inspection.
    for dim in omitted_ragged:
        source_extent = source._packed_values.shape[1 + source_static.index(dim)]
        if statically_known_true(source_extent != 1):
            return False

    remaining_source_static = tuple(dim for dim in source_static if dim not in omitted_ragged)
    target_static = target._static_dims
    if len(remaining_source_static) != len(target_static) or set(remaining_source_static) != set(target_static):
        return False
    for dim in target_static:
        source_extent = source._packed_values.shape[1 + source_static.index(dim)]
        target_extent = target._packed_values.shape[1 + target_static.index(dim)]
        source_is_not_singleton = statically_known_true(source_extent != 1)
        target_is_not_singleton = statically_known_true(target_extent != 1)
        if source_is_not_singleton and (
            (not allow_target_static_broadcast or target_is_not_singleton)
            and statically_known_true(source_extent != target_extent)
        ):
            return False
    return True


def _has_retained_ragged_singleton_source(target: NestedTensor, source: NestedTensor) -> bool:
    r"""Choose a packed broadcast target using globally singleton ragged extents.

    A narrowed shared mask retains its ragged declarations. Its known singleton
    extent distinguishes it from the full operand before same-structure checks
    can assert equal offsets under compilation. Cases requiring a new topology
    assembled from both operands remain outside this directional fast path.
    """
    if not _can_broadcast_nested_to(target, source, allow_target_static_broadcast=True):
        return False
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    has_singleton = False
    for dim in source._ragged_dims:
        source_extent = source._logical_shape[_logical_dim_for_element_dim(source, dim)]
        target_extent = target._logical_shape[_logical_dim_for_element_dim(target, dim)]
        source_singleton = statically_known_true(source_extent == 1)
        if statically_known_true(target_extent == 1) and statically_known_true(source_extent != 1):
            return False
        has_singleton = has_singleton or source_singleton
    return has_singleton


def _broadcast_condition_matches(condition, *operands: NestedTensor) -> bool:
    r"""Check a retained-shape condition eagerly or preserve it symbolically."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    from .aten_functions import _is_fake_tensor

    if statically_known_true(condition):
        return True
    if _is_compiling() or any(_is_fake_tensor(operand.values()) for operand in operands):
        torch._check(condition, lambda: "Empty NestedTensor operands have incompatible retained extents")
        return True
    return False


def _broadcast_metadata_matches(
    target: NestedTensor,
    source: NestedTensor,
    omitted_ragged: tuple[int, ...],
    *,
    allow_target_static_broadcast: bool = False,
) -> bool:
    r"""Validate tensor-backed sizes for a packed NestedTensor broadcast."""
    from .aten_functions import _is_fake_tensor

    if _batch_size(target) == 0 and _batch_size(source) == 0:
        target_extents = target._max_physical_dims()
        source_extents = source._max_physical_dims()

        if any(not _broadcast_condition_matches(source_extents[dim] == 1, target, source) for dim in omitted_ragged):
            return False
        if any(
            not _broadcast_condition_matches(
                (source_extents[dim] == 1) | (target_extents[dim] == source_extents[dim]), target, source
            )
            for dim in source._ragged_dims
        ):
            return False
        for dim in target._static_dims:
            compatible = (source_extents[dim] == 1) | (target_extents[dim] == source_extents[dim])
            if allow_target_static_broadcast:
                compatible = compatible | (target_extents[dim] == 1)
            if not _broadcast_condition_matches(compatible, target, source):
                return False

    target_shape = target._physical_shape
    source_shape = source._physical_shape
    source_ragged = source._ragged_dims
    target_static = target._static_dims

    conditions: list[Tensor] = []
    conditions.extend(torch.all(source_shape.select(1, dim) == 1) for dim in omitted_ragged)
    conditions.extend(
        torch.all((source_shape.select(1, dim) == 1) | (target_shape.select(1, dim) == source_shape.select(1, dim)))
        for dim in source_ragged
    )
    for dim in target_static:
        source_sizes = source_shape.select(1, dim)
        target_sizes = target_shape.select(1, dim)
        compatible_sizes = (source_sizes == 1) | (target_sizes == source_sizes)
        if allow_target_static_broadcast:
            compatible_sizes = compatible_sizes | (target_sizes == 1)
        conditions.append(torch.all(compatible_sizes))
    if not conditions:
        return True

    valid = torch.stack(conditions).all()
    if _is_compiling() or _is_fake_tensor(valid):
        torch._assert_async(
            valid,
            "NestedTensor singleton ragged broadcast requires singleton omitted dimensions, "
            "singleton or matching retained ragged dimensions, and singleton or matching static dimensions",
        )
        return True
    return bool(valid)


def _empty_same_structure_broadcast_matches(lhs: NestedTensor, rhs: NestedTensor) -> bool:
    r"""Validate retained logical extents when an empty batch has no metadata rows."""
    if _batch_size(lhs) != 0 or _batch_size(rhs) != 0:
        return True

    lhs_extents = lhs._max_physical_dims()
    rhs_extents = rhs._max_physical_dims()

    for dim in range(len(lhs_extents)):
        if dim in lhs._ragged_dims:
            if not _broadcast_condition_matches(lhs_extents[dim] == rhs_extents[dim], lhs, rhs):
                return False
            continue
        compatible = (lhs_extents[dim] == 1) | (rhs_extents[dim] == 1) | (lhs_extents[dim] == rhs_extents[dim])
        if not _broadcast_condition_matches(compatible, lhs, rhs):
            return False
    return True


def _broadcast_nested_to_values(
    target: NestedTensor,
    source: NestedTensor,
    *,
    allow_target_static_broadcast: bool = False,
) -> Tensor | None:
    r"""Align ``source`` with ``target.values()`` without padding or storage mapping."""
    if not _can_broadcast_nested_to(
        target,
        source,
        allow_target_static_broadcast=allow_target_static_broadcast,
    ):
        return None

    source_ragged_set = set(source._ragged_dims)
    omitted_ragged = tuple(dim for dim in target._ragged_dims if dim not in source_ragged_set)
    if not _broadcast_metadata_matches(
        target,
        source,
        omitted_ragged,
        allow_target_static_broadcast=allow_target_static_broadcast,
    ):
        return None

    device = source.values().device
    batch_indices = target.packed_batch_indices(device=device)
    _, target_local = target._packed_batch_local_indices(device=device, dtype=torch.long)
    target_coords = target._packed_varying_coords(
        batch_indices,
        target_local,
        device=device,
        dtype=torch.long,
    )
    coord_by_dim = dict(zip(target._ragged_dims, target_coords))
    source_shape = source._physical_shape.to(device=device, dtype=torch.long)
    source_local = torch.zeros_like(batch_indices)
    for dim in source._ragged_dims:
        radix = source_shape[:, dim].index_select(0, batch_indices)
        coordinate = torch.where(radix == 1, 0, coord_by_dim[dim])
        source_local = source_local * radix + coordinate
    source_offsets = source.packed_offsets(device=device, dtype=source_local.dtype)
    source_indices = source_offsets[batch_indices] + source_local
    values = source.values().index_select(0, source_indices)

    source_static = source._static_dims
    omitted_axes = sorted((1 + source_static.index(dim) for dim in omitted_ragged), reverse=True)
    for axis in omitted_axes:
        values = values.select(axis, 0)

    remaining_source_static = tuple(dim for dim in source_static if dim not in omitted_ragged)
    if remaining_source_static != target._static_dims:
        permutation = (0, *(1 + remaining_source_static.index(dim) for dim in target._static_dims))
        values = values.permute(permutation)
    return values


def _expand_nested_as_values(target: NestedTensor, source: NestedTensor) -> Tensor:
    r"""Read ``source`` at every packed coordinate of an authoritative target shape."""
    if _get_batch_dim(source) != _get_batch_dim(target) or _batch_size(source) != _batch_size(target):
        raise ValueError("expand_as(): NestedTensor operands must have matching batch lengths and batch placement")
    shift = len(target._permutation) - len(source._permutation)
    if shift < 0:
        raise RuntimeError("expand_as(): source elements have more dimensions than target elements")
    if (
        shift == 0
        and source._ragged_dims == target._ragged_dims
        and source._permutation == target._permutation
        and source._same_row_splits(target)
    ):
        return source.values().expand(target.values().shape)

    source_shape = torch.nn.functional.pad(source._physical_shape, (shift, 0), value=1)
    torch._assert_async(
        torch.all((source_shape == target._physical_shape) | (source_shape == 1)),
        "expand_as(): source elements cannot expand to target element shapes",
    )
    if _batch_size(target) == 0:
        source_extents = (1,) * shift + source._max_physical_dims()
        for size, requested in zip(source_extents, target._max_physical_dims()):
            if not _broadcast_condition_matches((size == 1) | (size == requested), target, source):
                raise RuntimeError("expand_as(): source elements cannot expand to target element shapes")

    source_ragged = tuple(dim + shift for dim in source._ragged_dims)
    # A source ragged axis can become a static target axis. Enumerate only
    # those extra coordinates, then restore the target's packed static tail.
    extra_dims = tuple(dim for dim in target._static_dims if dim in source_ragged)
    extra_sizes = tuple(target.values().shape[1 + target._static_dims.index(dim)] for dim in extra_dims)
    factor = math.prod(extra_sizes)
    rows = target.values().shape[0] * factor
    device = source.values().device
    batch, local = target._packed_batch_local_indices(device=device, dtype=torch.long)
    target_coords = target._packed_varying_coords(batch, local, device=device, dtype=torch.long)
    coordinates = {dim: coord.repeat_interleave(factor) for dim, coord in zip(target._ragged_dims, target_coords)}
    batch = batch.repeat_interleave(factor)
    extra_local = torch.arange(rows, device=device).remainder(factor)
    for dim, width in reversed(tuple(zip(extra_dims, extra_sizes))):
        coordinates[dim] = extra_local.remainder(width)
        extra_local = torch.div(extra_local, width, rounding_mode="floor")

    source_shape = source_shape.to(device=device)
    source_local = torch.zeros_like(batch)
    for dim in source_ragged:
        width = source_shape[:, dim].index_select(0, batch)
        source_local = source_local * width + torch.where(width == 1, 0, coordinates[dim])
    indices = [source.packed_offsets(device=device)[batch] + source_local]
    surviving_static = []
    for physical_dim in source._static_dims:
        dim = physical_dim + shift
        if dim in target._ragged_dims:
            width = source_shape[:, dim].index_select(0, batch)
            indices.append(torch.where(width == 1, 0, coordinates[dim]))
        else:
            indices.append(slice(None))
            surviving_static.append(dim)
    values = source.values()[tuple(indices)]
    remaining_static = tuple(dim for dim in target._static_dims if dim not in extra_dims)
    present_static = tuple(dim for dim in remaining_static if dim in surviving_static)
    values = values.permute((0, *(1 + surviving_static.index(dim) for dim in present_static)))
    aligned_tail = tuple(
        values.shape[1 + present_static.index(dim)] if dim in present_static else 1 for dim in remaining_static
    )
    target_tail = tuple(target.values().shape[1 + target._static_dims.index(dim)] for dim in remaining_static)
    values = values.reshape(rows, *aligned_tail).expand(rows, *target_tail)
    values = values.reshape(target.values().shape[0], *extra_sizes, *target_tail)
    tail_order = (*extra_dims, *remaining_static)
    return values.permute((0, *(1 + tail_order.index(dim) for dim in target._static_dims)))


def _has_same_ragged_structure(target: NestedTensor, source: NestedTensor) -> bool:
    r"""Return whether two NestedTensors number their packed rows identically."""
    from .aten_functions import _is_fake_tensor

    target_offsets = target._hierarchical_offsets or (target._offsets,)
    source_offsets = source._hierarchical_offsets or (source._offsets,)
    if len(target_offsets) != len(source_offsets):
        return False
    for lhs, rhs in zip(target_offsets, source_offsets):
        if lhs.shape != rhs.shape:
            return False
        if _is_compiling() or _is_fake_tensor(lhs) or _is_fake_tensor(rhs):
            if not type(target)._meta_tensor_equal(
                lhs,
                rhs,
                "NestedTensor broadcast requires matching ragged offsets",
                runtime_assert=True,
            ):
                return False
        elif not bool(torch.equal(lhs, rhs)):
            return False
    return True


def _can_broadcast_lower_rank_nested_to(target: NestedTensor, source: NestedTensor) -> bool:
    r"""Return whether ``source``'s shorter elements right-align into ``target``'s.

    A NestedTensor broadcasts against another the way a dense tensor broadcasts against a dense
    one: its per-element dims right-align onto the wider operand's. That only reaches the packed
    buffers when the two share a row order, so the ragged dims have to land on ``target``'s own
    and the segment lengths have to agree; the remaining dims are then a permutation of a subset
    of ``target``'s static dims, which is a reshape away from ``target``'s tail.
    """
    if target.batch_first != source.batch_first:
        return False
    shift = int(target._physical_shape.size(1)) - int(source._physical_shape.size(1))
    if shift <= 0:
        return False
    if tuple(dim + shift for dim in source._ragged_dims) != target._ragged_dims:
        return False
    target_static = target._static_dims
    return all(dim + shift in target_static for dim in source._static_dims)


def _broadcast_lower_rank_nested_to_values(target: NestedTensor, source: NestedTensor) -> Tensor | None:
    r"""Rewrite ``source.values()`` into ``target``'s packed tail without unpacking either."""
    if not _can_broadcast_lower_rank_nested_to(target, source):
        return None
    if not _has_same_ragged_structure(target, source):
        return None

    shift = int(target._physical_shape.size(1)) - int(source._physical_shape.size(1))
    if _batch_size(target) == 0 and _batch_size(source) == 0:
        target_extents = target._max_physical_dims()
        source_extents = source._max_physical_dims()
        for source_dim in source._ragged_dims:
            condition = target_extents[source_dim + shift] == source_extents[source_dim]
            if not _broadcast_condition_matches(condition, target, source):
                return None

    source_static = source._static_dims
    axes: list[int] = []
    tail: list[int] = []
    for dim in target._static_dims:
        origin = dim - shift
        if origin in source_static:
            axis = 1 + source_static.index(origin)
            axes.append(axis)
            tail.append(int(source.values().shape[axis]))
        else:
            tail.append(1)
    values = source.values().permute((0, *axes))
    return values.reshape(values.shape[0], *tail)


def _hint_complementary_product_size(
    total: int, total_rows: int | None, total_columns: int | None, batch_size: int
) -> None:
    r"""Advise compiler scheduling from the input extents, without shape guards.

    The product of the mean axis lengths estimates a typical pair extent. It is
    neither the exact sum of per-sample products nor a bound for rectangular
    inputs: correlations between their row and column lengths can move the
    actual size in either direction. This affects optimization choices only.
    Only input extents with existing backed hints contribute; data-dependent
    input sizes leave the compiler's existing policy unchanged.
    """
    if total_rows is None or total_columns is None or not hasattr(torch._dynamo, "override_optimization_hint"):
        return
    from torch.fx.experimental import symbolic_shapes

    if not hasattr(symbolic_shapes, "optimization_hint") or not hasattr(symbolic_shapes, "has_guarding_hint"):
        return

    def input_hint(value: int) -> int:
        # Checking for an existing backed hint adds no guard. Do not mistake
        # an unbacked symbol's lower bound for an observed typical input size.
        if isinstance(value, torch.SymInt) and not symbolic_shapes.has_guarding_hint(value):
            return 0
        return symbolic_shapes.optimization_hint(value, fallback=0)

    row_hint, column_hint, batch_hint = (input_hint(value) for value in (total_rows, total_columns, batch_size))
    if row_hint > 0 and column_hint > 0 and batch_hint > 0:
        torch._dynamo.override_optimization_hint(total, max(1, row_hint * column_hint // batch_hint))


@torch.library.custom_op("danling::_complementary_square_indices", mutates_args=())
def _complementary_square_indices(
    lengths: Tensor, device: torch.device | None = None, total_rows: int | None = None
) -> tuple[Tensor, Tensor]:
    r"""Build row-major packed indices for per-sample square products."""
    del total_rows  # Optional shape evidence is consumed only by the fake implementation.
    lengths = lengths.to(dtype=torch.long)
    square_sizes = lengths.square()
    total = int(square_sizes.sum().item())
    offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    square_offsets = torch.nn.functional.pad(square_sizes.cumsum(0), (1, 0))
    device = lengths.device if device is None else device
    lengths = lengths.to(device=device)
    square_sizes = square_sizes.to(device=device)
    offsets = offsets.to(device=device)
    square_offsets = square_offsets.to(device=device)
    batch = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=device),
        square_sizes,
        output_size=total,
    )
    local = torch.arange(total, device=device) - square_offsets[batch]
    width = lengths[batch]
    row = offsets[batch] + torch.div(local, width, rounding_mode="floor")
    column = offsets[batch] + local.remainder(width)
    return row, column


@_complementary_square_indices.register_fake
def _complementary_square_indices_fake(
    lengths: Tensor, device: torch.device | None = None, total_rows: int | None = None
) -> tuple[Tensor, Tensor]:
    ctx = torch.library.get_ctx()
    total = ctx.new_dynamic_size(min=0)
    _hint_complementary_product_size(total, total_rows, total_rows, lengths.numel())
    index = lengths.new_empty((total,), dtype=torch.long, device=device)
    return index, index.new_empty(index.shape)


@torch.library.custom_op("danling::_complementary_rectangular_indices", mutates_args=())
def _complementary_rectangular_indices(
    rows: Tensor,
    columns: Tensor,
    device: torch.device,
    total_rows: int | None = None,
    total_columns: int | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Build row-major indices on the values device from small CPU partitions."""
    del total_rows, total_columns  # The runtime result always follows the actual CPU partitions.
    rows, columns = rows.to(dtype=torch.long), columns.to(dtype=torch.long)
    counts = rows * columns
    total = int(counts.sum().item())
    row_offsets = torch.nn.functional.pad(rows.cumsum(0), (1, 0))
    column_offsets = torch.nn.functional.pad(columns.cumsum(0), (1, 0))
    pair_offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
    # Transfer O(batch) metadata, not two O(pair cells) index buffers. The
    # concrete custom-op boundary already knows total without a device sync.
    row_offsets = row_offsets.to(device=device)
    column_offsets = column_offsets.to(device=device)
    pair_offsets = pair_offsets.to(device=device)
    columns = columns.to(device=device)
    counts = counts.to(device=device)
    batch = torch.repeat_interleave(torch.arange(rows.numel(), device=device), counts, output_size=total)
    local = torch.arange(total, device=device) - pair_offsets[batch]
    width = columns[batch]
    return row_offsets[batch] + torch.div(local, width, rounding_mode="floor"), column_offsets[batch] + local.remainder(
        width
    )


@_complementary_rectangular_indices.register_fake
def _complementary_rectangular_indices_fake(
    rows: Tensor,
    columns: Tensor,
    device: torch.device,
    total_rows: int | None = None,
    total_columns: int | None = None,
) -> tuple[Tensor, Tensor]:
    del columns
    total = torch.library.get_ctx().new_dynamic_size(min=0)
    _hint_complementary_product_size(total, total_rows, total_columns, rows.numel())
    index = rows.new_empty((total,), dtype=torch.long, device=device)
    return index, index.new_empty(index.shape)


def _complementary_singleton_square_operands(
    lhs: NestedTensor,
    rhs: NestedTensor,
    *,
    allow_static_prefix: bool = False,
    require_matching_lengths: bool = True,
) -> tuple[NestedTensor, NestedTensor] | None:
    r"""Return row- and column-varying operands of an adjacent square broadcast."""
    if lhs.batch_first != rhs.batch_first or _batch_size(lhs) != _batch_size(rhs):
        return None
    rank = int(lhs._physical_shape.size(1))
    if rank < 2 or int(rhs._physical_shape.size(1)) != rank:
        return None

    if len(lhs._ragged_dims) != 1 or len(rhs._ragged_dims) != 1:
        return None
    lhs_ragged = lhs._ragged_dims[0]
    rhs_ragged = rhs._ragged_dims[0]
    if rhs_ragged == lhs_ragged + 1:
        row, column = lhs, rhs
    elif lhs_ragged == rhs_ragged + 1:
        row, column = rhs, lhs
    else:
        return None

    row_dim = row._ragged_dims[0]
    if row_dim and not allow_static_prefix:
        return None
    row_order = (row_dim, *range(row_dim), *range(row_dim + 1, rank))
    column_order = (row_dim + 1, *range(row_dim + 1), *range(row_dim + 2, rank))
    if row._permutation != row_order or column._permutation != column_order:
        return None
    if row.values().dim() != rank or column.values().dim() != rank:
        return None
    singleton_axis = row_dim + 1
    if row.values().shape[singleton_axis] != 1 or column.values().shape[singleton_axis] != 1:
        return None

    row_sizes = row._packed_sizes
    column_sizes = column._packed_sizes
    if (
        require_matching_lengths
        and row_sizes is not None
        and column_sizes is not None
        and tuple(row_sizes) != tuple(column_sizes)
    ):
        return None
    return row, column


def _restore_complementary_square_prefix(result: NestedTensor, prefix_rank: int) -> NestedTensor:
    r"""Move a square result's static prefix back ahead of its two ragged dimensions."""
    if prefix_rank == 0:
        return result

    from .aten_functions import _packed_metadata_permute

    rank = int(result._physical_shape.size(1))
    tensor_dims = (*range(2, 2 + prefix_rank), 0, 1, *range(2 + prefix_rank, rank))
    rebuilt = _packed_metadata_permute(result, tensor_dims)
    assert rebuilt is not None
    max_length_binding = vars(result).get("_compile_ragged_extents")
    if max_length_binding is not None:
        rebuilt._ragged_extents = max_length_binding
    return rebuilt


def _binary_complementary_singleton_square(
    lhs: NestedTensor,
    rhs: NestedTensor,
    op,
    extra_args,
    extra_kwargs,
    *,
    allow_static_prefix: bool = False,
) -> NestedTensor | None:
    r"""Broadcast adjacent ``(..., N_i, 1, ...)`` operands without unpacking."""
    operands = _complementary_singleton_square_operands(
        lhs,
        rhs,
        allow_static_prefix=allow_static_prefix,
    )
    if operands is None:
        return None
    row, column = operands

    from .aten_functions import _is_fake_tensor

    fake = _is_fake_tensor(row.values()) or _is_fake_tensor(column.values())
    symbolic_fake = any(
        getattr(getattr(values, "fake_mode", None), "shape_env", None) is not None
        for values in (row.values(), column.values())
    )
    retained_sizes = row._packed_sizes
    graph_mode = _is_compiling() or symbolic_fake or (fake and retained_sizes is None)
    if fake and not graph_mode and retained_sizes is not None:
        lengths_tuple = tuple(int(length) for length in retained_sizes)
        total = sum(length * length for length in lengths_tuple)
        row_index = row.values().new_empty((total,), dtype=torch.long)
        column_index = column.values().new_empty((total,), dtype=torch.long)
    else:
        if not _has_same_ragged_structure(row, column):
            return None
        offsets = row.packed_offsets(dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        row_index, column_index = _complementary_square_indices(lengths, row.values().device, row.values().shape[0])
        row_index = row_index.to(device=row.values().device)
        column_index = column_index.to(device=column.values().device)

    prefix_rank = row._ragged_dims[0]
    singleton_axis = prefix_rank + 1
    row_values = row.values().select(singleton_axis, 0)[row_index]
    column_values = column.values().select(singleton_axis, 0)[column_index]
    lhs_values, rhs_values = (row_values, column_values) if lhs is row else (column_values, row_values)
    result_values = op(lhs_values, rhs_values, *extra_args, **extra_kwargs)

    if fake and not graph_mode:
        from torch._subclasses.fake_tensor import unset_fake_temporarily

        if retained_sizes is None:
            return None
        with unset_fake_temporarily():
            length_tensor = torch.tensor(retained_sizes, dtype=torch.long)
            result = row.packed_with_square_lengths(result_values, length_tensor)
    else:
        result = row.packed_with_square_lengths(result_values, lengths)
    result = _restore_complementary_square_prefix(result, prefix_rank)
    if result_values.requires_grad:
        return result._packed_like_unchecked(result_values)
    return result


def _binary_complementary_singleton_rectangular(lhs, rhs, op, extra_args, extra_kwargs):
    r"""Form adjacent rectangular products from independent row/column lengths.

    Neither operand alone describes the result's two ragged axes. Gather both
    operands into output-sized row-major storage and retain both declarations.
    The integer index custom op exposes one data-dependent output extent to
    tracing; gradients still use ordinary differentiable indexing operations.
    """
    from .aten_functions import _is_fake_tensor

    operands = _complementary_singleton_square_operands(
        lhs, rhs, allow_static_prefix=True, require_matching_lengths=False
    )
    if operands is None:
        return None
    row, column = operands
    row_offsets, column_offsets = row.packed_offsets(), column.packed_offsets()
    rows, columns = row_offsets.diff(), column_offsets.diff()
    device = row.values().device
    fake = _is_fake_tensor(row.values()) or _is_fake_tensor(column.values())
    if (
        fake
        and not _is_compiling()
        and not any(
            getattr(getattr(values, "fake_mode", None), "shape_env", None) is not None
            for values in (row.values(), column.values())
        )
    ):
        # Standalone FakeTensor without a shape environment cannot represent
        # this data-dependent output. Retain the existing square fake path.
        return None
    if _is_compiling() or fake:
        row_index, column_index = _complementary_rectangular_indices(
            rows, columns, device, row.values().shape[0], column.values().shape[0]
        )
        row_index = row_index.to(device=device)
        column_index = column_index.to(device=column.values().device)
    else:
        counts = rows * columns
        total = int(counts.sum().item())
        counts_device = counts.to(device=device)
        batch = torch.repeat_interleave(torch.arange(_batch_size(row), device=device), counts_device, output_size=total)
        starts = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(device=device)
        local = torch.arange(total, device=device) - starts[batch]
        width = columns.to(device=device)[batch]
        row_index = row_offsets.to(device=device)[batch] + torch.div(local, width, rounding_mode="floor")
        column_index = column_offsets.to(device=device)[batch] + local.remainder(width)
    prefix_rank = row._ragged_dims[0]
    row_values = row.values().select(prefix_rank + 1, 0)[row_index]
    column_values = column.values().select(prefix_rank + 1, 0)[column_index]
    left, right = (row_values, column_values) if lhs is row else (column_values, row_values)
    values = op(left, right, *extra_args, **extra_kwargs)
    result = row.packed_with_rectangular_lengths(values, rows, columns)
    result = _restore_complementary_square_prefix(result, prefix_rank)
    return result._packed_like_unchecked(values) if values.requires_grad else result


def _single_element_logical_view(input: NestedTensor) -> Tensor:
    r"""View one packed element in logical dimension order without storage mapping."""
    element_shape = tuple(int(size) for size in input._physical_shape[0].tolist())
    packed_shape = tuple(element_shape[dim] for dim in input._permutation)
    packed_view = input.values().reshape(packed_shape)
    inverse_permutation = tuple(input._permutation.index(dim) for dim in range(len(input._permutation)))
    return packed_view.permute(inverse_permutation)


def _binary_single_element_nested_broadcast(
    target: NestedTensor,
    source: NestedTensor,
    op,
    *,
    source_first: bool,
    extra_args,
    extra_kwargs,
):
    r"""Run a one-element broadcast as one dense TensorIterator operation."""
    from .aten_functions import _is_fake_tensor

    if _batch_size(target) != 1 or _batch_size(source) != 1 or _is_compiling():
        return None
    if _is_fake_tensor(target.values()) or _is_fake_tensor(source.values()):
        return None
    if not _can_broadcast_nested_to(target, source, allow_target_static_broadcast=True):
        return None

    omitted_ragged = target._ragged_dims[: -len(source._ragged_dims)]
    if not _broadcast_metadata_matches(
        target,
        source,
        omitted_ragged,
        allow_target_static_broadcast=True,
    ):
        return None

    target_view = _single_element_logical_view(target)
    source_view = _single_element_logical_view(source)
    result = (
        op(source_view, target_view, *extra_args, **extra_kwargs)
        if source_first
        else op(target_view, source_view, *extra_args, **extra_kwargs)
    )
    packed_order = result.permute(target._permutation)
    packed_result = packed_order.flatten(0, target._ragged_rank - 1)
    if packed_result.shape[1:] == target.values().shape[1:]:
        return target._packed_like_unchecked(packed_result)

    from .aten_functions import _packed_with_static_tail_from_values

    return _packed_with_static_tail_from_values(target, packed_result)


def _needs_joint_ragged_broadcast(lhs: NestedTensor, rhs: NestedTensor, *, preserve_frame: bool = False) -> bool:
    r"""Choose joint coordinates before directional paths can assert equal offsets."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    from .aten_functions import _is_fake_tensor

    if (
        lhs.batch_first != rhs.batch_first
        or _batch_size(lhs) != _batch_size(rhs)
        or lhs._physical_shape.size(1) != rhs._physical_shape.size(1)
        or not (lhs._ragged_dims or rhs._ragged_dims)
    ):
        return False
    # Keep the specialized Cartesian product for complementary singleton axes.
    if not preserve_frame and (
        _complementary_singleton_square_operands(lhs, rhs, allow_static_prefix=True, require_matching_lengths=False)
        is not None
    ):
        return False
    if lhs._ragged_dims != rhs._ragged_dims or lhs._permutation != rhs._permutation:
        return True
    # Classifying the packed tensors does not require an autograd projection.
    compiling_layout = _is_compiling() or _is_fake_tensor(lhs._packed_values) or _is_fake_tensor(rhs._packed_values)
    if lhs._same_row_splits(rhs):
        if not compiling_layout:
            return False
        # AOT replay can alias split tensors that were distinct during tracing.
        # Keep independent symbolic ragged extents on the joint path.
        lhs_extents, rhs_extents = lhs._max_physical_dims(), rhs._max_physical_dims()
        return not all(statically_known_true(lhs_extents[axis] == rhs_extents[axis]) for axis in lhs._ragged_dims)
    # Independent partitions may match now and broadcast differently on the
    # next invocation. Their equality is not a valid compile-time assumption.
    if compiling_layout:
        return True
    return not lhs._has_same_structure(rhs)


def _binary_joint_ragged_broadcast(
    lhs: NestedTensor, rhs: NestedTensor, op, extra_args, extra_kwargs, *, logical_frame=None
):
    r"""Broadcast both packed inputs over the union of their ragged coordinates."""
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    from .aten_functions import _tensor_backed_ragged_offsets
    from .nested_tensor import _layout_scalar

    lhs_ragged, rhs_ragged = set(lhs._ragged_dims), set(rhs._ragged_dims)
    lhs_is_full = _has_retained_ragged_singleton_source(lhs, rhs)
    rhs_is_full = _has_retained_ragged_singleton_source(rhs, lhs)
    reference = lhs
    if lhs_is_full != rhs_is_full:
        reference = lhs if lhs_is_full else rhs
    if lhs._ragged_dims == rhs._ragged_dims or lhs_ragged > rhs_ragged:
        ragged_dims = lhs._ragged_dims
    elif rhs_ragged > lhs_ragged:
        ragged_dims = rhs._ragged_dims
        reference = rhs
    else:
        if lhs_is_full != rhs_is_full:
            ragged_dims = reference._ragged_dims
        elif lhs_ragged == rhs_ragged:
            ragged_dims = lhs._ragged_dims
        else:
            ragged_dims = tuple(sorted(lhs_ragged | rhs_ragged))
    rank = lhs._physical_shape.size(1)
    lhs_shape, rhs_shape = lhs._physical_shape, rhs._physical_shape
    compatible = (lhs_shape == rhs_shape) | (lhs_shape == 1) | (rhs_shape == 1)
    torch._assert_async(compatible.all(), "NestedTensor per-element shapes are not broadcast-compatible")
    physical_shape = torch.where(lhs_shape == 1, rhs_shape, lhs_shape)
    counts = physical_shape[:, list(ragged_dims)].prod(1)
    offsets = torch.cat((lhs._offsets.new_zeros(1), counts.to(lhs._offsets.dtype).cumsum(0)))
    packed_sizes = element_shapes = None
    known_ragged_offsets = None
    if not _is_compiling() and lhs._element_shapes is not None and rhs._element_shapes is not None:
        from torch._subclasses.fake_tensor import maybe_get_fake_mode

        fake_mode = maybe_get_fake_mode(lhs.values()) or maybe_get_fake_mode(rhs.values())
        if fake_mode is not None and fake_mode.shape_env is None:
            # Standalone FakeTensor has no dynamic size allocator. Its retained
            # concrete shapes still describe the complete broadcast geometry.
            element_shapes = tuple(
                tuple(torch.broadcast_shapes(left, right))
                for left, right in zip(lhs._element_shapes, rhs._element_shapes)
            )
            packed_sizes = tuple(math.prod(shape[dim] for dim in ragged_dims) for shape in element_shapes)
            levels = type(lhs)._hierarchical_level_sizes_from_element_shapes(element_shapes, ragged_dims)
            known_ragged_offsets = tuple(offsets.new_tensor((0, *accumulate(widths))) for widths in levels)
    rows = sum(packed_sizes) if packed_sizes is not None else _layout_scalar(counts.sum())
    torch._check(rows >= 0)
    static_dims = tuple(dim for dim in range(rank) if dim not in ragged_dims)

    device = lhs.values().device
    counts_device = counts.to(device=device)
    batch = torch.repeat_interleave(torch.arange(_batch_size(lhs), device=device), counts_device, output_size=rows)
    local = torch.arange(rows, device=device) - offsets.to(device=device)[batch]
    shape_device = physical_shape.to(device=device)
    coordinates: dict[int, Tensor] = {}
    for dim in reversed(ragged_dims[1:]):
        # Existing packed rows always have positive radices. Extend the
        # empty coordinate domain with radix one, including inactive lanes
        # of a native vectorized gather, before integer division.
        width = shape_device[:, dim].index_select(0, batch).clamp_min(1)
        coordinates[dim] = local.remainder(width)
        local = torch.div(local, width, rounding_mode="floor")
    # The leading coordinate is the remaining quotient, already in range.
    coordinates[ragged_dims[0]] = local

    def aligned_values(source):
        source_shape = source._physical_shape.to(device=device)
        source_local = torch.zeros_like(batch)
        for dim in source._ragged_dims:
            width = source_shape[:, dim].index_select(0, batch)
            coordinate = torch.where(width == 1, 0, coordinates[dim])
            source_local = source_local * width + coordinate
        index = source.packed_offsets(device=device)[batch] + source_local
        indices = [index]
        surviving_static = []
        for dim in source._static_dims:
            if dim in coordinates:
                width = source_shape[:, dim].index_select(0, batch)
                indices.append(torch.where(width == 1, 0, coordinates[dim]))
            else:
                indices.append(slice(None))
                surviving_static.append(dim)
        # A source's static axis can become a ragged output axis even when it
        # is not singleton. Index it together with the packed row, rather than
        # selecting zero or flattening across sample boundaries.
        values = source.values()[tuple(indices)]
        order = (0, *(1 + surviving_static.index(dim) for dim in static_dims))
        return values.permute(order)

    values = op(aligned_values(lhs), aligned_values(rhs), *extra_args, **extra_kwargs)
    if logical_frame is not None:
        # Native pointwise owners retain their input coordinate canvas.
        # The packed sample domain can be smaller than that logical capacity.
        logical_extents = logical_frame._max_physical_dims()
    else:
        # Static axes and empty batches retain their broadcast logical extents.
        # The factor is bounded by one, avoiding an intermediate overflow.
        lhs_extents, rhs_extents = lhs._max_physical_dims(), rhs._max_physical_dims()
        logical_extents = [
            torch.sym_max(left, right) * torch.sym_min(torch.sym_min(left, right), 1)
            for left, right in zip(lhs_extents, rhs_extents)
        ]
        if _batch_size(lhs):
            # Broadcasting operand maxima loses the sample pairing, e.g. lengths
            # (0, 1) and (1, 0) produce two empty samples, not a maximum of one.
            for dim in ragged_dims:
                maximum = torch.sym_max(lhs_extents[dim], rhs_extents[dim])
                # A non-singleton extent must survive every valid broadcast.
                # Retaining its expression preserves known axis equalities.
                if not (lhs._exact_ragged_maxima and rhs._exact_ragged_maxima and statically_known_true(maximum > 1)):
                    if element_shapes is None:
                        maximum = _layout_scalar(physical_shape[:, dim].amax())
                        torch._check(maximum >= 0)
                    else:
                        maximum = max(shape[dim] for shape in element_shapes)
                logical_extents[dim] = maximum
        else:
            # There are no shape rows to validate retained extents for an empty batch.
            for left, right in zip(lhs_extents, rhs_extents):
                if not _broadcast_condition_matches((left == right) | (left == 1) | (right == 1), lhs, rhs):
                    raise ValueError("Empty NestedTensor operands have incompatible retained logical extents")
            for dim in ragged_dims:
                extent = logical_extents[dim]
                if isinstance(extent, torch.SymInt):
                    logical_extents[dim] = _layout_scalar(torch.scalar_tensor(extent, dtype=torch.int64, device="cpu"))
    ragged_offsets = known_ragged_offsets
    if ragged_offsets is None:
        ragged_offsets = (
            (offsets,)
            if len(ragged_dims) == 1
            else _tensor_backed_ragged_offsets(physical_shape, ragged_dims, dtype=offsets.dtype)
        )
    result = type(lhs)._from_packed_raw(
        values,
        offsets,
        physical_shape,
        permutation=(*ragged_dims, *static_dims),
        ragged_dims=ragged_dims,
        ragged_offsets=ragged_offsets,
        batch_first=reference.batch_first,
        padding_value=reference.padding_value,
        mask_value=reference.mask_value,
        pin_memory=reference._pin_memory,
        outer_size=lhs._logical_shape_from_physical_dims(logical_extents),
        packed_sizes=packed_sizes,
        element_shapes=element_shapes,
        materialize_python_metadata=False,
        validate=False,
    )
    result._exact_ragged_maxima = logical_frame is None and bool(_batch_size(lhs))
    if logical_frame is not None:
        logical_frame._inherit_tangent_metadata(result)
    result._ragged_extents = result._new_ragged_extents()
    return result._packed_like_unchecked(values)


def _pointwise_common_frame(*operands, tangent_only=False):
    r"""Find the common NT canvas, preferring a marked operand when present."""
    from torch.fx.experimental.symbolic_shapes import guard_or_false

    from .nested_tensor import NestedTensor

    frame = None
    for operand in operands:
        if isinstance(operand, NestedTensor):
            if frame is None:
                frame = operand
            if getattr(operand, "_is_aot_tangent", False):
                frame = operand
                break
    if frame is None or (tangent_only and not getattr(frame, "_is_aot_tangent", False)):
        return None
    for operand in operands:
        if not isinstance(operand, NestedTensor):
            continue
        if (
            operand.batch_first != frame.batch_first
            or len(operand._logical_shape) != len(frame._logical_shape)
            or not all(
                guard_or_false(left == right) for left, right in zip(operand._logical_shape, frame._logical_shape)
            )
        ):
            return None
    return frame


def _pointwise_tangent_frame(*operands):
    r"""Find a marked NT's common canvas; callers resolve operand broadcasting."""
    return _pointwise_common_frame(*operands, tangent_only=True)


def _finalize_binary_result(input, other, result):
    r"""Canonicalize public value geometry above the native autograd owner."""
    from .nested_tensor import NestedTensor, _layout_scalar

    if (
        not isinstance(input, NestedTensor)
        or not isinstance(other, NestedTensor)
        or not isinstance(result, NestedTensor)
        or _pointwise_tangent_frame(input, other) is not None
        or not _batch_size(result)
        or not result._ragged_dims
        or result._exact_ragged_maxima
    ):
        return result
    physical = list(result._max_physical_dims())
    for axis in result._ragged_dims:
        physical[axis] = _layout_scalar(result._physical_shape[:, axis].amax())
        torch._check(physical[axis] >= 0)
    values = result.values()
    output = type(result)._from_packed_raw(
        values,
        result._offsets,
        result._physical_shape,
        permutation=result._permutation,
        ragged_dims=result._ragged_dims,
        ragged_offsets=result._persistent_ragged_offsets(),
        batch_first=result.batch_first,
        padding_value=result.padding_value,
        mask_value=result.mask_value,
        pin_memory=result._pin_memory,
        outer_size=result._logical_shape_from_physical_dims(physical),
        packed_sizes=result._packed_sizes,
        element_shapes=result._element_shapes,
        validate=False,
    )
    output._exact_ragged_maxima = True
    output._ragged_extents = output._new_ragged_extents()
    return output._packed_like_unchecked(values)


def _binary_op_maybe_tensor(input, other, op, *extra_args, _native_owner=False, **extra_kwargs):
    r"""Keep native owner coordinates, then finalize public packed results."""
    from .nested_tensor import NestedTensor

    logical_frame = _pointwise_common_frame(input, other) if _native_owner else _pointwise_tangent_frame(input, other)
    result = _binary_op_maybe_tensor_impl(input, other, op, *extra_args, logical_frame=logical_frame, **extra_kwargs)
    if isinstance(input, NestedTensor) and isinstance(other, NestedTensor) and isinstance(result, NestedTensor):
        result._is_aot_tangent = logical_frame is not None and getattr(logical_frame, "_is_aot_tangent", False)
    return result if _native_owner else _finalize_binary_result(input, other, result)


def _binary_op_maybe_tensor_impl(input, other, op, *extra_args, logical_frame=None, **extra_kwargs):
    r"""
    Apply a binary op between a NestedTensor and a tensor/scalar/NestedTensor.

    Performance notes:
    - **Scalar or 0-dim tensor ``other``**: O(1) — op runs directly on packed
      ``_values`` with no unpack/repack overhead. This is the common training path.
    - **Matched-layout NestedTensor ``other``**: O(1) — packed-layout fast-path,
      op runs on ``_values`` directly.
    - **Dense tensor ``other``**: read by ``_dense_alignment`` and rewritten into packed axis
      order, so a tail broadcast costs nothing and a per-sample operand costs one
      ``index_select``. This holds for permuted layouts too; the per-element loop below is
      reached only by shapes no packed reading serves.
    - **Mismatched-layout NestedTensor ``other``**: equal-rank operands are read through their
      joint ragged coordinates. Lower-rank operands right-align into the wider packed layout
      when possible, and use O(B) over ``_unpack()`` otherwise.
    """
    from .aten_functions import _is_fake_tensor, _packed_with_static_tail_from_values, _packed_with_tail_from_values
    from .nested_tensor import NestedTensor

    def _rebuild_from(reference, values, reference_values):
        if values.shape[1:] != reference_values.shape[1:]:
            if values.dim() == reference_values.dim():
                result = _packed_with_static_tail_from_values(reference, values)
            else:
                result = _packed_with_tail_from_values(reference, values)
        else:
            result = reference._packed_like_unchecked(values)
        if isinstance(other, NestedTensor) and input._ragged_dims and not input._same_row_splits(other):
            # Eager replay may resolve independent partitions through a fast
            # path after tracing a joint broadcast. Keep its geometry child.
            result._ragged_extents = result._new_ragged_extents()
        return result

    def _rebuild(values, reference_values):
        return _rebuild_from(input, values, reference_values)

    # Normalize: input is always the NestedTensor
    cls = type(input) if isinstance(input, NestedTensor) else type(other)
    reverse = False
    if not isinstance(input, cls):
        reverse = True
        input, other = other, input

    if (
        isinstance(other, Tensor)
        and not isinstance(other, cls)
        and other.dim() == input.dim() + 1
        and input.batch_first
    ):
        # A leading dense broadcast axis also appears in vectorized VJPs.
        # Insert it as a static per-element axis, then keep the logical sample
        # axis at position one rather than dropping the extra tangent axis.
        expanded = torch.ops.aten.transpose.int(torch.ops.aten.unsqueeze.default(input, 1), 0, 1)
        lhs, rhs = (other, expanded) if reverse else (expanded, other)
        return op(lhs, rhs, *extra_args, **extra_kwargs)

    if _batch_size(input) == 0 and not isinstance(other, cls):
        input_values = input.values()
        new_values = (
            op(other, input_values, *extra_args, **extra_kwargs)
            if reverse
            else op(input_values, other, *extra_args, **extra_kwargs)
        )
        return _rebuild(new_values, input_values)

    # NT + scalar or 0-d tensor (most common in training)
    if not isinstance(other, Tensor) or other.dim() == 0:
        # Preserve PyTorch's weak Python-scalar semantics. Converting a Python
        # float to a zero-dimensional tensor of the result dtype rounds it
        # before the operation (notably for fp16/bf16). Keep actual 0-D tensor
        # operands unchanged too, including device and autograd behavior.
        new_values = (
            op(other, input.values(), *extra_args, **extra_kwargs)
            if reverse
            else op(input.values(), other, *extra_args, **extra_kwargs)
        )
        return input._packed_like_unchecked(new_values)

    # Resolve dense operands directly to packed values when possible. ``_dense_alignment`` reads
    # the operand against the logical shape and ``_dense_alignment_to_values`` rewrites it into
    # packed axis order, so this serves every layout -- permuted ones included -- without
    # materializing padded storage or looping over elements.
    if not isinstance(other, cls):
        resolved = _resolve_dense_for_values(input, other)
        if resolved is not None:
            input_values = input.values()
            lhs, rhs = (resolved, input_values) if reverse else (input_values, resolved)
            return _rebuild(op(lhs, rhs, *extra_args, **extra_kwargs), input_values)

        # Convert padded tensor to NT if shapes match and no packed-value
        # resolver applies. This is a fallback, not the transformer hot path.
        aligned_other = _maybe_align_dense_to_nested(input, other)
        if aligned_other is not None:
            other = aligned_other

    # NT + NT
    if isinstance(other, cls):
        if _batch_size(input) != _batch_size(other):
            raise ValueError(
                "NestedTensor batch length mismatch between input and other: "
                f"input={_batch_size(input)}, other={_batch_size(other)}"
            )
        if _needs_joint_ragged_broadcast(input, other, preserve_frame=logical_frame is not None):
            lhs, rhs = (other, input) if reverse else (input, other)
            return _binary_joint_ragged_broadcast(lhs, rhs, op, extra_args, extra_kwargs, logical_frame=logical_frame)
        # Retained singleton ragged dimensions are compatible broadcasts, not
        # equal topologies. Route them before _has_same_structure can add an
        # equality assertion for tensor-backed offsets in a compiled graph.
        for target, source, target_is_input in ((input, other, True), (other, input, False)):
            if not _has_retained_ragged_singleton_source(target, source):
                continue
            aligned = _broadcast_nested_to_values(target, source, allow_target_static_broadcast=True)
            if aligned is not None:
                target_values = target.values()
                lhs, rhs = (target_values, aligned) if target_is_input else (aligned, target_values)
                if reverse:
                    lhs, rhs = rhs, lhs
                return _rebuild_from(target, op(lhs, rhs, *extra_args, **extra_kwargs), target_values)
        if input._has_same_structure(other):
            if not _empty_same_structure_broadcast_matches(input, other):
                raise ValueError("Empty NestedTensor operands have incompatible retained logical extents")
            input_values, other_values = input.values(), other.values()
            lhs_v, rhs_v = (other_values, input_values) if reverse else (input_values, other_values)
            new_values = op(lhs_v, rhs_v, *extra_args, **extra_kwargs)
            # Fast path (the common elementwise case): the op preserved the static tail, so the ragged
            # metadata is reused as-is -- a single ``torch.Size`` comparison, no rebuild. Only when the
            # trailing (non-ragged) dims actually broadcast -- e.g. (N,1,5,1,3) - (N,K,1,5,3) -> (N,K,5,5,3)
            # -- is the tail re-derived, rather than silently copying the left operand's element shape.
            reference = input if logical_frame is None else logical_frame
            return _rebuild_from(reference, new_values, reference._packed_values)

        # Independent partitions may coincide on this batch and differ on the
        # next. Do not install the square path's equality assertion just to
        # decide whether that specialization applies. Shared offsets remain a
        # structurally known square; otherwise trace the rectangular product.
        if input._offsets is not other._offsets and (
            _is_compiling() or _is_fake_tensor(input._packed_values) or _is_fake_tensor(other._packed_values)
        ):
            rectangular = _binary_complementary_singleton_rectangular(input, other, op, extra_args, extra_kwargs)
            if rectangular is not None:
                return rectangular

        square = _binary_complementary_singleton_square(
            input,
            other,
            op,
            extra_args,
            extra_kwargs,
            allow_static_prefix=True,
        )
        if square is not None:
            return square

        rectangular = _binary_complementary_singleton_rectangular(input, other, op, extra_args, extra_kwargs)
        if rectangular is not None:
            return rectangular

        single_element = _binary_single_element_nested_broadcast(
            input,
            other,
            op,
            source_first=False,
            extra_args=extra_args,
            extra_kwargs=extra_kwargs,
        )
        if single_element is not None:
            return single_element

        single_element = _binary_single_element_nested_broadcast(
            other,
            input,
            op,
            source_first=True,
            extra_args=extra_args,
            extra_kwargs=extra_kwargs,
        )
        if single_element is not None:
            return single_element

        aligned_other = _broadcast_nested_to_values(input, other, allow_target_static_broadcast=True)
        if aligned_other is not None:
            input_values = input.values()
            new_values = op(input_values, aligned_other, *extra_args, **extra_kwargs)
            return _rebuild_from(input, new_values, input_values)

        aligned_input = _broadcast_nested_to_values(other, input, allow_target_static_broadcast=True)
        if aligned_input is not None:
            other_values = other.values()
            new_values = op(aligned_input, other_values, *extra_args, **extra_kwargs)
            return _rebuild_from(other, new_values, other_values)

        aligned_other = _broadcast_lower_rank_nested_to_values(input, other)
        if aligned_other is not None:
            input_values = input.values()
            lhs, rhs = (aligned_other, input_values) if reverse else (input_values, aligned_other)
            return _rebuild(op(lhs, rhs, *extra_args, **extra_kwargs), input_values)

        aligned_input = _broadcast_lower_rank_nested_to_values(other, input)
        if aligned_input is not None:
            other_values = other.values()
            lhs, rhs = (other_values, aligned_input) if reverse else (aligned_input, other_values)
            new_values = op(lhs, rhs, *extra_args, **extra_kwargs)
            if new_values.shape[1:] == other_values.shape[1:]:
                return other._packed_like_unchecked(new_values)
            return _packed_with_static_tail_from_values(other, new_values)

        if _batch_size(input) == 0:
            raise ValueError("Empty NestedTensor operands have incompatible retained layouts")

        # Re-derive elements with _unpack() rather than reading _storage: _cached_storage is filled on
        # first access and keeps whatever it saw, so a cache populated under no_grad (or below the
        # autograd layer) holds detached views that would silently cut autograd on this path.
        _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "ops._binary_op_maybe_tensor")
        layout = other if int(other._physical_shape.size(1)) > int(input._physical_shape.size(1)) else input
        lhs_s, rhs_s = (other._unpack(), input._unpack()) if reverse else (input._unpack(), other._unpack())
        return _nested_like_elements(
            layout,
            [op(x, y, *extra_args, **extra_kwargs) for x, y in zip(lhs_s, rhs_s)],
        )

    # Nothing the packed buffers can serve. Pair each element with its own slice of ``other``
    # instead; these paths announce themselves through the eager-fallback guard. The loop reads
    # a positional ragged extent by trimming it per element, which is a wider contract than the
    # packed resolver's, so it stays where it has always been: permuted layouts only.
    if not _is_packed_identity(input):
        per_element = _binary_per_element_dense(input, other, op, reverse, extra_args, extra_kwargs)
        if per_element is not None:
            return per_element

    broadcast_up = _binary_dense_padded_broadcast(input, other, op, reverse, extra_args, extra_kwargs)
    if broadcast_up is not None:
        return broadcast_up

    # A dense operand led by the batch dim whose remaining dims only broadcast per element, such as
    # a (B, S, 1, C) noise term against a (B, 1, ragged_N, C) tensor, and whose result changes the
    # element shape. _unpack() again, for the same autograd reason as the nested-nested path above.
    if (
        isinstance(other, Tensor)
        and other.dim() == input.dim()
        and other.shape[_get_batch_dim(input)] == _batch_size(input)
    ):
        _check_execution_guard(_ExecutionGuardKind.EAGER_FALLBACK, "ops._binary_op_maybe_tensor")
        pairs = zip(input._unpack(), other.unbind(_get_batch_dim(input)))
        return _nested_like_elements(
            input,
            [
                (
                    op(slice_, element, *extra_args, **extra_kwargs)
                    if reverse
                    else op(element, slice_, *extra_args, **extra_kwargs)
                )
                for element, slice_ in pairs
            ],
        )
    raise NotImplementedError(
        "NestedTensor binary op with non-scalar Tensor operand that is neither shape-aligned nor "
        f"broadcast-compatible with packed values: values shape {input.values().shape}, tensor shape {other.shape}"
    )


def _binary_op_compile_safe(args: tuple, kwargs: dict[str, object]) -> bool:
    r"""Return whether a torch-level binary op stays on a packed fast path."""
    from .nested_tensor import NestedTensor

    if len(args) < 2:
        return True

    lhs, rhs = args[0], args[1]
    input = lhs if isinstance(lhs, NestedTensor) else rhs if isinstance(rhs, NestedTensor) else None
    other = rhs if input is lhs else lhs
    if input is None:
        return True

    if not isinstance(other, Tensor) or other.dim() == 0:
        return True

    if isinstance(other, NestedTensor):
        if _batch_size(input) != _batch_size(other):
            return False
        if _needs_joint_ragged_broadcast(input, other):
            return True
        if _has_retained_ragged_singleton_source(input, other) or _has_retained_ragged_singleton_source(other, input):
            return True
        if input._has_same_structure(other):
            return True
        if (
            _complementary_singleton_square_operands(
                input, other, allow_static_prefix=True, require_matching_lengths=False
            )
            is not None
        ):
            return True
        if _can_broadcast_nested_to(
            input,
            other,
            allow_target_static_broadcast=True,
        ) or _can_broadcast_nested_to(
            other,
            input,
            allow_target_static_broadcast=True,
        ):
            return True
        return _can_broadcast_lower_rank_nested_to(input, other) or _can_broadcast_lower_rank_nested_to(other, input)

    try:
        if _resolve_dense_for_values(input, other) is not None:
            return True
    except NotImplementedError:
        return False

    aligned_other = _maybe_align_dense_to_nested(input, other)
    if aligned_other is not None:
        return input._has_same_structure(aligned_other)

    return False


def _broadcast_storage(ref: NestedTensor, value):
    r"""Broadcast a value to match ref's per-element storage layout."""
    cls = type(ref)
    if isinstance(value, cls):
        if _batch_size(ref) != _batch_size(value):
            raise ValueError(
                "NestedTensor batch length mismatch between ref and value: "
                f"ref={_batch_size(ref)}, value={_batch_size(value)}"
            )
        return value._storage
    aligned = _maybe_align_dense_to_nested(ref, value)
    if aligned is not None:
        return aligned._storage
    return [value] * _batch_size(ref)


def _ternary_op(layout_ref, input, tensor1, tensor2, op, **kwargs):
    r"""Apply a ternary op element-wise across three NestedTensor-compatible operands."""
    ref_elements = layout_ref._storage
    input_storage = _broadcast_storage(layout_ref, input)
    t1_storage = _broadcast_storage(layout_ref, tensor1)
    t2_storage = _broadcast_storage(layout_ref, tensor2)
    elements = []
    for t, x, t1, t2 in zip(ref_elements, input_storage, t1_storage, t2_storage):
        elements.append(
            op(
                _as_tensor_like(x, t),
                _as_tensor_like(t1, t),
                _as_tensor_like(t2, t),
                **kwargs,
            )
        )
    return type(layout_ref)(elements, **layout_ref._meta())


# Concatenation Helpers


def _concat_apply(
    input: NestedTensor,
    op: Callable[[Tensor], Tensor],
    shape_fn: Callable[[torch.Size], torch.Size],
):
    r"""Apply op to concatenated storage and split back using shape_fn."""
    cls = type(input)
    if _batch_size(input) == 0:
        return cls([], **input._meta(include_dtype=True))

    concat, shapes = input.concatenate()
    if not shapes:
        return cls([], **input._meta(include_dtype=True))

    output = op(concat)
    output_shapes = tuple(shape_fn(shape) for shape in shapes)
    return cls.from_concatenated(output, output_shapes, **input._meta())


def _concat_apply_same_shape(input: NestedTensor, op: Callable[[Tensor], Tensor]):
    r"""Apply a shape-preserving op directly to packed _values."""

    if _batch_size(input) == 0:
        return type(input)([], **input._meta(include_dtype=True))
    return input._packed_like_unchecked(op(input.values()))


def _static_dim_mask_from_element_shapes(
    element_shapes: tuple[tuple[int, ...], ...],
    physical_rank: int,
) -> tuple[bool, ...]:
    r"""Infer which per-element dims are static using cached Python metadata only."""
    if physical_rank <= 0 or not element_shapes:
        return ()

    static_dims: list[bool] = []
    for dim in range(physical_rank):
        sizes = [shape[dim] if dim < len(shape) else 0 for shape in element_shapes]
        if max(sizes) == 0:
            break
        first = sizes[0]
        static_dims.append(all(size == first for size in sizes))
    return tuple(static_dims)


def _concat_dim_for_tensor_dim(input: NestedTensor, dim: int) -> int | None:
    r"""Map a per-element tensor dim to the corresponding concatenated tensor dim, or None."""
    st = input._physical_shape
    if st.numel() == 0:
        return None
    if input._element_shapes is not None:
        static_dims = _static_dim_mask_from_element_shapes(input._element_shapes, int(st.size(1)))
    elif type(input)._is_tensor_backed_layout(input._permutation, input._ragged_dims):
        # The declared layout is exact: a ragged dim shares the packed axis, every other dim
        # owns the packed axis its position in the permutation gives it.
        rank = int(st.size(1))
        if dim < 0:
            dim += rank
        if dim < 0 or dim >= rank:
            raise IndexError(f"Dimension out of range for NestedTensor with {rank} dims: {dim}")
        if dim in input._ragged_dims:
            return None
        return 1 + input._static_dims.index(dim)
    else:
        if _is_compiling():
            _compile_unsupported(
                "NestedTensor metadata analysis",
                "compile-safe dimension mapping requires cached python element_shapes metadata",
            )
        # Compute which per-element dims have uniform size across all elements.
        # A dim is static iff all elements have the same size along that dim.
        # Strip trailing zero-padded columns (from elements with fewer dims).
        ncols = st.size(1)
        static_dims_list: list[bool] = []
        for d in range(ncols):
            col = st[:, d]
            if col.max().item() == 0:
                break  # trailing zero-pad
            static_dims_list.append(col.min().item() == col.max().item())
        static_dims = tuple(static_dims_list)
    if dim < 0:
        dim += len(static_dims)
    if dim < 0 or dim >= len(static_dims):
        raise IndexError(f"Dimension out of range for NestedTensor with {len(static_dims)} dims: {dim}")
    if dim == 0:
        return None
    if all(static_dims):
        return dim
    if not static_dims[dim]:
        return None
    static_indices = [i for i, is_static in enumerate(static_dims) if is_static]
    return 1 + static_indices.index(dim)


# ---------------------------------------------------------------------------
# Dimension Translation
# ---------------------------------------------------------------------------


def _batch_size(input: NestedTensor) -> int:
    r"""Retain the logical batch extent, including its symbol across layout rebuilds."""
    return input._logical_shape[_get_batch_dim(input)]


def _get_batch_dim(input: NestedTensor) -> int:
    r"""Return the owner axis, which is always zero for scalar samples."""
    return type(input)._batch_dim_from_logical_shape(input._logical_shape, input.batch_first)


def _aligned_values(reference: NestedTensor, other: Tensor) -> Tensor:
    r"""Read exactly the observations in reference order, without broadcasting labels."""
    from .nested_tensor import NestedTensor

    message = "Per-sample observation shapes must match"
    if other.dim() != reference.dim():
        raise ValueError(message)
    if not isinstance(other, NestedTensor):
        for extent, size in zip(reference.shape, other.shape):
            equal = extent == size
            if isinstance(equal, torch.SymBool):
                torch._check(equal, lambda: message)
            elif not equal:
                raise ValueError(message)
        return _packed_dense_values(reference, other)
    if _get_batch_dim(reference) != _get_batch_dim(other):
        other = other.transpose(0, 1)
    if reference._has_same_layout(other):
        return other.values()
    if not type(reference)._meta_tensor_equal(
        reference._physical_shape, other._physical_shape, message, runtime_assert=True
    ):
        raise ValueError(message)
    return _expand_nested_as_values(reference, other)


def _packed_dense_values(reference: NestedTensor, tensor: Tensor) -> Tensor:
    r"""Read valid positions in packed order, retaining any extra trailing dense axes."""
    tensor = tensor.movedim(_get_batch_dim(reference), 0)
    values = tensor[reference._packed_dense_index(device=tensor.device, match_static=True)]
    # Advanced indexing leaves static axes in logical order. A transpose can
    # retain a different static-axis order in the packed values.
    static_dims = reference._static_dims
    logical_static_dims = sorted(static_dims)
    permutation = (
        0,
        *(1 + logical_static_dims.index(dim) for dim in static_dims),
        *range(1 + len(static_dims), values.dim()),
    )
    return values.permute(permutation)


def _normalize_dim(dim: int, ndim: int) -> int:
    r"""Normalize a negative dimension index to positive."""
    if dim < 0:
        dim += ndim
    return dim


def _is_packed_identity(input: NestedTensor) -> bool:
    r"""Whether the packed layout matches the logical element order (identity permutation).

    Several packed fast paths use a per-element dim index (``logical - batch``) to index the
    packed ``_values`` tensor and to detect the ragged dim. That is only valid when the element
    layout has not been permuted (e.g. by ``transpose``/``movedim`` to a channel-first
    ``(B, C, L)`` layout, where the ragged dim moves to packed axis 0). For non-identity
    permutations, callers must fall back to the per-element path.
    """
    permutation = input._permutation
    if permutation is None:
        return True
    return tuple(permutation) == tuple(range(input._physical_shape.size(1)))


def _translate_dim(input: NestedTensor, dim: int) -> int:
    r"""Translate a NestedTensor dimension to a per-element dimension."""
    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dim == batch_dim:
        raise ValueError("Cannot translate the batch dimension for NestedTensor.")
    return dim - int(dim > batch_dim)


def _physical_to_values_dim(input: NestedTensor, physical_dim: int) -> int | None:
    r"""Map a per-element physical dimension to its packed ``_values`` axis.

    Every varying dimension is collapsed into packed axis 0, so no individual
    varying dimension has a generic one-to-one packed axis. Static dimensions
    follow axis 0 in ``_static_dims`` (packed permutation) order.
    """
    physical_dim = int(physical_dim)
    rank = int(input._physical_shape.size(1))
    if physical_dim < 0 or physical_dim >= rank:
        raise IndexError(f"Physical dimension out of range for rank {rank}: {physical_dim}")
    if physical_dim in input._varying_dims:
        return None
    try:
        return 1 + input._static_dims.index(physical_dim)
    except ValueError as exc:
        raise RuntimeError(
            f"NestedTensor physical dimension {physical_dim} is absent from packed layout " f"{input._permutation}"
        ) from exc


def _translate_dims(input: NestedTensor, dims: Sequence[int]) -> tuple[int, ...]:
    r"""Translate multiple NestedTensor dimensions to per-element dimensions."""
    return tuple(_translate_dim(input, dim) for dim in dims)


def _translate_non_batch_dim(input: NestedTensor, dim: int, *, name: str = "dim") -> int:
    r"""Translate a non-batch dimension, raising ValueError if dim is the batch dim."""
    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dim == batch_dim:
        raise ValueError(f"{name} along the batch dimension is not supported for NestedTensor.")
    return _translate_dim(input, dim)


def _batch_leading_valid_mask_from_sizes(
    sizes: Tensor,
    non_batch_shape: Sequence[int],
    *,
    device,
) -> Tensor:
    r"""Build a batch-leading boolean validity mask from per-element physical sizes."""
    batch_size = int(sizes.shape[0])
    non_batch_shape = tuple(int(size) for size in non_batch_shape)
    if batch_size == 0:
        return torch.empty((0, *non_batch_shape), dtype=torch.bool, device=device)
    if not non_batch_shape:
        return torch.ones((batch_size,), dtype=torch.bool, device=device)

    sizes = sizes.to(device=device, dtype=torch.long)
    valid = torch.ones((batch_size, *non_batch_shape), dtype=torch.bool, device=device)
    size_view = [batch_size] + [1] * len(non_batch_shape)
    for dim, max_size in enumerate(non_batch_shape):
        coord_shape = [1] * (len(non_batch_shape) + 1)
        coord_shape[dim + 1] = max_size
        coord = torch.arange(max_size, device=device, dtype=torch.long).view(coord_shape)
        valid &= coord < sizes[:, dim].view(size_view)
    return valid


# ---------------------------------------------------------------------------
# Elementwise op lists
# ---------------------------------------------------------------------------
# Both the torch level (torch_functions.py) and aten level
# (aten_functions.py, torch.compile traceability) registration lists are
# maintained here so additions/removals stay in sync.

aten = torch.ops.aten

# -- Unary ops ---------------------------------------------------------------

TORCH_UNARY_ELEMENTWISE_OPS = [
    torch.abs,
    torch.neg,
    torch.sign,
    torch.sgn,
    torch.ceil,
    torch.floor,
    torch.round,
    torch.trunc,
    torch.frac,
    torch.reciprocal,
    torch.sqrt,
    torch.square,
    torch.rsqrt,
    torch.exp,
    torch.exp2,
    torch.expm1,
    torch.log,
    torch.log2,
    torch.log10,
    torch.log1p,
    torch.sin,
    torch.cos,
    torch.tan,
    torch.asin,
    torch.acos,
    torch.atan,
    torch.sinh,
    torch.cosh,
    torch.tanh,
    torch.asinh,
    torch.acosh,
    torch.atanh,
    torch.sigmoid,
    torch.digamma,
    torch.lgamma,
    torch.logit,
    torch.relu,
    torch.isnan,
    torch.isinf,
    torch.isfinite,
    torch.logical_not,
    torch.erf,
    torch.erfc,
    torch.erfinv,
    torch.positive,
    torch.bitwise_not,
]

ATEN_UNARY_ELEMENTWISE_OPS = [
    aten.abs.default,
    aten.neg.default,
    aten.sign.default,
    aten.sgn.default,
    aten.ceil.default,
    aten.floor.default,
    aten.round.default,
    aten.trunc.default,
    aten.frac.default,
    aten.reciprocal.default,
    aten.sqrt.default,
    aten.square.default,
    aten.rsqrt.default,
    aten.exp.default,
    aten.exp2.default,
    aten.expm1.default,
    aten.log.default,
    aten.log2.default,
    aten.log10.default,
    aten.log1p.default,
    aten.sin.default,
    aten.cos.default,
    aten.tan.default,
    aten.asin.default,
    aten.acos.default,
    aten.atan.default,
    aten.sinh.default,
    aten.cosh.default,
    aten.tanh.default,
    aten.asinh.default,
    aten.acosh.default,
    aten.atanh.default,
    aten.sigmoid.default,
    aten.digamma.default,
    aten.lgamma.default,
    aten.logit.default,
    aten.relu.default,
    aten.isnan.default,
    aten.isinf.default,
    aten.isfinite.default,
    aten.logical_not.default,
    aten.erf.default,
    aten.erfc.default,
    aten.erfinv.default,
    aten.positive.default,
    aten.bitwise_not.default,
    # Aten-only: activations that go through F.* at torch level
    aten.gelu.default,
    aten.silu.default,
    aten.mish.default,
    aten.hardsigmoid.default,
    aten.hardswish.default,
    aten.hardtanh.default,
    aten.leaky_relu.default,
    aten.elu.default,
    aten.celu.default,
    aten.selu.default,
    # Aten-only: in-place ops with no torch.* public API
    aten.zero_.default,
    aten.fill_.Scalar,
]

# -- Binary ops ---------------------------------------------------------------

TORCH_BINARY_ELEMENTWISE_OPS = [
    torch.add,
    torch.sub,
    torch.mul,
    torch.div,
    torch.true_divide,
    torch.floor_divide,
    torch.remainder,
    torch.fmod,
    torch.pow,
    torch.atan2,
    torch.maximum,
    torch.minimum,
    torch.eq,
    torch.ne,
    torch.gt,
    torch.ge,
    torch.lt,
    torch.le,
    torch.logical_and,
    torch.logical_or,
    torch.logical_xor,
    torch.bitwise_and,
    torch.bitwise_or,
    torch.bitwise_xor,
    torch.bitwise_left_shift,
    torch.bitwise_right_shift,
    torch.hypot,
    torch.logaddexp,
    torch.logaddexp2,
    torch.nextafter,
]

ATEN_BINARY_ELEMENTWISE_OPS = [
    aten.add.Tensor,
    aten.sub.Tensor,
    aten.mul.Tensor,
    aten.div.Tensor,
    aten.div.Tensor_mode,
    aten.floor_divide.default,
    aten.remainder.Tensor,
    aten.fmod.Tensor,
    aten.pow.Tensor_Tensor,
    aten.pow.Tensor_Scalar,
    aten.pow.Scalar,
    aten.atan2.default,
    aten.maximum.default,
    aten.minimum.default,
    aten.eq.Tensor,
    aten.eq.Scalar,
    aten.ne.Tensor,
    aten.ne.Scalar,
    aten.gt.Tensor,
    aten.gt.Scalar,
    aten.ge.Tensor,
    aten.ge.Scalar,
    aten.lt.Tensor,
    aten.lt.Scalar,
    aten.le.Tensor,
    aten.le.Scalar,
    aten.logical_and.default,
    aten.logical_or.default,
    aten.logical_xor.default,
    aten.bitwise_and.Tensor,
    aten.bitwise_or.Tensor,
    aten.bitwise_xor.Tensor,
    aten.bitwise_left_shift.Tensor,
    aten.bitwise_right_shift.Tensor,
    # Python operator aliases can reach dispatch without decomposition in inference mode.
    aten.__and__.Tensor,
    aten.__or__.Tensor,
    aten.__xor__.Tensor,
    aten.__lshift__.Tensor,
    aten.__rshift__.Tensor,
    # Scalar overloads (same op, different aten dispatch key)
    aten.add.Scalar,
    aten.sub.Scalar,
    aten.mul.Scalar,
    aten.div.Scalar,
    aten.div.Scalar_mode,
    aten.floor_divide.Scalar,
    aten.remainder.Scalar,
    aten.fmod.Scalar,
    aten.bitwise_and.Scalar,
    aten.bitwise_or.Scalar,
    aten.bitwise_xor.Scalar,
    aten.bitwise_left_shift.Tensor_Scalar,
    aten.bitwise_right_shift.Tensor_Scalar,
    aten.__and__.Scalar,
    aten.__or__.Scalar,
    aten.__xor__.Scalar,
    aten.__lshift__.Scalar,
    aten.__rshift__.Scalar,
    # Aten-only: backward activation ops (grad_output, self/output → grad_input)
    aten.gelu_backward.default,
    aten.silu_backward.default,
    aten.sigmoid_backward.default,
    aten.tanh_backward.default,
    aten.threshold_backward.default,
    aten.hardswish_backward.default,
    aten.hardsigmoid_backward.default,
    aten.leaky_relu_backward.default,
    aten.mish_backward.default,
    aten.native_dropout_backward.default,
    # lerp.Scalar is binary (third arg is a scalar weight, forwarded via *extra)
    aten.lerp.Scalar,
]
# Reductions


def _reduce_dim(
    input: NestedTensor,
    op,
    dim: int,
    keepdim: bool,
    *,
    dtype: torch.dtype | None = None,
    **op_kwargs,
):
    r"""Reduce a NestedTensor along a single dimension."""
    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dtype is not None:
        op_kwargs["dtype"] = dtype
    if dim == batch_dim:
        results = [op(t, **op_kwargs) for t in input._storage]
        output = torch.stack(results)
        if keepdim:
            return output.unsqueeze(batch_dim)
        return output
    dim_adj = _translate_dim(input, dim)
    results = [op(t, dim=dim_adj, keepdim=keepdim, **op_kwargs) for t in input._storage]
    return _stack_or_nest(results, input)


def _reduce_dims_masked(
    input: NestedTensor,
    dims: Sequence[int],
    op,
    keepdim: bool,
    *,
    dtype: torch.dtype | None = None,
    fill_value: float | int | bool,
):
    r"""Reduce over multiple dims using a padded tensor with masked fill values."""
    dims = tuple(_normalize_dim(d, input.dim()) for d in dims)
    tensor, mask = input.tensor_mask
    valid = mask if not input.mask_value else ~mask
    while valid.dim() < tensor.dim():
        valid = valid.unsqueeze(-1)
    fill = torch.full_like(tensor, fill_value)
    data = torch.where(valid, tensor, fill)
    if dtype is not None:
        return op(data, dim=dims, keepdim=keepdim, dtype=dtype)
    return op(data, dim=dims, keepdim=keepdim)


def _reduce_none(input: NestedTensor, op, *, dtype: torch.dtype | None = None, keepdim: bool = False, **op_kwargs):
    r"""Reduce all elements to a scalar (no dim specified)."""
    if dtype is not None:
        op_kwargs["dtype"] = dtype
    result = op(input.values().reshape(-1), **op_kwargs)
    if keepdim:
        return result.reshape((1,) * input.dim())
    return result


def _reduce_none_pair(input: NestedTensor, op, *, dtype: torch.dtype | None = None, keepdim: bool = False, **op_kwargs):
    r"""Reduce all elements to a scalar pair (e.g. var_mean, no dim specified)."""
    if dtype is not None:
        op_kwargs["dtype"] = dtype
    a, b = op(input.values().reshape(-1), **op_kwargs)
    if keepdim:
        shape = (1,) * input.dim()
        return a.reshape(shape), b.reshape(shape)
    return a, b


def _reduce_multi_dim(
    input: NestedTensor,
    op,
    dims: Sequence[int],
    keepdim: bool,
    *,
    dtype: torch.dtype | None = None,
    **op_kwargs,
):
    r"""Per-element reduction over multiple non-batch dims."""
    dims = tuple(_normalize_dim(d, input.dim()) for d in dims)
    batch_dim = _get_batch_dim(input)
    if batch_dim in dims:
        raise NotImplementedError("Reduction over batch dim + other dims is not supported for NestedTensor.")
    dims_adj = _translate_dims(input, dims)
    op_kwargs["dim"] = dims_adj
    op_kwargs["keepdim"] = keepdim
    if dtype is not None:
        op_kwargs["dtype"] = dtype
    ret = [op(t, **op_kwargs) for t in input._storage]
    return _stack_or_nest(ret, input)


def _reduce(
    input: NestedTensor,
    op,
    dim,
    keepdim: bool,
    *,
    dtype: torch.dtype | None = None,
    fill_value=_MISSING,
    **op_kwargs,
):
    r"""Unified reduction dispatcher for NestedTensor."""
    if dim is None:
        return _reduce_none(input, op, dtype=dtype, keepdim=keepdim, **op_kwargs)
    if isinstance(dim, int):
        return _reduce_dim(input, op, dim, keepdim, dtype=dtype, **op_kwargs)
    dims = tuple(dim)
    if len(dims) == 1:
        return _reduce_dim(input, op, dims[0], keepdim, dtype=dtype, **op_kwargs)
    normalized = tuple(_normalize_dim(d, input.dim()) for d in dims)
    if fill_value is not _MISSING and _get_batch_dim(input) in normalized:
        return _reduce_dims_masked(input, dims, op, keepdim, dtype=dtype, fill_value=fill_value)
    return _reduce_multi_dim(input, op, dims, keepdim, dtype=dtype, **op_kwargs)


def _reduce_dim_pair(input: NestedTensor, op, dim: int, keepdim: bool, **op_kwargs):
    r"""Reduction returning a pair (e.g. values+indices) per element."""
    dim = _normalize_dim(dim, input.dim())
    batch_dim = _get_batch_dim(input)
    if dim == batch_dim:
        firsts, seconds = [], []
        for t in input._storage:
            a, b = op(t, **op_kwargs)
            firsts.append(a)
            seconds.append(b)
        first, second = torch.stack(firsts), torch.stack(seconds)
        if keepdim:
            first = first.unsqueeze(batch_dim)
            second = second.unsqueeze(batch_dim)
        return first, second
    dim_adj = _translate_dim(input, dim)
    firsts, seconds = [], []
    for t in input._storage:
        a, b = op(t, dim=dim_adj, keepdim=keepdim, **op_kwargs)
        firsts.append(a)
        seconds.append(b)
    return _stack_or_nest(firsts, input), _stack_or_nest(seconds, input)


# Normalization & Validation Helpers


def _normalize_shape_tuple(normalized_shape) -> tuple[int, ...]:
    r"""Normalize a ``normalized_shape`` argument to a tuple."""
    return (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)


def _packed_normalize_axes(input: NestedTensor, normalized_shape: tuple[int, ...]) -> tuple[int, ...] | None:
    r"""Return the packed ``_values`` axes that carry the normalized trailing dimensions.

    ``normalized_shape`` names the trailing *logical* element dimensions, while the
    normalization kernels reduce the trailing axes of ``_values``, which are in packed
    permutation order. The two coincide only for an identity layout, so resolve every
    named dimension through the packed layout instead of assuming they line up. Returns
    ``None`` when a named dimension is ragged -- collapsed into packed axis 0, so it has
    no packed axis of its own -- or when its extent disagrees with ``normalized_shape``.
    """
    if not normalized_shape:
        return ()
    rank = int(input._physical_shape.size(1))
    ndim = len(normalized_shape)
    if ndim > rank:
        return None
    axes = []
    for offset, physical_dim in enumerate(range(rank - ndim, rank)):
        values_dim = _physical_to_values_dim(input, physical_dim)
        if values_dim is None:
            return None
        if int(input.values().shape[values_dim]) != int(normalized_shape[offset]):
            return None
        axes.append(values_dim)
    return tuple(axes)


def _packed_normalize(input: NestedTensor, normalized_shape: tuple[int, ...], run: Callable[[Tensor], Tensor]):
    r"""Apply a normalization to packed values, moving the named axes into reducing position.

    A permuted layout keeps the named dimensions on packed storage but not at the end of
    it, so rotate them to the trailing axes for the kernel and rotate the result back. The
    identity case is the common one and takes no copy at all.
    """
    axes = _packed_normalize_axes(input, normalized_shape)
    values = input.values()
    if axes is None:
        if _batch_size(input) == 0 and input._permutation:
            # An empty slice retains the logical tail even when it was packed
            # into axis zero. Restore it for native validation and affine VJPs.
            dense = values.reshape(0, *input._max_physical_dims())
            return input._packed_like_unchecked(run(dense).reshape_as(values))
        return None
    target = tuple(range(values.dim() - len(axes), values.dim()))
    if axes == target:
        return input._packed_like_unchecked(run(values))
    return input._packed_like_unchecked(run(values.movedim(axes, target)).movedim(target, axes))


def _packed_layer_norm(
    input: NestedTensor,
    normalized_shape: tuple[int, ...],
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
):
    r"""Run layer norm on packed ``_values`` when the normalized dimensions are static."""

    def run(values: Tensor) -> Tensor:
        output, _, _ = torch.ops.aten.native_layer_norm.default(values, normalized_shape, weight, bias, eps)
        return output

    return _packed_normalize(input, normalized_shape, run)


def _packed_rms_norm(input: NestedTensor, normalized_shape: tuple[int, ...], weight: Tensor | None, eps):
    r"""Run RMS norm on packed ``_values`` when the normalized dimensions are static."""

    def run(values: Tensor) -> Tensor:
        return torch.ops.aten.rms_norm.default(values, normalized_shape, weight, eps)

    return _packed_normalize(input, normalized_shape, run)


def _run_layer_norm(
    input: NestedTensor,
    normalized_shape,
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
    *,
    op_name: str,
    fallback: Callable[[Tensor, tuple[int, ...], Tensor | None, Tensor | None, float], Tensor],
):
    r"""Run layer norm with one shared NestedTensor policy boundary."""
    normalized = _normalize_shape_tuple(normalized_shape)
    output = _packed_layer_norm(input, normalized, weight, bias, eps)
    if output is not None:
        return output
    if _is_compiling():
        _compile_unsupported(op_name, "only static normalized tails that stay on packed storage are compile-safe")
    return _map_storage_serial(input, lambda t: fallback(t, normalized, weight, bias, eps))


def _run_rms_norm(
    input: NestedTensor,
    normalized_shape,
    weight: Tensor | None,
    eps: float | None,
    *,
    op_name: str,
    fallback: Callable[[Tensor, tuple[int, ...], Tensor | None, float | None], Tensor],
):
    r"""Run RMS norm with one shared NestedTensor policy boundary."""
    normalized = _normalize_shape_tuple(normalized_shape)
    output = _packed_rms_norm(input, normalized, weight, eps)
    if output is not None:
        return output
    if _is_compiling():
        _compile_unsupported(op_name, "only static normalized tails that stay on packed storage are compile-safe")
    return _map_storage_serial(input, lambda t: fallback(t, normalized, weight, eps))


def _validate_probability(p: float, *, error_type: type[Exception]) -> None:
    r"""Validate a dropout probability with the caller's API-specific exception type."""
    if p < 0.0 or p > 1.0:
        raise error_type(f"dropout probability has to be between 0 and 1, but got {p}")


# Storage Mapping


def _stack_or_nest(values: Sequence, input: NestedTensor):
    r"""Stack results into a tensor, falling back to NestedTensor if shapes differ."""
    values = list(values)
    if not values:
        return type(input)([], **input._meta(include_dtype=True))
    if all(isinstance(value, Tensor) for value in values):
        first = values[0]
        if all(value.shape == first.shape for value in values[1:]):
            return torch.stack(values, dim=0 if input.batch_first or first.dim() == 0 else 1)
    return type(input)(values, **input._meta())


def _empty_spatial(input: NestedTensor, fn: Callable, *args, **kwargs):
    r"""Run the native zero-batch kernel so output geometry, dtype and gradients follow PyTorch."""
    from torch.nn import functional as F

    from .aten_functions import _packed_with_shape

    shape = input._max_physical_dims()
    if fn in (F.interpolate, F.channel_shuffle, F.pixel_shuffle, F.pixel_unshuffle):
        rank = len(shape) - 1
    elif fn in (
        F.conv1d,
        F.conv_transpose1d,
        F.avg_pool1d,
        F.max_pool1d,
        F.max_pool1d_with_indices,
        F.adaptive_avg_pool1d,
        F.adaptive_max_pool1d,
        F.adaptive_max_pool1d_with_indices,
        F.lp_pool1d,
        F.max_unpool1d,
    ):
        rank = 1
    elif fn in (
        F.conv2d,
        F.conv_transpose2d,
        F.avg_pool2d,
        F.max_pool2d,
        F.max_pool2d_with_indices,
        F.adaptive_avg_pool2d,
        F.adaptive_max_pool2d,
        F.adaptive_max_pool2d_with_indices,
        F.lp_pool2d,
        F.max_unpool2d,
    ):
        rank = 2
    else:
        rank = 3
    # Each sample may itself include a leading batch dimension.
    prefix = shape[:1] if len(shape) == rank + 2 else ()
    dense = input.values().reshape(0, *shape[len(prefix) :])

    def rebuild(tensor):
        dimensions = (*prefix, *tensor.shape[1:])
        values = tensor.reshape(0, *(dimensions[axis] for axis in input._static_dims))
        return _packed_with_shape(
            input,
            values,
            input._physical_shape,
            input._logical_shape_from_physical_dims(dimensions),
            permutation=input._permutation,
            packed_sizes=(),
            element_shapes=(),
        )

    if fn in (F.pixel_shuffle, F.pixel_unshuffle):
        # Pixel rearrangement preserves the element count. Infer the geometry
        # on one meta sample, then reshape the connected empty storage.
        sample = fn(dense.new_empty(shape, device="meta"), *args, **kwargs)
        return rebuild(dense.reshape(0, *sample.shape).clone())
    if fn in (F.max_unpool1d, F.max_unpool2d, F.max_unpool3d):
        args = (args[0].reshape_as(dense), *args[1:])
    result = fn(dense, *args, **kwargs)
    return tuple(rebuild(item) for item in result) if isinstance(result, tuple) else rebuild(result)


@torch._dynamo.disable
def _map_storage_serial(input: NestedTensor, fn):
    r"""Apply fn to each element in storage serially."""
    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "_map_storage_serial")
    cls = type(input)
    elements = input._storage
    if not elements:
        return cls([], **input._meta(include_dtype=True))
    return cls((fn(t) for t in elements), **input._meta())


def _map_storage_pair(input: NestedTensor, op, *args, **kwargs):
    r"""Apply *op* to every element, unpacking each 2-tuple result into two NestedTensors."""
    _check_execution_guard(_ExecutionGuardKind.STORAGE_MAP, "_map_storage_pair")
    cls = type(input)
    if _batch_size(input) == 0:
        try:
            first_probe, second_probe = op(input.values(), *args, **kwargs)
            first_dtype = first_probe.dtype if isinstance(first_probe, Tensor) else input.dtype
            second_dtype = second_probe.dtype if isinstance(second_probe, Tensor) else input.dtype
        except (TypeError, RuntimeError, ValueError):
            first_dtype = input.dtype
            second_dtype = input.dtype
        return (
            cls([], dtype=first_dtype, **input._meta(include_dtype=False)),
            cls([], dtype=second_dtype, **input._meta(include_dtype=False)),
        )
    firsts, seconds = [], []
    for t in input._storage:
        a, b = op(t, *args, **kwargs)
        firsts.append(a)
        seconds.append(b)
    return cls(firsts, **input._meta()), cls(seconds, **input._meta())
