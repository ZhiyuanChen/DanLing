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

# pylint: disable=redefined-builtin
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import torch
from torch import Tensor

from danling.tensors import NestedTensor
from danling.tensors.ops import _aligned_values, _get_batch_dim, _translate_non_batch_dim

from .functional.utils import infer_task

Preprocess = Callable[[Tensor | NestedTensor | Sequence, Tensor | NestedTensor | Sequence], tuple[Tensor, Tensor]]


def base_preprocess(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    ignore_index: int | None = None,
    ignore_nan: bool = False,
) -> tuple[Tensor, Tensor]:
    """
    Basic preprocessing function for metric inputs and targets.

    This function handles common preprocessing tasks for metric computation:
    1. Converting inputs/targets to tensors or nested tensors
    2. Handling nested tensors by concatenating them
    3. Removing ignored indices (e.g., padding)
    4. Removing NaN values
    5. Properly reshaping tensors for metric functions

    Args:
        input: Model predictions or outputs
            - Can be Tensor, NestedTensor, or a sequence that can be converted to tensor
        target: Ground truth labels/values
            - Can be Tensor, NestedTensor, or a sequence that can be converted to tensor
        ignore_index: Value in target to ignore (e.g., -100 for padding in classification tasks)
        ignore_nan: Whether to remove NaN values (useful for regression tasks)

    Returns:
        tuple: (processed_input, processed_target) as tensors ready for metric computation

    Examples:
        >>> # Basic usage with tensors
        >>> input = torch.tensor([0.1, 0.8, 0.6, 0.2])
        >>> target = torch.tensor([0, 1, 1, 0])
        >>> proc_input, proc_target = base_preprocess(input, target)
        >>> proc_input.shape, proc_target.shape
        (torch.Size([4]), torch.Size([4]))

        >>> # Ignoring a specific value
        >>> input = torch.tensor([0.1, 0.8, 0.6, 0.2])
        >>> target = torch.tensor([0, -100, 1, 0])
        >>> proc_input, proc_target = base_preprocess(input, target, ignore_index=-100)
        >>> proc_input.shape, proc_target.shape
        (torch.Size([3]), torch.Size([3]))

        >>> # Working with lists
        >>> input = [0.1, 0.8, 0.6, 0.2]
        >>> target = [0, 1, 1, 0]
        >>> proc_input, proc_target = base_preprocess(input, target)
        >>> proc_input.shape, proc_target.shape
        (torch.Size([4]), torch.Size([4]))
    """
    input = _coerce_to_tensor_like(input)
    target = _coerce_to_tensor_like(target)

    input, target = _align_nested_tensors(input, target)

    if ignore_index is not None:
        input, target = _apply_mask(input, target, target != ignore_index)
    if ignore_nan:
        input, target = _apply_mask(input, target, ~torch.isnan(target))

    if input.numel() == target.numel():
        # Keep the leading sample axis, including a batch containing one sample.
        if input.ndim > 1:
            input = input.reshape(input.shape[0], *(size for size in input.shape[1:] if size != 1))
        if target.ndim > 1:
            target = target.reshape(target.shape[0], *(size for size in target.shape[1:] if size != 1))
    return input, target


def _coerce_to_tensor_like(value: Tensor | NestedTensor | Sequence) -> Tensor | NestedTensor:
    if isinstance(value, (Tensor, NestedTensor)):
        return value
    if isinstance(value, Sequence):
        try:
            return torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError):
            return NestedTensor(value)
    raise TypeError(f"Unsupported input type: {type(value)}")


def _dense_observations(reference: NestedTensor, tensor: Tensor) -> Tensor:
    """Read valid rows from a padded tensor, retaining any extra score axis."""
    batch = _get_batch_dim(reference)
    if tensor.ndim < reference.ndim or tensor.size(batch) != reference.size(batch):
        raise ValueError("Expected a padded tensor with matching batch size")
    if any(size < extent for size, extent in zip(tensor.shape, reference.shape)):
        raise ValueError("Padded tensor does not cover the nested observations")
    indices = reference._packed_dense_index(device=tensor.device, match_static=True)
    return tensor.movedim(batch, 0)[indices]


def _align_nested_tensors(
    input: Tensor | NestedTensor,
    target: Tensor | NestedTensor,
    class_dim: int | None = None,
) -> tuple[Tensor, Tensor]:
    if (
        isinstance(target, NestedTensor)
        and target.ndim == input.ndim + 1
        and target.size(-1) == 1
        and _get_batch_dim(target) != target.ndim - 1
    ):
        target = target.squeeze(-1)
    if isinstance(input, NestedTensor):
        reference = input
        if input.ndim == target.ndim + 1:
            # A callable may consume a vector of scores for each scalar label.
            if class_dim is None:
                class_dim = 1 - _get_batch_dim(input) if input.ndim == 2 else input.ndim - 1
                if _translate_non_batch_dim(input, class_dim) in input.ragged_dims:
                    _class_axis(input, target, input.size(class_dim), class_dim)
            reference = input.select(class_dim, 0)
            scores = _output_values(input, input._logical_static_order(input.values()), class_dim)
        else:
            scores = input._logical_static_order(input.values())
        if isinstance(target, NestedTensor):
            return scores, reference._logical_static_order(_aligned_values(reference, target))
        return scores, _dense_observations(reference, target)
    if isinstance(target, NestedTensor):
        return _dense_observations(target, input), target._logical_static_order(target.values())
    return input, target


def _apply_mask(input: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    if mask.dtype is not torch.bool:
        mask = mask.to(dtype=torch.bool)
    return input[mask], target[mask]


def _output_observations(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    num_outputs: int,
) -> tuple[Tensor, Tensor]:
    if num_outputs == 1:
        return base_preprocess(input, target)
    input = _coerce_to_tensor_like(input)
    target = _coerce_to_tensor_like(target)
    scores, labels = _align_nested_tensors(input, target)
    reference = input if isinstance(input, NestedTensor) else target
    if (
        isinstance(reference, NestedTensor)
        and input.ndim == target.ndim
        and _get_batch_dim(reference) != reference.ndim - 1
        and reference.size(-1) == num_outputs
    ):
        # Packed order can interleave columns from different observations.
        dim = _translate_non_batch_dim(reference, -1)
        if dim in reference.ragged_dims:
            if not bool((reference._physical_shape[:, dim] == num_outputs).all()):
                raise ValueError("Expected a uniform output dimension")
            return _output_values(reference, scores, -1), _output_values(reference, labels, -1)
    return scores, labels


def preprocess_regression(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    num_outputs: int = 1,
    ignore_nan: bool = True,
) -> tuple[Tensor, Tensor]:
    input, target = _output_observations(input, target, num_outputs)
    if not target.is_floating_point():
        raise TypeError(f"Regression targets must be floating point tensors, but got {target.dtype}.")
    dtype = torch.promote_types(torch.float32, torch.promote_types(input.dtype, target.dtype))
    input, target = input.to(dtype), target.to(dtype)

    if num_outputs <= 0:
        raise ValueError(f"num_outputs must be positive, but got {num_outputs!r}")

    if num_outputs == 1:
        if ignore_nan:
            input, target = _apply_mask(input, target, ~torch.isnan(target))
        return input.flatten(), target.flatten()

    if target.numel() % num_outputs != 0 or input.numel() % num_outputs != 0:
        raise ValueError(
            "Regression inputs cannot be reshaped to the requested num_outputs. "
            f"Got input.numel()={input.numel()}, target.numel()={target.numel()}, num_outputs={num_outputs}."
        )

    input = input.reshape(-1, num_outputs)
    target = target.reshape(-1, num_outputs)
    if ignore_nan:
        row_mask = ~torch.isnan(target).any(dim=-1)
        input, target = input[row_mask], target[row_mask]
    return input, target


def preprocess_classification(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    task: str | None = None,
    num_labels: int | None = None,
    num_classes: int | None = None,
    ignore_index: int | None = -100,
) -> tuple[Tensor, Tensor]:
    if task is None:
        task = infer_task(num_classes, num_labels)
    if task == "binary":
        return preprocess_binary(input, target, ignore_index=ignore_index)
    if task == "multiclass":
        return preprocess_multiclass(input, target, num_classes=num_classes, ignore_index=ignore_index)  # type: ignore
    if task == "multilabel":
        return preprocess_multilabel(input, target, num_labels=num_labels, ignore_index=ignore_index)  # type: ignore
    raise ValueError(f"Invalid task: {task}")


def _label_observations(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    ignore_index: int | None = -100,
) -> tuple[Tensor, Tensor]:
    input, target = base_preprocess(input, target, ignore_index=None, ignore_nan=False)
    input, target = input.flatten(), target.flatten()
    if ignore_index is not None:
        mask = target != ignore_index
        input, target = input[mask], target[mask]
    return input, target


def _has_logits(scores: Tensor, task: str, from_logits: bool | None) -> bool:
    if task == "multiclass" and scores.ndim == 1 and not scores.is_floating_point():
        if from_logits is not None:
            raise ValueError("from_logits requires class scores, got class indices")
        return False
    if from_logits:
        return True
    outside = scores.numel() > 0 and bool((scores > 1).any() | (scores < 0).any())
    if outside and from_logits is False:
        raise ValueError("Expected probabilities in [0, 1] when from_logits=False")
    return outside


def _probabilities(scores: Tensor, task: str, from_logits: bool | None) -> Tensor:
    if not _has_logits(scores, task, from_logits):
        return scores
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    if task == "multiclass":
        return scores.softmax(dim=-1)
    return scores.sigmoid()


def preprocess_binary(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    ignore_index: int | None = -100,
    from_logits: bool | None = None,
) -> tuple[Tensor, Tensor]:
    input, target = _label_observations(input, target, ignore_index)
    return _probabilities(input, "binary", from_logits), target


def _class_axis(input: Tensor, target: Tensor, num_classes: int, class_dim: int | None) -> int:
    """Identify the class axis in the original logical coordinates."""

    def matches(axis: int) -> bool:
        if input.shape[axis] != num_classes:
            return False
        if isinstance(input, NestedTensor):
            batch = _get_batch_dim(input)
            if axis == batch:
                return False
            dim = _translate_non_batch_dim(input, axis)
            if dim in input.ragged_dims and not bool((input._physical_shape[:, dim] == num_classes).all()):
                return False
            if isinstance(target, NestedTensor):
                sizes = input._max_physical_dims()
                return sizes[:dim] + sizes[dim + 1 :] == target._max_physical_dims()
        return input.shape[:axis] + input.shape[axis + 1 :] == target.shape

    if class_dim is not None:
        if not -input.ndim <= class_dim < input.ndim:
            raise IndexError(f"class_dim {class_dim} out of range for {input.ndim} dimensions")
        axis = class_dim % input.ndim
        if matches(axis):
            return axis
    else:
        candidates = [axis for axis in range(input.ndim) if matches(axis)]
        if len(candidates) == 1 or (candidates and candidates[-1] == input.ndim - 1):
            return candidates[-1]
    raise ValueError("Expected a non-batch class_dim of size num_classes with matching target axes")


def _output_values(input: NestedTensor, scores: Tensor, axis: int) -> Tensor:
    """Keep outputs last, including a uniform axis packed with observation positions."""
    dim = _translate_non_batch_dim(input, axis)
    if dim not in input.ragged_dims:
        return scores.movedim(1 + sorted(input._static_dims).index(dim), -1)

    num_classes = input.size(axis)
    trailing = input.ragged_dims[input.ragged_dims.index(dim) + 1 :]
    if trailing:
        # Transpose each [classes, positions] block using its sample's actual stride.
        batch, local = input._packed_batch_local_indices()
        stride = input._physical_shape[:, list(trailing)].prod(1).to(scores.device)[batch]
        offset = local % (num_classes * stride)
        rows = input._packed_flat_index() - offset + (offset % num_classes) * stride + offset // num_classes
        scores = scores[rows]
    return scores.unflatten(0, (-1, num_classes)).movedim(1, -1)


def _class_indices(labels: Tensor, num_classes: int) -> Tensor:
    indices = labels.long()
    if bool(((indices < 0) | (indices >= num_classes) | (labels != indices)).any()):
        raise ValueError(f"Class indices must be integers in [0, {num_classes})")
    return indices


def _multiclass_observations(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    num_classes: int,
    ignore_index: int | None = -100,
    class_dim: int | None = None,
) -> tuple[Tensor, Tensor]:
    input = _coerce_to_tensor_like(input)
    target = _coerce_to_tensor_like(target)
    # Compare ignore_index and num_classes in a wide integer type. For example,
    # uint8 comparisons can wrap the default ignore_index to class 156.
    if not target.is_floating_point():
        target = target.long()
    if class_dim is None and not input.is_floating_point() and input.ndim == target.ndim:
        if isinstance(input, NestedTensor) and isinstance(target, NestedTensor):
            same_shape = input._max_physical_dims() == target._max_physical_dims()
        else:
            same_shape = input.shape == target.shape
        if same_shape:
            indices, labels = _label_observations(input, target, ignore_index)
            return _class_indices(indices, num_classes), _class_indices(labels, num_classes)
    if input.ndim == target.ndim and target.ndim and target.size(-1) == 1:
        target = target.squeeze(-1)
    axis = _class_axis(input, target, num_classes, class_dim)
    if not isinstance(input, NestedTensor):
        input = input.movedim(axis, -1)
    input, target = _align_nested_tensors(input, target, class_dim=axis)
    input, target = input.reshape(-1, num_classes), target.flatten()
    if ignore_index is not None:
        mask = target != ignore_index
        input, target = input[mask], target[mask]
    return input, _class_indices(target, num_classes)


def preprocess_multiclass(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    num_classes: int,
    ignore_index: int | None = -100,
    class_dim: int | None = None,
    from_logits: bool | None = None,
) -> tuple[Tensor, Tensor]:
    """Flatten class indices or scores. Specify class_dim for ambiguous non-last class axes."""
    input, target = _multiclass_observations(input, target, num_classes, ignore_index, class_dim)
    return _probabilities(input, "multiclass", from_logits), target


def _multilabel_observations(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    num_labels: int,
    ignore_index: int | None = -100,
) -> tuple[Tensor, Tensor]:
    input, target = _output_observations(input, target, num_labels)
    input, target = input.reshape(-1, num_labels), target.reshape(-1, num_labels)
    if ignore_index is not None:
        # Preserve per-label ignore markers for partially valid samples, but
        # drop rows that are entirely ignored to avoid storing pure padding.
        valid = target != ignore_index
        input = input.masked_fill(~valid & ~((input >= 0) & (input <= 1)), 0)
        row_mask = valid.any(dim=-1)
        input, target = input[row_mask], target[row_mask]
    return input, target


def preprocess_multilabel(
    input: Tensor | NestedTensor | Sequence,
    target: Tensor | NestedTensor | Sequence,
    num_labels: int,
    ignore_index: int | None = -100,
    from_logits: bool | None = None,
) -> tuple[Tensor, Tensor]:
    input, target = _multilabel_observations(input, target, num_labels, ignore_index)
    return _probabilities(input, "multilabel", from_logits), target


_CLASSIFICATION: dict[str, tuple[Callable, Callable]] = {
    "binary": (preprocess_binary, _label_observations),
    "multiclass": (preprocess_multiclass, _multiclass_observations),
    "multilabel": (preprocess_multilabel, _multilabel_observations),
}


def _metric_preprocess(preprocess: Preprocess, requirements: dict | None) -> Preprocess:
    if preprocess is not base_preprocess or not requirements or requirements["task"] not in _CLASSIFICATION:
        return preprocess
    task = requirements["task"]
    options = {"ignore_index": requirements["ignore_index"]}
    if task == "multiclass":
        options["num_classes"] = requirements["num_classes"]
    elif task == "multilabel":
        options["num_labels"] = requirements["num_labels"]
    return partial(_CLASSIFICATION[task][0], **options)


def _metric_observations(preprocess: Preprocess) -> tuple[Preprocess, str | None, bool | None]:
    """Separate observation alignment from normalization for built-in classifiers."""
    func = preprocess.func if isinstance(preprocess, partial) else preprocess
    options = dict(preprocess.keywords) if isinstance(preprocess, partial) else {}
    from_logits = options.pop("from_logits", None)
    for task, (normalize, observations) in _CLASSIFICATION.items():
        if func is normalize:
            return partial(observations, **options), task, from_logits
    return preprocess, None, None
