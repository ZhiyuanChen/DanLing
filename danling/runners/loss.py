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

"""Additive objectives for training and evaluation."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeGuard

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Loss(NamedTuple):
    r"""An additive loss contribution and the weight used to reduce it.

    Use ``Loss(total)`` for a sum and ``Loss(total, weight)`` for a weighted
    mean. The runner adds numerators and weights separately before dividing.
    A zero weight can still carry a numerator. Set ``active=False`` to drop
    the contribution entirely, including its gradient.

    Examples:
        >>> x = torch.tensor([1., 3.])
        >>> Loss(x.sum()).value()
        tensor(4.)
        >>> Loss(x.sum(), x.numel()).value()
        tensor(2.)
    """

    numerator: Tensor
    denominator: Tensor | float | None = None
    active: bool | Tensor = True

    def value(self) -> Tensor:
        """Return the local loss, retaining the numerator if no local mean exists."""
        if not self.active:
            return self.numerator.detach().new_zeros(())
        if self.denominator is None or self.denominator == 0:
            return self.numerator
        return self.numerator / self.denominator


class LocalMean(Loss):
    """A scalar custom mean with no known observation count."""


@dataclass
class LossBatch:
    """A single step shares its reduction with the caller collecting metrics."""

    weight: float | None
    result: Loss | None = None
    target: Any = None
    mask: Tensor | None = None
    prediction: Any = None

    def observe(self, module, args, kwargs):
        """Read effective criterion operands after any user pre-hooks."""
        self.prediction = args[0] if args else kwargs.get("input")
        self.target = args[1] if len(args) > 1 else kwargs.get("target")


def is_classification_loss(criterion: Any) -> TypeGuard[nn.CrossEntropyLoss | nn.NLLLoss]:
    return isinstance(criterion, (nn.CrossEntropyLoss, nn.NLLLoss)) and type(criterion).forward in (
        nn.CrossEntropyLoss.forward,
        nn.NLLLoss.forward,
    )


def _class_weight(criterion, target, probabilities):
    if probabilities:
        count = math.prod(target.shape[:1] + target.shape[2:]) if target.ndim > 1 else 1
        return count, count > 0
    valid = target != criterion.ignore_index
    if criterion.weight is None or criterion.reduction == "sum":
        count = valid.sum()
        return count, count > 0
    # Avoid boolean indexing with a data-dependent result length in compiled graphs.
    weights = criterion.weight.gather(0, target.masked_fill(~valid, 0).long().reshape(-1))
    count = weights.masked_fill(~valid.reshape(-1), 0).sum(dtype=torch.float64)
    active = valid.any() if getattr(criterion, "label_smoothing", 0) else count > 0
    return count, active


def normalizer(criterion, target, pred=None):
    """Return the natural weight for an already aligned target, when known."""
    if not torch.is_tensor(target):
        return None
    if is_classification_loss(criterion):
        if pred is not None:
            return _classification(criterion, pred, target)[2]
        return _class_weight(criterion, target, target.is_floating_point())[0]
    if isinstance(criterion, nn.KLDivLoss) and criterion.reduction == "batchmean":
        from danling.tensors import NestedTensor
        from danling.tensors.ops import _batch_size

        for operand in (pred, target):
            if isinstance(operand, NestedTensor):
                return _batch_size(operand)
        return target.size(0) if target.ndim else 1
    if getattr(criterion, "reduction", None) != "mean":
        return None
    if isinstance(criterion, nn.MultiMarginLoss):
        return target.numel()
    if isinstance(criterion, (nn.MultiLabelMarginLoss, nn.MultiLabelSoftMarginLoss)):
        from danling.tensors import NestedTensor

        # The native loss averages classes first, then all observation axes.
        for operand in (pred, target):
            if isinstance(operand, NestedTensor):
                return math.prod(operand.values().shape[:-1])
        return math.prod(target.shape[:-1])
    if type(criterion) in (
        nn.MSELoss,
        nn.L1Loss,
        nn.SmoothL1Loss,
        nn.HuberLoss,
        nn.HingeEmbeddingLoss,
        nn.BCELoss,
        nn.BCEWithLogitsLoss,
        nn.KLDivLoss,
        nn.PoissonNLLLoss,
        nn.SoftMarginLoss,
    ):
        if torch.is_tensor(pred):
            # Count the broadcast result. A padded target can contain positions
            # that are absent from a nested prediction (and vice versa).
            return torch.broadcast_tensors(pred, target)[0].numel()
        return target.numel()
    return None


def _classification(criterion, pred, target):
    from danling.tensors.nn_functions import _classification_inputs

    probabilities = isinstance(criterion, nn.CrossEntropyLoss) and pred.ndim == target.ndim
    scores, labels, _ = _classification_inputs(pred, target, probabilities=probabilities)
    weight, active = _class_weight(criterion, labels, probabilities)
    return scores, labels, weight, active


def as_loss(value, criterion, pred, target) -> Loss:
    """Interpret a custom scalar in the same coordinates as the criterion."""
    if isinstance(value, Loss):
        return value
    # A representable local mean may have a sum outside the output dtype.
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    if is_classification_loss(criterion) and pred is not None and target is not None:
        _, _, count, active = _classification(criterion, pred, target)
        if criterion.reduction == "sum":
            return Loss(value, None, active)
        if getattr(criterion, "label_smoothing", 0) and bool(active) and not bool(count):
            raise ValueError("An undefined local mean cannot encode a smoothed loss. Return Loss(total, weight).")
        return Loss(value * (count.to(value) if torch.is_tensor(count) else count), count, active)
    if getattr(criterion, "reduction", None) == "sum":
        return Loss(value)
    count = normalizer(criterion, target, pred)
    if count is None:
        return LocalMean(value, 1.0)
    return Loss(value * count, count, count > 0)


def _hooked_loss(criterion, pred, target) -> Loss:
    """Run the module once. Preserve its reduction whenever the mean exists."""
    inputs = LossBatch(None, target=target, prediction=pred)
    smoothed = (
        is_classification_loss(criterion)
        and criterion.reduction == "mean"
        and getattr(criterion, "label_smoothing", 0)
        and criterion.weight is not None
    )
    module = copy.copy(criterion) if smoothed else criterion

    def observe(mod, args, kwargs):
        inputs.observe(mod, args, kwargs)
        # Only an undefined local mean needs an additive invocation. Do not
        # change the registered module or run a user's hooks twice.
        if smoothed and not bool(_classification(criterion, inputs.prediction, inputs.target)[2]):
            mod.reduction = "sum"

    with module.register_forward_pre_hook(observe, with_kwargs=True):
        value = module(pred, target)
    if smoothed and module.reduction == "sum":
        _, _, weight, active = _classification(criterion, inputs.prediction, inputs.target)
        return Loss(value, weight, active)
    return as_loss(value, criterion, inputs.prediction, inputs.target)


def criterion_loss(criterion, pred, target) -> Loss | Tensor:
    """Compute the objective and its weight from the same valid positions."""
    classification = is_classification_loss(criterion)
    if classification and criterion.reduction not in ("sum", "mean"):
        raise ValueError("Training requires a scalar loss. Use a mean, a sum or an explicit Loss.")
    if isinstance(criterion, nn.Module) and (
        criterion._forward_pre_hooks
        or (classification and (criterion._forward_hooks or criterion._backward_hooks or criterion._backward_pre_hooks))
    ):
        return _hooked_loss(criterion, pred, target)
    if not classification:
        return criterion(pred, target)

    scores, labels, weight, active = _classification(criterion, pred, target)
    classes = criterion.weight
    if criterion.reduction == "mean" and scores.dtype in (torch.float16, torch.bfloat16):
        # The unnormalized sum can overflow before the mean is taken.
        scores = scores.float()
        if classes is not None:
            classes = classes.float()
    if isinstance(criterion, nn.CrossEntropyLoss):
        numerator = F.cross_entropy(
            scores,
            labels,
            weight=classes,
            ignore_index=criterion.ignore_index,
            reduction="sum",
            label_smoothing=criterion.label_smoothing,
        )
    else:
        numerator = F.nll_loss(scores, labels, weight=classes, ignore_index=criterion.ignore_index, reduction="sum")
    return Loss(numerator, weight if criterion.reduction == "mean" else None, active)
