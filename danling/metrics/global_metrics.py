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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from typing import Any

import torch
from torch import Tensor
from torch import distributed as dist
from typing_extensions import Self

from danling.tensors import NestedTensor
from danling.utils import get_world_size

from .functional.utils import MetricFunc
from .preprocess import (
    Preprocess,
    _has_logits,
    _metric_observations,
    _metric_preprocess,
    _probabilities,
    base_preprocess,
)
from .state import MetricState
from .utils import RoundDict, infer_device, iter_metric_funcs, merge_metric_entries

# Ranks run the same PyTorch build, so they index dtypes in the same order.
_DTYPES = tuple(dict.fromkeys(value for value in vars(torch).values() if isinstance(value, torch.dtype)))


class MetricRequirementError(RuntimeError):
    """Raised when a descriptor cannot be computed due to missing artifacts."""


@dataclass
class _ArtifactState:
    preds: list[Tensor] = field(default_factory=list)
    targets: list[Tensor] = field(default_factory=list)
    pending_preds: list[Tensor] = field(default_factory=list)
    pending_targets: list[Tensor] = field(default_factory=list)
    confmat: Tensor | None = None
    last_confmat: Tensor | None = None
    logits_confmat: Tensor | None = None
    last_logits_confmat: Tensor | None = None
    has_logits: bool = False
    last_has_logits: bool = False
    last_preds: Tensor = field(default_factory=lambda: torch.empty(0))
    last_targets: Tensor = field(default_factory=lambda: torch.empty(0))
    preds_template: Tensor | None = None
    targets_template: Tensor | None = None


@dataclass
class _SyncState:
    pred_chunks: list[Tensor] | None = None
    target_chunks: list[Tensor] | None = None
    preds: Tensor | None = None
    scores: Tensor | None = None
    targets: Tensor | None = None
    confmat: Tensor | None = None
    count: int | None = None
    synced: bool = False
    world_size: int | None = None


class GlobalMetrics:
    """
    Data container for metrics descriptors.

    The container aggregates required artifacts (preds/targets, confusion
    matrix, running stats) only once, synchronises them across processes,
    and lets descriptors compute metric values without duplicating work.
    """

    _local_n: int = 0
    _local_count: int = 0

    def __init__(
        self,
        *metric_funcs,
        preprocess: Preprocess = base_preprocess,
        distributed: bool = True,
        device: torch.device | str | None = None,
        **meters,
    ) -> None:
        positional: list[tuple[str, MetricFunc]] = []
        for metric in iter_metric_funcs(metric_funcs):
            metric = self._coerce_metric(metric)
            positional.append((metric.name, metric))

        named: dict[str, MetricFunc] = {}
        for name, metric in meters.items():
            named[name] = self._coerce_metric(metric)

        metric_map = merge_metric_entries(positional, named)
        self.metrics = metric_map
        self.requirements = MetricState.collect_requirements(tuple(self.metrics.values()), require_nonempty=True)
        self.preprocess = _metric_preprocess(preprocess, self.requirements)
        self._observations, self._task, self._from_logits = _metric_observations(self.preprocess)
        # Multiclass confusion matrices only use argmax, independent of score scale.
        self._threshold_auto = self._from_logits is None and self._task in ("binary", "multilabel")
        self.distributed = distributed
        self.device = torch.device(device) if device is not None else None

        self._artifacts = _ArtifactState()
        self._sync = _SyncState()
        self._local_n = 0
        self._local_count = 0

        self._artifact_version = 0
        self._cache: dict[str, tuple[int, Tensor | float]] = {}

    # Construction
    @staticmethod
    def _coerce_metric(value: MetricFunc) -> MetricFunc:
        if not isinstance(value, MetricFunc):
            raise ValueError(f"Expected metric functions to be MetricFunc instances, got {type(value)}")
        return value

    # Lifecycle
    def update(self, input: Tensor | NestedTensor | Sequence, target: Tensor | NestedTensor | Sequence) -> None:
        artifacts = self._artifacts
        input, target = self._observations(input, target)
        if isinstance(input, NestedTensor):
            input = input.values()
        if isinstance(target, NestedTensor):
            target = target.values()

        if input.ndim == 0:
            input = input.reshape(1)
        if target.ndim == 0:
            target = target.reshape(1)
        MetricState.validate_scores(input, target, self.requirements)
        if self.requirements["preds_targets"]:
            for tensor, template in ((input, artifacts.preds_template), (target, artifacts.targets_template)):
                if template is not None and tensor.shape[1:] != template.shape[1:]:
                    raise ValueError("Expected consistent observation shapes across updates")
        has_logits = self._task is not None and _has_logits(input, self._task, self._from_logits)
        if self.requirements["confmat"]:
            # Use the original class order even if softmax rounds distinct scores to a tie.
            scores = input
            if self._task in ("binary", "multilabel") and has_logits:
                scores = _probabilities(input, self._task, True)
            batch_confmat = MetricState.compute_confmat(scores, target, self.requirements)
            if batch_confmat is None:
                raise MetricRequirementError("Confusion matrix requested but required tensors are not available.")
            if self._threshold_auto and self._task is not None:
                # A later batch or remote rank may disambiguate earlier scores.
                # Two small matrices keep confusion-only metrics constant-space.
                logits_confmat = (
                    batch_confmat
                    if has_logits
                    else MetricState.compute_confmat(_probabilities(input, self._task, True), target, self.requirements)
                )
                assert logits_confmat is not None
                artifacts.last_logits_confmat = logits_confmat
                if artifacts.logits_confmat is not None:
                    logits_confmat = artifacts.logits_confmat + logits_confmat
                artifacts.logits_confmat = logits_confmat
            artifacts.last_confmat = batch_confmat
            if self._threshold_auto and (artifacts.has_logits or has_logits):
                artifacts.confmat = artifacts.logits_confmat
            else:
                artifacts.confmat = batch_confmat if artifacts.confmat is None else artifacts.confmat + batch_confmat

        artifacts.last_has_logits = has_logits
        artifacts.has_logits |= has_logits
        artifacts.last_preds = self._detach_to_device(input)
        artifacts.last_targets = self._detach_to_device(target)
        self._local_n = self._infer_batch_count(target)
        self._local_count += self._local_n

        if self.requirements["preds_targets"]:
            stored_input = artifacts.last_preds
            stored_target = artifacts.last_targets
            artifacts.preds.append(stored_input)
            artifacts.targets.append(stored_target)
            artifacts.pending_preds.append(stored_input)
            artifacts.pending_targets.append(stored_target)
            artifacts.preds_template = self._empty_artifact(stored_input)
            artifacts.targets_template = self._empty_artifact(stored_target)

        self._artifact_version += 1
        self._cache.clear()
        self._mark_sync_stale()

    def sync(self) -> None:
        artifacts = self._artifacts
        sync = self._sync
        world_size = get_world_size() if self.distributed else 1
        needs_sync = not sync.synced or sync.world_size != world_size
        has_logits = artifacts.has_logits
        if self.distributed and world_size > 1:
            dirty = torch.tensor([int(needs_sync), int(has_logits)], device=self._sync_device())
            dist.all_reduce(dirty, op=dist.ReduceOp.MAX)
            needs_sync, has_logits = map(bool, dirty.tolist())
        if not needs_sync:
            return

        synced_pred_chunks = sync.pred_chunks
        synced_target_chunks = sync.target_chunks
        synced_preds = sync.preds if sync.preds is not None else self._local_preds()
        synced_targets = sync.targets if sync.targets is not None else self._local_targets()
        synced_confmat = artifacts.logits_confmat if self._threshold_auto and has_logits else artifacts.confmat

        if self.distributed:
            if world_size > 1:
                if self.requirements["preds_targets"]:
                    full_resync = torch.tensor(
                        int(self._requires_full_artifact_resync(world_size)), device=self._sync_device()
                    )
                    dist.all_reduce(full_resync, op=dist.ReduceOp.MAX)
                    if bool(full_resync.item()):
                        local_pred_tensor = self._local_artifact(artifacts.preds, artifacts.preds_template)
                        local_target_tensor = self._local_artifact(artifacts.targets, artifacts.targets_template)
                        synced_pred_chunks = self._gather_tensor_chunks(local_pred_tensor, world_size)
                        synced_target_chunks = self._gather_tensor_chunks(local_target_tensor, world_size)
                    else:
                        delta_pred_tensor = self._local_artifact(artifacts.pending_preds, artifacts.preds_template)
                        delta_target_tensor = self._local_artifact(
                            artifacts.pending_targets, artifacts.targets_template
                        )
                        delta_pred_chunks = self._gather_tensor_chunks(delta_pred_tensor, world_size)
                        delta_target_chunks = self._gather_tensor_chunks(delta_target_tensor, world_size)
                        synced_pred_chunks = self._append_tensor_chunks(sync.pred_chunks, delta_pred_chunks)
                        synced_target_chunks = self._append_tensor_chunks(sync.target_chunks, delta_target_chunks)
                    synced_preds = self._concat_tensor_chunks(synced_pred_chunks)
                    synced_targets = self._concat_tensor_chunks(synced_target_chunks)

                if self.requirements["confmat"]:
                    local_confmat = synced_confmat if synced_confmat is not None else self._empty_confmat()
                    synced_confmat, synced_count = self._all_reduce_confmat_count(local_confmat, self._local_count)
                    if synced_count == 0:
                        synced_confmat = None
                else:
                    synced_count = None
            else:
                if self.requirements["preds_targets"]:
                    synced_pred_chunks = [self._local_preds()]
                    synced_target_chunks = [self._local_targets()]
                    synced_preds = synced_pred_chunks[0]
                    synced_targets = synced_target_chunks[0]
                synced_count = self._local_count
        else:
            if self.requirements["preds_targets"]:
                synced_pred_chunks = [self._local_preds()]
                synced_target_chunks = [self._local_targets()]
                synced_preds = synced_pred_chunks[0]
                synced_targets = synced_target_chunks[0]
            synced_count = self._local_count
        sync.pred_chunks = synced_pred_chunks if self.requirements["preds_targets"] else None
        sync.target_chunks = synced_target_chunks if self.requirements["preds_targets"] else None
        sync.scores = synced_preds if self.requirements["preds_targets"] else None
        if self._task and has_logits:
            synced_preds = _probabilities(synced_preds, self._task, True)
        sync.preds = synced_preds if self.requirements["preds_targets"] else None
        sync.targets = synced_targets if self.requirements["preds_targets"] else None
        sync.confmat = synced_confmat if self.requirements["confmat"] else None
        if world_size == 1:
            sync.count = self._local_count
        elif sync.targets is not None:
            sync.count = self._infer_batch_count(sync.targets)
        elif synced_count is not None:
            sync.count = synced_count
        else:
            sync.count = None
        artifacts.pending_preds.clear()
        artifacts.pending_targets.clear()
        self._cache.clear()
        sync.synced = True
        sync.world_size = world_size

    def reset(self) -> Self:
        self._artifacts = _ArtifactState()
        self._clear_sync_state()
        self._local_n = 0
        self._local_count = 0
        self._artifact_version = 0
        self._cache.clear()
        return self

    def state_dict(self) -> dict[str, Any]:
        """Save local observations only. A fresh sync rebuilds the distributed view."""
        artifacts = {
            key: list(value) if isinstance(value, list) else value
            for key, value in vars(self._artifacts).items()
            if key not in ("pending_preds", "pending_targets")
        }
        return {"artifacts": artifacts, "n": self._local_n, "count": self._local_count}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume aggregation with the collector's configured metric functions."""
        self.reset()
        artifacts = {}
        for key, value in state["artifacts"].items():
            if isinstance(value, list):
                value = [tensor.to(self.device) for tensor in value]
            elif isinstance(value, Tensor):
                value = value.to(self.device)
            artifacts[key] = value
        self._artifacts = _ArtifactState(**artifacts)
        self._local_n = state["n"]
        self._local_count = state["count"]

    # Public reductions
    def value(self) -> RoundDict:
        state = self._last_state()
        return RoundDict(
            {name: self._run_metric(name, func, state, cache=False) for name, func in self.metrics.items()}
        )

    def batch(self) -> RoundDict:
        world_size = self._current_world_size()
        if world_size == 1:
            return self.value()

        if not self.requirements["preds_targets"] and not self.requirements["confmat"]:
            return self._approximate_batch_values()

        state, _ = self._batch_state(world_size)
        return RoundDict(
            {name: self._run_metric(name, func, state, cache=False) for name, func in self.metrics.items()}
        )

    def average(self) -> RoundDict:
        self.sync()
        state = self._average_state()
        return RoundDict({name: self._run_metric(name, func, state, cache=True) for name, func in self.metrics.items()})

    # Public aliases
    @property
    def val(self) -> RoundDict:
        return self.value()

    @property
    def bat(self) -> RoundDict:
        return self.batch()

    @property
    def avg(self) -> RoundDict:
        return self.average()

    # Public artifact accessors
    @property
    def preds(self) -> Tensor:
        if self._should_expose_synced_state() and self._sync.preds is not None:
            return self._sync.preds
        preds = self._local_preds()
        if self._task and self._artifacts.has_logits:
            return _probabilities(preds, self._task, True)
        return preds

    @property
    def targets(self) -> Tensor:
        if self._should_expose_synced_state() and self._sync.targets is not None:
            return self._sync.targets
        return self._local_targets()

    @property
    def confmat(self) -> Tensor | None:
        if self._should_expose_synced_state() and self._sync.confmat is not None:
            return self._sync.confmat
        return self._artifacts.confmat

    # Public state accessors
    @property
    def n(self) -> int:
        return self._local_n

    @property
    def count(self) -> int:
        return self._local_count

    # Formatting helpers
    def __repr__(self) -> str:  # pragma: no cover - repr convenience
        keys = tuple(self.metrics.keys())
        return f"{self.__class__.__name__}{keys}"

    def __format__(self, format_spec: str) -> str:
        val = self.value()
        state = self._local_average_state()
        avg = RoundDict({name: self._run_metric(name, func, state, cache=False) for name, func in self.metrics.items()})
        return "\t".join(
            f"{key}: {val[key].__format__(format_spec)} ({avg[key].__format__(format_spec)})" for key in val
        )

    # State builders
    def _last_state(self) -> MetricState:
        artifacts = self._artifacts
        preds = artifacts.last_preds
        if self._task and artifacts.last_has_logits:
            preds = _probabilities(preds, self._task, True)
        return MetricState(preds, artifacts.last_targets, artifacts.last_confmat, scores=artifacts.last_preds)

    def _local_average_state(self) -> MetricState:
        scores = self._local_preds()
        preds = scores
        if self._task and self._artifacts.has_logits:
            preds = _probabilities(scores, self._task, True)
        return MetricState(preds, self._local_targets(), self._artifacts.confmat, scores=scores)

    def _average_state(self) -> MetricState:
        preds = self._sync.preds if self._sync.preds is not None else self._local_preds()
        targets = self._sync.targets if self._sync.targets is not None else self._local_targets()
        confmat = self._sync.confmat if self._sync.confmat is not None else self._artifacts.confmat
        return MetricState(preds, targets, confmat, scores=self._sync.scores)

    def _batch_state(self, world_size: int) -> tuple[MetricState, int]:
        artifacts = self._artifacts
        synced_preds = artifacts.last_preds
        synced_targets = artifacts.last_targets
        synced_confmat = artifacts.last_confmat
        synced_count: int | None = None

        if self.requirements["preds_targets"]:
            local_pred_tensor = self._current_batch_artifact(artifacts.last_preds, artifacts.preds_template)
            local_target_tensor = self._current_batch_artifact(artifacts.last_targets, artifacts.targets_template)
            synced_preds = self._gather_tensor(local_pred_tensor, world_size)
            synced_targets = self._gather_tensor(local_target_tensor, world_size)
            synced_count = self._infer_batch_count(synced_targets)

        scores = synced_preds
        if self._task and (self.requirements["preds_targets"] or self._threshold_auto):
            has_logits = torch.tensor(int(artifacts.last_has_logits), device=self._sync_device())
            dist.all_reduce(has_logits, op=dist.ReduceOp.MAX)
            if has_logits.item():
                synced_preds = _probabilities(synced_preds, self._task, True)
                if self._threshold_auto:
                    synced_confmat = artifacts.last_logits_confmat

        if self.requirements["confmat"]:
            local_confmat = synced_confmat if synced_confmat is not None else self._empty_confmat()
            synced_confmat, confmat_count = self._all_reduce_confmat_count(local_confmat, self._local_n)
            if confmat_count == 0:
                synced_confmat = None
            if synced_count is None:
                synced_count = confmat_count

        if synced_count is None:
            synced_count = self._all_reduce_count(self._local_n)

        return MetricState(synced_preds, synced_targets, synced_confmat, scores=scores), synced_count

    def _run_metric(self, name: str, func: MetricFunc, state: MetricState, cache: bool) -> Tensor | float:
        if cache:
            cached = self._cache.get(name)
            if cached and cached[0] == self._artifact_version:
                return cached[1]

        value = func(state)

        if cache:
            self._cache[name] = (self._artifact_version, value)
        return value

    # Local artifact helpers
    def _local_preds(self) -> Tensor:
        preds = self._artifacts.preds
        if preds:
            if len(preds) == 1:
                return preds[0]
            return torch.cat(preds, dim=0)
        return torch.empty(0, device=self.device or "cpu")

    def _local_targets(self) -> Tensor:
        targets = self._artifacts.targets
        if targets:
            if len(targets) == 1:
                return targets[0]
            return torch.cat(targets, dim=0)
        return torch.empty(0, device=self.device or "cpu")

    def _detach_to_device(self, tensor: Tensor) -> Tensor:
        return tensor.detach().to(device=self.device or tensor.device, copy=True)

    def _local_artifact(self, tensors: list[Tensor], template: Tensor | None) -> Tensor | None:
        if not tensors:
            return template
        if len(tensors) == 1:
            return tensors[0]
        return torch.cat(tensors, dim=0)

    def _approximate_batch_values(self) -> RoundDict:
        local_values = self.value()
        device = self._sync_device()
        local_count = float(self._local_n)
        names: list[str] = []
        shapes: list[torch.Size] = []
        tensor_flags: list[bool] = []
        total_numel = 1

        for name, value in local_values.items():
            tensor_value = torch.as_tensor(value, dtype=torch.float64, device=device)
            names.append(name)
            shapes.append(tensor_value.shape)
            tensor_flags.append(isinstance(value, Tensor))
            total_numel += tensor_value.numel()

        reduced = torch.zeros(total_numel, dtype=torch.float64, device=device)
        reduced[0] = local_count

        offset = 1
        for name in names:
            tensor_value = torch.as_tensor(local_values[name], dtype=torch.float64, device=device).reshape(-1)
            numel = tensor_value.numel()
            if local_count > 0:
                reduced[offset : offset + numel] = tensor_value * local_count
            offset += numel

        dist.all_reduce(reduced)

        total_count = int(round(reduced[0].item()))

        batch_values = RoundDict()
        offset = 1
        for name, shape, is_tensor in zip(names, shapes, tensor_flags):
            numel = int(torch.Size(shape).numel())
            values = reduced[offset : offset + numel]
            offset += numel
            if total_count == 0:
                reduced_value = torch.full(shape, float("nan"), dtype=torch.float64, device=device)
            else:
                reduced_value = (values / total_count).reshape(shape)
            batch_values[name] = reduced_value if is_tensor else reduced_value.item()

        return batch_values

    # Distributed synchronization helpers
    def _gather_tensor(self, tensor: Tensor | None, world_size: int) -> Tensor:
        gathered_chunks = self._gather_tensor_chunks(tensor, world_size)
        return self._concat_tensor_chunks(gathered_chunks)

    def _gather_tensor_chunks(self, tensor: Tensor | None, world_size: int) -> list[Tensor]:
        device = self._sync_device()
        # Collectives transfer bytes. All ranks must agree on the element type
        # and observation shape before exchanging even non-empty tensors.
        # Integer headers avoid pickling this metadata on every sync.
        header = [-1, 0] if tensor is None else [_DTYPES.index(tensor.dtype), tensor.ndim]
        headers = self._all_gather_ints(header, world_size)
        present = [rank for rank, (code, _) in enumerate(headers) if code >= 0]
        if not present:
            return [torch.empty(0, device=device) for _ in range(world_size)]
        ndim = max(ndim for _, ndim in headers)
        local_shape = [0] * ndim if tensor is None else [*tensor.shape, *[0] * (ndim - tensor.ndim)]
        shapes = self._all_gather_ints(local_shape, world_size)
        shape = shapes[present[0]]
        if any(headers[rank][1] != ndim or shapes[rank][1:] != shape[1:] for rank in present):
            raise ValueError("Expected consistent observation shapes across ranks")
        dtype = reduce(torch.promote_types, (_DTYPES[headers[rank][0]] for rank in present))
        sizes = [shapes[rank][0] if rank in present else 0 for rank in range(world_size)]
        max_size = max(sizes)

        padded_tensor = torch.zeros((max_size, *shape[1:]), dtype=dtype, device=device)
        if tensor is not None and tensor.shape[0] > 0:
            padded_tensor[: tensor.shape[0]] = tensor
        gathered_tensors = [torch.empty_like(padded_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_tensors, padded_tensor)
        return [chunk[:size] for chunk, size in zip(gathered_tensors, sizes)]

    def _all_gather_ints(self, values: list[int], world_size: int) -> list[list[int]]:
        local = torch.tensor(values, dtype=torch.int64, device=self._sync_device())
        gathered = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local)
        return torch.stack(gathered).tolist()

    def _all_reduce_confmat_count(self, tensor: Tensor, count: int) -> tuple[Tensor, int]:
        tensor = self._tensor_on_sync_device(tensor)
        reduced = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
        reduced[:-1] = tensor.reshape(-1)
        reduced[-1] = count
        dist.all_reduce(reduced)
        return reduced[:-1].reshape_as(tensor), int(round(float(reduced[-1].item())))

    def _all_reduce_count(self, count: int) -> int:
        device = self._sync_device()
        reduced = torch.tensor([float(count)], dtype=torch.float64, device=device)
        dist.all_reduce(reduced)
        return int(round(reduced.item()))

    def _empty_artifact(self, tensor: Tensor) -> Tensor:
        return torch.empty((0, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)

    def _current_batch_artifact(self, tensor: Tensor, template: Tensor | None) -> Tensor | None:
        if tensor.numel() > 0 or tensor.ndim > 1:
            return tensor
        if template is not None:
            return template
        return None

    def _concat_tensor_chunks(self, chunks: list[Tensor] | None) -> Tensor:
        if not chunks:
            return torch.empty(0, device=self._sync_device())
        if len(chunks) == 1:
            return chunks[0]
        return torch.cat(chunks, dim=0)

    def _append_tensor_chunks(self, base: list[Tensor] | None, delta: list[Tensor]) -> list[Tensor]:
        if base is None:
            return delta
        return [torch.cat((current, update), dim=0) for current, update in zip(base, delta)]

    def _tensor_on_sync_device(self, tensor: Tensor, *, device: torch.device | None = None) -> Tensor:
        sync_device = self._sync_device() if device is None else device
        if tensor.device == sync_device:
            return tensor
        return tensor.to(sync_device)

    def _mark_sync_stale(self) -> None:
        self._sync.count = None
        self._sync.synced = False

    def _clear_sync_state(self) -> None:
        self._sync = _SyncState()

    # Generic helpers
    def _empty_confmat(self) -> Tensor:
        task = self.requirements["task"]
        device = self._sync_device()

        if task == "binary":
            return torch.zeros((2, 2), dtype=torch.long, device=device)

        if task == "multiclass":
            num_classes = self.requirements["num_classes"]
            return torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)

        if task == "multilabel":
            num_labels = self.requirements["num_labels"]
            return torch.zeros((num_labels, 2, 2), dtype=torch.long, device=device)

        raise MetricRequirementError(f"Unsupported confusion matrix task: {task!r}")

    def _sync_device(self) -> torch.device:
        if not (dist.is_available() and dist.is_initialized()) and self.device is not None:
            return self.device
        return infer_device()

    def _current_world_size(self) -> int:
        if not self.distributed:
            return 1
        return get_world_size()

    def _should_expose_synced_state(self) -> bool:
        return self._sync.synced and self._sync.world_size == self._current_world_size()

    def _requires_full_artifact_resync(self, world_size: int) -> bool:
        return (
            self._sync.world_size != world_size
            or self._sync.pred_chunks is None
            or self._sync.target_chunks is None
            or not self._chunks_match_template(self._sync.pred_chunks, self._artifacts.preds_template)
            or not self._chunks_match_template(self._sync.target_chunks, self._artifacts.targets_template)
        )

    @staticmethod
    def _infer_batch_count(target: Tensor) -> int:
        if target.ndim == 0:
            return 1
        return int(target.shape[0])

    @staticmethod
    def _chunks_match_template(chunks: list[Tensor], template: Tensor | None) -> bool:
        if template is None:
            return True
        return all(chunk.dtype == template.dtype and chunk.shape[1:] == template.shape[1:] for chunk in chunks)
