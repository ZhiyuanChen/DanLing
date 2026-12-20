# DanLing
# Copyright (C) 2022-Present  DanLing
#
# This file is part of DanLing.
#
# DanLing is free software: you can redistribute it and/or modify
# it under the terms of the following licenses:
# - The Unlicense
# - GNU Affero General Public License v3.0 or later
# - GNU General Public License v2.0 or later
# - BSD 4-Clause "Original" or "Old" License
# - MIT License
# - Apache License 2.0
#
# DanLing is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for more details.

from __future__ import annotations

import errno
import os
import queue
import shutil
import socket
import threading
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from threading import Condition, RLock
from typing import Any
from warnings import warn

from danling.utils import load

from ..config import RunnerConfig

_STORAGE_FAILURE_ERRNOS = {errno.EDQUOT, errno.EIO, errno.ENOSPC}


def storage_failure_name(exc: BaseException) -> str | None:
    if isinstance(exc, PermissionError):
        return "PermissionError"
    if isinstance(exc, OSError) and exc.errno in _STORAGE_FAILURE_ERRNOS:
        return errno.errorcode.get(exc.errno, f"errno={exc.errno}")
    return None


@dataclass
class CheckpointHealth:
    """Checkpoint persistence health accumulated by one manager."""

    error_count: int = 0
    first_error: BaseException | None = None
    last_error: BaseException | None = None
    last_failed_target: str | None = None
    last_successful_target: str | None = None
    last_failed_alias: str | None = None
    last_successful_aliases: tuple[str, ...] = ()

    def record_failure(self, exc: BaseException, target: str | None = None, alias: str | None = None) -> None:
        self.error_count += 1
        if self.first_error is None:
            self.first_error = exc
        self.last_error = exc
        self.last_failed_target = target
        self.last_failed_alias = alias

    def record_success(self, target: str | None = None, aliases: tuple[str, ...] = ()) -> None:
        self.last_successful_target = target
        self.last_successful_aliases = aliases


class CheckpointManager(ABC):
    """Backend-agnostic checkpoint management contract."""

    _VALID_ASYNC_MODES = frozenset({"disabled", "async", "async_with_pinned_mem"})
    _save_errors: tuple[type[BaseException], ...] = (Exception,)

    @property
    def is_collective(self) -> bool:
        """Whether ``save_checkpoint`` must be called by every rank (collective).

        File-style managers return ``False`` (only main process saves);
        distributed-checkpoint managers (e.g. DCP) return ``True`` (all ranks
        must enter together). Subclasses override to declare their semantics,
        and may compute the answer from runtime state if needed.
        """
        return False

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self._lock = RLock()
        self._queue_changed = Condition(self._lock)
        self._tasks: deque[Any] = deque()
        self._closing = False
        self.checkpoint_health = CheckpointHealth()
        self._keep_latest_k = int(self.runner.config.get("ckpt.keep_latest_k", 0) or 0)
        self._retention_history: deque[str] = deque()
        if self._keep_latest_k < 0:
            raise ValueError(f"keep_latest_k must be non-negative, got {self._keep_latest_k}")
        self._purge_queue: queue.Queue[str | None] | None = None
        self._purge_thread: threading.Thread | None = None
        if self._keep_latest_k > 0:
            self._purge_queue = queue.Queue()
            self._purge_thread = threading.Thread(
                target=self._purge_worker,
                daemon=True,
                name=f"danling-ckpt-purge-{self.__class__.__name__.lower()}-{self.runner.id[:8]}",
            )
            self._purge_thread.start()

    @abstractmethod
    def save_checkpoint(
        self,
        name: str = "latest",
        epochs: int | None = None,
        save_best: bool = True,
        last_step: bool = False,
        force: bool = False,
    ) -> None:
        """Persist one checkpoint update."""

    def save_model_checkpoint(self, name: str = "model") -> None:
        """Persist a model-only checkpoint for publishing/pretrained loading."""

        raise NotImplementedError(f"{self.__class__.__name__} does not support model-only checkpoint export")

    def checkpoint_async_mode(self) -> str:
        mode = self.runner.config.get("ckpt.async_mode", "async")

        if isinstance(mode, bool):
            return "async" if mode else "disabled"

        normalized = str(mode).strip().lower().replace("-", "_")
        if normalized in {"true", "on", "enable", "enabled"}:
            return "async"
        if normalized in {"false", "off", "disable"}:
            return "disabled"
        if normalized not in self._VALID_ASYNC_MODES:
            valid = ", ".join(sorted(self._VALID_ASYNC_MODES))
            raise ValueError(f"Unknown ckpt.async_mode: {mode!r}. Valid options are: {valid}")
        return normalized

    def _is_async_task_reliable(self, task: Any) -> bool:
        del task
        return False

    def _start_async_task_locked(self, task: Any) -> Future | None:
        del task
        raise NotImplementedError

    def _on_task_succeeded(self, task: Any) -> None:
        del task

    def _on_task_failed(self, task: Any, exc: BaseException) -> None:
        del task
        self.record_checkpoint_failure(exc)

    def _on_async_task_dropped(self, task: Any) -> None:
        del task

    @staticmethod
    def _snapshot_payload(payload: Any) -> Any:
        """Freeze mutable state while preserving its container types and shared objects."""
        import torch  # pylint: disable=C0415

        # Seed deepcopy with detached CPU tensors so it never clones a model
        # on the accelerator or tries to deepcopy a non-leaf tensor.
        memo = {}
        views = defaultdict(list)
        seen = set()
        pending = [payload]
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if torch.is_tensor(value):
                if (
                    type(value) is torch.Tensor
                    and value.layout == torch.strided
                    and value.numel()
                    and not (value.is_quantized or value.is_conj() or value.is_neg())
                ):
                    views[value.untyped_storage(), value.dtype].append(value)
                else:
                    memo[id(value)] = value.detach().to("cpu", copy=True)
            elif isinstance(value, Mapping):
                pending.extend(value.keys())
                pending.extend(value.values())
            elif isinstance(value, (list, tuple, deque, set, frozenset)):
                pending.extend(value)
            elif is_dataclass(value) and not isinstance(value, type):
                pending.extend(getattr(value, field.name) for field in fields(value))

        for group in views.values():
            if len(group) == 1:
                value = group[0]
                memo[id(value)] = value.detach().to("cpu", copy=True)
            else:
                CheckpointManager._snapshot_views(group, memo)
        return deepcopy(payload, memo)

    @staticmethod
    def _snapshot_views(views: list[Any], memo: dict[int, Any]) -> None:
        """Keep overlapping cursors linked without saving unused gaps in their backing buffer."""
        views.sort(key=lambda tensor: tensor.storage_offset())
        first = end = 0
        for index, tensor in enumerate(views):
            span = 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
            end = max(end, tensor.storage_offset() + span)
            if index + 1 < len(views) and views[index + 1].storage_offset() <= end:
                continue
            start = views[first].storage_offset()
            storage = tensor.detach().as_strided((end - start,), (1,), start).to("cpu", copy=True)
            for view in views[first : index + 1]:
                memo[id(view)] = storage.as_strided(view.shape, view.stride(), view.storage_offset() - start)
            first = index + 1

    def _prepare_async_task(self, task: Any, *, queued: bool) -> Any:
        raise NotImplementedError

    def _enqueue_async_task(self, task: Any) -> None:
        # The head stays in the queue until its aliases have been published.
        # Keep at most one waiting snapshot, so a host holds two copies of the
        # state at most. Only a latest-only save may supersede another.
        def can_replace_last() -> bool:
            return (
                len(self._tasks) > 1
                and not self._is_async_task_reliable(task)
                and not self._is_async_task_reliable(self._tasks[-1])
            )

        with self._queue_changed:
            self._queue_changed.wait_for(lambda: self._closing or len(self._tasks) < 2 or can_replace_last())
            if self._closing:
                return
            start = not self._tasks
            task = self._prepare_async_task(task, queued=not start)
            dropped = self._tasks.pop() if can_replace_last() else None
            self._tasks.append(task)
        if dropped is not None:
            self._on_async_task_dropped(dropped)
        if start:
            self._start_async_task(task)

    def _start_async_task(self, task: Any) -> None:
        diagnostics = getattr(self.runner, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.event("checkpoint.enqueue", target=getattr(task, "checkpoint_id", None))
        try:
            with self._lock:
                future = self._start_async_task_locked(task)
        except self._save_errors as exc:
            self._on_task_failed(task, exc)
            self._finish_async_task()
            self.raise_checkpoint_error_if_requested()
            return
        if future is None:
            self._finish_async_task()
            return

        def _on_done(completed: Future) -> None:
            try:
                completed.result()
                self._on_task_succeeded(task)
            except self._save_errors as exc:
                self._on_task_failed(task, exc)
            finally:
                self._finish_async_task()

        future.add_done_callback(_on_done)

    def _finish_async_task(self) -> None:
        with self._queue_changed:
            self._tasks.popleft()
            next_task = self._tasks[0] if self._tasks else None
            self._queue_changed.notify_all()
        if next_task is not None:
            self._start_async_task(next_task)

    def record_checkpoint_failure(
        self, exc: BaseException, *, target: str | None = None, alias: str | None = None
    ) -> None:
        """Record a checkpoint persistence failure for health reporting.

        Backend runners that delegate storage to another engine should use this
        public manager boundary instead of reaching into protected internals.
        """
        with self._lock:
            self.checkpoint_health.record_failure(exc, target=target, alias=alias)
        self._emit_checkpoint_failure(exc, target=target, alias=alias)

    def record_checkpoint_success(
        self,
        *,
        target: str | None = None,
        aliases: tuple[str, ...] = (),
        emit: bool = True,
    ) -> None:
        """Record a successfully published checkpoint target and aliases."""
        with self._lock:
            self.checkpoint_health.record_success(target=target, aliases=aliases)
        if not emit:
            return
        self._emit_checkpoint_success(target=target, aliases=aliases)

    def _checkpoint_event_fields(
        self,
        *,
        target: str | None = None,
        aliases: tuple[str, ...] = (),
        alias: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        train_state = getattr(self.runner, "train_state", None)
        fields: dict[str, Any] = {
            "step": getattr(train_state, "global_step", None),
            "epoch": getattr(train_state, "epoch", None),
            "target": target,
            "aliases": ",".join(aliases) if aliases else None,
            "alias": alias,
            "error": error,
        }
        return {key: value for key, value in fields.items() if value is not None}

    @staticmethod
    def _format_event(prefix: str, fields: Mapping[str, Any]) -> str:
        return f"{prefix}: " + " ".join(f"{key}={value}" for key, value in fields.items())

    def _rank_context(self) -> str:
        rank = getattr(self.runner, "rank", 0)
        world_size = getattr(self.runner, "world_size", 1)
        return f"rank={rank}/{world_size} host={socket.gethostname()}"

    def _emit_info(self, message: str) -> None:
        distributed = bool(getattr(self.runner, "distributed", False))
        is_main_process = bool(getattr(self.runner, "is_main_process", True))
        if distributed and not is_main_process:
            return
        logger = getattr(self.runner, "logger", None)
        if logger is not None:
            logger.info(message)
            return
        print(message)

    def _emit_warning(self, message: str) -> None:
        logger = getattr(self.runner, "logger", None)
        if logger is not None:
            logger.warning(message)
        warn(f"{message} {self._rank_context()}", RuntimeWarning, stacklevel=3)

    def _emit_checkpoint_success(self, *, target: str | None = None, aliases: tuple[str, ...] = ()) -> None:
        diagnostics = getattr(self.runner, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.event("checkpoint.published", target=target, aliases=aliases)
        fields = self._checkpoint_event_fields(target=target, aliases=aliases)
        self._emit_info(self._format_event("checkpoint saved", fields))

    def _emit_checkpoint_failure(
        self,
        exc: BaseException,
        *,
        target: str | None = None,
        alias: str | None = None,
    ) -> None:
        diagnostics = getattr(self.runner, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.event("checkpoint.failed", target=target, error=str(exc))
        storage_failure = storage_failure_name(exc)
        if storage_failure is None:
            error = f"{type(exc).__name__}: {exc}"
            prefix = "checkpoint failed"
        else:
            error = f"{storage_failure}: {exc}"
            prefix = "storage failure"
        fields = self._checkpoint_event_fields(target=target, alias=alias, error=error)
        self._emit_warning(self._format_event(prefix, fields))

    def raise_checkpoint_error_if_requested(self) -> None:  # noqa: B027
        """Compatibility hook; checkpoint failures are reported through health and logs."""

    def _record_retention_entry(
        self,
        history: deque[str],
        entry: str,
        *,
        protected_entries: Sequence[str | None] = (),
    ) -> list[str]:
        if self._keep_latest_k <= 0:
            return []

        protected = {value for value in protected_entries if value}
        to_delete: list[str] = []
        with self._lock:
            with suppress(ValueError):
                history.remove(entry)
            history.append(entry)
            attempts = len(history)
            while len(history) > self._keep_latest_k and attempts > 0:
                candidate = history.popleft()
                if candidate in protected:
                    history.append(candidate)
                else:
                    to_delete.append(candidate)
                attempts -= 1
        return to_delete

    def record_retained_checkpoint(
        self,
        target: str,
        *,
        protected_entries: Sequence[str | None] = (),
    ) -> list[str]:
        """Record a retained physical checkpoint target and return stale targets."""

        return self._record_retention_entry(self._retention_history, target, protected_entries=protected_entries)

    def enqueue_purge_path(self, path: str) -> None:
        """Queue or immediately run deletion of an obsolete checkpoint path."""
        purge_queue = self._purge_queue
        if purge_queue is not None:
            purge_queue.put(path)
            return
        self.purge_path(path)

    def purge_path(self, path: str) -> None:
        """Delete a checkpoint file or directory if it exists."""
        if os.path.isfile(path):
            with suppress(OSError):
                os.remove(path)
            return
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)

    def _purge_worker(self) -> None:
        purge_queue = self._purge_queue
        if purge_queue is None:
            return
        for path in iter(purge_queue.get, None):
            self.purge_path(path)

    def _close_purge_worker(self) -> None:
        purge_thread = self._purge_thread
        purge_queue = self._purge_queue
        self._purge_thread = None
        self._purge_queue = None
        if purge_thread is not None and purge_queue is not None:
            purge_queue.put(None)
            purge_thread.join()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until pending checkpoint work is drained."""
        with self._queue_changed:
            if not self._queue_changed.wait_for(lambda: not self._tasks, timeout):
                return False
        self.raise_checkpoint_error_if_requested()
        return True

    def maybe_wait_for_staging(self, timeout: float | None = None) -> bool:
        """Wait for async staging completion when supported by backend."""

        del timeout
        return True

    def close(self, timeout: float | None = None) -> bool:
        """Finalize checkpoint I/O before runner shutdown."""

        return self.wait(timeout=timeout)

    def load_model_state(
        self,
        *,
        model: Any,
        model_state_dict: Mapping[str, Any],
        options_cls: Any = None,
        strict: bool = True,
    ) -> None:
        """Load model state for the active checkpoint backend."""
        raise NotImplementedError

    def load_optimizer_state(
        self,
        *,
        model: Any,
        optimizer: Any,
        optimizer_state_dict: Mapping[str, Any],
        options_cls: Any = None,
        strict: bool = True,
    ) -> None:
        """Load optimizer state for the active checkpoint backend."""
        raise NotImplementedError

    def load_checkpoint(self, checkpoint: bytes | str | os.PathLike) -> dict[str, Any]:
        """Load a checkpoint payload from backend storage."""

        checkpoint_path = self.resolve_checkpoint_path(checkpoint)
        checkpoint_state = load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint_state, Mapping):
            raise ValueError(
                "invalid checkpoint payload: expected a mapping, "
                f"got {type(checkpoint_state).__name__}: {checkpoint_state!r}"
            )
        return dict(checkpoint_state)

    def load_model_checkpoint(self, checkpoint: bytes | str | os.PathLike) -> dict[str, Any]:
        """Load a model-only checkpoint payload from backend storage."""

        return self.load_checkpoint(checkpoint)

    @classmethod
    def resolve_checkpoint_path(cls, checkpoint: bytes | str | os.PathLike) -> str:
        """Resolve checkpoint input path for this backend."""

        del cls
        return os.fsdecode(checkpoint)

    @classmethod
    def is_checkpoint_path(cls, checkpoint: bytes | str | os.PathLike) -> bool:
        """Return whether path points to a backend checkpoint payload."""

        return os.path.isfile(cls.resolve_checkpoint_path(checkpoint))

    @classmethod
    def read_config(cls, checkpoint: bytes | str | os.PathLike) -> RunnerConfig:
        """Read runner config from checkpoint payload path."""

        ckpt = load(cls.resolve_checkpoint_path(checkpoint), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, Mapping):
            raise ValueError(
                "cannot read runner config: checkpoint payload must be a mapping, "
                f"got {type(ckpt).__name__}: {ckpt!r}"
            )
        if "runner" not in ckpt:
            raise ValueError(
                "cannot read runner config: checkpoint is missing key 'runner'; "
                "use from_pretrained(...) for model-only checkpoints"
            )
        return RunnerConfig(ckpt["runner"])

    def export_model_optimizer_state(
        self,
        *,
        model: Any,
        optimizer: Any,
        options_cls: Any = None,
        strict: bool = True,
    ) -> tuple[Any, Any]:
        """Export model/optimizer state for checkpoint payload composition."""

        del options_cls, strict
        model_state = model.state_dict()
        optimizer_state = optimizer.state_dict() if optimizer is not None else {}
        return model_state, optimizer_state

    def should_persist_checkpoint(self, *, epochs: int, last_step: bool = False, force: bool = False) -> bool:
        if not self.runner.config.get("ckpt.enabled", True):
            return False

        if force or last_step:
            return True

        # Mid-epoch validation may publish best independently of history.
        if not self.runner.is_step_mode and getattr(self.runner, "_checkpoint_from_evaluation", False):
            return False
        return self._history_index(epochs) is not None

    def _history_index(self, epochs: int) -> int | None:
        interval = self.runner.checkpoint_interval
        progress = self.runner.train_state.global_step if self.runner.is_step_mode else epochs + 1
        return progress if interval > 0 and progress > 0 and progress % interval == 0 else None

    @staticmethod
    def model_only_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
        keys = ("model", "model_parts", "module", "parallel", "fsdp")
        result = {key: payload[key] for key in keys if key in payload}
        if payload.get("ema") is not None:
            # AveragedModel saves its counter alongside the wrapped module.
            result["model"] = {
                key.removeprefix("module."): value for key, value in payload["ema"].items() if key.startswith("module.")
            }
        return result or dict(payload)

    @staticmethod
    def _resolve_export_dtype(dtype_name: str):
        import torch  # pylint: disable=C0415

        normalized = str(dtype_name).strip().lower().replace("-", "_")
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float64": torch.float64,
            "fp64": torch.float64,
            "double": torch.float64,
        }
        if normalized not in mapping:
            valid = ", ".join(sorted(mapping))
            raise ValueError(f"Unknown ckpt.export_dtype: {dtype_name!r}. Valid options are: {valid}")
        return mapping[normalized]

    def _cast_payload_tensors_dtype(self, payload: Any, dtype: Any) -> Any:
        import torch  # pylint: disable=C0415

        if torch.is_tensor(payload):
            if not payload.is_floating_point():
                return payload
            try:
                return payload.to(dtype=dtype)
            except Exception:  # pragma: no cover - dtype cast support depends on tensor/storage implementations.
                return payload

        if isinstance(payload, Mapping):
            return {key: self._cast_payload_tensors_dtype(value, dtype) for key, value in payload.items()}

        if isinstance(payload, tuple):
            return tuple(self._cast_payload_tensors_dtype(value, dtype) for value in payload)
        if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
            return [self._cast_payload_tensors_dtype(value, dtype) for value in payload]
        return payload

    def build_checkpoint_payload(self, *, last_step: bool = False) -> Mapping[str, Any]:
        del last_step
        payload = self.runner.state_dict()
        if not isinstance(payload, Mapping):
            raise ValueError(f"runner.state_dict() must return a mapping, got {type(payload).__name__}")
        return payload

    def build_model_checkpoint_payload(self) -> Mapping[str, Any]:
        payload = self.runner.state_dict()
        if not isinstance(payload, Mapping):
            raise ValueError(f"runner.state_dict() must return a mapping, got {type(payload).__name__}")

        model_only_payload = self.model_only_payload(payload)

        export_dtype_name = self.runner.config.get("ckpt.export_dtype")
        if export_dtype_name is None:
            return model_only_payload

        dtype = self._resolve_export_dtype(str(export_dtype_name))
        return self._cast_payload_tensors_dtype(model_only_payload, dtype)

    def resolve_history_name(self, epochs: int, *, suffix: str = "") -> str | None:
        """Return periodic history checkpoint name for the active train mode."""

        is_step_mode = self.runner.is_step_mode
        if getattr(self.runner, "_checkpoint_from_shutdown", False):
            return None
        if not is_step_mode and (
            getattr(self.runner, "_checkpoint_from_evaluation", False)
            or getattr(self.runner.train_state, "epoch_in_progress", False)
        ):
            return None
        history_index = self._history_index(epochs)
        if history_index is None:
            return None

        if is_step_mode:
            return f"ckpt-s{history_index:012d}{suffix}"
        return f"ckpt-e{history_index:06d}{suffix}"
