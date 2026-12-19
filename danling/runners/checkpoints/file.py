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

import os
import shutil
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from uuid import uuid4
from warnings import warn

from .base import CheckpointManager


@dataclass
class CheckpointTask:
    payload: Mapping[str, Any]
    name: str
    history_name: str | None
    should_update_best: bool
    reliable: bool = False


class FileCheckpointManager(CheckpointManager):
    """Filesystem checkpoint manager with reliable history queue + latest-wins coalescing."""

    def __init__(self, runner: Any) -> None:
        super().__init__(runner)
        self._executor: ThreadPoolExecutor | None = None
        self._warned_unsupported_staging_mode = False

    def save_checkpoint(
        self,
        name: str = "latest",
        epochs: int | None = None,
        save_best: bool = True,
        last_step: bool = False,
        force: bool = False,
    ) -> None:
        epochs = self.runner.train_state.epoch if epochs is None else epochs
        if not self.runner.config.get("ckpt.enabled", True):
            return
        # Periodic history and the `best` alias have independent cadences: history fires
        # on `ckpt.interval`/`last_step`/`force`, while `best` fires whenever the
        # score improves. Persist when either is due so an improving non-cadence step
        # still publishes `best.pth` (and the `latest.pth` it is aliased from).
        should_persist = self.should_persist_checkpoint(epochs=epochs, last_step=last_step, force=force)
        should_update_best = bool(save_best and self.runner.is_best)
        if not should_persist and not should_update_best:
            return

        payload = self.build_checkpoint_payload(last_step=last_step)
        task = CheckpointTask(
            payload=payload,
            name=name,
            history_name=self.resolve_history_name(epochs, suffix=".pth") if should_persist else None,
            should_update_best=should_update_best,
            reliable=last_step or name != "latest",
        )
        self._submit_task(task)

    def save_model_checkpoint(self, name: str = "model") -> None:
        if not self.runner.config.get("ckpt.enabled", True):
            return

        payload = self.build_model_checkpoint_payload()
        self._submit_task(CheckpointTask(payload, name, history_name=None, should_update_best=False, reliable=True))

    def _submit_task(self, task: CheckpointTask) -> None:
        async_mode = self.checkpoint_async_mode()
        if async_mode == "async_with_pinned_mem" and not self._warned_unsupported_staging_mode:
            warn(
                "ckpt.async_mode='async_with_pinned_mem' is not supported by file backend; "
                "falling back to regular async save",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_unsupported_staging_mode = True
        if async_mode == "disabled":
            try:
                self._persist_checkpoint_payload(task)
            except Exception as exc:
                self._on_task_failed(task, exc)
                self.raise_checkpoint_error_if_requested()
            return
        self._enqueue_async_task(task)

    def _prepare_async_task(self, task: CheckpointTask, *, queued: bool) -> CheckpointTask:
        task.payload = self._snapshot_payload(task.payload)
        return task

    def load_model_state(
        self,
        *,
        model: Any,
        model_state_dict: Mapping[str, Any],
        options_cls: Any = None,
        strict: bool = True,
    ) -> None:
        del options_cls
        model.load_state_dict(model_state_dict, strict=strict)

    def load_optimizer_state(
        self,
        *,
        model: Any,
        optimizer: Any,
        optimizer_state_dict: Mapping[str, Any],
        options_cls: Any = None,
        strict: bool = True,
    ) -> None:
        del model, options_cls, strict
        optimizer.load_state_dict(optimizer_state_dict)

    def _persist_checkpoint_payload(self, task: CheckpointTask) -> None:
        checkpoint_dir = self.runner.workspace.checkpoint_dir
        latest_path = os.path.join(checkpoint_dir, f"{task.name}.pth")
        latest_tmp_path = os.path.join(checkpoint_dir, f"{task.name}.tmp-{self.runner.id}-{uuid4().hex}.pth")
        try:
            self.runner.save(task.payload, latest_tmp_path)
            if not os.path.exists(latest_tmp_path):
                raise RuntimeError(f"checkpoint temp file was not materialized for {latest_tmp_path!r}")
            os.replace(latest_tmp_path, latest_path)
        finally:
            with suppress(OSError):
                os.remove(latest_tmp_path)
        published_aliases = [os.path.basename(latest_path)]
        success_target = os.path.basename(latest_path)

        if task.history_name is not None:
            history_path = os.path.join(checkpoint_dir, task.history_name)
            if self._update_checkpoint_alias(latest_path, history_path):
                published_aliases.append(task.history_name)
                success_target = task.history_name
                for stale in self.record_retained_checkpoint(task.history_name):
                    self.enqueue_purge_path(os.path.join(checkpoint_dir, stale))

        if task.should_update_best:
            best_path = os.path.join(checkpoint_dir, "best.pth")
            if self._update_checkpoint_alias(latest_path, best_path):
                published_aliases.append("best.pth")
        self.record_checkpoint_success(target=success_target, aliases=tuple(published_aliases))

    def _is_async_task_reliable(self, task: CheckpointTask) -> bool:
        return task.reliable or task.history_name is not None or task.should_update_best

    def _start_async_task_locked(self, task: CheckpointTask) -> Future | None:
        if self._closing:
            return None
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"danling-ckpt-{self.runner.id[:8]}",
            )
        try:
            return self._executor.submit(self._persist_checkpoint_payload, task)
        except RuntimeError as exc:
            if "cannot schedule new futures after" not in str(exc):
                raise
            self._closing = True
            warn("checkpoint save skipped during shutdown", RuntimeWarning, stacklevel=2)
            return None

    def _on_task_failed(self, task: CheckpointTask, exc: BaseException) -> None:
        self.record_checkpoint_failure(exc, target=task.history_name or task.name)

    def close(self, timeout: float | None = None) -> bool:
        drained = False
        close_error: Exception | None = None
        try:
            drained = self.wait(timeout=timeout)
        except Exception as exc:
            close_error = exc
        if close_error is None and not drained:
            return False

        with self._lock:
            self._closing = True
            executor = self._executor
            self._executor = None
            self._retention_history.clear()

        if executor is not None:
            executor.shutdown(wait=drained, cancel_futures=not drained)

        self._close_purge_worker()
        if close_error is not None:
            raise close_error
        return drained

    def _update_checkpoint_alias(self, source_path: str, alias_path: str) -> bool:
        """Update one checkpoint alias using hardlink first, copy as fallback."""

        alias_name = os.path.basename(alias_path)
        if not os.path.exists(source_path):
            exc = FileNotFoundError(f"checkpoint source path does not exist: {source_path!r}")
            self.record_checkpoint_failure(exc, target=alias_path, alias=alias_name)
            return False

        alias_tmp_path = f"{alias_path}.tmp-{self.runner.id}-{uuid4().hex}"
        try:
            try:
                os.link(source_path, alias_tmp_path)
            except OSError:
                shutil.copy2(source_path, alias_tmp_path)
            os.replace(alias_tmp_path, alias_path)
        except OSError as exc:
            self.record_checkpoint_failure(exc, target=alias_path, alias=alias_name)
            return False
        finally:
            with suppress(OSError):
                os.remove(alias_tmp_path)
        return True
