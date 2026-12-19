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
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from torch import distributed as dist

from .torch_distributed import TorchDistributedCheckpointManager, TorchDistributedCheckpointTask, dcp


@dataclass(frozen=True)
class FTDataLoaderCheckpointTask:
    state: Mapping[str, Any]
    checkpoint_name: str
    checkpoint_id: str
    no_dist: bool
    track_for_retention: bool
    process_group: Any | None = None


class FTDataLoaderCheckpointer:
    """DCP persistence helper for each replica's loader, RNG, and manager state."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def checkpoint_id(self, checkpoint_name: str) -> str:
        return os.path.join(self.root_dir(), checkpoint_name)

    def root_dir(self, checkpoint_dir: str | None = None) -> str:
        prefix = str(self.runner.config.get("ckpt.dataloader_checkpoint.prefix", "dataloader-replica"))
        return os.path.join(checkpoint_dir or self.runner.workspace.checkpoint_dir, f"{prefix}-{self.replica_id()}")

    def replica_id(self) -> str:
        configured = self.runner.config.get("ckpt.dataloader_checkpoint.replica_id")
        if configured is not None:
            return str(configured)

        env_replica_id = os.getenv("FT_REPLICA_ID")
        if env_replica_id:
            return env_replica_id

        fault_tolerance = getattr(self.runner, "fault_tolerance", None)
        if fault_tolerance is not None and hasattr(fault_tolerance, "replica_id"):
            return str(fault_tolerance.replica_id)
        return str(getattr(self.runner, "rank", 0))

    def build_task(
        self,
        *,
        checkpoint_name: str,
        track_for_retention: bool,
    ) -> FTDataLoaderCheckpointTask | None:
        state_dict = getattr(self.runner, "_export_checkpoint_local_state", None)
        if callable(state_dict):
            state = state_dict()
        else:
            dataloaders = self.state_dict()
            state = {"dataloaders": dataloaders} if dataloaders else {}
        if not state:
            return None
        return FTDataLoaderCheckpointTask(
            state=state,
            checkpoint_name=checkpoint_name,
            checkpoint_id=self.checkpoint_id(checkpoint_name),
            no_dist=not (dist.is_available() and dist.is_initialized()),
            track_for_retention=track_for_retention,
        )

    def state_dict(self) -> Mapping[str, Any]:
        dataloaders = getattr(self.runner, "dataloaders", None)
        state_dict_fn = getattr(dataloaders, "state_dict", None)
        if not callable(state_dict_fn):
            return {}
        state = state_dict_fn()
        if state is None:
            return {}
        if not isinstance(state, Mapping):
            raise ValueError(f"dataloaders.state_dict() must return a mapping, got {type(state).__name__}")
        return state

    def save(self, task: FTDataLoaderCheckpointTask) -> None:
        os.makedirs(self.root_dir(), exist_ok=True)
        save_kwargs: dict[str, Any] = {
            "checkpoint_id": task.checkpoint_id,
            "no_dist": task.no_dist,
        }
        if not task.no_dist and task.process_group is not None:
            save_kwargs["process_group"] = task.process_group
        dcp.save(TorchDistributedCheckpointManager.rank_local_state(task.state), **save_kwargs)

    def load(self, *, checkpoint_id: str | None = None) -> Mapping[str, Any] | None:
        if checkpoint_id is None:
            return None

        # Generation names can coincide across workspaces. Read the replica
        # snapshot beside the resolved checkpoint, including on external resumes.
        checkpoint_dir, checkpoint_name = os.path.split(os.path.normpath(os.fsdecode(checkpoint_id)))
        ft_checkpoint_id = os.path.join(self.root_dir(checkpoint_dir), checkpoint_name)
        if not os.path.exists(os.path.join(ft_checkpoint_id, ".metadata")):
            return None

        metadata = dcp.FileSystemReader(ft_checkpoint_id).read_metadata()
        is_local_state = any(
            key.startswith("rank_local.")
            or key.startswith("dataloaders.")
            or key == "dataloaders"
            or key.startswith("state.rng.")
            or key.startswith("fault_tolerance.")
            for key in metadata.state_dict_metadata
        )
        task = self.build_task(checkpoint_name=checkpoint_name, track_for_retention=False)
        if task is None:
            return None
        if is_local_state:
            state = TorchDistributedCheckpointManager.load_rank_local_state(task.state, ft_checkpoint_id)
        else:
            state = dict(self.state_dict())
            dcp.load(state, checkpoint_id=ft_checkpoint_id, no_dist=task.no_dist)
            state = {"dataloaders": state}

        load_state_dict_fn = getattr(self.runner, "load_dataloaders", None)
        if not callable(load_state_dict_fn):
            dataloaders = getattr(self.runner, "dataloaders", None)
            load_state_dict_fn = getattr(dataloaders, "load_state_dict", None)
        if callable(load_state_dict_fn):
            load_state_dict_fn(state.get("dataloaders", {}))
        return state


class TorchFTCheckpointManager(TorchDistributedCheckpointManager):
    """Torch DCP checkpoint manager with per-replica dataloader checkpoints for TorchFT."""

    def __init__(self, runner: Any) -> None:
        super().__init__(runner)
        self._dataloader_checkpointer = FTDataLoaderCheckpointer(self.runner)
        self._dataloader_checkpoint_retention_history: deque[str] = deque()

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
        should_persist = self.should_persist_checkpoint(epochs=epochs, last_step=last_step, force=force)
        should_update_best = bool(save_best and self.runner.is_best)
        if not should_persist and not should_update_best:
            return

        async_mode = self.checkpoint_async_mode()
        pointers = self._build_checkpoint_pointers(name=name, epochs=epochs, update_best=should_update_best)
        if pointers is None:
            return
        dataloader_task = self._dataloader_checkpointer.build_task(
            checkpoint_name=pointers.target_name,
            track_for_retention=pointers.track_for_retention,
        )
        if dataloader_task is not None and async_mode != "disabled":
            snapshot = self._snapshot_payload(dataloader_task.state)
            group = None if dataloader_task.no_dist else self._ensure_async_process_group()
            if not dataloader_task.no_dist and group is None:
                exc = RuntimeError(
                    "async dataloader checkpoints require a dedicated async checkpoint process group; "
                    "set ckpt.dedicated_async_process_group=True or use ckpt.async_mode='disabled'"
                )
                self.record_checkpoint_failure(exc, target=pointers.target_name)
                if self._should_save_full_checkpoint():
                    self.purge_unpublished_target(pointers.checkpoint_id, pointers.target_name)
                self.raise_checkpoint_error_if_requested()
                return
            dataloader_task = replace(dataloader_task, state=snapshot, process_group=group)

        if not self._should_save_full_checkpoint():
            if dataloader_task is not None:
                self._save_replica_only(dataloader_task)
            return

        task = TorchDistributedCheckpointTask(
            state=self.build_checkpoint_payload(last_step=last_step),
            pointers=pointers,
            no_dist=not (dist.is_available() and dist.is_initialized()),
            async_mode=async_mode,
            reliable=last_step,
            dataloader=dataloader_task,
        )
        self._submit_task(task)

    def load_checkpoint(self, checkpoint: bytes | str | os.PathLike) -> dict[str, Any]:
        checkpoint_id = self._resolve_checkpoint_id(checkpoint)
        state = super().load_checkpoint(checkpoint_id)
        local_state = self._dataloader_checkpointer.load(checkpoint_id=checkpoint_id)
        if local_state is not None:
            for key in ("dataloaders", "train_progress", "fault_tolerance"):
                if key in local_state:
                    state[key] = local_state[key]
            if "state" in local_state and "rng" in local_state["state"]:
                state["state"] = {**state.get("state", {}), "rng": local_state["state"]["rng"]}
        return state

    def _should_save_full_checkpoint(self) -> bool:
        fault_tolerance = getattr(self.runner, "fault_tolerance", None)
        if fault_tolerance is None or not getattr(fault_tolerance, "enabled", False):
            return True
        return fault_tolerance.participating_rank() == 0

    def _save_replica_only(self, task: FTDataLoaderCheckpointTask) -> None:
        try:
            self._dataloader_checkpointer.save(task)
        except self._save_errors as exc:
            self.record_checkpoint_failure(exc, target=task.checkpoint_name)
            self.purge_path(task.checkpoint_id)
        else:
            self._record_dataloader_checkpoint_success(task)
        self.raise_checkpoint_error_if_requested()

    def _publish_task(self, task: TorchDistributedCheckpointTask) -> None:
        if task.dataloader is not None:
            self._dataloader_checkpointer.save(task.dataloader)
        super()._publish_task(task)
        if task.dataloader is not None:
            self._record_dataloader_checkpoint_success(task.dataloader)

    def _on_task_failed(self, task: TorchDistributedCheckpointTask, exc: BaseException) -> None:
        super()._on_task_failed(task, exc)
        if task.dataloader is None:
            return
        if self.is_target_published(task.pointers.target_name):
            self._record_dataloader_checkpoint_success(task.dataloader)
        else:
            self.purge_path(task.dataloader.checkpoint_id)

    def _clear_drained_state(self) -> None:
        super()._clear_drained_state()
        with self._lock:
            self._dataloader_checkpoint_retention_history.clear()

    def _record_dataloader_checkpoint_success(self, task: FTDataLoaderCheckpointTask) -> None:
        if task.track_for_retention:
            to_delete = self._record_retention_entry(
                self._dataloader_checkpoint_retention_history,
                task.checkpoint_name,
                protected_entries=(self.read_pointer("latest"), self.read_pointer("best"), task.checkpoint_name),
            )
            for stale_target in to_delete:
                # A forced latest save can leave all k historical pointers live.
                if self.is_target_published(stale_target):
                    self._dataloader_checkpoint_retention_history.append(stale_target)
                else:
                    self.enqueue_purge_path(self._dataloader_checkpointer.checkpoint_id(stale_target))
