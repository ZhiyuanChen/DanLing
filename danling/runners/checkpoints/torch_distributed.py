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
import pickle
import re
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from io import BytesIO
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from warnings import warn

import torch
from lazy_imports import try_import
from torch import distributed as dist
from torch.optim import Optimizer

from ..config import RunnerConfig
from .base import CheckpointManager

if TYPE_CHECKING:
    from .torch_ft import FTDataLoaderCheckpointTask

with try_import() as dcp_runtime:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    from torch.distributed.checkpoint.state_dict import get_state_dict as dcp_get_state_dict
    from torch.distributed.checkpoint.state_dict import set_model_state_dict as dcp_set_model_state_dict
    from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict as dcp_set_optimizer_state_dict

AsyncCheckpointerType: Any
DefaultStager: Any
StagingOptions: Any

try:
    from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType as _AsyncCheckpointerType
except ImportError:
    AsyncCheckpointerType = None
else:
    AsyncCheckpointerType = _AsyncCheckpointerType

try:
    from torch.distributed.checkpoint.staging import DefaultStager as _DefaultStager
    from torch.distributed.checkpoint.staging import StagingOptions as _StagingOptions
except ImportError:
    DefaultStager = None
    StagingOptions = None
else:
    DefaultStager = _DefaultStager
    StagingOptions = _StagingOptions

DCP_PINNED_MEMORY_STAGING_AVAILABLE = (
    AsyncCheckpointerType is not None and DefaultStager is not None and StagingOptions is not None
)


@dataclass(frozen=True)
class _PendingPointers:
    checkpoint_id: str
    target_name: str
    aliases: tuple[str, ...]
    track_for_retention: bool = False
    history_alias: str | None = None


@dataclass(frozen=True)
class TorchDistributedCheckpointTask:
    state: Mapping[str, Any]
    pointers: _PendingPointers
    no_dist: bool
    async_mode: str
    reliable: bool
    write_runner_config: bool = True
    dataloader: FTDataLoaderCheckpointTask | None = None

    @property
    def checkpoint_id(self) -> str:
        return self.pointers.checkpoint_id


@dataclass(eq=False)
class _PointerUpdateError(RuntimeError):
    alias: str
    target_name: str
    published_aliases: tuple[str, ...]
    cause: Exception

    def __str__(self) -> str:
        return f"failed to update pointer {self.alias!r} for {self.target_name!r}: {self.cause}"


class CheckpointPointerStore:
    def __init__(self, checkpoint_dir: str, runner_id: str) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.runner_id = runner_id

    def path(self, pointer: str) -> str:
        return os.path.join(self.checkpoint_dir, f"{pointer}.pointer")

    def write(self, pointer: str, target_name: str) -> None:
        pointer_path = self.path(pointer)
        tmp_path = f"{pointer_path}.tmp-{self.runner_id}-{uuid4().hex}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                handle.write(target_name)
                handle.write("\n")
            os.replace(tmp_path, pointer_path)
        except OSError:
            with suppress(OSError):
                os.remove(tmp_path)
            raise

    def read(self, pointer: str) -> str | None:
        pointer_path = self.path(pointer)
        if not os.path.isfile(pointer_path):
            return None
        with open(pointer_path, encoding="utf-8") as handle:
            value = handle.read().strip()
        return value or None

    def is_target_published(self, target_name: str) -> bool:
        try:
            entries = os.listdir(self.checkpoint_dir)
        except OSError:
            return False

        for entry in entries:
            if not entry.endswith(".pointer"):
                continue
            pointer_path = os.path.join(self.checkpoint_dir, entry)
            try:
                with open(pointer_path, encoding="utf-8") as handle:
                    if handle.read().strip() == target_name:
                        return True
            except OSError:
                continue
        return False

    def remove_stale_history_pointers(self, target_name: str) -> None:
        try:
            entries = os.listdir(self.checkpoint_dir)
        except OSError:
            return

        for entry in entries:
            if not entry.endswith(".pointer"):
                continue
            alias = entry[: -len(".pointer")]
            if not alias.startswith(("ckpt-s", "ckpt-e")) or not alias[6:].isdigit():
                continue
            pointer_path = os.path.join(self.checkpoint_dir, entry)
            try:
                with open(pointer_path, encoding="utf-8") as handle:
                    pointed = handle.read().strip()
            except OSError:
                continue
            if pointed != target_name:
                continue
            with suppress(OSError):
                os.remove(pointer_path)


class TorchDistributedCheckpointManager(CheckpointManager):
    """Torch DCP checkpoint manager used by TorchRunner.

    ``TorchFTCheckpointManager`` is a package-internal subclass that relies on
    the protected checkpoint task, pointer, purge, and async lifecycle helpers
    here. Those helpers are an internal subclass contract, not public user API;
    refactor them together with the FT subclass and checkpoint tests.
    """

    @property
    def is_collective(self) -> bool:
        return True

    def __init__(self, runner: Any) -> None:
        super().__init__(runner)
        dcp_runtime.check()
        # DCP's collective failure type inherits directly from BaseException.
        self._save_errors = (Exception, dcp.CheckpointException)
        self._staging_future: Future | None = None
        self._save_sequence = 0
        self._refresh_save_sequence()
        self._stager: Any = None
        self._async_process_group: Any = None
        self._warned_async_process_group = False
        if self.checkpoint_async_mode() == "async_with_pinned_mem" and not DCP_PINNED_MEMORY_STAGING_AVAILABLE:
            warn(
                "ckpt.async_mode='async_with_pinned_mem' requested, but this PyTorch version does not expose "
                "pinned-memory async staging; falling back to DCP async save",
                RuntimeWarning,
                stacklevel=2,
            )
        self._retention_targets: dict[str, str] = {}
        self._pointer_store = CheckpointPointerStore(self.runner.workspace.checkpoint_dir, self.runner.id)

    @staticmethod
    def resolve_checkpoint_path(checkpoint: bytes | str | os.PathLike) -> str:
        """Resolve DCP checkpoint directory from directory/pointer input."""

        checkpoint_id = os.fsdecode(checkpoint)
        pointer_path = checkpoint_id if checkpoint_id.endswith(".pointer") else f"{checkpoint_id}.pointer"
        if os.path.isfile(pointer_path):
            with open(pointer_path, encoding="utf-8") as pointer_fp:
                pointed = pointer_fp.read().strip()
            if pointed:
                if os.path.isabs(pointed):
                    return pointed
                return os.path.join(os.path.dirname(pointer_path), pointed)
        return checkpoint_id

    @classmethod
    def is_checkpoint_path(cls, checkpoint: bytes | str | os.PathLike) -> bool:
        """Return whether input points to a DCP checkpoint directory."""

        if not isinstance(checkpoint, (bytes, str, os.PathLike)):
            return False
        checkpoint_id = cls.resolve_checkpoint_path(checkpoint)
        metadata_file = os.path.join(checkpoint_id, ".metadata")
        return os.path.isdir(checkpoint_id) and os.path.exists(metadata_file)

    @classmethod
    def read_config(cls, checkpoint: bytes | str | os.PathLike) -> RunnerConfig:
        """Read runner config from DCP checkpoint payload."""

        dcp_runtime.check()
        checkpoint_id = cls.resolve_checkpoint_path(checkpoint)
        runner_yaml = os.path.join(checkpoint_id, "runner.yaml")
        if os.path.isfile(runner_yaml):
            return RunnerConfig.from_yaml(runner_yaml)

        raise ValueError(f"cannot read runner config from DCP checkpoint: missing {runner_yaml!r}")

    @staticmethod
    def state_dict_options(options_cls: Any, **kwargs) -> Any:
        """Build torch.distributed.checkpoint state-dict options."""

        if options_cls is None:
            options_cls = StateDictOptions
        kwargs.setdefault("flatten_optimizer_state_dict", True)
        try:
            return options_cls(**kwargs)  # type: ignore[misc]
        except TypeError:
            kwargs.pop("flatten_optimizer_state_dict", None)
            return options_cls(**kwargs)  # type: ignore[misc]

    @classmethod
    def export_model_optimizer_state(
        cls,
        *,
        model: Any,
        optimizer: Any,
        options_cls: Any = None,
        strict: bool = True,
        initialize_optimizer_state: bool = False,
    ) -> tuple[Any, Any]:
        """Export without optimizer updates; initialization is reserved for load templates."""

        options = cls.state_dict_options(options_cls, full_state_dict=False, cpu_offload=False, strict=strict)
        optimizers = cls._optimizer_sequence(optimizer)
        if not initialize_optimizer_state:
            with cls._optimizer_export_guard(optimizers):
                return dcp_get_state_dict(model, optimizers, options=options)
        previous_states = [(optim, optim.state) for optim in optimizers]
        # DCP skips constructing optimizer buffers when any gradient is present.
        # Keep live gradients out of template initialization and restore them even on error.
        gradients = {
            param: param.grad for optim in optimizers for group in optim.param_groups for param in group["params"]
        }
        try:
            for param in gradients:
                param.grad = None
            for optim, _ in previous_states:
                optim.state = defaultdict(dict)
            return dcp_get_state_dict(model, optimizers, options=options)
        except Exception:
            for optim, state in previous_states:
                optim.state = state
            raise
        finally:
            for param, gradient in gradients.items():
                param.grad = gradient

    @staticmethod
    def _optimizer_sequence(optimizer: Any) -> tuple[Any, ...]:
        return () if optimizer is None else (optimizer,) if isinstance(optimizer, Optimizer) else tuple(optimizer)

    @staticmethod
    @contextmanager
    def _optimizer_export_guard(optimizers):
        guards: list[tuple[Any, Any]] = []
        try:
            for optim in optimizers:
                parameters = [parameter for group in optim.param_groups for parameter in group["params"]]
                if optim.state or not parameters or any(parameter.grad is not None for parameter in parameters):
                    continue
                # DCP otherwise calls step() to initialize a fresh optimizer.
                # A borrowed gradient prevents that without allocating a
                # parameter-sized tensor or bypassing state_dict hooks.
                parameter = parameters[0]
                guards.append((parameter, parameter.grad))
                parameter.grad = parameter.detach()
            yield
        finally:
            for parameter, gradient in guards:
                parameter.grad = gradient

    @classmethod
    def load_model_state(
        cls,
        *,
        model: Any,
        model_state_dict: Mapping[str, Any],
        options_cls: Any = None,
        strict: bool = True,
    ) -> None:
        """Load model state via DCP state-dict API."""

        options = cls.state_dict_options(options_cls, strict=strict)
        dcp_set_model_state_dict(model, dict(model_state_dict), options=options)

    @classmethod
    def load_optimizer_state(
        cls,
        *,
        model: Any,
        optimizer: Any,
        optimizer_state_dict: Mapping[str, Any],
        options_cls: Any = None,
        strict: bool = True,
    ) -> None:
        """Load optimizer state via DCP state-dict API."""

        optimizers = cls._optimizer_sequence(optimizer)
        named_options = cls.state_dict_options(
            options_cls, full_state_dict=False, cpu_offload=False, strict=strict, flatten_optimizer_state_dict=False
        )
        with cls._optimizer_export_guard(optimizers):
            _, named_state = dcp_get_state_dict(model, optimizers, options=named_options)
        saved_prefixes = cls._state_key_prefixes(set(optimizer_state_dict))
        groups = [(optim, group) for optim in optimizers for group in optim.param_groups]
        if any(
            f"state.{fqn}" in saved_prefixes and not optim.state.get(parameter)
            for (optim, group), named_group in zip(groups, named_state["param_groups"])
            for parameter, fqn in zip(group["params"], named_group["params"])
        ):
            cls.export_model_optimizer_state(
                model=model,
                optimizer=optimizers,
                options_cls=options_cls,
                strict=strict,
                initialize_optimizer_state=True,
            )
        # Native canonical groups preserve the live parameter ordering, also
        # through compile wrappers and shared parameters. Only names of saved
        # states may reach native unflattening; unused parameters stay cold.
        for (optim, group), named_group in zip(groups, named_state["param_groups"]):
            for parameter, fqn in zip(group["params"], named_group["params"]):
                parameter_state = dict(optim.state.get(parameter, {}))
                for name in list(parameter_state):
                    if "state" in optimizer_state_dict:
                        saved = name in optimizer_state_dict["state"].get(fqn, {})
                    else:
                        saved = f"state.{fqn}.{name}" in saved_prefixes
                    if not saved:
                        parameter_state.pop(name)
                if parameter_state:
                    optim.state[parameter] = parameter_state
                else:
                    optim.state.pop(parameter, None)
        options = cls.state_dict_options(options_cls, strict=strict)
        with cls._optimizer_export_guard(optimizers):
            dcp_set_optimizer_state_dict(
                model, optimizers, optim_state_dict=dict(optimizer_state_dict), options=options
            )
        for optim in optimizers:
            for parameter, parameter_state in list(optim.state.items()):
                if isinstance(parameter_state, Mapping) and not parameter_state:
                    optim.state.pop(parameter)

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
        state = self.build_checkpoint_payload(last_step=last_step)
        pointers = self._build_checkpoint_pointers(name=name, epochs=epochs, update_best=should_update_best)
        if pointers is None:
            return
        task = TorchDistributedCheckpointTask(
            state=state,
            pointers=pointers,
            no_dist=not (dist.is_available() and dist.is_initialized()),
            async_mode=async_mode,
            reliable=last_step,
        )

        self._submit_task(task)

    def _should_save_full_checkpoint(self) -> bool:
        """Whether this replica writes shared model-bearing checkpoints."""
        return True

    def save_model_checkpoint(self, name: str = "model") -> None:
        if not self.runner.config.get("ckpt.enabled", True):
            return

        async_mode = self.checkpoint_async_mode()
        normalized_name = name.removesuffix(".pth")
        state = self.build_model_checkpoint_payload() if self._should_save_full_checkpoint() else None
        target_name = self._build_target_name(normalized_name)
        # All replicas consume a sequence number so later full checkpoints
        # still match their per-replica loader/RNG snapshots by target name.
        if state is None or target_name is None:
            return
        pointers = _PendingPointers(
            checkpoint_id=os.path.join(self.runner.workspace.checkpoint_dir, target_name),
            target_name=target_name,
            aliases=(normalized_name,),
        )
        task = TorchDistributedCheckpointTask(
            state=state,
            pointers=pointers,
            no_dist=not (dist.is_available() and dist.is_initialized()),
            async_mode=async_mode,
            reliable=True,
            write_runner_config=False,
        )

        self._submit_task(task)

    def _submit_task(self, task: TorchDistributedCheckpointTask) -> None:
        if task.async_mode != "disabled":
            self._enqueue_async_task(task)
            return
        try:
            dcp.save(task.state, checkpoint_id=task.checkpoint_id, no_dist=task.no_dist)
            self._on_task_succeeded(task)
        except self._save_errors as exc:
            self._on_task_failed(task, exc)
            self.raise_checkpoint_error_if_requested()

    def load_checkpoint(self, checkpoint: bytes | str | os.PathLike) -> dict[str, Any]:
        checkpoint_id = self._resolve_checkpoint_id(checkpoint)
        # The destination runner may have been created before the source saved.
        self._refresh_save_sequence()
        metadata = dcp.FileSystemReader(checkpoint_id).read_metadata()
        state = self.runner.state_dict()
        saved_keys = set(metadata.state_dict_metadata)
        load_optimizer_template = getattr(self.runner, "_checkpoint_optimizer_load_template", None)
        if any(key.startswith("optimizer.state.") for key in saved_keys) and callable(load_optimizer_template):
            state["optimizer"] = load_optimizer_template()
        if isinstance(state.get("optimizer"), Mapping):
            state["optimizer"] = self._saved_optimizer_template(state["optimizer"], saved_keys)
        model = state.get("model", {})
        if any(key.startswith("stage_") for key in model):
            model_keys = [key for key in metadata.state_dict_metadata if key.startswith("model.")]
            if model_keys and not any(key.startswith("model.stage_") for key in model_keys):
                raise ValueError(
                    "cannot resume a legacy pipeline checkpoint without global stage parameter identities; "
                    "use a model-only restore to import its weights explicitly"
                )
        return self.load_rank_local_state(state, checkpoint_id)

    @staticmethod
    def _saved_optimizer_template(template: Mapping[str, Any], saved_keys: set[str]) -> dict[str, Any]:
        """Retain saved optimizer fields, including partially initialized states."""

        saved_prefixes = TorchDistributedCheckpointManager._state_key_prefixes(saved_keys)

        def saved_mapping(value, prefix):
            if not isinstance(value, Mapping):
                return value
            return {
                key: saved_mapping(item, f"{prefix}.{key}")
                for key, item in value.items()
                if f"{prefix}.{key}" in saved_prefixes
            }

        result = saved_mapping(template, "optimizer")
        if "state" in template and not any(key.startswith("optimizer.state.") for key in saved_keys):
            result["state"] = {}
        return result

    @staticmethod
    def _state_key_prefixes(keys: set[str]) -> set[str]:
        prefixes = set(keys)
        for key in keys:
            while "." in key:
                key = key.rsplit(".", 1)[0]
                prefixes.add(key)
        return prefixes

    @staticmethod
    def _pop_rank_local(state: dict[str, Any]) -> dict[str, Any]:
        local: dict[str, Any] = {
            key: state.pop(key) for key in ("dataloaders", "train_progress", "fault_tolerance") if key in state
        }
        runner_state = state.get("state")
        if isinstance(runner_state, Mapping) and "rng" in runner_state:
            state["state"] = runner_state = dict(runner_state)
            local["rng"] = runner_state.pop("rng")
        return local

    @classmethod
    def rank_local_state(cls, state: Mapping[str, Any]) -> dict[str, Any]:
        """Keep process RNG and loader cursors out of DCP's replicated-key deduplication."""
        state = dict(state)
        # Result rows and metric keys grow during training. Keep the public
        # payload readable, but store history as one item so a fresh runner's
        # empty result schema can restore all saved rows through DCP.
        for key in ("results", "epoch_results"):
            if isinstance(state.get(key), Mapping):
                history = BytesIO()
                torch.save(state[key], history)
                state[key] = history.getvalue()
        # Even on one rank, a fresh loader cannot supply a load template for
        # cursor fields that only appear after iteration has started.
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        local = BytesIO()
        torch.save(cls._snapshot_payload(cls._pop_rank_local(state)), local)
        state["rank_local"] = {str(rank): local.getvalue()}
        return state

    @classmethod
    def load_rank_local_state(cls, state: Mapping[str, Any], checkpoint_id: str) -> dict[str, Any]:
        no_dist = not (dist.is_available() and dist.is_initialized())
        world_size = 1 if no_dist else dist.get_world_size()
        metadata = dcp.FileSystemReader(checkpoint_id).read_metadata()
        state = dict(state)
        for key in ("results", "epoch_results", "train_progress"):
            if key in metadata.state_dict_metadata:
                state[key] = b""
            else:
                # Only request keys in the saved schema, including for legacy checkpoints.
                state.pop(key, None)
        prefix = "rank_local."
        saved_ranks = {
            int(key[len(prefix) :])
            for key in metadata.state_dict_metadata
            if key.startswith(prefix) and key[len(prefix) :].isdigit()
        }
        if saved_ranks and saved_ranks != set(range(world_size)):
            raise ValueError(
                "cannot restore rank-local RNG/dataloader state: checkpoint ranks "
                f"{sorted(saved_ranks)} do not match world size {world_size}; "
                "use a model-only restore when changing the distributed world size"
            )
        if not saved_ranks and world_size > 1:
            warn(
                "legacy distributed checkpoint has shared RNG/dataloader state; "
                "the original per-rank resume identity cannot be recovered",
                RuntimeWarning,
                stacklevel=2,
            )
        runner_state = state.get("state")
        if isinstance(runner_state, Mapping) and isinstance(runner_state.get("train"), Mapping):
            state["state"] = runner_state = dict(runner_state)
            runner_state["train"] = train_state = dict(runner_state["train"])
            for key, value in tuple(train_state.items()):
                name = f"state.train.{key}"
                if isinstance(value, Mapping):
                    # Split names in sampler progress are unknown to a fresh runner.
                    prefix = name + "."
                    train_state[key] = {
                        k[len(prefix) :]: None for k in metadata.state_dict_metadata if k.startswith(prefix)
                    }
                elif key not in {"global_step", "micro_step", "epoch"} and name not in metadata.state_dict_metadata:
                    train_state.pop(key)
        rank = str(0 if no_dist else dist.get_rank())
        if saved_ranks:
            cls._pop_rank_local(state)
            state["rank_local"] = {rank: b""}
        elif "fault_tolerance" in state and not any(
            key == "fault_tolerance" or key.startswith("fault_tolerance.") for key in metadata.state_dict_metadata
        ):
            state.pop("fault_tolerance")
        dcp.load(state, checkpoint_id=checkpoint_id, no_dist=no_dist)
        if saved_ranks:
            payload = state.pop("rank_local")[rank]
            # Released multi-rank checkpoints used the default pickle protocol.
            if payload.startswith(b"\x80"):
                local = pickle.loads(payload)
            else:
                local = torch.load(BytesIO(payload), map_location="cpu", weights_only=False)
            for key in ("dataloaders", "train_progress", "fault_tolerance"):
                if key in local:
                    state[key] = local[key]
            if "rng" in local:
                state["state"] = {**state.get("state", {}), "rng": local["rng"]}
        # Older rank-local payloads serialized the split statistics separately.
        for key in ("results", "epoch_results", "train_progress"):
            if isinstance(state.get(key), bytes):
                state[key] = torch.load(BytesIO(state[key]), map_location="cpu", weights_only=False)
        return state

    def build_checkpoint_payload(self, *, last_step: bool = False) -> Mapping[str, Any]:
        return self.rank_local_state(super().build_checkpoint_payload(last_step=last_step))

    def load_model_checkpoint(self, checkpoint: bytes | str | os.PathLike) -> dict[str, Any]:
        checkpoint_id = self._resolve_checkpoint_id(checkpoint)
        state = dict(self.build_model_checkpoint_payload())
        metadata = dcp.FileSystemReader(checkpoint_id).read_metadata()
        parts = getattr(self.runner, "model_parts", None) or ()
        if len(parts) == 1 and "model" in state:
            prefixes = {name.split(".", 1)[0] for name in state["model"]}
            if len(prefixes) == 1 and next(iter(prefixes)).startswith("stage_"):
                prefix = next(iter(prefixes)) + "."
                if not any(key.startswith("model." + prefix) for key in metadata.state_dict_metadata):
                    state["model"] = {name[len(prefix) :]: value for name, value in state["model"].items()}
        # Full checkpoints contain the online model and the native averaging state.
        # Model-only exports already store the inference weights under model.
        if "ema.n_averaged" in metadata.state_dict_metadata:
            state["ema"] = {"module": state.pop("model")}
        no_dist = not (dist.is_available() and dist.is_initialized())
        dcp.load(state, checkpoint_id=checkpoint_id, no_dist=no_dist)
        if "ema" in state:
            state["model"] = state.pop("ema")["module"]
        return state

    def close(self, timeout: float | None = None) -> bool:
        drained = False
        staged = False
        close_error: Exception | None = None
        deadline = None if timeout is None else monotonic() + max(float(timeout), 0.0)

        def remaining_timeout() -> float | None:
            if deadline is None:
                return None
            return max(deadline - monotonic(), 0.0)

        try:
            drained = self.wait(timeout=remaining_timeout())
            if drained:
                staged = self.maybe_wait_for_staging(timeout=remaining_timeout())
        except Exception as exc:
            close_error = exc
        if close_error is None and not (drained and staged):
            return False

        stager = self._stager
        self._stager = None
        async_process_group = self._async_process_group
        self._async_process_group = None
        self._clear_drained_state()
        if stager is not None:
            stager.close()
        if async_process_group is not None:
            try:
                dist.destroy_process_group(group=async_process_group)
            except Exception as exc:
                warn(f"failed to destroy async checkpoint process group: {exc}", RuntimeWarning, stacklevel=2)

        self._close_purge_worker()
        if close_error is not None:
            raise close_error
        return drained and staged

    def maybe_wait_for_staging(self, timeout: float | None = None) -> bool:
        with self._lock:
            staging_future = self._staging_future
        if staging_future is None:
            return True

        try:
            staging_future.result(timeout=timeout)
        except FutureTimeoutError:
            return False
        except self._save_errors as exc:
            self.record_checkpoint_failure(exc)
            self.raise_checkpoint_error_if_requested()

        with self._lock:
            if self._staging_future is staging_future:
                self._staging_future = None
        self.raise_checkpoint_error_if_requested()
        return True

    def _clear_drained_state(self) -> None:
        with self._lock:
            self._closing = True
            self._retention_targets.clear()
            self._staging_future = None

    def read_pointer(self, pointer: str) -> str | None:
        return self._pointer_store.read(pointer)

    def is_target_published(self, target_name: str) -> bool:
        return self._pointer_store.is_target_published(target_name)

    def purge_unpublished_checkpoint(self, task: TorchDistributedCheckpointTask) -> None:
        self.purge_unpublished_target(task.checkpoint_id, task.pointers.target_name)

    def purge_unpublished_target(self, checkpoint_id: str, target_name: str) -> None:
        if not self._is_io_rank():
            return
        if self.is_target_published(target_name):
            return
        self.purge_path(checkpoint_id)

    @staticmethod
    def _metadata_path(checkpoint_id: str) -> str:
        return os.path.join(checkpoint_id, ".metadata")

    def _resolve_checkpoint_id(self, checkpoint: bytes | str | os.PathLike) -> str:
        checkpoint_str = os.fsdecode(checkpoint)

        def resolve_local(path_or_name: str) -> str:
            resolved_path = self.resolve_checkpoint_path(path_or_name)
            if os.path.isdir(resolved_path) and os.path.exists(self._metadata_path(resolved_path)):
                return resolved_path

            if os.sep not in path_or_name:
                normalized = path_or_name.removesuffix(".pth")
                candidate = os.path.join(self.runner.workspace.checkpoint_dir, normalized)
                if os.path.isdir(candidate) and os.path.exists(self._metadata_path(candidate)):
                    return candidate
                pointed = self.read_pointer(normalized)
                if pointed is not None:
                    pointer_candidate = os.path.join(self.runner.workspace.checkpoint_dir, pointed)
                    if os.path.isdir(pointer_candidate) and os.path.exists(self._metadata_path(pointer_candidate)):
                        return pointer_candidate

            raise FileNotFoundError(f"dcp checkpoint not found or invalid: {path_or_name!r}")

        has_dist = dist.is_available() and dist.is_initialized()
        should_broadcast = has_dist and self.runner.distributed
        if not should_broadcast:
            return resolve_local(checkpoint_str)

        payload: list[Any] = [None, None]
        if self._is_io_rank():
            try:
                payload = [True, resolve_local(checkpoint_str)]
            except Exception as exc:
                payload = [False, f"{type(exc).__name__}: {exc}"]
        dist.broadcast_object_list(payload, src=0)
        if not payload[0]:
            raise FileNotFoundError(str(payload[1]))
        return str(payload[1])

    def _is_async_task_reliable(self, task: TorchDistributedCheckpointTask) -> bool:
        # Distributed ranks must issue the same collectives in the same order.
        return not task.no_dist or task.reliable or task.pointers.aliases != ("latest",)

    def _prepare_async_task(
        self, task: TorchDistributedCheckpointTask, *, queued: bool
    ) -> TorchDistributedCheckpointTask:
        # DCP stages a directly submitted save. Queued saves must own their
        # tensors before training resumes, including unchanged-dtype buffers.
        if queued:
            return replace(task, state=self._snapshot_payload(task.state))
        if task.write_runner_config:
            # The sidecar is written after upload from this same submission.
            return replace(task, state={**task.state, "runner": deepcopy(task.state["runner"])})
        return task

    def _on_task_succeeded(self, task: TorchDistributedCheckpointTask) -> None:
        # Publish only after writing both the runner config and any replica state.
        if task.write_runner_config:
            self._write_runner_config(task)
        self._publish_task(task)

    def _publish_task(self, task: TorchDistributedCheckpointTask) -> None:
        if self._is_io_rank():
            self.apply_pointer_updates(task.pointers)

    def _on_task_failed(self, task: TorchDistributedCheckpointTask, exc: BaseException) -> None:
        alias = None
        if isinstance(exc, _PointerUpdateError):
            if exc.published_aliases:
                self._record_published_pointer_target(task.pointers, exc.published_aliases, emit=False)
            alias = exc.alias
            exc = exc.cause
        self.record_checkpoint_failure(exc, target=task.pointers.target_name, alias=alias)
        self.purge_unpublished_checkpoint(task)

    def _on_async_task_dropped(self, task: TorchDistributedCheckpointTask) -> None:
        self.purge_unpublished_checkpoint(task)

    def _is_io_rank(self) -> bool:
        return (not self.runner.distributed) or self.runner.is_main_process

    def _ensure_async_process_group(self) -> Any | None:
        if self._async_process_group is not None:
            return self._async_process_group

        if not self.runner.config.get("ckpt.dedicated_async_process_group", True):
            return None
        if not (dist.is_available() and dist.is_initialized()):
            return None

        backend = self.runner.config.get("ckpt.async_process_group_backend", "gloo")
        try:
            process_group = dist.new_group(backend=backend)
        except Exception as exc:
            if not self._warned_async_process_group:
                warn(
                    f"failed to initialize async checkpoint process group with backend={backend!r}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_async_process_group = True
            return None

        self._async_process_group = process_group
        return process_group

    def _build_checkpoint_pointers(
        self,
        *,
        name: str,
        epochs: int,
        update_best: bool,
    ) -> _PendingPointers | None:
        name = name.removesuffix(".pth")
        history_alias = self.resolve_history_name(epochs)
        if history_alias is not None:
            history_alias = history_alias.removesuffix(".pth")
        target_name = self._build_target_name(history_alias or name)
        if target_name is None:
            return None

        aliases = ["latest"]
        if history_alias is not None:
            aliases.append(history_alias)
        aliases.append(name)
        if update_best:
            aliases.append("best")
        return _PendingPointers(
            checkpoint_id=os.path.join(self.runner.workspace.checkpoint_dir, target_name),
            target_name=target_name,
            aliases=tuple(dict.fromkeys(aliases)),
            track_for_retention=history_alias is not None or name == "latest",
            history_alias=history_alias,
        )

    def _refresh_save_sequence(self) -> None:
        # A resumed save can repeat the same step and alias. Continue past
        # every existing generation, including targets still held by best.
        with self._lock, suppress(FileNotFoundError), os.scandir(self.runner.workspace.checkpoint_dir) as targets:
            for target in targets:
                match = re.search(r"-g[0-9]{12,}-q([0-9]{6,})$", target.name)
                if match and target.is_dir():
                    self._save_sequence = max(self._save_sequence, int(match[1]))

    def _build_target_name(self, base_name: str) -> str | None:
        # A second manager can publish after initialization or resume. Reserve
        # each directory atomically before submitting work to DCP, which would
        # otherwise overwrite a live generation. All ranks use the same choice.
        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        decision: list[Any] = [None, None]
        with self._lock:
            if not distributed or dist.get_rank() == 0:
                while True:
                    self._save_sequence += 1
                    target = f"{base_name}-g{self.runner.train_state.global_step:012d}-q{self._save_sequence:06d}"
                    decision[0] = target
                    if not self._should_save_full_checkpoint():
                        break
                    try:
                        os.makedirs(os.path.join(self.runner.workspace.checkpoint_dir, target))
                    except FileExistsError:
                        continue
                    except OSError as exc:
                        decision[1] = exc
                    break
            if distributed:
                dist.broadcast_object_list(decision, src=0)
        target, error = decision
        if error is not None:
            self.record_checkpoint_failure(error, target=target)
            self.raise_checkpoint_error_if_requested()
            return None
        return target

    def _write_runner_config(self, task: TorchDistributedCheckpointTask) -> None:
        if not self._is_io_rank():
            return
        if not os.path.isdir(task.checkpoint_id):
            return
        RunnerConfig(task.state["runner"]).yaml(os.path.join(task.checkpoint_id, "runner.yaml"))

    def _start_async_task_locked(self, task: TorchDistributedCheckpointTask) -> Future | None:
        save_kwargs: dict[str, Any] = {
            "checkpoint_id": task.checkpoint_id,
        }
        if not task.no_dist:
            process_group = self._ensure_async_process_group()
            if process_group is None and self.runner.config.get("ckpt.dedicated_async_process_group", True):
                raise RuntimeError(
                    "async DCP checkpoints require a dedicated async checkpoint process group; "
                    "set ckpt.dedicated_async_process_group=False to explicitly use the default process group "
                    "or use ckpt.async_mode='disabled'"
                )
            if process_group is not None:
                save_kwargs["process_group"] = process_group
        if task.async_mode == "async_with_pinned_mem" and DCP_PINNED_MEMORY_STAGING_AVAILABLE:
            save_kwargs["async_checkpointer_type"] = AsyncCheckpointerType.PROCESS
            if self._stager is None:
                self._stager = DefaultStager(StagingOptions(True, True, True, True))
            save_kwargs["async_stager"] = self._stager
        diagnostics = getattr(self.runner, "diagnostics", None)
        saved_context = None
        if diagnostics is not None:
            saved_context = diagnostics.context()
            train = task.state.get("state", {}).get("train", {})
            for name in ("global_step", "micro_step", "epoch"):
                if name in train:
                    saved_context["step" if name == "global_step" else name] = train[name]
        context = (
            diagnostics.span("checkpoint.submit", context=saved_context, target=task.checkpoint_id)
            if diagnostics is not None
            else nullcontext()
        )
        with context:
            response = dcp.async_save(dict(task.state), **save_kwargs)
        future = response if isinstance(response, Future) else getattr(response, "upload_completion", None)
        if not isinstance(future, Future):
            raise RuntimeError("dcp.async_save did not return a Future-compatible handle")
        staging = getattr(response, "staging_completion", None)
        self._staging_future = staging if isinstance(staging, Future) else None
        if diagnostics is not None:
            diagnostics.track_future(future, "checkpoint.upload", context=saved_context, target=task.checkpoint_id)
            if self._staging_future is not None:
                diagnostics.track_future(
                    self._staging_future, "checkpoint.staging", context=saved_context, target=task.checkpoint_id
                )
        return future

    def apply_pointer_updates(self, pointers: _PendingPointers) -> None:
        for index, alias in enumerate(pointers.aliases):
            try:
                self._pointer_store.write(alias, pointers.target_name)
            except Exception as exc:
                raise _PointerUpdateError(alias, pointers.target_name, pointers.aliases[:index], exc) from exc
        self._record_published_pointer_target(pointers, pointers.aliases)

    def _record_published_pointer_target(
        self,
        pointers: _PendingPointers,
        aliases: tuple[str, ...],
        *,
        emit: bool = True,
    ) -> None:
        if self._keep_latest_k and pointers.track_for_retention:
            self._record_retained_target(pointers, aliases)
        self.record_checkpoint_success(target=pointers.target_name, aliases=aliases, emit=emit)

    def _record_retained_target(self, pointers: _PendingPointers, aliases: tuple[str, ...]) -> None:
        # Only completed epochs/steps consume the history budget. A replacement
        # of the same alias or a forced latest write must not evict another row.
        previous = set(self._retention_targets.values())
        for alias in aliases:
            if alias in ("latest", "best", pointers.history_alias):
                self._retention_targets[alias] = pointers.target_name
        if pointers.history_alias is not None and pointers.history_alias in aliases:
            for expired in self.record_retained_checkpoint(pointers.history_alias):
                self._retention_targets.pop(expired)
                with suppress(OSError):
                    os.remove(self._pointer_store.path(expired))
        for stale_target in previous.difference(self._retention_targets.values()):
            self._pointer_store.remove_stale_history_pointers(stale_target)
            if not self.is_target_published(stale_target):
                self.enqueue_purge_path(os.path.join(self.runner.workspace.checkpoint_dir, stale_target))
