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

import math
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from itertools import repeat
from typing import Any, Iterator
from warnings import warn
from weakref import WeakSet

import torch
from lazy_imports import try_import
from torch import distributed as dist
from torch import nn, utils
from torchdata.stateful_dataloader import StatefulDataLoader

from danling.data import DataLoaderDict, StepProxyLoader, to_device

from .checkpoints import TorchDistributedCheckpointManager
from .config import RunnerConfig
from .fsdp import build_fsdp2_kwargs, normalize_policy_dtype, normalize_reshard_after_forward
from .loss import LocalMean, LossBatch
from .topology import ParallelContext, ParallelTopology
from .torch_runner import TorchRunner, _IndexedBatch, _local_reduction_tensor

with try_import() as dcp:
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    from torch.distributed.device_mesh import init_device_mesh

with try_import() as pipeline:
    from torch.distributed.pipelining import PipelineStage
    from torch.distributed.pipelining.schedules import PipelineScheduleMulti, get_schedule_class

    class _DDPPipelineStage(PipelineStage):
        """Keep the metadata forward out of DDP's parameter reduction."""

        def _compute_outputs(self, *args, module, **kwargs):
            # Metadata inference differentiates only the stage inputs. Arming
            # the parameter reducer here leaves it waiting for a backward
            # that will never run. The schedule owns real microbatch sync.
            with module.no_sync():
                return super()._compute_outputs(*args, module=module, **kwargs)


with try_import() as parallel_fsdp:
    from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

with try_import() as tensor_parallel_runtime:
    from torch.distributed.tensor.parallel import loss_parallel as torch_loss_parallel

with try_import() as activation_checkpoint:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing as apply_torch_activation_checkpointing,
    )


class _PipelineStreamLoader:
    """Keep stream readers and idle stages aligned, including worker-local tails."""

    def __init__(self, runner: ParallelRunner, loader: Any) -> None:
        self._runner = runner
        self._loader = loader

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        source = iter(self._loader) if self._runner.pipeline_has_first_stage else None
        yield from self.batches(self._runner, source)

    @staticmethod
    def batches(runner: ParallelRunner, source: Iterator | None):
        eof = object()
        status = torch.empty(3, dtype=torch.uint8, device=runner.all_reduce_device())
        while True:
            batch = next(source, eof) if source is not None else None
            # A manually supplied last-stage stream can own the targets.
            # All stages must agree on EOF before sending any supervision.
            status.zero_()
            if source is not None:
                status[int(batch is eof)] = 1
                status[2] = isinstance(batch, _IndexedBatch) and not batch.indices
            dist.all_reduce(status, op=dist.ReduceOp.MAX, group=runner.pipeline_group)
            ready, exhausted, padding = status.tolist()
            if ready and exhausted:
                raise ValueError("pipeline input and target streams have different lengths")
            if exhausted:
                return
            yield _IndexedBatch(batch, []) if padding and source is None else batch

    def state_dict(self):
        # Only the producer owns a cursor. Snapshotting an idle loader can
        # itself start worker prefetch on the other stages.
        return self._loader.state_dict() if self._runner.pipeline_has_first_stage else None


class _ParallelDataLoaderDict(DataLoaderDict):
    def __init__(self, runner: ParallelRunner) -> None:
        super().__init__()
        object.__setattr__(self, "_runner", runner)
        object.__setattr__(self, "_step_proxies", {})

    def __copy__(self):
        copied = type(self)(self._runner)
        copied.update(self.items())
        return copied

    def __getitem__(self, key):
        loader = super().__getitem__(key)
        if (
            self._runner.pipeline_schedule is not None
            and self._runner.pipeline_group is not None
            and type(loader) is StatefulDataLoader
            and loader in self._runner._managed_loaders
            and isinstance(loader.dataset, utils.data.IterableDataset)
        ):
            return _PipelineStreamLoader(self._runner, loader)
        if self._runner._use_step_only_loader(loader) and not isinstance(loader, StepProxyLoader):
            entry = self._step_proxies.get(key)
            if entry is None or entry[0] is not loader:
                # StatefulDataLoader.state_dict() starts worker prefetch even
                # before iteration. Keep the loader's length (its sampler
                # may be infinite), but persist only the placeholder cursor.
                prefetch = isinstance(loader, utils.data.DataLoader) and loader.num_workers > 0
                entry = (loader, StepProxyLoader(loader, save_loader_state=not prefetch))
                self._step_proxies[key] = entry
            return entry[1]
        return loader

    def state_dict(self) -> dict[str, Any]:
        states = {}
        for split in self:
            state_dict = getattr(self[split], "state_dict", None)
            if callable(state_dict):
                state = state_dict()
                if state is not None:
                    states[str(split)] = state
        return states


class ParallelRunner(TorchRunner):
    """
    Torch runner for data, FSDP, pipeline, and model-parallel stacks.

    Use this runner when training spans explicit parallel axes (`replicate`,
    `shard`, `pipeline`, `tensor`, `context`, `expert`, `expert_tensor`) rather
    than plain DDP. It keeps the TorchRunner outer lifecycle and replaces the
    distributed topology, sampler, model materialization, collective reduction,
    pipeline step, and checkpoint semantics.

    Checkpoint invariants:
        - Distributed parallel runs use `ckpt.backend="dcp"` only.
        - Single-local-part checkpoints use torch.distributed.checkpoint
          state-dict APIs when available.
        - Restore order is model first, then optimizer, then scheduler.

    Attributes:
        topology: Rank/axis layout for the current world.
        parallel: Process-group/device-mesh context built from `topology`.
        model_parts: Local pipeline/FSDP model parts. `self.model` is the
            first local part for compatibility with TorchRunner helpers.
        pipeline_schedule: Optional PyTorch pipeline schedule.
        pipeline_has_first_stage: Whether this rank owns pipeline input.
        pipeline_has_last_stage: Whether this rank owns pipeline target/loss.

    For runner-built loaders, only the first pipeline stage reads the dataset.
    It sends the paired target and loss metadata to the last stage, so random
    transforms and collation run once per pipeline group. Other ranks iterate
    step placeholders. A manually supplied loader or step can still provide a
    separate last-stage target when the first stage supplies inputs alone.
    """

    topology: ParallelTopology
    parallel: ParallelContext
    pipeline_schedule: Any | None = None
    _supervised_schedule: Any | None = None
    _inference_schedule: Any | None = None
    pipeline_has_first_stage: bool = True
    pipeline_has_last_stage: bool = True

    tensor_group = None
    pipeline_group = None
    replicate_group = None
    shard_group = None
    context_group = None
    expert_group = None
    expert_tensor_group = None
    device_mesh = None
    _parallel_groups_initialized: bool = False
    _supports_torchft_runtime: bool = True
    _fault_tolerance_reduced_domains = frozenset({"data", "batch", "loss", "optimizer", "fsdp"})
    _pipeline_loss_divisor_local: float = 0.0
    _pipeline_loss_weighting: str | None = None

    model_parts: list[nn.Module]

    checkpoint_manager: TorchDistributedCheckpointManager

    def __init__(self, config: Mapping[str, Any]) -> None:
        dcp.check()
        if not isinstance(config, RunnerConfig):
            config = RunnerConfig(config)
        requested_backend = str(config.get("ckpt.backend")).strip().lower()
        config.stack = "parallel"
        if requested_backend != "dcp":
            if requested_backend != "auto":
                warn(
                    f"{self.__class__.__name__} overrides ckpt.backend to 'dcp'",
                    RuntimeWarning,
                    stacklevel=2,
                )
            config["ckpt"]["backend"] = "dcp"
        super().__init__(config)
        self.dataloaders = _ParallelDataLoaderDict(self)
        self._managed_loaders: WeakSet[StatefulDataLoader] = WeakSet()

    @property
    def fsdp_enabled(self) -> bool:
        return bool(self.config.fsdp.get("enabled", False))

    def init_distributed(self) -> None:
        """
        Initialize default distributed state and parallel process groups.

        **Called when:** `BaseRunner.__init__` invokes `init_distributed`,
        before checkpoint manager/fault-tolerance setup and before model
        materialization.

        **Precondition:** `WORLD_SIZE > 1` and the configured parallel axis
        product equals `WORLD_SIZE`.

        Raises:
            RuntimeError: distributed mode is not active, or device-mesh process
                groups cannot be initialized.
            ValueError: `build_topology` rejects the configured axis product.

        **Side effects:** calls `TorchRunner.init_distributed`, builds
        `self.topology`, initializes the device mesh, binds per-axis process
        groups, and stores `self.parallel`.

        !!! danger "Do not"
            - Initialize model/pipeline/FSDP objects here; materialization
              happens in `materialize_model`.
            - Override this just to change axis degrees; set
              `config.parallel.axes` or override `build_topology`.
        """
        super().init_distributed()
        if self.world_size <= 1:
            raise RuntimeError("ParallelRunner requires distributed mode (WORLD_SIZE > 1)")
        self.topology = self.build_topology()
        if not self._parallel_groups_initialized:
            self._reset_model_parallel_groups()
            self._init_model_parallel_groups()
            self._parallel_groups_initialized = True

    def build_topology(self) -> ParallelTopology:
        """
        Build the rank-to-axis topology for this parallel run.

        **Called when:** `init_distributed` has initialized the default process
        group and needs per-axis domains.

        Returns:
            `ParallelTopology` with axis degrees, current-rank coordinates, and
            named reduction domains.

        Raises:
            ValueError: any axis degree is less than one, or the product of axis
                degrees does not equal `WORLD_SIZE`.

        **Side effects:** none. Override this only for non-standard axis/domain
        layouts; normal users should configure `config.parallel.axes`.
        """
        # Mesh order must be independent of the input config's key order.
        axis_names = ("replicate", "shard", "context", "pipeline", "tensor", "expert", "expert_tensor")
        return ParallelTopology(
            world_size=self.world_size,
            rank=self.rank,
            axes={axis: self.config.parallel.axes[axis] for axis in axis_names},
            domains={
                "data": ("replicate", "shard"),
                "batch": ("replicate", "shard"),
                "loss": ("replicate", "shard", "context"),
                "optimizer": axis_names,
                "fsdp": ("replicate", "shard", "context"),
            },
        )

    def _reset_model_parallel_groups(self) -> None:
        self.tensor_group = None
        self.pipeline_group = None
        self.replicate_group = None
        self.shard_group = None
        self.context_group = None
        self.expert_group = None
        self.expert_tensor_group = None
        self.device_mesh = None
        if hasattr(self, "topology"):
            self.parallel = ParallelContext(self.topology)

    def _init_model_parallel_groups(self) -> None:
        use_device_mesh = self.config.parallel.use_device_mesh
        if not use_device_mesh:
            raise RuntimeError("cannot initialize parallel process groups: set `parallel.use_device_mesh=True`.")

        mesh_device_type = self.config.parallel.mesh_device_type
        if mesh_device_type is None:
            mesh_device_type = self.device.type
        self.device_mesh = init_device_mesh(
            mesh_device_type,
            mesh_shape=self.topology.mesh_shape,
            mesh_dim_names=self.topology.axis_names,
        )
        groups = {axis: self.device_mesh.get_group(axis) for axis in self.topology.axis_names}
        domain_groups = {}
        for domain, axes in self.topology.domains.items():
            if domain in groups:
                continue
            active = tuple(
                axis for axis in self.topology.axis_names if axis in axes and self.topology.axis_degree(axis) > 1
            )
            if active not in domain_groups:
                if not active:
                    group = groups[axes[0]]
                elif len(active) == 1:
                    group = groups[active[0]]
                elif self.topology.domain_degree(domain) == self.world_size:
                    group = dist.group.WORLD
                else:
                    group = self.device_mesh[active]._flatten(mesh_dim_name=domain).get_group()
                domain_groups[active] = group
            groups[domain] = domain_groups[active]
        self.parallel = ParallelContext(
            self.topology,
            device_mesh=self.device_mesh,
            groups=groups,
        )
        self.shard_group = self.parallel.group("shard")
        self.replicate_group = self.parallel.group("replicate")
        self.context_group = self.parallel.group("context")
        self.pipeline_group = self.parallel.group("pipeline")
        self.tensor_group = self.parallel.group("tensor")
        self.expert_group = self.parallel.group("expert")
        self.expert_tensor_group = self.parallel.group("expert_tensor")

    def _timeout_process_groups(self) -> tuple[Any | None, ...]:
        groups = list(super()._timeout_process_groups())
        if hasattr(self, "parallel"):
            seen = {id(dist.group.WORLD if group is None else group) for group in groups}
            for group in self.parallel.groups.values():
                if group is not None and id(group) not in seen:
                    groups.append(group)
                    seen.add(id(group))
        return tuple(groups)

    def __post_init__(self):
        self._construct_model()
        self._pipeline_loss_divisor_local = 0.0
        self._pipeline_loss_weighting = None
        if self.fsdp_enabled:
            parallel_fsdp.check()
        if self.config.activation_checkpoint.enabled:
            activation_checkpoint.check()
        if self.loss_parallel_enabled:
            tensor_parallel_runtime.check()
        torchft_config_supported = (
            self.fsdp_enabled
            and int(self.config.parallel.axes.pipeline) == 1
            and int(self.config.parallel.axes.tensor) == 1
            and int(self.config.parallel.axes.context) == 1
            and int(self.config.parallel.axes.expert) == 1
            and int(self.config.parallel.axes.expert_tensor) == 1
        )
        if self.fault_tolerance is not None and self.fault_tolerance.enabled and not torchft_config_supported:
            raise NotImplementedError(
                "ParallelRunner TorchFT integration currently requires FSDP with "
                "pipeline/tensor/context/expert axes set to 1"
            )
        if not self.model_parts:
            if self.model is None:
                raise ValueError("cannot initialize model_parts: model is not initialized")
            self.model_parts = [self.model]
        super().__post_init__()

    def materialize_model(self) -> None:
        """
        Materialize local model parts for FSDP/pipeline/model-parallel training.

        **Called when:** `TorchRunner.__post_init__` reaches
        `materialize_model`, after FP8 setup and before optimizer build.

        **Precondition:** either `self.model` or `self.model_parts` is bound.
        Pipeline runs may also provide `self.pipeline_schedule`; otherwise a
        single local model is converted to a pipeline stage when
        `pipeline_degree > 1`.

        Raises:
            RuntimeError: FSDP prerequisites are unavailable.
            ValueError: model/model_parts are missing or an unsupported
                auto-pipeline shape is requested.

        **Side effects:** moves local parts to `self.device`, calls
        `parallelize_model`, applies FP8 policy and optional activation
        checkpointing, compiles each part, optionally wraps parts with FSDP2,
        binds pipeline schedule modules, installs TorchFT all-reduce hooks for
        FSDP, and binds the local pipeline stages.

        !!! danger "Do not"
            - Build the optimizer before this hook; optimizer parameters must
              come from materialized/wrapped parts.
            - FSDP-wrap before `apply_activation_checkpointing`.
            - Replace `self.model_parts` without keeping `self.model` aligned
              to the first local part.
        """
        if self.config.ema.enabled and (self.pipeline_degree > 1 or self.pipeline_schedule is not None):
            raise NotImplementedError("EMA requires a single model and cannot update a pipeline schedule")
        if self.fsdp_enabled:
            self._check_fsdp_prerequisites()
        build_schedule = self._partition_pipeline_model()
        parts = self._prepare_local_model_parts()
        if self.fp8_enabled:
            self.apply_fp8_module_policy_to_model_parts()
            parts = list(self.model_parts)
        parts = [self.apply_activation_checkpointing(part) for part in parts]

        compiled = [self.compile_model(part) for part in parts]
        if self.fsdp_enabled:
            fsdp_kwargs = self.fsdp_kwargs()
            wrapped = [self.apply_fsdp(part, fsdp_kwargs) for part in compiled]
        else:
            wrapped = compiled

        if self.config.model_init.meta:
            wrapped = [
                (
                    self.materialize_model_values(part)
                    if any(t.is_meta for t in (*part.parameters(), *part.buffers()))
                    else part
                )
                for part in wrapped
            ]

        self.model_parts = wrapped
        self.model = wrapped[0]
        if build_schedule:
            self.pipeline_schedule = self.build_pipeline_schedule(wrapped[0] if len(wrapped) == 1 else wrapped)
        else:
            self.bind_pipeline_modules(wrapped)

        if self.fsdp_enabled:
            self._apply_fault_tolerance_all_reduce_hook()

    def compile_model(self, model: nn.Module) -> nn.Module:
        """Keep DDP visible to the pipeline schedule that owns gradient reduction."""
        if (
            self.pipeline_degree > 1
            and self.compiler.enabled
            and isinstance(model, nn.parallel.DistributedDataParallel)
        ):
            if self.config.compile.regions:
                super().compile_model(model.module)
            else:
                self.compiler.compile_modules((model.module,))
            return model
        return super().compile_model(model)

    def _check_fsdp_prerequisites(self) -> None:
        if fully_shard is None or FSDPModule is None:
            raise RuntimeError("cannot initialize ParallelRunner FSDP: torch.distributed.fsdp.fully_shard is required")
        if not torch.cuda.is_available():
            raise RuntimeError("ParallelRunner FSDP requires CUDA when WORLD_SIZE > 1")

    def _make_grad_scaler(self):
        if not self.fsdp_enabled:
            return super()._make_grad_scaler()
        parallel_fsdp.check()
        if ShardedGradScaler is None:
            raise RuntimeError("ParallelRunner FSDP fp16 requires torch.distributed.fsdp.ShardedGradScaler")
        return ShardedGradScaler()

    def _partition_pipeline_model(self) -> bool:
        """Partition before wrapping. Native stages must be built from the final modules."""
        if self.pipeline_schedule is not None or self.pipeline_degree <= 1 or self.pipeline_group is None:
            return False
        if self.model_parts and len(self.model_parts) != 1:
            raise ValueError(
                "cannot auto-materialize pipeline from multiple local model_parts; "
                "provide `pipeline_schedule` explicitly when pre-partitioning local stages"
            )
        stage_model = self.model_parts[0] if self.model_parts else self.model
        if stage_model is None:
            raise ValueError("cannot materialize pipeline: model is not initialized")
        stage_models = self.build_pipeline_model_parts(stage_model)
        self.model_parts = stage_models
        self.model = stage_models[0]
        stage_indices = self.pipeline_stage_indices()
        self.pipeline_has_first_stage = 0 in stage_indices
        self.pipeline_has_last_stage = self._pipeline_num_stages() - 1 in stage_indices
        return True

    def _pipeline_num_stages(self) -> int:
        pipeline_partitions = self.config.parallel.get("pipeline_partitions")
        if pipeline_partitions is not None:
            return len(pipeline_partitions)
        return self.pipeline_degree

    def pipeline_stage_indices(self, num_stages: int | None = None) -> tuple[int, ...]:
        """
        Return the pipeline stage indices owned by this rank.

        The default supports the common looped virtual-stage mapping used by
        interleaved schedules: rank `r` owns `r`, `r + pp_degree`, ...
        Override this method for mirrored, zero-bubble, or other custom local
        stage placement.
        """
        if num_stages is None:
            num_stages = self._pipeline_num_stages()
        if num_stages < self.pipeline_degree:
            raise ValueError(
                "pipeline num_stages must be at least pipeline_degree " f"({self.pipeline_degree}), got {num_stages}"
            )
        if num_stages % self.pipeline_degree != 0:
            raise ValueError(
                "pipeline num_stages must be divisible by pipeline_degree "
                f"({self.pipeline_degree}), got {num_stages}"
            )

        return tuple(range(self.pipeline_rank, num_stages, self.pipeline_degree))

    def build_pipeline_model_part(self, model: nn.Module) -> nn.Module:
        """
        Return the local pipeline model part for this pipeline rank.

        The default supports two user-facing contracts:

        - If the model defines `build_pipeline_model_part(...)`, delegate to it.
        - If `parallel.pipeline_partitions` is configured, extract those
          named modules for the current pipeline rank. Multiple FQNs become a
          simple `nn.Sequential` in the provided order.

        Complex graph partitioning should be implemented in the model hook or
        by overriding this method.
        """
        stage_index = self.pipeline_stage_indices()[0]
        module_fqns = self._pipeline_module_fqns_for_stage(stage_index)
        return self._build_pipeline_model_part(model, stage_index, self._pipeline_num_stages(), module_fqns)

    def build_pipeline_model_parts(self, model: nn.Module) -> list[nn.Module]:
        """
        Return all local pipeline model parts for this pipeline rank.

        Override this when a schedule maps multiple stages to each local rank
        and the default FQN/model-owned partitioning is not expressive enough.
        """
        stage_indices = self.pipeline_stage_indices()
        if len(stage_indices) == 1:
            return [self.build_pipeline_model_part(model)]

        build_part = getattr(model, "build_pipeline_model_part", None)
        has_fqn_partitions = self.config.parallel.get("pipeline_partitions") is not None
        if not callable(build_part) and not has_fqn_partitions:
            raise ValueError(
                "multiple local pipeline stages require `parallel.pipeline_partitions`, "
                "`model.build_pipeline_model_part(...)`, or an override of "
                "`ParallelRunner.build_pipeline_model_parts`"
            )

        num_stages = self._pipeline_num_stages()
        return [
            self._build_pipeline_model_part(
                model,
                stage_index,
                num_stages,
                self._pipeline_module_fqns_for_stage(stage_index),
            )
            for stage_index in stage_indices
        ]

    def _build_pipeline_model_part(
        self,
        model: nn.Module,
        stage_index: int,
        num_stages: int,
        module_fqns: tuple[str, ...] | None,
    ) -> nn.Module:
        build_part = getattr(model, "build_pipeline_model_part", None)
        if callable(build_part):
            part = build_part(
                stage_index=stage_index,
                num_stages=num_stages,
                module_fqns=module_fqns,
                parallel=self.parallel,
            )
            if part is None:
                return model
            if not isinstance(part, nn.Module):
                raise TypeError(
                    "model.build_pipeline_model_part(...) must return an nn.Module or None, "
                    f"got {type(part).__name__}"
                )
            return part

        if module_fqns is None:
            return model
        return self._build_pipeline_model_part_from_fqns(model, module_fqns)

    def _pipeline_module_fqns_for_stage(self, stage_index: int) -> tuple[str, ...] | None:
        pipeline_partitions = self.config.parallel.get("pipeline_partitions")
        if pipeline_partitions is None:
            return None
        if stage_index < 0 or stage_index >= len(pipeline_partitions):
            raise ValueError(
                "pipeline stage index is outside parallel.pipeline_partitions: "
                f"stage_index={stage_index}, num_stages={len(pipeline_partitions)}"
            )
        module_fqns = pipeline_partitions[stage_index]
        if isinstance(module_fqns, str):
            module_fqns = (module_fqns,)
        else:
            module_fqns = tuple(str(module_fqn) for module_fqn in module_fqns)
        if not module_fqns:
            raise ValueError(
                "parallel.pipeline_partitions entries must not be empty; "
                f"pipeline stage {stage_index} has no modules"
            )
        return module_fqns

    def _pipeline_module_fqns_for_rank(self) -> tuple[str, ...] | None:
        return self._pipeline_module_fqns_for_stage(self.pipeline_stage_indices()[0])

    def _build_pipeline_model_part_from_fqns(self, model: nn.Module, module_fqns: Sequence[str]) -> nn.Module:
        modules = dict(model.named_modules())
        if "" in module_fqns:
            raise ValueError("parallel.pipeline_partitions may not select the root module")
        missing = [module_fqn for module_fqn in module_fqns if module_fqn not in modules]
        if missing:
            raise ValueError(f"unknown pipeline module FQN(s): {missing}")
        if len(set(module_fqns)) != len(module_fqns):
            raise ValueError(f"duplicate pipeline module FQN(s): {list(module_fqns)}")
        if len(module_fqns) == 1:
            return modules[module_fqns[0]]
        return nn.Sequential(
            OrderedDict((module_fqn.replace(".", "_"), modules[module_fqn]) for module_fqn in module_fqns)
        )

    def _prepare_local_model_parts(self) -> list[nn.Module]:
        parts = self.model_parts if self.pipeline_schedule is not None or self.pipeline_degree > 1 else [self.model]
        parts = [
            (
                part
                if self.config.model_init.meta and any(t.is_meta for t in (*part.parameters(), *part.buffers()))
                else part.to(self.device)
            )
            for part in parts
        ]
        parts = [self.parallelize_model(part) for part in parts]
        self.model_parts = parts
        self.model = parts[0]
        return parts

    def _apply_fault_tolerance_all_reduce_hook(self) -> None:
        if self.fault_tolerance is None:
            return
        group = self.fault_tolerance.replicate_process_group
        if group is None:
            return

        def all_reduce_hook(output):
            dist.all_reduce(output, group=group, op=dist.ReduceOp.AVG)

        def apply_hook(module: nn.Module) -> None:
            set_all_reduce_hook = getattr(module, "set_all_reduce_hook", None)
            if callable(set_all_reduce_hook):
                set_all_reduce_hook(all_reduce_hook)

        for model in self.model_parts:
            model.apply(apply_hook)

    def _sync_fault_tolerant_gradients(self) -> None:
        """FSDP's all-reduce hook already reduces sharded gradients over FT."""

    def parallelize_model(self, model: nn.Module) -> nn.Module:
        """
        Apply model-specific tensor/context/expert parallel transforms.

        **Called when:** `_prepare_local_model_parts` materializes each local
        part, before compile and FSDP wrapping.

        Args:
            model: Local model part to transform.

        Returns:
            The transformed model. If the model defines
            `model.parallelize(parallel)`, that method may mutate in place and
            return `None`.

        Without FSDP, this hook also owns any replicated-parameter gradient
        synchronization. It may return DDP using an appropriate named domain
        from `parallel.group(...)`; model-parallel shards must not be reduced
        as though they were parameter replicas.

        Raises:
            TypeError: `model.parallelize` returns a non-module value.
            NotImplementedError: model-parallel axes are enabled but no
                transform hook is available.

        !!! danger "Do not"
            - Move the model to device here; the surrounding `materialize_model`
              flow handles device placement before this hook runs.
            - Compile or FSDP-wrap here; those happen after this hook.
        """
        parallelize = getattr(model, "parallelize", None)
        if callable(parallelize):
            parallelized = parallelize(self.parallel)
            if parallelized is None:
                return model
            if not isinstance(parallelized, nn.Module):
                raise TypeError(
                    "model.parallelize(parallel) must return an nn.Module or None, "
                    f"got {type(parallelized).__name__}"
                )
            return parallelized

        if self.model_parallel_degree > 1:
            axes = ", ".join(self.model_parallel_axes)
            raise NotImplementedError(
                f"parallel axes {axes} require model-specific parallelization. "
                "Implement `model.parallelize(parallel)` or override "
                "`ParallelRunner.parallelize_model`."
            )
        return model

    def fsdp_mesh(self):
        mesh = self.config.fsdp.get("mesh")
        if mesh is not None:
            return mesh
        if self.device_mesh is None:
            raise RuntimeError("cannot initialize ParallelRunner FSDP: device mesh is not initialized")

        if self.context_degree > 1:
            raise NotImplementedError(
                "ParallelRunner FSDP with context parallelism requires a flattened FSDP mesh; "
                "set fsdp.mesh explicitly or keep parallel.axes.context=1."
            )
        if self.replicate_degree > 1:
            return self.device_mesh["replicate", "shard"]
        return self.device_mesh["shard"]

    def build_mixed_precision_policy(self) -> object | None:
        policy = self.config.fsdp.get("mixed_precision_policy")
        if policy is None or isinstance(policy, MixedPrecisionPolicy):
            return policy
        if not isinstance(policy, Mapping):
            raise ValueError("fsdp.mixed_precision_policy must be a mapping or MixedPrecisionPolicy instance")
        kwargs = dict(policy)
        for key in ("param_dtype", "reduce_dtype", "output_dtype"):
            if key in kwargs:
                kwargs[key] = normalize_policy_dtype(kwargs[key])
        return MixedPrecisionPolicy(**kwargs)

    def build_offload_policy(self) -> object | None:
        policy = self.config.fsdp.get("offload_policy")
        if policy is None or isinstance(policy, CPUOffloadPolicy):
            return policy
        if not isinstance(policy, Mapping):
            raise ValueError("fsdp.offload_policy must be a mapping or CPUOffloadPolicy instance")
        return CPUOffloadPolicy(**policy)

    def model_init_device(self, model: nn.Module) -> torch.device:
        if (
            self.fsdp_enabled
            and CPUOffloadPolicy is not None
            and isinstance(self.build_offload_policy(), CPUOffloadPolicy)
        ):
            return torch.device("cpu")
        return super().model_init_device(model)

    def fsdp_kwargs(self) -> dict[str, Any]:
        return build_fsdp2_kwargs(
            config=self.config.fsdp,
            mesh=self.fsdp_mesh(),
            mixed_precision_policy=self.build_mixed_precision_policy(),
            offload_policy=self.build_offload_policy(),
            pipeline_enabled=self.pipeline_degree > 1,
        )

    def apply_fsdp(self, model: nn.Module, fsdp_kwargs: Mapping[str, Any]) -> nn.Module:
        """Apply configured FSDP2 wrapping to one local model part."""

        self.apply_fsdp_to_modules(model, fsdp_kwargs)
        root_kwargs = dict(fsdp_kwargs)
        root_reshard_after_forward = self.config.fsdp.get("root_reshard_after_forward")
        if root_reshard_after_forward is not None:
            root_kwargs["reshard_after_forward"] = normalize_reshard_after_forward(
                root_reshard_after_forward,
                pipeline_enabled=self.pipeline_degree > 1,
            )
        fully_shard(model, **root_kwargs)
        return model

    def apply_fsdp_to_modules(self, model: nn.Module, fsdp_kwargs: Mapping[str, Any]) -> tuple[nn.Module, ...]:
        """Shard explicitly configured submodules before sharding the root."""

        module_classes = self.config.fsdp.get("module_classes")
        if not module_classes:
            return ()

        matches = self.fsdp_modules(model, module_classes)
        if not matches:
            classes = ", ".join(str(module_class) for module_class in module_classes)
            raise ValueError(f"fsdp.module_classes matched no modules in {type(model).__qualname__}: {classes}")

        for module in matches:
            fully_shard(module, **fsdp_kwargs)
        return matches

    @staticmethod
    def fsdp_modules(model: nn.Module, module_classes: Sequence[str]) -> tuple[nn.Module, ...]:
        """Return matching child modules in child-before-parent FSDP order."""

        class_names = {str(module_class) for module_class in module_classes}
        matches: list[tuple[int, nn.Module]] = []
        for name, module in model.named_modules():
            if not name:
                continue
            module_type = type(module)
            qualified_name = f"{module_type.__module__}.{module_type.__qualname__}"
            if module_type.__name__ in class_names or qualified_name in class_names:
                matches.append((name.count("."), module))
        matches.sort(key=lambda item: item[0], reverse=True)
        return tuple(module for _depth, module in matches)

    def apply_activation_checkpointing(self, model: nn.Module) -> nn.Module:
        """
        Apply activation checkpointing to one local model part.

        **Called when:** `materialize_model` prepares each local part before
        compile/FSDP wrapping.

        Args:
            model: Local model part.

        Returns:
            Model part with activation checkpointing wrappers applied.

        **Side effects:** default wraps modules matching
        `config.activation_checkpoint.module_classes` when activation
        checkpointing is enabled. Overrides may mutate the module in place or
        return a wrapped module.

        !!! danger "Do not"
            - Change parameter ownership or shard layout here; FSDP has not
              wrapped the model yet.
            - Return a non-module value.
        """
        if not self.config.activation_checkpoint.enabled:
            return model

        requested = self.config.activation_checkpoint.regions
        if requested:
            if self.config.activation_checkpoint.module_classes:
                raise ValueError("choose activation_checkpoint.regions or module_classes")
            if isinstance(requested, str) or len(set(requested)) != len(requested):
                raise ValueError("activation_checkpoint.regions must contain distinct region names")
            from torch.utils.checkpoint import create_selective_checkpoint_contexts

            available = self.activation_checkpoint_regions(model)
            impl = self._activation_checkpoint_impl()
            for name in requested:
                if name not in available:
                    raise ValueError(f"unknown activation checkpoint region {name!r}; available: {tuple(available)}")
                path = available[name]
                module = model.get_submodule(path)
                policy = self.activation_checkpoint_policy(model, name)
                kwargs: dict[str, Any] = {"preserve_rng_state": self.config.activation_checkpoint.preserve_rng_state}
                if policy is not None:
                    if impl != CheckpointImpl.NO_REENTRANT:
                        raise ValueError("selective checkpoint policies require no_reentrant")
                    kwargs["context_fn"] = partial(create_selective_checkpoint_contexts, policy)
                wrapped = checkpoint_wrapper(module, checkpoint_impl=impl, **kwargs)
                if path:
                    model.set_submodule(path, wrapped)
                else:
                    model = wrapped
            return model

        module_classes = self.config.activation_checkpoint.module_classes
        if not module_classes:
            raise ValueError(
                "activation_checkpoint.enabled=True requires "
                "activation_checkpoint.module_classes or an overridden apply_activation_checkpointing()."
            )
        class_names = {str(name) for name in module_classes}

        def check_fn(module: nn.Module) -> bool:
            module_type = type(module)
            qualified_name = f"{module_type.__module__}.{module_type.__qualname__}"
            return module_type.__name__ in class_names or qualified_name in class_names

        wrapper = partial(
            checkpoint_wrapper,
            checkpoint_impl=self._activation_checkpoint_impl(),
            preserve_rng_state=self.config.activation_checkpoint.preserve_rng_state,
        )
        apply_torch_activation_checkpointing(model, checkpoint_wrapper_fn=wrapper, check_fn=check_fn)
        return model

    def activation_checkpoint_regions(self, model: nn.Module) -> Mapping[str, str]:
        r"""Resolve model-owned names to module FQNs before wrapping.

        Override this or implement ``model.activation_checkpoint_regions()``.
        An empty FQN selects the model itself.
        """
        regions = getattr(model, "activation_checkpoint_regions", None)
        return regions() if callable(regions) else {}

    def activation_checkpoint_policy(self, model: nn.Module, name: str):
        r"""Return a native selective-checkpoint policy or op list, or None.

        ``model.activation_checkpoint_policy(name)`` may choose expensive ops
        to retain while recomputing the remaining work in that named region.
        """
        policy = getattr(model, "activation_checkpoint_policy", None)
        return policy(name) if callable(policy) else None

    def _activation_checkpoint_impl(self):
        impl = str(self.config.activation_checkpoint.checkpoint_impl).strip().lower().replace("-", "_")
        aliases = {
            "no_reentrant": CheckpointImpl.NO_REENTRANT,
            "non_reentrant": CheckpointImpl.NO_REENTRANT,
            "reentrant": CheckpointImpl.REENTRANT,
        }
        if impl not in aliases:
            raise ValueError(
                "invalid activation_checkpoint.checkpoint_impl: "
                f"{self.config.activation_checkpoint.checkpoint_impl!r}. Expected 'no_reentrant' or 'reentrant'."
            )
        return aliases[impl]

    def bind_pipeline_modules(self, modules: Sequence[nn.Module]) -> None:
        if self.pipeline_schedule is None:
            return

        stages = getattr(self.pipeline_schedule, "stages", None)
        if stages is None:
            stage = getattr(self.pipeline_schedule, "stage", None)
            if stage is not None and modules:
                stage.module = modules[0]
                return
            if hasattr(self.pipeline_schedule, "module") and modules:
                self.pipeline_schedule.module = modules[0]
            return

        for stage, module in zip(stages, modules):
            if hasattr(stage, "module"):
                stage.module = module

    def iter_optimizer_named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        if not self.model_parts:
            yield from super().iter_optimizer_named_parameters()
            return
        # named_parameters deduplicates within a part. Tied weights can also
        # appear in more than one local pipeline part.
        seen = set()
        for index, part in enumerate(self.model_parts):
            prefix = f"part{index}" if len(self.model_parts) > 1 else ""
            for name, parameter in part.named_parameters(prefix=prefix):
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield name, parameter

    def _train_no_sync_targets(self) -> tuple[nn.Module, ...]:
        fsdp_parts: list[nn.Module] = [
            module for module in (self.model_parts or []) if FSDPModule is not None and isinstance(module, FSDPModule)
        ]
        if self.model is not None and not fsdp_parts and FSDPModule is not None and isinstance(self.model, FSDPModule):
            fsdp_parts = [self.model]
        if fsdp_parts:
            return tuple(fsdp_parts)
        return super()._train_no_sync_targets()

    def _gradient_clipping_group(self):
        if self.pipeline_degree > 1 and dist.is_available() and dist.is_initialized():
            return self.pipeline_group
        return None

    @property
    def loss_parallel_enabled(self) -> bool:
        configured = self.config.parallel.get("loss_parallel")
        if configured is None:
            return self.tensor_degree > 1
        enabled = bool(configured)
        if enabled and self.tensor_degree <= 1:
            raise ValueError("parallel.loss_parallel=True requires parallel.axes.tensor > 1")
        return enabled

    @contextmanager
    def loss_parallel_context(self):
        if not self.loss_parallel_enabled:
            yield
            return

        tensor_parallel_runtime.check()
        with torch_loss_parallel():
            yield

    @contextmanager
    def infer_context(self):
        with super().infer_context(), self.loss_parallel_context():
            yield

    def _resolve_pipeline_microbatches(self) -> int:
        configured = self.config.parallel.get("pipeline_microbatches")
        if configured is not None:
            microbatches = int(configured)
            if microbatches <= 0:
                raise ValueError(
                    f"invalid parallel.pipeline_microbatches: expected a positive integer, got {configured}"
                )
            return microbatches

        microbatch_size = int(self.config.parallel.get("pipeline_microbatch_size", 1))
        if microbatch_size <= 0:
            raise ValueError(
                f"invalid parallel.pipeline_microbatch_size: expected a positive integer, got {microbatch_size}"
            )

        try:
            batch_size = int(self.batch_size)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "cannot infer pipeline microbatch count: set `parallel.pipeline_microbatches` "
                "or provide `dataloader.batch_size`."
            ) from exc

        if batch_size <= 0:
            raise ValueError(f"invalid batch size: expected a positive integer, got {batch_size}")
        if batch_size % microbatch_size != 0:
            raise ValueError(
                f"batch size ({batch_size}) must be divisible by parallel.pipeline_microbatch_size ({microbatch_size})"
            )

        microbatches = batch_size // microbatch_size
        if microbatches < self.pipeline_degree:
            warn(
                f"pipeline_microbatches ({microbatches}) is less than pipeline_degree ({self.pipeline_degree}); "
                "pipeline utilization may be suboptimal.",
                RuntimeWarning,
                stacklevel=2,
            )
        return microbatches

    def _observe_scalar_step(self) -> bool:
        return type(self).train_step is not ParallelRunner.train_step

    @contextmanager
    def _loss_batch(self, data: Any) -> Iterator[LossBatch]:
        if self.pipeline_schedule is None:
            with super()._loss_batch(data) as batch:
                yield batch
        else:
            # Only the stage owning the target can interpret batch metadata.
            # Other stages may have nothing but a step placeholder.
            self._current_batch = LossBatch(None)
            try:
                yield self._current_batch
            finally:
                self._current_batch = None

    def _pipeline_loss(self, pred: Any, target: Any) -> torch.Tensor:
        terms = self.compute_loss(pred, target)
        if terms is None:
            raise ValueError("cannot compute pipeline loss: criterion did not produce a loss")
        if self._pipeline_loss_weighting is None:
            return terms.value()

        numerator, denominator, active = terms
        weight = self._pipeline_batch_normalizer
        if isinstance(terms, LocalMean) and weight is not None and isinstance(target, torch.Tensor) and target.ndim:
            # An explicitly weighted scalar batch mean may have uneven chunks.
            denominator = target.size(0)
            numerator = numerator * denominator
        if isinstance(denominator, torch.Tensor):
            denominator = denominator.detach()
        # Do not run a discarded criterion's VJP. A zero upstream derivative
        # still produces NaNs through e.g. division by a zero mask count.
        enabled = weight != 0 and bool(active)
        self._pipeline_weights.append((denominator, enabled))
        if not enabled:
            if not isinstance(pred, torch.Tensor):
                raise TypeError("inactive pipeline losses require a tensor prediction")
            numerator = pred.real.reshape(-1)[:0].sum()
        elif denominator is not None and self._pipeline_prescale != 1:
            numerator = numerator * self._pipeline_prescale
        if self._pipeline_loss_weighting == "train" and self.grad_scaler is not None:
            return self.grad_scaler.scale(numerator)
        return numerator

    def _prepare_pipeline_loss_normalization(self, weight: float | None, target: Any) -> None:
        self._pipeline_weights: list[tuple[torch.Tensor | float | None, bool]] = []
        self._pipeline_loss_reduction = "mean"
        self._pipeline_batch_normalizer = weight
        self._pipeline_prescale = 1.0
        if weight and self._pipeline_loss_weighting == "train" and self._loss_normalizer_sync_divisor() > 1:
            # Native DDP/FSDP stages reduce gradients inside schedule.step().
            # Apply the known part of a replica-specific weight before that
            # reduction. The actual contributions determine the final scale.
            self._pipeline_prescale = weight / (self._tensor_loss_normalizer(target) or 1.0)

    def _finish_pipeline_loss_normalization(self, losses: list[torch.Tensor]) -> float:
        # Schedules also invoke loss_fn for metadata inference. Only the last
        # len(losses) callbacks belong to this batch.
        chunks = self._pipeline_weights[-len(losses) :] if losses else []
        self._pipeline_weights.clear()
        weight = self._pipeline_batch_normalizer
        present = self.pipeline_has_last_stage and bool(losses)
        active = present and (not chunks or any(flag for _, flag in chunks)) and weight != 0
        summed = active and (not chunks or any(count is None and flag for count, flag in chunks))
        mean = active and any(count is not None and flag for count, flag in chunks)
        invalid = weight is not None and (not math.isfinite(weight) or weight < 0)
        natural = 0.0
        for count, flag in chunks:
            if count is not None:
                value = float(count)
                invalid |= not math.isfinite(value) or value < 0
                if flag:
                    natural += value
        invalid |= not math.isfinite(natural)
        divisor = natural if mean else float(active)
        scale = 1.0
        if weight is not None and active and not invalid:
            if mean:
                scale = weight / (natural or 1.0) / self._pipeline_prescale
            if summed and not mean:
                summed, mean = False, True
            divisor = weight
        default_sum = present and weight is None and all(count is None for count, _ in chunks)

        if self.pipeline_group is not None and self.pipeline_degree > 1 and dist.is_initialized():
            coordinates = dict(self.topology.ranks)
            coordinates["pipeline"] = self.pipeline_degree - 1
            source_rank = self.topology.rank_from_coordinates(coordinates)
            payload = torch.tensor(
                (present, active, invalid, summed, mean, default_sum, divisor, scale),
                dtype=torch.float64,
                device=self.all_reduce_device(),
            )
            dist.broadcast(payload, src=source_rank, group=self.pipeline_group)
            present, active, invalid, summed, mean, default_sum, divisor, scale = payload.tolist()

        training = self._pipeline_loss_weighting == "train"
        if self._loss_normalizer_sync_divisor() > 1:
            # A rank-specific correction after the native reducer has run
            # would silently give different updates to replicated parameters.
            vote = torch.tensor(
                (invalid, mean, summed, default_sum, scale if active else 0, -scale if active else -math.inf),
                device=self.all_reduce_device(),
                dtype=torch.float64,
            )
            self.all_reduce(vote, domain="loss", op=dist.ReduceOp.MAX)
            invalid, mean, summed, default_sum, high, low = vote.tolist()
            if training and (mean or summed) and not invalid:
                if not math.isclose(high, -low, rel_tol=1e-12):
                    raise ValueError("cannot rescale reduced pipeline gradients differently across replicas")
                scale = high
        if invalid:
            raise ValueError("loss normalizer must be finite and nonnegative")
        if mean and summed:
            raise ValueError("pipeline loss reduction changed between microbatches or replicas")
        self._pipeline_loss_reduction = "sum" if summed or (not mean and default_sum) else "mean"
        self._pipeline_loss_divisor_local = divisor
        if training and present:
            mode = "sum" if summed else "weighted" if mean else None
            self._record_loss_weight(None if summed else divisor, active=bool(active), mode=mode)
        return scale

    def _loss_for_reporting(self, loss: torch.Tensor | None, normalizer: float | None, data: Any):
        if self.pipeline_schedule is not None:
            self._loss_reporting_reduction = self._pipeline_loss_reduction
            # All pipeline ranks enter meter collectives in the same key order;
            # only last-stage reporters add a nonzero observation weight.
            self.meters.loss.update(0.0, n=0)
            return loss
        return super()._loss_for_reporting(loss, normalizer, data)

    def _loss_totals(self, loss: torch.Tensor, loss_n: float | None) -> tuple[torch.Tensor, float]:
        # A last-stage loader may yield only step placeholders. Use the
        # denominator of the actual supervised batch received by the stage.
        if (
            self.pipeline_schedule is not None
            and self.pipeline_has_last_stage
            and loss_n != 0
            and hasattr(self, "_pipeline_loss_reduction")
        ):
            loss_n = self._pipeline_loss_divisor_local
        return super()._loss_totals(loss, loss_n)

    def _sum_loss_for_reporting(self, loss: torch.Tensor) -> torch.Tensor:
        self.all_reduce(loss, domain="loss", op=dist.ReduceOp.SUM)
        if self.pipeline_degree > 1 and self.pipeline_group is not None and dist.is_initialized():
            coordinates = dict(self.topology.ranks)
            coordinates["pipeline"] = self.pipeline_degree - 1
            source_rank = self.topology.rank_from_coordinates(coordinates)
            dist.broadcast(loss, src=source_rank, group=self.pipeline_group)
        return loss

    def build_pipeline_schedule(self, stage_model: nn.Module | Sequence[nn.Module]) -> Any:
        """
        Build the PyTorch pipeline schedule for this rank.

        **Called when:** `materialize_model` sees `pipeline_degree > 1` and no
        explicit `pipeline_schedule` is already bound.

        Args:
            stage_model: Local stage module for this pipeline rank, or all
                local stage modules for an interleaved/multi-stage schedule.

        Returns:
            A PyTorch pipeline schedule instance.

        Raises:
            ValueError: pipeline microbatch count cannot be inferred or is
                inconsistent with batch size.

        **Side effects:** constructs stages from the materialized local parts
        after compile/FSDP wrapping.

        !!! danger "Do not"
            - Set `scale_grads=True`; DanLing owns gradient/loss scaling.
            - Build the optimizer here.
        """
        loss_fn = self._pipeline_loss if self.has_objective else None
        schedule = self._build_pipeline_schedule(stage_model, loss_fn=loss_fn)
        self._supervised_schedule = schedule if loss_fn is not None else None
        self._inference_schedule = None
        return schedule

    def _build_pipeline_schedule(self, stage_model: nn.Module | Sequence[nn.Module], *, loss_fn) -> Any:
        pipeline.check()
        schedule_name = str(self.config.parallel.get("pipeline_schedule", "1F1B")).strip() or "1F1B"
        n_microbatches = self._resolve_pipeline_microbatches()
        schedule_class = get_schedule_class(schedule_name)
        stage_models = [stage_model] if isinstance(stage_model, nn.Module) else list(stage_model)
        num_stages = self._pipeline_num_stages()
        stage_indices = self.pipeline_stage_indices(num_stages)
        if len(stage_models) != len(stage_indices):
            raise ValueError(
                "pipeline stage model count must match local pipeline stage indices: "
                f"{len(stage_models)} != {len(stage_indices)}"
            )
        stages = [
            (_DDPPipelineStage if isinstance(module, nn.parallel.DistributedDataParallel) else PipelineStage)(
                module,
                stage_index=stage_index,
                num_stages=num_stages,
                device=self.device,
                group=self.pipeline_group,
            )
            for module, stage_index in zip(stage_models, stage_indices)
        ]

        # Default to non-interleaved 1F1B for pipeline schedules until
        # pytorch/pytorch#164756 is addressed upstream, then we can migrate the
        # default to Interleaved1F1B.
        multi_stage = issubclass(schedule_class, PipelineScheduleMulti)
        if not multi_stage and len(stages) != 1:
            raise ValueError(
                f"pipeline schedule {schedule_name!r} accepts one local stage, got {len(stages)}; "
                "choose an interleaved/multi-stage schedule or override `build_pipeline_schedule`."
            )
        return schedule_class(
            stages if multi_stage else stages[0],
            n_microbatches=n_microbatches,
            loss_fn=loss_fn,
            scale_grads=False,
        )

    def _data_parallel_info(self) -> tuple[int, int]:
        return self.data_degree, self.data_rank

    def build_dataloaders(self) -> None:
        """Track only loaders we build, including splits added after initialization."""
        existing = set(self.dataloaders)
        super().build_dataloaders()
        self._managed_loaders.update(loader for key, loader in self.dataloaders.items() if key not in existing)

    def build_evaluation_dataloader(self, split: str):
        """Preserve ownership when validation starts from a fresh loader."""
        source = self.dataloaders.get(split)
        loader = super().build_evaluation_dataloader(split)
        if type(source) is StatefulDataLoader and source in self._managed_loaders:
            self._managed_loaders.add(loader)
        return loader

    def set_seed(self, seed: int | None = None, bias: int | bool | None = None) -> int:
        if bias is None:
            if self.fault_tolerance is not None:
                _, bias = self.fault_tolerance.data_parallel_info(self.data_degree, self.data_rank)
            else:
                bias = self.data_rank
        return super().set_seed(seed=seed, bias=bias)

    def _reduce_degree(self, domain: str = "data") -> int:
        degree = max(self.topology.domain_degree(domain), 1)
        if domain in self._fault_tolerance_reduced_domains and self.fault_tolerance is not None:
            group = self.fault_tolerance.replicate_process_group
            if group is not None and dist.is_available() and dist.is_initialized():
                degree *= max(int(dist.get_world_size(group=group)), 1)
        return degree

    def all_reduce(self, tensor: torch.Tensor, *, domain: str = "data", op=dist.ReduceOp.SUM) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            return tensor
        if self.topology.domain_degree(domain) > 1:
            self.parallel.all_reduce(tensor, domain=domain, op=op)
        group = (
            self.fault_tolerance.replicate_process_group
            if domain in self._fault_tolerance_reduced_domains and self.fault_tolerance is not None
            else None
        )
        if group is not None:
            dist.all_reduce(tensor, op=op, group=group)
        return tensor

    def _sync_optimizer_skip_decision(self, should_skip: bool) -> bool:
        if not (dist.is_available() and dist.is_initialized()):
            return should_skip
        payload = torch.tensor(float(should_skip), device=self.all_reduce_device())
        self.all_reduce(payload, domain="optimizer", op=dist.ReduceOp.MAX)
        return payload.item() > 0

    def reduce(self, tensor):
        tensor = _local_reduction_tensor(tensor)
        degree = self._reduce_degree("data")
        if degree <= 1 or not (dist.is_available() and dist.is_initialized()):
            return tensor
        original_device = tensor.device
        payload_device = self.all_reduce_device()
        payload = tensor if original_device == payload_device else tensor.to(payload_device)
        self.all_reduce(payload)
        payload = payload / degree
        if payload.device != original_device:
            payload = payload.to(original_device)
        return payload

    def reduce_loss_for_logging(self, loss: torch.Tensor | None, loss_n: float | None) -> torch.Tensor | None:
        summed = getattr(self, "_loss_reporting_reduction", None) == "sum"
        if self.pipeline_schedule is None:
            if loss is None:
                return None
            total, normalizer = self._loss_totals(loss, loss_n)
            payload_device = self.all_reduce_device()
            payload = torch.stack(
                (
                    total.to(device=payload_device),
                    torch.tensor(normalizer, dtype=torch.float64, device=payload_device),
                )
            )
            self.all_reduce(payload, domain="loss", op=dist.ReduceOp.SUM)
            if payload[1].item() <= 0:
                return None
            return payload[0] if summed else payload[0] / payload[1]
        if not (dist.is_available() and dist.is_initialized()):
            return super().reduce_loss_for_logging(loss, loss_n)
        payload = torch.zeros((3,), dtype=torch.float64, device=self.device)
        is_reporter = self.pipeline_has_last_stage and self.tensor_rank == 0
        if is_reporter:
            if loss is not None:
                total, normalizer = self._loss_totals(loss, loss_n)
                payload[0] = total
                payload[1] = normalizer
                payload[2] = 1.0
            self.all_reduce(payload, domain="loss")

        source_rank = self.topology.rank_from_coordinates({"pipeline": self.pipeline_degree - 1, "tensor": 0})
        dist.broadcast(payload, src=source_rank)
        if payload[2].item() <= 0 or payload[1].item() <= 0:
            return None
        return payload[0] if summed else payload[0] / payload[1]

    @property
    def reports_batch_telemetry(self) -> bool:
        return self.pipeline_has_first_stage and self.tensor_rank == 0

    def _loss_normalizer_sync_divisor(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return max(self._reduce_degree("loss"), 1)
        return 1

    def _reduce_loss_normalizer_total(self, local_total: float) -> float:
        if self._loss_normalizer_sync_divisor() <= 1:
            return local_total
        if not (dist.is_available() and dist.is_initialized()):
            return local_total

        device = self.all_reduce_device()
        total_tensor = torch.tensor(local_total, dtype=torch.float64, device=device)
        self.all_reduce(total_tensor, domain="loss", op=dist.ReduceOp.SUM)
        return float(total_tensor.item())

    def _loop_batches(self, loader: Any):
        if self.pipeline_schedule is None or self.pipeline_group is None:
            return super()._loop_batches(loader)
        # Stage-local loaders can differ. Agree on the stream protocol only
        # when all stages open a loop, never on individual mapping lookups.
        streaming = isinstance(getattr(loader, "dataset", None), utils.data.IterableDataset)
        vote = torch.tensor(streaming, device=self.all_reduce_device(), dtype=torch.uint8)
        dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=self.pipeline_group)
        if not vote.item() or isinstance(loader, _PipelineStreamLoader):
            return super()._loop_batches(loader)
        source = None if isinstance(loader, StepProxyLoader) else iter(loader)
        return _PipelineStreamLoader.batches(self, source)

    def _use_step_only_loader(self, loader: Any) -> bool:
        return (
            self.pipeline_schedule is not None
            and not self.pipeline_has_first_stage
            and (
                not self.pipeline_has_last_stage
                or (type(loader) is StatefulDataLoader and loader in self._managed_loaders)
            )
        )

    def _pipeline_batch_weight(self, data: Any) -> float | None:
        # The reporting stage receives supervision, not the input stage's loader batch.
        if self._current_batch is not None and self._current_batch.weight == 0:
            return 0.0
        if data is None:
            return None
        try:
            weight = self._get_loss_normalizer(data)
            return None if weight is None else float(weight)
        except ValueError:
            # Propagate invalid metadata to the shared validation point.
            # Raising here would strand peers in the supervision receive.
            return math.nan

    def _pipeline_supervision(self, data: Any, target: Any) -> tuple[float | None, Any]:
        """Relay each target with the weight resolved by its owner."""
        group = self.pipeline_group
        if group is None or self.pipeline_has_first_stage == self.pipeline_has_last_stage:
            return self._pipeline_batch_weight(data), target
        device = self.all_reduce_device()
        if self.pipeline_has_first_stage:
            last = self.pipeline_degree - 1
            weight = self._pipeline_batch_weight(data) if target is not None else None
            batch: dict[str, Any] = {"loss_normalizer": weight}
            dense = type(target) is torch.Tensor and target.layout == torch.strided
            if dense:
                batch["tensor"] = (target.shape, target.dtype)
            else:
                batch["target"] = to_device(target, torch.device("cpu"))
            dist.send_object_list([batch], group=group, group_dst=last)
            if dense:
                dist.send(target.detach().to(device).contiguous(), group=group, group_dst=last)
            return None, None

        received: list[Any] = [None]
        dist.recv_object_list(received, group=group, group_src=0)
        batch = received[0]
        if "tensor" in batch:
            shape, dtype = batch.pop("tensor")
            batch["target"] = torch.empty(shape, dtype=dtype, device=device)
            dist.recv(batch["target"], group=group, group_src=0)
        if batch["target"] is None:
            return self._pipeline_batch_weight(data), target
        return batch["loss_normalizer"], batch["target"]

    def _prepare_pipeline_batch(self, data: Any, *, supervised: bool = True) -> tuple[Any | None, Any | None]:
        if self.pipeline_has_first_stage and data is None:
            raise ValueError("cannot run pipeline stage: first stage requires dataloader inputs")
        if isinstance(data, Mapping):
            inputs = data["input"] if self.pipeline_has_first_stage else None
            target = data.get("target")
        elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            inputs = data[0] if self.pipeline_has_first_stage else None
            target = data[1] if len(data) > 1 else None
        else:
            inputs = data if self.pipeline_has_first_stage else None
            target = None
        if not supervised:
            return self.to_device(inputs), None

        weight, target = self._pipeline_supervision(data, target)
        target = self.to_device(target) if self.pipeline_has_last_stage else None
        self._prepare_pipeline_loss_normalization(weight, target)
        return self.to_device(inputs), target

    def _pipeline_loss_value(self, losses: list[torch.Tensor], scale: float) -> torch.Tensor | None:
        if not (self.pipeline_has_last_stage and losses):
            return None
        loss = torch.stack(losses).sum() * scale
        if getattr(self, "_pipeline_backward_scaled", False) and self.grad_scaler is not None:
            loss = loss / self.grad_scaler.get_scale()
        if getattr(self, "_pipeline_loss_reduction", None) == "sum":
            return loss
        if self._pipeline_loss_divisor_local > 0:
            loss = loss / self._pipeline_loss_divisor_local
        return loss

    def _run_pipeline_schedule(self, data: Any, *, training: bool) -> torch.Tensor | None:
        self._pipeline_loss_weighting = "train" if training else "eval"
        losses: list[torch.Tensor] = []
        previous = {}
        try:
            inputs, target = self._prepare_pipeline_batch(data)
            # The scale of this batch is only known after all of its
            # microbatches. Keep earlier accumulated gradients untouched.
            if training and self.accum_steps > 1:
                # Clearing .grad does not release DDP's bucket. Its next
                # reduction can overwrite views from the previous batch.
                bucket_views = any(
                    isinstance(part, nn.parallel.DistributedDataParallel) and part.gradient_as_bucket_view
                    for part in self.model_parts
                )
                for parameter in self.iter_optimizer_parameters():
                    if parameter.grad is None:
                        continue
                    previous[parameter] = parameter.grad.clone() if bucket_views else parameter.grad
                    parameter.grad = None
            assert self.pipeline_schedule is not None
            run = self.pipeline_schedule.step if training else self.pipeline_schedule.eval
            args = (inputs,) if self.pipeline_has_first_stage else ()
            run(*args, target=target, losses=losses)
            scale = self._finish_pipeline_loss_normalization(losses)
            if training:
                self._scale_optimizer_gradients(scale)
            return self._pipeline_loss_value(losses, scale)
        except Exception:
            if training:
                self._zero_optimizer_grad()
            raise
        finally:
            for parameter, gradient in previous.items():
                if parameter.grad is None:
                    parameter.grad = gradient
                else:
                    parameter.grad.add_(gradient)
            self._pipeline_loss_weighting = None

    @contextmanager
    def train_context(self):
        if self.pipeline_schedule is None:
            with super().train_context():
                yield
            return

        with self._train_step_context(no_sync_targets=self._train_no_sync_targets()):
            yield

    def train_step(self, data: Any) -> tuple[Any, torch.Tensor | None]:
        """
        Run one training micro-step for plain or pipeline-parallel execution.

        Non-pipeline configurations delegate to `TorchRunner.train_step`.
        Pipeline configurations call the schedule, compute loss only on last
        stages, synchronize accumulation normalization across the pipeline, and
        then delegate optimizer-boundary handling to `step()`.

        **Called when:** `train_epoch`/`train_steps` consume one micro-batch.

        Args:
            data: Micro-batch from the first stage. Other pipeline stages
                may receive `None` through `StepProxyLoader`.

        Returns:
            `(None, loss)` for pipeline mode, where `loss` is present only on
            ranks that can report last-stage loss. Non-pipeline mode returns
            the TorchRunner result.

        !!! danger "Do not"
            - Call the optimizer directly; use `step()`.
            - Update metrics from pipeline mode here; pipeline schedule outputs
              are not a normal full-batch prediction.
            - Manually divide gradients by pipeline microbatch count.
        """
        if self.pipeline_schedule is None:
            return super().train_step(data)
        if self.skip_nonfinite_loss:
            raise NotImplementedError("skip_nonfinite_loss is not supported by pipeline schedules")

        with self.train_context():
            self._pipeline_backward_scaled = self.grad_scaler is not None
            if self.grad_scaler is not None:
                # Only last stages own a loss, but every optimizer must unscale
                # incoming scaled activation gradients with initialized state.
                self.grad_scaler.scale(torch.zeros((), device=self.device))
            loss = self._run_pipeline_schedule(data, training=True)
            self.step()
        return None, loss

    def evaluate_step(self, data: Any) -> tuple[Any, torch.Tensor | None]:
        """
        Run one evaluation micro-step for plain or pipeline execution.

        Non-pipeline configurations delegate to `TorchRunner.evaluate_step`.
        Pipeline configurations call the schedule in eval mode and report
        normalized loss from last-stage ranks.

        **Called when:** `evaluate_epoch`/`evaluate_steps` consume one
        micro-batch under inference mode.

        Args:
            data: Micro-batch from the first stage. Other pipeline stages
                may receive `None`.

        Returns:
            `(None, loss)` for pipeline mode. Non-pipeline mode returns the
            TorchRunner result.

        !!! danger "Do not"
            - Call backward or step.
            - Assume every rank has targets; only last-stage ranks need them.
        """
        if self.pipeline_schedule is None:
            return super().evaluate_step(data)

        with self.infer_context():
            self._pipeline_backward_scaled = False
            loss = self._run_pipeline_schedule(data, training=False)
        return None, loss

    @staticmethod
    def _normalize_infer_output(pred: Any) -> list[float]:
        if pred is None:
            return []
        if torch.is_tensor(pred):
            values = pred.detach().reshape(-1).cpu().tolist()
            if isinstance(values, list):
                return [float(value) for value in values]
            return [float(values)]
        if isinstance(pred, Mapping):
            mapped_values: list[float] = []
            for value in pred.values():
                mapped_values.extend(ParallelRunner._normalize_infer_output(value))
            return mapped_values
        if isinstance(pred, Sequence) and not isinstance(pred, (str, bytes)):
            seq_values: list[float] = []
            for value in pred:
                seq_values.extend(ParallelRunner._normalize_infer_output(value))
            return seq_values
        if isinstance(pred, (bool, int, float)):
            return [float(pred)]
        raise ValueError(
            "cannot normalize pipeline infer output: unsupported type "
            f"{type(pred).__name__}; override ParallelRunner.infer_step for custom formats"
        )

    @torch.inference_mode()
    def infer_step(self, data: Any) -> list[float]:
        """
        Run one inference micro-step for plain or pipeline execution.

        Non-pipeline configurations delegate to `TorchRunner.infer_step`.
        Pipeline configurations call the schedule in eval mode and normalize
        whatever the schedule returns into a flat list of floats.

        Args:
            data: Micro-batch on first-stage ranks; `None` on non-first stages
                that only participate in pipeline communication.

        Returns:
            Flat list of numeric predictions. Non-output ranks may return an
            empty list.

        Raises:
            ValueError: pipeline output cannot be normalized into floats.
        """
        if self.pipeline_schedule is None:
            return super().infer_step(data)

        with self.infer_context():
            inputs, _ = self._prepare_pipeline_batch(data, supervised=False)
            schedule = self.pipeline_schedule
            if schedule is self._supervised_schedule:
                # PyTorch eval() disables backward but still calls the loss.
                # Share model parameters, keeping inference buffers separate.
                if self._inference_schedule is None:
                    self._inference_schedule = self._build_pipeline_schedule(self.model_parts, loss_fn=None)
                schedule = self._inference_schedule
            if self.pipeline_has_first_stage:
                pred = schedule.eval(inputs)
            else:
                pred = schedule.eval()
        return self._normalize_infer_output(pred)

    def _iter_infer_batches(self, loader, *, steps, total, split):
        if self.pipeline_schedule is not None:
            if self.pipeline_group is not None:
                # Only the input stage reads data. Relay early EOF to every stage.
                if not isinstance(loader, _PipelineStreamLoader):
                    loader = _PipelineStreamLoader(self, loader)
            elif not self.pipeline_has_first_stage:
                if total is None:
                    raise ValueError("infer for non-first pipeline stages requires `steps` for unsized loaders")
                loader = repeat(None, total)
        return super()._iter_infer_batches(loader, steps=steps, total=total, split=split)

    def _gather_infer_predictions(self, loader, output, indices):
        if self.pipeline_schedule is not None:
            # Only output stages own predictions, which can span multiple rows per sample.
            return output
        return super()._gather_infer_predictions(loader, output, indices)

    def _export_checkpoint_metadata(self, cls: type = dict) -> Mapping[str, Any]:
        state = cls({"parallel": cls({"axes": cls(self.parallel_axes_state(dict))})})
        if self.fsdp_enabled:
            state["fsdp"] = cls(
                {
                    "mode": self.fsdp_mode,
                    "data_degree": self.data_degree,
                    "shard_degree": self.shard_degree,
                    "replicate_degree": self.replicate_degree,
                    "context_degree": self.context_degree,
                }
            )
        return state

    def _export_checkpoint_components(self, cls: type = dict) -> Mapping[str, Any]:
        state = cls()
        state["ema"] = self.ema.state_dict() if self.ema else None
        state["grad_scaler"] = self.grad_scaler.state_dict() if self.grad_scaler is not None else None
        state["scheduler"] = self.scheduler.state_dict() if self.scheduler else None
        model_state_dict, optim_state_dict = self.checkpoint_manager.export_model_optimizer_state(
            model=self._checkpoint_model(),
            optimizer=self.optimizer,
            options_cls=StateDictOptions,
            strict=True,
        )
        state["model"] = model_state_dict
        state["optimizer"] = optim_state_dict if self.optimizer is not None else None
        return state

    def _checkpoint_model(self) -> nn.Module:
        """Give every pipeline part a global FQN before DCP deduplicates keys."""
        if len(self.model_parts) == 1 and self.pipeline_degree == 1:
            return self.model_parts[0]
        if self.pipeline_degree == 1:
            indices = tuple(range(len(self.model_parts)))
        else:
            stages = getattr(self.pipeline_schedule, "stages", None)
            if stages is None:
                stage = getattr(self.pipeline_schedule, "stage", None)
                stages = () if stage is None else (stage,)
            if len(stages) == len(self.model_parts) and all(hasattr(stage, "stage_index") for stage in stages):
                indices = tuple(int(stage.stage_index) for stage in stages)
            else:
                indices = self.pipeline_stage_indices()
            if len(indices) != len(self.model_parts):
                raise ValueError(
                    "cannot checkpoint pipeline parts without global stage identities: "
                    f"{len(self.model_parts)} local parts but stage indices are {indices}; "
                    "configure pipeline_partitions or expose stage_index on the schedule stages"
                )
        return nn.ModuleDict({f"stage_{index}": self.unwrap(model) for index, model in zip(indices, self.model_parts)})

    def _restore_model_checkpoint(
        self, state_dict: Mapping[str, Any] | list[Mapping[str, Any]], *args, **kwargs
    ) -> None:
        if isinstance(state_dict, list):
            state_dicts = state_dict
            if len(state_dicts) != len(self.model_parts):
                raise ValueError(
                    "cannot load parallel checkpoint: model_parts count mismatch: "
                    f"expected {len(self.model_parts)}, got {len(state_dicts)}"
                )
            for model, model_state_dict in zip(self.model_parts, state_dicts):
                self.unwrap(model).load_state_dict(model_state_dict, *args, **kwargs)
            return

        model = self._checkpoint_model()
        if len(self.model_parts) == 1 and not any(key.startswith("stage_") for key in state_dict):
            # Explicit model-only imports can still use the part's native FQNs.
            model = self.model_parts[0]
        self.checkpoint_manager.load_model_state(
            model=model,
            model_state_dict=state_dict,
            options_cls=StateDictOptions,
            strict=True,
        )

    def _restore_optimizer_checkpoint(self, state_dict: Mapping[str, Any], *args, **kwargs) -> None:
        model = self._checkpoint_model()
        if len(self.model_parts) == 1 and not any("stage_" in str(key) for key in state_dict):
            model = self.model_parts[0]
        self.checkpoint_manager.load_optimizer_state(
            model=model,
            optimizer=self.optimizer,
            optimizer_state_dict=state_dict,
            options_cls=StateDictOptions,
            strict=True,
        )

    def _checkpoint_optimizer_load_template(self) -> Mapping[str, Any] | None:
        if self.optimizer is None:
            return None
        _, state = self.checkpoint_manager.export_model_optimizer_state(
            model=self._checkpoint_model(),
            optimizer=self.optimizer,
            options_cls=StateDictOptions,
            strict=True,
            initialize_optimizer_state=True,
        )
        return state

    def load_checkpoint(
        self,
        checkpoint: Mapping | bytes | str | os.PathLike,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Restore a parallel checkpoint with topology validation.

        The checkpoint is read through the active DCP manager, validated against
        current parallel axes, optionally remapped for allowed non-FSDP degree
        changes, and then restored through the TorchRunner component loaders.

        Args:
            checkpoint: In-memory checkpoint mapping or DCP checkpoint path.
            *args: Forwarded to checkpoint reading and component loaders.
            **kwargs: Forwarded to checkpoint reading and component loaders.

        Raises:
            ValueError: saved topology is incompatible with the current run, or
                FSDP topology metadata is missing/changed.

        **Side effects:** restores model/optimizer/scheduler/runner state and
        updates `config.checkpoint` for path inputs.

        !!! danger "Do not"
            - Suppress topology validation for FSDP restores; shard metadata is
              part of the checkpoint contract.
            - Attempt degree-change restore with multiple local model parts.
        """
        ckpt = self.read_checkpoint(checkpoint, *args, **kwargs)
        saved_topology = self._validate_checkpoint_topology(ckpt)
        if self.fsdp_enabled:
            self._validate_fsdp_checkpoint_topology(ckpt)
        current_topology = self.parallel_axes_state(dict)
        if saved_topology != current_topology:
            if len(self.model_parts) != 1:
                raise ValueError(
                    "cannot restore parallel degree change: degree change restore requires DCP state-dict API "
                    "with a single local model part. "
                    "Either keep parallel axes unchanged, or restore with a single local model part."
                )

            ckpt = dict(ckpt)
            ckpt["parallel"] = {"axes": current_topology}
            runner_config = ckpt.get("runner")
            if isinstance(runner_config, Mapping):
                runner_payload = dict(runner_config)
                parallel_config = runner_payload.get("parallel")
                if isinstance(parallel_config, Mapping):
                    updated_parallel_config = dict(parallel_config)
                    axes = dict(updated_parallel_config.get("axes", {}))
                    axes.update(current_topology)
                    updated_parallel_config["axes"] = axes
                    runner_payload["parallel"] = updated_parallel_config
                    ckpt["runner"] = runner_payload

        super().load_checkpoint(ckpt, *args, _restore_source=checkpoint, **kwargs)
        if isinstance(checkpoint, (str, bytes, os.PathLike)):
            self.config.checkpoint = os.fsdecode(checkpoint)

    def _validate_checkpoint_topology(self, checkpoint: Mapping[str, Any]) -> dict[str, int]:
        ckpt_topology = checkpoint.get("parallel")
        current = self.parallel_axes_state(dict)
        if not isinstance(ckpt_topology, Mapping):
            return dict(current)

        axes = ckpt_topology.get("axes", {})
        saved = dict(current)
        if isinstance(axes, Mapping):
            for axis in current:
                if axis in axes:
                    saved[axis] = int(axes[axis])
        if saved == current:
            return saved

        allow_degree_change = self.config.parallel.allow_degree_change
        if allow_degree_change:
            warn(
                "parallel degree changed across restart "
                f"(saved axes={saved}, current axes={current}). "
                "Attempting to restore with current runtime mapping.",
                RuntimeWarning,
                stacklevel=2,
            )
            return saved

        raise ValueError(
            "cannot restore checkpoint: parallel degree changed across restart "
            f"(saved axes={saved}, current axes={current}). "
            "Set `config.parallel.allow_degree_change=True` to proceed explicitly."
        )

    def _validate_fsdp_checkpoint_topology(self, checkpoint: Mapping[str, Any]) -> tuple[str, int, int, int]:
        ckpt_topology = checkpoint.get("fsdp")
        current = (
            self.fsdp_mode,
            self.replicate_degree,
            self.shard_degree,
            self.context_degree,
        )
        if not isinstance(ckpt_topology, Mapping):
            raise ValueError(
                "cannot restore parallel FSDP checkpoint: checkpoint is missing 'fsdp' topology metadata. "
                "Start a new run or use a checkpoint written by the current parallel FSDP runner."
            )

        saved = (
            str(ckpt_topology.get("mode", current[0])),
            int(ckpt_topology.get("replicate_degree", current[1])),
            int(ckpt_topology.get("shard_degree", current[2])),
            int(ckpt_topology.get("context_degree", current[3])),
        )
        if saved != current:
            raise ValueError(
                "cannot restore checkpoint: parallel FSDP topology changed across restart "
                f"(saved mode/replicate/shard/context={saved}, current mode/replicate/shard/context={current})."
            )
        return saved

    def close(self, timeout: float | None = None) -> bool:
        try:
            drained = super().close(timeout=timeout)
        except Exception:
            self._reset_model_parallel_groups()
            self._parallel_groups_initialized = False
            raise
        if not drained:
            return False
        self._reset_model_parallel_groups()
        self._parallel_groups_initialized = False
        return True

    @property
    def tensor_degree(self) -> int:
        return self.topology.axis_degree("tensor")

    @property
    def pipeline_degree(self) -> int:
        return self.topology.axis_degree("pipeline")

    @property
    def data_degree(self) -> int:
        return self.topology.domain_degree("data")

    @property
    def tensor_rank(self) -> int:
        return self.topology.axis_rank("tensor")

    @property
    def pipeline_rank(self) -> int:
        return self.topology.axis_rank("pipeline")

    @property
    def data_rank(self) -> int:
        return self.topology.domain_rank("data")

    @property
    def model_parallel_axes(self) -> tuple[str, ...]:
        return tuple(
            axis for axis in ("tensor", "context", "expert", "expert_tensor") if self.topology.axis_degree(axis) > 1
        )

    @property
    def model_parallel_degree(self) -> int:
        return math.prod(self.topology.axis_degree(axis) for axis in self.model_parallel_axes)

    def parallel_axes_state(self, cls: type = dict) -> Mapping[str, int]:
        return cls(self.topology.axes)

    @property
    def fsdp_mode(self) -> str:
        if self.replicate_degree > 1:
            return "hybrid_shard"
        return "full_shard"

    @property
    def shard_degree(self) -> int:
        return self.topology.axis_degree("shard")

    @property
    def replicate_degree(self) -> int:
        return self.topology.axis_degree("replicate", default=1)

    @property
    def shard_rank(self) -> int:
        return self.topology.axis_rank("shard")

    @property
    def replicate_rank(self) -> int:
        return self.topology.axis_rank("replicate", default=0)

    @property
    def context_degree(self) -> int:
        return self.topology.axis_degree("context")

    @property
    def context_rank(self) -> int:
        return self.topology.axis_rank("context")

    @property
    def expert_degree(self) -> int:
        return self.topology.axis_degree("expert")

    @property
    def expert_rank(self) -> int:
        return self.topology.axis_rank("expert")

    @property
    def expert_tensor_degree(self) -> int:
        return self.topology.axis_degree("expert_tensor")

    @property
    def expert_tensor_rank(self) -> int:
        return self.topology.axis_rank("expert_tensor")
