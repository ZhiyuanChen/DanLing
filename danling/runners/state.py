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

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

from danling.runners.config import RunnerConfig


def _load_fields(target: Any, state_dict: Mapping[str, Any]) -> None:
    """Update dataclass fields from a partial state mapping.

    Only fields present in ``state_dict`` are written; missing keys leave
    existing values untouched.
    """
    for f in fields(target):
        if f.name in state_dict:
            setattr(target, f.name, state_dict[f.name])


@dataclass
class RunnerTrainState:
    """
    Mutable training progress counters persisted in runner checkpoints.

    Attributes:
        global_step: Number of optimizer updates that have completed.
        micro_step: Number of training micro-batches consumed, including
            accumulation windows that have not yet flushed.
        epoch: Current epoch index. In epoch mode this is the loop index; in
            step mode it counts outer split-round passes.
        epoch_start_step: Global step at the start of the unfinished round.
        active_split: Split whose local meters and loader position are live.
        split_exhausted: EOF has been observed and the split awaits settlement.
        early_stop_counter: Consecutive completed epochs without improvement.
        sampler_epochs: Actual loader-pass epoch for each step-mode split.
        sampler_offsets: Number of batches consumed in each active loader pass.
        empty_passes: Consecutive ends of input since the last optimizer update.
        step_mode_split_index: Split to continue after an interrupted step round.
        step_mode_target: Existing optimizer-step target for that split.
        last_evaluation_step: Last global step with a complete periodic validation.
    """

    global_step: int = 0
    micro_step: int = 0
    epoch: int = 0
    epoch_start_step: int | None = None
    active_split: str | None = None
    split_exhausted: bool = False
    early_stop_counter: int = 0
    sampler_epochs: dict[str, int] = field(default_factory=dict)
    sampler_offsets: dict[str, int] = field(default_factory=dict)
    empty_passes: int = 0
    step_mode_split_index: int = 0
    step_mode_target: int = 0
    last_evaluation_step: int | None = None

    @property
    def epoch_in_progress(self) -> bool:
        return self.epoch_start_step is not None or self.active_split is not None

    def state_dict(self) -> dict[str, Any]:
        return asdict(self)

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        _load_fields(self, state_dict)


@dataclass
class RunnerElasticState:
    """
    Torchelastic restart metadata.

    Attributes:
        restart_count: Value read from `TORCHELASTIC_RESTART_COUNT` when
            present. It is informational state used for checkpoint metadata and
            heartbeat reporting; it is not a membership-change mechanism.
    """

    restart_count: int = 0

    def state_dict(self) -> dict[str, int]:
        return asdict(self)

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        _load_fields(self, state_dict)


@dataclass
class RunnerRNGState:
    """
    RNG snapshots carried by runner checkpoints.

    Attributes:
        python: State from `random.getstate()`.
        numpy: State from `numpy.random.get_state()` when NumPy is available.
        torch_cpu: State from `torch.get_rng_state()` in torch runners.
        torch_cuda: State from `torch.cuda.get_rng_state_all()` when CUDA is
            available.
    """

    python: Any = None
    numpy: Any = None
    torch_cpu: Any = None
    torch_cuda: Any = None

    def state_dict(self) -> dict[str, Any]:
        # Shallow construction (not `asdict`): RNG payloads include torch tensors,
        # numpy arrays, and tuples that we must surface by reference, not deep-copy.
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        _load_fields(self, state_dict)


@dataclass
class RunnerState:
    """
    Checkpointable state container for a runner instance.

    Attributes:
        config: Runner configuration associated with this state object.
        train: Training progress counters.
        elastic: Torchelastic restart metadata.
        rng: Python/NumPy/Torch RNG snapshots.
    """

    config: RunnerConfig
    train: RunnerTrainState = field(default_factory=RunnerTrainState)
    elastic: RunnerElasticState = field(default_factory=RunnerElasticState)
    rng: RunnerRNGState = field(default_factory=RunnerRNGState)

    def __post_init__(self) -> None:
        if not isinstance(self.config, RunnerConfig):
            self.config = RunnerConfig(self.config)

    def state_dict(self) -> dict[str, Any]:
        return {
            "train": self.train.state_dict(),
            "elastic": self.elastic.state_dict(),
            "rng": self.rng.state_dict(),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        for name in ("train", "elastic", "rng"):
            value = state_dict.get(name)
            if isinstance(value, Mapping):
                getattr(self, name).load_state_dict(value)
