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

import copy
import importlib.util
import math
import os
import random
import signal
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn, optim

import danling.runners.torch_runner as torch_runner_module
from danling.metrics import GlobalMetrics, MultiTaskMetrics, StreamMetrics
from danling.metrics.functional import mse
from danling.runners import Loss, RunnerConfig, TorchRunner
from danling.tensors import NestedTensor
from tests.runners.distributed import (
    configure_distributed_env,
    process_group,
    require_gloo,
    require_nccl_cuda,
    run_distributed,
)


class TinyTorchRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(4, 2)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)


class NoOptimizerTorchRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(4, 2)
        self.criterion = nn.MSELoss()


class TinyStepLRTorchRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(4, 2)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.1)


class TinyPlateauTorchRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(4, 2)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=0, factor=0.5)


class StatefulDatasetTorchRunner(TinyTorchRunner):
    def __init__(self, config):
        super().__init__(config)
        self.datasets["train"] = list(range(8))


class StreamingLoader:
    def __init__(self, *values: float) -> None:
        self._values = values

    def __iter__(self):
        return iter(self._values)


class StreamingEpochRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Identity()
        self._optimizer_param = nn.Parameter(torch.zeros(()))
        self.optimizer = optim.SGD([self._optimizer_param], lr=0.1)

    def train_step(self, data):
        loss = torch.tensor(float(data))
        self.step()
        return None, loss

    def evaluate_step(self, data):
        return None, torch.tensor(float(data))


class EpochSchedulerRunner(TinyTorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.val_losses = tuple(float(value) for value in self.config.get("val_losses", [1.0, 2.0]))

    def train_epoch(self, split: str = "train"):
        del split
        return {"loss": 1.0}

    def evaluate_epoch(self, split: str = "val"):
        del split
        return {"loss": self.val_losses[self.train_state.epoch]}


class TelemetryRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Identity()
        self.param = nn.Parameter(torch.tensor(1.0))
        self.optimizer = optim.SGD([self.param], lr=0.1)

    def train_step(self, data):
        del data
        loss = self.param.square()
        skipped = self.backward(loss)
        self.step()
        return None, loss.detach().new_zeros(()) if skipped else loss.detach()

    def evaluate_step(self, data):
        del data
        return None, self.param.square().detach()


class WeightedLossRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(1.0)
        self.criterion = nn.MSELoss(reduction="mean")
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)


class MaskWeightedLossRunner(WeightedLossRunner):
    def __init__(self, config):
        super().__init__(config)

        class TokenMeanModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.0))

            def forward(self, tokens: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
                del attention_mask
                return self.weight * tokens.float().mean()

        self.model = TokenMeanModel()
        self.criterion = lambda pred, target: pred.square()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)


class DistributedTinyTorchRunner(TorchRunner):
    @property
    def device(self):
        return torch.device("cpu")

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(4, 2)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)


class DcpConfigTorchRunner(TorchRunner):
    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(1, 1)
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)


def _validation_tail_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner(
        {
            "logging.enabled": False,
            "dist.backend": "gloo",
            "dataloader": {"batch_size": 2, "single": {"batch_size": 1}},
        }
    )
    try:
        with torch.no_grad():
            for parameter in runner.model.parameters():
                parameter.zero_()
        for split, values in (("single", [9, 0, 3]), ("mixed", [9, 0, 3]), ("tail", [9, 0, 3, 0, 8]), ("short", [4])):
            target = torch.tensor(values, dtype=torch.float32)[:, None].expand(-1, 2)
            runner.datasets[split] = torch.utils.data.TensorDataset(torch.ones(len(values), 4), target)
        runner.build_dataloaders()
        runner.criterion = nn.L1Loss()
        for split in runner.datasets:
            assert runner.evaluate_epoch(split)["loss"] == pytest.approx(4.0)
        runner.evaluate_metrics = GlobalMetrics(mse(), distributed=True)
        assert runner.evaluate_epoch("single")["mse"] == pytest.approx(30.0)
        loader = runner.dataloaders["single"]
        next(iter(loader))
        loader.load_state_dict(loader.state_dict())
        remaining = runner.evaluate_epoch("single")
        assert remaining["loss"] == pytest.approx(3.0)
        assert remaining["mse"] == pytest.approx(9.0)
        # Deliver the last batch first, as an out-of-order worker can.
        runner.dataloaders["single"] = list(reversed(list(loader)))
        assert runner.evaluate_epoch("single")["loss"] == pytest.approx(4.0)
        assert runner.evaluate_steps("tail", 1)["loss"] == pytest.approx(3.0)
        runner.criterion = nn.L1Loss(reduction="sum")
        assert runner.evaluate_steps("tail", 2)["loss"] == pytest.approx(40.0)
    finally:
        runner.close()


def _ddp_compile_wrap_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner(
        {"logging.enabled": False, "dist.backend": "gloo", "compile": {"enabled": True}}
    )
    try:
        assert runner.model is not None
        native = runner.unwrap(runner.model)
        assert isinstance(native, nn.Linear)
        assert set(runner.state_dict()["model"]) == set(native.state_dict())
        initial_parameters = [parameter.detach().clone() for parameter in runner.model.parameters()]
        _prediction, loss = runner.train_step((torch.ones(2, 4), torch.zeros(2, 2)))

        assert loss is not None and torch.isfinite(loss)
        assert runner.train_state.global_step == 1
        for parameter, initial in zip(runner.model.parameters(), initial_parameters):
            assert not torch.equal(parameter, initial)
            gathered = [torch.zeros_like(parameter) for _ in range(world_size)]
            dist.all_gather(gathered, parameter)
            torch.testing.assert_close(gathered[0], gathered[1])
    finally:
        runner.close()


def _ddp_no_sync_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner({"logging.enabled": False, "dist.backend": "gloo", "accum_steps": 2})
    try:
        assert runner.model is not None
        initial_parameters = [parameter.detach().clone() for parameter in runner.model.parameters()]
        first_input = torch.full((2, 4), float(rank + 1))
        target = torch.zeros(2, 2)

        runner.train_step((first_input, target))
        assert runner.train_state.global_step == 0
        runner.train_step((torch.ones(2, 4), target))

        assert runner.train_state.global_step == 1
        for parameter, initial in zip(runner.model.parameters(), initial_parameters):
            assert not torch.equal(parameter, initial)
            gathered = [torch.zeros_like(parameter) for _ in range(world_size)]
            dist.all_gather(gathered, parameter)
            torch.testing.assert_close(gathered[0], gathered[1])
    finally:
        runner.close()


def _torch_runner_reduce_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner({"logging.enabled": False, "dist.backend": "gloo", "ckpt": {"backend": "file"}})
    try:
        reduced = runner.reduce(torch.tensor(float(rank + 1)))
        assert reduced.item() == pytest.approx(1.5)
    finally:
        runner.close()


def _torch_runner_weighted_loss_logging_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner({"logging.enabled": False, "dist.backend": "gloo"})
    try:
        reduced = runner.reduce_loss_for_logging(torch.tensor(float(1 + rank * 2)), [1, 3][rank])
        assert reduced is not None
        assert reduced.item() == pytest.approx(2.5)
    finally:
        runner.close()


def _torch_runner_nonfinite_skip_sync_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner(
        {
            "logging.enabled": False,
            "dist.backend": "gloo",
            "ckpt": {"backend": "file"},
            "skip_nonfinite_grad": True,
        }
    )
    try:
        assert runner.model is not None
        parameters = list(runner.model.parameters())
        initial_parameters = [parameter.detach().clone() for parameter in parameters]
        for parameter in parameters:
            parameter.grad = torch.ones_like(parameter)
        if rank == world_size - 1:
            parameters[0].grad.fill_(float("inf"))

        assert runner.optimizer_step() is False
        assert runner.train_state.global_step == 0
        for parameter, initial in zip(parameters, initial_parameters):
            torch.testing.assert_close(parameter, initial)
    finally:
        runner.close()


def _torch_runner_nonfinite_loss_accumulation_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner(
        {
            "logging.enabled": False,
            "dist.backend": "gloo",
            "ckpt": {"backend": "file"},
            "accum_steps": 2,
            "skip_nonfinite_loss": True,
        }
    )
    try:
        assert runner.model is not None
        runner.optimizer.zero_grad(set_to_none=True)
        target = torch.zeros(2, 2)

        runner.train_step((torch.full((2, 4), float(rank + 1)), target))
        first_grad = next(runner.model.parameters()).grad.detach().clone()
        first_gathered = [torch.zeros_like(first_grad) for _ in range(world_size)]
        dist.all_gather(first_gathered, first_grad)
        assert not torch.allclose(first_gathered[0], first_gathered[1])
        # A rank may have no local contribution while another still has one.
        if rank == 0:
            next(runner.model.parameters()).grad = None

        invalid_input = torch.full((2, 4), float("inf")) if rank else torch.ones(2, 4)
        _prediction, loss = runner.train_step((invalid_input, target))
        assert loss is not None and loss.item() == 0
        assert runner.train_state.global_step == 1

        for parameter in runner.model.parameters():
            gathered = [torch.zeros_like(parameter) for _ in range(world_size)]
            dist.all_gather(gathered, parameter)
            torch.testing.assert_close(gathered[0], gathered[1])
            assert torch.isfinite(parameter).all()
    finally:
        runner.close()


def _torch_runner_preinitialized_pg_worker(rank: int, world_size: int) -> None:
    configure_distributed_env(rank, world_size)
    with process_group("gloo", rank, world_size), pytest.raises(RuntimeError, match="already initialized"):
        DistributedTinyTorchRunner({"logging.enabled": False, "dist.backend": "gloo", "ckpt": {"backend": "file"}})


def _inactive_rank_worker(rank, world_size):
    class Branches(nn.Module):
        def __init__(self):
            super().__init__()
            self.active = nn.Parameter(torch.ones(()))
            self.unused = nn.Parameter(torch.ones(()))

        def forward(self, branch):
            return (self.active if branch == 0 else self.unused).expand(2)

    class Runner(TorchRunner):
        def __init__(self, config):
            super().__init__(config)
            self.model = Branches()
            self.optimizer = optim.SGD(self.model.parameters(), lr=0.1, weight_decay=0.5)

        def compute_loss(self, pred, target):
            if not target:
                return Loss(pred.new_zeros(()), active=False)
            return Loss(pred.square().sum(), pred.numel())

    configure_distributed_env(rank, world_size)
    runner = Runner(
        {
            "device": "cpu",
            "dist.backend": "gloo",
            "ddp.find_unused_parameters": True,
            "logging.enabled": False,
            "accum_steps": 2,
        }
    )
    try:
        runner.train_step((0, rank != 0))
        runner.train_step((1, False))
        active, unused = runner.unwrap(runner.model).parameters()
        assert active.item() == pytest.approx(0.75)
        assert unused.item() == 1.0
    finally:
        runner.close()


def _torch_runner_empty_token_rank_worker(rank: int, world_size: int, reduction: str) -> None:
    class ClassificationRunner(TorchRunner):
        def __init__(self, config):
            super().__init__(config)
            self.model = nn.Linear(2, 2, bias=False, dtype=torch.float64)
            self.criterion = (
                nn.MSELoss()
                if reduction == "nan"
                else nn.CrossEntropyLoss(weight=torch.tensor([0.25, 1.75], dtype=torch.float64), reduction=reduction)
            )
            self.optimizer = optim.SGD(self.model.parameters(), lr=0.1, weight_decay=0.1)

    configure_distributed_env(rank, world_size)
    runner = ClassificationRunner(
        {
            "device": "cpu",
            "dist.backend": "gloo",
            "logging.enabled": False,
            "logging.interval": 0,
            "skip_nonfinite_loss": True,
        }
    )
    try:
        initial = runner.unwrap(runner.model).weight.detach().clone()
        inputs = torch.tensor([[1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
        targets = torch.tensor([-100, 1])
        reference = (
            runner.criterion(runner.unwrap(runner.model)(inputs[1:]), torch.zeros(1, 2, dtype=torch.float64))
            if reduction == "nan"
            else runner.criterion(runner.unwrap(runner.model)(inputs), targets)
        )
        gradient = torch.autograd.grad(reference, runner.unwrap(runner.model).weight)[0]
        runner.dataloaders["train"] = [(inputs[rank : rank + 1], targets[rank : rank + 1])]
        if reduction == "nan":
            runner.dataloaders["train"] = [
                {
                    "input": inputs[rank : rank + 1],
                    "target": torch.full((1, 2), float("nan") if rank == 0 else 0.0, dtype=torch.float64),
                    "loss_normalizer": 0.0 if rank == 0 else 0.75,
                }
            ]
        runner.train_epoch()
        expected = initial - 0.1 * (gradient + 0.1 * initial)
        torch.testing.assert_close(runner.unwrap(runner.model).weight, expected)
        assert runner.train_state.global_step == 1
        runner.dataloaders["train"] = [(inputs[rank : rank + 1], torch.full((1,), -100))]
        if reduction == "nan":
            runner.dataloaders["train"] = [
                {
                    "input": inputs[rank : rank + 1],
                    "target": torch.full((1, 2), float("nan"), dtype=torch.float64),
                    "loss_normalizer": 0.0,
                }
            ]
        runner.train_epoch()
        torch.testing.assert_close(runner.unwrap(runner.model).weight, expected)
        assert runner.train_state.global_step == 1
    finally:
        runner.close()


def _infer_gather_worker(rank, world_size, invalid):
    configure_distributed_env(rank, world_size)
    runner = DistributedTinyTorchRunner({"logging.enabled": False, "dist.backend": "gloo"})

    class Loader:
        sampler = [rank] if invalid else [rank, rank + 2, 4]

        def __iter__(self):
            values = [0, 1] if invalid else self.sampler
            yield torch.tensor(values, dtype=torch.float32).unsqueeze(1)

        def __len__(self):
            return 1

    try:
        runner.model = nn.Identity()
        runner.dataloaders["infer"] = Loader()
        if invalid:
            with pytest.raises(ValueError, match="more predictions"):
                runner.infer("infer")
        else:
            assert runner.infer("infer") == [0.0, 1.0, 2.0, 3.0, 4.0]

            runner.datasets["val"] = torch.arange(5.0).unsqueeze(1)
            runner.config.dataloader.batch_size = 2
            runner.build_dataloaders()
            loader = runner.dataloaders["val"]
            next(iter(loader))
            loader.load_state_dict(loader.state_dict())
            assert runner.infer("val") == [4.0]
            streamed = [x for batch in runner.infer("val", stream=True) for x in batch]
            assert streamed == list(range(rank, 5, world_size))
            runner.dataloaders["val"] = list(reversed(list(loader)))
            assert runner.infer("val") == list(range(5))
    finally:
        runner.close()


def _selected_device_worker(rank, world_size, device_type, collective_only):
    configure_distributed_env(rank, world_size)
    os.environ["LOCAL_RANK"] = str((rank + 1) % world_size)
    os.environ.pop("BACKEND", None)
    os.environ.pop("TORCHELASTIC_RESTART_COUNT", None)
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    runner = object.__new__(TorchRunner)
    runner.config = RunnerConfig({"device": str(device)})
    runner.timestamp = "rank-" + str(rank)
    runner.fault_tolerance = None
    try:
        if collective_only:
            backend = "nccl" if device_type == "cuda" else "gloo"
            if device_type == "cuda":
                torch.cuda.set_device(device)
            dist.init_process_group(backend, rank=rank, world_size=world_size)
            runner.fault_tolerance = SimpleNamespace(
                enabled=True, group_size=world_size, replicate_process_group=dist.group.WORLD
            )
            payload = torch.ones(1, device=runner.all_reduce_device())
            dist.all_reduce(payload)
            torch.testing.assert_close(payload.cpu(), torch.tensor([float(world_size)]))
        else:
            runner.init_distributed()
            assert runner.device == device
            assert runner.rank == rank and runner.world_size == world_size
            assert runner.timestamp == "rank-0"
            assert dist.get_backend() == ("nccl" if device_type == "cuda" else "gloo")
            if device_type == "cuda":
                assert torch.cuda.current_device() == rank
    finally:
        runner.destroy_process_group()


@pytest.fixture
def cpu_mesh(tmp_path):
    require_gloo()
    from torch.distributed.device_mesh import DeviceMesh

    assert not dist.is_initialized()
    dist.init_process_group("gloo", init_method=(tmp_path / "dtensor-init").as_uri(), rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Construction & Restore
# ---------------------------------------------------------------------------


class TestMetaModelLifecycle:
    @pytest.mark.parametrize("restore_pretrained", [False, True])
    def test_meta_parameter_ownership(self, tmp_path, restore_pretrained):
        events = []

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = nn.Linear(3, 3, bias=False, dtype=torch.float64)
                self.right = nn.Linear(3, 3, bias=False, dtype=torch.float64)
                self.right.weight = self.left.weight
                self.register_buffer("scale", torch.empty((), dtype=torch.float64))
                self.register_buffer("counter", torch.empty((), dtype=torch.int64), persistent=False)
                self.register_buffer("scale_alias", self.scale)

            def init_weights(self):
                self.left.weight.fill_(0.25)
                self.scale.fill_(2)
                self.counter.fill_(7)

            def forward(self, value):
                return self.right(self.left(value)) * self.scale

        class MetaRunner(TorchRunner):
            def init_distributed(self):
                return

            def build_model(self):
                model = Model()
                events.append(("build", model.left.weight.is_meta))
                return model

            def initialize_model(self, model):
                events.append(("init", model.left.weight.is_meta))
                super().initialize_model(model)

            def build_optimizer(self):
                events.append(("optim", self.model.left.weight.is_meta))
                super().build_optimizer()

        config = {
            "device": "cpu",
            "logging.enabled": False,
            "model_init.meta": True,
            "optim": {"type": "sgd", "lr": 0.1},
        }
        expected_weight = 0.25
        if restore_pretrained:
            checkpoint = tmp_path / "pretrained.pth"
            torch.save(
                {
                    "model": {
                        "left.weight": torch.full((3, 3), 0.75, dtype=torch.float64),
                        "right.weight": torch.full((3, 3), 0.75, dtype=torch.float64),
                        "scale": torch.tensor(3.0, dtype=torch.float64),
                        "scale_alias": torch.tensor(3.0, dtype=torch.float64),
                    }
                },
                checkpoint,
            )
            config["pretrained"] = str(checkpoint)
            expected_weight = 0.75
        runner = MetaRunner(config)
        try:
            model = runner.model
            assert events == [("build", True), ("init", False), ("optim", False)]
            assert model.left.weight is model.right.weight
            assert model.scale is model.scale_alias
            assert model.left.weight.dtype == model.scale.dtype == torch.float64
            assert model.counter.dtype == torch.int64 and model.counter.item() == 7
            torch.testing.assert_close(model.left.weight, torch.full_like(model.left.weight, expected_weight))
            assert model.scale.item() == (3 if restore_pretrained else 2)
            assert runner.optimizer.param_groups[0]["params"] == [model.left.weight]
            value = torch.ones(2, 3, dtype=torch.float64)
            loss = model(value).square().sum()
            loss.backward()
            assert model.left.weight.grad is not None
            runner.optimizer.step()
            assert not torch.equal(model.left.weight, torch.full_like(model.left.weight, expected_weight))
        finally:
            runner.close()

    def test_initialized_model_preserved(self):
        class ExistingRunner(TorchRunner):
            def init_distributed(self):
                return

            def __init__(self, config):
                super().__init__(config)
                self.model = nn.Linear(2, 2, dtype=torch.float64)
                with torch.no_grad():
                    self.model.weight.fill_(3)
                    self.model.bias.fill_(4)

        runner = ExistingRunner({"device": "cpu", "logging.enabled": False, "model_init.meta": True})
        try:
            torch.testing.assert_close(
                runner.model(torch.ones(1, 2, dtype=torch.float64)), torch.full((1, 2), 10.0, dtype=torch.float64)
            )
        finally:
            runner.close()


class TestTorchRunnerBootstrap:

    def test_named_compile_group_behavior(self, device):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(4, 4, dtype=torch.float64)
                self.second = nn.Linear(4, 4, dtype=torch.float64)
                self.skip = nn.Linear(4, 4, dtype=torch.float64)

            def compile_regions(self):
                return {"blocks": (self.first, self.second)}

            @torch.compiler.disable
            def eager_skip(self, x):
                return self.skip(x)

            def forward(self, x):
                return self.second(self.first(x).sin()) + self.eager_skip(x)

        class RegionRunner(TorchRunner):
            def init_distributed(self):
                return

            def __init__(self, config):
                super().__init__(config)
                self.model = Model()

        runner = RegionRunner(
            {
                "device": str(device),
                "logging.enabled": False,
                "compile": {"enabled": True, "regions": ["blocks"], "backend": "aot_eager", "fullgraph": True},
            }
        )
        try:
            reference = Model().to(device)
            reference.load_state_dict(runner.model.state_dict())
            assert tuple(runner.model.state_dict()) == tuple(reference.state_dict())
            for model in (runner.model, reference):
                model.first.register_forward_hook(lambda module, args, output: output + 0.5)
            x = torch.randn(3, 4, dtype=torch.float64, device=device, requires_grad=True)
            reference_x = x.detach().clone().requires_grad_()
            actual = runner.model(x)
            expected = reference(reference_x)
            torch.testing.assert_close(actual, expected)
            gradients = torch.autograd.grad(actual.square().sum(), (x, *runner.model.parameters()))
            expected_gradients = torch.autograd.grad(expected.square().sum(), (reference_x, *reference.parameters()))
            for actual_gradient, expected_gradient in zip(gradients, expected_gradients):
                torch.testing.assert_close(actual_gradient, expected_gradient)
        finally:
            runner.close()

    def test_fault_tolerance_requires_torchft_package(self) -> None:
        if importlib.util.find_spec("torchft") is not None:
            pytest.skip("torchft is installed")
        with pytest.raises(ImportError, match="torchft"):
            TinyTorchRunner({"logging.enabled": False, "ft": {"enabled": True}})

    def test_train_rejects_unknown_splits(self) -> None:
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "steps": 1,
                "train_splits": ["a"],
                "evaluate_splits": ["v1"],
            }
        )
        try:
            with pytest.raises(ValueError, match="unknown training split"):
                runner.train(train_splits=["a", "missing"], evaluate_splits=[])
            with pytest.raises(ValueError, match="unknown evaluation split"):
                runner.train(train_splits=["a"], evaluate_splits=["v1", "missing"])
        finally:
            runner.close()

    def test_evaluate_rejects_unknown_requested_split(self) -> None:
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "steps": 1,
                "train_splits": ["a"],
                "evaluate_splits": ["v1"],
            }
        )
        try:
            with pytest.raises(ValueError, match="unknown evaluation split"):
                runner.evaluate(evaluate_splits=["missing"])
        finally:
            runner.close()

    def test_builds_optimizer_from_model_parameters(self) -> None:
        class AutoOptimRunner(TorchRunner):
            def init_distributed(self) -> None:
                return

            model = nn.Linear(4, 2)

        runner = AutoOptimRunner({"logging.enabled": False, "optim": {"type": "sgd", "lr": 0.1}})
        try:
            assert runner.model is not None
            assert runner.optimizer is not None
            initial = [parameter.detach().clone() for parameter in runner.model.parameters()]
            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)

            assert runner.optimizer_step() is True

            assert runner.train_state.global_step == 1
            assert any(
                not torch.equal(parameter, before) for parameter, before in zip(runner.model.parameters(), initial)
            )
        finally:
            runner.close()

    def test_optimizer_config_applies_parameter_groups(self) -> None:
        class AutoOptimRunner(TorchRunner):
            def init_distributed(self) -> None:
                return

            model = nn.Sequential(
                OrderedDict(
                    (
                        ("stem", nn.Linear(4, 4)),
                        ("head", nn.Linear(4, 2)),
                    )
                )
            )

        runner = AutoOptimRunner(
            {
                "logging.enabled": False,
                "optim": {
                    "type": "sgd",
                    "lr": 1.0,
                    "weight_decay": 0.1,
                    "param_groups": [
                        {
                            "pattern": r"^head\.",
                            "lr_multiplier": 0.25,
                            "weight_decay_multiplier": 0.0,
                        }
                    ],
                },
            }
        )
        try:
            assert runner.model is not None
            assert runner.optimizer is not None
            with torch.no_grad():
                for parameter in runner.model.parameters():
                    parameter.zero_()
                    parameter.grad = torch.ones_like(parameter)

            assert runner.optimizer_step() is True

            for parameter in runner.model.head.parameters():
                torch.testing.assert_close(parameter, torch.full_like(parameter, -0.25))
            for parameter in runner.model.stem.parameters():
                torch.testing.assert_close(parameter, torch.full_like(parameter, -1.0))
        finally:
            runner.close()

    def test_unmatched_optimizer_group(self) -> None:
        class AutoOptimRunner(TorchRunner):
            def init_distributed(self) -> None:
                return

            model = nn.Linear(4, 2)

        with pytest.warns(RuntimeWarning, match="matched no parameters"):
            runner = AutoOptimRunner(
                {
                    "logging.enabled": False,
                    "optim": {
                        "type": "sgd",
                        "lr": 0.1,
                        "param_groups": [{"pattern": "missing"}],
                    },
                }
            )
        try:
            assert runner.model is not None
            assert runner.optimizer is not None
            initial = [parameter.detach().clone() for parameter in runner.model.parameters()]
            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)

            assert runner.optimizer_step() is True
            assert any(
                not torch.equal(parameter, before) for parameter, before in zip(runner.model.parameters(), initial)
            )
        finally:
            runner.close()

    def test_loader_sampler_and_collation(self) -> None:
        class ReverseSampler:
            def __iter__(self):
                return iter((3, 2, 1, 0))

            def __len__(self):
                return 4

        def collate_fn(batch):
            return tuple(batch)

        runner = TinyTorchRunner({"logging.enabled": False})
        try:
            runner.config.dataloader.batch_size = 2
            runner.config.dataloader.sampler = ReverseSampler()
            runner.config.dataloader.collate_fn = collate_fn
            runner.datasets["train"] = list(range(4))
            runner.build_dataloaders()

            assert list(runner.dataloaders["train"]) == [(3, 2), (1, 0)]
        finally:
            runner.close()

    def test_dataloader_config_forwards_batch_sampler(self) -> None:
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "dataloader": {
                    "batch_size": 99,
                    "batch_sampler": [[2, 0], [3, 1]],
                    "drop_last": True,
                },
            }
        )
        try:
            runner.datasets["train"] = list(range(4))
            runner.build_dataloaders()

            assert [batch.tolist() for batch in runner.dataloaders["train"]] == [[2, 0], [3, 1]]
        finally:
            runner.close()

    def test_deterministic_dataloader_repeats_shuffled_batches(self) -> None:
        deterministic_was_enabled = torch.are_deterministic_algorithms_enabled()

        def shuffled_batches() -> list[list[int]]:
            runner = TinyTorchRunner(
                {
                    "logging.enabled": False,
                    "seed": 1016,
                    "deterministic": True,
                    "dataloader": {"batch_size": 2, "shuffle": True},
                }
            )
            try:
                runner.datasets["train"] = list(range(8))
                runner.build_dataloaders()
                return [batch.tolist() for batch in runner.dataloaders["train"]]
            finally:
                runner.close()

        try:
            assert shuffled_batches() == shuffled_batches()
        finally:
            torch.use_deterministic_algorithms(deterministic_was_enabled, warn_only=True)

    def test_dataloader_reports_invalid_worker_options(self) -> None:
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "dataloader": {
                    "batch_size": 2,
                    "num_workers": 0,
                    "persistent_workers": True,
                },
            }
        )
        try:
            runner.datasets["train"] = list(range(8))
            with pytest.raises(ValueError, match="persistent_workers"):
                runner.build_dataloaders()
        finally:
            runner.close()

    def test_evaluate_step_applies_configured_precision(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False, "precision": "bf16"})
        try:
            prediction, loss = runner.evaluate_step((torch.ones(2, 4), torch.zeros(2, 2)))
            assert prediction.dtype == torch.bfloat16
            assert loss is not None and torch.isfinite(loss)
        finally:
            runner.close()

    @pytest.mark.parametrize("invalid", [False, True])
    def test_distributed_inference(self, invalid):
        require_gloo()
        run_distributed(_infer_gather_worker, worker_args=(invalid,))

    def test_load_checkpoint_updates_config_source(self, tmp_path: Path) -> None:
        source = TinyTorchRunner({"logging.enabled": False})
        checkpoint_path = tmp_path / "checkpoint-latest.pth"
        try:
            torch.save(source.state_dict(), checkpoint_path)
        finally:
            source.close()

        runner = TinyTorchRunner({"logging.enabled": False})
        try:
            runner.load_checkpoint(checkpoint_path)
            assert runner.config.checkpoint == str(checkpoint_path)
        finally:
            runner.close()

    def test_load_pretrained_updates_config_source(self, tmp_path: Path) -> None:
        source = TinyTorchRunner({"logging.enabled": False})
        checkpoint_path = tmp_path / "checkpoint-best.pth"
        try:
            assert source.model is not None
            torch.save({"model": source.unwrap(source.model).state_dict()}, checkpoint_path)
        finally:
            source.close()

        runner = TinyTorchRunner({"logging.enabled": False})
        try:
            runner.load_pretrained(checkpoint_path)
            assert runner.config.pretrained == str(checkpoint_path)
        finally:
            runner.close()

    def test_from_pretrained_accepts_mapping(self) -> None:
        source = TinyTorchRunner({"logging.enabled": False})
        try:
            assert source.model is not None
            with torch.no_grad():
                source.model.weight.fill_(2.0)
                source.model.bias.fill_(-1.0)
            checkpoint = {"model": source.unwrap(source.model).state_dict()}
        finally:
            source.close()

        runner = TinyTorchRunner.from_pretrained({"logging.enabled": False}, checkpoint)
        try:
            assert runner.model is not None
            assert torch.equal(runner.model.weight, torch.full_like(runner.model.weight, 2.0))
            assert torch.equal(runner.model.bias, torch.full_like(runner.model.bias, -1.0))
        finally:
            runner.close()

    def test_ddp_training_uses_compiled_model(self) -> None:
        require_gloo()
        if not hasattr(torch, "compile"):
            pytest.skip("torch.compile is not available in this PyTorch build.")
        run_distributed(_ddp_compile_wrap_worker, world_size=2)

    def test_ddp_accumulation_update(self) -> None:
        require_gloo()
        run_distributed(_ddp_no_sync_worker, world_size=2)


class TestTorchRunnerCheckpointInterop:

    def test_compiled_model_state(self, tmp_path: Path) -> None:
        class NativeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.module = nn.Linear(4, 2)
                self._orig_mod = nn.Linear(4, 2)

            def forward(self, values):
                return self.module(values) + self._orig_mod(values)

            def native_export(self):
                return self.state_dict()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        original = NativeModel().to(device)
        compiled = torch.compile(original, backend="eager")
        runner = NoOptimizerTorchRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "ckpt.async_mode": "disabled"}
        )
        try:
            for wrapped in (
                original,
                compiled,
                nn.DataParallel(compiled),
                torch.compile(nn.DataParallel(original), backend="eager"),
            ):
                native = runner.unwrap(wrapped)
                assert native is original
                torch.testing.assert_close(native.native_export(), original.state_dict())
            runner.model = nn.DataParallel(compiled)
            runner.save_model_checkpoint()
            payload = torch.load(
                Path(runner.workspace.checkpoint_dir) / "model.pth", map_location="cpu", weights_only=False
            )
            restored = NativeModel().to(device)
            restored.load_state_dict(payload["model"], strict=True)
            torch.testing.assert_close(restored.state_dict(), original.state_dict())
        finally:
            runner.close()

    @pytest.mark.skipif(
        importlib.util.find_spec("tensorboard") is not None,
        reason="requires an environment without the optional TensorBoard dependency",
    )
    def test_tensorboard_dependency_error(self, tmp_path: Path) -> None:
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "tensorboard.enabled": False,
            }
        )
        try:
            with pytest.raises(ImportError, match=r"danling\[tensorboard\]"):
                runner.init_tensorboard()
        finally:
            runner.close()

    def test_tensorboard_events(self, tmp_path: Path) -> None:
        pytest.importorskip("tensorboard", reason="TensorBoard support is an optional dependency")
        log_dir = tmp_path / "events"
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "tensorboard": {
                    "enabled": True,
                    "log_dir": str(log_dir),
                    "filename_suffix": ".tb",
                },
            }
        )
        try:
            assert runner.writer is not None
            runner.writer.add_scalar("train/loss", 1.0, 1)
            runner.writer.flush()
        finally:
            runner.close()

        assert list(log_dir.glob("events.out.tfevents.*.tb"))

    def test_read_config_accepts_dcp_directory(self, tmp_path: Path) -> None:
        runner = DcpConfigTorchRunner(
            {
                "logging.enabled": False,
                "name": "dcp-config-test",
                "workspace.root": str(tmp_path),
                "ckpt": {"backend": "dcp", "async_mode": "disabled", "interval": 1},
            }
        )
        try:
            runner.train_state.global_step = 1
            runner.save_checkpoint(force=True)
            config = DcpConfigTorchRunner.read_config(Path(runner.workspace.checkpoint_dir) / "latest")
        finally:
            runner.close()

        assert config["name"] == "dcp-config-test"
        assert config.get("ckpt.backend") == "dcp"

    @pytest.mark.parametrize("backend,suffix", [("file", ".pth"), ("dcp", ".pointer")])
    def test_ema_checkpoint(self, runner_factory, backend, suffix):
        runner = runner_factory(
            {
                "device": "cpu",
                "ckpt": {"backend": backend, "async_mode": "disabled"},
                "ema": {"enabled": True, "warmup": True, "update_every": 2},
            },
            runner_type=TinyTorchRunner,
        )
        root = Path(runner.workspace.checkpoint_dir)
        batch = (torch.ones(1, 4), torch.zeros(1, 2))
        runner.train_step(batch)
        runner.train_step(batch)
        runner.save_checkpoint(force=True)
        runner.save_model_checkpoint()
        shadow = copy.deepcopy(runner.ema.module.state_dict())

        runner.train_step(batch)
        expected = copy.deepcopy(runner.ema.state_dict())
        runner.load_checkpoint(root / f"latest{suffix}")
        runner.train_step(batch)
        torch.testing.assert_close(runner.ema.state_dict(), expected)

        for name in ("latest", "model"):
            runner.load_pretrained(root / f"{name}{suffix}")
            torch.testing.assert_close(runner.model.state_dict(), shadow)
            torch.testing.assert_close(runner.ema.module.state_dict(), shadow)
            assert runner.ema.n_averaged.item() == 0

    def test_mapping_checkpoint_restore(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False})
        try:
            runner.train_state.global_step = 7
            checkpoint = runner.state_dict()
        finally:
            runner.close()

        restored = TinyTorchRunner.from_checkpoint(checkpoint)
        try:
            assert restored.train_state.global_step == 7
        finally:
            restored.close()

    def test_random_stream_resume(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False})
        try:
            torch.manual_seed(1016)
            torch.rand(3)
            checkpoint = runner.state_dict()
            expected = torch.rand(3)
            torch.rand(3)

            runner.load_state_dict(checkpoint)

            torch.testing.assert_close(torch.rand(3), expected, rtol=0, atol=0)
        finally:
            runner.close()

    def test_explicit_checkpoint_precedence(self, tmp_path: Path) -> None:
        source = TinyTorchRunner({"logging.enabled": False})
        checkpoint_path = tmp_path / "torch-runner.pth"
        try:
            checkpoint = dict(source.state_dict())
            checkpoint["runner"]["resume"] = True
            checkpoint["runner"]["pretrained"] = "stale-pretrained"
            torch.save(checkpoint, checkpoint_path)
        finally:
            source.close()

        restored = TinyTorchRunner.from_checkpoint(checkpoint_path)
        try:
            assert restored.config.checkpoint == str(checkpoint_path)
            assert restored.config.resume is False
            assert restored.config.pretrained is None
        finally:
            restored.close()

    def test_loader_progress_restore(self) -> None:
        source = StatefulDatasetTorchRunner(
            {"logging.enabled": False, "dataloader": {"batch_size": 2, "shuffle": False}}
        )
        try:
            assert next(iter(source.dataloaders["train"])).tolist() == [0, 1]
            checkpoint = source.state_dict()
        finally:
            source.close()

        restored = StatefulDatasetTorchRunner(
            {"logging.enabled": False, "dataloader": {"batch_size": 2, "shuffle": False}}
        )
        try:
            restored.load_checkpoint(checkpoint)
            remaining_batches = [batch.tolist() for batch in restored.dataloaders["train"]]
            assert remaining_batches == [[2, 3], [4, 5], [6, 7]]
        finally:
            restored.close()

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_loader_resume_rng(self, tmp_path: Path, shuffle: bool) -> None:
        config = {
            "logging.enabled": False,
            "workspace.dir": str(tmp_path),
            "seed": 42,
            "deterministic": False,
            "dataloader": {"batch_size": 2, "shuffle": shuffle},
        }
        source = StatefulDatasetTorchRunner(config)
        try:
            iterator = iter(source.dataloaders["train"])
            first = next(iterator)
            assert len(first) == 2
            checkpoint = source.state_dict()
            expected_batch = next(iterator)
            expected_noise = torch.rand(8)
        finally:
            source.close()

        restored = StatefulDatasetTorchRunner(config)
        try:
            restored.load_checkpoint(checkpoint)
            actual_batch = next(iter(restored.dataloaders["train"]))
            actual_noise = torch.rand(8)
            assert torch.equal(actual_batch, expected_batch)
            assert torch.equal(actual_noise, expected_noise)
        finally:
            restored.close()

    @pytest.mark.parametrize("accum_steps", [1, 2, 3])
    def test_checkpoint_consumed_batch_boundary(self, tmp_path: Path, accum_steps: int) -> None:
        class Interrupted(RuntimeError):
            pass

        class BoundaryRunner(TinyTorchRunner):
            interrupt = False

            def __init__(self, config):
                super().__init__(config)
                self.consumed = []
                self.datasets["train"] = [(torch.full((4,), float(index)), torch.zeros(2)) for index in range(8)]

            def train_step(self, data):
                self.consumed.append(int(data[0][0, 0].item()))
                result = super().train_step(data)
                if self.interrupt and self.train_state.global_step == 1:
                    self.snapshot = copy.deepcopy(self.state_dict())
                    raise Interrupted("checkpoint boundary")
                return result

        config = {
            "device": "cpu",
            "logging.enabled": False,
            "logging.interval": 0,
            "seed": 42,
            "accum_steps": accum_steps,
            "steps": 2,
            "dataloader": {"batch_size": 1, "shuffle": False},
            "ckpt.enabled": False,
        }
        source = BoundaryRunner({**config, "workspace.dir": str(tmp_path / "source")})
        reference = BoundaryRunner({**config, "workspace.dir": str(tmp_path / "reference")})
        restored = BoundaryRunner({**config, "workspace.dir": str(tmp_path / "restored")})
        try:
            reference.train_steps(["train"], [])
            source.interrupt = True
            with pytest.raises(Interrupted, match="checkpoint boundary"):
                source.train_steps(["train"], [])
            assert source.consumed == list(range(accum_steps))
            restored.load_checkpoint(source.snapshot)
            restored.train_steps(["train"], [])
            assert restored.consumed == list(range(accum_steps, 2 * accum_steps))
            assert restored.train_state.global_step == reference.train_state.global_step == 2
            torch.testing.assert_close(restored.model.state_dict(), reference.model.state_dict())
        finally:
            source.close()
            reference.close()
            restored.close()

    def test_checkpoint_loader_resume(self, tmp_path: Path) -> None:
        source = StatefulDatasetTorchRunner(
            {"logging.enabled": False, "dataloader": {"batch_size": 2, "shuffle": False}}
        )
        checkpoint_path = tmp_path / "torch-runner-stateful.pth"
        try:
            assert next(iter(source.dataloaders["train"])).tolist() == [0, 1]
            torch.save(source.state_dict(), checkpoint_path)
        finally:
            source.close()

        restored = StatefulDatasetTorchRunner.from_checkpoint(checkpoint_path)
        try:
            remaining_batches = [batch.tolist() for batch in restored.dataloaders["train"]]
            assert remaining_batches == [[2, 3], [4, 5], [6, 7]]
        finally:
            restored.close()

    def test_auto_resume_loader(self, tmp_path: Path) -> None:
        config = {
            "logging.enabled": False,
            "workspace.root": str(tmp_path),
            "dataloader": {"batch_size": 2, "shuffle": False},
            "ckpt": {"async_mode": "disabled", "interval": 1},
        }
        source = StatefulDatasetTorchRunner(config)
        try:
            assert next(iter(source.dataloaders["train"])).tolist() == [0, 1]
            source.save_checkpoint(force=True)
        finally:
            source.close()

        restored_config = dict(config)
        restored_config["resume"] = True
        restored = StatefulDatasetTorchRunner(restored_config)
        try:
            remaining_batches = [batch.tolist() for batch in restored.dataloaders["train"]]
            assert remaining_batches == [[2, 3], [4, 5], [6, 7]]
            assert restored.config.checkpoint == os.path.join(restored.workspace.checkpoint_dir, "latest.pth")
        finally:
            restored.close()


class TestTorchRunnerProfiling:
    @pytest.mark.parametrize("operator_table_rows", [0, 80])
    def test_profiler_artifacts(self, tmp_path: Path, operator_table_rows: int) -> None:
        runner = TinyTorchRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "profiling": {
                    "enabled": True,
                    "wait": 0,
                    "warmup": 0,
                    "active": 1,
                    "trace_dir": "trace-output",
                    "operator_table_rows": operator_table_rows,
                },
            }
        )
        trace_dir = Path(runner.workspace.dir) / "trace-output"
        try:
            _prediction, loss = runner.train_step((torch.ones(2, 4), torch.zeros(2, 2)))
            assert loss is not None and torch.isfinite(loss)
            assert runner.train_state.global_step == 1
        finally:
            runner.close()

        assert list(trace_dir.rglob("*.pt.trace.json"))
        assert bool(list(trace_dir.rglob("operator_table.txt"))) == (operator_table_rows > 0)


class TestTorchRunnerDistributedRuntime:

    def test_validation_tail(self):
        require_gloo()
        run_distributed(_validation_tail_worker)

    @pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
    def test_explicit_cpu_device(self, tmp_path: Path, device) -> None:
        runner = TinyTorchRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "seed": None, "device": device}
        )
        try:
            assert runner.device == torch.device("cpu")
            assert runner.config.get("device") == "cpu"
            assert runner.model is not None
            assert all(parameter.device.type == "cpu" for parameter in runner.model.parameters())
            prediction, loss = runner.train_step((torch.ones(2, 4), torch.zeros(2, 2)))
            assert prediction.device.type == "cpu"
            assert loss is not None and loss.device.type == "cpu"
            assert runner.train_state.global_step == 1
        finally:
            runner.close()

    @pytest.mark.parametrize("configured", ["cpu", "cuda:3", torch.device("cuda:3"), "cuda", None])
    def test_device_selection(self, runner_environment, configured):
        runner_environment(LOCAL_RANK="2")
        runner = object.__new__(TorchRunner)
        runner.config = RunnerConfig({"device": configured})
        if configured is None:
            expected = torch.device("cuda", 2) if torch.cuda.is_available() else torch.device("cpu")
        else:
            expected = torch.device(configured)
            if expected.type == "cuda" and expected.index is None:
                expected = torch.device("cuda", 2)
        assert runner.device == expected

    @pytest.mark.parametrize("device_type", ["cpu", "cuda"])
    def test_distributed_device(self, device_type):
        if device_type == "cuda":
            require_nccl_cuda(2)
        else:
            require_gloo()
        run_distributed(_selected_device_worker, worker_args=(device_type, False))

    @pytest.mark.parametrize("replica_id", [0, 1])
    def test_ft_replica_data_shards(self, runner_environment, replica_id) -> None:
        runner_environment(WORLD_SIZE="1", RANK="0")
        assert not dist.is_initialized()
        runner = object.__new__(TorchRunner)
        runner.fault_tolerance = SimpleNamespace(
            enabled=True, group_size=2, data_parallel_info=lambda degree, rank: (degree * 2, replica_id + rank)
        )
        sampler = runner.build_datasampler(list(range(4)), split="train", shuffle=False)
        assert runner.world_size == 1 and runner.rank == 0
        assert runner.distributed
        assert list(sampler) == [replica_id, replica_id + 2]

    @pytest.mark.parametrize("device_type,world_size", [("cpu", 2), ("cuda", 1), ("cuda", 2)])
    def test_ft_collective_device(self, device_type, world_size):
        if device_type == "cuda":
            require_nccl_cuda(world_size)
        else:
            require_gloo()
        run_distributed(_selected_device_worker, world_size=world_size, worker_args=(device_type, True))

    def test_preinitialized_group_rejected(self) -> None:
        require_gloo()
        run_distributed(_torch_runner_preinitialized_pg_worker, world_size=2)

    def test_nonfinite_skip_decision_is_collective(self) -> None:
        require_gloo()
        run_distributed(_torch_runner_nonfinite_skip_sync_worker, world_size=2)

    def test_inactive_rank(self):
        require_gloo()
        run_distributed(_inactive_rank_worker)

    def test_nonfinite_accumulation_sync(self) -> None:
        require_gloo()
        run_distributed(_torch_runner_nonfinite_loss_accumulation_worker, world_size=2)


# ---------------------------------------------------------------------------
# Runtime Mechanics
# ---------------------------------------------------------------------------


class TestTorchRunnerOptimization:

    @pytest.mark.parametrize("reduction", ["sum", "mean"])
    @pytest.mark.parametrize("direct", [False, True])
    def test_smoothed_zero_weight(self, runner_factory, reduction, direct):
        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=TinyTorchRunner)
        runner.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([0.0, 1.0]), label_smoothing=0.2, reduction=reduction
        )
        inputs, target = torch.eye(4)[:3], torch.tensor([0, 1, 1])
        loss = runner.criterion(runner.model(inputs), target)
        gradient = torch.autograd.grad(loss, runner.model.weight)[0]
        expected = runner.model.weight.detach() - 0.1 * gradient
        batches = [(inputs[:1], target[:1]), (inputs[1:], target[1:])]
        if direct:
            for batch in batches:
                runner.train_step(batch)
        else:
            runner.dataloaders["train"] = batches
            assert runner.train_epoch()["loss"] == pytest.approx(loss.item())
        torch.testing.assert_close(runner.model.weight, expected)
        assert runner.train_state.global_step == 1

    @pytest.mark.parametrize("criterion", [nn.CrossEntropyLoss, nn.NLLLoss])
    def test_valid_positions(self, runner_factory, criterion):
        runner = runner_factory({"device": "cpu"}, runner_type=WeightedLossRunner)
        runner.criterion = criterion(weight=torch.tensor([1.0, 2.0]))
        row = torch.tensor([1.0, 0.0]).log_softmax(0)
        scores = NestedTensor([row.view(2, 1, 1).expand(-1, n, -1) for n in (1, 3)])
        # Both padded entries have nonzero class weights but no prediction.
        labels = torch.tensor([[[0], [1], [1]], [[0], [0], [0]]])
        ref = runner.criterion(runner.model(row[:, None]).T, torch.tensor([0]))
        expected = runner.model.weight - 0.1 * torch.autograd.grad(ref, runner.model.weight)[0]

        _, evaluated = runner.evaluate_step((scores, labels))
        _, trained = runner.train_step((scores, labels))
        torch.testing.assert_close(evaluated, ref)
        torch.testing.assert_close(trained, ref)
        torch.testing.assert_close(runner.model.weight, expected)

    def test_explicit_contributions(self, runner_factory):
        class Regression(WeightedLossRunner):
            def compute_loss(self, pred, target):
                return Loss((pred - target).square().sum(), target.numel())

        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=Regression)
        runner.criterion = None
        batches = [(torch.full((n, 1), x), torch.zeros(n, 1)) for n, x in ((1, 1.0), (3, 3.0))]
        runner.dataloaders["train"] = batches
        assert runner.train_epoch()["loss"] == pytest.approx(7.0)
        assert runner.model.weight.item() == pytest.approx(-0.4)

    @pytest.mark.parametrize("override", [True, False])
    def test_batch_weights(self, runner_factory, override):
        class Weighted(TinyTorchRunner):
            def _get_loss_normalizer(self, data):
                return data["weight"]

        runner = runner_factory(
            {"device": "cpu", "accum_steps": 2}, runner_type=Weighted if override else TinyTorchRunner
        )
        runner.criterion = nn.CrossEntropyLoss()
        key = "weight" if override else "loss_normalizer"
        batches = [
            {"input": torch.full((1, 4), x), "target": torch.tensor([0]), key: weight}
            for x, weight in ((4.0, 0.0), (1.0, 1.0))
        ]
        runner.dataloaders["train"] = runner.dataloaders["val"] = batches
        ref = runner.criterion(runner.model(batches[1]["input"]), batches[1]["target"])
        expected = runner.model.weight - 0.1 * torch.autograd.grad(ref, runner.model.weight)[0]
        assert runner.evaluate_epoch("val")["loss"] == pytest.approx(ref.item())
        assert runner.train_epoch()["loss"] == pytest.approx(ref.item())
        torch.testing.assert_close(runner.model.weight, expected)

    def test_criterion_hook(self, runner_factory):
        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=TinyTorchRunner)
        runner.criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.0, 1.0]), label_smoothing=0.2)
        runner.criterion.register_forward_hook(lambda module, args, output: 2 * output)
        x, y = torch.eye(4)[:2], torch.arange(2)
        expected = runner.criterion(runner.model(x), y)
        runner.dataloaders["train"] = list(zip(x.split(1), y.split(1)))
        assert runner.train_epoch()["loss"] == pytest.approx(expected.item())

    def test_inactive_branch(self, runner_factory):
        class Branches(nn.ModuleList):
            def forward(self, index):
                return self[index](torch.ones(1, 1))

        class Branch(WeightedLossRunner):
            def compute_loss(self, pred, target):
                return Loss(pred.sum(), active=target)

            def __init__(self, config):
                super().__init__(config)
                self.model = Branches([nn.Linear(1, 1, bias=False) for _ in range(2)])
                self.optimizer = optim.SGD(self.model.parameters(), lr=0.1, weight_decay=0.5)

        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=Branch)
        ignored = runner.model[1].weight.detach().clone()
        runner.dataloaders["train"] = [(0, True), (1, False)]
        runner.train_epoch()
        torch.testing.assert_close(runner.model[1].weight, ignored)

    @pytest.mark.parametrize(
        "criterion", [nn.MSELoss(), nn.MultiLabelSoftMarginLoss(), nn.KLDivLoss(reduction="batchmean")]
    )
    def test_ragged_mean(self, runner_factory, criterion):
        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=WeightedLossRunner)
        runner.criterion = criterion
        batches = [
            NestedTensor([torch.full((n, 1), x) for n in lengths], batch_first=False)
            for lengths, x in [((1, 3), -1.0), ((3, 3), -3.0)]
        ]
        runner.dataloaders["train"] = [(x, torch.ones_like(x.tensor)) for x in batches]
        valid = torch.cat([x.values() for x in batches])
        loss = criterion(runner.model(valid), torch.ones_like(valid))
        if criterion.reduction == "batchmean":
            loss = loss * len(valid) / sum(x.size(1) for x in batches)
        expected = runner.model.weight - 0.1 * torch.autograd.grad(loss, runner.model.weight)[0]
        assert runner.train_epoch()["loss"] == pytest.approx(loss.item())
        torch.testing.assert_close(runner.model.weight, expected)

    @pytest.mark.parametrize("kind", ["mse", "ce"])
    def test_half_mean(self, runner_factory, kind):
        class HalfOutput(nn.Module):
            def forward(self, value):
                if kind == "ce":
                    value = torch.cat((value, torch.zeros_like(value)), dim=1)
                return value.half()

        runner = runner_factory({"device": "cpu", "skip_nonfinite_loss": True}, runner_type=WeightedLossRunner)
        runner.model = nn.Sequential(runner.model, HalfOutput())
        inputs = torch.full((32768, 1), 3.0)
        if kind == "ce":
            runner.criterion = nn.CrossEntropyLoss()
            targets = torch.ones(len(inputs), dtype=torch.long)
        else:
            targets = torch.zeros_like(inputs, dtype=torch.half)
        scores = runner.model(inputs).float()
        reference = runner.criterion(scores, targets if kind == "ce" else targets.float())
        weight = runner.model[0].weight
        expected = weight.detach() - 0.1 * torch.autograd.grad(reference, weight)[0]
        _, loss = runner.train_step((inputs, targets))
        torch.testing.assert_close(loss.float(), reference)
        torch.testing.assert_close(weight, expected, rtol=1e-3, atol=1e-4)

    def test_hooked_mean(self, runner_factory):
        runner = runner_factory({"device": "cpu"}, runner_type=TinyTorchRunner)
        runner.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0]), label_smoothing=0.2)
        runner.criterion.register_forward_pre_hook(
            lambda _, args, kwargs: ((args[0],), {"target": args[1]}), with_kwargs=True
        )
        runner.criterion.register_forward_hook(lambda _, args, loss: loss.square())
        x, y = torch.eye(4)[:2], torch.tensor([0, 1])
        ref = runner.criterion(runner.model(x), y)
        _, actual = runner.train_step((x, y))
        torch.testing.assert_close(actual, ref)

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_scalar_steps(self, runner_factory, reduction):
        class ScalarStep(WeightedLossRunner):
            def evaluate_step(self, data):
                pred = self.model(data["input"])
                return pred, self.criterion(pred, data["target"])

            def train_step(self, data):
                pred, loss = self.evaluate_step(data)
                self.backward(loss)
                self.step()
                return pred, loss.detach()

        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=ScalarStep)
        runner.criterion = nn.MSELoss(reduction=reduction)
        batches = []
        for value, lengths in [(1.0, (1, 0)), (3.0, (2, 1))]:
            inputs = NestedTensor([torch.full((n, 1), value) for n in lengths])
            batch = {"input": inputs, "target": torch.zeros_like(inputs.tensor)}
            if reduction == "sum":
                batch["loss_normalizer"] = sum(lengths)
            batches.append(batch)
        runner.dataloaders["val"] = runner.dataloaders["train"] = batches
        assert runner.evaluate_epoch("val")["loss"] == pytest.approx(7.0)
        assert runner.train_epoch()["loss"] == pytest.approx(7.0)
        assert runner.model.weight.item() == pytest.approx(-0.4)

    def test_custom_mean(self, runner_factory):
        class SampleLoss(nn.MSELoss):
            def forward(self, inputs, target):
                return (inputs - target).square().mean()

        runner = runner_factory({"device": "cpu", "accum_steps": 2}, runner_type=WeightedLossRunner)
        runner.criterion = SampleLoss()
        runner.dataloaders["train"] = [
            (torch.ones(1, 1), torch.zeros(1, 1)),
            (torch.full((3, 1), 3.0), torch.zeros(3, 1)),
        ]
        assert runner.train_epoch()["loss"] == pytest.approx(5.0)
        torch.testing.assert_close(runner.model.weight, torch.zeros(1, 1))

    @pytest.mark.parametrize("amp", [False, True])
    def test_discarded_adamw_update(self, amp) -> None:
        runner = TinyTorchRunner({"device": "cpu", "logging.enabled": False, "skip_nonfinite_loss": True})
        try:
            runner.optimizer = optim.AdamW(runner.model.parameters(), lr=0.1, weight_decay=0.2)
            runner._bind_optimizer_container()
            if amp:
                runner.grad_scaler = torch.amp.GradScaler("cpu", init_scale=128.0, growth_interval=2)
                runner.grad_scaler.scale(torch.zeros(()))
                scale_state = runner.grad_scaler.state_dict()
            initial = [parameter.detach().clone() for parameter in runner.model.parameters()]
            runner.train_step((torch.full((1, 4), float("inf")), torch.zeros(1, 2)))
            assert runner.optimizer.state_dict()["state"] == {}
            assert runner.train_state.global_step == 1
            for parameter, expected in zip(runner.model.parameters(), initial):
                torch.testing.assert_close(parameter, expected)
            if amp:
                assert runner.grad_scaler.state_dict() == scale_state
            runner.train_step((torch.ones(1, 4), torch.zeros(1, 2)))
            assert runner.train_state.global_step == 2
            assert runner.optimizer.state_dict()["state"]
        finally:
            runner.close()

    def test_nonfinite_loss_replacement(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False, "skip_nonfinite_loss": True})
        assert runner.model is not None
        initial_parameters = [parameter.detach().clone() for parameter in runner.model.parameters()]
        try:
            _prediction, loss = runner.train_step((torch.full((2, 4), float("inf")), torch.zeros(2, 2)))

            assert loss is not None and loss.item() == 0
            assert runner.train_state.global_step == 1
            for parameter, initial in zip(runner.model.parameters(), initial_parameters):
                torch.testing.assert_close(parameter, initial)
        finally:
            runner.close()

    def test_optimizer_step_requires_optimizer(self) -> None:
        runner = NoOptimizerTorchRunner({"logging.enabled": False})
        try:
            assert runner.optimizer is None
            with pytest.raises(ValueError, match="no optimizer"):
                runner.optimizer_step()
            assert runner.train_state.global_step == 0
        finally:
            runner.close()

    def test_fp16_requires_cuda(self):
        with pytest.raises(ValueError, match="CUDA"):
            TinyTorchRunner({"logging.enabled": False, "device": "cpu", "precision": "fp16"})

    def test_nonfinite_gradient_skip(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False, "skip_nonfinite_grad": True})
        assert runner.optimizer is not None
        assert runner.model is not None

        initial_parameters = [parameter.detach().clone() for parameter in runner.model.parameters()]
        try:
            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)
            next(runner.model.parameters()).grad.fill_(float("inf"))

            runner.step()

            for parameter, initial in zip(runner.model.parameters(), initial_parameters):
                torch.testing.assert_close(parameter, initial)
            assert runner.train_state.global_step == 0
        finally:
            runner.close()

    @pytest.mark.parametrize("warmup", [False, True])
    def test_ema_updates(self, runner_factory, warmup):
        runner = runner_factory(
            {
                "device": "cpu",
                "skip_nonfinite_grad": True,
                "ema": {"enabled": True, "decay": 0.9, "warmup": warmup, "update_every": 2},
            },
            runner_type=TinyTorchRunner,
        )
        weight = runner.model.weight
        before = weight.detach().clone()
        for grad in (1.0, float("inf"), 1.0, 1.0):
            weight.grad = torch.full_like(weight, grad)
            runner.optimizer_step()

        # Samples at committed steps 1 and 3. SGD subtracts 0.1 per step.
        decay = 1 - 3 ** (-2 / 3) if warmup else 0.9
        assert runner.ema.n_averaged.item() == 2
        torch.testing.assert_close(runner.ema.module.weight, before - 0.1 - 0.2 * (1 - decay))

    def test_clipped_gradient_norm(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False, "max_grad_norm": 1.0})
        try:
            assert runner.model is not None
            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)

            assert runner.optimizer_step() is True
            result = runner.get_step_result()
            assert "grad_norm" in result
            assert result["grad_norm"] > 0
        finally:
            runner.close()

    def test_pytorch_scheduler_step(self) -> None:
        runner = TinyStepLRTorchRunner({"logging.enabled": False})
        try:
            assert runner.scheduler is not None
            assert runner.model is not None
            initial_lr = runner.scheduler.get_last_lr()[0]

            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)

            runner.step()

            assert runner.scheduler.get_last_lr()[0] < initial_lr
        finally:
            runner.close()


class TestTorchRunnerScheduling:

    def test_danling_scheduler_step(self) -> None:
        runner = TinyTorchRunner({"logging.enabled": False, "sched": {"type": "linear", "total_steps": 8}})
        try:
            assert runner.scheduler is not None
            assert runner.model is not None
            initial_lr = runner.scheduler.get_last_lr()[0]

            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)

            runner.step()

            assert runner.scheduler.get_last_lr()[0] < initial_lr
        finally:
            runner.close()

    def test_metric_scheduler_default_interval(self) -> None:
        runner = TinyPlateauTorchRunner({"logging.enabled": False})
        try:
            assert runner.scheduler_interval == "epoch"
            assert runner.scheduler is not None
            assert runner.model is not None
            initial_lr = runner.scheduler.get_last_lr()[0]

            for parameter in runner.model.parameters():
                parameter.grad = torch.ones_like(parameter)

            runner.step()

            assert runner.scheduler.get_last_lr()[0] == pytest.approx(initial_lr)
        finally:
            runner.close()

    def test_metric_scheduler_rejects_step_interval(self) -> None:
        with pytest.raises(ValueError, match="metric-based schedulers require `sched.interval='epoch'`"):
            TinyPlateauTorchRunner({"logging.enabled": False, "sched": {"interval": "step"}})

    def test_plateau_scheduler_step(self, tmp_path: Path) -> None:
        runner = EpochSchedulerRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "epochs": 2,
                "train_splits": ["train"],
                "evaluate_splits": ["val"],
                "sched": {"type": "reduce_on_plateau", "patience": 0, "factor": 0.5},
                "val_losses": [1.0, 2.0],
            }
        )
        try:
            assert runner.optimizer is not None
            initial_lr = runner.optimizer.param_groups[0]["lr"]

            runner.train()

            assert runner.optimizer.param_groups[0]["lr"] == pytest.approx(initial_lr * 0.5)
        finally:
            runner.close()

    def test_step_mode_epoch_scheduler(self, tmp_path: Path) -> None:
        runner = TinyStepLRTorchRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "steps": 4, "sched": {"interval": "epoch"}}
        )
        try:
            runner.dataloaders["train"] = [
                (torch.ones(4), torch.zeros(2)),
                (torch.ones(4), torch.zeros(2)),
            ]

            runner.train_steps(train_splits=["train"], evaluate_splits=[])

            assert runner.scheduler is not None
            assert runner.scheduler.get_last_lr()[0] == pytest.approx(0.001)
        finally:
            runner.close()

    @pytest.mark.parametrize("interval", [0, 2])
    def test_step_validation_monitor(self, runner_factory, interval):
        runner = runner_factory(
            {"steps": 4, "sched.monitor": "val.loss", "evaluation.interval": interval, "ckpt.enabled": False},
            runner_type=TinyPlateauTorchRunner,
        )
        runner.dataloaders["train"] = [(torch.ones(4), torch.zeros(2))] * 2
        runner.dataloaders["val"] = [(torch.ones(4), torch.ones(2))]
        results = runner.train_steps(["train"], ["val"])
        assert runner.scheduler.last_epoch == (2 if interval else 1)
        assert runner.scheduler.best == min(row["val"]["loss"] for row in results.values())

    @pytest.mark.parametrize("steps", [1, 4])
    def test_scheduler_retry(self, runner_factory, steps):
        class Interrupted(optim.lr_scheduler.StepLR):
            paused = False

            def step(self, epoch=None):
                if self.paused:
                    raise RuntimeError("scheduler paused")
                super().step(epoch)

        class Runner(StreamingEpochRunner):
            def __init__(self, config):
                super().__init__(config)
                self.scheduler = Interrupted(self.optimizer, step_size=1, gamma=0.1)

        runner = runner_factory({"steps": steps, "sched.interval": "epoch", "ckpt.enabled": False}, runner_type=Runner)
        runner.dataloaders["a"] = torch_runner_module.StatefulDataLoader([1, 2, 3])
        runner.dataloaders["b"] = [4]
        runner.scheduler.paused = True
        with pytest.raises(RuntimeError, match="scheduler paused"):
            runner.train_steps(["a", "b"], [])
        assert not runner.results
        runner.scheduler.paused = False
        runner.train_steps(["a", "b"], [])
        rounds = 1 if steps == 1 else 2
        assert runner.train_state.global_step == steps
        assert runner.train_state.epoch == runner.scheduler.last_epoch == rounds
        assert runner.optimizer.param_groups[0]["lr"] == pytest.approx(0.1 ** (rounds + 1))
        assert runner.latest_result["a"]["loss"] == (1 if steps == 1 else 3)

    def test_raises_for_missing_scheduler_monitor(self, tmp_path: Path) -> None:
        runner = EpochSchedulerRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "epochs": 1,
                "train_splits": ["train"],
                "evaluate_splits": ["val"],
                "sched": {"type": "reduce_on_plateau", "monitor": "val.accuracy"},
            }
        )
        try:
            with pytest.raises(ValueError, match="sched.monitor"):
                runner.train()
        finally:
            runner.close()

    @pytest.mark.parametrize("placement", ["replicate", "partial", "shard"])
    def test_dtensor_loss(self, cpu_mesh, placement):
        from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

        layouts = {"replicate": Replicate(), "partial": Partial(), "shard": Shard(0)}
        local = torch.tensor([3.0])
        loss = DTensor.from_local(local, device_mesh=cpu_mesh, placements=[layouts[placement]], run_check=False)
        runner = TinyTorchRunner({"logging.enabled": False, "device": "cpu"})
        try:
            if placement == "shard":
                with pytest.raises(ValueError, match="Cannot reduce DTensor"):
                    runner.reduce_loss_for_logging(loss, loss_n=1)
            else:
                torch.testing.assert_close(
                    runner.reduce_loss_for_logging(loss, loss_n=1), torch.tensor(3.0, dtype=torch.float64)
                )
        finally:
            runner.close()

    def test_reduce_returns_world_mean(self) -> None:
        require_gloo()
        run_distributed(_torch_runner_reduce_worker, world_size=2)

    def test_loss_logging_reports_weighted_mean(self) -> None:
        require_gloo()
        run_distributed(_torch_runner_weighted_loss_logging_worker, world_size=2)


# ---------------------------------------------------------------------------
# Execution Loops
# ---------------------------------------------------------------------------


class TestTorchRunnerEpochExecution:

    @pytest.mark.parametrize("reduction", ["mean", "sum", "nan"])
    def test_empty_rank_normalization(self, reduction) -> None:
        require_gloo()
        run_distributed(_torch_runner_empty_token_rank_worker, worker_args=(reduction,))

    @pytest.mark.parametrize("empty_first", [False, True])
    @pytest.mark.parametrize("invalid", ["empty", "nan"])
    def test_zero_weight_preserves_accumulation(self, empty_first, invalid) -> None:
        runner = WeightedLossRunner(
            {"device": "cpu", "logging.enabled": False, "accum_steps": 2, "logging.interval": 0}
        )
        try:
            runner.model.double()
            valid = {
                "input": torch.ones(1, 1, dtype=torch.float64),
                "target": torch.zeros(1, 1, dtype=torch.float64),
                "loss_normalizer": 0.25,
            }
            empty = {
                "input": torch.empty(0, 1, dtype=torch.float64),
                "target": torch.empty(0, 1, dtype=torch.float64),
                "loss_normalizer": 0.0,
            }
            if invalid == "nan":
                empty = {
                    "input": torch.ones(1, 1, dtype=torch.float64),
                    "target": torch.full((1, 1), float("nan"), dtype=torch.float64),
                    "loss_normalizer": 0.0,
                }
            runner.dataloaders["train"] = [empty, valid] if empty_first else [valid, empty]
            result = runner.train_epoch()
            torch.testing.assert_close(runner.model.weight, torch.tensor([[0.8]], dtype=torch.float64))
            assert result["loss"] == pytest.approx(1.0)
            assert runner.train_state.global_step == 1
        finally:
            runner.close()

    @pytest.mark.parametrize("kind", ["ce", "nll", "mse", "margin", "multilabel", "softmargin", "hinge", "multimargin"])
    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_accumulated_criterion_matches_concatenated_batch(self, kind, reduction) -> None:
        runner = WeightedLossRunner(
            {"device": "cpu", "logging.enabled": False, "accum_steps": 4, "logging.interval": 0}
        )
        try:
            linear = nn.Linear(2, 2, bias=False, dtype=torch.float64)
            runner.model = nn.Sequential(linear, nn.LogSoftmax(dim=1)) if kind == "nll" else linear
            weight = torch.tensor([0.25, 1.75], dtype=torch.float64)
            runner.criterion = {
                "ce": nn.CrossEntropyLoss(weight=weight, reduction=reduction),
                "nll": nn.NLLLoss(weight=weight, reduction=reduction),
                "mse": nn.MSELoss(reduction=reduction),
                "margin": nn.MultiMarginLoss(reduction=reduction),
                "multilabel": nn.MultiLabelSoftMarginLoss(reduction=reduction),
                "softmargin": nn.SoftMarginLoss(reduction=reduction),
                "hinge": nn.HingeEmbeddingLoss(reduction=reduction),
                "multimargin": nn.MultiLabelMarginLoss(reduction=reduction),
            }[kind]
            runner.optimizer = optim.SGD(runner.model.parameters(), lr=0.1)
            runner._bind_optimizer_container()
            inputs = torch.tensor([[1.0, 2.0], [2.0, -1.0], [-1.0, 3.0], [0.5, -2.0]], dtype=torch.float64)
            if kind in ("ce", "nll"):
                target = torch.tensor([-100, 0, 1, 1])
            elif kind == "margin":
                target = torch.tensor([1, 0, 1, 1])
            elif kind == "multimargin":
                target = torch.tensor([[1, -1], [0, 1], [0, -1], [1, -1]])
            else:
                target = torch.ones_like(inputs)
            expected = [parameter.detach().clone() for parameter in runner.model.parameters()]
            loss = runner.criterion(runner.model(inputs), target)
            gradients = torch.autograd.grad(loss, tuple(runner.model.parameters()))
            runner.dataloaders["train"] = list(zip(inputs.split((1, 1, 2)), target.split((1, 1, 2))))
            runner.train_epoch()
            for parameter, initial, gradient in zip(runner.model.parameters(), expected, gradients):
                torch.testing.assert_close(parameter, initial - 0.1 * gradient)
            assert runner.train_state.global_step == 1
        finally:
            runner.close()

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_fractional_normalizers(self, reduction) -> None:
        runner = WeightedLossRunner(
            {"device": "cpu", "logging.enabled": False, "accum_steps": 2, "logging.interval": 0}
        )
        try:
            runner.model.double()
            runner.criterion = nn.MSELoss(reduction=reduction)
            runner.dataloaders["train"] = [
                {
                    "input": torch.ones(1, 1, dtype=torch.float64),
                    "target": torch.zeros(1, 1, dtype=torch.float64),
                    "loss_normalizer": 0.25,
                },
                {
                    "input": torch.full((1, 1), 3.0, dtype=torch.float64),
                    "target": torch.zeros(1, 1, dtype=torch.float64),
                    "loss_normalizer": 0.75,
                },
            ]
            runner.train_epoch()
            gradient = 2 * (0.25 + 9 * 0.75) if reduction == "mean" else 2 * (1 + 9)
            torch.testing.assert_close(runner.model.weight, torch.tensor([[1 - 0.1 * gradient]], dtype=torch.float64))
        finally:
            runner.close()

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_empty_window_preserves_update(self, reduction) -> None:
        runner = TinyStepLRTorchRunner(
            {"device": "cpu", "logging.enabled": False, "accum_steps": 2, "logging.interval": 0}
        )
        try:
            runner.criterion = nn.CrossEntropyLoss(reduction=reduction)
            runner.optimizer.param_groups[0]["weight_decay"] = 0.1
            initial = [parameter.detach().clone() for parameter in runner.model.parameters()]
            scheduler_state = runner.scheduler.state_dict()
            runner.dataloaders["train"] = [(torch.ones(1, 4), torch.full((1,), -100))] * 2
            runner.train_epoch()
            assert runner.train_state.global_step == 0
            assert runner.scheduler.state_dict() == scheduler_state
            for parameter, expected in zip(runner.model.parameters(), initial):
                torch.testing.assert_close(parameter, expected)
        finally:
            runner.close()

    def test_train_epoch_supports_unsized_loader(self) -> None:
        runner = StreamingEpochRunner({"logging.enabled": False, "logging.interval": 1024})
        try:
            runner.dataloaders["train"] = StreamingLoader(1.0, 2.0)
            result = runner.train_epoch("train")
            assert math.isfinite(result["loss"])
            assert runner.train_state.global_step == 2
        finally:
            runner.close()

    @pytest.mark.parametrize("direct", [False, True])
    def test_token_weighted_loss(self, direct) -> None:
        runner = WeightedLossRunner({"logging.enabled": False, "accum_steps": 2, "logging.interval": 0})
        runner.dataloaders["train"] = [
            (torch.ones((1, 1)), torch.zeros((1, 1))),
            (torch.full((3, 1), 3.0), torch.zeros((3, 1))),
        ]

        try:
            if direct:
                for batch in runner.dataloaders["train"]:
                    runner.train_step(batch)
            else:
                result = runner.train_epoch("train")
                assert result["loss"] == pytest.approx(7.0)
            assert runner.model is not None
            assert runner.unwrap(runner.model).weight.detach().item() == pytest.approx(-0.4)
            assert runner.train_state.global_step == 1
        finally:
            runner.close()

    def test_partial_accumulation_window(self) -> None:
        runner = WeightedLossRunner({"logging.enabled": False, "accum_steps": 4, "logging.interval": 0})
        runner.dataloaders["train"] = [
            (torch.ones((1, 1)), torch.zeros((1, 1))),
            (torch.full((3, 1), 3.0), torch.zeros((3, 1))),
        ]

        try:
            runner.train_epoch("train")
            assert runner.model is not None
            assert runner.unwrap(runner.model).weight.detach().item() == pytest.approx(-0.4)
            assert runner.train_state.global_step == 1
            assert runner.train_state.micro_step == 4
        finally:
            runner.close()

    def test_loss_weighting_uses_distributed_normalizer(self) -> None:
        class GradientScaleRunner(WeightedLossRunner):
            def _loss_normalizer_sync_divisor(self) -> int:
                return 4

            def _reduce_loss_normalizer_total(self, local_total: float) -> float:
                del local_total
                return 10.0

        runner = GradientScaleRunner({"logging.enabled": False, "accum_steps": 2})
        runner.dataloaders["train"] = [
            (torch.ones((1, 1)), torch.zeros((1, 1))),
            (torch.full((3, 1), 3.0), torch.zeros((3, 1))),
        ]

        try:
            runner.train_epoch("train")
            assert runner.model is not None
            assert runner.unwrap(runner.model).weight.detach().item() == pytest.approx(-1.24)
        finally:
            runner.close()

    def test_zero_weight_direct_step(self, runner_factory) -> None:
        runner = runner_factory({"device": "cpu"}, runner_type=WeightedLossRunner)
        runner.train_step({"input": torch.ones(1, 1), "target": torch.zeros(1, 1), "loss_normalizer": 0.0})
        assert runner.train_state.global_step == 0
        torch.testing.assert_close(runner.model.weight, torch.ones(1, 1))

    def test_explicit_loss_normalizer(self) -> None:
        runner = WeightedLossRunner({"logging.enabled": False, "accum_steps": 2})
        runner.dataloaders["train"] = [
            {"input": torch.ones((1, 1)), "target": torch.zeros((1, 1)), "loss_normalizer": 9},
            {"input": torch.full((1, 1), 3.0), "target": torch.zeros((1, 1)), "loss_normalizer": 1},
        ]

        try:
            result = runner.train_epoch("train")
            assert result["loss"] == pytest.approx(1.8)
            assert runner.model is not None
            assert runner.unwrap(runner.model).weight.detach().item() == pytest.approx(0.64)
        finally:
            runner.close()

    def test_target_loss_normalizer(self) -> None:
        runner = WeightedLossRunner({"logging.enabled": False, "accum_steps": 2})
        runner.dataloaders["train"] = [
            (torch.ones((1, 1)), torch.zeros((1, 1))),
            (torch.full((3, 1), 3.0), torch.zeros((3, 1))),
        ]

        try:
            result = runner.train_epoch("train")
            assert result["loss"] == pytest.approx(7.0)
        finally:
            runner.close()

    @pytest.mark.parametrize("objective,expected", [("implicit", 3), ("sum", 10), ("mean", 5)])
    def test_mask_loss_normalizer(self, objective, expected):
        runner = MaskWeightedLossRunner({"logging.enabled": False, "accum_steps": 2})
        if objective != "implicit":
            runner.criterion = lambda pred, _: Loss(pred.square(), None if objective == "sum" else 1)
        runner.dataloaders["train"] = [
            {
                "input": {
                    "tokens": torch.ones((1, 3), dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                }
            },
            {
                "input": {
                    "tokens": torch.full((1, 3), 3, dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 0, 0]], dtype=torch.long),
                }
            },
        ]

        try:
            result = runner.train_epoch("train")
            assert result["loss"] == pytest.approx(expected)
        finally:
            runner.close()

    def test_custom_batch_loss(self) -> None:
        runner = StreamingEpochRunner({"logging.enabled": False})
        runner.dataloaders["train"] = [1.0, 9.0]

        try:
            result = runner.train_epoch("train")
            assert result["loss"] == pytest.approx(5.0)
        finally:
            runner.close()

    def test_unlogged_cpu_telemetry(self) -> None:
        runner = TelemetryRunner({"logging.enabled": False, "logging.interval": 0})
        runner.dataloaders["train"] = [
            {
                "input": {
                    "input_ids": torch.ones((2, 3), dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long),
                },
                "target": torch.zeros((2, 1)),
            },
            {
                "input": {
                    "input_ids": torch.ones((2, 3), dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.long),
                },
                "target": torch.zeros((2, 1)),
            },
        ]

        try:
            result = runner.train_epoch("train")
            assert result["time"] > 0
            assert result["samples_per_s"] > 0
            assert "mem_alloc_mb" not in result
            assert "mem_reserved_mb" not in result
            assert "flops_per_s" not in result
            assert "mfu" not in result
        finally:
            runner.close()

    def test_nested_token_telemetry(self) -> None:
        runner = TelemetryRunner({"logging.enabled": False, "logging.interval": 0})
        runner.dataloaders["train"] = [
            {
                "input": {
                    "text": NestedTensor(
                        [torch.ones(3, dtype=torch.long), torch.ones(2, dtype=torch.long)],
                        batch_first=True,
                    )
                },
                "target": torch.zeros((2, 1)),
            },
            {
                "input": {
                    "text": NestedTensor(
                        [torch.ones(1, dtype=torch.long), torch.ones(4, dtype=torch.long)],
                        batch_first=True,
                    )
                },
                "target": torch.zeros((2, 1)),
            },
        ]

        try:
            result = runner.train_epoch("train")
            assert result["time"] > 0
            assert result["tokens_per_s"] > 0
            assert "samples_per_s" not in result
            assert "mem_alloc_mb" not in result
            assert "mem_reserved_mb" not in result
        finally:
            runner.close()

    def test_model_and_ema_mode(self, runner_factory):
        runner = runner_factory({"ema.enabled": True}, runner_type=TinyTorchRunner)
        runner.mode = "evaluate"
        assert not runner.model.training and not runner.ema.training
        runner.mode = "train"
        assert runner.model.training and runner.ema.training

    def test_evaluate_epoch_supports_unsized_loader(self) -> None:
        runner = StreamingEpochRunner({"logging.enabled": False, "logging.interval": 1024})
        try:
            runner.dataloaders["val"] = StreamingLoader(1.0, 2.0)
            result = runner.evaluate_epoch("val")
            assert math.isfinite(result["loss"])
        finally:
            runner.close()


class TestTorchRunnerLoopResultStability:

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    @pytest.mark.parametrize("failure", [None, "factory", "evaluation"])
    def test_validation_restores_rng_and_metrics(self, device, failure) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")

        class Collector:
            def __init__(self):
                self.observations = ["training"]

            def reset(self):
                self.observations.clear()

            def average(self):
                return {"score": float(len(self.observations))}

        class ValidationRunner(TinyTorchRunner):
            def write_result(self, result, split, index):
                writes.append(index)

            def build_evaluation_metrics(self):
                consume_rng()
                if failure == "factory":
                    raise RuntimeError("validation factory failed")
                return Collector()

            def evaluate_step(self, _data):
                consume_rng()
                self.metrics.observations.append("validation")
                snapshots.extend([self.state_dict(), self._export_checkpoint_local_state()])
                if failure == "evaluation":
                    raise RuntimeError("validation evaluation failed")
                return None, None

        runner = ValidationRunner({"device": device, "logging.enabled": False, "logging.interval": 0})
        try:
            runner.model = nn.Sequential(runner.model, nn.Dropout())
            runner.model.train()
            runner.model[0].eval()
            runner.ema = torch.optim.swa_utils.AveragedModel(runner.model)
            runner.ema.eval()
            runner.ema.module[0].train()
            flags = [(module, module.training) for model in (runner.model, runner.ema) for module in model.modules()]
            collector = Collector()
            runner.metrics = runner.train_metrics = runner.evaluate_metrics = collector
            meters, loaders = runner.meters, runner.dataloaders
            meters.loss.update(3.0, n=2)
            runner.split = "train"
            runner.train_state.global_step = 7
            runner.dataloaders["val"] = [None]
            python_rng, cpu_rng = random.getstate(), torch.get_rng_state()
            numpy_rng = None if torch_runner_module.np_random is None else torch_runner_module.np_random.get_state()
            cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None
            writes, snapshots = [], []

            def consume_rng():
                random.random()
                torch.rand(5)
                if torch_runner_module.np_random is not None:
                    torch_runner_module.np_random.rand(5)
                if cuda_rng is not None:
                    torch.rand(5, device=torch.cuda.current_device())

            if failure is None:
                with runner._evaluation_context(["val"]):
                    assert runner.evaluate_epoch("val")["score"] == 1
                assert writes == [7]
            else:
                with (
                    pytest.raises(RuntimeError, match=f"validation {failure} failed"),
                    runner._evaluation_context(["val"]),
                ):
                    runner.evaluate_epoch("val")
            assert runner.mode == "train" and runner.split == "train"
            assert runner.meters is meters and meters.loss.count == 2
            assert runner.dataloaders is loaders
            assert runner.metrics is runner.train_metrics is runner.evaluate_metrics is collector
            assert collector.observations == ["training"]
            assert all(module.training == flag for module, flag in flags)
            assert random.getstate() == python_rng
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng)
            if numpy_rng is not None:
                actual = torch_runner_module.np_random.get_state()
                assert actual[0] == numpy_rng[0] and actual[2:] == numpy_rng[2:]
                assert actual[1].tolist() == numpy_rng[1].tolist()
            if cuda_rng is not None:
                torch.testing.assert_close(torch.cuda.get_rng_state(), cuda_rng)
            for snapshot in snapshots:
                rng = snapshot["state"]["rng"]
                assert rng["python"] == python_rng
                torch.testing.assert_close(rng["torch_cpu"], cpu_rng)
                if cuda_rng is not None:
                    torch.testing.assert_close(rng["torch_cuda"][torch.cuda.current_device()], cuda_rng)
        finally:
            runner.close()

    @pytest.mark.parametrize("kind", ["global", "stream", "multitask", "multitask_child"])
    def test_validation_native_collector(self, kind) -> None:
        class ValidationRunner(TinyTorchRunner):
            def evaluate_step(self, _data):
                update(self.metrics, 1)
                return None, None

        runner = ValidationRunner({"device": "cpu", "logging.enabled": False, "logging.interval": 0})
        try:
            metrics = (
                GlobalMetrics(mse(), distributed=False) if kind == "global" else StreamMetrics(mse(), distributed=False)
            )
            validation_metrics = metrics
            if kind in ("multitask", "multitask_child"):
                validation_metrics = MultiTaskMetrics(task=metrics, aggregate="macro")
                metrics = MultiTaskMetrics(task=metrics, aggregate="macro")
                if kind == "multitask":
                    validation_metrics = metrics

            def update(collector, value):
                args = (torch.tensor([float(value)]), torch.zeros(1))
                (
                    collector.update({"task": args})
                    if kind in ("multitask", "multitask_child")
                    else collector.update(*args)
                )

            update(metrics, 3)
            before = metrics.average().dict()
            runner.metrics = runner.train_metrics = metrics
            runner.evaluate_metrics = validation_metrics
            runner.dataloaders["val"] = [None]

            with runner._evaluation_context(["val"]):
                result = runner.evaluate_epoch("val")
                assert result["task" if kind in ("multitask", "multitask_child") else "mse"] == pytest.approx(1)
            assert runner.metrics is runner.train_metrics is metrics
            assert runner.evaluate_metrics is validation_metrics
            assert metrics.average().dict() == before
        finally:
            runner.close()

    def test_validation_stateful_metric(self) -> None:
        from torchmetrics import MeanSquaredError

        metric = MeanSquaredError()
        training = StreamMetrics(error=metric, distributed=False)
        evaluation = StreamMetrics(error=metric, distributed=False)
        training.update(torch.tensor([3.0]), torch.zeros(1))

        class ValidationRunner(TinyTorchRunner):
            def evaluate_step(self, _data):
                self.metrics.update(torch.ones(1), torch.zeros(1))
                assert self.metrics["error"].metric.compute().item() == pytest.approx(1)
                return None, None

        runner = ValidationRunner({"device": "cpu", "logging.enabled": False, "logging.interval": 0})
        try:
            runner.metrics = runner.train_metrics = training
            runner.evaluate_metrics = evaluation
            runner.dataloaders["val"] = [None]

            with runner._evaluation_context(["val"]):
                assert runner.evaluate_epoch("val")["error"] == pytest.approx(1)
            assert runner.metrics is runner.train_metrics is training
            assert runner.evaluate_metrics is evaluation
            assert training.average()["error"] == pytest.approx(9)
            assert metric.compute().item() == pytest.approx(9)
        finally:
            runner.close()

    def test_validation_batch_sampler(self, runner_factory):
        runner = runner_factory(
            {"steps": 1, "evaluation.steps": 1, "ckpt.enabled": False}, runner_type=StreamingEpochRunner
        )
        dataset = list(range(8))
        sampler = torch.utils.data.RandomSampler(dataset, generator=torch.Generator().manual_seed(7))
        batches = torch.utils.data.BatchSampler(sampler, batch_size=1, drop_last=False)
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=batches)
        runner.dataloaders["train"] = [1]
        runner.dataloaders["val"] = loader
        runner.train_steps(["train"], ["val"])
        assert runner.latest_result["val"]["loss"] == next(iter(loader)).item()

    def test_validation_loader_origin(self) -> None:
        configuration = {
            "device": "cpu",
            "logging.enabled": False,
            "logging.interval": 0,
            "dataloader.batch_size": 1,
            "dataloader.shuffle": False,
        }

        class ValidationRunner(StatefulDatasetTorchRunner):
            def evaluate_step(self, data):
                observations.append(data[0][0, 0].item())
                checkpoints.append(copy.deepcopy(self.state_dict()))
                return None, None

        runner = ValidationRunner(configuration)
        restored = None
        try:
            runner.datasets["val"] = torch.utils.data.TensorDataset(
                torch.arange(4.0).view(4, 1).expand(4, 4), torch.zeros(4, 2)
            )
            runner.build_dataloaders()
            train, val = runner.dataloaders["train"], runner.dataloaders["val"]
            train_iterator, val_iterator = iter(train), iter(val)
            for _ in range(2):
                next(train_iterator)
                next(val_iterator)
            observations, checkpoints = [], []

            for _ in range(2):
                with runner._evaluation_context(["val"]):
                    runner.evaluate_steps("val", steps=2)
            assert observations == [0, 1, 0, 1]
            assert runner.dataloaders["train"] is train and runner.dataloaders["val"] is val
            assert next(train_iterator).item() == 2
            assert next(val_iterator)[0][0, 0].item() == 2
            assert all(set(checkpoint["dataloaders"]) == {"train", "val"} for checkpoint in checkpoints)
            restored = StatefulDatasetTorchRunner(configuration)
            restored.datasets["val"] = runner.datasets["val"]
            restored.build_dataloaders()
            restored.load_checkpoint(checkpoints[0])
            assert next(iter(restored.dataloaders["train"])).item() == 2
            assert next(iter(restored.dataloaders["val"]))[0][0, 0].item() == 2
        finally:
            runner.close()
            if restored is not None:
                restored.close()

    @pytest.mark.parametrize("factory", [False, True])
    def test_validation_requires_independent_collector(self, factory) -> None:
        class InvalidCollectorRunner(TinyTorchRunner):
            def build_evaluation_metrics(self):
                return collector if factory else super().build_evaluation_metrics()

        runner = InvalidCollectorRunner({"device": "cpu", "logging.enabled": False})
        try:
            collector = object()
            runner.metrics = runner.train_metrics = runner.evaluate_metrics = collector
            runner.dataloaders["val"] = [None]
            with (
                pytest.raises(TypeError, match="fresh collector|training collector"),
                runner._evaluation_context(["val"]),
            ):
                pytest.fail("a shared collector must not be reset by validation")
            assert runner.metrics is runner.train_metrics is runner.evaluate_metrics is collector
            assert runner.mode == "train"
        finally:
            runner.close()

    def test_validation_stream_origin(self) -> None:
        class StreamingRunner(StreamingEpochRunner):
            fresh_stream = False

            def build_evaluation_dataloader(self, split):
                if self.fresh_stream:
                    return StreamingLoader(4.0, 6.0)
                return super().build_evaluation_dataloader(split)

        runner = StreamingRunner({"device": "cpu", "logging.enabled": False, "logging.interval": 0})
        try:
            stream = iter([1.0, 2.0, 3.0])
            runner.dataloaders["val"] = stream
            assert next(stream) == 1
            with pytest.raises(TypeError, match="build_evaluation_dataloader"), runner._evaluation_context(["val"]):
                pytest.fail("one-shot streams need a fresh-origin factory")
            runner.fresh_stream = True
            for _ in range(2):
                with runner._evaluation_context(["val"]):
                    assert runner.evaluate_steps("val", steps=2)["loss"] == pytest.approx(5)
            assert runner.dataloaders["val"] is stream and next(stream) == 2
        finally:
            runner.close()

    @pytest.mark.parametrize("steps", [None, 0, 1])
    def test_evaluation_meter_schema(self, steps) -> None:
        class Collector:
            def __init__(self):
                self.observations = ["previous"]

            def reset(self):
                self.observations.clear()

            def average(self):
                return {"loss.avg": 7.0}

        class ValidationRunner(TinyTorchRunner):
            def evaluate_step(self, _data):
                self.evaluate_metrics.observations.append("validation")
                return None, None

        runner = ValidationRunner({"logging.enabled": False, "logging.interval": 0})
        try:
            collector = Collector()
            runner.evaluate_metrics = collector
            runner.meters.loss.update(3.0)
            runner.meters.lr.update(0.1)
            runner.meters.grad_norm.update(1.0)
            runner.dataloaders["val"] = [None]

            result = runner.evaluate_epoch("val") if steps is None else runner.evaluate_steps("val", steps=steps)
            assert result["loss.avg"] == 7.0
            assert "lr" not in result and "grad_norm" not in result
            assert runner.mode == "evaluate" and runner.split == "val"
            assert runner.metrics is runner.evaluate_metrics is collector
            assert collector.observations == ([] if steps == 0 else ["validation"])
            assert runner.get_epoch_result()["loss.avg"] == 7.0
        finally:
            runner.close()

    @pytest.mark.parametrize("operation,split", [("train_epoch", "train"), ("evaluate_epoch", "val")])
    @pytest.mark.parametrize("interval", [0, 1, 2])
    def test_epoch_result_interval(self, operation, split, interval):
        runner = StreamingEpochRunner({"logging.enabled": False, "logging.interval": interval})
        try:
            runner.dataloaders[split] = [1.0, 2.0, 3.0]
            assert getattr(runner, operation)(split)["loss"] == pytest.approx(2.0)
        finally:
            runner.close()

    def test_zero_weight_evaluation(self) -> None:
        class ZeroWeightedEvaluationRunner(StreamingEpochRunner):
            def _get_loss_normalizer(self, data):
                return int(data[1])

            def evaluate_step(self, data):
                return None, torch.tensor(float(data[0]))

        runner = ZeroWeightedEvaluationRunner({"logging.enabled": False, "logging.interval": 0})
        try:
            runner.dataloaders["val"] = [(1.0, 1), (100.0, 0)]
            result = runner.evaluate_epoch("val")
            assert result["loss"] == pytest.approx(1.0)
        finally:
            runner.close()


class TestTorchRunnerStepExecution:

    def test_split_boundary_resume(self, tmp_path: Path) -> None:
        class BoundaryRunner(TinyTorchRunner):
            def __init__(self, config):
                super().__init__(config)
                self.datasets["train"] = [(torch.full((4,), float(value)), torch.zeros(2)) for value in (1, 2)]
                self.consumed = []
                self.interrupt = False

            def train_step(self, data):
                self.consumed.append(int(data[0][0, 0].item()))
                return super().train_step(data)

            def save_checkpoint(self, *args, **kwargs):
                super().save_checkpoint(*args, **kwargs)
                if self.interrupt and self.train_state.global_step == 2:
                    raise SystemExit

        config = {
            "device": "cpu",
            "seed": 42,
            "steps": 4,
            "logging.enabled": False,
            "logging.interval": 0,
            "dataloader": {"batch_size": 1, "shuffle": False},
            "ckpt": {"backend": "file", "async_mode": "disabled", "interval": 2},
        }
        baseline = BoundaryRunner({**config, "workspace.dir": str(tmp_path / "baseline")})
        source = BoundaryRunner({**config, "workspace.dir": str(tmp_path / "resumed")})
        restored = None
        try:
            baseline.train_steps(["train"], [])
            source.interrupt = True
            with pytest.raises(SystemExit):
                source.train_steps(["train"], [])
            checkpoint = Path(source.workspace.checkpoint_dir) / "latest.pth"
            source.close()

            restored = BoundaryRunner({**config, "workspace.dir": str(tmp_path / "resumed")})
            restored.load_checkpoint(checkpoint)
            restored.train_steps(["train"], [])

            assert source.consumed + restored.consumed == baseline.consumed == [1, 2, 1, 2]
            assert restored.train_state.global_step == restored.train_state.micro_step == 4
            for actual, expected in zip(restored.model.parameters(), baseline.model.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        finally:
            baseline.close()
            source.close()
            if restored is not None:
                restored.close()

    def test_step_result_interval(self, tmp_path: Path) -> None:
        runner = StreamingEpochRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "steps": 3, "logging.interval": 2}
        )
        try:
            runner.dataloaders["train"] = [1.0, 2.0, 3.0]
            runner.train_steps(train_splits=["train"], evaluate_splits=[])
            assert runner.results[runner.train_state.global_step]["train"]["loss"] == pytest.approx(2.0)
        finally:
            runner.close()

    def test_step_checkpoint_exports(self, tmp_path: Path) -> None:
        runner = StreamingEpochRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "steps": 1,
                "ckpt.async_mode": "disabled",
                "ckpt.export_dtype": "fp16",
            }
        )
        try:
            runner.model = nn.Linear(1, 1)
            token_ids = torch.tensor([2049, 70563])
            runner.model.register_buffer("token_ids", token_ids)
            runner.dataloaders["train"] = [1.0]
            runner.train_steps(train_splits=["train"], evaluate_splits=[])

            checkpoint_dir = Path(runner.workspace.checkpoint_dir)
            latest_payload = torch.load(checkpoint_dir / "latest.pth", map_location="cpu", weights_only=False)
            assert "runner" in latest_payload
            assert "optimizer" in latest_payload
            assert latest_payload["model"]["weight"].dtype == torch.float32

            model_payload = torch.load(checkpoint_dir / "model.pth", map_location="cpu", weights_only=False)
            assert "model" in model_payload
            assert model_payload["model"]["weight"].dtype == torch.float16
            torch.testing.assert_close(model_payload["model"]["token_ids"], token_ids)
        finally:
            runner.close()

    def test_accumulated_update_logging(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        runner = StreamingEpochRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "steps": 2,
                "accum_steps": 2,
                "logging.interval": 2,
            }
        )
        runner.dataloaders["train"] = [1.0, 2.0, 3.0, 4.0]

        try:
            runner.train_steps(train_splits=["train"], evaluate_splits=[])
            assert capsys.readouterr().out.count("training on train [2/2]") == 1
        finally:
            runner.close()

    @pytest.mark.parametrize("next_split", [False, True])
    def test_zero_weight_split(self, runner_factory, next_split):
        runner = runner_factory({"device": "cpu", "steps": 1, "ckpt.enabled": False}, runner_type=WeightedLossRunner)
        batch = {"input": torch.ones(1, 1), "target": torch.zeros(1, 1)}
        runner.dataloaders["empty"] = [{**batch, "loss_normalizer": 0.0}]
        if next_split:
            runner.dataloaders["valid"] = [batch]
            runner.train_steps(["empty", "valid"], [])
            assert runner.train_state.global_step == 1
            torch.testing.assert_close(runner.model.weight, torch.tensor([[0.8]]))
        else:
            with pytest.warns(RuntimeWarning, match="no progress"):
                runner.train_steps(["empty"], [])
            assert runner.train_state.global_step == 0
            torch.testing.assert_close(runner.model.weight, torch.ones(1, 1))

    @pytest.mark.parametrize("resume", [False, True])
    def test_retry_empty_pass(self, runner_factory, resume):
        config = {"device": "cpu", "steps": 1, "ckpt": {"backend": "file", "async_mode": "disabled"}}
        runner = runner_factory(config, runner_type=WeightedLossRunner)
        batch = {"input": torch.ones(1, 1), "target": torch.zeros(1, 1)}
        runner.dataloaders["train"] = [{**batch, "loss_normalizer": 0.0}]
        with pytest.warns(RuntimeWarning, match="no progress"):
            runner.train_steps(["train"], [])
        if resume:
            checkpoint = Path(runner.workspace.checkpoint_dir) / "latest.pth"
            runner = runner_factory(config, runner_type=WeightedLossRunner)
            runner.load_checkpoint(checkpoint)
        runner.dataloaders["train"] = [batch]
        runner.train_steps(["train"], [])
        assert runner.train_state.global_step == 1
        torch.testing.assert_close(runner.model.weight, torch.tensor([[0.8]]))

    @pytest.mark.parametrize("recovers", [True, False])
    def test_rejected_pass(self, runner_factory, recovers):
        runner = runner_factory(
            {"device": "cpu", "steps": 1, "skip_nonfinite_grad": True, "ckpt.enabled": False},
            runner_type=WeightedLossRunner,
        )
        x = torch.ones(1, 1)
        invalid = torch.full_like(x, float("nan"))
        targets = iter([invalid, torch.zeros_like(x) if recovers else invalid])

        class Loader:
            def __iter__(self):
                yield x, next(targets)

        runner.dataloaders["a"] = Loader()
        runner.dataloaders["b"] = [(x, 2 * x)]
        runner.train_steps(["a", "b"], [])
        assert runner.train_state.global_step == 1
        torch.testing.assert_close(runner.model.weight, x * (0.8 if recovers else 1.2))

    def test_shared_split_budget(self, tmp_path: Path) -> None:
        runner = StreamingEpochRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "steps": 2, "logging.interval": 0}
        )
        try:
            runner.dataloaders["a"] = [1.0, 2.0, 3.0]
            runner.dataloaders["b"] = [10.0, 20.0, 30.0]

            runner.train_steps(train_splits=["a", "b"], evaluate_splits=[])

            result = runner.results[runner.train_state.global_step]
            assert runner.train_state.global_step == 2
            assert result["a"]["loss"] == pytest.approx(1.0)
            assert result["b"]["loss"] == pytest.approx(10.0)
        finally:
            runner.close()

    def test_loader_epoch_rollover(self, tmp_path: Path) -> None:
        class EpochAwareLoader:
            batch_sampler = None

            def __init__(self) -> None:
                self.epoch = 0
                self.sampler = self

            def set_epoch(self, epoch: int) -> None:
                self.epoch = int(epoch)

            def __iter__(self):
                base = self.epoch * 10
                return iter([float(base + 1), float(base + 2), float(base + 3)])

            def __len__(self) -> int:
                return 3

        runner = StreamingEpochRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "steps": 4, "logging.interval": 0}
        )
        try:
            loader = EpochAwareLoader()
            runner.dataloaders["train"] = loader
            runner.train_steps(train_splits=["train"], evaluate_splits=[])

            result = runner.results[runner.train_state.global_step]["train"]
            assert runner.train_state.global_step == 4
            assert result["loss"] == pytest.approx(11.0)
        finally:
            runner.close()

    def test_rollover_progress(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        runner = StreamingEpochRunner(
            {"logging.enabled": False, "workspace.root": str(tmp_path), "steps": 3, "logging.interval": 1}
        )
        runner.dataloaders["train"] = StreamingLoader(1.0, 2.0)

        try:
            runner.train_steps(train_splits=["train"], evaluate_splits=[])
            output = capsys.readouterr().out
            positions = [output.index(f"training on train [{step}/3]") for step in (1, 2, 3)]
            assert positions == sorted(positions)
        finally:
            runner.close()


class TestPeriodicEvaluation:

    def test_validation_budget(self, tmp_path):
        class RecordingRunner(StreamingEpochRunner):
            def __init__(self, config):
                super().__init__(config)
                self.validation = []

            def evaluate_step(self, data):
                self.validation.append(self.train_state.global_step)
                return super().evaluate_step(data)

        runner = RecordingRunner(
            {
                "device": "cpu",
                "workspace.dir": str(tmp_path),
                "logging.enabled": False,
                "steps": 2,
                "evaluation.steps": 1,
                "ckpt.enabled": False,
            }
        )
        try:
            runner.dataloaders["train"] = [1.0, 2.0]
            runner.dataloaders["val"] = [3.0, 4.0]
            runner.train_steps(["train"], ["val"])
            assert runner.validation == [2]
        finally:
            runner.close()

    def test_validation_cadence_and_best(self, tmp_path):
        class ScoredRunner(WeightedLossRunner):
            def __init__(self, config):
                super().__init__(config)
                self.validation = []
                self.validated_weights = {}

            def evaluate_step(self, data):
                del data
                step = self.train_state.global_step
                self.validation.append((self.split, step, self.train_state.micro_step))
                self.validated_weights[step] = self.model.weight.detach().clone()
                return None, torch.tensor({0: 0.5, 2: 0.1, 3: 0.9}[step])

        runner = ScoredRunner(
            {
                "device": "cpu",
                "workspace.dir": str(tmp_path),
                "logging.enabled": False,
                "logging.interval": 0,
                "steps": 3,
                "accum_steps": 2,
                "skip_nonfinite_grad": True,
                "evaluation": {"interval": 2, "steps": 1},
                "score": {"split": "val", "mode": "min"},
                "ckpt": {"backend": "file", "interval": 1, "async_mode": "disabled"},
            }
        )
        try:
            good = (torch.ones(1, 1), torch.zeros(1, 1))
            runner.dataloaders["train"] = [(torch.ones(1, 1), torch.full((1, 1), float("nan"))), *[good] * 7]
            runner.dataloaders["val"] = [good, good]
            runner.dataloaders["other"] = [good, good]
            runner.train_steps(["train"], ["val", "other"])
            assert runner.validation == [
                (split, step, micro) for step, micro in ((2, 6), (3, 8)) for split in ("val", "other")
            ]
            assert list(runner.results) == [2, 3]
            assert runner.best_index == 2
            checkpoint = torch.load(Path(runner.workspace.checkpoint_dir) / "best.pth", weights_only=False)
            assert checkpoint["state"]["train"]["global_step"] == 2
            assert checkpoint["state"]["train"]["last_evaluation_step"] == 2
            assert {"val", "other"} <= checkpoint["results"][2].keys()
            torch.testing.assert_close(checkpoint["model"]["weight"], runner.validated_weights[2])
        finally:
            runner.close()

    @pytest.mark.parametrize("interval", [0, 1])
    def test_epoch_validation_indices(self, tmp_path, interval):
        writes = []

        class EpochRunner(StreamingEpochRunner):
            def __init__(self, config):
                super().__init__(config)
                self.validated_steps = []

            def write_result(self, result, split, steps=None):
                if split == "val":
                    writes.append(steps)

            def evaluate_step(self, data):
                self.validated_steps.append(self.train_state.global_step)
                return super().evaluate_step(data)

        runner = EpochRunner(
            {
                "device": "cpu",
                "workspace.dir": str(tmp_path),
                "logging.enabled": False,
                "logging.interval": 0,
                "epochs": 2,
                "evaluation.interval": interval,
                "ckpt.enabled": False,
            }
        )
        try:
            runner.dataloaders["train"] = [1.0, 2.0]
            runner.dataloaders["val"] = [3.0]
            runner.train_epochs(["train"], ["val"])
            assert runner.validated_steps == ([1, 2, 3, 4] if interval else [2, 4])
            assert writes == list(runner.results) == ([1, 2, 3, 4] if interval else [0, 1])
            trained = [step for step, result in runner.results.items() if "train" in result]
            assert trained == ([2, 4] if interval else [0, 1])
        finally:
            runner.close()

    @pytest.mark.parametrize(
        "steps,interval,error",
        [(1, 0, RuntimeError), (1, 1, RuntimeError), (2, 1, RuntimeError), (2, 1, KeyboardInterrupt)],
    )
    def test_validation_split_failure(self, runner_factory, steps, interval, error):
        class Loader(torch_runner_module.StatefulDataLoader):
            def load_state_dict(self, state):
                super().load_state_dict(state)
                self.worker_seed = torch.randint(2**31, ()).item()

        class FailingRunner(StreamingEpochRunner):
            fail = True

            def evaluate_step(self, data):
                if self.fail and self.split == "broken":
                    raise error("validation failed")
                return super().evaluate_step(data)

        runner = runner_factory(
            {
                "device": "cpu",
                "steps": steps,
                "evaluation.interval": interval,
                "ckpt": {"backend": "file", "async_mode": "disabled"},
            },
            runner_type=FailingRunner,
        )
        samples = [1.0, 5.0]
        runner.dataloaders["train"] = Loader(samples, batch_size=None, generator=torch.Generator())
        runner.dataloaders["val"] = [2.0]
        runner.dataloaders["broken"] = [3.0]
        rng = torch.get_rng_state()
        with pytest.raises(error, match="validation failed"):
            runner.train_steps(["train"], ["val", "broken"])
        assert torch.equal(torch.get_rng_state(), rng)
        assert not runner.results
        assert runner.train_state.last_evaluation_step is None
        assert runner.mode == torch_runner_module.RunnerMode.train

        runner.fail = False
        runner.train_steps(["train"], ["val", "broken"])
        assert runner.train_state.global_step == steps
        assert runner.train_state.epoch == 1
        assert list(runner.results) == list(range(1, steps + 1))
        assert runner.latest_result["train"]["loss"] == sum(samples[:steps]) / steps
        assert [runner.latest_result[split]["loss"] for split in ("val", "broken")] == [2, 3]
        for name in ("latest.pth", "model.pth"):
            assert (Path(runner.workspace.checkpoint_dir) / name).is_file()
        runner.load_checkpoint(Path(runner.workspace.checkpoint_dir) / "latest.pth")
        assert torch.equal(torch.get_rng_state(), rng)

    @pytest.mark.parametrize("interval", [1, 2])
    def test_validation_checkpoint_history(self, tmp_path, interval):
        class ScoredRunner(StreamingEpochRunner):
            def evaluate_step(self, data):
                del data
                step = self.train_state.global_step
                if step == 4:
                    assert not (Path(self.workspace.checkpoint_dir) / "ckpt-e000002.pth").exists()
                return None, torch.tensor(0.1 if step == 1 else 0.9)

        runner = ScoredRunner(
            {
                "device": "cpu",
                "workspace.dir": str(tmp_path),
                "logging.enabled": False,
                "logging.interval": 0,
                "epochs": 2,
                "evaluation.interval": 1,
                "score.split": "val",
                "ckpt": {"backend": "file", "interval": interval, "async_mode": "disabled"},
            }
        )
        try:
            runner.dataloaders["train"] = [1.0, 2.0]
            runner.dataloaders["val"] = [3.0]
            runner.train_epochs(["train"], ["val"])
            checkpoints = Path(runner.workspace.checkpoint_dir)
            assert sorted(path.name for path in checkpoints.glob("ckpt-e*.pth")) == [
                f"ckpt-e{epoch:06d}.pth" for epoch in range(interval, 3, interval)
            ]
            best = torch.load(checkpoints / "best.pth", weights_only=False)
            latest = torch.load(checkpoints / "latest.pth", weights_only=False)
            assert best["state"]["train"]["global_step"] == 1
            assert latest["state"]["train"]["global_step"] == 4
            assert latest["state"]["train"]["epoch"] == 2
        finally:
            runner.close()

    @pytest.mark.parametrize("backend", ["file", "dcp"])
    @pytest.mark.parametrize(
        "boundary,interval,collector,during_validation",
        [
            ("epochs", 2, StreamMetrics, False),
            ("epochs", 3, GlobalMetrics, False),
            ("steps", 3, StreamMetrics, False),
            ("epochs", 1, StreamMetrics, True),
            ("epochs", 0, StreamMetrics, True),
            ("steps", 3, StreamMetrics, True),
            ("steps", 4, GlobalMetrics, True),
            ("steps", 0, StreamMetrics, True),
        ],
    )
    def test_split_resume(self, runner_factory, tmp_path, backend, boundary, interval, collector, during_validation):
        class SplitRunner(TinyTorchRunner):
            def __init__(self, config):
                super().__init__(config)
                self.seen = []
                self.interrupt = False
                self.train_metrics = collector(mse(), distributed=False)
                for split, values in (("a", (1, 2, 3)), ("b", (4, 5, 6)), ("val", (7, 8))):
                    self.datasets[split] = [(torch.full((4,), n / 10), torch.zeros(2)) for n in values]

            def train_step(self, data):
                if self.interrupt and not during_validation and self.train_state.global_step == interval:
                    raise SystemExit
                self.seen.append((self.split, data[0][0, 0].item()))
                return super().train_step(data)

            def write_result(self, result, split, steps=None):
                if self.interrupt and during_validation and split == "val":
                    self.save_checkpoint(force=True)
                    raise SystemExit
                super().write_result(result, split, steps)

        def build(name):
            return runner_factory(
                {
                    "device": "cpu",
                    "seed": 42,
                    boundary: 1 if boundary == "epochs" else 4,
                    "accum_steps": 2,
                    "train_splits": ["a", "b"],
                    "evaluation.interval": interval,
                    "logging.interval": 0,
                    "workspace.dir": str(tmp_path / name),
                    "dataloader": {"batch_size": 1, "shuffle": False},
                    "ckpt": {"backend": backend, "async_mode": "disabled"},
                },
                runner_type=SplitRunner,
            )

        baseline, source = build("baseline"), build("resumed")
        source.model.load_state_dict(baseline.model.state_dict())
        baseline.train()
        source.interrupt = True
        with pytest.raises(SystemExit):
            source.train()
        restored = build("resumed")
        checkpoint = Path(source.workspace.checkpoint_dir) / "latest.pth" if backend == "file" else "latest"
        restored.load_checkpoint(checkpoint)
        restored.train()
        assert source.seen + restored.seen == baseline.seen
        assert list(restored.results) == list(baseline.results)
        assert restored.latest_result["val"]["loss"] == baseline.latest_result["val"]["loss"]
        assert restored.train_state.global_step == baseline.train_state.global_step == 4
        for split in ("a", "b"):
            assert restored.latest_result[split]["loss"] == baseline.latest_result[split]["loss"]
            assert restored.latest_result[split]["mse"] == baseline.latest_result[split]["mse"]
        torch.testing.assert_close(restored.model.state_dict(), baseline.model.state_dict())

    @pytest.mark.parametrize("backend", ["file", "dcp"])
    def test_resume_patience(self, runner_factory, tmp_path, backend):
        class ScoredRunner(TinyTorchRunner):
            def __init__(self, config):
                super().__init__(config)
                self.datasets["train"] = [(torch.ones(4), torch.zeros(2))]

            def evaluate_epoch(self, split):
                return {"loss": float(self.train_state.epoch)}

        def build(path):
            return runner_factory(
                {
                    "device": "cpu",
                    "epochs": 5,
                    "score": {"split": "val", "patience": 1, "mode": "min"},
                    "workspace.dir": str(path),
                    "dataloader.batch_size": 1,
                    "ckpt": {"backend": backend, "interval": 1, "async_mode": "disabled"},
                },
                runner_type=ScoredRunner,
            )

        baseline = build(tmp_path / "baseline")
        baseline.train_epochs(["train"], ["val"])
        suffix = "pth" if backend == "file" else "pointer"
        checkpoint = Path(baseline.workspace.checkpoint_dir) / f"ckpt-e000002.{suffix}"
        resumed = build(tmp_path / "resumed")
        resumed.load_checkpoint(checkpoint)
        resumed.train_epochs(["train"], ["val"])
        assert resumed.train_state.global_step == baseline.train_state.global_step == 3
        torch.testing.assert_close(resumed.model.state_dict(), baseline.model.state_dict())

    def test_stochastic_validation_resume(self, tmp_path):
        class StochasticRunner(TinyTorchRunner):
            def __init__(self, config):
                super().__init__(config)
                self.model = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.4), nn.Linear(8, 2))
                self.optimizer = optim.Adam(self.model.parameters(), lr=0.01)
                self.datasets["train"] = [(torch.full((4,), index / 10), torch.zeros(2)) for index in range(8)]
                self.datasets["val"] = [(torch.ones(4), torch.zeros(2))] * 4
                self.seen = []
                self.validation = []
                self.interrupt = False

            def train_step(self, data):
                self.seen.extend(data[0][:, 0].tolist())
                noise = random.random() + float(torch_runner_module.np_random.random())
                return super().train_step((data[0] + noise, data[1]))

            def evaluate_step(self, data):
                self.validation.append(self.train_state.global_step)
                random.random()
                torch_runner_module.np_random.random()
                torch.rand(3)
                return super().evaluate_step(data)

            def save_checkpoint(self, *args, **kwargs):
                super().save_checkpoint(*args, **kwargs)
                if self.interrupt and self.train_state.global_step == 2:
                    raise RuntimeError("pause after saved validation")

        def build(path, interval):
            torch.manual_seed(42)
            return StochasticRunner(
                {
                    "device": "cpu",
                    "seed": 42,
                    "workspace.dir": str(path),
                    "logging.enabled": False,
                    "logging.interval": 0,
                    "steps": 4,
                    "accum_steps": 2,
                    "dataloader.batch_size": 2,
                    "evaluation": {"interval": interval, "steps": 1},
                    "ckpt": {"backend": "file", "interval": 0, "async_mode": "disabled"},
                }
            )

        def snapshot(runner):
            return (
                copy.deepcopy(runner.model.state_dict()),
                copy.deepcopy(runner.optimizer.state_dict()),
                torch.rand(3),
                random.random(),
                float(torch_runner_module.np_random.random()),
            )

        baseline = build(tmp_path / "baseline", 0)
        try:
            baseline.train_steps(["train"], [])
            expected, seen = snapshot(baseline), baseline.seen
        finally:
            baseline.close()
        uninterrupted = build(tmp_path / "uninterrupted", 2)
        try:
            uninterrupted.train_steps(["train"], ["val"])
            torch.testing.assert_close(snapshot(uninterrupted), expected, rtol=0, atol=0)
            assert uninterrupted.validation == [2, 4]
            assert uninterrupted.seen == seen
        finally:
            uninterrupted.close()
        source = build(tmp_path / "resumed", 2)
        checkpoint = Path(source.workspace.checkpoint_dir) / "latest.pth"
        try:
            source.interrupt = True
            with pytest.raises(RuntimeError, match="pause after saved validation"):
                source.train_steps(["train"], ["val"])
            consumed = source.seen
        finally:
            source.close()
        restored = build(tmp_path / "resumed", 2)
        try:
            restored.load_checkpoint(checkpoint)
            restored.train_steps(["train"], ["val"])
            assert restored.validation == [4]
            assert consumed + restored.seen == seen
            torch.testing.assert_close(snapshot(restored), expected, rtol=0, atol=0)
        finally:
            restored.close()

    @pytest.mark.parametrize("source_interval", [0, 1])
    def test_resume_index_convention(self, tmp_path, source_interval):
        config = {"device": "cpu", "logging.enabled": False, "epochs": 2, "ckpt.enabled": False}
        source = StreamingEpochRunner(
            {**config, "workspace.dir": str(tmp_path / "source"), "evaluation.interval": source_interval}
        )
        restored = StreamingEpochRunner(
            {**config, "workspace.dir": str(tmp_path / "restored"), "evaluation.interval": 1 - source_interval}
        )
        try:
            source.append_result({"val": {"loss": 0.1}}, index=0)
            with pytest.raises(ValueError, match="cannot mix epoch-indexed and global-step-indexed"):
                restored.load_state_dict(source.state_dict())
        finally:
            source.close()
            restored.close()


class TestTorchRunnerStepEvaluation:

    def test_evaluation_step_result_interval(self) -> None:
        runner = StreamingEpochRunner({"logging.enabled": False, "logging.interval": 2})
        try:
            runner.dataloaders["val"] = [1.0, 2.0, 3.0]
            result = runner.evaluate_steps("val", steps=3)
            assert result["loss"] == pytest.approx(2.0)
        finally:
            runner.close()


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


class TestTorchRunnerSignalsAndShutdown:

    @pytest.mark.parametrize("step_mode", [False, True])
    @pytest.mark.parametrize("before_loop", [False, True])
    def test_sigterm_batch_resume(self, tmp_path, step_mode, before_loop) -> None:
        class ShutdownRunner(StreamingEpochRunner):
            def __init__(self, config):
                super().__init__(config)
                self.datasets["train"] = list(range(8))
                self.consumed = []
                self.request_signal = not before_loop

            def train_step(self, data):
                self.consumed.append(int(data.item()))
                if self.request_signal:
                    self.request_signal = False
                    self.supervisor.request_shutdown(signal.SIGTERM, None)
                return super().train_step(data)

        config = {
            "device": "cpu",
            "logging.enabled": False,
            "logging.interval": 0,
            "workspace.dir": str(tmp_path),
            "accum_steps": 3,
            "steps": 3,
            "dataloader": {"batch_size": 1, "shuffle": False},
            "ckpt": {"backend": "file", "async_mode": "disabled"},
        }
        source = ShutdownRunner(config)
        checkpoint_path = Path(source.workspace.checkpoint_dir) / "latest.pth"
        try:
            if before_loop:
                source.supervisor.request_shutdown(signal.SIGTERM, None)
            with pytest.raises(SystemExit):
                source.train_steps(["train"], []) if step_mode else source.train_epoch()
            assert source.consumed == ([] if before_loop else [0, 1, 2])
            consumed = source.consumed
        finally:
            source.close()
        restored = ShutdownRunner(config)
        try:
            restored.request_signal = False
            restored.load_checkpoint(checkpoint_path)
            restored.train_steps(["train"], []) if step_mode else restored.train_epoch()
            assert consumed + restored.consumed == list(range(8))
            assert restored.train_state.global_step == 3
        finally:
            restored.close()

    def test_recovery_loader_window(self, tmp_path) -> None:
        class RecoveryRunner(StreamingEpochRunner):
            def __init__(self, config):
                super().__init__(config)
                self.datasets["train"] = list(range(8))
                self.consumed = []

            def train_step(self, data):
                self.consumed.append(int(data.item()))
                return super().train_step(data)

        runner = RecoveryRunner(
            {
                "device": "cpu",
                "logging.enabled": False,
                "logging.interval": 0,
                "workspace.dir": str(tmp_path),
                "steps": 2,
                "ckpt.enabled": False,
                "dataloader": {"batch_size": 1, "shuffle": False},
            }
        )
        try:
            states = {}
            iterator = iter(runner.dataloaders["train"])
            for index in range(5):
                next(iterator)
                if index in (1, 4):
                    states[len(states)] = runner.dataloaders.state_dict()

            class Recovery:
                enabled = False
                replicate_process_group = None

                def begin_step(self):
                    state = states.pop(runner.train_state.global_step, None)
                    if state is not None:
                        runner.load_dataloaders(state)

                def close(self):
                    pass

            runner.fault_tolerance = Recovery()
            runner.train_steps(["train"], [])
            assert runner.consumed == [2, 5]
            assert runner.train_state.global_step == 2
        finally:
            runner.close()

    @pytest.mark.parametrize("accum_steps,shuffle", [(1, False), (2, False), (2, True)])
    def test_step_mode_split_resume(self, tmp_path, accum_steps, shuffle) -> None:
        class SplitRunner(StreamingEpochRunner):
            def __init__(self, config):
                super().__init__(config)
                self.consumed = []
                self.interrupt = False

            def train_step(self, data):
                self.consumed.append((self.split, int(data.item()), torch.rand(()).item()))
                result = super().train_step(data)
                if self.interrupt and self.train_state.global_step == 6:
                    self.supervisor.request_shutdown(signal.SIGTERM, None)
                return result

        def build(path):
            runner = SplitRunner(
                {
                    "device": "cpu",
                    "seed": 42,
                    "logging.enabled": False,
                    "logging.interval": 0,
                    "workspace.dir": str(path),
                    "steps": 8,
                    "accum_steps": accum_steps,
                    "ckpt": {"backend": "file", "async_mode": "disabled"},
                }
            )
            for split, size in (("a", 10), ("b", 1)):
                dataset = list(range(size))
                if shuffle:
                    options = {"shuffle": True, "generator": torch.Generator().manual_seed(42)}
                else:
                    options = {"sampler": torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0, seed=42)}
                runner.dataloaders[split] = torch_runner_module.StatefulDataLoader(dataset, batch_size=1, **options)
            return runner

        baseline = build(tmp_path / "baseline")
        try:
            baseline.train_steps(["a", "b"], [])
            expected = baseline.consumed
        finally:
            baseline.close()
        source = build(tmp_path / "resumed")
        checkpoint_path = Path(source.workspace.checkpoint_dir) / "latest.pth"
        try:
            source.interrupt = True
            with pytest.raises(SystemExit):
                source.train_steps(["a", "b"], [])
            consumed = source.consumed
        finally:
            source.close()
        restored = build(tmp_path / "resumed")
        try:
            restored.load_checkpoint(checkpoint_path)
            restored.train_steps(["a", "b"], [])
            assert consumed + restored.consumed == expected
            assert restored.train_state.global_step == 8
        finally:
            restored.close()

    def test_sigterm_discards_unsynced_partial_accumulation(self, tmp_path: Path) -> None:
        class DistributedAccumRunner(TinyTorchRunner):
            @property
            def world_size(self) -> int:
                return 2

            def materialize_model(self) -> None:
                if self.model is None:
                    raise ValueError("cannot materialize model: model is not initialized")
                self.model = self.model.to(self.device)

            def _train_no_sync_targets(self):
                return (nn.Identity(),)

        runner = DistributedAccumRunner(
            {
                "logging.enabled": False,
                "workspace.root": str(tmp_path),
                "accum_steps": 2,
                "ckpt": {"async_mode": "disabled"},
            }
        )
        runner.train_state.micro_step = 1
        assert runner.model is not None
        initial_parameters = [parameter.detach().clone() for parameter in runner.model.parameters()]
        for parameter in runner.model.parameters():
            parameter.grad = torch.ones_like(parameter)

        runner.supervisor.request_shutdown(signal.SIGTERM, None)

        with pytest.raises(SystemExit):
            runner.supervisor.maybe_handle_termination_signal()

        for parameter, initial in zip(runner.model.parameters(), initial_parameters):
            torch.testing.assert_close(parameter, initial)
            if parameter.grad is not None:
                assert torch.count_nonzero(parameter.grad).item() == 0
        assert runner.train_state.micro_step == 0


def test_bounded_read_count(tmp_path):
    class CountingLoader:
        def __init__(self):
            self.reads = []

        def __len__(self):
            return 4

        def __iter__(self):
            for index in range(4):
                self.reads.append(index)
                yield torch.full((1, 4), float(index)), torch.zeros(1, 2)

    runner = TinyTorchRunner({"device": "cpu", "workspace.dir": str(tmp_path), "logging.enabled": False})
    try:
        for operation, steps in (("infer", 0), ("infer", 1), ("evaluate_steps", 1)):
            loader = CountingLoader()
            runner.dataloaders["val"] = loader
            getattr(runner, operation)(split="val", steps=steps)
            assert loader.reads == list(range(steps))
    finally:
        runner.close()
