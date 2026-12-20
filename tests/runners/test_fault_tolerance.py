# DanLing
# Copyright (C) 2022-Present  DanLing

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn, optim
from torchdata.stateful_dataloader import StatefulDataLoader

from danling.runners import TorchRunner
from danling.runners.checkpoints import TorchDistributedCheckpointManager
from tests.runners.distributed import can_bind_localhost, find_free_port


class TinyFaultToleranceRunner(TorchRunner):
    def init_distributed(self) -> None:
        return

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Linear(4, 2)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.1)


def test_disabled_by_default() -> None:
    runner = TinyFaultToleranceRunner({"logging.enabled": False})
    try:
        assert runner.fault_tolerance is not None
        assert runner.fault_tolerance.enabled is False
        assert runner.fault_tolerance.replicate_process_group is None
        assert runner.fault_tolerance.data_parallel_info(4, 1) == (4, 1)
    finally:
        runner.close()


def test_requires_torchft() -> None:
    if importlib.util.find_spec("torchft") is not None:
        pytest.skip("torchft is installed")

    with pytest.raises(ImportError, match="torchft"):
        TinyFaultToleranceRunner({"logging.enabled": False, "ft": {"enabled": True}})


class _QuorumManager:
    """Deterministic accept/reject peer for the runner's public update contract."""

    def __init__(self, decisions):
        self.decisions = deque(decisions)
        self.starts = 0
        self.votes = 0
        self.errors = []

    def start_quorum(self):
        self.starts += 1

    def should_commit(self):
        self.votes += 1
        return self.decisions.popleft()

    def report_error(self, error):
        self.errors.append(error)

    def state_dict(self):
        return {"step": self.votes}

    def load_state_dict(self, state):
        self.votes = state["step"]


def _resume_loader(values):
    return StatefulDataLoader(
        [(torch.full((4,), float(value)), torch.zeros(2)) for value in values], batch_size=1, shuffle=False
    )


@pytest.mark.parametrize("heal_on_start", [1, 2])
def test_healing_respects_step_budget(tmp_path, heal_on_start) -> None:
    config = {"device": "cpu", "logging.enabled": False, "steps": 2, "ckpt.enabled": False}
    donor = TinyFaultToleranceRunner({**config, "workspace.dir": str(tmp_path / "donor")})
    receiver = TinyFaultToleranceRunner({**config, "workspace.dir": str(tmp_path / "receiver")})
    try:
        donor.dataloaders["train"] = _resume_loader(range(1, 5))
        receiver.dataloaders["train"] = _resume_loader(range(1, 5))
        iterator = iter(donor.dataloaders["train"])
        donor.train_step(next(iterator))
        donor.train_step(next(iterator))
        state = deepcopy(donor.fault_tolerance._state_dict())

        class HealingManager(_QuorumManager):
            def start_quorum(self):
                super().start_quorum()
                if self.starts == heal_on_start:
                    receiver.fault_tolerance._load_state_dict(state)
                    self.votes = donor.train_state.global_step

        manager = HealingManager([True, True])
        receiver.fault_tolerance._manager = manager
        receiver.train_steps(["train"], [])
        assert receiver.train_state.global_step == 2
        assert manager.votes == 2
        torch.testing.assert_close(next(iter(receiver.dataloaders["train"]))[0], torch.full((1, 4), 3.0))
        for actual, expected in zip(receiver.model.parameters(), donor.model.parameters()):
            torch.testing.assert_close(actual, expected)
    finally:
        receiver.close()
        donor.close()


def test_healing_replans_split(tmp_path) -> None:
    class RecordingRunner(TinyFaultToleranceRunner):
        def __init__(self, config):
            super().__init__(config)
            self.consumed = []

        def train_step(self, data):
            self.consumed.append((self.split, int(data[0][0, 0].item())))
            return super().train_step(data)

    config = {"device": "cpu", "logging.enabled": False, "steps": 4, "ckpt.enabled": False}
    donor = RecordingRunner({**config, "workspace.dir": str(tmp_path / "donor")})
    receiver = RecordingRunner({**config, "workspace.dir": str(tmp_path / "receiver")})
    try:
        for runner in (donor, receiver):
            runner.dataloaders["a"] = _resume_loader(range(1, 7))
            runner.dataloaders["b"] = _resume_loader(range(11, 17))
        b_iterator = iter(donor.dataloaders["b"])
        donor.train_step(next(b_iterator))
        donor.train_state.epoch = 2
        donor.train_state.step_mode_split_index = 1
        donor.train_state.step_mode_target = 3
        donor.train_state.sampler_epochs = {"a": 0, "b": 0}
        state = deepcopy(donor.fault_tolerance._state_dict())

        class HealingManager(_QuorumManager):
            def start_quorum(self):
                super().start_quorum()
                if self.starts == 1:
                    receiver.fault_tolerance._load_state_dict(state)
                    self.votes = 1

        manager = HealingManager([True] * 4)
        receiver.fault_tolerance._manager = manager
        receiver.train_steps(["a", "b"], [])
        assert receiver.consumed == [("b", 12), ("b", 13), ("a", 1)]
        assert receiver.train_state.global_step == manager.votes == 4
        checkpoint = receiver.state_dict()
        for split, values, expected in (
            ("a", range(1, 7), list(range(2, 7))),
            ("b", range(11, 17), list(range(14, 17))),
        ):
            resumed = _resume_loader(values)
            resumed.load_state_dict(checkpoint["dataloaders"][split])
            assert [int(batch[0][0, 0].item()) for batch in resumed] == expected
        donor.train_step(next(b_iterator))
        donor.train_step(next(b_iterator))
        donor.train_step(next(iter(donor.dataloaders["a"])))
        for actual, expected in zip(receiver.model.parameters(), donor.model.parameters()):
            torch.testing.assert_close(actual, expected)
    finally:
        receiver.close()
        donor.close()


def test_rejected_quorum_preserves_update_state(tmp_path) -> None:
    class EmaRunner(TinyFaultToleranceRunner):
        def update_ema(self):
            self.ema.load_state_dict(self.model.state_dict())

    runner = EmaRunner({"logging.enabled": False, "workspace.dir": str(tmp_path)})
    manager = _QuorumManager([False, True])
    runner.fault_tolerance._manager = manager
    runner.scheduler = optim.lr_scheduler.StepLR(runner.optimizer, step_size=1, gamma=0.5)
    runner._bind_optimizer_container()
    runner.ema = deepcopy(runner.model)
    ema_before = deepcopy(runner.ema.state_dict())
    inputs, targets = torch.ones(2, 4), torch.zeros(2, 2)
    before = [parameter.detach().clone() for parameter in runner.model.parameters()]
    try:
        runner.train_step((inputs, targets))
        assert runner.train_state.global_step == 0
        assert runner.scheduler.last_epoch == 0
        torch.testing.assert_close(runner.ema.state_dict(), ema_before)
        for parameter, expected in zip(runner.model.parameters(), before):
            torch.testing.assert_close(parameter, expected)
            assert parameter.grad is None
        runner.train_step((inputs, targets))
        assert runner.train_state.global_step == 1
        assert runner.scheduler.last_epoch == 1
        torch.testing.assert_close(runner.ema.state_dict(), runner.model.state_dict())
        assert any(
            not torch.equal(parameter, expected) for parameter, expected in zip(runner.model.parameters(), before)
        )
        assert manager.starts == manager.votes == 2
        checkpoint = runner.state_dict()
        manager.votes = 0
        runner.load_state_dict(checkpoint)
        assert manager.votes == 2
    finally:
        runner.close()


def test_nonfinite_accumulation_rejected(tmp_path) -> None:
    runner = TinyFaultToleranceRunner(
        {"logging.enabled": False, "workspace.dir": str(tmp_path), "accum_steps": 2, "skip_nonfinite_loss": True}
    )
    manager = _QuorumManager([True])
    runner.fault_tolerance._manager = manager
    before = [parameter.detach().clone() for parameter in runner.model.parameters()]
    try:
        runner.train_step((torch.ones(2, 4), torch.zeros(2, 2)))
        runner.train_step((torch.ones(2, 4), torch.full((2, 2), float("nan"))))
        assert runner.train_state.global_step == 0
        assert manager.starts == manager.votes == 1
        assert len(manager.errors) == 1
        for parameter, expected in zip(runner.model.parameters(), before):
            torch.testing.assert_close(parameter, expected)
            assert parameter.grad is None
    finally:
        runner.close()


def test_empty_window_preserves_updates(tmp_path) -> None:
    runner = TinyFaultToleranceRunner({"logging.enabled": False, "workspace.dir": str(tmp_path)})
    manager = _QuorumManager([True])
    runner.fault_tolerance._manager = manager
    runner.dataloaders["train"] = [{"input": torch.ones(2, 4), "target": torch.zeros(2, 2), "loss_normalizer": 0.0}]
    before = [parameter.detach().clone() for parameter in runner.model.parameters()]
    try:
        runner.train_epoch("train")
        assert runner.train_state.global_step == 0
        assert manager.votes == 1
        assert not manager.errors
        for parameter, expected in zip(runner.model.parameters(), before):
            torch.testing.assert_close(parameter, expected)
    finally:
        runner.close()


LIGHTHOUSE_PORT = 29510


def _port_is_available(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _require_torchft_runtime(stack: str) -> None:
    if importlib.util.find_spec("torchft") is None:
        pytest.skip("torchft is not installed")
    if shutil.which("torchft_lighthouse") is None:
        pytest.skip("torchft_lighthouse is unavailable")
    if not can_bind_localhost():
        pytest.skip("Local TCP sockets are unavailable in this environment.")
    if not _port_is_available(LIGHTHOUSE_PORT):
        pytest.skip(f"Port {LIGHTHOUSE_PORT} is unavailable for torchft_lighthouse.")
    if stack == "ddp":
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            pytest.skip("Gloo distributed support is unavailable in this PyTorch build.")
        return
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable in this environment.")
    if torch.cuda.device_count() < 4:
        pytest.skip(f"Expected at least 4 CUDA devices, found {torch.cuda.device_count()}.")
    if not torch.distributed.is_available() or not torch.distributed.is_nccl_available():
        pytest.skip("NCCL distributed support is unavailable in this PyTorch build.")


def _start_lighthouse(repo_root: Path) -> subprocess.Popen[str]:
    env = dict(os.environ)
    env["RUST_BACKTRACE"] = "1"
    process = subprocess.Popen(
        [
            "torchft_lighthouse",
            "--min_replicas",
            "1",
            "--quorum_tick_ms",
            "100",
            "--join_timeout_ms",
            "10000",
        ],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    time.sleep(1.0)
    if process.poll() is not None:
        output = "" if process.stdout is None else process.stdout.read()
        raise RuntimeError(f"torchft_lighthouse exited early:\n{output}")
    return process


def _launch_replica_group(
    *,
    repo_root: Path,
    run_dir: Path,
    replica_id: int,
    stack: str,
    steps: int,
    resume: bool,
) -> subprocess.Popen[str]:
    env = dict(os.environ)
    if stack == "fsdp":
        devices = (env.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3").split(",")
        start = 2 * replica_id
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices[start : start + 2])
        worker = "fault_tolerance_worker.py"
    else:
        worker = "fault_tolerance_torch_worker.py"
    env["TORCHFT_LIGHTHOUSE"] = f"http://127.0.0.1:{LIGHTHOUSE_PORT}"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        f"--master_port={find_free_port()}",
        str(repo_root / "tests" / "runners" / "integration" / "workers" / worker),
        "--run-dir",
        str(run_dir),
        "--replica-id",
        str(replica_id),
        "--group-size",
        "2",
        "--steps",
        str(steps),
    ]
    if resume:
        cmd.append("--resume")
    return subprocess.Popen(
        cmd,
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _run_replica_groups(*, repo_root: Path, run_dir: Path, stack: str, steps: int, resume: bool) -> None:
    procs = [
        _launch_replica_group(
            repo_root=repo_root, run_dir=run_dir, replica_id=replica_id, stack=stack, steps=steps, resume=resume
        )
        for replica_id in (0, 1)
    ]
    outputs: list[str] = []
    try:
        for process in procs:
            stdout, _ = process.communicate(timeout=300)
            outputs.append(stdout)
        failed = [
            (index, process.returncode, outputs[index]) for index, process in enumerate(procs) if process.returncode
        ]
        if failed:
            failure_text = "\n\n".join(
                f"replica_group={index} returncode={returncode}\n{stdout}" for index, returncode, stdout in failed
            )
            raise AssertionError(f"fault-tolerance replica groups failed:\n{failure_text}")
        if stack == "ddp":
            statuses = [json.loads((run_dir / f"ft-status-replica-{index}.json").read_text()) for index in (0, 1)]
            torch.testing.assert_close(torch.tensor(statuses[0]["weights"]), torch.tensor(statuses[1]["weights"]))
    finally:
        for process in procs:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


class TestIntegration:
    @pytest.mark.parametrize(
        ("stack", "resume_steps"),
        [
            pytest.param("fsdp", (2,), id="fsdp"),
            pytest.param("ddp", (2,), id="ddp"),
            # A completed-budget resume still performs final full/model saves.
            pytest.param("ddp", (1, 2, 3, 4), id="ddp-restarts"),
        ],
    )
    def test_replica_resume(self, tmp_path: Path, stack: str, resume_steps: tuple[int, ...]) -> None:
        _require_torchft_runtime(stack)
        repo_root = Path(__file__).resolve().parents[2]
        run_dir = tmp_path / f"ft-{stack}"

        lighthouse = _start_lighthouse(repo_root)
        try:
            _run_replica_groups(repo_root=repo_root, run_dir=run_dir, stack=stack, steps=1, resume=False)
            for steps in resume_steps:
                _run_replica_groups(repo_root=repo_root, run_dir=run_dir, stack=stack, steps=steps, resume=True)
        finally:
            if lighthouse.poll() is None:
                lighthouse.terminate()
                lighthouse.wait(timeout=10)

        checkpoint_dir = run_dir / "checkpoints"
        latest_target = Path(TorchDistributedCheckpointManager.resolve_checkpoint_path(checkpoint_dir / "latest"))
        assert (latest_target / ".metadata").is_file()
        for replica_id in (0, 1):
            assert any((checkpoint_dir / f"dataloader-replica-{replica_id}").iterdir())
            status_path = run_dir / f"ft-status-replica-{replica_id}.json"
            assert status_path.is_file()
            status = json.loads(status_path.read_text(encoding="utf-8"))
            assert status["global_step"] == resume_steps[-1]
            assert status["remaining_batches"] == 4 - resume_steps[-1]
