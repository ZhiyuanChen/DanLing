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

import json
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from warnings import warn

import torch
from torch import distributed as dist

from danling.tensors import NestedTensor


class RuntimeDiagnostics:
    """Opt-in per-rank phase events and bounded CUDA allocator snapshots.

    Durations are host wall time and never synchronize CUDA. Checkpoint future
    callbacks retain the context captured when the operation was submitted.
    """

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        config = runner.config.get("profiling", {})
        if not isinstance(config, Mapping):
            config = {}
        self.enabled = bool(config.get("events", False))
        self.memory_history = bool(config.get("memory_history", False)) and runner.device.type == "cuda"
        self.snapshot_interval = config.get("memory_snapshot_interval")
        self.snapshot_keep = int(config.get("memory_snapshot_keep", 2))
        self.snapshot_on_oom = bool(config.get("memory_snapshot_on_oom", True))
        self._snapshots: deque[str] = deque()
        self._lock = threading.Lock()
        self._sequence = 0
        self._warned = False
        self._closed = False
        self.directory = os.path.join(
            runner.workspace.dir, str(config.get("trace_dir", "profiles")), runner.timestamp, f"rank-{runner.rank:05d}"
        )
        self.event_path = os.path.join(self.directory, f"events-{os.getpid()}.jsonl")
        if self.enabled or self.memory_history:
            os.makedirs(self.directory, exist_ok=True)
        if self.memory_history:
            entries = int(config.get("memory_history_max_entries", 100000))
            if (
                entries <= 0
                or self.snapshot_keep <= 0
                or (self.snapshot_interval is not None and self.snapshot_interval <= 0)
            ):
                raise ValueError("Allocator history size, snapshot retention and interval must be positive")
            record = getattr(torch.cuda.memory, "_record_memory_history", None)
            if not callable(record) or not callable(getattr(torch.cuda.memory, "_dump_snapshot", None)):
                raise RuntimeError("This PyTorch build does not support CUDA allocator history")
            record(max_entries=entries, device=runner.device)

    def context(self) -> dict[str, Any]:
        state = self.runner.train_state
        return {
            "run_id": self.runner.id,
            "rank": self.runner.rank,
            "world_size": self.runner.world_size,
            "step": state.global_step,
            "micro_step": state.micro_step,
            "epoch": state.epoch,
        }

    def event(self, phase: str, *, context: Mapping[str, Any] | None = None, **fields: Any) -> None:
        if not self.enabled or self._closed:
            return
        payload = dict(self.context() if context is None else context)
        payload.update(fields)
        payload.update(
            phase=phase, time_unix=time.time(), pid=os.getpid(), thread=threading.get_ident(), host=socket.gethostname()
        )
        try:
            with self._lock:
                self._sequence += 1
                payload["sequence"] = self._sequence
                with open(self.event_path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(payload, default=str) + "\n")
        except OSError as exc:
            if not self._warned:
                warn(f"runner diagnostic event write failed: {exc}", RuntimeWarning, stacklevel=2)
                self._warned = True

    @contextmanager
    def span(self, phase: str, *, context: Mapping[str, Any] | None = None, **fields: Any):
        if not self.enabled and not self.memory_history:
            yield
            return
        started = time.perf_counter()
        context = dict(self.context() if context is None else context)
        status = "ok"
        try:
            yield
        except BaseException as exc:
            status = type(exc).__name__
            if isinstance(exc, torch.cuda.OutOfMemoryError) and self.memory_history and self.snapshot_on_oom:
                self.dump_memory_snapshot(reason="oom")
            raise
        finally:
            self.event(phase, context=context, duration_seconds=time.perf_counter() - started, status=status, **fields)

    def track_future(self, future: Any, phase: str, *, context: Mapping[str, Any] | None = None, **fields: Any) -> None:
        if not self.enabled:
            return
        started = time.perf_counter()
        context = dict(self.context() if context is None else context)

        def completed(result):
            if result.cancelled():
                status = "cancelled"
            else:
                error = result.exception()
                status = "ok" if error is None else type(error).__name__
            self.event(
                phase,
                context=context,
                duration_seconds=time.perf_counter() - started,
                status=status,
                **fields,
            )

        future.add_done_callback(completed)

    def dump_memory_snapshot(self, *, reason: str) -> str | None:
        if not self.memory_history:
            return None
        path = os.path.join(
            self.directory, f"memory-{self.runner.train_state.global_step}-{reason}-{time.time_ns()}.pickle"
        )
        try:
            with torch.cuda.device(self.runner.device):
                torch.cuda.memory._dump_snapshot(path)
            self._snapshots.append(path)
            while len(self._snapshots) > self.snapshot_keep:
                os.remove(self._snapshots.popleft())
            self.event("memory.snapshot", path=path, reason=reason)
            return path
        except Exception as exc:
            warn(f"failed to dump CUDA allocator snapshot: {exc}", RuntimeWarning, stacklevel=2)
            return None

    def step(self) -> None:
        if self.runner.device.type == "cuda" and self.enabled:
            stats = torch.cuda.memory_stats(self.runner.device)
            self.event(
                "memory.counters", allocation_retries=stats.get("num_alloc_retries", 0), ooms=stats.get("num_ooms", 0)
            )
        step = self.runner.train_state.global_step
        if (
            self.memory_history
            and self.snapshot_interval is not None
            and step > 0
            and step % self.snapshot_interval == 0
        ):
            self.dump_memory_snapshot(reason="periodic")

    def close(self) -> None:
        if self._closed:
            return
        if self.memory_history:
            torch.cuda.memory._record_memory_history(enabled=None, device=self.runner.device)
            self.memory_history = False
        self._closed = True


def _max_optional(lhs: float | None, rhs: float | None) -> float | None:
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    return max(lhs, rhs)


def _batch_tensors(data: Any) -> Iterator[torch.Tensor]:
    if torch.is_tensor(data):
        yield data
    elif isinstance(data, Mapping):
        for value in data.values():
            yield from _batch_tensors(value)
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        for value in data:
            yield from _batch_tensors(value)


@dataclass
class RuntimeTelemetrySnapshot:
    """
    Mutable runtime counters for either a logging interval or a whole loop.

    ``sample_known`` and ``token_known`` distinguish "zero observed" from
    "this loop cannot infer that counter". Unknown observations do not add
    zeros, so throughput fields are only emitted when the loop has seen at
    least one semantically valid count.
    """

    sample_count: int = 0
    sample_known: bool = False
    token_count: int = 0
    token_known: bool = False
    peak_allocated_mb: float | None = None
    peak_reserved_mb: float | None = None

    def observe_progress(
        self,
        *,
        sample_count: int,
        sample_known: bool,
        token_count: int,
        token_known: bool,
    ) -> None:
        if sample_known:
            self.sample_count += sample_count
            self.sample_known = True
        if token_known:
            self.token_count += token_count
            self.token_known = True

    def observe_peaks(self, *, peak_allocated_mb: float | None, peak_reserved_mb: float | None) -> None:
        self.peak_allocated_mb = _max_optional(self.peak_allocated_mb, peak_allocated_mb)
        self.peak_reserved_mb = _max_optional(self.peak_reserved_mb, peak_reserved_mb)


class LoopTelemetry:
    """
    Runner-bound telemetry state for one train/evaluate loop.

    Contract:
        - Construct exactly once per logical loop after runner mode/split and
          meters are initialized.
        - Call ``observe`` once for every consumed batch.
        - Call ``emit_log`` at log boundaries; it consumes the current interval
          and writes through ``runner.step_log``.
        - Call ``finalize_result`` once at loop end to merge total throughput
          and peak-memory fields into the returned result.

    ``LoopTelemetry`` owns runtime telemetry and per-batch time-meter updates.
    It deliberately does not mutate optimizer state, checkpoint state, or
    train/eval progress counters.
    """

    def __init__(self, runner: Any, *, start_time: float | None = None) -> None:
        self.runner = runner
        if start_time is None:
            start_time = runner.loop_time()
        self.start_time = start_time
        self.step_time = start_time
        self.log_time = start_time
        self.reduce_device = runner.all_reduce_device()
        self.processed_batches = 0
        self.last_iteration: int | None = None
        self.last_print_iteration = -1
        self.total = RuntimeTelemetrySnapshot()
        self.interval = RuntimeTelemetrySnapshot()
        if runner.log_interval > 0:
            self.reset_peak_memory_stats()

    def observe(
        self,
        *,
        iteration: int,
        data: Any,
        current_time: float,
        peak_allocated_mb: float | None = None,
        peak_reserved_mb: float | None = None,
    ) -> None:
        sample_count, sample_known, token_count, token_known = self.infer_batch_counts(data)
        self.last_iteration = iteration
        self.processed_batches += 1
        self.runner.meters.time.update(current_time - self.step_time)
        self.step_time = current_time
        for snapshot in (self.total, self.interval):
            snapshot.observe_progress(
                sample_count=sample_count,
                sample_known=sample_known,
                token_count=token_count,
                token_known=token_known,
            )
            snapshot.observe_peaks(peak_allocated_mb=peak_allocated_mb, peak_reserved_mb=peak_reserved_mb)

    def consume_interval(self, *, iteration: int) -> tuple[int, RuntimeTelemetrySnapshot]:
        steps = iteration - self.last_print_iteration
        snapshot = self.interval
        self.interval = RuntimeTelemetrySnapshot()
        self.last_print_iteration = iteration
        return steps, snapshot

    def merge_result(
        self,
        result,
        *,
        elapsed_seconds: float,
        steps: int,
        snapshot: RuntimeTelemetrySnapshot | None = None,
    ) -> MutableMapping[str, Any]:
        elapsed = float(elapsed_seconds)
        if snapshot is None:
            snapshot = RuntimeTelemetrySnapshot()
        sample_count = snapshot.sample_count
        sample_known = snapshot.sample_known
        token_count = snapshot.token_count
        token_known = snapshot.token_known
        peak_allocated_mb = snapshot.peak_allocated_mb
        peak_reserved_mb = snapshot.peak_reserved_mb

        if self.runner.distributed and dist.is_available() and dist.is_initialized():
            # Reduce once per operation. Presence flags distinguish zero from missing data.
            counts = torch.tensor(
                [sample_count, sample_known, token_count, token_known],
                dtype=torch.int64,
                device=self.reduce_device,
            )
            maxima = torch.tensor(
                [
                    elapsed,
                    peak_allocated_mb or 0.0,
                    peak_allocated_mb is not None,
                    peak_reserved_mb or 0.0,
                    peak_reserved_mb is not None,
                ],
                dtype=torch.float64,
                device=self.reduce_device,
            )
            self.runner.all_reduce(counts, op=dist.ReduceOp.SUM)
            self.runner.all_reduce(maxima, op=dist.ReduceOp.MAX)
            sample_count, sample_ranks, token_count, token_ranks = counts.tolist()
            sample_known = sample_ranks > 0
            token_known = token_ranks > 0
            elapsed, allocated, has_allocated, reserved, has_reserved = maxima.tolist()
            peak_allocated_mb = allocated if has_allocated else None
            peak_reserved_mb = reserved if has_reserved else None

        if steps > 0:
            result["time"] = elapsed / steps
        if sample_known and elapsed > 0:
            result["samples_per_s"] = sample_count / elapsed
        if token_known and elapsed > 0:
            result["tokens_per_s"] = token_count / elapsed
        self.merge_flop_metrics(
            result,
            elapsed_seconds=elapsed,
            sample_count=sample_count,
            sample_known=sample_known,
            token_count=token_count,
            token_known=token_known,
        )
        if peak_allocated_mb is not None:
            result["mem_alloc_mb"] = peak_allocated_mb
        if peak_reserved_mb is not None:
            result["mem_reserved_mb"] = peak_reserved_mb
        return result

    def merge_flop_metrics(
        self,
        result,
        *,
        elapsed_seconds: float,
        sample_count: int,
        sample_known: bool,
        token_count: int,
        token_known: bool,
    ) -> None:
        if elapsed_seconds <= 0:
            return

        performance = self.runner.config.get("performance")
        if not isinstance(performance, Mapping):
            return

        peak_flops = performance.get("peak_flops")
        peak_flops = None if peak_flops is None else float(peak_flops)

        for kind, rate_key, utilization_key in (
            ("model", "tflops", "mfu_pct"),
            ("hardware", "hw_tflops", "hfu_pct"),
        ):
            per_token = performance.get(f"{kind}_flops_per_token")
            per_sample = performance.get(f"{kind}_flops_per_sample")
            if token_known and per_token is not None:
                flops = float(per_token) * token_count
            elif sample_known and per_sample is not None:
                flops = float(per_sample) * sample_count
            else:
                continue
            flops_per_second = flops / elapsed_seconds
            result[rate_key] = flops_per_second / 1e12
            if peak_flops:
                result[utilization_key] = 100 * flops_per_second / peak_flops

    def emit_log(
        self,
        *,
        split: str,
        iteration: int,
        length: int | None,
        loss: torch.Tensor | None,
        loss_n: float | None,
        display_iteration: int | None = None,
        reset_peak_stats: bool = True,
    ) -> None:
        steps, snapshot = self.consume_interval(iteration=iteration)
        result = self.runner.get_step_result()
        reduced_loss = self.runner.reduce_loss_for_logging(loss, loss_n)
        if reduced_loss is not None:
            result["loss"] = reduced_loss.item()
        peak_allocated_mb, peak_reserved_mb = self.current_peak_memory_mb()
        for counters in (self.total, snapshot):
            counters.observe_peaks(peak_allocated_mb=peak_allocated_mb, peak_reserved_mb=peak_reserved_mb)
        log_current_time = self.runner.loop_time(sync=True)
        self.merge_result(
            result,
            elapsed_seconds=log_current_time - self.log_time,
            steps=steps,
            snapshot=snapshot,
        )
        self.log_time = log_current_time
        self.runner.step_log(
            split, iteration if display_iteration is None else display_iteration, length, result=result
        )
        if reset_peak_stats:
            self.reset_peak_memory_stats()

    def finalize_result(
        self,
        result,
        *,
        elapsed_seconds: float | None = None,
        steps: int | None = None,
    ) -> MutableMapping[str, Any]:
        if elapsed_seconds is None:
            elapsed_seconds = self.runner.loop_time(sync=True) - self.start_time
        return self.merge_result(
            result,
            elapsed_seconds=elapsed_seconds,
            steps=self.processed_batches if steps is None else steps,
            snapshot=self.total,
        )

    @staticmethod
    def reset_device_peak_memory_stats(device: torch.device) -> None:
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    @staticmethod
    def current_device_peak_memory_mb(device: torch.device) -> tuple[float | None, float | None]:
        if not (torch.cuda.is_available() and device.type == "cuda"):
            return None, None
        scale = 1024**2
        return (
            float(torch.cuda.max_memory_allocated(device)) / scale,
            float(torch.cuda.max_memory_reserved(device)) / scale,
        )

    def reset_peak_memory_stats(self) -> None:
        self.reset_device_peak_memory_stats(self.runner.device)

    def current_peak_memory_mb(self) -> tuple[float | None, float | None]:
        return self.current_device_peak_memory_mb(self.runner.device)

    @staticmethod
    def find_nested_tensor(data: Any) -> NestedTensor | None:
        return next((tensor for tensor in _batch_tensors(data) if isinstance(tensor, NestedTensor)), None)

    @staticmethod
    def find_batch_tensor(data: Any) -> torch.Tensor | None:
        return next((tensor for tensor in _batch_tensors(data) if tensor.ndim > 0), None)

    def infer_batch_counts(self, data: Any) -> tuple[int, bool, int, bool]:
        if not getattr(self.runner, "reports_batch_telemetry", True):
            return 0, False, 0, False

        nested = self.find_nested_tensor(data)
        if nested is not None:
            return 0, False, int(nested.numel()), True

        tensor = self.find_batch_tensor(data)
        if tensor is None:
            return 0, False, 0, False
        return int(tensor.shape[0]), True, 0, False
