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

import builtins
import logging
import os
import socket
import sys
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

from chanfig import NestedDict

from danling.utils import cached_ensure_dir, cached_ensure_parent_dir, catch

from .config import RunnerConfig
from .utils import get_git_diff

if TYPE_CHECKING:
    from .base_runner import BaseRunner


def _stream_supports_color(stream) -> bool:
    if os.getenv("NO_COLOR") is not None:
        return False
    if os.getenv("TERM", "").lower() == "dumb":
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(isatty is not None and isatty())


class ColorFormatter(logging.Formatter):
    RESET = "\033[0m"
    DIM = "\033[2m"
    LEVEL_COLORS = {
        logging.DEBUG: "#4298B5",
        logging.INFO: "#6FA287",
        logging.WARNING: "#E98300",
        logging.ERROR: "#E04F39",
        logging.CRITICAL: "#8C1515",
    }
    MESSAGE_COLORS = {
        logging.DEBUG: "#67AFD2",
        logging.INFO: "#8AB8A7",
        logging.WARNING: "#F9A44A",
        logging.ERROR: "#F4795B",
        logging.CRITICAL: "#B83A4B",
    }
    TIMESTAMP_COLOR = "#544948"

    @staticmethod
    def _hex_color(code: str) -> str:
        code = code.lstrip("#")
        red = int(code[0:2], 16)
        green = int(code[2:4], 16)
        blue = int(code[4:6], 16)
        return f"\033[38;2;{red};{green};{blue}m"

    @classmethod
    def _colorize(cls, text: str, code: str | None, *, dim: bool = False) -> str:
        prefix = cls._hex_color(code) if code is not None else ""
        if dim:
            prefix += cls.DIM
        return f"{prefix}{text}{cls.RESET}" if prefix else text

    def format(self, record: logging.LogRecord) -> str:
        message = self._colorize(record.getMessage(), self.MESSAGE_COLORS.get(record.levelno))
        timestamp = self._colorize(self.formatTime(record, self.datefmt), self.TIMESTAMP_COLOR, dim=True)
        level_code = self.LEVEL_COLORS.get(record.levelno)
        level = self._colorize(f"[{record.levelname}]", level_code)
        rank_context = getattr(record, "rank_context", "")
        if rank_context:
            rank_context = self._colorize(rank_context, self.TIMESTAMP_COLOR, dim=True)
        formatted = f"{timestamp} {level}{rank_context} {message}"

        if record.exc_info:
            formatted = f"{formatted}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            formatted = f"{formatted}\n{self.formatStack(record.stack_info)}"
        return formatted


class _RunnerLogContextFilter(logging.Filter):
    def __init__(self, runner: BaseRunner) -> None:
        super().__init__()
        self.runner = runner
        self.host = socket.gethostname()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            record.rank_context = f" [rank={self.runner.rank}/{self.runner.world_size} host={self.host}]"
        else:
            record.rank_context = ""
        return True


class _PrintRouter:
    """Route prints to one runner until its workspace closes."""

    def __init__(self, runner: BaseRunner, process: int) -> None:
        self.runner: BaseRunner | None = runner
        self.process = process
        self.previous: Any = builtins.print

    def __call__(self, *args: Any, force: bool = False, **kwargs: Any) -> None:
        runner = self.runner
        if runner is not None:
            if not force and runner.rank != self.process:
                return
            if runner.logger is not None:
                sep = kwargs.get("sep")
                message = (" " if sep is None else sep).join(map(str, args))
                end = kwargs.get("end")
                if end:
                    message += end.rstrip("\n")
                runner.logger.info(message)
                return

        if force:
            # An enclosing rank filter may also require force. Python's print rejects it.
            try:
                self.previous(*args, force=True, **kwargs)
                return
            except TypeError:
                pass
        self.previous(*args, **kwargs)

    def restore(self) -> None:
        # Workspaces can close out of order. Skip closed runners when unwinding.
        self.runner = None
        if cast(Any, builtins).print is self:
            previous = self.previous
            while isinstance(previous, _PrintRouter) and previous.runner is None:
                previous = previous.previous
            cast(Any, builtins).print = previous


class RunnerWorkspace:
    """Workspace layout, metadata, and logging helpers for a runner."""

    def __init__(self, runner: BaseRunner) -> None:
        self.runner = runner
        self._print_router: _PrintRouter | None = None

    @cached_ensure_dir
    def workspace_root(self) -> str:
        return self.runner.config.get("workspace.root", "experiments")

    @cached_property
    def lineage(self) -> str:
        return self.runner.config.get("workspace.lineage", "lin")

    @property
    def experiment(self) -> str:
        return self.runner.config.get("workspace.experiment", "exp")

    @property
    def id(self) -> str:
        return self.runner.id

    @cached_property
    def code_id(self) -> str | None:
        return self.runner.code_id

    @cached_ensure_dir
    def dir(self) -> str:
        configured = self.runner.config.get("workspace.dir")
        if configured is not None:
            return configured
        lineage = self.lineage
        if self.code_id is not None:
            lineage += f"-{self.code_id}"
        return os.path.join(self.workspace_root, lineage, self.id)

    @cached_ensure_parent_dir
    def log_file(self) -> str:
        configured = self.runner.config.get("logging.file")
        if configured is not None:
            return configured
        return os.path.join(self.dir, "logs", f"{self.runner.timestamp}.log")

    @cached_ensure_dir
    def checkpoint_dir(self) -> str:
        return os.path.join(self.dir, self.runner.config.get("ckpt.dir", "checkpoints"))

    def init_logging(self) -> None:
        if not (self.runner.is_main_process or not self.runner.distributed):
            return
        logger = logging.getLogger(f"danling.runner.{self.id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if not logger.handlers:
            rank_filter = _RunnerLogContextFilter(self.runner)
            plain_formatter = logging.Formatter("%(asctime)s [%(levelname)s]%(rank_context)s %(message)s")

            stdout = logging.StreamHandler(sys.stdout)
            stdout.addFilter(lambda record: record.levelno < logging.WARNING)
            stderr = logging.StreamHandler(sys.stderr)
            stderr.setLevel(logging.WARNING)
            for handler in (stdout, stderr):
                handler.addFilter(rank_filter)
                handler.setFormatter(ColorFormatter() if _stream_supports_color(handler.stream) else plain_formatter)
                logger.addHandler(handler)

            file_handler = logging.FileHandler(self.log_file)
            file_handler.addFilter(rank_filter)
            file_handler.setFormatter(plain_formatter)
            logger.addHandler(file_handler)

        self.runner.logger = logger

    def init_print(self, process: int = 0) -> None:
        process = int(process)
        if self._print_router is not None:
            if self._print_router.process == process:
                return
            self._print_router.restore()
        self._print_router = _PrintRouter(self.runner, process)
        cast(Any, builtins).print = self._print_router

    @catch
    def save_metadata(self) -> None:
        if not (self.runner.is_main_process or not self.runner.distributed):
            return
        metadata_dir = os.path.join(self.dir, "metadata")
        os.makedirs(metadata_dir, exist_ok=True)

        full_config = self.runner.config
        canonical_config = self.runner.config.canonical()
        default_config = RunnerConfig().canonical()

        self.runner.save(full_config, os.path.join(metadata_dir, "config.full.yaml"))
        self.runner.save(canonical_config, os.path.join(metadata_dir, "config.canonical.yaml"))

        diff = NestedDict(default_config).diff(canonical_config)
        self.runner.save(diff, os.path.join(metadata_dir, "config.diff.yaml"))

        git_metadata = NestedDict({"commit": self.code_id, "id": self.id, "timestamp": self.runner.timestamp})
        self.runner.save(git_metadata, os.path.join(metadata_dir, "git.yaml"))

        git_diff = get_git_diff()
        if git_diff is not None:
            with open(os.path.join(metadata_dir, "git.diff"), "w", encoding="utf-8") as fp:
                fp.write(git_diff)

    def close(self) -> None:
        logger = self.runner.logger
        if logger is not None:
            handlers = list(logger.handlers)
            for handler in handlers:
                handler.flush()
                handler.close()
                logger.removeHandler(handler)
            self.runner.logger = None

        if self._print_router is not None:
            self._print_router.restore()
            self._print_router = None
