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

from collections.abc import Mapping
from typing import Any

import torch

from .config import FsdpConfig
from .utils import get_precision


def normalize_policy_dtype(dtype: object) -> object:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    normalized = str(dtype).strip().lower().replace("-", "_")
    if normalized in {"float", "float32", "fp32"}:
        return torch.float32
    return get_precision(normalized)


def normalize_reshard_after_forward(policy: object, *, pipeline_enabled: bool) -> object:
    if policy is None:
        return True
    if not isinstance(policy, str):
        return policy

    normalized = policy.strip().lower().replace("-", "_")
    if normalized == "always":
        return True
    if normalized == "never":
        return False
    if normalized == "default":
        return not pipeline_enabled
    raise ValueError(
        "invalid fsdp.reshard_after_forward policy: "
        f"{policy!r}. Expected a boolean, 'always', 'never', or 'default'."
    )


def build_fsdp2_kwargs(
    *,
    config: Mapping[str, Any],
    mesh: object,
    mixed_precision_policy: object | None,
    offload_policy: object | None,
    pipeline_enabled: bool = False,
) -> dict[str, Any]:
    supported = FsdpConfig.__annotations__.keys()
    unsupported = sorted(config.keys() - supported)
    if unsupported:
        raise ValueError(
            f"unsupported fsdp configuration for FSDP2: {', '.join(unsupported)}. "
            f"Supported keys: {', '.join(supported)}."
        )

    fsdp_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "reshard_after_forward": normalize_reshard_after_forward(
            config.get("reshard_after_forward"), pipeline_enabled=pipeline_enabled
        ),
    }

    shard_placement_fn = config.get("shard_placement_fn")
    if shard_placement_fn is not None:
        fsdp_kwargs["shard_placement_fn"] = shard_placement_fn

    if mixed_precision_policy is not None:
        fsdp_kwargs["mp_policy"] = mixed_precision_policy

    if offload_policy is not None:
        fsdp_kwargs["offload_policy"] = offload_policy

    ignored_params = config.get("ignored_params")
    if ignored_params is not None:
        fsdp_kwargs["ignored_params"] = set(ignored_params)

    return fsdp_kwargs
