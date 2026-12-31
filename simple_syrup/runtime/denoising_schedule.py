# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Own which denoising schedule a model call belongs to.

ComfyUI publishes the sigmas it is stepping through as ``sample_sigmas``. Noise
inversion steps upwards through its own sigmas, so its model calls also carry the
schedule of the denoising run they prepare.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .spatial_model_arguments import SIMPLE_SYRUP_TRANSFORMER_NAMESPACE

DENOISING_SCHEDULE_KEY = "denoising_schedule"


def model_call_schedule(transformer_options: Mapping[str, object]) -> object:
    """Return the denoising sigmas one model call belongs to."""

    namespace = _nested(transformer_options, SIMPLE_SYRUP_TRANSFORMER_NAMESPACE)
    if DENOISING_SCHEDULE_KEY in namespace:
        return namespace[DENOISING_SCHEDULE_KEY]
    return transformer_options.get("sample_sigmas")


def with_denoising_schedule(
    extra_args: dict[str, Any], sigmas: torch.Tensor
) -> dict[str, Any]:
    """Return copied sampler arguments whose model calls belong to ``sigmas``."""

    model_options = _nested(extra_args, "model_options")
    transformer_options = _nested(model_options, "transformer_options")
    namespace = _nested(transformer_options, SIMPLE_SYRUP_TRANSFORMER_NAMESPACE)
    return {
        **extra_args,
        "model_options": {
            **model_options,
            "transformer_options": {
                **transformer_options,
                SIMPLE_SYRUP_TRANSFORMER_NAMESPACE: {
                    **namespace,
                    DENOISING_SCHEDULE_KEY: sigmas,
                },
            },
        },
    }


def _nested(options: Mapping[str, object], key: str) -> dict[str, Any]:
    """Return one optional nested dictionary."""

    value = options.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Model call {key} must be a dictionary.")
    return value
