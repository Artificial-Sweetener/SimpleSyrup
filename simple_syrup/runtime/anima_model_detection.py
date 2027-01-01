# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Let older ComfyUI versions load Anima models with added blocks.

ComfyUI before 0.33.0 gives every Anima model of this width 28 blocks, whatever the
file holds. It then skips the remaining blocks with only a log warning, and the
model produces noise. Every ComfyUI loader identifies a model in
``comfy.model_detection.detect_unet_config``, so counting there covers them all.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
from importlib import import_module
from typing import Any, Protocol, cast

from ..shared.logging import get_logger

LOGGER = get_logger(__name__)
_MARKER = "_simple_syrup_anima_block_count"
ModelDetector = Callable[..., dict[str, Any] | None]


class ModelDetectionModule(Protocol):
    """Describe the host's replaceable model identification boundary."""

    detect_unet_config: ModelDetector
    count_blocks: Callable[[list[str], str], int]


class AnimaModelDetectionAdapter:
    """Own the Anima block count while preserving the host detector's contract."""

    def __init__(self, host: ModelDetectionModule) -> None:
        """Retain the current detector, including other installed extensions."""

        self._detector = host.detect_unet_config
        self._count_blocks = host.count_blocks

    def wrap(self) -> ModelDetector:
        """Correct only an Anima block count that disagrees with the file."""

        @wraps(self._detector)
        def detect_unet_config(
            state_dict: Mapping[str, object],
            key_prefix: str,
            *args: object,
            **kwargs: object,
        ) -> dict[str, Any] | None:
            """Identify one model and give Anima every block its file holds."""

            config = self._detector(state_dict, key_prefix, *args, **kwargs)
            if config is None or config.get("image_model") != "anima":
                return config
            block_count = self._count_blocks(
                list(state_dict), f"{key_prefix}blocks.{{}}."
            )
            if block_count == config["num_blocks"]:
                return config
            LOGGER.info("Loading all %d blocks of an Anima model", block_count)
            return {**config, "num_blocks": block_count}

        setattr(detect_unet_config, _MARKER, True)
        return detect_unet_config


def register_anima_model_detection() -> None:
    """Install once on the detector shared by every model loader."""

    try:
        detection = cast(ModelDetectionModule, import_module("comfy.model_detection"))
    except ModuleNotFoundError as error:
        if error.name not in {"comfy", "comfy.model_detection"}:
            raise
        return
    if not getattr(detection.detect_unet_config, _MARKER, False):
        detection.detect_unet_config = AnimaModelDetectionAdapter(detection).wrap()
        LOGGER.info("Installed Anima block counting")
