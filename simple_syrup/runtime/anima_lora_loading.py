# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Adapted from ComfyUI-Anima-2.9B-loraPatch. See third_party/manifest.toml and
# third_party/NOTICE.md.

"""Send original Anima LoRAs to the matching blocks at ComfyUI's LoRA boundary.

Every ComfyUI and Prompt Control path resolves a LoRA file against the loaded model
in ``comfy.lora.load_lora``. Its key map names the model weight each LoRA key
belongs to, so changing the map covers every LoRA format without touching files.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from functools import wraps
from importlib import import_module
from typing import Any, Protocol, cast

from ..domain.anima_lora_blocks import (
    anima_model_block,
    move_to_position,
    original_block_positions,
)
from ..shared.logging import get_logger

LOGGER = get_logger(__name__)
_MARKER = "_simple_syrup_anima_lora_blocks"
_ANIMA_TEXT_ADAPTER = "diffusion_model.llm_adapter."
NativeLoraLoader = Callable[..., dict[object, object]]


class NativeLoraModule(Protocol):
    """Describe the host's replaceable LoRA resolution boundary."""

    load_lora: NativeLoraLoader


def anima_lora_key_map(
    lora: Mapping[str, object], key_map: dict[str, Any]
) -> dict[str, Any]:
    """Return the key map with original Anima blocks at their loaded position.

    The same map comes back for every other model, for a LoRA made for the loaded
    model, and for a map another extension already renumbered.
    """

    blocks = {
        name: block
        for name, path in key_map.items()
        if isinstance(path, str) and (block := anima_model_block(path)) is not None
    }
    model_blocks = set(blocks.values())
    if model_blocks != set(range(len(model_blocks))) or not any(
        isinstance(path, str) and path.startswith(_ANIMA_TEXT_ADAPTER)
        for path in key_map.values()
    ):
        return key_map
    lora_blocks = {blocks[name] for name in _target_names(lora) if name in blocks}
    positions = original_block_positions(lora_blocks, len(model_blocks))
    if positions is None:
        return key_map
    LOGGER.info(
        "Matched an original Anima LoRA to the blocks of the loaded %d-block model",
        len(model_blocks),
    )
    moved = {
        name: move_to_position(path, positions) if name in blocks else path
        for name, path in key_map.items()
    }
    return {name: path for name, path in moved.items() if path is not None}


def _target_names(lora: Mapping[str, object]) -> Iterator[str]:
    """Yield every key prefix ComfyUI could look up as a LoRA target name."""

    for key in lora:
        end = key.find(".")
        while end != -1:
            yield key[:end]
            end = key.find(".", end + 1)


class AnimaLoraLoaderAdapter:
    """Own Anima block matching while preserving the host loader's contract."""

    def __init__(self, loader: NativeLoraLoader) -> None:
        """Retain the current loader, including other installed extensions."""

        self._loader = loader

    def wrap(self) -> NativeLoraLoader:
        """Preserve the host function's identity and every other argument."""

        @wraps(self._loader)
        def load_lora(
            lora: Mapping[str, object],
            to_load: dict[str, Any],
            *args: object,
            **kwargs: object,
        ) -> dict[object, object]:
            """Resolve one LoRA against the matching model weights."""

            return self._loader(
                lora, anima_lora_key_map(lora, to_load), *args, **kwargs
            )

        setattr(load_lora, _MARKER, True)
        return load_lora


def register_anima_lora_blocks() -> None:
    """Install once on the loader shared by every LoRA path."""

    try:
        comfy_lora = cast(NativeLoraModule, import_module("comfy.lora"))
    except ModuleNotFoundError as error:
        if error.name not in {"comfy", "comfy.lora"}:
            raise
        return
    loader = comfy_lora.load_lora
    if not getattr(loader, _MARKER, False):
        comfy_lora.load_lora = AnimaLoraLoaderAdapter(loader).wrap()
        LOGGER.info("Installed Anima LoRA block matching")
