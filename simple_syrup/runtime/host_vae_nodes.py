# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run ComfyUI's own VAE nodes with values this pack already holds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True, slots=True)
class VaeTiling:
    """Hold the controls ComfyUI's tiled VAE nodes accept."""

    tile_size: int
    overlap: int
    temporal_size: int
    temporal_overlap: int


class HostVaeNodes:
    """Choose ComfyUI's normal or tiled VAE node and return its output."""

    def encode(self, *, pixels: object, vae: object, tiling: VaeTiling | None) -> Any:
        """Encode images with the installed VAE Encode node."""

        return _run_node("VAEEncode", tiling, pixels=pixels, vae=vae)

    def decode(self, *, samples: object, vae: object, tiling: VaeTiling | None) -> Any:
        """Decode a latent with the installed VAE Decode node."""

        return _run_node("VAEDecode", tiling, samples=samples, vae=vae)


def _run_node(class_type: str, tiling: VaeTiling | None, **inputs: object) -> Any:
    """Execute one registered node class through its declared entry point."""

    if tiling is not None:
        class_type = f"{class_type}Tiled"
        inputs.update(asdict(tiling))
    node_class: Any = import_module("nodes").NODE_CLASS_MAPPINGS[class_type]
    return getattr(node_class(), node_class.FUNCTION)(**inputs)[0]
