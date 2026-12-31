# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for VAE Encode/Decode Options nodes."""

from __future__ import annotations

from typing import Any

import torch

from simple_syrup.nodes.vae_options import (
    VAE_DECODE_TILE_SIZE_STEP,
    VAE_ENCODE_TILE_SIZE_STEP,
    VAE_OVERLAP_DEFAULT,
    VAE_OVERLAP_MAX,
    VAE_OVERLAP_MIN,
    VAE_OVERLAP_STEP,
    VAE_TEMPORAL_OVERLAP_DEFAULT,
    VAE_TEMPORAL_OVERLAP_MAX,
    VAE_TEMPORAL_OVERLAP_MIN,
    VAE_TEMPORAL_OVERLAP_STEP,
    VAE_TEMPORAL_SIZE_DEFAULT,
    VAE_TEMPORAL_SIZE_MAX,
    VAE_TEMPORAL_SIZE_MIN,
    VAE_TEMPORAL_SIZE_STEP,
    VAE_TILE_SIZE_DEFAULT,
    VAE_TILE_SIZE_MAX,
    VAE_TILE_SIZE_MIN,
    VAEDecodeOptions,
    VAEEncodeOptions,
)


class RecordingVae:
    """Record what ComfyUI's own VAE nodes ask of a loaded VAE."""

    def __init__(self) -> None:
        """Start without any recorded call."""

        self.calls: list[tuple[str, dict[str, object]]] = []

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return one latent for a normal encode."""

        self.calls.append(("encode", {}))
        return pixels.movedim(-1, 1)

    def encode_tiled(self, pixels: torch.Tensor, **tiles: object) -> torch.Tensor:
        """Return one latent for a tiled encode."""

        self.calls.append(("encode_tiled", tiles))
        return pixels.movedim(-1, 1)

    def decode(self, samples: torch.Tensor) -> torch.Tensor:
        """Return one image for a normal decode."""

        self.calls.append(("decode", {}))
        return samples.movedim(1, -1)

    def decode_tiled(self, samples: torch.Tensor, **tiles: object) -> torch.Tensor:
        """Return one image for a tiled decode."""

        self.calls.append(("decode_tiled", tiles))
        return samples.movedim(1, -1)

    def temporal_compression_decode(self) -> int:
        """Describe a video VAE's frame compression."""

        return 4

    def spacial_compression_decode(self) -> int:
        """Describe the VAE's pixel compression."""

        return 8


def test_vae_encode_options_declares_inputs() -> None:
    """VAE Encode (Options) exposes normal/tiled controls."""

    inputs = VAEEncodeOptions.INPUT_TYPES()["required"]

    assert VAEEncodeOptions.RETURN_TYPES == ("LATENT",)
    assert VAEEncodeOptions.RETURN_NAMES == ("latent",)
    assert list(inputs) == [
        "use_tiling",
        "pixels",
        "vae",
        "tile_size",
        "overlap",
        "temporal_size",
        "temporal_overlap",
    ]
    assert inputs["use_tiling"][0] == "BOOLEAN"
    assert inputs["use_tiling"][1]["default"] is False
    assert inputs["pixels"][0] == "IMAGE"
    assert "rawLink" not in inputs["pixels"][1]
    assert inputs["vae"][0] == "VAE"
    assert "rawLink" not in inputs["vae"][1]
    _assert_tile_controls(inputs, tile_size_step=VAE_ENCODE_TILE_SIZE_STEP)


def test_vae_decode_options_declares_inputs() -> None:
    """VAE Decode (Options) exposes normal/tiled controls."""

    inputs = VAEDecodeOptions.INPUT_TYPES()["required"]

    assert VAEDecodeOptions.RETURN_TYPES == ("IMAGE",)
    assert VAEDecodeOptions.RETURN_NAMES == ("image",)
    assert list(inputs) == [
        "use_tiling",
        "samples",
        "vae",
        "tile_size",
        "overlap",
        "temporal_size",
        "temporal_overlap",
    ]
    assert inputs["use_tiling"][0] == "BOOLEAN"
    assert inputs["use_tiling"][1]["default"] is False
    assert inputs["samples"][0] == "LATENT"
    assert "rawLink" not in inputs["samples"][1]
    assert inputs["vae"][0] == "VAE"
    assert "rawLink" not in inputs["vae"][1]
    _assert_tile_controls(inputs, tile_size_step=VAE_DECODE_TILE_SIZE_STEP)


def test_vae_encode_options_returns_the_native_encode_result() -> None:
    """Normal encode mode runs ComfyUI's VAEEncode on the connected image."""

    vae = RecordingVae()
    pixels = torch.rand((1, 8, 8, 3))

    (latent,) = VAEEncodeOptions().encode(False, pixels, vae, 512, 64, 64, 8)

    assert vae.calls == [("encode", {})]
    assert isinstance(latent, dict)
    assert torch.equal(latent["samples"], pixels.movedim(-1, 1))


def test_vae_encode_options_returns_the_native_tiled_encode_result() -> None:
    """Tiled encode mode passes every tile control to ComfyUI's VAEEncodeTiled."""

    vae = RecordingVae()
    pixels = torch.rand((1, 8, 8, 3))

    (latent,) = VAEEncodeOptions().encode(True, pixels, vae, 768, 96, 48, 12)

    assert vae.calls == [
        (
            "encode_tiled",
            {
                "tile_x": 768,
                "tile_y": 768,
                "overlap": 96,
                "tile_t": 48,
                "overlap_t": 12,
            },
        )
    ]
    assert isinstance(latent, dict)
    assert torch.equal(latent["samples"], pixels.movedim(-1, 1))


def test_vae_decode_options_returns_the_native_decode_result() -> None:
    """Normal decode mode runs ComfyUI's VAEDecode on the connected latent."""

    vae = RecordingVae()
    samples = torch.rand((1, 3, 8, 8))

    (image,) = VAEDecodeOptions().decode(
        False, {"samples": samples}, vae, 512, 64, 64, 8
    )

    assert vae.calls == [("decode", {})]
    assert isinstance(image, torch.Tensor)
    assert torch.equal(image, samples.movedim(1, -1))


def test_vae_decode_options_returns_the_native_tiled_decode_result() -> None:
    """Tiled decode mode passes every tile control to ComfyUI's VAEDecodeTiled."""

    vae = RecordingVae()
    samples = torch.rand((1, 3, 8, 8))

    (image,) = VAEDecodeOptions().decode(
        True, {"samples": samples}, vae, 1024, 128, 96, 16
    )

    assert vae.calls == [
        (
            "decode_tiled",
            {"tile_x": 128, "tile_y": 128, "overlap": 16, "tile_t": 24, "overlap_t": 4},
        )
    ]
    assert isinstance(image, torch.Tensor)
    assert torch.equal(image, samples.movedim(1, -1))


def _assert_tile_controls(
    inputs: dict[str, tuple[Any, ...]],
    *,
    tile_size_step: int,
) -> None:
    """Assert shared VAE tile control metadata."""

    tile_size = inputs["tile_size"][1]
    assert tile_size["default"] == VAE_TILE_SIZE_DEFAULT
    assert tile_size["min"] == VAE_TILE_SIZE_MIN
    assert tile_size["max"] == VAE_TILE_SIZE_MAX
    assert tile_size["step"] == tile_size_step
    assert tile_size["advanced"] is True

    overlap = inputs["overlap"][1]
    assert overlap["default"] == VAE_OVERLAP_DEFAULT
    assert overlap["min"] == VAE_OVERLAP_MIN
    assert overlap["max"] == VAE_OVERLAP_MAX
    assert overlap["step"] == VAE_OVERLAP_STEP
    assert overlap["advanced"] is True

    temporal_size = inputs["temporal_size"][1]
    assert temporal_size["default"] == VAE_TEMPORAL_SIZE_DEFAULT
    assert temporal_size["min"] == VAE_TEMPORAL_SIZE_MIN
    assert temporal_size["max"] == VAE_TEMPORAL_SIZE_MAX
    assert temporal_size["step"] == VAE_TEMPORAL_SIZE_STEP
    assert temporal_size["advanced"] is True

    temporal_overlap = inputs["temporal_overlap"][1]
    assert temporal_overlap["default"] == VAE_TEMPORAL_OVERLAP_DEFAULT
    assert temporal_overlap["min"] == VAE_TEMPORAL_OVERLAP_MIN
    assert temporal_overlap["max"] == VAE_TEMPORAL_OVERLAP_MAX
    assert temporal_overlap["step"] == VAE_TEMPORAL_OVERLAP_STEP
    assert temporal_overlap["advanced"] is True
