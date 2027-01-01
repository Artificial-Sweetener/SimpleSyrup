# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove one queued prompt samples once when ComfyUI drops finished outputs."""

from __future__ import annotations

import asyncio
from collections import Counter
from importlib import import_module
from types import SimpleNamespace
from typing import Any, ClassVar

import comfy.model_management
import pytest
import torch

from simple_syrup.nodes_v3.latent_from_image import LatentFromImageV3
from simple_syrup.nodes_v3.legacy_node_wrappers import (
    SimpleVAEEncodeV3,
    UpscaleLatentFromImageV3,
)
from simple_syrup.nodes_v3.vae_decode_options import VAEDecodeOptionsV3
from simple_syrup.nodes_v3.vae_encode_options import VAEEncodeOptionsV3
from simple_syrup.runtime.prompt_preparation import PromptPreparationAdapter

execution: Any = import_module("execution")
nodes: Any = import_module("nodes")

RUNS: Counter[str] = Counter()
MORE_RAM_THAN_ANY_HOST_GB = 1_000_000


class PixelVae:
    """Stand in for a loaded VAE with a reversible pixel mapping."""

    def decode(self, samples: torch.Tensor) -> torch.Tensor:
        """Return one RGB image per latent."""

        RUNS["decode"] += 1
        return samples[:, :3].movedim(1, -1)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return a latent carrying the image's values."""

        RUNS["encode"] += 1
        return pixels.movedim(-1, 1)


class LoadPixelVae:
    """Provide the VAE to every branch of the test graph."""

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a source without inputs."""

        return {"required": {}}

    def load(self) -> tuple[PixelVae]:
        """Return the shared stand-in VAE."""

        return (PixelVae(),)


class CountingSampler:
    """Record every sampling pass, the work a repeated prompt pays for."""

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Accept an optional upstream latent like a second sampling pass."""

        return {
            "required": {"label": ("STRING",)},
            "optional": {"latent": ("LATENT",)},
        }

    def sample(
        self, label: str, latent: dict[str, torch.Tensor] | None = None
    ) -> tuple[dict[str, torch.Tensor]]:
        """Return a latent derived from the upstream one."""

        RUNS[label] += 1
        samples = torch.ones((1, 4, 2, 2)) if latent is None else latent["samples"]
        return ({"samples": samples + 1},)


class KeepResult:
    """End one branch and retain the value it received."""

    RETURN_TYPES = ()
    FUNCTION = "keep"
    OUTPUT_NODE = True
    received: ClassVar[dict[str, Any]] = {}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Accept any upstream value."""

        return {"required": {"label": ("STRING",), "value": ("*",)}}

    @classmethod
    def VALIDATE_INPUTS(cls, input_types: dict[str, str]) -> bool:
        """Accept both latent and image branches."""

        return True

    def keep(self, label: str, value: Any) -> dict[str, Any]:
        """Record the branch result."""

        self.received[label] = value
        return {"ui": {}}


@pytest.fixture
def pressured_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run ComfyUI's own executor as it behaves when no RAM can be freed."""

    RUNS.clear()
    KeepResult.received.clear()
    for class_type, node_class in {
        "TestVae": LoadPixelVae,
        "TestSampler": CountingSampler,
        "TestKeep": KeepResult,
        "SimpleSyrup.LatentFromImage": LatentFromImageV3,
        "SimpleSyrup.SimpleVAEEncode": SimpleVAEEncodeV3,
        "SimpleSyrup.UpscaleLatentFromImage": UpscaleLatentFromImageV3,
        "SimpleSyrup.VAEDecodeOptions": VAEDecodeOptionsV3,
        "SimpleSyrup.VAEEncodeOptions": VAEEncodeOptionsV3,
    }.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, class_type, node_class)
    monkeypatch.setattr(
        comfy.model_management,
        "should_free_pins_for_ram_pressure",
        lambda shortfall: True,
    )
    monkeypatch.setattr(comfy.model_management, "free_pins", lambda size: 0)


def run_prompt(prompt: dict[str, Any]) -> None:
    """Validate and execute one prompt through the production preparation hook."""

    validate: Any = PromptPreparationAdapter(execution.validate_prompt).wrap()
    valid, error, outputs, node_errors = asyncio.run(validate("prompt", prompt, None))
    assert valid, (error, node_errors)
    server: Any = SimpleNamespace(
        client_id=None, last_node_id=None, send_sync=lambda *arguments: None
    )
    executor = execution.PromptExecutor(
        server,
        cache_type=execution.CacheType.RAM_PRESSURE,
        cache_args={
            "ram": MORE_RAM_THAN_ANY_HOST_GB,
            "ram_inactive": MORE_RAM_THAN_ANY_HOST_GB,
        },
    )
    # Newer ComfyUI returns each run; older versions keep its result on the executor.
    run: Any = executor.execute(prompt, "prompt", {}, outputs) or executor
    assert run.success, run.status_messages
    assert executor.caches.outputs.full_evictions


def text_to_image() -> dict[str, Any]:
    """Build the first pass whose decoded image feeds every follow-up."""

    return {
        "vae": {"class_type": "TestVae", "inputs": {}},
        "first": {"class_type": "TestSampler", "inputs": {"label": "first"}},
        "decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["first", 0], "vae": ["vae", 0]},
        },
        "show": {
            "class_type": "TestKeep",
            "inputs": {"label": "image", "value": ["decode", 0]},
        },
    }


def with_second_pass(prompt: dict[str, Any], latent: list[Any]) -> dict[str, Any]:
    """Sample again from one latent and decode it with VAE Decode (Options)."""

    prompt["second"] = {
        "class_type": "TestSampler",
        "inputs": {"label": "second", "latent": latent},
    }
    prompt["decode_second"] = {
        "class_type": "SimpleSyrup.VAEDecodeOptions",
        "inputs": {
            "use_tiling": False,
            "samples": ["second", 0],
            "vae": ["vae", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 64,
            "temporal_overlap": 8,
        },
    }
    prompt["show_second"] = {
        "class_type": "TestKeep",
        "inputs": {"label": "second image", "value": ["decode_second", 0]},
    }
    return prompt


def test_text_to_image_and_upscale_each_sample_once(pressured_host: None) -> None:
    """Run the reported two-Cube shape without repeating either sampler."""

    prompt = text_to_image()
    prompt["recover"] = {
        "class_type": "SimpleSyrup.LatentFromImage",
        "inputs": {"image": ["decode", 0]},
    }
    run_prompt(with_second_pass(prompt, ["recover", 0]))
    assert RUNS == {"first": 1, "second": 1, "decode": 2}
    assert torch.equal(
        KeepResult.received["second image"], torch.full((1, 2, 2, 3), 3.0)
    )


def test_latent_upscale_from_image_keeps_the_first_pass(pressured_host: None) -> None:
    """Upscale the source latent without sampling it again."""

    prompt = text_to_image()
    prompt["recover"] = {
        "class_type": "SimpleSyrup.UpscaleLatentFromImage",
        "inputs": {
            "image": ["decode", 0],
            "upscale_method": "nearest-exact",
            "scale_factor": 2.0,
        },
    }
    run_prompt(with_second_pass(prompt, ["recover", 0]))
    assert RUNS == {"first": 1, "second": 1, "decode": 2}
    assert KeepResult.received["second image"].shape == (1, 4, 4, 3)


@pytest.mark.parametrize("own_vae", [False, True])
def test_simple_vae_encode_keeps_the_first_pass(
    pressured_host: None, own_vae: bool
) -> None:
    """Reuse the matching latent, or encode once with another VAE."""

    prompt = text_to_image()
    if own_vae:
        prompt["other_vae"] = {"class_type": "TestVae", "inputs": {}}
    prompt["recover"] = {
        "class_type": "SimpleSyrup.SimpleVAEEncode",
        "inputs": {
            "image": ["decode", 0],
            "vae": ["other_vae" if own_vae else "vae", 0],
        },
    }
    prompt = with_second_pass(prompt, ["recover", 0])
    run_prompt(prompt)
    encoded = {"encode": 1} if own_vae else {}
    assert RUNS == {"first": 1, "second": 1, "decode": 2, **encoded}


def test_encoding_with_options_keeps_the_first_pass(pressured_host: None) -> None:
    """Encode a decoded image once without repeating its source."""

    prompt = text_to_image()
    prompt["recover"] = {
        "class_type": "SimpleSyrup.VAEEncodeOptions",
        "inputs": {
            "use_tiling": False,
            "pixels": ["decode", 0],
            "vae": ["vae", 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 64,
            "temporal_overlap": 8,
        },
    }
    run_prompt(with_second_pass(prompt, ["recover", 0]))
    assert RUNS == {"first": 1, "second": 1, "decode": 2, "encode": 1}
