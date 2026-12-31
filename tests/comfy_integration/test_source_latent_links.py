# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove latent recovery becomes ordinary graph links before execution."""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

from simple_syrup.runtime.prompt_preparation import prepare_prompt
from simple_syrup.runtime.source_latent_links import link_source_latents

REGISTRY: dict[str, type[object]] = {
    "Boundary": type("Boundary", (), {"GRAPH_PASSTHROUGH_OUTPUTS": {0: "image"}}),
    "ImageBlur": type("ImageBlur", (), {}),
}


def graph(recover: dict[str, Any], image_node: str = "decode") -> dict[str, Any]:
    """Feed one latent-recovering node and its consumer from a decoded image."""

    recover["inputs"]["image"] = [image_node, 0]
    return {
        "sample": {"class_type": "KSampler", "inputs": {}},
        "decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["sample", 0], "vae": ["vae", 2]},
        },
        "cube": {"class_type": "Boundary", "inputs": {"image": ["decode", 0]}},
        "blur": {"class_type": "ImageBlur", "inputs": {"image": ["decode", 0]}},
        "recover": recover,
        "consume": {
            "class_type": "KSampler",
            "inputs": {"latent_image": ["recover", 0], "seed": 3},
        },
    }


def latent_from_image() -> dict[str, Any]:
    """Describe the current latent recovery node."""

    return {"class_type": "SimpleSyrup.LatentFromImage", "inputs": {}}


def simple_vae_encode(vae: str = "vae") -> dict[str, Any]:
    """Describe the older encode node with a chosen VAE."""

    return {
        "class_type": "SimpleSyrup.SimpleVAEEncode",
        "inputs": {"vae": [vae, 2]},
        "_meta": {"title": "My encode"},
    }


def upscale_from_image() -> dict[str, Any]:
    """Describe the older upscale node with a connected scale."""

    return {
        "class_type": "SimpleSyrup.UpscaleLatentFromImage",
        "inputs": {"upscale_method": "bislerp", "scale_factor": ["scale", 0]},
        "_meta": {"title": "My upscale"},
    }


@pytest.mark.parametrize("image_node", ["decode", "cube"])
@pytest.mark.parametrize("recover", [latent_from_image, simple_vae_encode])
def test_consumers_link_straight_to_the_original_latent(
    recover: Any, image_node: str
) -> None:
    """Let ComfyUI see who still needs the sampled latent."""

    prompt = graph(recover(), image_node)
    link_source_latents(prompt, REGISTRY)
    assert prompt["consume"]["inputs"] == {"latent_image": ["sample", 0], "seed": 3}


def test_chained_recoveries_reach_the_first_latent() -> None:
    """Resolve a recovered latent that was decoded and recovered again."""

    for order in (("recover", "again"), ("again", "recover")):
        prompt = graph(latent_from_image())
        prompt["decode_again"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["recover", 0], "vae": ["vae", 2]},
        }
        prompt["again"] = latent_from_image()
        prompt["again"]["inputs"]["image"] = ["decode_again", 0]
        prompt["consume"]["inputs"]["latent_image"] = ["again", 0]
        rest = {key: value for key, value in prompt.items() if key not in order}
        prompt = {**{key: prompt[key] for key in order}, **rest}
        link_source_latents(prompt, REGISTRY)
        assert prompt["consume"]["inputs"]["latent_image"] == ["sample", 0]
        assert prompt["decode_again"]["inputs"]["samples"] == ["sample", 0]


@pytest.mark.parametrize(
    ("recover", "image_node"),
    [(simple_vae_encode("other"), "decode"), (simple_vae_encode(), "blur")],
)
def test_images_that_need_encoding_use_comfys_encoder_in_place(
    recover: dict[str, Any], image_node: str
) -> None:
    """Encode changed pixels or another VAE's image under the same node."""

    prompt = graph(recover, image_node)
    vae = recover["inputs"]["vae"]
    link_source_latents(prompt, REGISTRY)
    assert prompt["recover"] == {
        "class_type": "VAEEncode",
        "inputs": {"pixels": [image_node, 0], "vae": vae},
        "_meta": {"title": "My encode"},
    }
    assert prompt["consume"]["inputs"]["latent_image"] == ["recover", 0]


def test_upscaling_runs_comfys_latent_upscale_in_place() -> None:
    """Upscale the original latent with the node's own controls."""

    prompt = graph(upscale_from_image(), "cube")
    link_source_latents(prompt, REGISTRY)
    assert prompt["recover"] == {
        "class_type": "LatentUpscaleBy",
        "inputs": {
            "samples": ["sample", 0],
            "upscale_method": "bislerp",
            "scale_by": ["scale", 0],
        },
        "_meta": {"title": "My upscale"},
    }


@pytest.mark.parametrize("recover", [latent_from_image, upscale_from_image])
def test_edited_images_keep_the_node_that_explains_the_problem(recover: Any) -> None:
    """Leave broken provenance to the node's own actionable error."""

    prompt = graph(recover(), "blur")
    before = deepcopy(prompt)
    link_source_latents(prompt, REGISTRY)
    assert prompt == before


@pytest.mark.parametrize("recover", [simple_vae_encode, upscale_from_image])
def test_incomplete_nodes_keep_comfys_own_validation_error(recover: Any) -> None:
    """Report a missing input under the name the user sees."""

    prompt = graph(recover())
    del prompt["recover"]["inputs"][
        "vae" if recover is simple_vae_encode else "scale_factor"
    ]
    before = deepcopy(prompt)
    link_source_latents(prompt, REGISTRY)
    assert prompt == before


@pytest.mark.parametrize(
    "recover", [latent_from_image, simple_vae_encode, upscale_from_image]
)
def test_preparing_twice_matches_preparing_once(
    recover: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep Cube queues, which prepare before validation, on the same graph."""

    monkeypatch.setattr(import_module("nodes"), "NODE_CLASS_MAPPINGS", REGISTRY)
    prompt = graph(recover())
    prompt["sample"]["inputs"] = {
        "model": ["loader", 0],
        "latent_image": ["empty", 0],
        "sampler_name": "euler",
    }
    prompt["auto"] = {
        "class_type": "SimpleSyrup.SimpleUpscaleLatent",
        "inputs": {"latent": ["recover", 0], "method": "Auto", "scale_factor": 2.0},
    }
    prepare_prompt(prompt)
    once = deepcopy(prompt)
    prepare_prompt(prompt)
    assert prompt == once
    assert prompt["decode"]["inputs"]["samples"] == ["sample.sampling_provenance", 0]


def test_unrelated_and_malformed_nodes_are_left_alone() -> None:
    """Tolerate the partial prompts ComfyUI rejects itself."""

    prompt: dict[str, Any] = {
        "broken": None,
        "bare": {"class_type": "SimpleSyrup.LatentFromImage"},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0]}},
    }
    before = deepcopy(prompt)
    link_source_latents(prompt, SimpleNamespace(get=lambda name: None))  # type: ignore[arg-type]
    assert prompt == before
