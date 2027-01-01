# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove Anima models load every block their file holds on any ComfyUI version."""

from __future__ import annotations

import inspect
import sys
from types import ModuleType
from typing import Any

import comfy.model_detection
import pytest
import torch

from simple_syrup.runtime.anima_model_detection import (
    AnimaModelDetectionAdapter,
    register_anima_model_detection,
)


def anima_file(block_count: int, prefix: str = "") -> dict[str, torch.Tensor]:
    """Name the weights ComfyUI identifies an Anima model by."""

    names = {
        f"{prefix}llm_adapter.blocks.{block}.cross_attn.q_proj.weight": (1, 1)
        for block in range(6)
    }
    names |= {
        f"{prefix}blocks.{block}.mlp.layer1.weight": (1, 1)
        for block in range(block_count)
    }
    names[f"{prefix}x_embedder.proj.1.weight"] = (2048, 68)
    return {name: torch.empty(shape, device="meta") for name, shape in names.items()}


def detection_host(detector: Any) -> Any:
    """Return ComfyUI's detection module with one chosen detector."""

    host: Any = ModuleType("comfy.model_detection")
    host.count_blocks = comfy.model_detection.count_blocks
    host.detect_unet_config = detector
    return host


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize("block_count", [28, 40, 52])
def test_installed_comfy_identifies_every_block(block_count: int, prefix: str) -> None:
    """Change nothing but the count in the installed ComfyUI's own answer."""

    host = detection_host(
        inspect.unwrap(comfy.model_detection.detect_unet_config),
    )
    weights = anima_file(block_count, prefix)
    expected = host.detect_unet_config(weights, prefix)

    config = AnimaModelDetectionAdapter(host).wrap()(weights, prefix)

    assert expected["image_model"] == "anima"
    assert config == {**expected, "num_blocks": block_count}


def test_an_older_comfy_count_is_replaced_by_the_file_count() -> None:
    """Load the added blocks where ComfyUI assumes the original 28."""

    host = detection_host(lambda *_: {"image_model": "anima", "num_blocks": 28})

    config = AnimaModelDetectionAdapter(host).wrap()(anima_file(40), "")

    assert config == {"image_model": "anima", "num_blocks": 40}


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"image_model": "cosmos_predict2", "num_blocks": 28},
        {"image_model": "anima", "num_blocks": 40},
        {"in_channels": 4},
    ],
    ids=["unknown", "cosmos", "counted", "unet"],
)
def test_other_answers_are_returned_as_they_are(answer: dict[str, Any] | None) -> None:
    """Leave other models and an already correct count to ComfyUI."""

    host = detection_host(lambda *_: answer)

    assert AnimaModelDetectionAdapter(host).wrap()(anima_file(40), "") is answer


def test_registration_wraps_the_shared_host_detector_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the host signature and arguments through repeated registration."""

    calls: list[tuple[object, ...]] = []

    def detect_unet_config(
        state_dict: object, key_prefix: str, metadata: object = None
    ) -> None:
        """Record exactly what reaches the host."""

        calls.append((state_dict, key_prefix, metadata))

    host = detection_host(detect_unet_config)
    monkeypatch.setitem(sys.modules, "comfy.model_detection", host)
    register_anima_model_detection()
    installed = host.detect_unet_config
    register_anima_model_detection()

    assert host.detect_unet_config is installed
    assert inspect.signature(installed) == inspect.signature(detect_unet_config)
    weights, metadata = anima_file(28), {"format": "pt"}
    assert installed(weights, "", metadata=metadata) is None
    assert calls == [(weights, "", metadata)]
