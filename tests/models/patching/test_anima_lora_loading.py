# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove original Anima LoRAs reach the matching blocks of an expanded model."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Iterable
from types import ModuleType
from typing import Any

import comfy.lora
import pytest
import torch

from simple_syrup.runtime.anima_lora_loading import (
    AnimaLoraLoaderAdapter,
    anima_lora_key_map,
    register_anima_lora_blocks,
)

ORIGINAL_BLOCKS_IN_EXPANDED_MODEL = (
    *(0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19),
    *(20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 39),
)
LAYER = "cross_attn.k_proj"
TEXT_ADAPTER = "diffusion_model.llm_adapter.blocks.3.mlp.0"
NAMINGS = (
    "lora_unet_blocks_{}_cross_attn_k_proj",
    "diffusion_model.blocks.{}." + LAYER,
)


def native_loader() -> Any:
    """Return ComfyUI's own loader even when an extension already wrapped it."""

    return inspect.unwrap(comfy.lora.load_lora)


def key_map(block_count: int, *, anima: bool = True) -> dict[str, Any]:
    """Name one layer per block as ``model_lora_keys_unet`` does."""

    names: dict[str, Any] = {
        naming.format(block): f"diffusion_model.blocks.{block}.{LAYER}.weight"
        for block in range(block_count)
        for naming in NAMINGS
    }
    if anima:
        names[TEXT_ADAPTER] = f"{TEXT_ADAPTER}.weight"
    return names


def lora_for(blocks: Iterable[int], naming: str = NAMINGS[0]) -> dict[str, Any]:
    """Mark each block's weights with its number so its destination is readable."""

    weights: dict[str, Any] = {}
    for block in blocks:
        name = naming.format(block)
        weights[f"{name}.lora_down.weight"] = torch.full((1, 2), float(block))
        weights[f"{name}.lora_up.weight"] = torch.ones((2, 1))
        weights[f"{name}.alpha"] = torch.tensor(1.0)
    return weights


def destinations(lora: dict[str, Any], names: dict[str, Any]) -> dict[int, str]:
    """Return the model weight each block of a LoRA ends up on."""

    loaded = AnimaLoraLoaderAdapter(native_loader()).wrap()(lora, names)
    return {
        int(adapter.weights[1][0, 0]): str(path)
        for path, adapter in loaded.items()
        if isinstance(adapter, comfy.weight_adapter.LoRAAdapter)
    }


def weight_of(block: int) -> str:
    """Name the tested weight of one model block."""

    return f"diffusion_model.blocks.{block}.{LAYER}.weight"


@pytest.mark.parametrize("naming", NAMINGS)
@pytest.mark.parametrize(
    "blocks", [range(28), range(16, 24)], ids=["complete", "some-blocks"]
)
def test_original_lora_reaches_the_matching_expanded_blocks(
    naming: str, blocks: range
) -> None:
    """Follow the original blocks for every file naming and partial coverage."""

    assert destinations(lora_for(blocks, naming), key_map(40)) == {
        block: weight_of(ORIGINAL_BLOCKS_IN_EXPANDED_MODEL[block]) for block in blocks
    }


@pytest.mark.parametrize(
    ("blocks", "names"),
    [
        (range(40), key_map(40)),
        (range(2, 40), key_map(40)),
        (range(28), key_map(28)),
        (range(28), key_map(40, anima=False)),
        (range(28), key_map(52)),
    ],
    ids=[
        "expanded-lora",
        "expanded-lora-without-first-blocks",
        "original-model",
        "another-model-family",
        "unknown-expansion",
    ],
)
def test_other_loras_and_models_keep_their_key_map(
    blocks: range, names: dict[str, Any]
) -> None:
    """Leave every pairing whose numbers already fit exactly as it was."""

    lora = lora_for(blocks)
    assert anima_lora_key_map(lora, names) is names
    assert destinations(lora, names) == {block: weight_of(block) for block in blocks}


def test_a_renumbered_key_map_is_not_moved_again() -> None:
    """Coexist with another extension that renumbers the same map."""

    lora = lora_for(range(28))
    once = anima_lora_key_map(lora, key_map(40))
    assert anima_lora_key_map(lora, once) is once


def test_text_adapter_weights_keep_their_own_block_numbers() -> None:
    """Move image blocks without touching Anima's separately numbered adapter."""

    lora = lora_for(range(28))
    lora[f"{TEXT_ADAPTER}.diff"] = torch.ones(1)
    loaded = AnimaLoraLoaderAdapter(native_loader()).wrap()(lora, key_map(40))
    assert f"{TEXT_ADAPTER}.weight" in loaded


def test_registration_wraps_the_shared_host_loader_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the host signature and arguments through repeated registration."""

    calls: list[tuple[object, ...]] = []

    def load_lora(
        lora: object, to_load: object, log_missing: bool = True
    ) -> dict[object, object]:
        """Record exactly what reaches the host."""

        calls.append((lora, to_load, log_missing))
        return {}

    host: Any = ModuleType("comfy.lora")
    host.load_lora = load_lora
    monkeypatch.setitem(sys.modules, "comfy.lora", host)
    register_anima_lora_blocks()
    installed = host.load_lora
    register_anima_lora_blocks()

    assert host.load_lora is installed
    assert inspect.signature(installed) == inspect.signature(load_lora)
    lora, names = lora_for([0]), key_map(28)
    installed(lora, names, log_missing=False)
    assert calls == [(lora, names, False)]
