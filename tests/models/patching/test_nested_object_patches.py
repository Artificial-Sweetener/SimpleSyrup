# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove nested replacements survive ComfyUI loading one model repeatedly."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from typing import Any, cast

import pytest
import torch
from comfy.model_patcher import ModelPatcher
from torch import nn

from simple_syrup.runtime.model_patcher_mutations import ModelExactObjectPatchMutation
from simple_syrup.runtime.nested_object_patches import (
    ModelNestedObjectPatchMutation,
    nest_object_patches,
)


class _Part(nn.Module):
    """Stand in for one replaceable module holding another."""

    def __init__(self) -> None:
        """Hold one inner module."""

        super().__init__()
        self.inner = nn.Linear(2, 2)


class _Block(nn.Module):
    """Own a private part and a container its replacement shares."""

    def __init__(self) -> None:
        """Hold one part and one shared container."""

        super().__init__()
        self.part = _Part()
        self.shared = nn.Sequential(nn.Linear(2, 2))


def _replacement(original: nn.Module) -> Any:
    """Copy a module shell the way regional replacements do."""

    shell = copy(original)
    shell._modules = original._modules.copy()
    return shell


def _model() -> tuple[Any, _Block]:
    """Return one patcher around a single block."""

    root = nn.Module()
    block = _Block()
    root.block = block
    device = torch.device("cpu")
    return ModelPatcher(root, load_device=device, offload_device=device), block


def _patches(block: _Block) -> tuple[ModelExactObjectPatchMutation, ...]:
    """Replace the block, its part, the part's inner module and a shared leaf."""

    return tuple(
        ModelExactObjectPatchMutation(path, original, replacement)
        for path, original, replacement in (
            ("block", block, _replacement(block)),
            ("block.part", block.part, _replacement(block.part)),
            ("block.part.inner", block.part.inner, nn.Linear(2, 2)),
            ("block.shared.0", block.shared[0], nn.Linear(2, 2)),
        )
    )


def _live(patcher: Any) -> tuple[nn.Module, ...]:
    """Return the modules currently installed at each path."""

    block = patcher.model.block
    return block, block.part, block.part.inner, block.shared[0]


def _load_repeatedly(
    patcher: Any, mutations: Sequence[Any], original: tuple[nn.Module, ...]
) -> list[bool]:
    """Report whether each unload brings every original back."""

    for mutation in mutations:
        mutation.apply(patcher)
    restored = []
    for _load in range(3):
        patcher.patch_model(load_weights=False)
        patcher.unpatch_model(unpatch_weights=False)
        restored.append(
            all(
                live is module
                for live, module in zip(_live(patcher), original, strict=True)
            )
        )
    return restored


def test_nested_replacements_restore_after_every_load() -> None:
    """Install every replacement on each load and leave nothing behind."""

    patcher, block = _model()
    original = _live(patcher)
    patches = _patches(block)
    nested = nest_object_patches(patches)

    assert _load_repeatedly(patcher, nested, original) == [True, True, True]
    assert list(patcher.object_patches) == ["block", "block.shared.0"]

    patcher.patch_model(load_weights=False)
    assert _live(patcher) == tuple(patch.replacement for patch in patches)


def test_separate_nested_patches_leak_on_the_second_load() -> None:
    """Record the ComfyUI restore order that makes nesting necessary."""

    patcher, block = _model()

    restored = _load_repeatedly(patcher, _patches(block), _live(patcher))

    assert restored == [True, False, False]


def test_carried_parts_reject_another_patch_on_the_same_path() -> None:
    """Keep refusing a part another extension already replaced."""

    patcher, block = _model()
    nested = nest_object_patches(_patches(block))
    patcher.add_object_patch("block.part.inner", nn.Linear(2, 2))

    with pytest.raises(ValueError, match="'block.part.inner' already has a patch"):
        nested[0].apply(patcher)
    assert list(patcher.object_patches) == ["block.part.inner"]


def test_replacement_must_hold_the_part_being_replaced() -> None:
    """Reject a replacement built from other parts."""

    _patcher, block = _model()
    patches = list(_patches(block))
    cast(Any, patches[0].replacement).part = _Part()

    with pytest.raises(ValueError, match="does not hold the expected 'part'"):
        nest_object_patches(patches)


def test_repeated_paths_are_rejected() -> None:
    """Refuse two replacements for one module."""

    _patcher, block = _model()
    patches = _patches(block)

    with pytest.raises(ValueError, match="'block' is replaced twice"):
        nest_object_patches((*patches, patches[0]))


def test_independent_patches_stay_separate() -> None:
    """Leave unrelated patches in their order."""

    _patcher, block = _model()
    part, leaf = _patches(block)[1], _patches(block)[3]

    assert nest_object_patches((part, leaf)) == (
        ModelNestedObjectPatchMutation(part, ()),
        ModelNestedObjectPatchMutation(leaf, ()),
    )
