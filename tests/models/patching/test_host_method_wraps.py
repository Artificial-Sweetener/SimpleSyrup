# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove wrapped host methods follow the loaded copy ComfyUI runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from comfy.model_patcher import ModelPatcher

from simple_syrup.runtime.host_method_wraps import HostMethod, ModelHostMethodMutation
from simple_syrup.runtime.model_patcher_mutations import (
    ModelObjectPatchReplacementMutation,
)

PATH = "encoder.describe"


class _Encoder(torch.nn.Module):
    """Own one method that reports which loaded object runs it."""

    def describe(self) -> _Encoder:
        """Return the encoder whose weights would run."""

        return self


def _patcher() -> Any:
    """Load a new copy of the model behind Comfy's real patcher."""

    root = torch.nn.Module()
    root.encoder = _Encoder()
    device = torch.device("cpu")
    return ModelPatcher(root, load_device=device, offload_device=device)


def _wrap(method: HostMethod) -> Callable[..., object]:
    """Return both the owner and the original method's own answer."""

    return lambda: (method.owner, method.original())


def _prepared() -> Any:
    """Return a patcher whose encoder method is wrapped."""

    patcher = _patcher()
    ModelHostMethodMutation(PATH, _wrap).apply(patcher)
    return patcher


def test_every_later_copy_runs_its_own_method() -> None:
    """Rebind through repeated clones onto newly loaded models."""

    patcher = _prepared()
    for _generation in range(3):
        loaded = _patcher()
        patcher = patcher.clone(model_override=loaded.get_clone_model_override())
        encoder = loaded.model.encoder
        assert patcher.object_patches[PATH]() == (encoder, encoder)


def test_a_clone_on_the_same_model_keeps_the_same_patch() -> None:
    """Preserve patch identity where nothing was reloaded."""

    patcher = _prepared()
    assert patcher.clone().object_patches[PATH] is patcher.object_patches[PATH]


def test_a_live_patch_is_not_mistaken_for_the_host_method() -> None:
    """Wrap the backed-up method when the other copy is already patched."""

    patcher, loaded = _prepared(), _prepared()
    loaded.patch_model(load_weights=False)
    copy = patcher.clone(model_override=loaded.get_clone_model_override())
    encoder = loaded.model.encoder
    assert copy.object_patches[PATH]() == (encoder, encoder)


def test_patch_order_survives_rebinding() -> None:
    """Keep Comfy's application order for overlapping object paths."""

    patcher = _prepared()
    patcher.add_object_patch("encoder.later", object())
    copy = patcher.clone(model_override=_patcher().get_clone_model_override())
    assert list(copy.object_patches) == [PATH, "encoder.later"]


def test_replacement_requires_the_expected_patch() -> None:
    """Never overwrite a patch another node installed."""

    patcher = _prepared()
    installed = patcher.object_patches[PATH]
    with pytest.raises(ValueError, match="does not hold the expected patch"):
        ModelObjectPatchReplacementMutation(PATH, object(), object()).apply(patcher)
    assert patcher.object_patches[PATH] is installed
