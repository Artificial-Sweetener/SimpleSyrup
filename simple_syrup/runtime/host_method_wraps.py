# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Keep wrapped host methods on the loaded model copy ComfyUI runs.

ComfyUI runs hooked LoRAs and scheduled text encoders on another loaded copy of a
model and carries object patches over unchanged. A patch that calls the method it
replaced must be rebuilt around that copy, or it runs the source's unloaded weights.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import CallbacksMP
from comfy.utils import get_attr

from .clip_patcher_mutations import ClipCallableObjectPatchMutation
from .model_patcher_mutations import (
    ModelCallableObjectPatchMutation,
    ModelKeyedCallbackMutation,
    ModelObjectPatchReplacementMutation,
)


@dataclass(frozen=True, slots=True)
class HostMethod:
    """Identify one unpatched method and the loaded object it belongs to."""

    owner: Any  # Comfy models and text encoders expose dynamic module attributes.
    original: Callable[..., Any]


HostMethodWrapper = Callable[[HostMethod], Callable[..., object]]


@dataclass(frozen=True)
class ModelHostMethodMutation:
    """Wrap one MODEL method on the derived MODEL and every later loaded copy."""

    path: str
    wrap: HostMethodWrapper

    def apply(self, model: object) -> None:
        """Install the wrapped method and keep it bound to the running copy."""

        patcher = cast(ModelPatcher, model)
        replacement = self.wrap(_host_method(patcher, self.path))
        ModelCallableObjectPatchMutation(self.path, replacement).apply(patcher)
        _HostMethodFollower(self.path, self.wrap, replacement).install(patcher)


@dataclass(frozen=True)
class ClipHostMethodMutation:
    """Wrap one text-encoder method on the derived CLIP and every loaded copy."""

    path: str
    wrap: HostMethodWrapper

    def apply(self, clip: object) -> None:
        """Install the wrapped method and keep it bound to the running copy."""

        patcher = cast(ModelPatcher, cast(Any, clip).patcher)
        replacement = self.wrap(_host_method(patcher, self.path))
        ClipCallableObjectPatchMutation(self.path, replacement).apply(clip)
        _HostMethodFollower(self.path, self.wrap, replacement).install(patcher)


@dataclass(frozen=True, slots=True)
class _HostMethodFollower:
    """Rebuild one wrapped method whenever Comfy clones onto another loaded model."""

    path: str
    wrap: HostMethodWrapper
    replacement: Callable[..., object]

    @property
    def _key(self) -> str:
        """Name this path's callback in Comfy's keyed registry."""

        return f"simple_syrup.host_method.{self.path}"

    def install(self, patcher: ModelPatcher) -> None:
        """Observe clones of one patcher that owns the current wrapped method."""

        ModelKeyedCallbackMutation(CallbacksMP.ON_CLONE, self._key, self).apply(patcher)

    def __call__(self, source: ModelPatcher, clone: ModelPatcher) -> None:
        """Rebind only this wrapper, and only when the loaded model changed."""

        if clone.model is source.model:
            return
        if clone.object_patches.get(self.path) is not self.replacement:
            return
        replacement = self.wrap(_host_method(clone, self.path))
        ModelObjectPatchReplacementMutation(
            self.path, self.replacement, replacement
        ).apply(clone)
        clone.remove_callbacks_with_key(CallbacksMP.ON_CLONE, self._key)
        replace(self, replacement=replacement).install(clone)


def _host_method(patcher: ModelPatcher, path: str) -> HostMethod:
    """Read one method beneath any patch currently live on the loaded model."""

    owner_path, _separator, _name = path.rpartition(".")
    owner = get_attr(patcher.model, owner_path) if owner_path else patcher.model
    backup = patcher.object_patches_backup
    original = backup[path] if path in backup else get_attr(patcher.model, path)
    return HostMethod(owner, original)
