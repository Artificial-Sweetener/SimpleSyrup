# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Carry replaced model parts inside the replacement that owns them.

ComfyUI restores object patches in the order it applied them. A patch inside
another replaced object is therefore restored onto the original while the
replacement keeps the patched part, and the next load saves that part as the
original. Parts installed inside their replacement leave one patch to restore.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .model_patcher_mutations import ModelExactObjectPatchMutation


@dataclass(frozen=True)
class ModelNestedObjectPatchMutation:
    """Replace one model object whose replacement already holds other parts."""

    root: ModelExactObjectPatchMutation
    parts: tuple[ModelExactObjectPatchMutation, ...]

    @property
    def path(self) -> str:
        """Return the one path ComfyUI patches."""

        return self.root.path

    def apply(self, model: object) -> None:
        """Require every carried part to be unclaimed before patching the root."""

        for part in self.parts:
            part.require_unclaimed(model)
        self.root.apply(model)


def nest_object_patches(
    patches: Sequence[ModelExactObjectPatchMutation],
) -> tuple[ModelNestedObjectPatchMutation, ...]:
    """Install parts of earlier replacements and return the remaining patches.

    A part of a container the original and the replacement share keeps its own
    patch, because restoring it reaches the same container either way.
    """

    replaced: dict[str, tuple[str, object]] = {}
    roots: dict[str, ModelExactObjectPatchMutation] = {}
    carried: dict[str, list[ModelExactObjectPatchMutation]] = {}
    for patch in patches:
        if patch.path in replaced:
            raise ValueError(f"MODEL object path '{patch.path}' is replaced twice.")
        parent_path, _, name = patch.path.rpartition(".")
        owner = replaced.get(parent_path)
        if owner is None:
            roots[patch.path] = patch
            carried[patch.path] = []
            replaced[patch.path] = (patch.path, patch.replacement)
            continue
        root_path, parent = owner
        if getattr(parent, name, None) is not patch.expected_object:
            raise ValueError(
                f"MODEL replacement for '{parent_path}' does not hold the expected "
                f"'{name}'."
            )
        setattr(parent, name, patch.replacement)
        carried[root_path].append(patch)
        replaced[patch.path] = (root_path, patch.replacement)
    return tuple(
        ModelNestedObjectPatchMutation(root, tuple(carried[path]))
        for path, root in roots.items()
    )
