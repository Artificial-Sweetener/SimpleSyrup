# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Adapted from ComfyUI-Anima-2.9B-loraPatch. See third_party/manifest.toml and
# third_party/NOTICE.md.

"""Own where the original Anima blocks sit inside the expanded 2.9B model.

Anima 2.9B keeps all 28 original blocks and adds twelve new ones between them, so
most original blocks have a new number. LoRAs name blocks by number. One made for
the original model therefore reaches the wrong blocks of the expanded model
without any key going missing.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

_ORIGINAL_BLOCK_COUNT = 28
_EXPANDED_BLOCK_COUNT = 40
_ADDED_BLOCKS = frozenset({2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36})
_ORIGINAL_BLOCK_POSITIONS = tuple(
    block for block in range(_EXPANDED_BLOCK_COUNT) if block not in _ADDED_BLOCKS
)
_MODEL_BLOCK_PATTERN = re.compile(r"^diffusion_model\.blocks\.(\d+)(?=\.)")


def anima_model_block(path: str) -> int | None:
    """Return the number of the image block one model path belongs to."""

    match = _MODEL_BLOCK_PATTERN.match(path)
    return None if match is None else int(match.group(1))


def original_block_positions(
    lora_blocks: Collection[int], model_block_count: int
) -> tuple[int, ...] | None:
    """Return each original block's position when a LoRA needs renumbering.

    A LoRA may cover only some blocks, so its highest one decides which model it
    was made for. ``None`` means its numbers already fit the loaded model.
    """

    if model_block_count != _EXPANDED_BLOCK_COUNT or not lora_blocks:
        return None
    if max(lora_blocks) >= _ORIGINAL_BLOCK_COUNT:
        return None
    return _ORIGINAL_BLOCK_POSITIONS


def move_to_position(path: str, positions: Sequence[int]) -> str | None:
    """Renumber one model path, or return ``None`` for a block without position."""

    block = anima_model_block(path)
    if block is None:
        return path
    if block >= len(positions):
        return None
    return _MODEL_BLOCK_PATTERN.sub(f"diffusion_model.blocks.{positions[block]}", path)
