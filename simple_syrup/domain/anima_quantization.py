# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Define versioned, quality-aware Anima quantization profiles."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .model_quantization import (
    QuantizationFormat,
    QuantizationProfile,
    TensorDescriptor,
)

ORIGINAL_PROFILE = QuantizationProfile("original", "Original", 2, frozenset())
FP8_E4M3_PROFILE = QuantizationProfile(
    "fp8-e4m3",
    "FP8 E4M3",
    2,
    frozenset({QuantizationFormat.FP8_E4M3}),
)
FP8_E5M2_PROFILE = QuantizationProfile(
    "fp8-e5m2",
    "FP8 E5M2",
    2,
    frozenset({QuantizationFormat.FP8_E5M2}),
)
MXFP8_PROFILE = QuantizationProfile(
    "mxfp8",
    "MXFP8",
    2,
    frozenset({QuantizationFormat.MXFP8}),
)
NVFP4_MIXED_PROFILE = QuantizationProfile(
    "nvfp4-mixed",
    "NVFP4 (Mixed)",
    3,
    frozenset({QuantizationFormat.FP8_E4M3, QuantizationFormat.NVFP4}),
)
_PROFILES = (
    ORIGINAL_PROFILE,
    FP8_E4M3_PROFILE,
    FP8_E5M2_PROFILE,
    MXFP8_PROFILE,
    NVFP4_MIXED_PROFILE,
)
_MAIN_BLOCK_PATTERN = re.compile(
    r"(?:^|\.)(?:net|diffusion_model)\.blocks\.(?P<index>\d+)\."
)
_PROTECTED_LEADING_BLOCKS = frozenset({0, 1})
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}


@dataclass(frozen=True)
class AnimaQuantizationRecipe:
    """Assign formats only within Anima's quality-safe DiT block envelope."""

    model_family: str = "Anima"
    version: int = 3

    @property
    def profiles(self) -> tuple[QuantizationProfile, ...]:
        """Return Anima's stable workflow-facing profile order."""

        return _PROFILES

    def profile_from_selection(self, selection: str) -> QuantizationProfile:
        """Parse one current workflow selection into its profile."""

        for profile in self.profiles:
            if selection in (profile.label, profile.profile_id):
                return profile
        valid = ", ".join(profile.label for profile in self.profiles)
        raise ValueError(f"quantization profile must be one of: {valid}.")

    def assign_formats(
        self,
        tensors: Sequence[TensorDescriptor],
        profile: QuantizationProfile,
    ) -> dict[str, QuantizationFormat]:
        """Quantize inner-block matrices; keep the first two and last blocks intact."""

        if profile not in self.profiles:
            raise ValueError(
                f"Unknown Anima quantization profile '{profile.profile_id}'."
            )
        if profile.is_original:
            return {}
        blocks = {
            tensor.name: int(match.group("index"))
            for tensor in tensors
            if (match := _MAIN_BLOCK_PATTERN.search(tensor.name)) is not None
        }
        protected = _PROTECTED_LEADING_BLOCKS | {max(blocks.values(), default=0)}
        assigned: dict[str, QuantizationFormat] = {}
        for tensor in tensors:
            block = blocks.get(tensor.name)
            if block is None or block in protected or not _is_eligible(tensor):
                continue
            quantization_format = _inner_block_format(tensor.name, profile)
            if quantization_format is not None:
                assigned[tensor.name] = quantization_format
        return assigned


def _inner_block_format(
    name: str, profile: QuantizationProfile
) -> QuantizationFormat | None:
    """Return one profile's format for an eligible inner-block matrix."""

    if profile.profile_id != NVFP4_MIXED_PROFILE.profile_id:
        return next(iter(profile.required_formats))
    if "v_proj" in name or ".mlp." in name:
        return QuantizationFormat.FP8_E4M3
    if any(projection in name for projection in ("q_proj", "k_proj", "output_proj")):
        return QuantizationFormat.NVFP4
    return None


def _is_eligible(tensor: TensorDescriptor) -> bool:
    """Exclude non-matrix weights and layers whose precision drives quality."""

    return (
        _is_matrix_weight(tensor)
        and "llm_adapter" not in tensor.name
        and "adaln_modulation" not in tensor.name
    )


def _is_matrix_weight(tensor: TensorDescriptor) -> bool:
    """Return whether a tensor is an eligible floating-point matrix weight."""

    return (
        tensor.dtype_name in _FLOAT_DTYPES
        and len(tensor.shape) == 2
        and tensor.name.endswith(".weight")
    )
