# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove standard adapter decoding and exhaustive Anima target admission."""

from __future__ import annotations

import pytest
import torch

from simple_syrup.runtime.regional_lora.anima_targets import (
    ANIMA_LORA_TARGET_CLASSIFIER,
    AnimaLoraAdmissionError,
    AnimaLoraTargetFamily,
    anima_lora_target_name,
    expected_anima_lora_features,
)
from simple_syrup.runtime.regional_lora.standard_adapter import (
    STANDARD_LORA_ADAPTER_DECODER,
)

from .support.anima_module_surface_fixtures import ANIMA_BLOCK_COUNT


def test_generated_full_surface_admits_every_block_and_family() -> None:
    """Require complete classification of the architecture-owned target surface."""

    weights = _complete_anima_weights(rank=1)
    source_ids = {key: id(value) for key, value in weights.items()}

    admission = ANIMA_LORA_TARGET_CLASSIFIER.admit(
        weights, ANIMA_BLOCK_COUNT, from_file=True
    )

    assert len(admission.targets) == ANIMA_BLOCK_COUNT * len(AnimaLoraTargetFamily)
    assert {target.block_index for target in admission.targets} == set(
        range(ANIMA_BLOCK_COUNT)
    )
    assert {target.family for target in admission.targets} == set(AnimaLoraTargetFamily)
    assert all(target.adapter.rank == 1 for target in admission.targets)
    assert all(target.adapter.down.device.type == "cpu" for target in admission.targets)
    assert all(target.adapter.up.device.type == "cpu" for target in admission.targets)
    assert {key: id(value) for key, value in weights.items()} == source_ids


@pytest.mark.parametrize("block_count", [40, 28])
def test_admitted_blocks_follow_the_loaded_model(block_count: int) -> None:
    """Admit the last block a model has and reject the first it does not have."""

    family = AnimaLoraTargetFamily.SELF_ATTN_Q
    input_features, output_features = expected_anima_lora_features(family)

    def weights_for(block_index: int) -> dict[str, torch.Tensor]:
        """Build one adapter pair for a single block."""

        return _canonical_pair(
            anima_lora_target_name(block_index, family),
            1,
            input_features,
            output_features,
        )

    admission = ANIMA_LORA_TARGET_CLASSIFIER.admit(
        weights_for(block_count - 1), block_count, from_file=True
    )
    assert [target.block_index for target in admission.targets] == [block_count - 1]
    with pytest.raises(
        AnimaLoraAdmissionError,
        match=f"block {block_count}, but this model has {block_count} blocks",
    ):
        ANIMA_LORA_TARGET_CLASSIFIER.admit(
            weights_for(block_count), block_count, from_file=True
        )


@pytest.mark.parametrize(
    ("from_file", "expected"),
    [(True, {16: 23, 17: 25, 27: 39}), (False, {16: 16, 17: 17, 27: 27})],
    ids=["numbered-by-the-file", "resolved-by-comfyui"],
)
@pytest.mark.parametrize("sd_scripts", [False, True])
def test_original_lora_blocks_match_an_expanded_model_once(
    from_file: bool, expected: dict[int, int], sd_scripts: bool
) -> None:
    """Move file numbers to the loaded model and keep already resolved paths."""

    weights: dict[str, torch.Tensor] = {}
    for block in expected:
        target = anima_lora_target_name(block, AnimaLoraTargetFamily.SELF_ATTN_Q)
        if sd_scripts:
            target = f"lora_unet_blocks_{block}_self_attn_q_proj"
        pair = _canonical_pair(target, 1, 2048, 2048)
        weights.update({key: value + block for key, value in pair.items()})

    admission = ANIMA_LORA_TARGET_CLASSIFIER.admit(weights, 40, from_file=from_file)

    base = next(iter(pair.values()))[0, 0].item()
    assert {
        round(target.adapter.down[0, 0].item() - base): target.block_index
        for target in admission.targets
    } == expected
    assert [target.adapter.target for target in admission.targets] == [
        anima_lora_target_name(block, AnimaLoraTargetFamily.SELF_ATTN_Q)
        for block in expected.values()
    ]


def test_generated_mixed_payload_rejects_every_non_diffusion_target_atomically() -> (
    None
):
    """Reject mixed diffusion and LLM targets without returning partial admission."""

    valid_target = anima_lora_target_name(0, AnimaLoraTargetFamily.SELF_ATTN_Q)
    valid_input, valid_output = expected_anima_lora_features(
        AnimaLoraTargetFamily.SELF_ATTN_Q
    )
    weights = _canonical_pair(valid_target, 1, valid_input, valid_output)
    rejected_target_count = 3
    for block_index in range(rejected_target_count):
        target = f"diffusion_model.llm_adapter.blocks.{block_index}.q_proj"
        weights.update(_canonical_pair(target, 1, 2, 2))

    with pytest.raises(AnimaLoraAdmissionError) as captured:
        ANIMA_LORA_TARGET_CLASSIFIER.admit(weights, ANIMA_BLOCK_COUNT, from_file=True)

    assert len(captured.value.issues) == rejected_target_count
    assert all(
        issue.key.startswith("diffusion_model.llm_adapter.blocks.")
        for issue in captured.value.issues
    )
    assert {issue.reason for issue in captured.value.issues} == {
        "Anima LLM adapter target is outside the approved regional "
        "diffusion-LoRA contract"
    }


def test_generated_sd_scripts_layout_preserves_intrinsic_alpha_scale() -> None:
    """Admit a supported alias while preserving its alpha-to-rank scale."""

    input_features, output_features = expected_anima_lora_features(
        AnimaLoraTargetFamily.SELF_ATTN_Q
    )
    weights = {
        "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": torch.zeros(
            (8, input_features), dtype=torch.bfloat16
        ),
        "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight": torch.zeros(
            (output_features, 8), dtype=torch.bfloat16
        ),
        "lora_unet_blocks_0_self_attn_q_proj.alpha": torch.tensor(
            4.0, dtype=torch.bfloat16
        ),
    }

    admission = ANIMA_LORA_TARGET_CLASSIFIER.admit(
        weights, ANIMA_BLOCK_COUNT, from_file=True
    )

    assert len(admission.targets) == 1
    assert {target.block_index for target in admission.targets} == {0}
    assert {target.family for target in admission.targets} == {
        AnimaLoraTargetFamily.SELF_ATTN_Q,
    }
    assert all(target.adapter.rank == 8 for target in admission.targets)
    assert all(target.adapter.intrinsic_scale == 0.5 for target in admission.targets)


def test_admission_reports_every_format_target_block_and_shape_failure() -> None:
    """Aggregate every unsupported key before any partial adapter can execute."""

    weights = {
        "unsupported.lora_down.weight": torch.ones((2, 2)),
        "incomplete.lora_A.weight": torch.ones((2, 2)),
        "foreign.layer.lora_A.weight": torch.ones((2, 2)),
        "foreign.layer.lora_B.weight": torch.ones((2, 2)),
        "diffusion_model.blocks.28.self_attn.q_proj.lora_A.weight": torch.ones(
            (2, 2048)
        ),
        "diffusion_model.blocks.28.self_attn.q_proj.lora_B.weight": torch.ones(
            (2048, 2)
        ),
        "diffusion_model.blocks.0.unknown.lora_A.weight": torch.ones((2, 2048)),
        "diffusion_model.blocks.0.unknown.lora_B.weight": torch.ones((2048, 2)),
        "diffusion_model.blocks.0.mlp.layer1.lora_A.weight": torch.ones((2, 4)),
        "diffusion_model.blocks.0.mlp.layer1.lora_B.weight": torch.ones((8, 2)),
    }

    with pytest.raises(AnimaLoraAdmissionError) as captured:
        ANIMA_LORA_TARGET_CLASSIFIER.admit(weights, ANIMA_BLOCK_COUNT, from_file=True)

    message = str(captured.value)
    assert "before device work" in message
    assert "unsupported.lora_down.weight" in message
    assert "incomplete" in message
    assert "foreign.layer" in message
    assert "blocks.28.self_attn.q_proj" in message
    assert "blocks.0.unknown" in message
    assert "blocks.0.mlp.layer1" in message
    assert len(captured.value.issues) == 6


@pytest.mark.parametrize(
    ("weights", "expected_fragments"),
    [
        (
            object(),
            ("adapter weights must be a mapping",),
        ),
        (
            {
                "target.lora_A.weight": object(),
                "target.lora_B.weight": torch.ones((2, 2)),
            },
            ("target.lora_A.weight", "must be a tensor"),
        ),
        (
            {
                "target.lora_A.weight": torch.ones((2, 2, 1)),
                "target.lora_B.weight": torch.ones((2, 2)),
            },
            ("target.lora_A.weight", "rank 2"),
        ),
        (
            {
                "target.lora_A.weight": torch.ones((2, 2), dtype=torch.int64),
                "target.lora_B.weight": torch.ones((2, 2), dtype=torch.int64),
            },
            ("floating point",),
        ),
        (
            {
                "target.lora_A.weight": torch.tensor([[float("nan"), 0.0]]),
                "target.lora_B.weight": torch.ones((2, 1)),
            },
            ("finite values",),
        ),
        (
            {
                "target.lora_A.weight": torch.ones((3, 2)),
                "target.lora_B.weight": torch.ones((2, 2)),
            },
            ("rank dimensions do not match",),
        ),
    ],
)
def test_standard_decoder_rejects_every_malformed_pair_field(
    weights: object,
    expected_fragments: tuple[str, ...],
) -> None:
    """Return complete typed format issues instead of a partial decoded target."""

    result = STANDARD_LORA_ADAPTER_DECODER.decode(weights)

    assert result.targets == ()
    message = "\n".join(f"{issue.key}: {issue.reason}" for issue in result.issues)
    assert all(fragment in message for fragment in expected_fragments)


def test_standard_decoder_preserves_deterministic_target_order() -> None:
    """Normalize mapping order while retaining original CPU tensor identities."""

    second_down = torch.ones((2, 3))
    second_up = torch.ones((4, 2))
    first_down = torch.ones((1, 2))
    first_up = torch.ones((3, 1))
    weights = {
        "z.lora_B.weight": second_up,
        "a.lora_B.weight": first_up,
        "z.lora_A.weight": second_down,
        "a.lora_A.weight": first_down,
    }

    decoded = STANDARD_LORA_ADAPTER_DECODER.decode(weights)

    assert decoded.issues == ()
    assert [target.target for target in decoded.targets] == ["a", "z"]
    assert decoded.targets[0].down is first_down
    assert decoded.targets[0].up is first_up
    assert decoded.targets[1].down is second_down
    assert decoded.targets[1].up is second_up


def test_standard_decoder_preserves_sd_scripts_alpha_as_intrinsic_scale() -> None:
    """Normalize down/up pairs while retaining their scalar alpha/rank meaning."""

    down = torch.ones((8, 16), dtype=torch.bfloat16)
    up = torch.ones((32, 8), dtype=torch.bfloat16)
    alpha = torch.tensor(4.0, dtype=torch.bfloat16)

    decoded = STANDARD_LORA_ADAPTER_DECODER.decode(
        {
            "target.lora_down.weight": down,
            "target.lora_up.weight": up,
            "target.alpha": alpha,
        }
    )

    assert decoded.issues == ()
    assert len(decoded.targets) == 1
    assert decoded.targets[0].down is down
    assert decoded.targets[0].up is up
    assert decoded.targets[0].rank == 8
    assert decoded.targets[0].intrinsic_scale == 0.5


def _complete_anima_weights(*, rank: int) -> dict[str, torch.Tensor]:
    """Build every admitted target from architecture dimensions alone."""

    weights: dict[str, torch.Tensor] = {}
    for block_index in range(ANIMA_BLOCK_COUNT):
        for family in AnimaLoraTargetFamily:
            target = anima_lora_target_name(block_index, family)
            input_features, output_features = expected_anima_lora_features(family)
            weights.update(
                _canonical_pair(target, rank, input_features, output_features)
            )
    return weights


def _canonical_pair(
    target: str,
    rank: int,
    input_features: int,
    output_features: int,
) -> dict[str, torch.Tensor]:
    """Build one standard adapter pair from explicit dimensions."""

    return {
        f"{target}.lora_A.weight": torch.zeros((rank, input_features)),
        f"{target}.lora_B.weight": torch.zeros((output_features, rank)),
    }
