# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prove regional phases follow the denoising run while noise is inverted."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from comfy.model_sampling import CONST, EPS

from simple_syrup.domain.noise_inversion import NoiseInversionOptions
from simple_syrup.domain.noise_reuse import NoiseReuseOptions
from simple_syrup.runtime import guided_sampling, noise_inversion
from simple_syrup.runtime.attention_coupling.unet_attention_phase_schedule import (
    StandardUnetAttentionPhaseSchedule,
)
from simple_syrup.runtime.attention_region_cadence import AttentionCaptureCadence
from simple_syrup.runtime.denoising_schedule import (
    model_call_schedule,
    with_denoising_schedule,
)
from simple_syrup.runtime.noise_reuse_finishing import finish_reused_state
from simple_syrup.runtime.regional_lora.anima_composition_phase_context import (
    AnimaCompositionPhaseContext,
)
from simple_syrup.runtime.regional_lora.anima_composition_phase_wrapper import (
    AnimaCompositionPhaseDiffusionWrapper,
)
from simple_syrup.runtime.regional_lora.anima_module_surface import AnimaModuleSurface

ReadProgress = Callable[[dict[str, Any]], float]


def _unet_progress(options: dict[str, Any]) -> float:
    """Read progress as standard regional attention does."""

    return StandardUnetAttentionPhaseSchedule().resolve(options).denoising_progress


def _capture_progress(options: dict[str, Any]) -> float:
    """Read progress as attention capture does."""

    return AttentionCaptureCadence(1).progress(0, options)


def _anima_progress(options: dict[str, Any]) -> float:
    """Read progress inside a real Anima regional model call."""

    model = torch.nn.Module()
    context = AnimaCompositionPhaseContext()
    wrapper = AnimaCompositionPhaseDiffusionWrapper(
        AnimaModuleSurface(cast(Any, model), (), ()), context
    )

    class _Executor:
        """Run the wrapped model call."""

        class_obj = model

        def __call__(self, **kwargs: object) -> float:
            """Report the phase active during the call."""

            return context.require_current().denoising_progress

    return cast(float, wrapper(cast(Any, _Executor()), transformer_options=options))


READERS = pytest.mark.parametrize(
    "read", (_unet_progress, _capture_progress, _anima_progress)
)


def _model(sampling: Any, sigma_max: float) -> Any:
    """Expose the model fields inversion reads."""

    sampling.sigma_max = sigma_max
    sampling.noise_scale = 1.0
    return SimpleNamespace(
        load_device=torch.device("cpu"),
        get_model_object=lambda _name: sampling,
        model=SimpleNamespace(process_latent_in=lambda value: value),
    )


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record the options each model call receives from ComfyUI's sampler."""

    calls: list[dict[str, Any]] = []

    def sample(**kwargs: Any) -> torch.Tensor:
        """Publish the running sigmas the way ComfyUI's guider does."""

        running = kwargs["sigmas"]

        def denoise(x: torch.Tensor, sigma: torch.Tensor, **extra: Any) -> torch.Tensor:
            """Record one model call."""

            options = extra["model_options"]["transformer_options"]
            calls.append({**options, "sigmas": sigma})
            return x * 0.5

        extra_args = {
            "model_options": {
                "transformer_options": {"sample_sigmas": running, "other": "kept"}
            },
            "seed": kwargs["seed"],
        }
        output = kwargs["sampler"].sampler_function(
            denoise,
            kwargs["latent_image"].clone(),
            running,
            extra_args=extra_args,
            callback=None,
            disable=True,
        )
        options = extra_args["model_options"]
        assert options == {
            "transformer_options": {"sample_sigmas": running, "other": "kept"}
        }
        return cast(torch.Tensor, output)

    monkeypatch.setattr(guided_sampling, "sample_with_optional_negative", sample)
    return calls


@READERS
@pytest.mark.parametrize(
    ("sampling", "sigma_max", "forward"),
    (
        (CONST(), 1.0, torch.tensor([0.6, 0.4, 0.2, 0.0])),
        (EPS(), 14.6, torch.tensor([4.0, 2.0, 1.0, 0.0])),
    ),
)
def test_inversion_reads_progress_from_the_denoising_run(
    model_calls: list[dict[str, Any]],
    read: ReadProgress,
    sampling: Any,
    sigma_max: float,
    forward: torch.Tensor,
) -> None:
    """Place each inversion call where denoising passes the same noise level."""

    noise_inversion.invert_sampling_noise(
        model=_model(sampling, sigma_max),
        latent=torch.full((1, 4, 8, 8), 0.5),
        forward_sigmas=forward,
        positive=[],
        negative=[],
        cfg=4.0,
        seed=7,
        options=NoiseInversionOptions(),
    )

    progress = [read(call) for call in model_calls]
    expected = [
        read({"sample_sigmas": forward, "sigmas": call["sigmas"]})
        for call in model_calls
    ]
    assert len(model_calls) == 3
    assert progress == expected
    assert progress == sorted(progress, reverse=True)
    assert progress[0] > 0.99
    assert 0.0 < progress[-1] < 0.5
    assert all(call["other"] == "kept" for call in model_calls)


@READERS
def test_noise_reuse_finishing_reads_progress_from_the_denoising_run(
    model_calls: list[dict[str, Any]], read: ReadProgress
) -> None:
    """Finish captured noise at the matching point of the receiving run."""

    forward = torch.tensor([0.4, 0.2, 0.0])
    latent = torch.full((1, 4, 8, 8), 0.5)

    finish_reused_state(
        model=SimpleNamespace(load_device="cpu"),
        latent=latent,
        initial=latent,
        begin=0.3,
        forward_sigmas=forward,
        target=0.4,
        options=NoiseReuseOptions(finishing_steps=1),
        positive=[],
        negative=[],
        cfg=4.0,
        seed=7,
        noise_mask=None,
        model_factory=None,
    )

    assert [read(call) for call in model_calls] == [pytest.approx(0.25)]


def test_plain_sampling_keeps_the_schedule_comfy_publishes() -> None:
    """Leave ordinary model calls on ComfyUI's own sigmas."""

    sigmas = torch.tensor([1.0, 0.0])

    assert model_call_schedule({"sample_sigmas": sigmas}) is sigmas
    assert model_call_schedule({"sample_sigmas": sigmas, "simple_syrup": {}}) is sigmas
    assert model_call_schedule({}) is None


def test_publishing_a_schedule_keeps_existing_entries() -> None:
    """Add the schedule to a copy beside other SimpleSyrup call data."""

    sigmas = torch.tensor([1.0, 0.0])
    options = {"simple_syrup": {"spatial_batch_layout": "layout"}, "other": 1}
    extra_args = {"model_options": {"transformer_options": options}, "seed": 3}

    published = with_denoising_schedule(extra_args, sigmas)

    result = published["model_options"]["transformer_options"]
    assert published["seed"] == 3
    assert result["other"] == 1
    assert result["simple_syrup"]["spatial_batch_layout"] == "layout"
    assert model_call_schedule(result) is sigmas
    assert options == {
        "simple_syrup": {"spatial_batch_layout": "layout"},
        "other": 1,
    }


@pytest.mark.parametrize(
    "extra_args",
    (
        {"model_options": []},
        {"model_options": {"transformer_options": []}},
        {"model_options": {"transformer_options": {"simple_syrup": []}}},
    ),
)
def test_malformed_host_options_are_reported(extra_args: dict[str, Any]) -> None:
    """Name the malformed level instead of dropping the schedule."""

    with pytest.raises(TypeError, match="must be a dictionary"):
        with_denoising_schedule(extra_args, torch.tensor([1.0, 0.0]))


def test_malformed_simple_syrup_entry_is_reported_when_read() -> None:
    """Reject a namespace another extension overwrote."""

    with pytest.raises(TypeError, match="must be a dictionary"):
        model_call_schedule({"simple_syrup": 3})
