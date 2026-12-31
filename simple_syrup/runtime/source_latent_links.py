# SimpleSyrup - workflow-focused ComfyUI extensions for image generation
# Copyright (C) 2026  Artificial Sweetener and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Link nodes that read a latent behind an image to that latent before execution.

ComfyUI releases a finished output once no remaining node is linked to it. A node
that asks for its source latent only while it runs can find it already released, and
ComfyUI then samples it again. A direct link keeps the latent until it is used.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..domain.graph_provenance import BrokenProvenance, GraphLink
from .comfy_graph_provenance import (
    NodeRegistry,
    links_match,
    parse_graph_link,
    trace_vae_decode_provenance,
)


def link_source_latents(prompt: dict[str, Any], registry: NodeRegistry) -> None:
    """Replace late latent recovery with links ComfyUI can plan around."""

    for node_id, node in tuple(prompt.items()):
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        connect = _CONNECTORS.get(str(node.get("class_type")))
        if connect is not None:
            connect(prompt, node_id, registry)


def reusable_source_latent(
    prompt: Mapping[str, Any], image: object, vae: object, registry: NodeRegistry
) -> GraphLink | None:
    """Return the latent an image was decoded from when the same VAE decoded it."""

    provenance = trace_vae_decode_provenance(prompt, image, registry)
    if isinstance(provenance, BrokenProvenance):
        return None
    if not links_match(vae, provenance.vae_link):
        return None
    return provenance.samples_link


def _connect_recovered_latent(
    prompt: dict[str, Any], node_id: str, registry: NodeRegistry
) -> None:
    """Link Latent From Image's consumers to the original latent."""

    provenance = trace_vae_decode_provenance(
        prompt, prompt[node_id]["inputs"].get("image"), registry
    )
    if not isinstance(provenance, BrokenProvenance):
        _redirect_consumers(prompt, node_id, provenance.samples_link)


def _connect_encoded_latent(
    prompt: dict[str, Any], node_id: str, registry: NodeRegistry
) -> None:
    """Link Simple VAE Encode's consumers to a reusable latent or encode normally."""

    inputs = prompt[node_id]["inputs"]
    if "image" not in inputs or "vae" not in inputs:
        return
    source = reusable_source_latent(prompt, inputs["image"], inputs["vae"], registry)
    if source is not None:
        _redirect_consumers(prompt, node_id, source)
        return
    _become(prompt, node_id, "VAEEncode", pixels=inputs["image"], vae=inputs["vae"])


def _connect_upscaled_latent(
    prompt: dict[str, Any], node_id: str, registry: NodeRegistry
) -> None:
    """Upscale the original latent behind Upscale Latent From Image's input."""

    inputs = prompt[node_id]["inputs"]
    if "upscale_method" not in inputs or "scale_factor" not in inputs:
        return
    provenance = trace_vae_decode_provenance(prompt, inputs.get("image"), registry)
    if isinstance(provenance, BrokenProvenance):
        return
    _become(
        prompt,
        node_id,
        "LatentUpscaleBy",
        samples=list(provenance.samples_link),
        upscale_method=inputs["upscale_method"],
        scale_by=inputs["scale_factor"],
    )


_CONNECTORS: dict[str, Callable[[dict[str, Any], str, NodeRegistry], None]] = {
    "SimpleSyrup.LatentFromImage": _connect_recovered_latent,
    "SimpleSyrup.SimpleVAEEncode": _connect_encoded_latent,
    "SimpleSyrup.UpscaleLatentFromImage": _connect_upscaled_latent,
}


def _redirect_consumers(
    prompt: dict[str, Any], node_id: str, source: GraphLink
) -> None:
    """Point every link to one node's output at the latent it would return."""

    for consumer in prompt.values():
        inputs = consumer.get("inputs") if isinstance(consumer, Mapping) else None
        if not isinstance(inputs, dict):
            continue
        for name, value in tuple(inputs.items()):
            if parse_graph_link(value) == (node_id, 0):
                inputs[name] = list(source)


def _become(
    prompt: dict[str, Any], node_id: str, class_type: str, **inputs: object
) -> None:
    """Run a host node in place, keeping the graph identity users see."""

    prompt[node_id] = {**prompt[node_id], "class_type": class_type, "inputs": inputs}
