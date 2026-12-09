"""Verify a published rigid asset and summarize the evidence for its revision."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
from typing import Any

from .rigid_glb import read_glb, samples


class ConditioningError(ValueError):
    """The conditioning pipe or its exported asset failed the assembly contract."""


def validate_baked_material(
    doc: dict[str, Any],
    binary: bytes,
    material: dict[str, Any],
    multimaterial: bool,
) -> None:
    """Check the texture slots actually used to shade a conditioned visual mesh."""
    pbr = material.get("pbrMetallicRoughness", {})
    slots = [(material, "normalTexture"), (material, "occlusionTexture")]
    if multimaterial:
        slots.extend([(pbr, "baseColorTexture"), (pbr, "metallicRoughnessTexture")])
    images: dict[str, int] = {}
    for owner, slot in slots:
        try:
            texture = owner[slot]["index"]
            image = doc["textures"][texture]["source"]
            descriptor = doc["images"][image]
            view_index = descriptor["bufferView"]
            view = doc["bufferViews"][view_index]
            start, size = view.get("byteOffset", 0), view["byteLength"]
            valid = (
                min(texture, image, view_index, start) >= 0
                and view["buffer"] == 0
                and descriptor["mimeType"] == "image/png"
                and size >= 8
                and start + size <= len(binary)
                and binary[start : start + 8] == b"\x89PNG\r\n\x1a\n"
            )
        except (IndexError, KeyError, TypeError):
            valid = False
        if not valid:
            raise ConditioningError(f"missing embedded {slot}; omit condition to use the default bake")
        images[slot] = image
    if len(set(images.values())) != (3 if multimaterial else 2) or (
        multimaterial and images["occlusionTexture"] != images["metallicRoughnessTexture"]
    ):
        raise ConditioningError("invalid baked map bindings; omit condition to use the default bake")


def validate_animated_asset(cad_path: Path, animated_path: Path) -> None:
    """Verify the delivery contract against the source assembly before committing its revision."""
    import re

    cad, _ = read_glb(cad_path)
    doc, binary = read_glb(animated_path)
    source_parts = {node["name"] for node in cad["nodes"] if "mesh" in node}
    source_materials = {p.get("material") for mesh in cad["meshes"] for p in mesh["primitives"]}
    nodes = doc["nodes"]
    roots = [nodes[i] for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    root_names = {node["name"] for node in roots}
    single_asset = len(source_parts) == 1 and root_names == {"asset"}
    if root_names != source_parts and not single_asset:
        raise ConditioningError("conditioning changed the named assembly parts; omit condition to preserve them")
    checked: set[int] = set()
    for node in roots:
        name = node["name"]
        hull_name = re.compile(rf"UCX_{re.escape(name)}(?:_\d+)?")
        if not any(
            "mesh" in nodes[i] and hull_name.fullmatch(nodes[i]["name"])
            for i in node.get("children", [])
        ):
            raise ConditioningError(
                f"{name} has no attached collision hull; omit condition or include decompose(per_part=true)"
            )
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if "TEXCOORD_0" not in prim["attributes"] or "material" not in prim:
                raise ConditioningError(
                    f"{name} has no textured material; omit condition to use the default bake"
                )
            index = prim["material"]
            if index not in checked:
                validate_baked_material(doc, binary, doc["materials"][index], len(source_materials) > 1)
                checked.add(index)


def image_digests(doc: dict[str, Any], data: bytes) -> list[bytes]:
    result: list[bytes] = []
    for image in doc["images"]:
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        result.append(hashlib.sha256(data[start : start + view["byteLength"]]).digest())
    return result


def pose_tracks(doc: dict[str, Any], data: bytes) -> dict[tuple[str, str], Any]:
    (clip,) = doc["animations"]
    tracks: dict[tuple[str, str], Any] = {}
    for channel in clip["channels"]:
        target = channel["target"]
        name = doc["nodes"][target["node"]]["name"]
        sampler = clip["samplers"][channel["sampler"]]
        key = (name, target["path"])
        if key in tracks:
            raise ValueError(f"duplicate animation track {key}")
        tracks[key] = (samples(doc, data, sampler["input"]), samples(doc, data, sampler["output"]))
    return tracks


def verify_asset(directory: Path, files: dict[str, Any]) -> dict[str, Any]:
    path = lambda key: directory / files[key]
    validate_animated_asset(path("cad"), path("animated"))
    doc, data = read_glb(path("animated"))
    visual, pixels = read_glb(path("visual"))
    if image_digests(doc, data) != image_digests(visual, pixels):
        raise ValueError("embedded maps differ from the conditioned asset")
    tracks = pose_tracks(doc, data)
    if not tracks or tracks != pose_tracks(*read_glb(path("motion"))):
        raise ValueError("embedded pose samples differ from the supplied BoneDry clip")
    nodes = doc["nodes"]
    roots = [nodes[i] for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    times = next(iter(tracks.values()))[0]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("pose times must increase")
    hulls: dict[str, int] = {}
    for root in roots:
        name = root["name"]
        hulls[name] = sum(nodes[i]["name"].startswith("UCX_") for i in root["children"])
        for prop in ("translation", "rotation"):
            stamps, values = tracks[name, prop]
            if stamps != times or len(values) != len(times) or not all(
                math.isfinite(x) for row in values for x in row
            ):
                raise ValueError(f"invalid sampled pose on {name}")
            if prop == "rotation" and any(abs(sum(x * x for x in q) - 1.0) > 1e-5 for q in values):
                raise ValueError(f"invalid quaternion on {name}")
    return {
        "maps_preserved": len(doc["images"]),
        "attached_hulls": hulls,
        "samples_matching_motion_per_link": len(times),
    }


def verify_preview(path: Path, log: str) -> None:
    with Path(path).open("rb") as stream:
        header = stream.read(24)
    if (
        header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
        or struct.unpack(">II", header[16:24]) != (480, 480)
        or "strict=PASS" not in log
    ):
        raise ValueError(f"missing strict 480x480 render at {path}")
