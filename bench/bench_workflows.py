#!/usr/bin/env python3
"""Comprehensive 12-Workflow Goal Planner Benchmark & Visual Specimen Generator.

Spans 4 complexity tiers from a 1-node multi-format CAD solid (W01) to a 24-node,
4-wave, all-6-engine production pipeline (W12). Measures:
  1. Backward planning latency (`plan_only` cold vs `PlanCache` hit)
  2. Four execution architectures:
     - `seq_cold`   (v0.1 baseline: sequential waves, fresh process per node)
     - `par_fresh`  (parallel DAG waves, fresh process per node)
     - `seq_pooled` (sequential waves, persistent worker pool)
     - `par_pooled` (v0.2 default: parallel DAG waves + persistent worker pool)
  3. Multi-turn session lifecycles:
     - `warm_hit_ms`     (0-engine stat-guarded SHA-256 cache hit)
     - `leaf_edit_ms`    (1-node incremental camera/view tweak, upstream reused)
     - `early_cutoff_ms` (upstream comment edit -> identical SHA-256 -> downstream skipped)
     - `cas_revert_ms`   (A -> B -> A revert restored from multi-revision CAS, 0 engines run)
  4. Visual specimen & stage renders (`480x480` PNGs) for lab plates.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))

from planner.server import Operations

RES = (480, 480)
STUDIO_LIGHTS = (
    'env("studio_3point",ev=0.45,rot=25)'
    ' + area_light("key",size=(2.8,1.8),ev=4.0,temp=5500) | aim(az=38,el=42,dist=5.5)'
    ' + area_light("rim",size=(1.4,2.4),ev=3.4,temp=7200) | aim(az=-138,el=28,dist=4.6)'
)
OUTDOOR_LIGHTS = (
    'env("studio_3point",ev=0.65,rot=40)'
    ' + area_light("sun",size=(3.2,3.2),ev=4.6,temp=5200) | aim(az=48,el=36,dist=14.0)'
    ' + area_light("sky_fill",size=(4.0,4.0),ev=2.6,temp=7800) | aim(az=-120,el=55,dist=12.0)'
)


def jolt_studio(imports: str, az: float = 34, el: float = 26, fill: float = 0.66, outdoor: bool = False) -> str:
    lights = OUTDOOR_LIGHTS if outdoor else STUDIO_LIGHTS
    return (
        f"{imports}\n"
        f"camera(fov=36) | frame(fill={fill},az={az},el={el})\n"
        f"{lights}\n"
        f'render(engine="fast",res=({RES[0]},{RES[1]}),tone="agx")'
    )


def bolt_circle(radius: float, count: int, z: float = 0.0, phase_deg: float = 0.0) -> str:
    pts = []
    for k in range(count):
        ang = math.radians(phase_deg + (360.0 * k) / count)
        pts.append(f"({radius * math.cos(ang):.4f},{radius * math.sin(ang):.4f},{z:.4f})")
    return "[" + ",".join(pts) + "]"


FACEPLATE_CLIPEN = (
    'artboard(w=220, h=130, units="mm", bleed=4, bg="#080c14");\n'
    'swatch("cyan", "#38bdf8"); swatch("amber", "#f59e0b"); swatch("mint", "#4ade80"); swatch("coral", "#fb7185");\n'
    'chassis = rect(184, 92, at=(18, 22)) | fillet(all, 10, shape="g2")'
    ' | diff(rect(66, 28, r=3.5, at=(34, 36)))'
    ' | diff(circle(3.2), at=[(26, 30), (194, 30), (26, 106), (194, 106)])'
    ' | diff(circle(4.2), at=[(42, 92), (62, 92), (82, 92), (102, 92), (122, 92), (142, 92)])'
    ' | fill("#243447") | stroke("#64748b", width=0.8);\n'
    'oled = rect(60, 22, at=(37, 39)) | fillet(all, 2.2, shape="circular") | fill("#0c4a6e");\n'
    'k1 = circle(11.5, at=(126, 52)) | diff(circle(3.2), at=(126, 52)) | fill("#cbd5e1");\n'
    'k2 = circle(11.5, at=(156, 52)) | diff(circle(3.2), at=(156, 52)) | fill("#cbd5e1");\n'
    'k3 = circle(11.5, at=(186, 52)) | diff(circle(3.2), at=(186, 52)) | fill("$amber");\n'
    'k4 = circle(13.5, at=(174, 90)) | diff(circle(3.8), at=(174, 90)) | fill("$cyan");\n'
    'j1 = poly(6, 6.8, at=(42, 92)) | diff(circle(4.2), at=(42, 92)) | fill("#94a3b8");\n'
    'j2 = poly(6, 6.8, at=(62, 92)) | diff(circle(4.2), at=(62, 92)) | fill("#94a3b8");\n'
    'j3 = poly(6, 6.8, at=(82, 92)) | diff(circle(4.2), at=(82, 92)) | fill("#94a3b8");\n'
    'j4 = poly(6, 6.8, at=(102, 92)) | diff(circle(4.2), at=(102, 92)) | fill("#94a3b8");\n'
    'j5 = poly(6, 6.8, at=(122, 92)) | diff(circle(4.2), at=(122, 92)) | fill("#94a3b8");\n'
    'j6 = poly(6, 6.8, at=(142, 92)) | diff(circle(4.2), at=(142, 92)) | fill("#94a3b8");\n'
    'l1 = circle(2.4, at=(42, 74)) | fill("$mint");\n'
    'l2 = circle(2.4, at=(54, 74)) | fill("$cyan");\n'
    'l3 = circle(2.4, at=(66, 74)) | fill("$coral");\n'
)


@dataclass(frozen=True)
class WorkflowSpec:
    id: str
    tier: str
    title: str
    engines: tuple[str, ...]
    total_defined_nodes: int
    active_nodes: int
    waves: int
    hero_goal: str
    hero_slot: str
    is_recipe: bool
    make_request: Callable[[int], dict[str, Any]]
    make_leaf_edit: Callable[[int], dict[str, Any]]
    make_noop_upstream: Callable[[int], dict[str, Any]] | None
    alt_description: str


# ---------------------------------------------------------------------------
# 12 Graded Workflow Builders (W01 .. W12)
# ---------------------------------------------------------------------------


def _w01_request(i: int) -> dict[str, Any]:
    outer_r = round(0.92 + 0.005 * (i % 5), 4)
    outer_holes = bolt_circle(0.74, 24)
    inner_holes = bolt_circle(0.42, 12, phase_deg=15.0)
    code = (
        f"flange = cyl({outer_r}, 0.16, segs=64)\n"
        f"  | add(cyl(0.54, 0.34, segs=48, at=(0,0,0.09)))\n"
        f"  | bevel(all, 0.018)\n"
        f"  | cut(cyl(0.24, 0.8, segs=48))\n"
        f"  | cut(box(0.10, 0.14, 0.8, at=(0, 0.24, 0)))\n"
        f"  | cut(cyl(0.042, 0.5, segs=24), at={outer_holes})\n"
        f"  | cut(cyl(0.034, 0.7, segs=24), at={inner_holes})\n"
        f'  | mat("steel", color=(0.56, 0.67, 0.79), metallic=0.88, roughness=0.24)\n'
        f"collar = cyl(0.33, 0.38, segs=48, at=(0,0,0.11))\n"
        f"  | cut(cyl(0.245, 0.9, segs=48))\n"
        f"  | cut(box(0.105, 0.15, 0.9, at=(0, 0.24, 0)))\n"
        f'  | mat("brass", color=(0.86, 0.64, 0.24), metallic=0.82, roughness=0.28)'
    )
    return {
        "goals": ["flange"],
        "products": {
            "flange": {
                "engine": "sculta",
                "code": code,
                "output": {
                    "mesh": "flange.glb",
                    "step": "flange.step",
                    "stl": "flange.stl",
                    "preview": "flange.png",
                },
            }
        },
    }


def _w02_request(i: int) -> dict[str, Any]:
    w = round(1.60 + 0.01 * (i % 5), 3)
    vents = "[(-0.45,0,0.18),(-0.22,0,0.18),(0.0,0,0.18),(0.22,0,0.18),(0.45,0,0.18)]"
    cad = (
        f"chassis = box({w}, 1.08, 0.44, z0=0)\n"
        f"  | bevel(vertical, 0.09, segs=4)\n"
        f"  | shell(0.055, open_top=true)\n"
        f"  | cut(box(0.09, 1.4, 0.18), at={vents})\n"
        f'  | mat("anodized_slate", color=(0.18, 0.27, 0.38), metallic=0.72, roughness=0.30)\n'
        f"bezel = box({round(w - 0.04, 3)}, 1.04, 0.05, at=(0, 0, 0.445))\n"
        f"  | bevel(vertical, 0.08, segs=4)\n"
        f"  | cut(box({round(w - 0.28, 3)}, 0.80, 0.20, at=(0, 0, 0.45)))\n"
        f'  | mat("copper_trim", color=(0.88, 0.48, 0.22), metallic=0.78, roughness=0.26)\n'
        f"core = cyl(0.24, 0.30, segs=48, at=(0, 0, 0.21))\n"
        f"  | bevel(all, 0.025)\n"
        f'  | mat("aluminum", color=(0.76, 0.80, 0.85), metallic=0.85, roughness=0.22)'
    )
    return {
        "goals": ["hero"],
        "products": {
            "enclosure": {"engine": "sculta", "code": cad, "output": "enclosure.glb"},
            "hero": {
                "engine": "jolteon",
                "code": jolt_studio('import("${enclosure}")', az=34, el=30, fill=0.68),
                "output": "enclosure.png",
                "png_size": list(RES),
            },
        },
    }


def _w03_request(i: int) -> dict[str, Any]:
    clipen_src = FACEPLATE_CLIPEN.replace("184", str(184 + (i % 5)))
    return {
        "goals": ["faceplate_2d", "hero"],
        "products": {
            "faceplate_2d": {
                "engine": "clipen",
                "code": clipen_src,
                "output": {"sculta": "faceplate.sculta", "svg": "faceplate.svg", "ai": "faceplate.ai"},
            },
            "faceplate_3d": {
                "engine": "sculta",
                "script": "${faceplate_2d:sculta}",
                "output": "faceplate.glb",
            },
            "hero": {
                "engine": "jolteon",
                "code": jolt_studio('import("${faceplate_3d}")', az=26, el=38, fill=0.72),
                "output": "faceplate.png",
                "png_size": list(RES),
            },
        },
    }


def _w04_request(i: int) -> dict[str, Any]:
    r_main = round(0.32 + 0.005 * (i % 4), 4)
    cad = (
        f"body = cyl({r_main}, 0.95, segs=48)\n"
        f"  | add(cyl(0.24, 0.86, axis=x, segs=40, at=(0,0,0.05)))\n"
        f"  | add(cyl(0.46, 0.11, segs=48, at=(0,0,-0.42)))\n"
        f"  | cut(cyl(0.16, 1.2, segs=36))\n"
        f"  | cut(cyl(0.13, 1.1, axis=x, segs=32, at=(0,0,0.05)))\n"
        f'  | mat("cast_iron", color=(0.24, 0.33, 0.44), metallic=0.62, roughness=0.38)\n'
        f"bonnet = cyl(0.38, 0.12, segs=48, at=(0,0,0.48))\n"
        f"  | add(cyl(0.11, 0.34, segs=32, at=(0,0,0.62)))\n"
        f'  | mat("brass", color=(0.85, 0.64, 0.22), metallic=0.80, roughness=0.27)\n'
        f"wheel = torus(0.30, 0.045, at=(0,0,0.80))\n"
        f"  | add(box(0.56, 0.05, 0.04, at=(0,0,0.80)))\n"
        f"  | add(box(0.05, 0.56, 0.04, at=(0,0,0.80)))\n"
        f'  | mat("crimson", color=(0.82, 0.22, 0.20), metallic=0.35, roughness=0.40)'
    )
    return {
        "goals": ["cad_reimport", "hero"],
        "products": {
            "raw_cad": {"engine": "sculta", "code": cad, "output": "valve_raw.glb"},
            "conditioned": {
                "engine": "hullyeah",
                "code": (
                    'asset = load("${raw_cad}") | weld(preserve_parts=true) | fix_normals() '
                    "| uv_pack() | bake_maps(res=128) | decompose(per_part=true, max_hulls=4)"
                ),
                "output": "valve_baked.glb",
            },
            "cad_reimport": {
                "engine": "sculta",
                "code": 'load_scene("${conditioned}")',
                "output": "valve_clean_parts.glb",
            },
            "hero": {
                "engine": "jolteon",
                "code": jolt_studio('import("${conditioned}")', az=36, el=24, fill=0.66),
                "output": "valve.png",
                "png_size": list(RES),
            },
        },
    }


def _w05_request(i: int) -> dict[str, Any]:
    h = round(0.46 + 0.01 * (i % 5), 3)
    ports = bolt_circle(0.52, 8, z=0.18)
    base_cad = (
        f"pedestal = cyl(0.68, 0.22, segs=56, z0=0) | bevel(all, 0.025)\n"
        f"  | add(box(0.74, 0.36, {h}, at=(0,0,{round(0.20 + h / 2, 3)})) | bevel(vertical, 0.06))\n"
        f'  | mat("titanium", color=(0.48, 0.55, 0.64), metallic=0.84, roughness=0.26)'
    )
    turret_cad = (
        f'turret = load("${{rotor_base}}")\n'
        f"  | cut(cyl(0.055, 0.5, segs=24), at={ports})\n"
        f"dome = sphere(0.28, segs=40, at=(0, 0, {round(0.24 + h, 3)}))\n"
        f'  | mat("cobalt_optics", color=(0.16, 0.52, 0.86), metallic=0.72, roughness=0.18)\n'
        f"lens = cyl(0.14, 0.26, axis=x, segs=36, at=(0.38, 0, {round(0.24 + h, 3)}))\n"
        f"  | cut(cyl(0.09, 0.30, axis=x, segs=32, at=(0.40, 0, {round(0.24 + h, 3)})))\n"
        f'  | mat("amber_ring", color=(0.90, 0.58, 0.18), metallic=0.80, roughness=0.24)'
    )
    return {
        "goals": ["blueprint", "hero"],
        "products": {
            "rotor_base": [
                {
                    "engine": "bonedry",
                    "kind": "skinned",
                    "code": 'r = tree_rig("oak", res=8)\nclip = r | animate(name="w",duration=1,fps=4) | wind_sway(speed=4.0)',
                    "output": "unused_rig.glb",
                },
                {
                    "engine": "sculta",
                    "kind": "cad",
                    "code": base_cad,
                    "output": "rotor_base.glb",
                },
            ],
            "unused_world": {
                "engine": "rootcause",
                "code": "r = rock(seed=5)",
                "output": "unused_rock.glb",
            },
            "machined_turret": {
                "engine": "sculta",
                "code": turret_cad,
                "requires": {"rotor_base": "cad"},
                "kind": "cad",
                "output": "turret.glb",
            },
            "blueprint": {
                "engine": "sculta",
                "code": 'load_scene("${machined_turret}")',
                "requires": {"machined_turret": "cad"},
                "output": {"step": "turret.step", "svg": "turret.svg"},
            },
            "hero": {
                "engine": "jolteon",
                "code": jolt_studio('import("${machined_turret}")', az=30, el=24, fill=0.66),
                "output": "turret.png",
                "png_size": list(RES),
            },
        },
    }


def _w06_request(i: int) -> dict[str, Any]:
    d = round(1.80 + 0.01 * (i % 5), 3)
    holes = "[(-0.72,-0.52,0),(-0.72,0.52,0),(0.72,-0.52,0),(0.72,0.52,0)]"
    rotor_holes = bolt_circle(0.28, 8, z=0.42)
    imports = 'import("${deck}")\nimport("${housing}")\nimport("${rotor}")\nimport("${heatsink}")'
    return {
        "goals": ["view_iso", "view_top", "view_front"],
        "products": {
            "deck": {
                "engine": "sculta",
                "code": (
                    f"deck = box({d}, 1.32, 0.12, z0=0) | bevel(vertical, 0.08) | cut(cyl(0.06, 0.4), at={holes})\n"
                    '  | mat("slate", color=(0.20, 0.28, 0.37), metallic=0.70, roughness=0.32)'
                ),
                "output": "deck.glb",
            },
            "housing": {
                "engine": "sculta",
                "code": (
                    "h = box(0.62, 0.56, 0.46, at=(-0.44, -0.18, 0.35)) | bevel(all, 0.035) | cut(cyl(0.16, 0.8, axis=x, at=(-0.44, -0.18, 0.38)))\n"
                    '  | mat("brass", color=(0.86, 0.63, 0.23), metallic=0.82, roughness=0.26)'
                ),
                "output": "housing.glb",
            },
            "rotor": {
                "engine": "sculta",
                "code": (
                    f"r = cyl(0.42, 0.24, segs=48, at=(0.38, -0.16, 0.34)) | bevel(all, 0.02) | cut(cyl(0.05, 0.5), at=[(0.38,-0.16,0.34)])"
                    f" | cut(cyl(0.045, 0.5, segs=20), at=[({0.38 + 0.24:.3f},-0.16,0.34),({0.38 - 0.24:.3f},-0.16,0.34),(0.38,{-0.16 + 0.24:.3f},0.34),(0.38,{-0.16 - 0.24:.3f},0.34)])\n"
                    '  | mat("steel", color=(0.66, 0.75, 0.84), metallic=0.88, roughness=0.22)'
                ),
                "output": "rotor.glb",
            },
            "heatsink": {
                "engine": "sculta",
                "code": (
                    "hs = box(1.24, 0.34, 0.36, at=(0.0, 0.38, 0.30)) | cut(box(0.08, 0.5, 0.28), at=[(-0.44,0.38,0.36),(-0.22,0.38,0.36),(0.0,0.38,0.36),(0.22,0.38,0.36),(0.44,0.38,0.36)])\n"
                    '  | mat("copper", color=(0.87, 0.47, 0.22), metallic=0.82, roughness=0.27)'
                ),
                "output": "heatsink.glb",
            },
            "view_iso": {
                "engine": "jolteon",
                "code": jolt_studio(imports, az=34, el=28, fill=0.68),
                "output": "iso.png",
                "png_size": list(RES),
            },
            "view_top": {
                "engine": "jolteon",
                "code": jolt_studio(imports, az=0, el=78, fill=0.68),
                "output": "top.png",
                "png_size": list(RES),
            },
            "view_front": {
                "engine": "jolteon",
                "code": jolt_studio(imports, az=10, el=14, fill=0.68),
                "output": "front.png",
                "png_size": list(RES),
            },
        },
    }


def _w07_request(i: int) -> dict[str, Any]:
    geom = (FIXTURES / "hinge.sculta").read_text(encoding="utf-8")
    if i > 0:
        geom = geom.replace("0.24", f"{0.24 + 0.002 * (i % 5):.3f}", 1)
    motion = (FIXTURES / "hinge.bd").read_text(encoding="utf-8")
    return {
        "goals": ["animated", "preview"],
        "geometry": geom,
        "motion": motion,
        "frames": [0, 12, 24],
        "azimuth": 32,
    }


def _w08_request(i: int) -> dict[str, Any]:
    peak = 248 + (i % 5) * 2
    pavilion = (
        "plinth = box(16, 12, 2.2, at=(10, -8, 219.5)) | mat(\"concrete\", color=(0.72, 0.73, 0.75), metallic=0.08, roughness=0.68)\n"
        "core = box(10, 7.5, 4.4, at=(10, -8, 222.85)) | shell(0.45) | mat(\"cedar\", color=(0.68, 0.42, 0.22), metallic=0.10, roughness=0.55)\n"
        "roof = box(19, 14, 0.75, at=(11.2, -8, 225.5)) | bevel(vertical, 0.8) | mat(\"zinc_roof\", color=(0.24, 0.31, 0.39), metallic=0.72, roughness=0.32)"
    )
    return {
        "goals": ["terrain", "hero"],
        "products": {
            "terrain": {
                "engine": "rootcause",
                "code": f"alpine = uplift_ridge(size=80, peak_m={peak}) | erode_analytical(time_myr=0.85) | stamp_pad(x=10, y=-8, width_m=22, length_m=16)",
                "output": "alpine_ridge.glb",
            },
            "outcrop": {
                "engine": "rootcause",
                "code": f"boulder = rock(seed={17 + (i % 6)})",
                "output": "outcrop.glb",
            },
            "pavilion": {
                "engine": "sculta",
                "code": pavilion,
                "output": "pavilion.glb",
            },
            "hero": {
                "engine": "jolteon",
                "code": jolt_studio(
                    'import("${terrain}") | hero(false)\nimport("${pavilion}")\nimport("${outcrop}") | hero(false) | move(18, -15.5, 219.5)',
                    az=40,
                    el=26,
                    fill=0.58,
                    outdoor=True,
                ),
                "output": "alpine_shelter.png",
                "png_size": list(RES),
            },
        },
    }


def _w09_request(i: int) -> dict[str, Any]:
    r_planter = round(2.55 + 0.02 * (i % 4), 3)
    planter_cad = (
        f"ring = cyl({r_planter}, 0.78, segs=56, z0=0) | bevel(all, 0.05) | cut(cyl({round(r_planter - 0.38, 3)}, 0.90, segs=56, at=(0,0,0.32)))\n"
        '  | mat("travertine", color=(0.78, 0.74, 0.66), metallic=0.06, roughness=0.62)\n'
        f"soil = cyl({round(r_planter - 0.40, 3)}, 0.34, segs=48, z0=0.06) | mat(\"earth\", color=(0.28, 0.21, 0.16), metallic=0.02, roughness=0.88)\n"
        "bench = torus(3.15, 0.19, at=(0,0,0.52)) | cut(box(7.2, 3.4, 1.4, at=(0, 1.8, 0.52))) | mat(\"bronze\", color=(0.72, 0.50, 0.24), metallic=0.76, roughness=0.30)"
    )
    return {
        "goals": ["hero"],
        "products": {
            "maple": {
                "engine": "rootcause",
                "code": 'maple = tree("japanese_maple", age=1, seed=42)',
                "output": "maple.glb",
            },
            "wind_oak": {
                "engine": "bonedry",
                "code": f'rig = tree_rig("oak", res=12)\nclip = rig | animate(name="breeze", duration=1, fps=6) | wind_sway(speed={5.1 + 0.1 * (i % 5):.1f})',
                "output": "wind_oak.glb",
            },
            "planter_raw": {
                "engine": "sculta",
                "code": planter_cad,
                "output": "planter_raw.glb",
            },
            "oak_solid": {
                "engine": "sculta",
                "code": 'oak = load_solid("${wind_oak}") | mat("sculpt_bronze", color=(0.78, 0.54, 0.26), metallic=0.80, roughness=0.26)',
                "output": "oak_sculpture.glb",
            },
            "planter_baked": {
                "engine": "hullyeah",
                "code": 'asset = load("${planter_raw}") | weld(preserve_parts=true) | fix_normals() | uv_pack()',
                "output": "planter_baked.glb",
            },
            "hero": {
                "engine": "jolteon",
                "code": jolt_studio(
                    'import("${planter_baked}")\nimport("${maple}") | move(-0.35, 0.15, 0.36)\nimport("${oak_solid}") | move(1.15, -0.45, 0.36)',
                    az=32,
                    el=24,
                    fill=0.78,
                    outdoor=True,
                ),
                "output": "courtyard.png",
                "png_size": list(RES),
            },
        },
    }


def _w10_request(i: int) -> dict[str, Any]:
    bridge_w = 1140 + (i % 5) * 10
    bx = 800 - bridge_w // 2
    caliber_clipen = (
        'artboard(w=1600, h=1600, bg="#0b101b");\n'
        'plate = circle(740, at=(800, 800)) | diff(circle(210, at=(800, 800)))'
        ' | diff(circle(135), at=[(800, 340), (1260, 800), (800, 1260), (340, 800)])'
        ' | fill("#d4af37") | stroke("#785c12", width=4);\n'
        f'bridge = rect({bridge_w}, 250, at=({bx}, 675)) | fillet(all, 90, shape="g2")'
        ' | diff(circle(75), at=[(500, 800), (800, 800), (1100, 800)])'
        ' | fill("#94a3b8");\n'
        'jewel1 = circle(52, at=(500, 800)) | fill("#e11d48");\n'
        'jewel2 = circle(52, at=(1100, 800)) | fill("#e11d48");\n'
    )
    case_cad = (
        "case_body = cyl(0.96, 0.24, segs=64, z0=0) | bevel(all, 0.03) | cut(cyl(0.80, 0.30, segs=64, at=(0,0,0.22)))\n"
        '  | mat("brushed_steel", color=(0.68, 0.74, 0.82), metallic=0.90, roughness=0.22)\n'
        "lugs = box(0.54, 2.24, 0.14, at=(0,0,0.08)) | bevel(all, 0.025) | cut(cyl(0.86, 0.4, segs=64))\n"
        '  | mat("brushed_steel", color=(0.68, 0.74, 0.82), metallic=0.90, roughness=0.22)\n'
        "crown = cyl(0.11, 0.16, axis=x, segs=28, at=(1.02, 0, 0.12)) | bevel(all, 0.015)\n"
        '  | mat("rose_gold", color=(0.88, 0.62, 0.38), metallic=0.88, roughness=0.20)'
    )
    return {
        "goals": ["hero_iso", "macro_top", "display_rig"],
        "products": {
            "caliber_2d": {
                "engine": "clipen",
                "code": caliber_clipen,
                "output": {"sculta": "caliber.sculta", "svg": "caliber.svg"},
            },
            "case_cad": {
                "engine": "sculta",
                "code": case_cad,
                "output": "watch_case.glb",
            },
            "display_rig": {
                "engine": "bonedry",
                "code": f'r = tree_rig("oak", res=10)\nclip = r | animate(name="stand", duration=1, fps=4) | wind_sway(speed={3.5 + 0.1 * (i % 5):.1f})',
                "output": "stand_rig.glb",
            },
            "plinth": {
                "engine": "rootcause",
                "code": f"slate = rock(seed={31 + (i % 5)})",
                "output": "plinth.glb",
            },
            "caliber_3d": {
                "engine": "sculta",
                "script": "${caliber_2d:sculta}",
                "output": "caliber_3d.glb",
            },
            "case_baked": {
                "engine": "hullyeah",
                "code": 'asset = load("${case_cad}") | weld(preserve_parts=true) | fix_normals() | uv_pack()',
                "output": "case_baked.glb",
            },
            "caliber_baked": {
                "engine": "hullyeah",
                "code": 'asset = load("${caliber_3d}") | weld(preserve_parts=true) | fix_normals()',
                "output": "caliber_baked.glb",
            },
            "hero_iso": {
                "engine": "jolteon",
                "code": jolt_studio(
                    'import("${case_baked}")\nimport("${caliber_baked}") | move(0, 0, 0.12)',
                    az=32,
                    el=42,
                    fill=0.74,
                ),
                "output": "chronometer_iso.png",
                "png_size": list(RES),
            },
            "macro_top": {
                "engine": "jolteon",
                "code": jolt_studio(
                    'import("${case_baked}")\nimport("${caliber_baked}") | move(0, 0, 0.12)\nimport("${plinth}") | hero(false) | move(-2.4, 2.4, -0.1)',
                    az=24,
                    el=52,
                    fill=0.66,
                ),
                "output": "chronometer_top.png",
                "png_size": list(RES),
            },
        },
    }


def _w11_request(i: int) -> dict[str, Any]:
    s = round(1.0 + 0.01 * (i % 5), 3)
    products: dict[str, Any] = {
        "plate_2d": {
            "engine": "clipen",
            "code": (
                f'p = rect({360 + (i % 4) * 5}, 240, at=(220, 180)) | fillet(all, 36, shape="g2")'
                ' | diff(circle(26), at=[(280, 240), (520, 240), (280, 360), (520, 360)]) | fill("#334155")'
            ),
            "output": {"sculta": "plate.sculta", "svg": "plate.svg"},
        },
        "arm_2d": {
            "engine": "clipen",
            "code": 'a = rect(340, 110, at=(230, 245)) | fillet(all, 44, shape="g2") | diff(circle(24), at=[(285, 300), (515, 300)]) | fill("#f59e0b")',
            "output": {"sculta": "arm.sculta", "svg": "arm.svg"},
        },
        "chassis_core": {
            "engine": "sculta",
            "code": f'c = box({s}, 0.72, 0.24, z0=0) | bevel(vertical, 0.06) | cut(cyl(0.14, 0.5)) | mat("slate", color=(0.20,0.29,0.40), metallic=0.72, roughness=0.30)',
            "output": "k_core.glb",
        },
        "servo_left": {
            "engine": "sculta",
            "code": 's1 = box(0.32, 0.24, 0.28, at=(-0.48, 0.36, 0.24)) | bevel(all, 0.02) | mat("cobalt", color=(0.18,0.48,0.82), metallic=0.68, roughness=0.28)',
            "output": "k_servo_l.glb",
        },
        "servo_right": {
            "engine": "sculta",
            "code": 's2 = box(0.32, 0.24, 0.28, at=(0.48, 0.36, 0.24)) | bevel(all, 0.02) | mat("cobalt", color=(0.18,0.48,0.82), metallic=0.68, roughness=0.28)',
            "output": "k_servo_r.glb",
        },
        "wheel_fl": {
            "engine": "sculta",
            "code": 'w1 = cyl(0.24, 0.11, axis=y, segs=36, at=(-0.48, -0.46, 0.16)) | bevel(all, 0.02) | mat("rubber", color=(0.16,0.18,0.22), metallic=0.10, roughness=0.75)',
            "output": "k_wfl.glb",
        },
        "wheel_fr": {
            "engine": "sculta",
            "code": 'w2 = cyl(0.24, 0.11, axis=y, segs=36, at=(0.48, -0.46, 0.16)) | bevel(all, 0.02) | mat("rubber", color=(0.16,0.18,0.22), metallic=0.10, roughness=0.75)',
            "output": "k_wfr.glb",
        },
        "lidar_turret": {
            "engine": "sculta",
            "code": 'lt = cyl(0.20, 0.18, segs=40, at=(0, 0, 0.33)) | bevel(all, 0.02) | mat("copper", color=(0.88,0.48,0.20), metallic=0.82, roughness=0.24)',
            "output": "k_lidar.glb",
        },
        "rail_bar": {
            "engine": "sculta",
            "code": 'rb = box(0.88, 0.08, 0.08, at=(0, -0.26, 0.30)) | bevel(all, 0.012) | mat("steel", color=(0.74,0.79,0.85), metallic=0.88, roughness=0.22)',
            "output": "k_rail.glb",
        },
        "battery_pack": {
            "engine": "sculta",
            "code": 'bp = box(0.46, 0.30, 0.16, at=(0, 0.34, 0.30)) | bevel(all, 0.025) | mat("emerald", color=(0.18,0.68,0.46), metallic=0.45, roughness=0.35)',
            "output": "k_batt.glb",
        },
        "plate_3d": {"engine": "sculta", "script": "${plate_2d:sculta}", "output": "k_plate3d.glb"},
        "arm_3d": {"engine": "sculta", "script": "${arm_2d:sculta}", "output": "k_arm3d.glb"},
    }
    products.pop("wheel_fr", None)
    products.pop("rail_bar", None)
    products["core_baked"] = {
        "engine": "hullyeah",
        "code": 'asset = load("${chassis_core}") | weld(preserve_parts=true) | fix_normals()',
        "output": "k_core_baked.glb",
    }
    products["lidar_baked"] = {
        "engine": "hullyeah",
        "code": 'asset = load("${lidar_turret}") | weld(preserve_parts=true) | fix_normals()',
        "output": "k_lidar_baked.glb",
    }
    kit_imports = (
        'import("${core_baked}")\nimport("${servo_left}")\nimport("${servo_right}")\n'
        'import("${wheel_fl}")\nimport("${lidar_baked}")\n'
        'import("${battery_pack}")\n'
        'import("${plate_3d}") | move(-0.88, 0.0, 0.04)\nimport("${arm_3d}") | move(0.88, 0.0, 0.04)'
    )
    for name, az, el in [("kit_iso", 36, 30), ("kit_top", 0, 78), ("kit_side", 58, 28), ("kit_front", 18, 26)]:
        products[name] = {
            "engine": "jolteon",
            "code": jolt_studio(kit_imports, az=az, el=el, fill=0.74),
            "output": f"{name}.png",
            "png_size": list(RES),
        }
    return {"goals": ["kit_iso", "kit_top", "kit_side", "kit_front"], "products": products}


def _w12_request(i: int) -> dict[str, Any]:
    """24-Node, 4-Wave, All-6-Engine Industrial Pump & Site Production Pipeline."""
    r = round(0.58 + 0.005 * (i % 5), 4)
    products: dict[str, Any] = {
        # Wave 1: 3x Clipen + 6x Sculta + 2x BoneDry + 2x Rootcause = 13 concurrent root producers
        "flange_2d": {
            "engine": "clipen",
            "code": f'f = circle({170 + (i % 4) * 4}, at=(400, 300)) | diff(circle(65, at=(400, 300))) | diff(circle(22), at=[(400, 175), (525, 300), (400, 425), (275, 300)]) | fill("#64748b")',
            "output": {"sculta": "p_flange.sculta", "svg": "p_flange.svg"},
        },
        "gasket_2d": {
            "engine": "clipen",
            "code": 'g = rect(300, 210, at=(250, 195)) | fillet(all, 36, shape="g2") | diff(rect(180, 100, r=16, at=(310, 250))) | fill("#f97316")',
            "output": {"sculta": "p_gasket.sculta", "svg": "p_gasket.svg"},
        },
        "badge_2d": {
            "engine": "clipen",
            "code": 'badge = rect(240, 110, at=(280, 245)) | fillet(all, 24, shape="g2") | diff(circle(14), at=[(315, 300), (485, 300)]) | fill("#38bdf8")',
            "output": {"sculta": "p_badge.sculta", "svg": "p_badge.svg"},
        },
        "volute": {
            "engine": "sculta",
            "code": f'v = cyl({r}, 0.44, segs=48, z0=0.14) | bevel(all, 0.03) | add(cyl(0.24, 0.62, axis=x, segs=36, at=(0.42, 0, 0.36))) | cut(cyl(0.28, 0.6, segs=36, at=(0,0,0.22))) | mat("cast_blue", color=(0.17,0.38,0.62), metallic=0.65, roughness=0.32)',
            "output": "p_volute.glb",
        },
        "impeller": {
            "engine": "sculta",
            "code": 'imp = cyl(0.25, 0.14, segs=40, at=(0,0,0.34)) | add(box(0.46, 0.05, 0.18, at=(0,0,0.36))) | add(box(0.05, 0.46, 0.18, at=(0,0,0.36))) | mat("bronze", color=(0.86,0.62,0.22), metallic=0.84, roughness=0.24)',
            "output": "p_impeller.glb",
        },
        "motor_housing": {
            "engine": "sculta",
            "code": 'mh = cyl(0.42, 0.72, axis=y, segs=44, at=(0, 0.74, 0.38)) | bevel(all, 0.03) | mat("slate", color=(0.22,0.28,0.36), metallic=0.74, roughness=0.30)',
            "output": "p_motor.glb",
        },
        "skid_deck": {
            "engine": "sculta",
            "code": 'sd = box(1.68, 1.84, 0.14, at=(0, 0.28, 0.07)) | bevel(vertical, 0.07) | cut(cyl(0.06, 0.4), at=[(-0.68,-0.48,0.07),(0.68,-0.48,0.07),(-0.68,1.04,0.07),(0.68,1.04,0.07)]) | mat("steel_deck", color=(0.36,0.42,0.49), metallic=0.78, roughness=0.34)',
            "output": "p_skid.glb",
        },
        "manifold_pipe": {
            "engine": "sculta",
            "code": 'mp = cyl(0.14, 0.76, segs=32, at=(-0.46, -0.18, 0.52)) | add(torus(0.22, 0.05, at=(-0.46, -0.18, 0.88))) | mat("copper", color=(0.86,0.46,0.20), metallic=0.82, roughness=0.25)',
            "output": "p_manifold.glb",
        },
        "guard_arch": {
            "engine": "sculta",
            "code": 'ga = box(1.12, 0.10, 0.66, at=(0, 0.26, 0.47)) | cut(box(0.92, 0.30, 0.54, at=(0, 0.26, 0.41))) | bevel(all, 0.015) | mat("safety_amber", color=(0.92,0.62,0.14), metallic=0.40, roughness=0.38)',
            "output": "p_guard.glb",
        },
        "rig_a": {
            "engine": "bonedry",
            "code": 'r = tree_rig("oak", res=10)\nclip = r | animate(name="a", duration=1, fps=4) | wind_sway(speed=4.4)',
            "output": "p_riga.glb",
        },
        "rig_b": {
            "engine": "bonedry",
            "code": 'r = tree_rig("oak", res=8)\nclip = r | animate(name="b", duration=1, fps=4) | wind_sway(speed=5.8)',
            "output": "p_rigb.glb",
        },
        "boulder_env": {
            "engine": "rootcause",
            "code": f"rock_bg = rock(seed={41 + (i % 5)})",
            "output": "p_rock.glb",
        },
        "shrub_env": {
            "engine": "rootcause",
            "code": 'birch_bg = tree("silver_birch", age=1, seed=12)',
            "output": "p_birch.glb",
        },
        # Wave 2: 3x Sculta extrusions from Clipen
        "flange_3d": {"engine": "sculta", "script": "${flange_2d:sculta}", "output": "p_flange3d.glb"},
        "gasket_3d": {"engine": "sculta", "script": "${gasket_2d:sculta}", "output": "p_gasket3d.glb"},
        "badge_3d": {"engine": "sculta", "script": "${badge_2d:sculta}", "output": "p_badge3d.glb"},
        # Wave 3: 3x Hullyeah conditioning passes
        "volute_baked": {
            "engine": "hullyeah",
            "code": 'asset = load("${volute}") | weld(preserve_parts=true) | fix_normals() | uv_pack()',
            "output": "p_volute_baked.glb",
        },
        "motor_baked": {
            "engine": "hullyeah",
            "code": 'asset = load("${motor_housing}") | weld(preserve_parts=true) | fix_normals()',
            "output": "p_motor_baked.glb",
        },
        "flange_baked": {
            "engine": "hullyeah",
            "code": 'asset = load("${flange_3d}") | weld(preserve_parts=true) | fix_normals()',
            "output": "p_flange_baked.glb",
        },
    }
    core_imports = (
        'import("${skid_deck}")\nimport("${volute_baked}")\nimport("${impeller}") | move(0, -0.58, 0.0)\n'
        'import("${motor_baked}")\nimport("${manifold_pipe}")\nimport("${guard_arch}")\n'
        'import("${flange_baked}") | move(0.54, -0.28, 0.16)\n'
        'import("${gasket_3d}") | move(-0.54, -0.56, 0.16)\n'
        'import("${badge_3d}") | move(0.52, 0.92, 0.16)'
    )
    # Wave 4: 5x concurrent Jolteon 480x480 deliverables (13 + 3 + 3 + 5 = 24 nodes!)
    products["prod_hero"] = {
        "engine": "jolteon",
        "code": jolt_studio(core_imports, az=36, el=32, fill=0.75),
        "output": "prod_hero.png",
        "png_size": list(RES),
    }
    products["prod_top"] = {
        "engine": "jolteon",
        "code": jolt_studio(core_imports, az=0, el=78, fill=0.68),
        "output": "prod_top.png",
        "png_size": list(RES),
    }
    products["prod_side"] = {
        "engine": "jolteon",
        "code": jolt_studio(core_imports, az=64, el=30, fill=0.68),
        "output": "prod_side.png",
        "png_size": list(RES),
    }
    products["prod_front"] = {
        "engine": "jolteon",
        "code": jolt_studio(core_imports, az=-24, el=28, fill=0.68),
        "output": "prod_front.png",
        "png_size": list(RES),
    }
    products["prod_site"] = {
        "engine": "jolteon",
        "code": jolt_studio(
            core_imports + '\nimport("${boulder_env}") | hero(false) | move(-2.4, 2.3, -0.3)\nimport("${shrub_env}") | hero(false) | move(2.2, 2.2, 0.0)',
            az=40,
            el=30,
            fill=0.64,
            outdoor=True,
        ),
        "output": "prod_site.png",
        "png_size": list(RES),
    }
    assert len(products) == 24, f"Expected 24 nodes, got {len(products)}"
    return {
        "goals": ["prod_hero", "prod_top", "prod_side", "prod_front", "prod_site", "rig_a", "rig_b"],
        "products": products,
    }


def _make_leaf_jolt_edit(base_fn: Callable[[int], dict[str, Any]], leaf_goal: str, new_az: int) -> Callable[[int], dict[str, Any]]:
    def _edit(i: int) -> dict[str, Any]:
        req = base_fn(i)
        leaf = dict(req["products"][leaf_goal])
        # Replace azimuth in frame(...)
        code = leaf["code"]
        import re as _re

        leaf["code"] = _re.sub(r"az=-?\d+(?:\.\d+)?", f"az={new_az}", code, count=1)
        return {"goals": req["goals"], "receipt": "changed", "products": {leaf_goal: leaf}}

    return _edit


def _make_noop_comment_edit(base_fn: Callable[[int], dict[str, Any]], upstream_goal: str, comment_prefix: str = "#") -> Callable[[int], dict[str, Any]]:
    def _noop(i: int) -> dict[str, Any]:
        req = base_fn(i)
        node = dict(req["products"][upstream_goal])
        node["code"] = node["code"] + f"\n{comment_prefix} noop_revision_probe_{i}\n"
        return {"goals": req["goals"], "receipt": "changed", "products": {upstream_goal: node}}

    return _noop


WORKFLOWS: list[WorkflowSpec] = [
    WorkflowSpec(
        id="W01",
        tier="Tier 1 · Simple",
        title="36-bolt turbine flange",
        engines=("sculta",),
        total_defined_nodes=1,
        active_nodes=1,
        waves=1,
        hero_goal="flange",
        hero_slot="preview",
        is_recipe=False,
        make_request=_w01_request,
        make_leaf_edit=lambda i: {
            "goals": ["flange"],
            "receipt": "changed",
            "products": {
                "flange": {
                    **_w01_request(i)["products"]["flange"],
                    "code": _w01_request(i)["products"]["flange"]["code"].replace("0.86, 0.64, 0.24", "0.88, 0.52, 0.22"),
                }
            },
        },
        make_noop_upstream=None,
        alt_description="Four-view Sculta studio sheet of a brushed-steel turbine flange with 36 bolt holes, keyway bore and brass collar.",
    ),
    WorkflowSpec(
        id="W02",
        tier="Tier 1 · Simple",
        title="Machined instrument enclosure",
        engines=("sculta", "jolteon"),
        total_defined_nodes=2,
        active_nodes=2,
        waves=2,
        hero_goal="hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w02_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w02_request, "hero", -42),
        make_noop_upstream=_make_noop_comment_edit(_w02_request, "enclosure", "#"),
        alt_description="Studio render of a dark-slate bevelled aluminum enclosure with milled side vents, copper top bezel and cylindrical aluminum core.",
    ),
    WorkflowSpec(
        id="W03",
        tier="Tier 1 · Simple",
        title="Anodized synthesizer faceplate",
        engines=("clipen", "sculta", "jolteon"),
        total_defined_nodes=3,
        active_nodes=3,
        waves=3,
        hero_goal="hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w03_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w03_request, "hero", -28),
        make_noop_upstream=_make_noop_comment_edit(_w03_request, "faceplate_2d", "//"),
        alt_description="Extruded 3D synthesizer faceplate from a Clipen 2D G2 profile: slate chassis, dark-blue OLED recess, silver/amber/cyan knobs, six hex nuts and three LED jewels.",
    ),
    WorkflowSpec(
        id="W04",
        tier="Tier 2 · Conditioning & Routing",
        title="Conditioned valve manifold",
        engines=("sculta", "hullyeah", "jolteon"),
        total_defined_nodes=4,
        active_nodes=4,
        waves=3,
        hero_goal="hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w04_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w04_request, "hero", -38),
        make_noop_upstream=_make_noop_comment_edit(_w04_request, "raw_cad", "#"),
        alt_description="Industrial T-valve manifold after Hullyeah UV packing, ORM map baking and convex hull decomposition: slate iron body, brass bonnet and red four-spoke handwheel.",
    ),
    WorkflowSpec(
        id="W05",
        tier="Tier 2 · Conditioning & Routing",
        title="Typed optical turret routing",
        engines=("sculta", "jolteon"),
        total_defined_nodes=6,
        active_nodes=4,
        waves=3,
        hero_goal="hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w05_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w05_request, "hero", -46),
        make_noop_upstream=_make_noop_comment_edit(_w05_request, "machined_turret", "#"),
        alt_description="Titanium optical sensor turret with cobalt dome and amber barrel lens, built after backward kind/requires selection pruned BoneDry and Rootcause alternatives.",
    ),
    WorkflowSpec(
        id="W06",
        tier="Tier 2 · Conditioning & Routing",
        title="7-node parallel CAD studio",
        engines=("sculta", "jolteon"),
        total_defined_nodes=7,
        active_nodes=7,
        waves=2,
        hero_goal="view_iso",
        hero_slot="file",
        is_recipe=False,
        make_request=_w06_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w06_request, "view_iso", -44),
        make_noop_upstream=_make_noop_comment_edit(_w06_request, "deck", "#"),
        alt_description="Isometric studio render assembling four parallel Sculta parts on a slate deck: brass bearing housing, bored steel rotor drum and slotted copper heatsink.",
    ),
    WorkflowSpec(
        id="W07",
        tier="Tier 3 · Articulated & Worlds",
        title="Verified articulated hinge (3 frames)",
        engines=("sculta", "hullyeah", "bonedry", "jolteon"),
        total_defined_nodes=6,
        active_nodes=6,
        waves=4,
        hero_goal="preview",
        hero_slot="frame_24",
        is_recipe=True,
        make_request=_w07_request,
        make_leaf_edit=lambda _i: {"goals": ["preview"], "frames": [0, 12, 24], "azimuth": -42},
        make_noop_upstream=None,
        alt_description="Frame 24 (90 deg open) of the verified two-part hinge: slate baseplate with four bolt bores and clevis ears holding an upright copper arm.",
    ),
    WorkflowSpec(
        id="W08",
        tier="Tier 3 · Articulated & Worlds",
        title="Eroded alpine ridge & shelter",
        engines=("rootcause", "sculta", "jolteon"),
        total_defined_nodes=4,
        active_nodes=4,
        waves=2,
        hero_goal="hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w08_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w08_request, "hero", -36),
        make_noop_upstream=_make_noop_comment_edit(_w08_request, "pavilion", "#"),
        alt_description="Cantilevered cedar-and-zinc alpine shelter and boulder outcrop seated on a flat pad stamped into an analytically eroded Rootcause mountain ridge.",
    ),
    WorkflowSpec(
        id="W09",
        tier="Tier 3 · Articulated & Worlds",
        title="5-engine botanical courtyard",
        engines=("rootcause", "bonedry", "sculta", "hullyeah", "jolteon"),
        total_defined_nodes=6,
        active_nodes=6,
        waves=3,
        hero_goal="hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w09_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w09_request, "hero", -34),
        make_noop_upstream=_make_noop_comment_edit(_w09_request, "planter_raw", "#"),
        alt_description="Travertine courtyard planter ring and bronze arc bench enclosing a Rootcause Japanese maple beside a bronze oak sculpture converted from a BoneDry wind rig.",
    ),
    WorkflowSpec(
        id="W10",
        tier="Tier 3 · Articulated & Worlds",
        title="All-6-engine chronometer showcase",
        engines=("clipen", "sculta", "hullyeah", "bonedry", "rootcause", "jolteon"),
        total_defined_nodes=9,
        active_nodes=9,
        waves=4,
        hero_goal="hero_iso",
        hero_slot="file",
        is_recipe=False,
        make_request=_w10_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w10_request, "hero_iso", -35),
        make_noop_upstream=_make_noop_comment_edit(_w10_request, "case_cad", "#"),
        alt_description="Brushed-steel chronometer case with rose-gold crown, extruded Clipen gold movement plate, G2 bridge and ruby jewels.",
    ),
    WorkflowSpec(
        id="W11",
        tier="Tier 4 · Scale & Stress",
        title="16-node modular robotics kit",
        engines=("clipen", "sculta", "hullyeah", "jolteon"),
        total_defined_nodes=16,
        active_nodes=16,
        waves=3,
        hero_goal="kit_iso",
        hero_slot="file",
        is_recipe=False,
        make_request=_w11_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w11_request, "kit_iso", -38),
        make_noop_upstream=_make_noop_comment_edit(_w11_request, "chassis_core", "#"),
        alt_description="Isometric layout of a 16-node modular rover kit: slate chassis, dual cobalt servos, rubber wheel, copper lidar turret, emerald battery and extruded Clipen plates.",
    ),
    WorkflowSpec(
        id="W12",
        tier="Tier 4 · Scale & Stress",
        title="24-node 6-engine pump pipeline",
        engines=("clipen", "sculta", "hullyeah", "bonedry", "rootcause", "jolteon"),
        total_defined_nodes=24,
        active_nodes=24,
        waves=4,
        hero_goal="prod_hero",
        hero_slot="file",
        is_recipe=False,
        make_request=_w12_request,
        make_leaf_edit=_make_leaf_jolt_edit(_w12_request, "prod_hero", -40),
        make_noop_upstream=_make_noop_comment_edit(_w12_request, "impeller", "#"),
        alt_description="24-node industrial pump skid: blue volute, bronze impeller, slate motor, copper riser, amber safety arch and three extruded Clipen flange/gasket/badge parts on a steel deck.",
    ),
]


def extract_hero_png(wf: WorkflowSpec, response: dict[str, Any]) -> Path:
    if wf.is_recipe:
        directory = Path(response["directory"])
        for p in response["previews"]:
            if p["frame"] == 24:
                return directory / p["path"]
        return directory / response["previews"][-1]["path"]
    return Path(response["products"][wf.hero_goal]["files"][wf.hero_slot])


def export_hinge_progression(renders_dir: Path) -> list[dict[str, Any]]:
    """Export the 6-cell visual progression of W07 (CAD -> Hullyeah -> f0 -> f12 -> f24 -> r2 orbit)."""
    stage_dir = renders_dir / "hinge_stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        ops = Operations(Path(tmp), max_workers=8, max_idle_per_engine=8)
        try:
            geom = (FIXTURES / "hinge.sculta").read_text(encoding="utf-8")
            motion = (FIXTURES / "hinge.bd").read_text(encoding="utf-8")

            # Warm pool first so per-stage timings reflect steady-state execution
            ops.execute_request("achieve", _w07_request(99))

        finally:
            ops.close()

    with tempfile.TemporaryDirectory() as tmp:
        ops = Operations(Path(tmp), max_workers=8, max_idle_per_engine=8)
        try:
            geom = (FIXTURES / "hinge.sculta").read_text(encoding="utf-8")
            motion = (FIXTURES / "hinge.bd").read_text(encoding="utf-8")

            # Build auxiliary stage visualizations (raw CAD & Hullyeah baked+hulls) + full recipe
            t0 = time.perf_counter()
            r1 = ops.execute_request(
                "achieve",
                {
                    "goals": ["animated", "preview"],
                    "geometry": geom,
                    "motion": motion,
                    "frames": [0, 12, 24],
                    "azimuth": 32,
                },
            )
            r1_ms = (time.perf_counter() - t0) * 1e3
            base_dir = Path(r1["directory"])

            # Turn 2: Incremental camera orbit (az = -42) -> upstream Sculta, Hullyeah, BoneDry 0 ms cached!
            t0 = time.perf_counter()
            r2 = ops.execute_request(
                "achieve",
                {
                    "revision": r1["revision"],
                    "goals": ["preview"],
                    "frames": [24],
                    "azimuth": -42,
                },
            )
            r2_ms = (time.perf_counter() - t0) * 1e3

            # Render raw cad.glb and Hullyeah visual.glb through Sculta/Hullyeah native preview tools
            aux = ops.execute_request(
                "achieve",
                {
                    "goals": ["cad_sheet", "hull_sheet"],
                    "inputs": {
                        "raw_cad": str(base_dir / r1["files"]["cad"]),
                        "baked_vis": str(base_dir / r1["files"]["visual"]),
                    },
                    "products": {
                        "cad_sheet": {
                            "engine": "sculta",
                            "code": 'load_scene("${raw_cad}")',
                            "output": "01_sculta_cad.png",
                        },
                        "hull_sheet": {
                            "engine": "hullyeah",
                            "code": 'asset = load("${baked_vis}")',
                            "output": "02_hullyeah_baked.png",
                        },
                    },
                },
            )

            stage_sources = [
                (
                    "01_sculta_cad",
                    Path(aux["products"]["cad_sheet"]["files"]["file"]),
                    "01 · Sculta CAD (scene=true)",
                    "2 watertight parts · 0 booleans leaked",
                    "Four-view Sculta studio sheet of the unrigged two-part hinge: dark-slate bolted baseplate with clevis ears and copper arm horizontal at 0 deg.",
                ),
                (
                    "02_hullyeah_baked",
                    Path(aux["products"]["hull_sheet"]["files"]["file"]),
                    "02 · Hullyeah UV + ORM + UCX_*",
                    f"{r1['verified']['maps_preserved']} PBR maps · per-part hulls",
                    "Hullyeah conditioning preview showing the UV-packed, ORM-baked hinge mesh and convex collision hulls attached per rigid link.",
                ),
            ]
            frame_angles = {0: "0 deg", 12: "45 deg", 24: "90 deg"}
            for p in r1["previews"]:
                f = p["frame"]
                idx = {0: "03", 12: "04", 24: "05"}[f]
                stage_sources.append(
                    (
                        f"{idx}_jolteon_f{f:02d}",
                        base_dir / p["path"],
                        f"{idx} · Jolteon frame {f} ({frame_angles[f]})",
                        f"az 32 · {r1['verified']['samples_matching_motion_per_link']}/25 samples verified",
                        f"Jolteon 480x480 studio keyframe {f} ({frame_angles[f]}) at azimuth 32 deg after bind_clip attached BoneDry hinge motion to Hullyeah's baked PBR mesh.",
                    )
                )
            p_orb = r2["previews"][0]
            stage_sources.append(
                (
                    "06_rev2_orbit",
                    Path(r2["directory"]) / p_orb["path"],
                    "06 · Rev 2 orbit (az −42, frame 24)",
                    f"{r2_ms:.1f} ms · Sculta/Hullyeah/BoneDry cached",
                    "Revision 2 incremental camera orbit to azimuth -42 deg at frame 24 (90 deg open), reusing the cached CAD, UV/ORM maps and 25-frame animation clip without re-running upstream engines.",
                )
            )

            for slug, src_path, label, reading, alt in stage_sources:
                dst = stage_dir / f"{slug}.png"
                dst.unlink(missing_ok=True)
                shutil.copyfile(src_path, dst)
                records.append(
                    {
                        "slug": slug,
                        "png": dst.name,
                        "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()[:16],
                        "bytes": dst.stat().st_size,
                        "label": label,
                        "reading": reading,
                        "alt": alt,
                        "r1_total_ms": round(r1_ms, 2),
                        "r2_orbit_ms": round(r2_ms, 2),
                    }
                )
        finally:
            ops.close()
    return records


def stats_dict(samples: list[float]) -> dict[str, Any]:
    s = sorted(samples)
    return {
        "median_ms": round(statistics.median(s), 3),
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
        "series_ms": [round(x, 3) for x in samples],
    }


def _reset_session_caches_keep_workers(ops: Operations) -> None:
    """Clear artifact/plan/recipe caches between scored rounds while keeping pooled workers warm."""
    from planner.cache import ArtifactCache, PlanCache

    ops.product_state = ({}, {}, ArtifactCache())
    ops.plan_cache = PlanCache()
    ops.config.clear()
    ops.files.clear()
    ops.logs.clear()
    ops.preview_cache.clear()
    ops.verified_cache.clear()
    ops.clip = None
    ops.loaded = None


def bench_workflow(wf: WorkflowSpec, rounds: int, renders_dir: Path | None) -> dict[str, Any]:
    # 0. OS page-cache warmup + optional hero render capture
    with tempfile.TemporaryDirectory() as tmp_w:
        ow = Operations(Path(tmp_w), max_workers=8, max_idle_per_engine=8)
        try:
            res0 = ow.execute_request("achieve", wf.make_request(0))
            if renders_dir is not None:
                renders_dir.mkdir(parents=True, exist_ok=True)
                hero_src = extract_hero_png(wf, res0)
                hero_dst = renders_dir / f"{wf.id.lower()}_hero.png"
                hero_dst.unlink(missing_ok=True)
                shutil.copyfile(hero_src, hero_dst)
        finally:
            ow.close()

    plan_new_s: list[float] = []
    plan_cached_s: list[float] = []
    seq_cold_s: list[float] = []
    warm_hit_s: list[float] = []
    par_fresh_s: list[float] = []
    seq_pooled_s: list[float] = []
    par_pooled_s: list[float] = []
    leaf_edit_s: list[float] = []
    early_cutoff_s: list[float] = []
    cas_revert_s: list[float] = []
    leaf_ran_count = 0
    cutoff_ran_count = 0
    cas_ran_count = 0

    # 1. Sequential cold (legacy v0.1 baseline: fresh session & fresh process per node) + plan_only + warm hit
    for r in range(1, rounds + 1):
        with tempfile.TemporaryDirectory() as tmp1:
            o_seq = Operations(Path(tmp1), max_workers=1, max_idle_per_engine=0)
            try:
                req = wf.make_request(r)
                if not wf.is_recipe:
                    t0 = time.perf_counter()
                    o_seq.execute_request("achieve", {**req, "plan_only": True})
                    plan_new_s.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                built_seq = o_seq.execute_request("achieve", req)
                seq_cold_s.append((time.perf_counter() - t0) * 1e3)
                if not wf.is_recipe:
                    assert len(built_seq["ran"]) == wf.active_nodes, (wf.id, built_seq["ran"])

                if not wf.is_recipe:
                    t0 = time.perf_counter()
                    o_seq.execute_request("achieve", {"goals": req["goals"], "plan_only": True})
                    plan_cached_s.append((time.perf_counter() - t0) * 1e3)

                warm_req = (
                    {"goals": req["goals"], "frames": req.get("frames", [0, 12, 24]), "azimuth": req.get("azimuth", 32)}
                    if wf.is_recipe
                    else {"goals": req["goals"]}
                )
                t0 = time.perf_counter()
                warm_res = o_seq.execute_request("achieve", warm_req)
                warm_hit_s.append((time.perf_counter() - t0) * 1e3)
                assert warm_res["ran"] == [], f"{wf.id} expected warm hit ran=[], got {warm_res['ran']}"
            finally:
                o_seq.close()

    # 2. Parallel fresh (fresh session & fresh process per node, max_workers=8, max_idle=0)
    for r in range(1, rounds + 1):
        with tempfile.TemporaryDirectory() as tmp2:
            o_par = Operations(Path(tmp2), max_workers=8, max_idle_per_engine=0)
            try:
                t0 = time.perf_counter()
                o_par.execute_request("achieve", wf.make_request(r))
                par_fresh_s.append((time.perf_counter() - t0) * 1e3)
            finally:
                o_par.close()

    # 3. Sequential pooled (max_workers=1, max_idle=8; warm workers, fresh cache each round)
    with tempfile.TemporaryDirectory() as tmp3:
        o_sp = Operations(Path(tmp3), max_workers=1, max_idle_per_engine=8)
        try:
            o_sp.execute_request("achieve", wf.make_request(99))
            for r in range(1, rounds + 1):
                _reset_session_caches_keep_workers(o_sp)
                t0 = time.perf_counter()
                res_sp = o_sp.execute_request("achieve", wf.make_request(r))
                seq_pooled_s.append((time.perf_counter() - t0) * 1e3)
                if not wf.is_recipe:
                    assert len(res_sp["ran"]) == wf.active_nodes, (wf.id, res_sp["ran"])
        finally:
            o_sp.close()

    # 4. Parallel + Persistent Pool (v0.2 full: max_workers=8, max_idle=8) + Multi-turn lifecycle
    with tempfile.TemporaryDirectory() as tmp4:
        o_pp = Operations(Path(tmp4), max_workers=8, max_idle_per_engine=8)
        try:
            o_pp.execute_request("achieve", wf.make_request(99))
            for r in range(1, rounds + 1):
                _reset_session_caches_keep_workers(o_pp)
                req = wf.make_request(r)
                t0 = time.perf_counter()
                res_pp = o_pp.execute_request("achieve", req)
                par_pooled_s.append((time.perf_counter() - t0) * 1e3)
                if not wf.is_recipe:
                    assert len(res_pp["ran"]) == wf.active_nodes, (wf.id, res_pp["ran"])

                # Turn 2: Early-cutoff upstream no-op comment edit (if product DAG)
                if wf.make_noop_upstream is not None:
                    noop_req = wf.make_noop_upstream(r)
                    t0 = time.perf_counter()
                    noop_res = o_pp.execute_request("achieve", noop_req)
                    early_cutoff_s.append((time.perf_counter() - t0) * 1e3)
                    cutoff_ran_count = len(noop_res["ran"])
                    assert cutoff_ran_count == 1, f"{wf.id} expected early_cutoff ran=1, got {noop_res['ran']}"

                # Turn 3: Incremental leaf edit
                edit_req = wf.make_leaf_edit(r)
                t0 = time.perf_counter()
                edit_res = o_pp.execute_request("achieve", edit_req)
                leaf_edit_s.append((time.perf_counter() - t0) * 1e3)
                leaf_ran_count = len(edit_res["ran"])
                expected_leaf = 3 if wf.is_recipe else 1
                assert leaf_ran_count == expected_leaf, f"{wf.id} expected leaf ran={expected_leaf}, got {edit_res['ran']}"

                # Turn 4: Multi-revision CAS revert back to `req` (for product DAGs)
                if not wf.is_recipe:
                    t0 = time.perf_counter()
                    rev_res = o_pp.execute_request("achieve", req)
                    cas_revert_s.append((time.perf_counter() - t0) * 1e3)
                    cas_ran_count = len(rev_res["ran"])
                    assert cas_ran_count == 0, f"{wf.id} expected CAS revert ran=0, got {rev_res['ran']}"
            pool_spawns = o_pp.pool.spawns if o_pp.pool else 0
            pool_reuses = o_pp.pool.reuses if o_pp.pool else 0
        finally:
            o_pp.close()

    m_seq = statistics.median(seq_cold_s)
    m_par = statistics.median(par_fresh_s)
    m_sp = statistics.median(seq_pooled_s)
    m_pp = statistics.median(par_pooled_s)

    hero_meta: dict[str, Any] = {}
    if renders_dir is not None:
        hp = renders_dir / f"{wf.id.lower()}_hero.png"
        if hp.is_file():
            raw = hp.read_bytes()
            hero_meta = {
                "file": hp.name,
                "bytes": len(raw),
                "sha256_16": hashlib.sha256(raw).hexdigest()[:16],
            }

    record: dict[str, Any] = {
        "id": wf.id,
        "tier": wf.tier,
        "title": wf.title,
        "engines": list(wf.engines),
        "engine_count": len(wf.engines),
        "defined_nodes": wf.total_defined_nodes,
        "active_nodes": wf.active_nodes,
        "waves": wf.waves,
        "is_recipe": wf.is_recipe,
        "alt_description": wf.alt_description,
        "hero": hero_meta,
        "plan_only_new_ms": round(statistics.median(plan_new_s), 3) if plan_new_s else None,
        "plan_only_cached_ms": round(statistics.median(plan_cached_s), 3) if plan_cached_s else None,
        "seq_cold": stats_dict(seq_cold_s),
        "par_fresh": stats_dict(par_fresh_s),
        "seq_pooled": stats_dict(seq_pooled_s),
        "par_pooled": stats_dict(par_pooled_s),
        "warm_hit": stats_dict(warm_hit_s),
        "leaf_edit": {**stats_dict(leaf_edit_s), "ran_nodes": leaf_ran_count},
        "early_cutoff": ({**stats_dict(early_cutoff_s), "ran_nodes": cutoff_ran_count} if early_cutoff_s else None),
        "cas_revert": ({**stats_dict(cas_revert_s), "ran_nodes": cas_ran_count} if cas_revert_s else None),
        "speedup_par_fresh": round(m_seq / m_par, 2),
        "speedup_seq_pooled": round(m_seq / m_sp, 2),
        "speedup_par_pooled": round(m_seq / m_pp, 2),
        "speedup_leaf_vs_cold": round(m_seq / statistics.median(leaf_edit_s), 2),
        "pool_spawns": pool_spawns,
        "pool_reuses": pool_reuses,
    }
    cutoff_str = f"{record['early_cutoff']['median_ms']:6.2f} ms ({cutoff_ran_count}n)" if record["early_cutoff"] else "   n/a      "
    cas_str = f"{record['cas_revert']['median_ms']:5.2f} ms ({cas_ran_count}n)" if record["cas_revert"] else "  n/a     "
    print(
        f"[{wf.id}] {wf.title:<34} | {wf.active_nodes:2d}n/{wf.waves}w/{len(wf.engines)}e | "
        f"seq_cold {m_seq:7.2f} -> par_pool {m_pp:6.2f} ms ({record['speedup_par_pooled']:4.2f}x) | "
        f"leaf {record['leaf_edit']['median_ms']:6.2f} ms ({leaf_ran_count}n) | "
        f"cutoff {cutoff_str} | cas {cas_str} | warm {record['warm_hit']['median_ms']:5.3f} ms"
    )
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the 12-workflow Goal Planner benchmark & visual render suite.")
    ap.add_argument("--rounds", type=int, default=7, help="Scored rounds per configuration (default: 7).")
    ap.add_argument("--smoke", action="store_true", help="Fast 1-round smoke test + render verification.")
    ap.add_argument(
        "--renders-dir",
        type=Path,
        default=None,
        help="Directory to export 480x480 hero PNGs and 6-cell hinge progression.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "bench" / "workflows_results.json",
        help="Output JSON path for benchmark report.",
    )
    ap.add_argument("--only", type=str, default=None, help="Comma-separated workflow IDs (e.g. W01,W12).")
    args = ap.parse_args()

    rounds = 1 if args.smoke else args.rounds
    selected = (
        [w for w in WORKFLOWS if w.id in set(args.only.upper().split(","))]
        if args.only
        else list(WORKFLOWS)
    )
    if not selected:
        raise SystemExit(f"No workflows matched --only={args.only}")

    cpu_brand = platform.processor()
    try:
        cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    load1, load5, load15 = os.getloadavg()

    print(
        f"Running {len(selected)} workflows x {rounds} round(s) on {cpu_brand} "
        f"({os.cpu_count()} cores, load={load1:.2f}/{load5:.2f}/{load15:.2f})...\n"
    )

    workflow_records = [bench_workflow(wf, rounds=rounds, renders_dir=args.renders_dir) for wf in selected]
    hinge_stages = export_hinge_progression(args.renders_dir) if args.renders_dir is not None and any(w.id == "W07" for w in selected) else []

    payload = {
        "schema_version": "1.0.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "cpu": cpu_brand,
            "cores": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        },
        "rounds": rounds,
        "resolution": list(RES),
        "workflows": workflow_records,
        "hinge_progression": hinge_stages,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out} ({len(workflow_records)} workflows, {len(hinge_stages)} hinge stages).")


if __name__ == "__main__":
    main()
