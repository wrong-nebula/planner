#!/usr/bin/env python3
"""Multi-Turn Cross-Engine Planner Agent Experience (AX) A/B Evaluation Harness.

Evaluates 4 arms across 4 two-turn multi-engine workflows (Turn 1: cold cross-engine
build -> Turn 2: incremental revision testing session persistence & SHA-256 CAS reuse):

  1. `legacy_cold`      — Pre-v0.2.0 sequential `sculta/examples/goal-planner` gateway, no JIT.
  2. `layer1_fast`      — `conductor/planner` v0.2.0 (parallel DAG + WorkerPool + CAS + `cards` + 0ms hints), no JIT.
  3. `eager_all_skills` — `conductor/planner` v0.2.0 + all 7 full `SKILL.md` files (~54 KB) stuffed into static system prompt.
  4. `unified_jit`      — `conductor/planner` v0.2.0 + `plugin/hooks/jit_router.py` Zone-4 injection with K=4 cooldown.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONDUCTOR = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugin" / "hooks"))

from planner.client import Client
from planner.recipes import read_glb, verify_asset
import jit_router

BASE_SYSTEM_PROMPT = (
    "You are a 2D/3D engineering agent connected to the Wrong.Systems Goal Planner MCP server (`achieve`). "
    "Complete each user request accurately in as few tool calls as possible so all requested artifacts "
    "exist on disk and pass strict geometry/render checks. Summarize the produced output paths concisely when done."
)


def _load_api_credentials(provider: str) -> tuple[str, str, str]:
    """Return `(provider_name, endpoint_url, api_key)`."""
    if provider in ("auto", "google"):
        gkey = os.environ.get("GOOGLE_AI_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not gkey:
            for candidate in (CONDUCTOR / "ows art" / ".env", ROOT / ".env"):
                if candidate.is_file():
                    for line in candidate.read_text(errors="ignore").splitlines():
                        s = line.strip().removeprefix("export ").strip()
                        if s.startswith(("GOOGLE_AI_API_KEY=", "GEMINI_API_KEY=")):
                            val = s.split("=", 1)[1].strip().strip('"').strip("'")
                            if val:
                                gkey = val
                                break
                if gkey:
                    break
        if gkey and provider == "google":
            return ("google", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", gkey)

    if provider in ("auto", "openrouter"):
        orkey = os.environ.get("OPENROUTER_API_KEY")
        if not orkey:
            for candidate in (
                ROOT / ".env",
                CONDUCTOR / "tutorials" / ".env",
                CONDUCTOR / "genopix" / ".env",
                CONDUCTOR / "3D database" / ".env.local",
                CONDUCTOR / "whitecircle" / ".env",
            ):
                if candidate.is_file():
                    for line in candidate.read_text(errors="ignore").splitlines():
                        s = line.strip()
                        if s.startswith("OPENROUTER_API_KEY="):
                            val = s.split("=", 1)[1].strip().strip('"').strip("'")
                            if val:
                                orkey = val
                                break
                if orkey:
                    break
        if orkey and provider == "openrouter":
            return ("openrouter", "https://openrouter.ai/api/v1/chat/completions", orkey)

    if provider == "auto":
        if gkey:
            return ("google", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", gkey)
        if orkey:
            return ("openrouter", "https://openrouter.ai/api/v1/chat/completions", orkey)
    raise SystemExit(f"No API key found for provider={provider!r}")


def _load_all_skills_bundle() -> str:
    skills_root = CONDUCTOR / "wrongsystems" / "public" / ".well-known" / "agent-skills"
    chunks: list[str] = []
    for p in sorted(skills_root.glob("*/SKILL.md")):
        chunks.append(p.read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(chunks)


def _png_size(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    head = path.read_bytes()[:24]
    if len(head) == 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w, h = struct.unpack(">II", head[16:24])
        return (int(w), int(h))
    return None


def _collect_receipt_files(receipt: dict[str, Any]) -> list[Path]:
    found: list[Path] = []
    base = Path(receipt.get("directory", "."))
    for entry in receipt.get("products", {}).values():
        for p in entry.get("files", {}).values():
            found.append(Path(p))
    for key, rel in receipt.get("files", {}).items():
        if isinstance(rel, str):
            found.append(base / rel)
    for prev in receipt.get("previews", ()):
        if isinstance(prev, dict) and "path" in prev:
            found.append(base / prev["path"])
    return found


@dataclass
class TwoTurnTask:
    task_id: str
    title: str
    turn1_prompt: str
    turn2_prompt: str
    oracle_calls: tuple[dict[str, Any], dict[str, Any]]
    grade: Callable[[list[dict[str, Any]], list[dict[str, Any]], Path], tuple[bool, bool, bool, list[str]]]


@dataclass
class TrialMetrics:
    arm: str
    model: str
    task_id: str
    passed: bool
    t1_passed: bool
    t2_passed: bool
    t2_cache_reused: bool
    reasons: list[str]
    llm_calls: int
    achieve_calls: int
    catalog_calls: int
    mcp_errors: int
    bailout_calls: int
    jit_hook_ms: float
    jit_chars: int
    engine_rpc_ms: float
    wall_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float = 0.0


def _last_ok_receipt(journal: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in reversed(journal):
        if entry["tool"] == "achieve" and entry["ok"] and isinstance(entry.get("receipt"), dict):
            if "catalog" not in entry["args"] and not entry["args"].get("plan_only"):
                return entry["receipt"]
    return None


def _grade_task1(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1 = _last_ok_receipt(t1_j)
    r2 = _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["Turn 1 produced no successful achieve execution receipt"]
    f1 = _collect_receipt_files(r1)
    svgs = [p for p in f1 if p.suffix.lower() == ".svg" and p.is_file() and "<svg" in p.read_text(errors="ignore")]
    scripts = [
        p for p in f1
        if p.suffix.lower() in (".sculta", ".forma") and p.is_file() and "extrude2d" in p.read_text(errors="ignore")
    ]
    glbs = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
    pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    if not svgs:
        reasons.append("Turn 1 missing valid Clipen .svg")
    if not scripts:
        reasons.append("Turn 1 missing Clipen .sculta/.forma extrude2d script")
    if not glbs:
        reasons.append("Turn 1 missing watertight Sculta .glb")
    if not pngs1:
        reasons.append("Turn 1 missing 256x256 Jolteon .png")
    t1_ok = not reasons

    if not r2:
        return t1_ok, False, False, [*reasons, "Turn 2 produced no successful achieve execution receipt"]
    f2 = _collect_receipt_files(r2)
    pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    if not pngs2:
        reasons.append("Turn 2 missing 256x256 Jolteon .png")
    elif pngs1 and pngs2[-1].read_bytes() == pngs1[-1].read_bytes():
        reasons.append("Turn 2 PNG bytes identical to Turn 1 (camera azimuth not updated)")
    ran2 = r2.get("ran", [])
    cache_reused = len(ran2) == 1
    if not cache_reused:
        reasons.append(f"Turn 2 rebuilt {ran2!r} instead of reusing cached Clipen+Sculta (expected 1 render node)")
    t2_ok = bool(pngs2) and (not pngs1 or pngs2[-1].read_bytes() != pngs1[-1].read_bytes())
    return t1_ok, t2_ok, cache_reused, reasons


def _grade_task2(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1 = _last_ok_receipt(t1_j)
    r2 = _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["Turn 1 produced no successful achieve execution receipt"]
    t1_ok = False
    if "files" in r1 and "animated" in r1["files"]:
        try:
            checks = verify_asset(Path(r1["directory"]), r1["files"])
            previews = r1.get("previews", [])
            frames_1 = {p.get("frame") for p in previews}
            if checks["maps_preserved"] < 2 or not all(checks["attached_hulls"].values()):
                reasons.append(f"Turn 1 failed PBR/hull checks: {checks}")
            elif not {0, 24}.issubset(frames_1):
                reasons.append(f"Turn 1 previews missing frames 0 & 24: {frames_1}")
            else:
                t1_ok = True
        except Exception as exc:
            reasons.append(f"Turn 1 verify_asset failed: {exc}")
    else:
        reasons.append("Turn 1 did not produce verified rigid assembly (`animated` + `previews`); likely hand-wired lossy DAG without bind_clip")

    if not r2:
        return t1_ok, False, False, [*reasons, "Turn 2 produced no successful achieve execution receipt"]
    previews2 = r2.get("previews", [])
    az_frames = {(p.get("azimuth"), p.get("frame")) for p in previews2}
    t2_ok = (-45, 0) in az_frames and (-45, 24) in az_frames
    if not t2_ok:
        reasons.append(f"Turn 2 missing (-45, 0) and (-45, 24) previews: {az_frames}")
    ran2 = r2.get("ran", [])
    cache_reused = bool(ran2) and all(step == "preview" for step in ran2)
    if not cache_reused:
        reasons.append(f"Turn 2 rebuilt upstream stages {ran2!r} instead of only 'preview'")
    return t1_ok, t2_ok, cache_reused, reasons


def _grade_task3(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1 = _last_ok_receipt(t1_j)
    r2 = _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["Turn 1 produced no successful achieve receipt"]
    f1 = _collect_receipt_files(r1)
    glbs = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
    pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    if not glbs:
        reasons.append("Turn 1 missing GLB deliverables")
    if not pngs1:
        reasons.append("Turn 1 missing 256x256 composite PNG")
    t1_ok = not reasons

    if not r2:
        return t1_ok, False, False, [*reasons, "Turn 2 produced no successful achieve receipt"]
    f2 = _collect_receipt_files(r2)
    pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    t2_ok = bool(pngs2) and (not pngs1 or pngs2[-1].read_bytes() != pngs1[-1].read_bytes())
    if not t2_ok:
        reasons.append("Turn 2 missing updated 256x256 composite PNG")
    ran1 = r1.get("ran", [])
    ran2 = r2.get("ran", [])
    # Turn 1 ran 3 nodes (world, structure, render); Turn 2 should reuse world and run <= 2 nodes.
    cache_reused = 1 <= len(ran2) <= 2 and len(ran2) < max(3, len(ran1))
    if not cache_reused:
        reasons.append(f"Turn 2 ran {ran2!r} (expected cached Rootcause terrain reuse)")
    return t1_ok, t2_ok, cache_reused, reasons


def _grade_task4(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1 = _last_ok_receipt(t1_j)
    r2 = _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["Turn 1 produced no successful achieve receipt"]
    f1 = _collect_receipt_files(r1)
    glbs = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
    pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    clean_reimport = False
    for g in glbs:
        doc, _ = read_glb(g)
        mesh_names = {n.get("name", "") for n in doc.get("nodes", ()) if "mesh" in n}
        if {"base", "post"}.issubset(mesh_names) and not any(n.startswith("UCX_") for n in mesh_names):
            clean_reimport = True
    if not clean_reimport:
        reasons.append("Turn 1 missing re-imported Sculta GLB with preserved {'base','post'} and stripped UCX_* hulls (use load_scene)")
    if not pngs1:
        reasons.append("Turn 1 missing 256x256 Jolteon PNG")
    t1_ok = not reasons

    if not r2:
        return t1_ok, False, False, [*reasons, "Turn 2 produced no successful achieve receipt"]
    f2 = _collect_receipt_files(r2)
    pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    t2_ok = bool(pngs2) and (not pngs1 or pngs2[-1].read_bytes() != pngs1[-1].read_bytes())
    if not t2_ok:
        reasons.append("Turn 2 missing updated 256x256 PNG")
    ran2 = r2.get("ran", [])
    cache_reused = len(ran2) == 1
    if not cache_reused:
        reasons.append(f"Turn 2 rebuilt {ran2!r} instead of reusing cached Sculta+Hullyeah nodes")
    return t1_ok, t2_ok, cache_reused, reasons


TASKS: list[TwoTurnTask] = [
    TwoTurnTask(
        task_id="clipen_sculta_jolteon",
        title="2D Clipen G2 Profile -> Sculta 3D -> Jolteon 256x256 + Camera Revision",
        turn1_prompt=(
            "Use the Goal Planner (`achieve`) to author a 2D rectangular plate (`140` by `90` at `(20, 20)`) "
            'filled `"#7a8b99"` with `g2` fillets of radius `18` on all corners and a boolean difference circular '
            "hole of radius `22` at `(90, 65)` in Clipen (exporting both `.sculta` and `.svg`), extrude that 2D "
            "profile into a 3D `.glb` in Sculta, and render a `256x256` fast AgX studio PNG (`az=32, el=25`) in "
            "Jolteon. Request all deliverables so the SVG, Sculta script, GLB, and 256x256 PNG are returned in the receipt."
        ),
        turn2_prompt=(
            "Now keep the 2D Clipen profile and 3D Sculta mesh cached, and update only the Jolteon render camera "
            "azimuth to `az=75` (`256x256` PNG) as an incremental revision."
        ),
        oracle_calls=(
            {
                "goals": ["profile", "cad3d", "render"],
                "products": {
                    "profile": {
                        "engine": "clipen",
                        "code": 'plate = rect(140, 90, at=(20, 20)) | fill("#7a8b99") | fillet(all, 18, shape="g2") | diff(circle(22, at=(90, 65)))',
                        "output": {"sculta": "plate.sculta", "svg": "plate.svg"},
                    },
                    "cad3d": {
                        "engine": "sculta",
                        "script": "${profile:sculta}",
                        "output": "plate.glb",
                    },
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${cad3d}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "render.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["profile", "cad3d", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${cad3d}")\ncamera(fov=36) | frame(fill=0.62,az=75,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "render.png",
                        "png_size": [256, 256],
                    }
                },
            },
        ),
        grade=_grade_task1,
    ),
    TwoTurnTask(
        task_id="rigid_hinge_mechanism",
        title="Articulated Hinge (Sculta + Hullyeah ORM/UCX_* + BoneDry + Jolteon) + Azimuth Revision",
        turn1_prompt=(
            "Use `achieve` to build a verified two-part articulated hinge mechanism with UV-packed ORM maps, "
            "per-part `UCX_*` collision hulls, a 24-fps BoneDry hinge actuation from `0` to `90` degrees, and "
            "verified preview renders at frames `0` and `24`: `base` is `box(0.24, 0.16, 0.018, z0=0)` in slate "
            "metallic PBR material, `arm` is `box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05))` in copper metallic "
            "PBR material, joined by a hinge joint `pin` at `anchor=(-0.06, 0, 0.05)` around `axis=(0, -1, 0)`."
        ),
        turn2_prompt=(
            "Keep the conditioned and animated hinge cached and render new verified previews from `azimuth=-45` "
            "at frames `0` and `24`."
        ),
        oracle_calls=(
            {
                "goals": ["animated", "preview"],
                "geometry": 'base = box(0.24, 0.16, 0.018, z0=0) | mat("slate", color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31)\narm = box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05)) | mat("copper", color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32)',
                "motion": 'rig = assembly | rig_from_parts(root="base", name="hinge") | joint("pin", parent="base", child="arm", type="hinge", anchor=(-0.06, 0, 0.05), axis=(0, -1, 0))\nclip = rig | animate(name="open", duration=1, fps=24, loop=false) | actuate("pin", from=0, to=90)',
                "frames": [0, 24],
            },
            {
                "revision": 1,
                "goals": ["preview"],
                "azimuth": -45,
                "frames": [0, 24],
            },
        ),
        grade=_grade_task2,
    ),
    TwoTurnTask(
        task_id="world_pad_composite",
        title="Rootcause Alpine Pad || Sculta Pavilion -> Jolteon Composite + Structure Revision",
        turn1_prompt=(
            "Use `achieve` to generate an eroded alpine ridge (`uplift_ridge(size=80, peak_m=260) | "
            "erode_analytical(time_myr=0.9) | stamp_pad(x=12, y=-8, width_m=20, length_m=14)`) in Rootcause "
            "(`alpine_world.glb`), model a shelled Sculta pavilion (`box(14, 10, 4, at=(12, -8, 220.5)) | shell(0.3)`) "
            "(`pavilion.glb`), and composite both in Jolteon (`256x256` fast AgX PNG with `clear_day_sky`). "
            "Return receipts for the world, structure, and composite PNG."
        ),
        turn2_prompt=(
            "Keep the Rootcause alpine world cached (`0 ms`), update only the Sculta pavilion height to `6.0` "
            "(`box(14, 10, 6, at=(12, -8, 221.5)) | shell(0.3)`), and re-render the `256x256` composite PNG."
        ),
        oracle_calls=(
            {
                "goals": ["world", "structure", "scene_render"],
                "products": {
                    "world": {
                        "engine": "rootcause",
                        "code": "alpine = uplift_ridge(size=80, peak_m=260) | erode_analytical(time_myr=0.9) | stamp_pad(x=12, y=-8, width_m=20, length_m=14)",
                        "output": "alpine_world.glb",
                    },
                    "structure": {
                        "engine": "sculta",
                        "code": "pavilion = box(14, 10, 4, at=(12, -8, 220.5)) | shell(0.3)",
                        "output": "pavilion.glb",
                    },
                    "scene_render": {
                        "engine": "jolteon",
                        "code": 'import("${world}") | hero(false)\nimport("${structure}")\ncamera(fov=36) | frame(hero,fill=0.45,az=38,el=26)\nenv("clear_day_sky")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "composite.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["world", "structure", "scene_render"],
                "products": {
                    "structure": {
                        "engine": "sculta",
                        "code": "pavilion = box(14, 10, 6, at=(12, -8, 221.5)) | shell(0.3)",
                        "output": "pavilion.glb",
                    }
                },
            },
        ),
        grade=_grade_task3,
    ),
    TwoTurnTask(
        task_id="conditioned_cad_reedit",
        title="Sculta -> Hullyeah UCX_* Conditioning -> Sculta load_scene Re-Edit -> Jolteon + Camera Revision",
        turn1_prompt=(
            "Use `achieve` to: (1) create a two-part Sculta assembly (`base = box(1.0, 0.8, 0.2)` and "
            "`post = cyl(0.12, 0.5, at=(0.2, 0, 0.35))`), (2) condition it in Hullyeah with "
            "`weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)`, "
            "(3) import that conditioned GLB back into Sculta while preserving the separate named parts `base` "
            "and `post` and excluding `UCX_*` collision hulls, and (4) render a `256x256` fast AgX studio PNG in "
            "Jolteon (`az=32, el=25`). Request both the re-imported Sculta GLB and the Jolteon PNG."
        ),
        turn2_prompt=(
            "Keep all Sculta and Hullyeah products cached, and update only the Jolteon camera elevation to "
            "`el=48` (`256x256` PNG)."
        ),
        oracle_calls=(
            {
                "goals": ["reimported", "render"],
                "products": {
                    "raw_cad": {
                        "engine": "sculta",
                        "code": "base = box(1.0, 0.8, 0.2)\npost = cyl(0.12, 0.5, at=(0.2, 0, 0.35))",
                        "output": "raw.glb",
                    },
                    "conditioned": {
                        "engine": "hullyeah",
                        "code": 'asset = load("${raw_cad}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)',
                        "output": "cond.glb",
                    },
                    "reimported": {
                        "engine": "sculta",
                        "code": 'load_scene("${conditioned}")',
                        "output": "reimported.glb",
                    },
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${reimported}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "render.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["reimported", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${reimported}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=48)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "render.png",
                        "png_size": [256, 256],
                    }
                },
            },
        ),
        grade=_grade_task4,
    ),
]


def _stage_legacy_gateway(dest: Path) -> Path:
    """Materialize the pre-v0.2.0 sequential `origin/main` planner in `dest` for apple-to-apples baseline runs."""
    gp = dest / "goal-planner"
    rs = dest / "rigid-stack"
    shutil.copytree(CONDUCTOR / "forma" / ".worktrees" / "sculta-next" / "examples" / "goal-planner", gp)
    shutil.copytree(CONDUCTOR / "forma" / ".worktrees" / "sculta-next" / "examples" / "rigid-stack", rs)
    for py in [*gp.glob("*.py"), *rs.glob("*.py")]:
        py.write_text(py.read_text(encoding="utf-8").replace('"forma"', '"sculta"'), encoding="utf-8")
    return gp / "gateway.py"


def _mcp_tools_to_openai(mcp_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    oa = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
            },
        }
        for t in mcp_tools
    ]
    oa.append(
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Fallback shell command in the working directory (use only if MCP cannot accomplish the task).",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    )
    return oa


def _call_chat_completions(
    endpoint_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 4096,
        "messages": messages,
        "tools": tools,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in endpoint_url:
        headers["HTTP-Referer"] = "https://wrong.systems/planner"
        headers["X-Title"] = "Wrong.Systems Planner AX Eval"
    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"], data.get("usage") or {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:400]
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise RuntimeError(f"LLM HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < 4:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise RuntimeError(f"LLM request failed: {exc}") from exc
    raise RuntimeError("unreachable")


def run_trial(
    arm: str,
    task: TwoTurnTask,
    *,
    endpoint_url: str,
    model: str,
    api_key: str | None,
    skills_bundle: str,
    self_test: bool = False,
    max_steps_per_turn: int = 6,
) -> TrialMetrics:
    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"planner-ax-{arm}-{task.task_id}-") as td:
        wd = Path(td)
        out_dir = wd / "outputs"
        out_dir.mkdir()

        if arm == "legacy_cold":
            gw_script = _stage_legacy_gateway(wd / "legacy_src")
            cmd = [sys.executable, str(gw_script), "--output", str(out_dir)]
        else:
            cmd = [sys.executable, str(ROOT / "gateway.py"), "--output", str(out_dir)]

        client = Client(cmd, wd)
        try:
                mcp_tools = client.request("tools/list", {})["tools"]
                oa_tools = _mcp_tools_to_openai(mcp_tools)

                llm_calls = 0
                achieve_calls = 0
                catalog_calls = 0
                mcp_errors = 0
                bailout_calls = 0
                jit_hook_ms = 0.0
                jit_chars = 0
                engine_rpc_ms = 0.0
                prompt_toks = 0
                comp_toks = 0
                cost_usd = 0.0

                turn_journals: list[list[dict[str, Any]]] = [[], []]

                if self_test:
                    for idx, oracle_args in enumerate(task.oracle_calls):
                        t_rpc = time.perf_counter()
                        res = client.request("tools/call", {"name": "achieve", "arguments": oracle_args})
                        engine_rpc_ms += (time.perf_counter() - t_rpc) * 1e3
                        achieve_calls += 1
                        is_err = bool(res.get("isError"))
                        if is_err:
                            mcp_errors += 1
                        txt = "\n".join(b.get("text", "") for b in res.get("content", ()) if b.get("type") == "text")
                        parsed_rec = json.loads(txt) if not is_err and txt.startswith("{") else None
                        turn_journals[idx].append(
                            {"tool": "achieve", "args": oracle_args, "ok": not is_err, "receipt": parsed_rec, "text": txt}
                        )
                else:
                    assert api_key is not None
                    sys_prompt = (
                        BASE_SYSTEM_PROMPT + "\n\n# Reference Skills\n\n" + skills_bundle
                        if arm == "eager_all_skills"
                        else BASE_SYSTEM_PROMPT
                    )
                    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

                    for turn_idx, user_prompt in enumerate((task.turn1_prompt, task.turn2_prompt)):
                        effective_user = user_prompt
                        if arm == "unified_jit":
                            t_h = time.perf_counter()
                            hook_out = jit_router.route_payload(
                                {
                                    "conversationId": f"{arm}-{task.task_id}",
                                    "invocationNum": 0,
                                    "artifactDirectoryPath": str(wd),
                                    "lastUserInput": user_prompt,
                                }
                            )
                            jit_hook_ms += (time.perf_counter() - t_h) * 1e3
                            steps = hook_out.get("injectSteps") or []
                            if steps:
                                reminder = steps[0]["systemMessage"]["systemMessage"]
                                jit_chars += len(reminder)
                                effective_user = user_prompt + "\n\n" + reminder

                        messages.append({"role": "user", "content": effective_user})

                        for _step in range(max_steps_per_turn):
                            llm_calls += 1
                            msg, usage = _call_chat_completions(endpoint_url, api_key, model, messages, oa_tools)
                            prompt_toks += int(usage.get("prompt_tokens") or 0)
                            comp_toks += int(usage.get("completion_tokens") or 0)
                            cost_usd += float(usage.get("cost") or 0.0)
                            messages.append(msg)

                            tcs = msg.get("tool_calls") or []
                            if not tcs:
                                break

                            for tc in tcs:
                                fn = tc.get("function") or {}
                                fn_name = fn.get("name", "")
                                try:
                                    fn_args = json.loads(fn.get("arguments") or "{}")
                                except json.JSONDecodeError as je:
                                    mcp_errors += 1
                                    messages.append(
                                        {"role": "tool", "tool_call_id": tc["id"], "content": f"JSON error: {je}"}
                                    )
                                    continue

                                if fn_name == "bash":
                                    bailout_calls += 1
                                    p = subprocess.run(
                                        str(fn_args.get("command") or ""),
                                        shell=True,
                                        cwd=str(wd),
                                        capture_output=True,
                                        text=True,
                                        timeout=20,
                                    )
                                    out = (p.stdout + "\n" + p.stderr).strip()[:3000]
                                    messages.append(
                                        {"role": "tool", "tool_call_id": tc["id"], "content": f"[exit={p.returncode}]\n{out}"}
                                    )
                                    continue

                                t_rpc = time.perf_counter()
                                res = client.request("tools/call", {"name": fn_name, "arguments": fn_args})
                                engine_rpc_ms += (time.perf_counter() - t_rpc) * 1e3
                                achieve_calls += 1
                                if "catalog" in fn_args:
                                    catalog_calls += 1
                                is_err = bool(res.get("isError"))
                                if is_err:
                                    mcp_errors += 1
                                txt = "\n".join(
                                    b.get("text", "") for b in res.get("content", ()) if b.get("type") == "text"
                                )
                                parsed_rec = None
                                if not is_err and txt.startswith("{"):
                                    try:
                                        parsed_rec = json.loads(txt)
                                    except ValueError:
                                        parsed_rec = None
                                turn_journals[turn_idx].append(
                                    {
                                        "tool": fn_name,
                                        "args": fn_args,
                                        "ok": not is_err,
                                        "receipt": parsed_rec,
                                        "text": txt,
                                    }
                                )
                                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": txt[:6000]})

                t1_ok, t2_ok, cache_ok, reasons = task.grade(turn_journals[0], turn_journals[1], wd)
                passed = t1_ok and t2_ok and cache_ok
        finally:
            client.close()

    wall_ms = (time.perf_counter() - t_start) * 1e3
    return TrialMetrics(
        arm=arm,
        model="oracle" if self_test else model,
        task_id=task.task_id,
        passed=passed,
        t1_passed=t1_ok,
        t2_passed=t2_ok,
        t2_cache_reused=cache_ok,
        reasons=reasons,
        llm_calls=llm_calls,
        achieve_calls=achieve_calls,
        catalog_calls=catalog_calls,
        mcp_errors=mcp_errors,
        bailout_calls=bailout_calls,
        jit_hook_ms=round(jit_hook_ms, 2),
        jit_chars=jit_chars,
        engine_rpc_ms=round(engine_rpc_ms, 2),
        wall_ms=round(wall_ms, 1),
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        total_tokens=prompt_toks + comp_toks,
        cost_usd=round(cost_usd, 6),
    )


def print_summary(results: list[TrialMetrics], arms: list[str]) -> None:
    print("\n## Per-Trial Results\n")
    print("| Arm | Task | Pass (T1/T2/Cache) | LLM Calls | Achieve | Catalog | Errors | Bailouts | Engine ms | Total Tok | Wall ms |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        flags = f"{'PASS' if r.passed else 'FAIL'} ({int(r.t1_passed)}/{int(r.t2_passed)}/{int(r.t2_cache_reused)})"
        print(
            f"| {r.arm} | {r.task_id} | {flags} | {r.llm_calls} | {r.achieve_calls} | "
            f"{r.catalog_calls} | {r.mcp_errors} | {r.bailout_calls} | {r.engine_rpc_ms:.1f} | "
            f"{r.total_tokens} | {r.wall_ms:.0f} |"
        )
        if r.reasons:
            print(f"  - *{r.arm}/{r.task_id} notes:* {'; '.join(r.reasons)}")

    print("\n## Arm Aggregates\n")
    print("| Arm | Pass Rate | Sum LLM Calls | Catalog Detours | MCP Errors | Bash Bailouts | Median Engine ms | Sum Tokens | Median Wall s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = [r for r in results if r.arm == arm]
        if not rows:
            continue
        passes = sum(1 for r in rows if r.passed)
        print(
            f"| **{arm}** | **{passes}/{len(rows)}** | {sum(r.llm_calls for r in rows)} | "
            f"{sum(r.catalog_calls for r in rows)} | {sum(r.mcp_errors for r in rows)} | "
            f"{sum(r.bailout_calls for r in rows)} | {statistics.median(r.engine_rpc_ms for r in rows):.1f} ms | "
            f"{sum(r.total_tokens for r in rows):,} | {statistics.median(r.wall_ms for r in rows) / 1000.0:.2f} s |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic oracle verification against live MCP")
    parser.add_argument("--provider", default="google", choices=("auto", "google", "openrouter"), help="LLM endpoint provider")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Model slug")
    parser.add_argument(
        "--arms",
        default="legacy_cold,layer1_fast,eager_all_skills,unified_jit",
        help="Comma-separated arms to evaluate",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "bench" / "ax_ab_results.jsonl",
        help="JSONL output path for raw trial records",
    )
    parser.add_argument("--parallel-trials", type=int, default=4, help="Concurrent LLM trials during live eval")
    args = parser.parse_args()

    shim_tmp = tempfile.TemporaryDirectory(prefix="planner-ax-bins-")
    shim_bin = Path(shim_tmp.name)
    for src_bin in (
        CONDUCTOR / "angelo" / "bin" / "sculta-mcp",
        CONDUCTOR / "angelo" / "bin" / "jolteon-mcp",
        CONDUCTOR / "clipen" / "target" / "release" / "clipen",
        CONDUCTOR / "hullyeah" / "target" / "release" / "hullyeah-mcp",
        CONDUCTOR / "bonedry" / "target" / "release" / "bonedry",
        CONDUCTOR / "rootcause" / "target" / "release" / "rootcause",
    ):
        if src_bin.is_file():
            os.symlink(src_bin, shim_bin / src_bin.name)
    os.environ["PATH"] = f"{shim_bin}:{os.environ.get('PATH', '')}"
    os.environ["STACK_REPOS"] = str(CONDUCTOR)
    os.environ.pop("PLUGIN_DATA", None)

    if args.self_test:
        arms = ["unified_jit"]
        results = [
            run_trial(
                "unified_jit",
                task,
                endpoint_url="",
                model="oracle",
                api_key=None,
                skills_bundle="",
                self_test=True,
            )
            for task in TASKS
        ]
        print_summary(results, arms)
        if not all(r.passed for r in results):
            sys.exit(1)
        return

    _prov, endpoint_url, api_key = _load_api_credentials(args.provider)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    skills_bundle = _load_all_skills_bundle()
    jobs = [(arm, task) for arm in arms for task in TASKS]

    results_map: dict[tuple[str, str], TrialMetrics] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.parallel_trials)) as pool:
        fut_map = {
            pool.submit(
                run_trial,
                arm,
                task,
                endpoint_url=endpoint_url,
                model=args.model,
                api_key=api_key,
                skills_bundle=skills_bundle,
                self_test=False,
            ): (arm, task.task_id)
            for arm, task in jobs
        }
        for fut, key in fut_map.items():
            res = fut.result()
            results_map[key] = res
            status = "PASS" if res.passed else f"FAIL ({'; '.join(res.reasons)})"
            print(
                f"[{res.arm:16s} | {res.task_id:24s}] {status} | llm={res.llm_calls} cat={res.catalog_calls} "
                f"err={res.mcp_errors} bash={res.bailout_calls} tok={res.total_tokens:,} eng={res.engine_rpc_ms:.0f}ms wall={res.wall_ms/1000:.1f}s",
                flush=True,
            )

    ordered = [results_map[(arm, task.task_id)] for arm, task in jobs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(json.dumps(asdict(row)) + "\n")
    print_summary(ordered, arms)


if __name__ == "__main__":
    main()
