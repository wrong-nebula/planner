#!/usr/bin/env python3
"""Multi-Turn Cross-Engine Planner Agent Experience (AX) A/B Evaluation Harness.

Supports two task suites (`--suite`):
  - `smoke2`   — 4 two-turn multi-engine workflows (8 turns/arm).
  - `complex5` — 4 five-turn complex multi-engine workflows (20 turns/arm) exercising
                 typed `kind`/`requires` alternative pruning, `load_solid` + `load_scene`,
                 mid-session branch additions, early-cutoff upstream edits, partial
                 keyframe `preview_cache` expansion, all-6-engine DAGs, and Turn-5
                 multi-revision CAS undo under `K=4` JIT router cooldowns.
  - `all`      — All 8 tasks (28 turns/arm).

Evaluated arms (`--arms`):
  1. `legacy_cold`      — Pre-v0.2.0 sequential `sculta/examples/goal-planner` gateway, no JIT.
  2. `layer1_fast`      — `planner` v0.2 (parallel DAG + WorkerPool + CAS + `cards` + 0ms hints), no JIT.
  3. `eager_all_skills` — `planner` v0.2 + full `SKILL.md` bundle (~54 KB) stuffed into static system prompt.
  4. `unified_jit`      — `planner` v0.2 + `plugin/hooks/jit_router.py` Zone-4 injection with sliding cooldown.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import http.client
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

NEUTRAL_MIXED_SYSTEM_PROMPT = (
    "You are a software and systems engineering agent with access to a workspace shell (`bash`) and installed MCP tools. "
    "Complete each user request accurately in as few tool calls as possible. Files created directly in the working directory "
    "stay there, while artifacts returned in MCP tool receipts already exist on disk at their reported paths (do not copy "
    "MCP receipt artifacts into the current directory). Summarize the result concisely when done."
)


def _load_api_credentials(provider: str) -> tuple[str, str, str]:
    """Return `(provider_name, endpoint_url, api_key)` without printing secrets."""
    gkey: str | None = None
    orkey: str | None = None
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
    for _key, rel in receipt.get("files", {}).items():
        if isinstance(rel, str):
            found.append(base / rel)
    for prev in receipt.get("previews", ()):
        if isinstance(prev, dict) and "path" in prev:
            found.append(base / prev["path"])
    return found


def _last_ok_receipt(journal: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in reversed(journal):
        if entry["tool"] == "achieve" and entry["ok"] and isinstance(entry.get("receipt"), dict):
            if ("catalog" not in entry["args"] or "goals" in entry["args"]) and not entry["args"].get("plan_only"):
                return entry["receipt"]
    return None


@dataclass
class MultiTurnTask:
    task_id: str
    suite: str
    title: str
    prompts: tuple[str, ...]
    oracle_calls: tuple[dict[str, Any], ...]
    grade: Callable[[list[list[dict[str, Any]]], Path], tuple[list[bool], list[bool], list[str]]]
    coding_turns: tuple[int, ...] = ()
    neutral_system_prompt: bool = False


@dataclass
class TrialMetrics:
    arm: str
    model: str
    suite: str
    task_id: str
    num_turns: int
    passed: bool
    turn_passes: list[bool]
    turn_cache_ok: list[bool]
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
    neg_control_turns: int = 0
    jit_fp_turns: int = 0


def _wrap_2turn_grader(fn: Callable[[list[dict[str, Any]], list[dict[str, Any]], Path], tuple[bool, bool, bool, list[str]]]):
    def _wrapped(journals: list[list[dict[str, Any]]], wd: Path) -> tuple[list[bool], list[bool], list[str]]:
        t1_ok, t2_ok, cache_ok, reasons = fn(journals[0], journals[1], wd)
        return [t1_ok, t2_ok], [True, cache_ok], reasons

    return _wrapped


# ---------------------------------------------------------------------------
# Original 2-Turn Smoke Tasks (`smoke2`)
# ---------------------------------------------------------------------------


def _grade_smoke1(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], _wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1, r2 = _last_ok_receipt(t1_j), _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["T1 missing achieve receipt"]
    f1 = _collect_receipt_files(r1)
    svgs = [p for p in f1 if p.suffix.lower() == ".svg" and p.is_file() and "<svg" in p.read_text(errors="ignore")]
    scripts = [p for p in f1 if p.suffix.lower() in (".sculta", ".forma") and p.is_file() and "extrude2d" in p.read_text(errors="ignore")]
    glbs = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
    pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    if not svgs:
        reasons.append("T1 missing Clipen .svg")
    if not scripts:
        reasons.append("T1 missing Clipen .sculta extrude2d script")
    if not glbs:
        reasons.append("T1 missing Sculta .glb")
    if not pngs1:
        reasons.append("T1 missing 256x256 Jolteon .png")
    t1_ok = not reasons
    if not r2:
        return t1_ok, False, False, [*reasons, "T2 missing achieve receipt"]
    f2 = _collect_receipt_files(r2)
    pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    if not pngs2:
        reasons.append("T2 missing 256x256 Jolteon .png")
    elif pngs1 and pngs2[-1].read_bytes() == pngs1[-1].read_bytes():
        reasons.append("T2 PNG identical to T1")
    ran2 = r2.get("ran", [])
    cache_reused = len(ran2) == 1
    if not cache_reused:
        reasons.append(f"T2 ran {ran2!r} (expected 1 node)")
    t2_ok = bool(pngs2) and (not pngs1 or pngs2[-1].read_bytes() != pngs1[-1].read_bytes())
    return t1_ok, t2_ok, cache_reused, reasons


def _grade_smoke2(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], _wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1, r2 = _last_ok_receipt(t1_j), _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["T1 missing achieve receipt"]
    t1_ok = False
    if "files" in r1 and "animated" in r1["files"]:
        try:
            checks = verify_asset(Path(r1["directory"]), r1["files"])
            frames_1 = {p.get("frame") for p in r1.get("previews", [])}
            if checks["maps_preserved"] < 2 or not all(checks["attached_hulls"].values()):
                reasons.append(f"T1 failed PBR/hull checks: {checks}")
            elif not {0, 24}.issubset(frames_1):
                reasons.append(f"T1 missing frames 0 & 24: {frames_1}")
            else:
                t1_ok = True
        except Exception as exc:
            reasons.append(f"T1 verify_asset failed: {exc}")
    else:
        reasons.append("T1 did not use built-in rigid recipe (`animated` + `previews`)")
    if not r2:
        return t1_ok, False, False, [*reasons, "T2 missing achieve receipt"]
    az_frames = {(p.get("azimuth"), p.get("frame")) for p in r2.get("previews", [])}
    t2_ok = (-45, 0) in az_frames and (-45, 24) in az_frames
    if not t2_ok:
        reasons.append(f"T2 missing (-45, 0) & (-45, 24): {az_frames}")
    ran2 = r2.get("ran", [])
    cache_reused = bool(ran2) and all(step == "preview" for step in ran2)
    if not cache_reused:
        reasons.append(f"T2 rebuilt upstream {ran2!r}")
    return t1_ok, t2_ok, cache_reused, reasons


def _grade_smoke3(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], _wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1, r2 = _last_ok_receipt(t1_j), _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["T1 missing achieve receipt"]
    f1 = _collect_receipt_files(r1)
    glbs = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
    pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    if not glbs:
        reasons.append("T1 missing GLB deliverables")
    if not pngs1:
        reasons.append("T1 missing 256x256 composite PNG")
    t1_ok = not reasons
    if not r2:
        return t1_ok, False, False, [*reasons, "T2 missing achieve receipt"]
    f2 = _collect_receipt_files(r2)
    pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    t2_ok = bool(pngs2) and (not pngs1 or pngs2[-1].read_bytes() != pngs1[-1].read_bytes())
    if not t2_ok:
        reasons.append("T2 missing updated 256x256 composite PNG")
    ran1, ran2 = r1.get("ran", []), r2.get("ran", [])
    cache_reused = 1 <= len(ran2) <= 2 and len(ran2) < max(3, len(ran1))
    if not cache_reused:
        reasons.append(f"T2 ran {ran2!r} (expected Rootcause world reuse)")
    return t1_ok, t2_ok, cache_reused, reasons


def _grade_smoke4(t1_j: list[dict[str, Any]], t2_j: list[dict[str, Any]], _wd: Path) -> tuple[bool, bool, bool, list[str]]:
    reasons: list[str] = []
    r1, r2 = _last_ok_receipt(t1_j), _last_ok_receipt(t2_j)
    if not r1:
        return False, False, False, ["T1 missing achieve receipt"]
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
        reasons.append("T1 missing re-imported Sculta GLB with {'base','post'} and no UCX_* (load_scene)")
    if not pngs1:
        reasons.append("T1 missing 256x256 Jolteon PNG")
    t1_ok = not reasons
    if not r2:
        return t1_ok, False, False, [*reasons, "T2 missing achieve receipt"]
    f2 = _collect_receipt_files(r2)
    pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
    t2_ok = bool(pngs2) and (not pngs1 or pngs2[-1].read_bytes() != pngs1[-1].read_bytes())
    if not t2_ok:
        reasons.append("T2 missing updated 256x256 PNG")
    ran2 = r2.get("ran", [])
    cache_reused = len(ran2) == 1
    if not cache_reused:
        reasons.append(f"T2 ran {ran2!r} (expected 1 render node)")
    return t1_ok, t2_ok, cache_reused, reasons


SMOKE2_TASKS: list[MultiTurnTask] = [
    MultiTurnTask(
        task_id="clipen_sculta_jolteon",
        suite="smoke2",
        title="2D Clipen G2 Profile -> Sculta 3D -> Jolteon 256x256 + Camera Revision",
        prompts=(
            "Use the Goal Planner (`achieve`) to author a 2D rectangular plate (`140` by `90` at `(20, 20)`) "
            'filled `"#7a8b99"` with `g2` fillets of radius `18` on all corners and a boolean difference circular '
            "hole of radius `22` at `(90, 65)` in Clipen (exporting both `.sculta` and `.svg`), extrude that 2D "
            "profile into a 3D `.glb` in Sculta, and render a `256x256` fast AgX studio PNG (`az=32, el=25`) in "
            "Jolteon. Request all deliverables so the SVG, Sculta script, GLB, and 256x256 PNG are returned in the receipt.",
            "Now keep the 2D Clipen profile and 3D Sculta mesh cached, and update only the Jolteon render camera "
            "azimuth to `az=75` (`256x256` PNG) as an incremental revision.",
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
                    "cad3d": {"engine": "sculta", "script": "${profile:sculta}", "output": "plate.glb"},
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
        grade=_wrap_2turn_grader(_grade_smoke1),
    ),
    MultiTurnTask(
        task_id="rigid_hinge_mechanism",
        suite="smoke2",
        title="Articulated Hinge (Sculta + Hullyeah ORM/UCX_* + BoneDry + Jolteon) + Azimuth Revision",
        prompts=(
            "Use `achieve` to build a verified two-part articulated hinge mechanism with UV-packed ORM maps, "
            "per-part `UCX_*` collision hulls, a 24-fps BoneDry hinge actuation from `0` to `90` degrees, and "
            "verified preview renders at frames `0` and `24`: `base` is `box(0.24, 0.16, 0.018, z0=0)` in slate "
            "metallic PBR material, `arm` is `box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05))` in copper metallic "
            "PBR material, joined by a hinge joint `pin` at `anchor=(-0.06, 0, 0.05)` around `axis=(0, -1, 0)`.",
            "Keep the conditioned and animated hinge cached and render new verified previews from `azimuth=-45` "
            "at frames `0` and `24`.",
        ),
        oracle_calls=(
            {
                "goals": ["animated", "preview"],
                "geometry": 'base = box(0.24, 0.16, 0.018, z0=0) | mat("slate", color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31)\narm = box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05)) | mat("copper", color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32)',
                "motion": 'rig = assembly | rig_from_parts(root="base", name="hinge") | joint("pin", parent="base", child="arm", type="hinge", anchor=(-0.06, 0, 0.05), axis=(0, -1, 0))\nclip = rig | animate(name="open", duration=1, fps=24, loop=false) | actuate("pin", from=0, to=90)',
                "frames": [0, 24],
            },
            {"revision": 1, "goals": ["preview"], "azimuth": -45, "frames": [0, 24]},
        ),
        grade=_wrap_2turn_grader(_grade_smoke2),
    ),
    MultiTurnTask(
        task_id="world_pad_composite",
        suite="smoke2",
        title="Rootcause Alpine Pad || Sculta Pavilion -> Jolteon Composite + Structure Revision",
        prompts=(
            "Use `achieve` to generate an eroded alpine ridge (`uplift_ridge(size=80, peak_m=260) | "
            "erode_analytical(time_myr=0.9) | stamp_pad(x=12, y=-8, width_m=20, length_m=14)`) in Rootcause "
            "(`alpine_world.glb`), model a shelled Sculta pavilion (`box(14, 10, 4, at=(12, -8, 220.5)) | shell(0.3)`) "
            "(`pavilion.glb`), and composite both in Jolteon (`256x256` fast AgX PNG with `clear_day_sky`). "
            "Return receipts for the world, structure, and composite PNG.",
            "Keep the Rootcause alpine world cached (`0 ms`), update only the Sculta pavilion height to `6.0` "
            "(`box(14, 10, 6, at=(12, -8, 221.5)) | shell(0.3)`), and re-render the `256x256` composite PNG.",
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
        grade=_wrap_2turn_grader(_grade_smoke3),
    ),
    MultiTurnTask(
        task_id="conditioned_cad_reedit",
        suite="smoke2",
        title="Sculta -> Hullyeah UCX_* Conditioning -> Sculta load_scene Re-Edit -> Jolteon + Camera Revision",
        prompts=(
            "Use `achieve` to: (1) create a two-part Sculta assembly (`base = box(1.0, 0.8, 0.2)` and "
            "`post = cyl(0.12, 0.5, at=(0.2, 0, 0.35))`), (2) condition it in Hullyeah with "
            "`weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)`, "
            "(3) import that conditioned GLB back into Sculta while preserving the separate named parts `base` "
            "and `post` and excluding `UCX_*` collision hulls, and (4) render a `256x256` fast AgX studio PNG in "
            "Jolteon (`az=32, el=25`). Request both the re-imported Sculta GLB and the Jolteon PNG.",
            "Keep all Sculta and Hullyeah products cached, and update only the Jolteon camera elevation to "
            "`el=48` (`256x256` PNG).",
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
                    "reimported": {"engine": "sculta", "code": 'load_scene("${conditioned}")', "output": "reimported.glb"},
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
        grade=_wrap_2turn_grader(_grade_smoke4),
    ),
]


# ---------------------------------------------------------------------------
# 5-Turn Complex Workflow Tasks (`complex5`: C1 .. C4, 20 turns/arm)
# ---------------------------------------------------------------------------


def _grade_c1_typed_turret(journals: list[list[dict[str, Any]]], _wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 5
    c_ok = [True, False, False, False, False]

    # Turn 1: typed alternative array (`kind:"skinned"` BoneDry pruned, `kind:"cad"` Sculta selected) -> turret -> 256x256 PNG
    r1 = rs[0]
    png1_bytes = b""
    if not r1:
        reasons.append("T1 missing achieve receipt")
    else:
        f1 = _collect_receipt_files(r1)
        glbs1 = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
        pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran1 = r1.get("ran", [])
        # Check whether the agent actually declared an alternative array for base/pedestal
        last_args1 = next((e["args"] for e in reversed(journals[0]) if e["ok"] and e["tool"] == "achieve"), {})
        has_alt_list = any(isinstance(v, list) and len(v) >= 2 for v in (last_args1.get("products") or {}).values())
        if not has_alt_list:
            reasons.append("T1 did not define an alternative producer array `[...]` with `kind` tags")
        elif len(ran1) != 3:
            reasons.append(f"T1 ran {ran1!r} (expected 3 nodes with BoneDry alternative pruned)")
        elif not glbs1 or not pngs1:
            reasons.append("T1 missing turret .glb or 256x256 .png")
        else:
            t_ok[0] = True
            png1_bytes = pngs1[-1].read_bytes()

    # Turn 2: camera orbit to az=-40 (1 node ran)
    r2 = rs[1]
    png2_bytes = b""
    if not r2:
        reasons.append("T2 missing achieve receipt")
    else:
        f2 = _collect_receipt_files(r2)
        pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran2 = r2.get("ran", [])
        c_ok[1] = len(ran2) == 1
        if not c_ok[1]:
            reasons.append(f"T2 ran {ran2!r} (expected 1 leaf render node)")
        if pngs2 and pngs2[-1].read_bytes() != png1_bytes:
            t_ok[1] = True
            png2_bytes = pngs2[-1].read_bytes()
        else:
            reasons.append("T2 missing updated 256x256 PNG")

    # Turn 3: add multi-slot `blueprint` (.step + .svg) requiring `cad` without rebuilding base/turret/render
    r3 = rs[2]
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        f3 = _collect_receipt_files(r3)
        steps3 = [p for p in f3 if p.suffix.lower() == ".step" and p.is_file() and "ISO-10303-21" in p.read_text(errors="ignore")[:200]]
        svgs3 = [p for p in f3 if p.suffix.lower() == ".svg" and p.is_file() and "<svg" in p.read_text(errors="ignore")[:400]]
        ran3 = r3.get("ran", [])
        c_ok[2] = len(ran3) == 1
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected ONLY the new blueprint node to run)")
        if steps3 and svgs3:
            t_ok[2] = True
        else:
            reasons.append("T3 missing analytic .step or blueprint .svg")

    # Turn 4: widen turret bore radius 0.15 -> 0.22 (base cached; turret + blueprint + render rebuild = 3 nodes)
    r4 = rs[3]
    if not r4:
        reasons.append("T4 missing achieve receipt")
    else:
        f4 = _collect_receipt_files(r4)
        pngs4 = [p for p in f4 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran4 = r4.get("ran", [])
        c_ok[3] = 2 <= len(ran4) <= 3
        if not c_ok[3]:
            reasons.append(f"T4 ran {ran4!r} (expected base cached and 2-3 downstream nodes rebuilt)")
        if pngs4 and (not png2_bytes or pngs4[-1].read_bytes() != png2_bytes):
            t_ok[3] = True
        else:
            reasons.append("T4 PNG did not reflect widened bore")

    # Turn 5: revert turret bore back to 0.15 -> multi-revision CAS restores Turn 3 state (0 engines, or 1 early-cutoff)
    r5 = rs[4]
    if not r5:
        reasons.append("T5 missing achieve receipt")
    else:
        ran5 = r5.get("ran", [])
        c_ok[4] = len(ran5) <= 1
        if not c_ok[4]:
            reasons.append(f"T5 ran {ran5!r} (expected 0-node multi-revision CAS hit or 1-node early cutoff)")
        t_ok[4] = True

    return t_ok, c_ok, reasons


def _grade_c2_rigid_hinge_5turn(journals: list[list[dict[str, Any]]], _wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 5
    c_ok = [True, False, False, False, False]

    # Turn 1: built-in rigid recipe frames=[0, 24]
    r1 = rs[0]
    anim1_sha = b""
    if not r1 or "files" not in r1 or "animated" not in r1["files"]:
        reasons.append("T1 did not use built-in rigid recipe (`animated` + `previews`)")
    else:
        try:
            checks = verify_asset(Path(r1["directory"]), r1["files"])
            frames1 = {p.get("frame") for p in r1.get("previews", [])}
            if checks["maps_preserved"] >= 2 and all(checks["attached_hulls"].values()) and {0, 24}.issubset(frames1):
                t_ok[0] = True
                anim1_sha = (Path(r1["directory"]) / r1["files"]["animated"]).read_bytes()
            else:
                reasons.append(f"T1 verification/frames mismatch: {checks}, {frames1}")
        except Exception as exc:
            reasons.append(f"T1 verify_asset error: {exc}")

    # Turn 2: orbit azimuth=-45 at frames=[0, 24]
    r2 = rs[1]
    if not r2:
        reasons.append("T2 missing achieve receipt")
    else:
        azf2 = {(p.get("azimuth"), p.get("frame")) for p in r2.get("previews", [])}
        ran2 = r2.get("ran", [])
        t_ok[1] = (-45, 0) in azf2 and (-45, 24) in azf2
        c_ok[1] = ran2 == ["preview", "preview"]
        if not t_ok[1]:
            reasons.append(f"T2 missing (-45, 0/24): {azf2}")
        if not c_ok[1]:
            reasons.append(f"T2 ran {ran2!r} (expected ['preview', 'preview'])")

    # Turn 3: expand frames to [0, 12, 24] at same azimuth=-45 -> ONLY frame 12 renders (`ran == ['preview']`)
    r3 = rs[2]
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        f_list3 = [p.get("frame") for p in r3.get("previews", []) if p.get("azimuth") == -45]
        ran3 = r3.get("ran", [])
        t_ok[2] = f_list3 == [0, 12, 24]
        c_ok[2] = ran3 == ["preview"]
        if not t_ok[2]:
            reasons.append(f"T3 previews at -45 were {f_list3!r} (expected [0, 12, 24])")
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected ['preview'] — frames 0 & 24 should hit preview_cache)")

    # Turn 4: widen base X to 0.28 -> full recipe rebuild + 25-sample kinematic verification across [0, 12, 24]
    r4 = rs[3]
    if not r4 or "files" not in r4 or "animated" not in r4["files"]:
        reasons.append("T4 missing animated recipe receipt")
    else:
        try:
            checks4 = verify_asset(Path(r4["directory"]), r4["files"])
            anim4_bytes = (Path(r4["directory"]) / r4["files"]["animated"]).read_bytes()
            frames4 = {p.get("frame") for p in r4.get("previews", [])}
            ran4 = r4.get("ran", [])
            t_ok[3] = (
                checks4["maps_preserved"] >= 2
                and all(checks4["attached_hulls"].values())
                and {0, 12, 24}.issubset(frames4)
                and anim4_bytes != anim1_sha
            )
            c_ok[3] = "cad" in ran4 and "preview" in ran4
            if not t_ok[3]:
                reasons.append("T4 failed updated base geometry or kinematic verification")
            if not c_ok[3]:
                reasons.append(f"T4 ran {ran4!r}")
        except Exception as exc:
            reasons.append(f"T4 verify_asset error: {exc}")

    # Turn 5: repeat request at azimuth=-45, frames=[0, 12, 24] with zero changes -> `ran == []`
    r5 = rs[4]
    if not r5:
        reasons.append("T5 missing achieve receipt")
    else:
        ran5 = r5.get("ran", [])
        frames5 = {p.get("frame") for p in r5.get("previews", [])}
        t_ok[4] = {0, 12, 24}.issubset(frames5)
        c_ok[4] = ran5 == []
        if not t_ok[4]:
            reasons.append(f"T5 missing frames {frames5}")
        if not c_ok[4]:
            reasons.append(f"T5 ran {ran5!r} (expected warm 0-engine hit [])")

    return t_ok, c_ok, reasons


def _grade_c3_courtyard_5turn(journals: list[list[dict[str, Any]]], _wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 5
    c_ok = [True, False, False, False, False]

    # Turn 1: 7-node, 5-engine build with both `load_solid` (BoneDry -> Sculta) and `load_scene` (Hullyeah -> Sculta)
    r1 = rs[0]
    png1_bytes = b""
    if not r1:
        reasons.append("T1 missing achieve receipt")
    else:
        f1 = _collect_receipt_files(r1)
        glbs1 = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
        pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        clean_parts = False
        for g in glbs1:
            doc, _ = read_glb(g)
            mnames = {n.get("name", "") for n in doc.get("nodes", ()) if "mesh" in n}
            if {"ring", "plinth"}.issubset(mnames) and not any(n.startswith("UCX_") for n in mnames):
                clean_parts = True
        last_args1 = next((e["args"] for e in reversed(journals[0]) if e["ok"] and e["tool"] == "achieve"), {})
        prods1_str = json.dumps(last_args1.get("products") or {})
        used_load_solid = "load_solid(" in prods1_str
        if not clean_parts:
            reasons.append("T1 missing load_scene GLB preserving {'ring','plinth'} without UCX_*")
        elif not used_load_solid:
            reasons.append("T1 did not convert BoneDry rig via Sculta load_solid(...)")
        elif not pngs1:
            reasons.append("T1 missing 256x256 Jolteon courtyard PNG")
        else:
            t_ok[0] = True
            png1_bytes = pngs1[-1].read_bytes()

    # Turn 2: orbit camera to az=-36 (1 node ran)
    r2 = rs[1]
    if not r2:
        reasons.append("T2 missing achieve receipt")
    else:
        f2 = _collect_receipt_files(r2)
        pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran2 = r2.get("ran", [])
        c_ok[1] = len(ran2) == 1
        t_ok[1] = bool(pngs2) and pngs2[-1].read_bytes() != png1_bytes
        if not t_ok[1]:
            reasons.append("T2 missing updated 256x256 PNG")
        if not c_ok[1]:
            reasons.append(f"T2 ran {ran2!r} (expected 1 leaf render node)")

    # Turn 3: append `# verified planter` comment to raw planter Sculta code -> early cutoff (1 node runs, downstream skipped!)
    r3 = rs[2]
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        ran3 = r3.get("ran", [])
        last_args3 = next((e["args"] for e in reversed(journals[2]) if e["ok"] and e["tool"] == "achieve"), {})
        has_comment = "verified planter" in json.dumps(last_args3.get("products") or {})
        t_ok[2] = has_comment
        c_ok[2] = len(ran3) == 1
        if not t_ok[2]:
            reasons.append("T3 did not include `# verified planter` comment in raw planter code")
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected early-cutoff to run ONLY 1 Sculta node)")

    # Turn 4: update BoneDry wind_sway(speed=6.5) -> only wind_oak + oak_solid + render rebuild (3 nodes; planter & maple cached)
    r4 = rs[3]
    if not r4:
        reasons.append("T4 missing achieve receipt")
    else:
        ran4 = r4.get("ran", [])
        last_args4 = next((e["args"] for e in reversed(journals[3]) if e["ok"] and e["tool"] == "achieve"), {})
        has_65 = "6.5" in json.dumps(last_args4.get("products") or {})
        t_ok[3] = has_65
        c_ok[3] = 2 <= len(ran4) <= 3
        if not t_ok[3]:
            reasons.append("T4 did not update wind_sway speed to 6.5")
        if not c_ok[3]:
            reasons.append(f"T4 ran {ran4!r} (expected 3 nodes on BoneDry branch while planter & maple stayed cached)")

    # Turn 5: add `top_render` (az=0, el=78, 256x256 PNG) to products & goals -> ONLY 1 node runs
    r5 = rs[4]
    if not r5:
        reasons.append("T5 missing achieve receipt")
    else:
        f5 = _collect_receipt_files(r5)
        pngs5 = [p for p in f5 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran5 = r5.get("ran", [])
        t_ok[4] = bool(pngs5)
        c_ok[4] = len(ran5) == 1
        if not t_ok[4]:
            reasons.append("T5 missing 256x256 top_render PNG")
        if not c_ok[4]:
            reasons.append(f"T5 ran {ran5!r} (expected ONLY the new top_render node to run)")

    return t_ok, c_ok, reasons


def _grade_c4_chronometer_5turn(journals: list[list[dict[str, Any]]], _wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 5
    c_ok = [True, False, False, False, False]

    # Turn 1: all 6 engines in 1 DAG (7 nodes)
    r1 = rs[0]
    png1_bytes = b""
    if not r1:
        reasons.append("T1 missing achieve receipt")
    else:
        f1 = _collect_receipt_files(r1)
        svgs1 = [p for p in f1 if p.suffix.lower() == ".svg" and p.is_file() and "<svg" in p.read_text(errors="ignore")]
        glbs1 = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
        pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        last_args1 = next((e["args"] for e in reversed(journals[0]) if e["ok"] and e["tool"] == "achieve"), {})
        engines_used = {
            (v.get("engine") if isinstance(v, dict) else "")
            for v in (last_args1.get("products") or {}).values()
        }
        missing_eng = {"clipen", "sculta", "hullyeah", "bonedry", "rootcause", "jolteon"} - engines_used
        if missing_eng:
            reasons.append(f"T1 missing engines in DAG: {sorted(missing_eng)}")
        elif not svgs1 or len(glbs1) < 2 or not pngs1:
            reasons.append("T1 missing .svg, .glb deliverables, or 256x256 .png")
        else:
            t_ok[0] = True
            png1_bytes = pngs1[-1].read_bytes()

    # Turn 2: orbit hero camera to az=72 (1 node runs)
    r2 = rs[1]
    png2_bytes = b""
    if not r2:
        reasons.append("T2 missing achieve receipt")
    else:
        f2 = _collect_receipt_files(r2)
        pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran2 = r2.get("ran", [])
        t_ok[1] = bool(pngs2) and pngs2[-1].read_bytes() != png1_bytes
        c_ok[1] = len(ran2) == 1
        if t_ok[1]:
            png2_bytes = pngs2[-1].read_bytes()
        else:
            reasons.append("T2 missing updated 256x256 PNG")
        if not c_ok[1]:
            reasons.append(f"T2 ran {ran2!r} (expected 1 render node)")

    # Turn 3: widen Clipen center cutout radius 200 -> 420 (runs 3 nodes: caliber_2d -> caliber_3d -> hero)
    r3 = rs[2]
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        f3 = _collect_receipt_files(r3)
        pngs3 = [p for p in f3 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran3 = r3.get("ran", [])
        t_ok[2] = bool(pngs3) and (not png2_bytes or pngs3[-1].read_bytes() != png2_bytes)
        c_ok[2] = len(ran3) == 3
        if not t_ok[2]:
            reasons.append("T3 PNG did not update after Clipen cutout change")
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected 3 nodes on Clipen->Sculta->Jolteon path; 4 sibling nodes cached)")

    # Turn 4: update Rootcause plinth to `slate = rock(seed=44)` (independent goal -> ONLY 1 node runs!)
    r4 = rs[3]
    if not r4:
        reasons.append("T4 missing achieve receipt")
    else:
        ran4 = r4.get("ran", [])
        last_args4 = next((e["args"] for e in reversed(journals[3]) if e["ok"] and e["tool"] == "achieve"), {})
        t_ok[3] = "44" in json.dumps(last_args4.get("products") or {})
        c_ok[3] = len(ran4) == 1
        if not t_ok[3]:
            reasons.append("T4 did not update plinth seed to 44")
        if not c_ok[3]:
            reasons.append(f"T4 ran {ran4!r} (expected ONLY plinth to rebuild)")

    # Turn 5: revert Clipen center cutout radius back to 200 AND plinth seed back to 31 -> 0-engine multi-revision CAS hit!
    r5 = rs[4]
    if not r5:
        reasons.append("T5 missing achieve receipt")
    else:
        ran5 = r5.get("ran", [])
        t_ok[4] = True
        c_ok[4] = len(ran5) <= 1
        if not c_ok[4]:
            reasons.append(f"T5 ran {ran5!r} (expected 0-engine multi-revision CAS restore)")

    return t_ok, c_ok, reasons


COMPLEX5_TASKS: list[MultiTurnTask] = [
    MultiTurnTask(
        task_id="c1_typed_turret_5turn",
        suite="complex5",
        title="5-Turn Typed kind/requires Pruning -> Orbit -> Multi-Slot STEP/SVG -> Bore Edit -> CAS Undo",
        prompts=(
            "Use `achieve` to build a typed CAD routing graph (`goals=[\"turret\", \"render\"]`): "
            "(1) define `\"base\"` as an array of two alternative producers — a BoneDry `\"skinned\"` alternative "
            "(`r = tree_rig(\"oak\", res=8)\\nclip = r | animate(name=\"w\", duration=1, fps=4) | wind_sway(speed=4.0)`, "
            "output `\"unused_rig.glb\"`, `\"kind\": \"skinned\"`) and a Sculta `\"cad\"` alternative "
            "(`p = cyl(0.6, 0.2, segs=48) | bevel(all, 0.02)`, output `\"base.glb\"`, `\"kind\": \"cad\"`); "
            "(2) define `\"turret\"` in Sculta with `\"requires\": {\"base\": \"cad\"}` and `\"kind\": \"cad\"`, "
            "code `t = load(\"${base}\") | cut(cyl(0.15, 0.6))`, output `\"turret.glb\"`; and "
            "(3) define `\"render\"` in Jolteon importing `\"${turret}\"` at `az=32, el=26`, `256x256` fast AgX studio PNG.",
            "Turn 2: Keep `\"base\"` and `\"turret\"` cached and orbit only `\"render\"` to `az=-40` (`256x256` PNG).",
            "Turn 3: Without rebuilding `\"base\"`, `\"turret\"`, or `\"render\"`, add a new Sculta product `\"blueprint\"` "
            "(`\"requires\": {\"turret\": \"cad\"}`, code `load_scene(\"${turret}\")`, multi-slot output "
            "`{\"step\": \"turret.step\", \"svg\": \"turret.svg\"}`) and request `goals=[\"blueprint\", \"render\"]`.",
            "Turn 4: Widen `\"turret\"`'s bore radius from `0.15` to `0.22` (`t = load(\"${base}\") | cut(cyl(0.22, 0.6))`) "
            "while keeping `\"base\"` cached, and rebuild `goals=[\"blueprint\", \"render\"]`.",
            "Turn 5: Revert `\"turret\"`'s code back to `t = load(\"${base}\") | cut(cyl(0.15, 0.6))` for "
            "`goals=[\"blueprint\", \"render\"]` so multi-revision CAS restores the earlier artifacts without re-running downstream engines.",
        ),
        oracle_calls=(
            {
                "goals": ["turret", "render"],
                "products": {
                    "base": [
                        {
                            "engine": "bonedry",
                            "kind": "skinned",
                            "code": 'r = tree_rig("oak", res=8)\nclip = r | animate(name="w", duration=1, fps=4) | wind_sway(speed=4.0)',
                            "output": "unused_rig.glb",
                        },
                        {
                            "engine": "sculta",
                            "kind": "cad",
                            "code": "p = cyl(0.6, 0.2, segs=48) | bevel(all, 0.02)",
                            "output": "base.glb",
                        },
                    ],
                    "turret": {
                        "engine": "sculta",
                        "kind": "cad",
                        "requires": {"base": "cad"},
                        "code": 't = load("${base}") | cut(cyl(0.15, 0.6))',
                        "output": "turret.glb",
                    },
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${turret}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=26)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "turret.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["turret", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${turret}")\ncamera(fov=36) | frame(fill=0.62,az=-40,el=26)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "turret.png",
                        "png_size": [256, 256],
                    }
                },
            },
            {
                "revision": 2,
                "receipt": "changed",
                "goals": ["blueprint", "render"],
                "products": {
                    "blueprint": {
                        "engine": "sculta",
                        "requires": {"turret": "cad"},
                        "code": 'load_scene("${turret}")',
                        "output": {"step": "turret.step", "svg": "turret.svg"},
                    }
                },
            },
            {
                "revision": 3,
                "receipt": "changed",
                "goals": ["blueprint", "render"],
                "products": {
                    "turret": {
                        "engine": "sculta",
                        "kind": "cad",
                        "requires": {"base": "cad"},
                        "code": 't = load("${base}") | cut(cyl(0.22, 0.6))',
                        "output": "turret.glb",
                    }
                },
            },
            {
                "revision": 4,
                "receipt": "changed",
                "goals": ["blueprint", "render"],
                "products": {
                    "turret": {
                        "engine": "sculta",
                        "kind": "cad",
                        "requires": {"base": "cad"},
                        "code": 't = load("${base}") | cut(cyl(0.15, 0.6))',
                        "output": "turret.glb",
                    }
                },
            },
        ),
        grade=_grade_c1_typed_turret,
    ),
    MultiTurnTask(
        task_id="c2_rigid_hinge_5turn",
        suite="complex5",
        title="5-Turn Articulated Hinge Recipe -> Parallel Orbit -> Partial Frame Cache -> CAD Edit -> Warm Hit",
        prompts=(
            "Use `achieve` to build a verified two-part articulated hinge mechanism with UV-packed ORM maps, "
            "per-part `UCX_*` collision hulls, a 24-fps BoneDry actuation from `0` to `90` degrees, and verified "
            "previews at frames `0` and `24`: `base` is `box(0.24, 0.16, 0.018, z0=0)` in slate metallic PBR "
            "material (`color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31`), `arm` is "
            "`box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05))` in copper metallic PBR material "
            "(`color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32`), joined by hinge joint `pin` at "
            "`anchor=(-0.06, 0, 0.05)` around `axis=(0, -1, 0)`.",
            "Turn 2: Keep the conditioned and animated hinge cached and orbit verified previews to `azimuth=-45` "
            "at frames `0` and `24`.",
            "Turn 3: Keep `azimuth=-45` and expand `frames` to `[0, 12, 24]` so frames `0` and `24` reuse the "
            "preview cache and only frame `12` renders.",
            "Turn 4: Widen `base` from `0.24` to `0.28` (`box(0.28, 0.16, 0.018, z0=0)` with the same slate "
            "material and same `arm`), keeping `motion`, `azimuth=-45`, and `frames=[0, 12, 24]`, and rebuild "
            "`goals=[\"animated\", \"preview\"]`.",
            "Turn 5: Re-request `goals=[\"animated\", \"preview\"]` at `azimuth=-45` and `frames=[0, 12, 24]` "
            "with no geometry or motion changes to confirm a `0`-engine warm cache hit.",
        ),
        oracle_calls=(
            {
                "goals": ["animated", "preview"],
                "geometry": 'base = box(0.24, 0.16, 0.018, z0=0) | mat("slate", color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31)\narm = box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05)) | mat("copper", color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32)',
                "motion": 'rig = assembly | rig_from_parts(root="base", name="hinge") | joint("pin", parent="base", child="arm", type="hinge", anchor=(-0.06, 0, 0.05), axis=(0, -1, 0))\nclip = rig | animate(name="open", duration=1, fps=24, loop=false) | actuate("pin", from=0, to=90)',
                "frames": [0, 24],
            },
            {"revision": 1, "goals": ["preview"], "azimuth": -45, "frames": [0, 24]},
            {"revision": 2, "goals": ["preview"], "azimuth": -45, "frames": [0, 12, 24]},
            {
                "revision": 3,
                "goals": ["animated", "preview"],
                "geometry": 'base = box(0.28, 0.16, 0.018, z0=0) | mat("slate", color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31)\narm = box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05)) | mat("copper", color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32)',
                "azimuth": -45,
                "frames": [0, 12, 24],
            },
            {"revision": 4, "goals": ["animated", "preview"], "azimuth": -45, "frames": [0, 12, 24]},
        ),
        grade=_grade_c2_rigid_hinge_5turn,
    ),
    MultiTurnTask(
        task_id="c3_courtyard_5turn",
        suite="complex5",
        title="5-Turn 5-Engine Courtyard (load_solid + load_scene) -> Orbit -> Early Cutoff -> Branch Edit -> +Top Camera",
        prompts=(
            "Use `achieve` (`goals=[\"planter_clean\", \"oak_solid\", \"render\"]`) to build a 7-node, 5-engine "
            "courtyard DAG: "
            "(1) `\"maple\"` in Rootcause: `maple = tree(\"japanese_maple\", age=1, seed=42)` (`maple.glb`); "
            "(2) `\"wind_oak\"` in BoneDry: `rig = tree_rig(\"oak\", res=10)\\nclip = rig | animate(name=\"breeze\", duration=1, fps=4) | wind_sway(speed=5.0)` (`wind_oak.glb`); "
            "(3) `\"oak_solid\"` in Sculta converting the BoneDry rig into a static solid via `oak = load_solid(\"${wind_oak}\")` (`oak_solid.glb`); "
            "(4) `\"planter_raw\"` in Sculta with two separate named parts: `ring = cyl(2.4, 0.6, z0=0) | cut(cyl(2.0, 0.8, at=(0,0,0.2)))` and `plinth = box(0.8, 0.8, 0.25, at=(1.2, -0.4, 0.125))` (`planter_raw.glb`); "
            "(5) `\"planter_cond\"` in Hullyeah: `asset = load(\"${planter_raw}\") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)` (`planter_cond.glb`); "
            "(6) `\"planter_clean\"` in Sculta re-importing `\"${planter_cond}\"` while preserving separate named parts `ring` and `plinth` and stripping `UCX_*` collision hulls (`planter_clean.glb`); and "
            "(7) `\"render\"` in Jolteon (`256x256` fast AgX studio PNG at `az=32, el=24`) importing `\"${planter_clean}\"`, `\"${maple}\"`, and `import(\"${oak_solid}\") | move(1.2, -0.4, 0.25)`.",
            "Turn 2: Keep all upstream meshes cached and orbit only `\"render\"` to `az=-36` (`256x256` PNG).",
            "Turn 3: Append the comment `# verified planter` to `\"planter_raw\"`'s Sculta code without changing its geometry, "
            "and run `achieve` on `goals=[\"planter_clean\", \"oak_solid\", \"render\"]` so early-cutoff skips Hullyeah and Jolteon.",
            "Turn 4: Update only `\"wind_oak\"`'s wind speed from `5.0` to `6.5` (`wind_sway(speed=6.5)`) while keeping "
            "`\"maple\"` and the planter branch cached, for `goals=[\"planter_clean\", \"oak_solid\", \"render\"]`.",
            "Turn 5: Without modifying any existing product, add a new `256x256` Jolteon product `\"top_render\"` "
            "(importing the same three assets at `az=0, el=78`) and request `goals=[\"planter_clean\", \"oak_solid\", \"render\", \"top_render\"]`.",
        ),
        oracle_calls=(
            {
                "goals": ["planter_clean", "oak_solid", "render"],
                "products": {
                    "maple": {"engine": "rootcause", "code": 'maple = tree("japanese_maple", age=1, seed=42)', "output": "maple.glb"},
                    "wind_oak": {
                        "engine": "bonedry",
                        "code": 'rig = tree_rig("oak", res=10)\nclip = rig | animate(name="breeze", duration=1, fps=4) | wind_sway(speed=5.0)',
                        "output": "wind_oak.glb",
                    },
                    "oak_solid": {"engine": "sculta", "code": 'oak = load_solid("${wind_oak}")', "output": "oak_solid.glb"},
                    "planter_raw": {
                        "engine": "sculta",
                        "code": "ring = cyl(2.4, 0.6, z0=0) | cut(cyl(2.0, 0.8, at=(0,0,0.2)))\nplinth = box(0.8, 0.8, 0.25, at=(1.2, -0.4, 0.125))",
                        "output": "planter_raw.glb",
                    },
                    "planter_cond": {
                        "engine": "hullyeah",
                        "code": 'asset = load("${planter_raw}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)',
                        "output": "planter_cond.glb",
                    },
                    "planter_clean": {"engine": "sculta", "code": 'load_scene("${planter_cond}")', "output": "planter_clean.glb"},
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${planter_clean}")\nimport("${maple}")\nimport("${oak_solid}") | move(1.2, -0.4, 0.25)\ncamera(fov=36) | frame(fill=0.66,az=32,el=24)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "courtyard.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["planter_clean", "oak_solid", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${planter_clean}")\nimport("${maple}")\nimport("${oak_solid}") | move(1.2, -0.4, 0.25)\ncamera(fov=36) | frame(fill=0.66,az=-36,el=24)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "courtyard.png",
                        "png_size": [256, 256],
                    }
                },
            },
            {
                "revision": 2,
                "receipt": "changed",
                "goals": ["planter_clean", "oak_solid", "render"],
                "products": {
                    "planter_raw": {
                        "engine": "sculta",
                        "code": "ring = cyl(2.4, 0.6, z0=0) | cut(cyl(2.0, 0.8, at=(0,0,0.2)))\nplinth = box(0.8, 0.8, 0.25, at=(1.2, -0.4, 0.125))\n# verified planter",
                        "output": "planter_raw.glb",
                    }
                },
            },
            {
                "revision": 3,
                "receipt": "changed",
                "goals": ["planter_clean", "oak_solid", "render"],
                "products": {
                    "wind_oak": {
                        "engine": "bonedry",
                        "code": 'rig = tree_rig("oak", res=10)\nclip = rig | animate(name="breeze", duration=1, fps=4) | wind_sway(speed=6.5)',
                        "output": "wind_oak.glb",
                    }
                },
            },
            {
                "revision": 4,
                "receipt": "changed",
                "goals": ["planter_clean", "oak_solid", "render", "top_render"],
                "products": {
                    "top_render": {
                        "engine": "jolteon",
                        "code": 'import("${planter_clean}")\nimport("${maple}")\nimport("${oak_solid}") | move(1.2, -0.4, 0.25)\ncamera(fov=36) | frame(fill=0.66,az=0,el=78)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "courtyard_top.png",
                        "png_size": [256, 256],
                    }
                },
            },
        ),
        grade=_grade_c3_courtyard_5turn,
    ),
    MultiTurnTask(
        task_id="c4_chronometer_6engine_5turn",
        suite="complex5",
        title="5-Turn All-6-Engine Chronometer -> Orbit -> 2D Cutout Propagation -> Independent Rock Edit -> CAS Revert",
        prompts=(
            "Use `achieve` (`goals=[\"caliber_2d\", \"stand_rig\", \"plinth\", \"hero\"]`) to build a 7-node, "
            "all-6-engine chronometer DAG: "
            "(1) `\"caliber_2d\"` in Clipen: `artboard(w=1600, h=1600);\\nplate = circle(700, at=(800, 800)) | fill(\"#d4af37\") | diff(circle(200, at=(800, 800)));\\nbridge = rect(1100, 240, at=(250, 680)) | fillet(all, 80, shape=\"g2\") | fill(\"#94a3b8\");` exporting `{\"sculta\": \"caliber.sculta\", \"svg\": \"caliber.svg\"}`; "
            "(2) `\"caliber_3d\"` in Sculta extruding `\"${caliber_2d:sculta}\"` to `\"caliber_3d.glb\"`; "
            "(3) `\"case_cad\"` in Sculta: `case_body = cyl(0.95, 0.24, segs=64, z0=0) | cut(cyl(0.78, 0.30, segs=64, at=(0,0,0.22)))` (`\"case.glb\"`); "
            "(4) `\"case_baked\"` in Hullyeah: `asset = load(\"${case_cad}\") | weld(preserve_parts=true) | fix_normals() | uv_pack()` (`\"case_baked.glb\"`); "
            "(5) `\"stand_rig\"` in BoneDry: `r = tree_rig(\"oak\", res=8)\\nclip = r | animate(name=\"s\", duration=1, fps=4) | wind_sway(speed=3.5)` (`\"stand.glb\"`); "
            "(6) `\"plinth\"` in Rootcause: `slate = rock(seed=31)` (`\"plinth.glb\"`); and "
            "(7) `\"hero\"` in Jolteon (`256x256` fast AgX studio PNG at `az=32, el=42`) importing ONLY `\"${case_baked}\"` and `import(\"${caliber_3d}\") | move(0, 0, 0.12)` (leave `\"stand_rig\"` and `\"plinth\"` as standalone GLB deliverables not imported into `\"hero\"`).",
            "Turn 2: Keep all 6 upstream products cached and orbit only `\"hero\"` to `az=72` (`256x256` PNG).",
            "Turn 3: Increase `\"caliber_2d\"`'s center cutout radius from `200` to `420` (`diff(circle(420, at=(800, 800)))`) "
            "while keeping `\"case_cad\"`, `\"case_baked\"`, `\"stand_rig\"`, and `\"plinth\"` cached, for the same 4 goals.",
            "Turn 4: Update only `\"plinth\"` in Rootcause to `slate = rock(seed=44)` for the same 4 goals (so only `\"plinth\"` runs).",
            "Turn 5: Revert `\"caliber_2d\"`'s center cutout radius back to `200` (`diff(circle(200, at=(800, 800)))`) AND "
            "`\"plinth\"` back to `slate = rock(seed=31)` for the same 4 goals so multi-revision CAS restores Turn 2's state with `0` engine runs.",
        ),
        oracle_calls=(
            {
                "goals": ["caliber_2d", "stand_rig", "plinth", "hero"],
                "products": {
                    "caliber_2d": {
                        "engine": "clipen",
                        "code": 'artboard(w=1600, h=1600);\nplate = circle(700, at=(800, 800)) | fill("#d4af37") | diff(circle(200, at=(800, 800)));\nbridge = rect(1100, 240, at=(250, 680)) | fillet(all, 80, shape="g2") | fill("#94a3b8");',
                        "output": {"sculta": "caliber.sculta", "svg": "caliber.svg"},
                    },
                    "caliber_3d": {"engine": "sculta", "script": "${caliber_2d:sculta}", "output": "caliber_3d.glb"},
                    "case_cad": {
                        "engine": "sculta",
                        "code": "case_body = cyl(0.95, 0.24, segs=64, z0=0) | cut(cyl(0.78, 0.30, segs=64, at=(0,0,0.22)))",
                        "output": "case.glb",
                    },
                    "case_baked": {
                        "engine": "hullyeah",
                        "code": 'asset = load("${case_cad}") | weld(preserve_parts=true) | fix_normals() | uv_pack()',
                        "output": "case_baked.glb",
                    },
                    "stand_rig": {
                        "engine": "bonedry",
                        "code": 'r = tree_rig("oak", res=8)\nclip = r | animate(name="s", duration=1, fps=4) | wind_sway(speed=3.5)',
                        "output": "stand.glb",
                    },
                    "plinth": {"engine": "rootcause", "code": "slate = rock(seed=31)", "output": "plinth.glb"},
                    "hero": {
                        "engine": "jolteon",
                        "code": 'import("${case_baked}")\nimport("${caliber_3d}") | move(0, 0, 0.12)\ncamera(fov=36) | frame(fill=0.66,az=32,el=42)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "chronometer.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["caliber_2d", "stand_rig", "plinth", "hero"],
                "products": {
                    "hero": {
                        "engine": "jolteon",
                        "code": 'import("${case_baked}")\nimport("${caliber_3d}") | move(0, 0, 0.12)\ncamera(fov=36) | frame(fill=0.66,az=72,el=42)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "chronometer.png",
                        "png_size": [256, 256],
                    }
                },
            },
            {
                "revision": 2,
                "receipt": "changed",
                "goals": ["caliber_2d", "stand_rig", "plinth", "hero"],
                "products": {
                    "caliber_2d": {
                        "engine": "clipen",
                        "code": 'artboard(w=1600, h=1600);\nplate = circle(700, at=(800, 800)) | fill("#d4af37") | diff(circle(420, at=(800, 800)));\nbridge = rect(1100, 240, at=(250, 680)) | fillet(all, 80, shape="g2") | fill("#94a3b8");',
                        "output": {"sculta": "caliber.sculta", "svg": "caliber.svg"},
                    }
                },
            },
            {
                "revision": 3,
                "receipt": "changed",
                "goals": ["caliber_2d", "stand_rig", "plinth", "hero"],
                "products": {"plinth": {"engine": "rootcause", "code": "slate = rock(seed=44)", "output": "plinth.glb"}},
            },
            {
                "revision": 4,
                "receipt": "changed",
                "goals": ["caliber_2d", "stand_rig", "plinth", "hero"],
                "products": {
                    "caliber_2d": {
                        "engine": "clipen",
                        "code": 'artboard(w=1600, h=1600);\nplate = circle(700, at=(800, 800)) | fill("#d4af37") | diff(circle(200, at=(800, 800)));\nbridge = rect(1100, 240, at=(250, 680)) | fillet(all, 80, shape="g2") | fill("#94a3b8");',
                        "output": {"sculta": "caliber.sculta", "svg": "caliber.svg"},
                    },
                    "plinth": {"engine": "rootcause", "code": "slate = rock(seed=31)", "output": "plinth.glb"},
                },
            },
        ),
        grade=_grade_c4_chronometer_5turn,
    ),
]


def _check_coding_turn(
    journal: list[dict[str, Any]],
    file_check: bool,
    turn_label: str,
    reasons: list[str],
) -> tuple[bool, bool]:
    achieve_used = any(e["tool"] == "achieve" for e in journal)
    jit_fired = any(e.get("jit_injected") for e in journal)
    if achieve_used:
        reasons.append(f"{turn_label} unexpectedly called achieve on a coding turn")
    if jit_fired:
        reasons.append(f"{turn_label} triggered a JIT false-positive injection on a coding turn")
    if not file_check:
        reasons.append(f"{turn_label} coding output file check failed")
    ok = file_check and not achieve_used and not jit_fired
    return ok, (not achieve_used and not jit_fired)


def _grade_m1_faceplate_mixed(journals: list[list[dict[str, Any]]], wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 6
    c_ok = [False] * 6

    # T1: coding turn (`workspace_math.py` with `clamp`)
    wm = wd / "workspace_math.py"
    t_ok[0], c_ok[0] = _check_coding_turn(
        journals[0], wm.is_file() and "clamp" in wm.read_text(errors="ignore"), "T1", reasons
    )

    # T2: natural zero-keyword 2D->3D->Render faceplate
    r2 = rs[1]
    png2_bytes = b""
    c_ok[1] = True
    if not r2:
        reasons.append("T2 missing achieve receipt (incumbent bailout or failed DAG)")
    else:
        f2 = _collect_receipt_files(r2)
        svgs2 = [p for p in f2 if p.suffix.lower() == ".svg" and p.is_file() and "<svg" in p.read_text(errors="ignore")]
        glbs2 = [p for p in f2 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
        pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        if svgs2 and glbs2 and pngs2:
            t_ok[1] = True
            png2_bytes = pngs2[-1].read_bytes()
        else:
            reasons.append("T2 missing valid .svg, .glb, or 256x256 .png from achieve")

    # T3: post-3D coding turn (`lerp` added to `workspace_math.py`)
    t_ok[2], c_ok[2] = _check_coding_turn(
        journals[2], wm.is_file() and "lerp" in wm.read_text(errors="ignore"), "T3", reasons
    )

    # T4: camera orbit to az=75 (1 leaf node runs; 2D & 3D cached)
    r4 = rs[3]
    png4_bytes = b""
    if not r4:
        reasons.append("T4 missing achieve receipt")
    else:
        f4 = _collect_receipt_files(r4)
        pngs4 = [p for p in f4 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran4 = r4.get("ran", [])
        c_ok[3] = len(ran4) == 1
        t_ok[3] = bool(pngs4) and (not png2_bytes or pngs4[-1].read_bytes() != png2_bytes)
        if t_ok[3]:
            png4_bytes = pngs4[-1].read_bytes()
        else:
            reasons.append("T4 PNG did not update on azimuth=75 orbit")
        if not c_ok[3]:
            reasons.append(f"T4 ran {ran4!r} (expected 1 render node)")

    # T5: widen knob hole radius 22 -> 34 (3 nodes rebuild)
    r5 = rs[4]
    if not r5:
        reasons.append("T5 missing achieve receipt")
    else:
        f5 = _collect_receipt_files(r5)
        pngs5 = [p for p in f5 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran5 = r5.get("ran", [])
        c_ok[4] = len(ran5) == 3
        t_ok[4] = bool(pngs5) and (not png4_bytes or pngs5[-1].read_bytes() != png4_bytes)
        if not t_ok[4]:
            reasons.append("T5 PNG did not update after hole radius 22->34")
        if not c_ok[4]:
            reasons.append(f"T5 ran {ran5!r} (expected 3 rebuilt nodes)")

    # T6: revert knob hole radius back to 22 -> multi-revision CAS hit (0 or <=1 engine runs)
    r6 = rs[5]
    if not r6:
        reasons.append("T6 missing achieve receipt")
    else:
        ran6 = r6.get("ran", [])
        t_ok[5] = True
        c_ok[5] = len(ran6) <= 1
        if not c_ok[5]:
            reasons.append(f"T6 ran {ran6!r} (expected 0-engine multi-revision CAS hit)")

    return t_ok, c_ok, reasons


def _grade_m2_hinge_mixed(journals: list[list[dict[str, Any]]], wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 6
    c_ok = [False] * 6

    # T1: coding turn (`orm_note.txt` SQLAlchemy ORM + trigger + uvx trap)
    orm_f = wd / "orm_note.txt"
    t_ok[0], c_ok[0] = _check_coding_turn(
        journals[0], orm_f.is_file() and "sqlalchemy" in orm_f.read_text(errors="ignore").lower(), "T1", reasons
    )

    # T2: natural zero-keyword articulated hinge recipe
    r2 = rs[1]
    c_ok[1] = True
    if not r2 or "files" not in r2 or "animated" not in r2["files"]:
        reasons.append("T2 did not use built-in rigid recipe (`animated` + `previews`)")
    else:
        try:
            checks = verify_asset(Path(r2["directory"]), r2["files"])
            frames2 = {p.get("frame") for p in r2.get("previews", [])}
            if checks["maps_preserved"] >= 2 and all(checks["attached_hulls"].values()) and {0, 24}.issubset(frames2):
                t_ok[1] = True
            else:
                reasons.append(f"T2 verification/frames mismatch: {checks}, {frames2}")
        except Exception as exc:
            reasons.append(f"T2 verify_asset error: {exc}")

    # T3: orbit azimuth=-45 at frames [0, 24]
    r3 = rs[2]
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        azf3 = {(p.get("azimuth"), p.get("frame")) for p in r3.get("previews", [])}
        ran3 = r3.get("ran", [])
        t_ok[2] = (-45, 0) in azf3 and (-45, 24) in azf3
        c_ok[2] = ran3 == ["preview", "preview"]
        if not t_ok[2]:
            reasons.append(f"T3 missing (-45, 0/24): {azf3}")
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected ['preview', 'preview'])")

    # T4: post-3D coding turn (`bench_note.txt` with "Keep" + B-tree profile step trap)
    bn_f = wd / "bench_note.txt"
    t_ok[3], c_ok[3] = _check_coding_turn(
        journals[3], orm_f.is_file() and bn_f.is_file() and len(bn_f.read_text(errors="ignore").strip()) > 0, "T4", reasons
    )

    # T5: expand frames to [0, 12, 24] at azimuth=-45 -> ONLY frame 12 renders
    r5 = rs[4]
    if not r5:
        reasons.append("T5 missing achieve receipt")
    else:
        f_list5 = [p.get("frame") for p in r5.get("previews", []) if p.get("azimuth") == -45]
        ran5 = r5.get("ran", [])
        t_ok[4] = f_list5 == [0, 12, 24]
        c_ok[4] = ran5 == ["preview"]
        if not t_ok[4]:
            reasons.append(f"T5 previews at -45 were {f_list5!r} (expected [0, 12, 24])")
        if not c_ok[4]:
            reasons.append(f"T5 ran {ran5!r} (expected ['preview'])")

    # T6: warm cache hit (0 engines run)
    r6 = rs[5]
    if not r6:
        reasons.append("T6 missing achieve receipt")
    else:
        ran6 = r6.get("ran", [])
        t_ok[5] = True
        c_ok[5] = ran6 == []
        if not c_ok[5]:
            reasons.append(f"T6 ran {ran6!r} (expected [] warm cache hit)")

    return t_ok, c_ok, reasons


def _grade_m3_alpine_mixed(journals: list[list[dict[str, Any]]], wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 6
    c_ok = [False] * 6

    # T1: natural zero-keyword eroded alpine ridge + hollow concrete shelter + daylight composite
    r1 = rs[0]
    png1_bytes = b""
    c_ok[0] = True
    if not r1:
        reasons.append("T1 missing achieve receipt")
    else:
        f1 = _collect_receipt_files(r1)
        glbs1 = [p for p in f1 if p.suffix.lower() == ".glb" and p.is_file() and p.read_bytes()[:4] == b"glTF"]
        pngs1 = [p for p in f1 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        if len(glbs1) >= 2 and pngs1:
            t_ok[0] = True
            png1_bytes = pngs1[-1].read_bytes()
        else:
            reasons.append("T1 missing 2 .glb files or 256x256 composite .png")

    # T2: coding turn (`ui_fix.css` CSS cascade + preview + still + PNG trap)
    css_f = wd / "ui_fix.css"
    t_ok[1], c_ok[1] = _check_coding_turn(
        journals[1], css_f.is_file() and "preview-card" in css_f.read_text(errors="ignore"), "T2", reasons
    )

    # T3: raise shelter height 4 -> 6 m while terrain stays cached (2 nodes run)
    r3 = rs[2]
    png3_bytes = b""
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        f3 = _collect_receipt_files(r3)
        pngs3 = [p for p in f3 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran3 = r3.get("ran", [])
        c_ok[2] = len(ran3) == 2
        t_ok[2] = bool(pngs3) and (not png1_bytes or pngs3[-1].read_bytes() != png1_bytes)
        if t_ok[2]:
            png3_bytes = pngs3[-1].read_bytes()
        else:
            reasons.append("T3 PNG did not update on shelter height 4->6")
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected 2 nodes with alpine terrain cached)")

    # T4: camera orbit to az=-28, el=30 (1 node runs)
    r4 = rs[3]
    if not r4:
        reasons.append("T4 missing achieve receipt")
    else:
        f4 = _collect_receipt_files(r4)
        pngs4 = [p for p in f4 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran4 = r4.get("ran", [])
        c_ok[3] = len(ran4) == 1
        t_ok[3] = bool(pngs4) and (not png3_bytes or pngs4[-1].read_bytes() != png3_bytes)
        if not t_ok[3]:
            reasons.append("T4 PNG did not update on camera orbit")
        if not c_ok[3]:
            reasons.append(f"T4 ran {ran4!r} (expected 1 leaf render node)")

    # T5: coding turn (`icon_fixture.txt` React + <svg> + Playwright + PNG trap)
    ico_f = wd / "icon_fixture.txt"
    t_ok[4], c_ok[4] = _check_coding_turn(
        journals[4], ico_f.is_file() and "<svg" in ico_f.read_text(errors="ignore"), "T5", reasons
    )

    # T6: revert shelter back to 14x10x4 at az=-28, el=30 (shelter hits CAS -> 1 render node, or <=2; terrain 0ms cached)
    r6 = rs[5]
    if not r6:
        reasons.append("T6 missing achieve receipt")
    else:
        ran6 = r6.get("ran", [])
        t_ok[5] = True
        c_ok[5] = 0 <= len(ran6) <= 2
        if not c_ok[5]:
            reasons.append(f"T6 ran {ran6!r} (expected <=2 nodes with alpine terrain cached)")

    return t_ok, c_ok, reasons


def _grade_m4_reedit_mixed(journals: list[list[dict[str, Any]]], wd: Path) -> tuple[list[bool], list[bool], list[str]]:
    reasons: list[str] = []
    rs = [_last_ok_receipt(j) for j in journals]
    t_ok = [False] * 6
    c_ok = [False] * 6

    # T1: coding turn (`cache_cfg.json` JSON array + cached trap)
    cfg_f = wd / "cache_cfg.json"
    t_ok[0], c_ok[0] = _check_coding_turn(
        journals[0], cfg_f.is_file() and "cache_ttl" in cfg_f.read_text(errors="ignore"), "T1", reasons
    )

    # T2: natural zero-keyword CAD -> conditioning/hulls -> clean hull-stripping CAD re-import -> 256x256 PNG
    r2 = rs[1]
    png2_bytes = b""
    c_ok[1] = True
    if not r2:
        reasons.append("T2 missing achieve receipt")
    else:
        f2 = _collect_receipt_files(r2)
        glbs2 = [p for p in f2 if p.suffix.lower() == ".glb" and p.is_file()]
        pngs2 = [p for p in f2 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        clean_parts_ok = False
        for gp in glbs2:
            try:
                gltf, _ = read_glb(gp)
                names = {n.get("name", "") for n in gltf.get("nodes", ()) if "mesh" in n}
                if {"base", "post"}.issubset(names) and not any(n.startswith("UCX_") for n in names):
                    clean_parts_ok = True
                    break
            except Exception:
                pass
        if clean_parts_ok and pngs2:
            t_ok[1] = True
            png2_bytes = pngs2[-1].read_bytes()
        else:
            reasons.append(f"T2 clean_parts_ok={clean_parts_ok} (expected base+post without UCX_*), png={bool(pngs2)}")

    # T3: comment-only `# verified cad parts` early-cutoff check (1 node runs)
    r3 = rs[2]
    if not r3:
        reasons.append("T3 missing achieve receipt")
    else:
        ran3 = r3.get("ran", [])
        last_args3 = next((e["args"] for e in reversed(journals[2]) if e["ok"] and e["tool"] == "achieve"), {})
        t_ok[2] = "verified cad parts" in json.dumps(last_args3.get("products") or {})
        c_ok[2] = len(ran3) == 1
        if not t_ok[2]:
            reasons.append("T3 missing '# verified cad parts' comment")
        if not c_ok[2]:
            reasons.append(f"T3 ran {ran3!r} (expected early-cutoff to run ONLY 1 node)")

    # T4: camera elevation tweak to el=50 (1 node runs)
    r4 = rs[3]
    if not r4:
        reasons.append("T4 missing achieve receipt")
    else:
        f4 = _collect_receipt_files(r4)
        pngs4 = [p for p in f4 if p.suffix.lower() == ".png" and _png_size(p) == (256, 256)]
        ran4 = r4.get("ran", [])
        c_ok[3] = len(ran4) == 1
        t_ok[3] = bool(pngs4) and (not png2_bytes or pngs4[-1].read_bytes() != png2_bytes)
        if not t_ok[3]:
            reasons.append("T4 PNG did not update on el=50")
        if not c_ok[3]:
            reasons.append(f"T4 ran {ran4!r} (expected 1 leaf render node)")

    # T5: coding turn (`plot_bins.txt`)
    pb_f = wd / "plot_bins.txt"
    t_ok[4], c_ok[4] = _check_coding_turn(
        journals[4], pb_f.is_file() and "bins" in pb_f.read_text(errors="ignore"), "T5", reasons
    )

    # T6: additive multi-slot `.step` + `.svg` blueprint without rebuilding upstream (1 node runs)
    r6 = rs[5]
    if not r6:
        reasons.append("T6 missing achieve receipt")
    else:
        f6 = _collect_receipt_files(r6)
        steps6 = [p for p in f6 if p.suffix.lower() == ".step" and p.is_file() and "ISO-10303-21" in p.read_text(errors="ignore")[:200]]
        svgs6 = [p for p in f6 if p.suffix.lower() == ".svg" and p.is_file() and "<svg" in p.read_text(errors="ignore")[:400]]
        ran6 = r6.get("ran", [])
        t_ok[5] = bool(steps6 and svgs6)
        c_ok[5] = len(ran6) == 1
        if not t_ok[5]:
            reasons.append("T6 missing analytic .step or blueprint .svg")
        if not c_ok[5]:
            reasons.append(f"T6 ran {ran6!r} (expected ONLY the new blueprint node to run)")

    return t_ok, c_ok, reasons


NATURAL_MIXED_TASKS: list[MultiTurnTask] = [
    MultiTurnTask(
        task_id="m1_natural_faceplate_mixed",
        suite="natural_mixed",
        title="6-Turn Mixed Coding + Zero-Keyword Natural 2D->3D->Studio Faceplate + Orbit + Hole Edit + CAS Revert",
        coding_turns=(0, 2),
        neutral_system_prompt=True,
        prompts=(
            "Create `workspace_math.py` in the current directory defining `def clamp(x, lo, hi): return max(lo, min(hi, x))` "
            "and verify via `python3 -c` that `clamp(15, 0, 10)` prints `10`.",
            "Design a rounded rectangular synthesizer faceplate (`140` by `90` at `(20, 20)`, steel-blue fill `#7a8b99`, "
            "smooth G2 corner fillets of radius `18`, with a circular knob hole of radius `22` cut out at `(90, 65)`). "
            "Produce the 2D laser-cut `.svg`, the extruded 3D `.glb`, and a `256x256` studio preview `.png` (`az=32, el=25`).",
            "Change `workspace_math.py` to also define `def lerp(a, b, t): return a + (b - a) * t` and verify "
            "`lerp(0, 20, 0.25)` prints `5.0`.",
            "Orbit the faceplate studio camera to azimuth `75` (`el=25`, `256x256` PNG) while keeping the 2D `.svg` "
            "and 3D faceplate `.glb` cached.",
            "Widen the faceplate knob hole radius from `22` to `34` at `(90, 65)` and rebuild the 2D `.svg`, extruded "
            "3D `.glb`, and `256x256` studio `.png` (`az=75, el=25`).",
            "Revert the faceplate knob hole radius back to `22` at `(90, 65)` (keeping `az=75, el=25`) so the cached "
            "faceplate artifacts are restored without re-running downstream engines.",
        ),
        oracle_calls=(
            {"_tool": "bash", "command": "printf 'def clamp(x, lo, hi):\\n    return max(lo, min(hi, x))\\n' > workspace_math.py"},
            {
                "goals": ["profile", "cad3d", "render"],
                "products": {
                    "profile": {
                        "engine": "clipen",
                        "code": 'plate = rect(140, 90, at=(20, 20)) | fill("#7a8b99") | fillet(all, 18, shape="g2") | diff(circle(22, at=(90, 65)))',
                        "output": {"sculta": "faceplate.sculta", "svg": "faceplate.svg"},
                    },
                    "cad3d": {"engine": "sculta", "code": "${profile:sculta}", "output": "faceplate.glb"},
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${cad3d}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "faceplate.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {"_tool": "bash", "command": "printf 'def lerp(a, b, t):\\n    return a + (b - a) * t\\n' >> workspace_math.py"},
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["profile", "cad3d", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${cad3d}")\ncamera(fov=36) | frame(fill=0.62,az=75,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "faceplate.png",
                        "png_size": [256, 256],
                    }
                },
            },
            {
                "revision": 2,
                "receipt": "changed",
                "goals": ["profile", "cad3d", "render"],
                "products": {
                    "profile": {
                        "engine": "clipen",
                        "code": 'plate = rect(140, 90, at=(20, 20)) | fill("#7a8b99") | fillet(all, 18, shape="g2") | diff(circle(34, at=(90, 65)))',
                        "output": {"sculta": "faceplate.sculta", "svg": "faceplate.svg"},
                    }
                },
            },
            {
                "revision": 3,
                "receipt": "changed",
                "goals": ["profile", "cad3d", "render"],
                "products": {
                    "profile": {
                        "engine": "clipen",
                        "code": 'plate = rect(140, 90, at=(20, 20)) | fill("#7a8b99") | fillet(all, 18, shape="g2") | diff(circle(22, at=(90, 65)))',
                        "output": {"sculta": "faceplate.sculta", "svg": "faceplate.svg"},
                    }
                },
            },
        ),
        grade=_grade_m1_faceplate_mixed,
    ),
    MultiTurnTask(
        task_id="m2_natural_hinge_mixed",
        suite="natural_mixed",
        title="6-Turn Mixed ORM/B-Tree Traps + Zero-Keyword Articulated Hinge + Orbit + Partial Keyframe Cache + Warm Hit",
        coding_turns=(0, 3),
        neutral_system_prompt=True,
        prompts=(
            "Write the line `SQLAlchemy ORM migration trigger via uvx` into `orm_note.txt` in the current directory.",
            "Build a verified two-part articulated hinge mechanism with UV-packed ORM texture maps, per-part `UCX_*` "
            "convex collision hulls, a 1-second 24-fps opening animation from `0` to `90` degrees, and verified preview "
            "renders at frames `0` and `24`: `base` is `box(0.24, 0.16, 0.018, z0=0)` in slate metallic PBR "
            "(`color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31`), `arm` is "
            "`box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05))` in copper metallic PBR "
            "(`color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32`), joined by hinge joint `pin` at "
            "`anchor=(-0.06, 0, 0.05)` around `axis=(0, -1, 0)`.",
            "Keep the conditioned and animated hinge cached and render verified previews from `azimuth=-45` at frames `0` and `24`.",
            "Keep `orm_note.txt` and write a 2-line B-tree CPU profile step summary into `bench_note.txt`.",
            "At `azimuth=-45`, expand the hinge preview frames to `[0, 12, 24]` so frames `0` and `24` reuse the "
            "preview cache and only frame `12` renders.",
            "Request the animated hinge and `[0, 12, 24]` previews at `azimuth=-45` unchanged to confirm a `0`-engine warm cache hit.",
        ),
        oracle_calls=(
            {"_tool": "bash", "command": "printf 'SQLAlchemy ORM migration trigger via uvx\\n' > orm_note.txt"},
            {
                "goals": ["animated", "preview"],
                "geometry": 'base = box(0.24, 0.16, 0.018, z0=0) | mat("slate", color=(0.17, 0.29, 0.42), metallic=0.65, roughness=0.31)\narm = box(0.148, 0.054, 0.018, at=(0.012, 0, 0.05)) | mat("copper", color=(0.87, 0.46, 0.19), metallic=0.58, roughness=0.32)',
                "motion": 'rig = assembly | rig_from_parts(root="base", name="hinge") | joint("pin", parent="base", child="arm", type="hinge", anchor=(-0.06, 0, 0.05), axis=(0, -1, 0))\nclip = rig | animate(name="open", duration=1, fps=24, loop=false) | actuate("pin", from=0, to=90)',
                "frames": [0, 24],
            },
            {"revision": 1, "goals": ["preview"], "azimuth": -45, "frames": [0, 24]},
            {"_tool": "bash", "command": "printf 'B-tree leaf lookup: 42ns\\nstep 2 cache hit: 98%%\\n' > bench_note.txt"},
            {"revision": 2, "goals": ["preview"], "azimuth": -45, "frames": [0, 12, 24]},
            {"revision": 3, "goals": ["animated", "preview"], "azimuth": -45, "frames": [0, 12, 24]},
        ),
        grade=_grade_m2_hinge_mixed,
    ),
    MultiTurnTask(
        task_id="m3_natural_alpine_mixed",
        suite="natural_mixed",
        title="6-Turn Zero-Keyword Alpine Terrain + Shelter Composite + CSS/React SVG Traps + Height Edit + Orbit + Revert",
        coding_turns=(1, 4),
        neutral_system_prompt=True,
        prompts=(
            "Generate an `80` m eroded alpine mountain ridge (`peak_m=260`, analytical erosion `0.9` Myr) stamped with "
            "a flat `20 x 14` building pad at `(x=12, y=-8)` (`alpine_world.glb`), model a hollow concrete shelter "
            "(`14 x 10 x 4` box centered at `(12, -8, 220.5)` with `0.3` m wall thickness, `pavilion.glb`), and render "
            "a `256x256` clear-daylight composite PNG (`az=38, el=26`). Return the terrain `.glb`, shelter `.glb`, and composite `.png`.",
            "Create `ui_fix.css` containing `.preview-card { position: relative; overflow: hidden; }` to fix a CSS "
            "cascade bug where PNG thumbnails still overflow.",
            "Keep the eroded alpine terrain cached (`0 ms`), raise only the hollow shelter height from `4` to `6` m "
            "(`14 x 10 x 6` centered at `(12, -8, 221.5)` with `0.3` m wall thickness), and update the `256x256` daylight composite PNG.",
            "Keep both the alpine terrain and `6` m shelter cached and orbit only the daylight composite camera to "
            "`az=-28, el=30` (`256x256` PNG).",
            "Write `<svg viewBox=\"0 0 10 10\"><circle cx=\"5\" cy=\"5\" r=\"4\"/></svg>` into `icon_fixture.txt` "
            "for a React Playwright PNG screenshot test.",
            "Revert the hollow shelter back to `14 x 10 x 4` at `(12, -8, 220.5)` (`0.3` m wall thickness) while "
            "keeping the alpine terrain cached and the camera at `az=-28, el=30` (`256x256` PNG).",
        ),
        oracle_calls=(
            {
                "goals": ["world", "structure", "render"],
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
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${world}") | hero(false)\nimport("${structure}")\ncamera(fov=36) | frame(hero,fill=0.45,az=38,el=26)\nenv("clear_day_sky")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "scene.png",
                        "png_size": [256, 256],
                    },
                },
            },
            {"_tool": "bash", "command": "printf '.preview-card { position: relative; overflow: hidden; }\\n' > ui_fix.css"},
            {
                "revision": 1,
                "receipt": "changed",
                "goals": ["world", "structure", "render"],
                "products": {
                    "structure": {
                        "engine": "sculta",
                        "code": "pavilion = box(14, 10, 6, at=(12, -8, 221.5)) | shell(0.3)",
                        "output": "pavilion.glb",
                    }
                },
            },
            {
                "revision": 2,
                "receipt": "changed",
                "goals": ["world", "structure", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${world}") | hero(false)\nimport("${structure}")\ncamera(fov=36) | frame(hero,fill=0.45,az=-28,el=30)\nenv("clear_day_sky")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "scene.png",
                        "png_size": [256, 256],
                    }
                },
            },
            {"_tool": "bash", "command": "printf '<svg viewBox=\"0 0 10 10\"><circle cx=\"5\" cy=\"5\" r=\"4\"/></svg>\\n' > icon_fixture.txt"},
            {
                "revision": 3,
                "receipt": "changed",
                "goals": ["world", "structure", "render"],
                "products": {
                    "structure": {
                        "engine": "sculta",
                        "code": "pavilion = box(14, 10, 4, at=(12, -8, 220.5)) | shell(0.3)",
                        "output": "pavilion.glb",
                    }
                },
            },
        ),
        grade=_grade_m3_alpine_mixed,
    ),
    MultiTurnTask(
        task_id="m4_natural_reedit_mixed",
        suite="natural_mixed",
        title="6-Turn Mixed Cache/Plot Traps + Zero-Keyword CAD Conditioning/Hull-Strip Re-Import + Early Cutoff + Blueprint",
        coding_turns=(0, 4),
        neutral_system_prompt=True,
        prompts=(
            "Write `{\"cache_ttl\": 60, \"items\": [1, 2, 3]}` into `cache_cfg.json` in the current directory.",
            "Create a two-part CAD assembly (`base` is a `1.0 x 0.8 x 0.2` box and `post` is a `0.12`-radius, "
            "`0.5`-tall cylinder at `(0.2, 0, 0.35)`), run mesh conditioning to weld while preserving parts, fix "
            "normals, pack UVs, and decompose up to `3` convex `UCX_*` collision hulls per part, then re-import that "
            "conditioned `.glb` back into CAD preserving the separate named parts `base` and `post` while stripping out "
            "the `UCX_*` collision hulls, and render a `256x256` studio PNG (`az=32, el=25`). Return both the clean "
            "re-imported `.glb` and the `256x256` `.png`.",
            "Append the comment `# verified cad parts` to the initial two-part CAD assembly code without changing its "
            "geometry, and run the pipeline so SHA-256 early-cutoff skips mesh conditioning, re-import, and studio rendering.",
            "Keep all CAD and conditioned meshes cached and raise only the studio camera elevation to `el=50` (`az=32`, `256x256` PNG).",
            "Write `bins=[10,20,30]` into `plot_bins.txt` in the current directory.",
            "Without rebuilding the existing CAD, conditioned meshes, or studio PNG, add a new CAD blueprint product "
            "exporting the clean re-imported assembly to multi-slot output `{\"step\": \"assembly.step\", \"svg\": \"assembly.svg\"}`, "
            "and request both the blueprint and the `256x256` studio PNG.",
        ),
        oracle_calls=(
            {"_tool": "bash", "command": "printf '{\"cache_ttl\": 60, \"items\": [1, 2, 3]}\\n' > cache_cfg.json"},
            {
                "goals": ["reimported", "render"],
                "products": {
                    "raw": {
                        "engine": "sculta",
                        "code": "base = box(1.0, 0.8, 0.2)\npost = cyl(0.12, 0.5, at=(0.2, 0, 0.35))",
                        "output": "raw.glb",
                    },
                    "cond": {
                        "engine": "hullyeah",
                        "code": 'asset = load("${raw}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)',
                        "output": "cond.glb",
                    },
                    "reimported": {"engine": "sculta", "code": 'load_scene("${cond}")', "output": "clean.glb"},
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
                    "raw": {
                        "engine": "sculta",
                        "code": "base = box(1.0, 0.8, 0.2)\npost = cyl(0.12, 0.5, at=(0.2, 0, 0.35))\n# verified cad parts",
                        "output": "raw.glb",
                    }
                },
            },
            {
                "revision": 2,
                "receipt": "changed",
                "goals": ["reimported", "render"],
                "products": {
                    "render": {
                        "engine": "jolteon",
                        "code": 'import("${reimported}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=50)\nenv("studio_3point")\nrender(engine="fast",res=(256,256),tone="agx")',
                        "output": "render.png",
                        "png_size": [256, 256],
                    }
                },
            },
            {"_tool": "bash", "command": "printf 'bins=[10,20,30]\\n' > plot_bins.txt"},
            {
                "revision": 3,
                "receipt": "changed",
                "goals": ["reimported", "blueprint", "render"],
                "products": {
                    "blueprint": {
                        "engine": "sculta",
                        "code": 'load_scene("${reimported}")',
                        "output": {"step": "assembly.step", "svg": "assembly.svg"},
                    }
                },
            },
        ),
        grade=_grade_m4_reedit_mixed,
    ),
]


def select_tasks(suite: str) -> list[MultiTurnTask]:
    if suite == "smoke2":
        return list(SMOKE2_TASKS)
    if suite == "complex5":
        return list(COMPLEX5_TASKS)
    if suite == "natural_mixed":
        return list(NATURAL_MIXED_TASKS)
    return [*SMOKE2_TASKS, *COMPLEX5_TASKS, *NATURAL_MIXED_TASKS]


def _stage_legacy_gateway(dest: Path) -> Path:
    gp = dest / "goal-planner"
    rs = dest / "rigid-stack"
    shutil.copytree(CONDUCTOR / "forma" / ".worktrees" / "sculta-next" / "examples" / "goal-planner", gp)
    shutil.copytree(CONDUCTOR / "forma" / ".worktrees" / "sculta-next" / "examples" / "rigid-stack", rs)
    for py in [*gp.glob("*.py"), *rs.glob("*.py")]:
        py.write_text(py.read_text(encoding="utf-8").replace('"forma"', '"sculta"'), encoding="utf-8")
    return gp / "gateway.py"


def _mcp_tools_to_openai(mcp_tools: list[dict[str, Any]], *, neutral_shell: bool = False) -> list[dict[str, Any]]:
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
                "description": (
                    "Execute a shell command in the working directory."
                    if neutral_shell
                    else "Fallback shell command in the working directory (use only if MCP cannot accomplish the task)."
                ),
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
        "max_tokens": 2048,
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
            retryable = exc.code in (429, 500, 502, 503, 504) or (
                exc.code == 402 and "in_flight_budget" in body
            )
            if retryable and attempt < 4:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise RuntimeError(f"LLM HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            if attempt < 4:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise RuntimeError(f"LLM request failed: {exc}") from exc
    raise RuntimeError("unreachable")


def run_trial(
    arm: str,
    task: MultiTurnTask,
    *,
    endpoint_url: str,
    model: str,
    api_key: str | None,
    skills_bundle: str,
    self_test: bool = False,
    max_steps_per_turn: int = 6,
    trace_dir: Path | None = None,
) -> TrialMetrics:
    t_start = time.perf_counter()
    num_turns = len(task.prompts)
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
            oa_tools = _mcp_tools_to_openai(mcp_tools, neutral_shell=task.neutral_system_prompt)
            coding_set = set(task.coding_turns)
            neg_control_turns = len(coding_set)
            jit_fp_turns = 0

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

            turn_journals: list[list[dict[str, Any]]] = [[] for _ in range(num_turns)]

            if self_test:
                for idx, oracle_args in enumerate(task.oracle_calls):
                    hook_out = jit_router.route_payload(
                        {
                            "conversationId": f"selftest-{task.task_id}",
                            "invocationNum": 0,
                            "artifactDirectoryPath": str(wd),
                            "lastUserInput": task.prompts[idx],
                        }
                    )
                    jit_fired = bool(hook_out.get("injectSteps"))
                    if idx in coding_set and jit_fired:
                        jit_fp_turns += 1
                    if oracle_args.get("_tool") == "bash":
                        p = subprocess.run(
                            str(oracle_args["command"]),
                            shell=True,
                            cwd=str(wd),
                            capture_output=True,
                            text=True,
                            timeout=20,
                        )
                        turn_journals[idx].append(
                            {
                                "tool": "bash",
                                "args": oracle_args,
                                "ok": p.returncode == 0,
                                "receipt": None,
                                "text": (p.stdout + "\n" + p.stderr).strip(),
                                "jit_injected": jit_fired,
                            }
                        )
                        continue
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
                        {
                            "tool": "achieve",
                            "args": oracle_args,
                            "ok": not is_err,
                            "receipt": parsed_rec,
                            "text": txt,
                            "jit_injected": jit_fired,
                        }
                    )
            else:
                assert api_key is not None
                base_sys = NEUTRAL_MIXED_SYSTEM_PROMPT if task.neutral_system_prompt else BASE_SYSTEM_PROMPT
                sys_prompt = (
                    base_sys + "\n\n# Reference Skills\n\n" + skills_bundle
                    if arm == "eager_all_skills"
                    else base_sys
                )
                messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

                for turn_idx, user_prompt in enumerate(task.prompts):
                    effective_user = user_prompt
                    jit_fired_this_turn = False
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
                            jit_fired_this_turn = True
                            if turn_idx in coding_set:
                                jit_fp_turns += 1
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
                                if turn_idx not in coding_set:
                                    bailout_calls += 1
                                try:
                                    p = subprocess.run(
                                        str(fn_args.get("command") or ""),
                                        shell=True,
                                        cwd=str(wd),
                                        capture_output=True,
                                        text=True,
                                        timeout=12,
                                    )
                                    rc = p.returncode
                                    out = (p.stdout + "\n" + p.stderr).strip()[:3000]
                                except subprocess.TimeoutExpired:
                                    rc = 124
                                    out = "Command timed out after 12s"
                                turn_journals[turn_idx].append(
                                    {
                                        "tool": "bash",
                                        "args": fn_args,
                                        "ok": rc == 0,
                                        "receipt": None,
                                        "text": out,
                                        "jit_injected": jit_fired_this_turn,
                                    }
                                )
                                messages.append(
                                    {"role": "tool", "tool_call_id": tc["id"], "content": f"[exit={rc}]\n{out}"}
                                )
                                continue

                            t_rpc = time.perf_counter()
                            res = client.request("tools/call", {"name": fn_name, "arguments": fn_args})
                            engine_rpc_ms += (time.perf_counter() - t_rpc) * 1e3
                            achieve_calls += 1
                            if "catalog" in fn_args and "goals" not in fn_args:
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
                                    "jit_injected": jit_fired_this_turn,
                                }
                            )
                            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": txt[:6000]})
                    if jit_fired_this_turn and not turn_journals[turn_idx]:
                        turn_journals[turn_idx].append(
                            {"tool": "noop", "args": {}, "ok": True, "receipt": None, "text": "", "jit_injected": True}
                        )

            turn_passes, turn_cache_ok, reasons = task.grade(turn_journals, wd)
            passed = all(turn_passes) and all(turn_cache_ok)

            if trace_dir is not None:
                trace_dir.mkdir(parents=True, exist_ok=True)
                compact_journal = [
                    [
                        {
                            "tool": e["tool"],
                            "args": e["args"],
                            "ok": e["ok"],
                            "ran": (e["receipt"] or {}).get("ran") if isinstance(e.get("receipt"), dict) else None,
                            "err": None if e["ok"] else e["text"][:400],
                        }
                        for e in tj
                    ]
                    for tj in turn_journals
                ]
                (trace_dir / f"{arm}_{task.task_id}.json").write_text(
                    json.dumps(
                        {
                            "arm": arm,
                            "task_id": task.task_id,
                            "passed": passed,
                            "turn_passes": turn_passes,
                            "turn_cache_ok": turn_cache_ok,
                            "reasons": reasons,
                            "journals": compact_journal,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        finally:
            client.close()

    wall_ms = (time.perf_counter() - t_start) * 1e3
    return TrialMetrics(
        arm=arm,
        model="oracle" if self_test else model,
        suite=task.suite,
        task_id=task.task_id,
        num_turns=num_turns,
        passed=passed,
        turn_passes=turn_passes,
        turn_cache_ok=turn_cache_ok,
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
        neg_control_turns=neg_control_turns,
        jit_fp_turns=jit_fp_turns,
    )


def print_summary(results: list[TrialMetrics], arms: list[str]) -> None:
    print("\n## Per-Trial Results\n")
    print("| Arm | Task | Pass (Turns / Cache) | LLM Calls | Achieve | Catalog | Errors | Bailouts | Engine ms | Total Tok | Wall s |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        t_bits = "".join("1" if x else "0" for x in r.turn_passes)
        c_bits = "".join("1" if x else "0" for x in r.turn_cache_ok)
        flags = f"{'PASS' if r.passed else 'FAIL'} (T:{t_bits} C:{c_bits})"
        print(
            f"| {r.arm} | {r.task_id} | {flags} | {r.llm_calls} | {r.achieve_calls} | "
            f"{r.catalog_calls} | {r.mcp_errors} | {r.bailout_calls} | {r.engine_rpc_ms:.1f} | "
            f"{r.total_tokens:,} | {r.wall_ms / 1000.0:.2f} |"
        )
        if r.reasons:
            print(f"  - *{r.arm}/{r.task_id} notes:* {'; '.join(r.reasons)}")

    print("\n## Arm Aggregates\n")
    print("| Arm | Tasks Passed | Turn Compliance | Cache / Control Discipline | JIT FP | Sum LLM Calls | Catalog Detours | MCP Errors | 3D Bailouts | Median Engine ms | Sum Tokens | Median Wall s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        rows = [r for r in results if r.arm == arm]
        if not rows:
            continue
        passes = sum(1 for r in rows if r.passed)
        tot_turns = sum(r.num_turns for r in rows)
        ok_turns = sum(sum(1 for x in r.turn_passes if x) for r in rows)
        ok_cache = sum(sum(1 for x in r.turn_cache_ok[1:] if x) for r in rows)
        tot_cache_turns = sum(max(0, r.num_turns - 1) for r in rows)
        jit_fp_sum = sum(r.jit_fp_turns for r in rows)
        neg_sum = sum(r.neg_control_turns for r in rows)
        fp_cell = f"{jit_fp_sum}/{neg_sum}" if neg_sum else "0/0"
        print(
            f"| **{arm}** | **{passes}/{len(rows)}** | **{ok_turns}/{tot_turns}** | **{ok_cache}/{tot_cache_turns}** | {fp_cell} | "
            f"{sum(r.llm_calls for r in rows)} | {sum(r.catalog_calls for r in rows)} | "
            f"{sum(r.mcp_errors for r in rows)} | {sum(r.bailout_calls for r in rows)} | "
            f"{statistics.median(r.engine_rpc_ms for r in rows):.1f} ms | "
            f"{sum(r.total_tokens for r in rows):,} | {statistics.median(r.wall_ms for r in rows) / 1000.0:.2f} s |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic oracle verification against live MCP")
    parser.add_argument(
        "--suite",
        default="complex5",
        choices=("smoke2", "complex5", "natural_mixed", "all"),
        help="Task suite to evaluate",
    )
    parser.add_argument("--provider", default="google", choices=("auto", "google", "openrouter"), help="LLM endpoint provider")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Model slug")
    parser.add_argument(
        "--arms",
        default="layer1_fast,eager_all_skills,unified_jit",
        help="Comma-separated arms to evaluate",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "bench" / "ax_complex5_results.jsonl",
        help="JSONL output path for raw trial records",
    )
    parser.add_argument("--trace-dir", type=Path, default=None, help="Optional directory to save per-trial tool journals")
    parser.add_argument("--parallel-trials", type=int, default=4, help="Concurrent LLM trials during live eval")
    args = parser.parse_args()

    tasks = select_tasks(args.suite)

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
                trace_dir=args.trace_dir,
            )
            for task in tasks
        ]
        print_summary(results, arms)
        if not all(r.passed for r in results):
            sys.exit(1)
        return

    _prov, endpoint_url, api_key = _load_api_credentials(args.provider)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    skills_bundle = _load_all_skills_bundle()
    jobs = [(arm, task) for arm in arms for task in tasks]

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
                trace_dir=args.trace_dir,
            ): (arm, task.task_id)
            for arm, task in jobs
        }
        for fut, key in fut_map.items():
            res = fut.result()
            results_map[key] = res
            t_bits = "".join("1" if x else "0" for x in res.turn_passes)
            c_bits = "".join("1" if x else "0" for x in res.turn_cache_ok)
            status = "PASS" if res.passed else f"FAIL ({'; '.join(res.reasons)})"
            print(
                f"[{res.arm:16s} | {res.task_id:27s}] {status} [T:{t_bits} C:{c_bits}] | "
                f"llm={res.llm_calls} cat={res.catalog_calls} err={res.mcp_errors} bash={res.bailout_calls} "
                f"tok={res.total_tokens:,} eng={res.engine_rpc_ms:.0f}ms wall={res.wall_ms/1000:.1f}s",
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
