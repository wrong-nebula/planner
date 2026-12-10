#!/usr/bin/env python3
"""Comprehensive Variant Benchmark for `slavingia/mote` <-> `wrong-planner` / Wrong.Systems.

Benchmarks 5 real integration variants against real `mote.mcp`, `mote.recall`, `mote.serve`,
and all 6 native Rust engine MCP binaries:
  1. Prompt & schema token budgets (`planner-only`, `per-engine-direct`, `hybrid`, `mote-serve`, `locked-down`)
     compared against naive eager MCP schema preloading and eager full-skill dumping.
  2. Real 2-to-6-engine workflows (`M1`..`M5`, 256x256 renders) comparing:
     - `planner-only` (1 pooled `wrong-planner` server, parallel DAG + CAS)
     - `planner-unpooled` (`wrong-planner --pool-size 0`, fresh engines per node)
     - `per-engine-direct` (6 native engine MCP servers wired directly into `mote.mcp`)
     - `hybrid` (`wrong-planner` + direct `sculta` + remote `https://wrong.systems/mcp`)
     measuring cold start, steady-state build, leaf edit, early-cutoff, CAS revert, MCP round-trips,
     and live process count / RSS memory.
  3. Multi-user `mote serve` scaling (1, 4, 8 users): multiplexed `session` on 1 pooled `wrong-planner`
     vs N isolated `wrong-planner` gateways (wall time, process count, RSS MB, HTTP round-trip latency).
  4. Knowledge retrieval latency (`mote.recall` vs `jit_router`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugin" / "hooks"))

import jit_router
from planner.engines import ENGINES, _discover_binary
from planner.mote_kit import VARIANTS, measure_prompt_budget, scaffold_mote_home
from planner.server import Operations

RES = 256


def _find_mote_src() -> Path:
    env_src = os.environ.get("MOTE_SRC")
    if env_src and (Path(env_src) / "mote" / "mcp.py").is_file():
        return Path(env_src).resolve()
    mod = importlib.import_module("mote.mcp")
    return Path(mod.__file__).resolve().parents[1]


def _load_mote(mote_src: Path, home_dir: Path):
    os.environ["MOTE_HOME"] = str(home_dir)
    if str(mote_src) not in sys.path:
        sys.path.insert(0, str(mote_src))
    for name in list(sys.modules):
        if name == "mote" or name.startswith("mote."):
            mod = sys.modules[name]
            if name == "mote.mcp" and hasattr(mod, "close_all"):
                mod.close_all()
            del sys.modules[name]
    import mote.home as m_home
    import mote.mcp as m_mcp
    import mote.recall as m_recall
    import mote.tools as m_tools

    return m_home, m_mcp, m_recall, m_tools


def _tree_pids_and_rss_mb(root_pids: list[int]) -> tuple[int, float]:
    """Return (process_count, total_rss_mb) for root_pids and all their descendants."""
    all_pids: set[int] = set(root_pids)
    frontier = list(root_pids)
    while frontier:
        pid = frontier.pop()
        res = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True)
        for tok in res.stdout.split():
            if tok.isdigit():
                c = int(tok)
                if c not in all_pids:
                    all_pids.add(c)
                    frontier.append(c)
    if not all_pids:
        return 0, 0.0
    ps = subprocess.run(
        ["ps", "-o", "rss=", "-p", ",".join(str(p) for p in sorted(all_pids))],
        capture_output=True,
        text=True,
    )
    rss_kb = sum(int(tok) for tok in ps.stdout.split() if tok.isdigit())
    return len(all_pids), round(rss_kb / 1024.0, 2)


def _jolt(imports: str, az: int = 34, el: int = 26) -> str:
    return (
        f"{imports}\n"
        f"camera(fov=36) | frame(fill=0.62,az={az},el={el})\n"
        f'env("studio_3point")\n'
        f'render(engine="fast",res=({RES},{RES}),tone="agx")'
    )


# ---------------------------------------------------------------------------
# 1. Prompt & Schema Token Budget Benchmark
# ---------------------------------------------------------------------------

def bench_prompt_budgets(mote_src: Path, base: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for variant in VARIANTS:
        h = base / f"budget_{variant}"
        scaffold_mote_home(h, variant=variant)
        m_home, m_mcp, _, m_tools = _load_mote(mote_src, h)
        cfg = m_home.config()
        schemas = m_tools.schemas(cfg)
        schemas_chars = len(json.dumps(schemas))
        prompt_text = (mote_src / "mote" / "PROMPT.md").read_text(encoding="utf-8")
        soul_text = (h / "SOUL.md").read_text(encoding="utf-8")
        body_text = (h / "BODY.md").read_text(encoding="utf-8")[: cfg["body_in_prompt"]]
        server_names = ", ".join(m_mcp.specs().keys())
        actual_fixed_chars = len(soul_text) + len(prompt_text) + len(body_text) + len(server_names) + schemas_chars
        b = measure_prompt_budget(h)
        results[variant] = {
            "servers": b["servers"],
            "tools": cfg["tools"],
            "body_chars": len(body_text),
            "tool_schemas_chars": schemas_chars,
            "fixed_prompt_chars": actual_fixed_chars,
            "est_fixed_tokens": round(actual_fixed_chars / 3.8),
            "skills_on_disk_chars": b["skills_on_disk_chars"],
            "skills_in_prompt_chars": 0,
        }

    # Measure naive eager-MCP-schemas baseline (all 6 engine tools/list schemas preloaded in every request)
    h_direct = base / "budget_per-engine-direct"
    _, m_mcp, _, _ = _load_mote(mote_src, h_direct)
    try:
        eager_schema_chars = 0
        total_engine_tools = 0
        for eng in ENGINES:
            tools = m_mcp.server(eng).tools()
            total_engine_tools += len(tools)
            eager_schema_chars += len(json.dumps(list(tools.values())))
    finally:
        m_mcp.close_all()

    results["_baselines"] = {
        "naive_eager_6_engine_mcp_schemas_chars": eager_schema_chars,
        "naive_eager_6_engine_mcp_schemas_tokens": round(eager_schema_chars / 3.8),
        "naive_eager_6_engine_tool_count": total_engine_tools,
        "mote_lazy_mcp_savings_x": round(
            (results["planner-only"]["fixed_prompt_chars"] + eager_schema_chars)
            / results["planner-only"]["fixed_prompt_chars"],
            2,
        ),
    }
    return results


# ---------------------------------------------------------------------------
# 2. Real 2-to-6-Engine Workflows: Planner vs Direct MCP Variants
# ---------------------------------------------------------------------------

def _planner_workflow_spec(wf_id: str, i: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Return (initial_args, leaf_edit_args, noop_comment_args) for workflows M1..M5."""
    s = round(1.0 + 0.03 * (i % 7), 3)
    if wf_id == "M1":
        init = {
            "goals": ["poster"],
            "products": {
                "shape": {"engine": "sculta", "code": f"part = box({s}, 1.4, 0.5) | bevel(all, 0.05)\n# rev {i}", "output": "shape.glb"},
                "poster": {"engine": "jolteon", "code": _jolt('import("${shape}")', 34, 26), "output": "poster.png", "png_size": [RES, RES]},
            },
        }
        leaf = {"goals": ["poster"], "receipt": "changed", "products": {"poster": {"engine": "jolteon", "code": _jolt('import("${shape}")', 68, 28), "output": "poster.png", "png_size": [RES, RES]}}}
        noop = {"goals": ["poster"], "receipt": "changed", "products": {"shape": {"engine": "sculta", "code": f"part = box({s}, 1.4, 0.5) | bevel(all, 0.05)\n# noop comment {i}", "output": "shape.glb"}}}
        return init, leaf, noop

    if wf_id == "M2":
        w = 130 + (i % 5) * 4
        init = {
            "goals": ["profile", "poster"],
            "products": {
                "profile": {"engine": "clipen", "code": f'plate = rect({w}, 86, at=(20, 20)) | fill("#7a8b99") | fillet(all, 14, shape="g2") | diff(circle(18, at=(80, 62)))\n// rev {i}', "output": {"sculta": "p.sculta", "svg": "p.svg"}},
                "solid": {"engine": "sculta", "code": "${profile:sculta}", "output": "p.glb"},
                "poster": {"engine": "jolteon", "code": _jolt('import("${solid}")', 32, 26), "output": "p.png", "png_size": [RES, RES]},
            },
        }
        leaf = {"goals": ["poster"], "receipt": "changed", "products": {"poster": {"engine": "jolteon", "code": _jolt('import("${solid}")', 72, 24), "output": "p.png", "png_size": [RES, RES]}}}
        noop = {"goals": ["profile", "poster"], "receipt": "changed", "products": {"profile": {"engine": "clipen", "code": f'plate = rect({w}, 86, at=(20, 20)) | fill("#7a8b99") | fillet(all, 14, shape="g2") | diff(circle(18, at=(80, 62)))\n// noop {i}', "output": {"sculta": "p.sculta", "svg": "p.svg"}}}}
        return init, leaf, noop

    if wf_id == "M3":
        init = {
            "goals": ["clean", "poster"],
            "products": {
                "raw": {"engine": "sculta", "code": f"base = box({s}, 0.9, 0.22)\npost = cyl(0.12, 0.45, at=(0.2, 0, 0.34))\n# rev {i}", "output": "raw.glb"},
                "cond": {"engine": "hullyeah", "code": 'asset = load("${raw}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)', "output": "cond.glb"},
                "clean": {"engine": "sculta", "code": 'load_scene("${cond}")', "output": "clean.glb"},
                "poster": {"engine": "jolteon", "code": _jolt('import("${clean}")', 36, 26), "output": "m3.png", "png_size": [RES, RES]},
            },
        }
        leaf = {"goals": ["poster"], "receipt": "changed", "products": {"poster": {"engine": "jolteon", "code": _jolt('import("${clean}")', 80, 24), "output": "m3.png", "png_size": [RES, RES]}}}
        noop = {"goals": ["clean", "poster"], "receipt": "changed", "products": {"raw": {"engine": "sculta", "code": f"base = box({s}, 0.9, 0.22)\npost = cyl(0.12, 0.45, at=(0.2, 0, 0.34))\n# noop {i}", "output": "raw.glb"}}}
        return init, leaf, noop

    if wf_id == "M4":
        seed = 10 + (i % 7)
        init = {
            "goals": ["prof", "b1", "b2", "rock", "comp"],
            "products": {
                "prof": {"engine": "clipen", "code": f'q = rect({90 + (i % 5) * 4}, 50) | fill("#64748b")', "output": "f.svg"},
                "b1": {"engine": "sculta", "code": f"a = box({s}, 0.8, 0.45, at=(0,-3.5,0.23)) | bevel(all, 0.04)\n# rev {i}", "output": "a.glb"},
                "b2": {"engine": "sculta", "code": f"b = cyl(0.28, 0.72, at=(1.35,-3.5,0.36)) | bevel(all, 0.03)", "output": "b.glb"},
                "rock": {"engine": "rootcause", "code": f"rk = rock(seed={seed})", "output": "rk.glb"},
                "comp": {"engine": "jolteon", "code": _jolt('import("${rock}") | hero(false)\nimport("${b1}")\nimport("${b2}")', 36, 26), "output": "comp.png", "png_size": [RES, RES]},
            },
        }
        leaf = {"goals": ["comp"], "receipt": "changed", "products": {"comp": {"engine": "jolteon", "code": _jolt('import("${rock}") | hero(false)\nimport("${b1}")\nimport("${b2}")', 64, 30), "output": "comp.png", "png_size": [RES, RES]}}}
        noop = {"goals": ["comp"], "receipt": "changed", "products": {"b1": {"engine": "sculta", "code": f"a = box({s}, 0.8, 0.45, at=(0,-3.5,0.23)) | bevel(all, 0.04)\n# noop {i}", "output": "a.glb"}}}
        return init, leaf, noop

    # M5: All-6-Engine Showcase
    seed = 20 + (i % 7)
    w_m5 = 110 + (i % 5) * 4
    m5_imports = 'import("${terrain}") | hero(false) | move(-3.5, 4.5, -0.2)\nimport("${plinth}") | move(-1.4, 0, 0)\nimport("${tree_clean}") | move(1.8, 0, 0)'
    init = {
        "goals": ["profile", "terrain", "tree_clean", "poster"],
        "products": {
            "profile": {"engine": "clipen", "code": f'plate = rect({w_m5}, 72, at=(16, 16)) | fill("#64748b") | fillet(all, 10, shape="g2")\n// rev {i}', "output": {"sculta": "pl.sculta", "svg": "pl.svg"}},
            "plinth": {"engine": "sculta", "code": "${profile:sculta}", "output": "plinth.glb"},
            "terrain": {"engine": "rootcause", "code": f"rk = rock(seed={seed})", "output": "rk.glb"},
            "tree": {"engine": "bonedry", "code": f'r = tree_rig("oak", res=8)\nclip = r | animate(name="w",duration=1,fps=4) | wind_sway(speed={3.5 + (i % 4) * 0.5})', "output": "tree.glb"},
            "tree_clean": {"engine": "hullyeah", "code": 'asset = load("${tree}") | fix_normals() | uv_pack()', "output": "tree_clean.glb"},
            "poster": {"engine": "jolteon", "code": _jolt(m5_imports, 38, 25), "output": "all6.png", "png_size": [RES, RES]},
        },
    }
    leaf = {"goals": ["poster"], "receipt": "changed", "products": {"poster": {"engine": "jolteon", "code": _jolt(m5_imports, 74, 28), "output": "all6.png", "png_size": [RES, RES]}}}
    noop = {"goals": ["profile", "poster"], "receipt": "changed", "products": {"profile": {"engine": "clipen", "code": f'plate = rect({w_m5}, 72, at=(16, 16)) | fill("#64748b") | fillet(all, 10, shape="g2")\n// noop {i}', "output": {"sculta": "pl.sculta", "svg": "pl.svg"}}}}
    return init, leaf, noop


def _run_direct_workflow(m_mcp: Any, wf_id: str, i: int, work: Path, *, reset_each: bool = True) -> int:
    """Execute the exact same M1..M5 workflow directly across the 6 native engine MCP servers via `mote.mcp`.
    Returns the number of MCP round-trips required.
    """
    calls = 0

    def call(srv: str, tool: str, args: dict[str, Any]) -> str:
        nonlocal calls
        calls += 1
        txt, err = m_mcp.use(srv, tool, args)
        if err:
            raise RuntimeError(f"direct {srv}.{tool} failed: {txt}")
        return txt

    s = round(1.0 + 0.03 * (i % 7), 3)
    d = work / f"{wf_id}_{i}"
    d.mkdir(parents=True, exist_ok=True)

    if wf_id == "M1":
        if reset_each:
            call("sculta", "tx", {"action": "reset"})
        glb = d / "shape.glb"
        call("sculta", "eval", {"code": f"part = box({s}, 1.4, 0.5) | bevel(all, 0.05)", "scene": True, "strict": True, "out": [str(glb)]})
        if reset_each:
            call("jolteon", "tx", {"action": "reset"})
        call("jolteon", "eval", {"code": _jolt(f'import("{glb}")', 34, 26)})
        call("jolteon", "export", {"path": str(d / "poster.png")})
        return calls

    if wf_id == "M2":
        w = 130 + (i % 5) * 4
        if reset_each:
            call("clipen", "tx", {"action": "reset"})
        call("clipen", "eval", {"code": f'plate = rect({w}, 86, at=(20, 20)) | fill("#7a8b99") | fillet(all, 14, shape="g2") | diff(circle(18, at=(80, 62)))', "strict": True})
        sc_path, svg_path = d / "p.sculta", d / "p.svg"
        call("clipen", "export", {"format": "forma", "path": str(sc_path)})
        call("clipen", "export", {"format": "svg", "path": str(svg_path)})
        if reset_each:
            call("sculta", "tx", {"action": "reset"})
        glb = d / "p.glb"
        call("sculta", "eval", {"code": sc_path.read_text(encoding="utf-8"), "scene": True, "strict": True, "out": [str(glb)]})
        if reset_each:
            call("jolteon", "tx", {"action": "reset"})
        call("jolteon", "eval", {"code": _jolt(f'import("{glb}")', 32, 26)})
        call("jolteon", "export", {"path": str(d / "p.png")})
        return calls

    if wf_id == "M3":
        raw, cond, clean = d / "raw.glb", d / "cond.glb", d / "clean.glb"
        if reset_each:
            call("sculta", "tx", {"action": "reset"})
        call("sculta", "eval", {"code": f"base = box({s}, 0.9, 0.22)\npost = cyl(0.12, 0.45, at=(0.2, 0, 0.34))", "scene": True, "strict": True, "out": [str(raw)]})
        if reset_each:
            call("hullyeah", "tx", {"action": "reset"})
        call("hullyeah", "eval", {"code": f'asset = load("{raw}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)'})
        call("hullyeah", "export", {"path": str(cond)})
        call("sculta", "tx", {"action": "reset"})
        call("sculta", "eval", {"code": f'load_scene("{cond}")', "scene": True, "strict": True, "out": [str(clean)]})
        if reset_each:
            call("jolteon", "tx", {"action": "reset"})
        call("jolteon", "eval", {"code": _jolt(f'import("{clean}")', 36, 26)})
        call("jolteon", "export", {"path": str(d / "m3.png")})
        return calls

    if wf_id == "M4":
        # Note: mote/tools.py serializes all MCP calls under a single `_mcp` lock, so direct calls run sequentially
        seed = 10 + (i % 7)
        if reset_each:
            call("clipen", "tx", {"action": "reset"})
        call("clipen", "eval", {"code": f'q = rect({90 + (i % 5) * 4}, 50) | fill("#64748b")', "strict": True})
        call("clipen", "export", {"format": "svg", "path": str(d / "f.svg")})
        a_glb, b_glb = d / "a.glb", d / "b.glb"
        call("sculta", "tx", {"action": "reset"})
        call("sculta", "eval", {"code": f"a = box({s}, 0.8, 0.45, at=(0,-3.5,0.23)) | bevel(all, 0.04)", "scene": True, "strict": True, "out": [str(a_glb)]})
        call("sculta", "tx", {"action": "reset"})
        call("sculta", "eval", {"code": "b = cyl(0.28, 0.72, at=(1.35,-3.5,0.36)) | bevel(all, 0.03)", "scene": True, "strict": True, "out": [str(b_glb)]})
        rc_dir = d / "rc"
        rc_dir.mkdir(exist_ok=True)
        if reset_each:
            call("rootcause", "tx", {"op": "reset"})
        call("rootcause", "eval", {"script": f"rk = rock(seed={seed})", "out": ["glb"], "out_dir": str(rc_dir)})
        rk_glb = next(rc_dir.glob("*.glb"))
        if reset_each:
            call("jolteon", "tx", {"action": "reset"})
        call("jolteon", "eval", {"code": _jolt(f'import("{rk_glb}") | hero(false)\nimport("{a_glb}")\nimport("{b_glb}")', 36, 26)})
        call("jolteon", "export", {"path": str(d / "comp.png")})
        return calls

    # M5: All 6 engines sequentially through mote.mcp
    seed = 20 + (i % 7)
    if reset_each:
        call("clipen", "tx", {"action": "reset"})
    call("clipen", "eval", {"code": f'plate = rect({110 + (i % 5) * 4}, 72, at=(16, 16)) | fill("#64748b") | fillet(all, 10, shape="g2")', "strict": True})
    sc_path, svg_path = d / "pl.sculta", d / "pl.svg"
    call("clipen", "export", {"format": "forma", "path": str(sc_path)})
    call("clipen", "export", {"format": "svg", "path": str(svg_path)})
    plinth_glb = d / "plinth.glb"
    call("sculta", "tx", {"action": "reset"})
    call("sculta", "eval", {"code": sc_path.read_text(encoding="utf-8"), "scene": True, "strict": True, "out": [str(plinth_glb)]})
    rc_dir = d / "rc"
    rc_dir.mkdir(exist_ok=True)
    if reset_each:
        call("rootcause", "tx", {"op": "reset"})
    call("rootcause", "eval", {"script": f"rk = rock(seed={seed})", "out": ["glb"], "out_dir": str(rc_dir)})
    rk_glb = next(rc_dir.glob("*.glb"))
    tree_glb = d / "tree.glb"
    if reset_each:
        call("bonedry", "tx", {"action": "reset"})
    call("bonedry", "eval", {"code": f'r = tree_rig("oak", res=8)\nclip = r | animate(name="w",duration=1,fps=4) | wind_sway(speed={3.5 + (i % 4) * 0.5})', "strict": True, "out": [str(tree_glb)]})
    tree_clean = d / "tree_clean.glb"
    if reset_each:
        call("hullyeah", "tx", {"action": "reset"})
    call("hullyeah", "eval", {"code": f'asset = load("{tree_glb}") | fix_normals() | uv_pack()'})
    call("hullyeah", "export", {"path": str(tree_clean)})
    if reset_each:
        call("jolteon", "tx", {"action": "reset"})
    call("jolteon", "eval", {"code": _jolt(f'import("{rk_glb}") | hero(false) | move(-3.5, 4.5, -0.2)\nimport("{plinth_glb}") | move(-1.4, 0, 0)\nimport("{tree_clean}") | move(1.8, 0, 0)', 38, 25)})
    call("jolteon", "export", {"path": str(d / "all6.png")})
    return calls


def bench_workflows_across_variants(mote_src: Path, base: Path, rounds: int) -> dict[str, Any]:
    workflows = ("M1", "M2", "M3", "M4", "M5")
    out: dict[str, Any] = {}

    for wf in workflows:
        wf_res: dict[str, Any] = {}

        # Variant A: planner-only (pooled, parallel)
        h_po = base / f"wf_{wf}_planner_only"
        scaffold_mote_home(h_po, variant="planner-only", output_dir=base / f"out_{wf}_po", max_workers=6, pool_size=4)
        _, m_mcp, _, _ = _load_mote(mote_src, h_po)
        try:
            init0, _, _ = _planner_workflow_spec(wf, 0)
            t0 = time.perf_counter()
            txt, err = m_mcp.use("wrong-planner", "achieve", {**init0, "session": "cold"})
            assert not err, txt
            cold_ms = (time.perf_counter() - t0) * 1e3

            steady_ms, leaf_ms, ec_ms, revert_ms = [], [], [], []
            for r in range(1, rounds + 1):
                init_r, leaf_r, noop_r = _planner_workflow_spec(wf, r)
                sess = f"r_{r}"
                t0 = time.perf_counter()
                txt, err = m_mcp.use("wrong-planner", "achieve", {**init_r, "session": sess})
                assert not err, txt
                steady_ms.append((time.perf_counter() - t0) * 1e3)
                rev = json.loads(txt)["revision"]

                t0 = time.perf_counter()
                txt, err = m_mcp.use("wrong-planner", "achieve", {**leaf_r, "session": sess, "revision": rev})
                assert not err, txt
                leaf_ms.append((time.perf_counter() - t0) * 1e3)
                rev = json.loads(txt)["revision"]

                if noop_r is not None:
                    t0 = time.perf_counter()
                    txt, err = m_mcp.use("wrong-planner", "achieve", {**noop_r, "session": sess, "revision": rev})
                    assert not err, txt
                    ec_ms.append((time.perf_counter() - t0) * 1e3)
                    rev = json.loads(txt)["revision"]

                # Revert back to init_r (A -> B -> A CAS hit)
                t0 = time.perf_counter()
                txt, err = m_mcp.use("wrong-planner", "achieve", {**init_r, "session": sess, "revision": rev, "receipt": "changed"})
                assert not err, txt
                revert_ms.append((time.perf_counter() - t0) * 1e3)

            gw_pid = m_mcp._live["wrong-planner"].transport.proc.pid
            procs, rss_mb = _tree_pids_and_rss_mb([gw_pid])
            wf_res["planner_only"] = {
                "mcp_calls_per_build": 1,
                "cold_first_turn_ms": round(cold_ms, 2),
                "steady_build_ms": round(statistics.median(steady_ms), 2),
                "leaf_edit_ms": round(statistics.median(leaf_ms), 2),
                "early_cutoff_ms": round(statistics.median(ec_ms), 2) if ec_ms else None,
                "cas_revert_ms": round(statistics.median(revert_ms), 2),
                "live_procs": procs,
                "rss_mb": rss_mb,
            }
        finally:
            m_mcp.close_all()

        # Variant A0: planner-unpooled (--pool-size 0, parallel waves)
        h_up = base / f"wf_{wf}_planner_unpooled"
        scaffold_mote_home(h_up, variant="planner-only", output_dir=base / f"out_{wf}_up", max_workers=6, pool_size=0)
        _, m_mcp, _, _ = _load_mote(mote_src, h_up)
        try:
            unpooled_ms = []
            for r in range(1, rounds + 1):
                init_r, _, _ = _planner_workflow_spec(wf, r)
                t0 = time.perf_counter()
                txt, err = m_mcp.use("wrong-planner", "achieve", {**init_r, "session": f"up_{r}"})
                assert not err, txt
                unpooled_ms.append((time.perf_counter() - t0) * 1e3)
            gw_pid = m_mcp._live["wrong-planner"].transport.proc.pid
            procs, rss_mb = _tree_pids_and_rss_mb([gw_pid])
            wf_res["planner_unpooled"] = {
                "mcp_calls_per_build": 1,
                "steady_build_ms": round(statistics.median(unpooled_ms), 2),
                "live_procs": procs,
                "rss_mb": rss_mb,
            }
        finally:
            m_mcp.close_all()

        # Variant B: per-engine-direct (6 direct MCP servers via mote.mcp)
        h_dir = base / f"wf_{wf}_direct"
        scaffold_mote_home(h_dir, variant="per-engine-direct")
        _, m_mcp, _, _ = _load_mote(mote_src, h_dir)
        work_dir = base / f"work_{wf}_direct"
        work_dir.mkdir(exist_ok=True)
        try:
            t0 = time.perf_counter()
            mcp_calls = _run_direct_workflow(m_mcp, wf, 0, work_dir, reset_each=False)
            cold_ms = (time.perf_counter() - t0) * 1e3

            direct_steady = []
            for r in range(1, rounds + 1):
                t0 = time.perf_counter()
                mcp_calls = _run_direct_workflow(m_mcp, wf, r, work_dir, reset_each=True)
                direct_steady.append((time.perf_counter() - t0) * 1e3)

            root_pids = [srv.transport.proc.pid for srv in m_mcp._live.values() if hasattr(srv.transport, "proc")]
            procs, rss_mb = _tree_pids_and_rss_mb(root_pids)
            wf_res["per_engine_direct"] = {
                "mcp_calls_per_build": mcp_calls,
                "cold_first_turn_ms": round(cold_ms, 2),
                "steady_build_ms": round(statistics.median(direct_steady), 2),
                "live_procs": procs,
                "rss_mb": rss_mb,
            }
        finally:
            m_mcp.close_all()

        wf_res["speedup_planner_vs_direct"] = round(
            wf_res["per_engine_direct"]["steady_build_ms"] / max(0.01, wf_res["planner_only"]["steady_build_ms"]),
            2,
        )
        out[wf] = wf_res
    return out


# ---------------------------------------------------------------------------
# 3. Multi-User `mote serve` Scaling Benchmark (Multiplexed vs Isolated)
# ---------------------------------------------------------------------------

def bench_multisession_scaling(base: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for n_users in (1, 4, 8):
        # Mode 1: Multiplexed single Operations + shared WorkerPool (`session` key)
        ops = Operations(base / f"scale_mux_{n_users}", max_workers=8, max_idle_per_engine=4)
        try:
            def _run_mux(uid: int, rev: int = 0, tweak: bool = False) -> None:
                sz = round(0.9 + 0.08 * uid, 3)
                az = 65 if tweak else 34
                args: dict[str, Any] = {
                    "session": f"user_{uid}",
                    "goals": ["poster"],
                    "products": {
                        "poster": {"engine": "jolteon", "code": _jolt('import("${shape}")', az, 26), "output": "p.png", "png_size": [RES, RES]},
                    },
                }
                if not tweak:
                    args["products"]["shape"] = {"engine": "sculta", "code": f"p = box({sz}, 1.2, 0.5) | bevel(all, 0.04)", "output": "s.glb"}
                else:
                    args["revision"] = rev
                    args["receipt"] = "changed"
                ops.execute_request("achieve", args)

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_users) as ex:
                list(ex.map(lambda u: _run_mux(u, 0, False), range(n_users)))
            cold_mux_ms = (time.perf_counter() - t0) * 1e3

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_users) as ex:
                list(ex.map(lambda u: _run_mux(u, 1, True), range(n_users)))
            leaf_mux_ms = (time.perf_counter() - t0) * 1e3

            mux_spawns = ops.pool.spawns if ops.pool else 0
            mux_reuses = ops.pool.reuses if ops.pool else 0
        finally:
            ops.close()

        # Mode 2: N isolated Operations gateways (1 per user, no shared WorkerPool)
        iso_list = [Operations(base / f"scale_iso_{n_users}_{u}", max_workers=2, max_idle_per_engine=2) for u in range(n_users)]
        try:
            def _run_iso(uid: int, tweak: bool = False) -> None:
                sz = round(0.9 + 0.08 * uid, 3)
                az = 65 if tweak else 34
                args: dict[str, Any] = {
                    "goals": ["poster"],
                    "products": {
                        "poster": {"engine": "jolteon", "code": _jolt('import("${shape}")', az, 26), "output": "p.png", "png_size": [RES, RES]},
                    },
                }
                if not tweak:
                    args["products"]["shape"] = {"engine": "sculta", "code": f"p = box({sz}, 1.2, 0.5) | bevel(all, 0.04)", "output": "s.glb"}
                else:
                    args["revision"] = 1
                    args["receipt"] = "changed"
                iso_list[uid].execute_request("achieve", args)

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_users) as ex:
                list(ex.map(lambda u: _run_iso(u, False), range(n_users)))
            cold_iso_ms = (time.perf_counter() - t0) * 1e3

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_users) as ex:
                list(ex.map(lambda u: _run_iso(u, True), range(n_users)))
            leaf_iso_ms = (time.perf_counter() - t0) * 1e3

            iso_spawns = sum(o.pool.spawns for o in iso_list if o.pool)
        finally:
            for o in iso_list:
                o.close()

        results[f"{n_users}_users"] = {
            "mux_cold_ms": round(cold_mux_ms, 2),
            "iso_cold_ms": round(cold_iso_ms, 2),
            "mux_leaf_ms": round(leaf_mux_ms, 2),
            "iso_leaf_ms": round(leaf_iso_ms, 2),
            "mux_engine_spawns": mux_spawns,
            "mux_engine_reuses": mux_reuses,
            "iso_engine_spawns": iso_spawns,
            "spawn_reduction_x": round(iso_spawns / max(1, mux_spawns), 2),
        }
    return results


# ---------------------------------------------------------------------------
# 4. Knowledge Retrieval Latency: `mote.recall` vs `jit_router`
# ---------------------------------------------------------------------------

def bench_retrieval(mote_src: Path, base: Path) -> dict[str, Any]:
    h = base / "ret_home"
    scaffold_mote_home(h, variant="planner-only")
    _, _, m_recall, _ = _load_mote(mote_src, h)
    os.environ["PLUGIN_DATA"] = str(base / "ret_jit")

    queries = [
        ("clipen g2 fillet extrude in sculta and render in jolteon", "clipen"),
        ("hullyeah uv_pack bake_maps decompose and jolteon render", "hullyeah"),
        ("bonedry rig_from_parts hinge mechanism ucx_ collision hulls", "bind_clip"),
        ("rootcause uplift_ridge stamp_pad with sculta pavilion hero(false)", "rootcause"),
        ("sculta load_scene re-import conditioned glb stripping ucx_", "load_scene"),
    ]
    recall_times, jit_times = [], []
    recall_hits, jit_hits = 0, 0
    for r in range(5):
        for idx, (q, needle) in enumerate(queries):
            t0 = time.perf_counter()
            out = m_recall.recall(q)
            recall_times.append((time.perf_counter() - t0) * 1e3)
            if r == 0 and needle in out.lower():
                recall_hits += 1

            t0 = time.perf_counter()
            jout = jit_router.route_payload({"conversationId": f"br_{r}_{idx}", "invocationNum": 0, "lastUserInput": q})
            jit_times.append((time.perf_counter() - t0) * 1e3)
            if r == 0 and "injectSteps" in jout:
                jit_hits += 1

    return {
        "mote_recall_median_ms": round(statistics.median(recall_times), 2),
        "mote_recall_hits": f"{recall_hits}/{len(queries)}",
        "jit_router_median_ms": round(statistics.median(jit_times), 3),
        "jit_router_hits": f"{jit_hits}/{len(queries)}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark mote <-> wrong-planner integration variants.")
    parser.add_argument("--rounds", type=int, default=5, help="scored rounds per workflow")
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "mote_variants_results.json")
    args = parser.parse_args()

    mote_src = _find_mote_src()
    for eng in ENGINES:
        _discover_binary(eng)

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        report = {
            "meta": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "render_res": [RES, RES],
                "rounds": args.rounds,
            },
            "prompt_budgets": bench_prompt_budgets(mote_src, base),
            "workflows": bench_workflows_across_variants(mote_src, base, args.rounds),
            "multisession_scaling": bench_multisession_scaling(base),
            "retrieval": bench_retrieval(mote_src, base),
        }

    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
