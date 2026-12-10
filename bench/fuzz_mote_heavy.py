#!/usr/bin/env python3
"""Heavy 10,100-Case Real-Engine Workflow, Concurrency, Protocol & Security Fuzz Campaign.

Torture-tests `wrong-planner` + real `slavingia/mote` (`mote.mcp`, `mote.recall`, `mote.serve`,
`mote.tools`) + all 6 native Rust engine binaries (`clipen`, `sculta`, `hullyeah`, `bonedry`,
`jolteon`, `rootcause`) across 8 categories:

  1. 2,500 Stdio JSON-RPC 2.0 protocol, framing, nesting & malformed payload fuzz cases
  2. 3,000 Grammar/mutation `achieve` DAG, cycle, path-traversal, session & Pipe-DSL fuzz cases
  3. 1,000 Real 6-engine parametric workflows & stateful CAS/early-cutoff lifecycles via `mote.mcp`
  4.   500 Rigid mechanism recipe builds, partial preview cache expansions, orbits & mutation fuzz
  5.   500 Real-engine error/crash recovery, work-folder leak checks & `SIGTERM` orphan soak cycles
  6. 1,000 16-thread concurrent multi-session real-engine race & lock-contention stress ops
  7. 1,000 `mote.recall`, `jit_router`, `mote_kit` & live `mote.serve` HTTP/SSE/state fuzz cases
  8.   600 Differential direct-engine vs `wrong-planner` cross-verification cases (100 x 6 engines)

Usage:
  MOTE_SRC=... STACK_REPOS=... SCULTA_MCP_BIN=... python3 bench/fuzz_mote_heavy.py --seed 1337
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import os
from pathlib import Path
import random
import string
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugin" / "hooks"))

import jit_router
from planner.engines import ENGINES, _discover_binary
from planner.mote_kit import VARIANTS, build_mcp_config, measure_prompt_budget, scaffold_mote_home
from planner.server import Operations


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
    import mote.mcp as m_mcp
    import mote.recall as m_recall
    import mote.serve as m_serve
    import mote.tools as m_tools

    return m_mcp, m_recall, m_serve, m_tools


def _jolt(imports: str, az: int = 34, el: int = 26, res: int = 48) -> str:
    return (
        f"{imports}\n"
        f"camera(fov=36) | frame(fill=0.62,az={az},el={el})\n"
        f'env("studio_3point")\n'
        f'render(engine="fast",res=({res},{res}),tone="agx")'
    )


def _verify_file(res: dict[str, Any], goal: str, slot: str = "file", magic: bytes | None = None) -> Path:
    entry = res["products"][goal]
    path = Path(entry["files"][slot])
    raw = path.read_bytes()
    if not raw:
        raise AssertionError(f"empty artifact for {goal}:{slot}")
    if hashlib.sha256(raw).hexdigest() != entry["sha256"][slot]:
        raise AssertionError(f"sha256 mismatch for {goal}:{slot}")
    if magic is not None:
        ok = raw.lstrip().startswith(magic) if magic == b"<svg" else raw.startswith(magic)
        if not ok:
            raise AssertionError(f"bad magic for {goal}:{slot}: {raw[:16]!r}")
    return path


def _child_pids(pid: int) -> list[int]:
    r = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.isdigit()]


def _rand_str(rng: random.Random, lo: int = 0, hi: int = 40) -> str:
    alphabet = string.ascii_letters + string.digits + "_-./\\ \t\n\r'\"`${}[]():;*?<>|!@#%^&~λ🚀\x00\x0b\x1b"
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(lo, hi)))


# ---------------------------------------------------------------------------
# Category 1: 2,500 Stdio JSON-RPC 2.0 Protocol & Framing Torture Cases
# ---------------------------------------------------------------------------

def run_cat1_protocol_fuzz(base: Path, seed: int, n: int = 2500) -> dict[str, Any]:
    rng = random.Random(seed + 1001)
    t0 = time.perf_counter()
    out_dir = base / "cat1_out"
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "gateway.py"), "--output", str(out_dir), "--pool-size", "0"],
        cwd=base,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    passed = 0
    try:
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}) + "\n")
        proc.stdin.flush()
        assert "result" in json.loads(proc.stdout.readline())

        for i in range(n):
            kind = rng.choice([
                "malformed_json", "non_dict", "missing_method", "bad_method_type", "unknown_method",
                "bad_params", "unknown_tool", "bad_args_type", "nested_json", "large_payload",
                "unicode_id", "notif_flood", "ping", "tools_list", "empty_probe", "bad_achieve_args",
            ])
            rid: Any = rng.choice([i + 1, f"s-{i}", f"λ-{i}", -i, 0, None, True, 3.14])
            expect_reply = True

            if kind == "malformed_json":
                line = rng.choice(["{", "}", "][", '{"id":1', "NaN", "Infinity", '{"a":\x01}', "   {bad", '{"id":1,}'])
            elif kind == "non_dict":
                line = json.dumps(rng.choice([[], [1, 2], None, 0, -99, "hello", True, False]))
            elif kind == "missing_method":
                line = json.dumps({"jsonrpc": "2.0", "id": rid})
            elif kind == "bad_method_type":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": rng.choice([None, 123, [], {}, True, ""])})
            elif kind == "unknown_method":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": f"fuzz/{rng.randint(0, 99999)}"})
            elif kind == "bad_params":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": rng.choice([None, [], "x", 7, False])})
            elif kind == "unknown_tool":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": rng.choice(["", "nope", None, 42, "execute"])}})
            elif kind == "bad_args_type":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "achieve", "arguments": rng.choice([[], "str", 123, True])}})
            elif kind == "nested_json":
                obj: Any = "leaf"
                for _ in range(rng.randint(15, 60)):
                    obj = {"k": obj}
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "achieve", "arguments": {"products": obj}}})
            elif kind == "large_payload":
                blob = "A" * rng.randint(10_000, 120_000)
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "achieve", "arguments": {"goals": [blob]}}})
            elif kind == "unicode_id":
                line = json.dumps({"jsonrpc": "2.0", "id": f"🚀-λ-🔥-{i}", "method": "ping"})
            elif kind == "notif_flood":
                line = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {"k": i}})
                expect_reply = False
            elif kind == "ping":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "ping"})
            elif kind == "tools_list":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/list", "params": {}})
            elif kind == "empty_probe":
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "achieve", "arguments": {}}})
            else:
                line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "achieve", "arguments": {"goals": rng.choice([[], None, 5, [""]]), "session": rng.choice(["ok", "../bad", ""])}}})

            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            if expect_reply:
                raw = proc.stdout.readline()
                if not raw:
                    raise AssertionError(f"gateway died on case {i} ({kind}): {line[:160]!r}")
                parsed = json.loads(raw)
                if parsed.get("jsonrpc") != "2.0":
                    raise AssertionError(f"bad envelope on case {i}: {parsed!r}")
            passed += 1

        # Final liveness ping
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 999999, "method": "ping"}) + "\n")
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["id"] == 999999
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        proc.stdin.close()
        proc.stdout.close()

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 2: 3,000 Grammar/Mutation `achieve` DAG, Session & Security Fuzz
# ---------------------------------------------------------------------------

def run_cat2_dag_security_fuzz(mote_src: Path, base: Path, seed: int, n: int = 3000) -> dict[str, Any]:
    rng = random.Random(seed + 2002)
    t0 = time.perf_counter()
    home = base / "cat2_home"
    out_root = base / "cat2_out"
    scaffold_mote_home(home, variant="planner-only", output_dir=out_root, max_workers=2, pool_size=1)
    m_mcp, _, _, _ = _load_mote(mote_src, home)

    escape_path = base / "ESCAPED_BY_FUZZ.glb"
    passed = 0
    try:
        # Seed a clean baseline in session "sentinel"
        txt, err = m_mcp.use(
            "wrong-planner",
            "achieve",
            {"session": "sentinel", "goals": ["base"], "products": {"base": {"engine": "sculta", "code": "p = box(1,1,1)", "output": "b.glb"}}},
        )
        assert not err, txt
        sentinel_rev = json.loads(txt)["revision"]

        kinds = [
            "random_cycle", "dangling_ref", "bad_slot", "path_traversal_str", "path_traversal_dict",
            "abs_path", "nul_byte_output", "empty_output", "bad_session", "bad_engine",
            "unknown_prod_key", "bad_revision", "bad_receipt", "bad_bools", "bad_png_size",
            "bad_world_offset", "kind_conflict", "inline_export", "jolt_preflight", "wrong_verb",
            "sculta_attr", "rc_bare_var", "script_path_dsl", "bad_catalog", "bad_inputs",
            "bad_goals", "bad_calls", "random_unicode_garbage", "plan_only_random_valid_dag",
        ]

        for i in range(n):
            k = kinds[i % len(kinds)]
            args: dict[str, Any] = {"session": "sentinel"}
            expect_err = True

            if k == "random_cycle":
                m = rng.randint(1, 7)
                prods = {}
                for j in range(m):
                    nxt = (j + 1) % m
                    prods[f"c{j}"] = {"engine": "sculta", "code": f'p = load("${{c{nxt}}}")', "output": f"c{j}.glb"}
                args.update(goals=["c0"], products=prods)
            elif k == "dangling_ref":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": f'p = load("${{missing_{i}}}")', "output": "x.glb"}})
            elif k == "bad_slot":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": f'p = load("${{base:badslot_{i}}}")', "output": "x.glb"}})
            elif k == "path_traversal_str":
                evil = rng.choice(["../ESCAPED_BY_FUZZ.glb", "../../etc/passwd", "a/b/../../../ESCAPED_BY_FUZZ.glb", "..", ".", "sub/.."])
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": "p = box(1,1,1)", "output": evil}})
            elif k == "path_traversal_dict":
                evil = rng.choice(["../ESCAPED_BY_FUZZ.glb", "/tmp/evil.glb", "a\x00b.glb", ""])
                slot = rng.choice(["bad slot", "ok", "../s", ""])
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": "p = box(1,1,1)", "output": {slot: evil}}})
            elif k == "abs_path":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": "p = box(1,1,1)", "output": str(escape_path)}})
            elif k == "nul_byte_output":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": "p = box(1,1,1)", "output": f"f\x00_{i}.glb"}})
            elif k == "empty_output":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": "p = box(1,1,1)", "output": rng.choice(["", "   ", [], 123])}})
            elif k == "bad_session":
                args["session"] = rng.choice([
                    "", " ", "../pwn", "a/b", "a\\b", "..", "a..b", ".hidden", "-flag",
                    "s" * 65, "s" * 200, "a\x00b", "a\nb", "a b", "λ", 0, 123, ["a"], {"a": 1},
                ])
                args["goals"] = ["base"]
            elif k == "bad_engine":
                args.update(goals=["x"], products={"x": {"engine": rng.choice(["blender", "", None, 42, f"eng_{i}"]), "code": "x=1", "output": "x.glb"}})
            elif k == "unknown_prod_key":
                bad_k = rng.choice(["depends", "deps", "inputs", "args", "files", "foo_bar"])
                args.update(goals=["x"], products={"x": {"engine": "sculta", bad_k: ["base"], "code": "p = box(1,1,1)", "output": "x.glb"}})
            elif k == "bad_revision":
                args.update(goals=["base"], revision=rng.choice([-5, 0, 999, "1", True, False, 1.5, []]))
            elif k == "bad_receipt":
                args.update(goals=["base"], receipt=rng.choice(["", "delta", "none", 1, True, None]))
            elif k == "bad_bools":
                args.update(goals=["base"], plan_only=rng.choice(["true", 1, 0, []]), refresh=rng.choice(["false", 1, {}]))
            elif k == "bad_png_size":
                args.update(goals=["r"], products={"r": {"engine": "jolteon", "code": _jolt('import("${base}")', 30, 25, 48), "output": "r.png", "png_size": rng.choice([[96, 96], [0, 48], [-1, 48], [48], "48x48"])}})
            elif k == "bad_world_offset":
                args.update(goals=["base"], world_offset=rng.choice([[1, 2], [1, 2, 3, 4], [1, "a", 3], "0,0,0", [True, 0, 0]]))
            elif k == "kind_conflict":
                args.update(goals=["y"], products={
                    "x": {"engine": "sculta", "kind": "skinned", "code": "p = box(1,1,1)", "output": "x.glb"},
                    "y": {"engine": "sculta", "requires": {"x": "cad"}, "code": 'q = load("${x}")', "output": "y.glb"},
                })
            elif k == "inline_export":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": 'p = box(1,1,1)\nexport(p, "x.glb")', "output": "x.glb"}})
            elif k == "jolt_preflight":
                bad_j = rng.choice([
                    'import("${base}")\ncamera(fov=36, az=20, el=30)\nrender(engine="fast",res=(48,48))',
                    'import("${base}")\ncamera(fov=36)\nframe(fill=0.6,az=20,el=30)\nrender(engine="fast",res=(48,48))',
                ])
                args.update(goals=["r"], products={"r": {"engine": "jolteon", "code": bad_j, "output": "r.png"}})
            elif k == "wrong_verb":
                eng, code = rng.choice([
                    ("jolteon", 'load("${base}")\nrender(engine="fast",res=(48,48))'),
                    ("hullyeah", 'import("${base}")'),
                    ("sculta", 'import("${base}")'),
                ])
                args.update(goals=["x"], products={"x": {"engine": eng, "code": code, "output": "x.glb" if eng != "jolteon" else "x.png"}})
            elif k == "sculta_attr":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": 'p = box(1,1,1)\np.material = "iron"', "output": "x.glb"}})
            elif k == "rc_bare_var":
                args.update(goals=["w"], products={"w": {"engine": "rootcause", "code": "r = rock(seed=1)\nr", "output": "w.glb"}})
            elif k == "script_path_dsl":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "script_path": "p = box(1,1,1)", "output": "x.glb"}})
            elif k == "bad_catalog":
                args.update(catalog=rng.choice(["bogus", [], ["sculta", "bogus"], 123, {"a": 1}]))
            elif k == "bad_inputs":
                args.update(goals=["base"], inputs=rng.choice([[], "bad", {"a": 123}, {"a": {"path": "/no/such/file"}}, {"bad name!": "/tmp/x"}]))
            elif k == "bad_goals":
                args.update(goals=rng.choice([[], "base", 123, [""], [None], ["unknown_goal_xyz"]]))
            elif k == "bad_calls":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "calls": rng.choice(["bad", [], [123], [{"args": {}}]]), "output": "x.glb"}})
            elif k == "random_unicode_garbage":
                args.update(goals=["x"], products={"x": {"engine": "sculta", "code": _rand_str(rng, 1, 80), "output": _rand_str(rng, 0, 20)}})
            else:
                # Valid random multi-node DAG executed under `plan_only=True` (exercises Kahn/backtracker heavily!)
                m = rng.randint(2, 8)
                prods = {}
                for j in range(m):
                    deps = [f"n{d}" for d in range(j) if rng.random() < 0.45]
                    if deps:
                        refs = "\n".join(f'd{idx} = load("${{{d}}}")' for idx, d in enumerate(deps))
                        code = refs + "\np = box(1,1,1)"
                    else:
                        code = "p = box(1,1,1)"
                    prods[f"n{j}"] = {"engine": "sculta", "code": code, "output": f"n{j}.glb"}
                args.update(goals=[f"n{m - 1}"], products=prods, plan_only=True)
                expect_err = False

            txt, err = m_mcp.use("wrong-planner", "achieve", args)
            if expect_err and not err:
                # For random_unicode_garbage, a randomly generated clean filename might theoretically pass validation until sculta rejects code
                if k != "random_unicode_garbage":
                    raise AssertionError(f"cat2[{i}:{k}] expected error, got ok: {txt[:160]}")
            elif not expect_err and err:
                raise AssertionError(f"cat2[{i}:{k}] unexpected error: {txt[:160]}")
            passed += 1

        assert not escape_path.exists(), "path traversal escaped output root!"
        # Sentinel session must have exact unchanged revision!
        ptxt, perr = m_mcp.use("wrong-planner", "achieve", {"session": "sentinel"})
        assert not perr, ptxt
        assert json.loads(ptxt)["revision"] == sentinel_rev, f"sentinel revision drifted: {ptxt}"
    finally:
        m_mcp.close_all()

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 3: 1,000 Real 6-Engine Parametric Workflows & Lifecycles via mote.mcp
# ---------------------------------------------------------------------------

def run_cat3_real_workflows(mote_src: Path, base: Path, seed: int, n: int = 1000) -> dict[str, Any]:
    rng = random.Random(seed + 3003)
    t0 = time.perf_counter()
    home = base / "cat3_home"
    scaffold_mote_home(home, variant="planner-only", output_dir=base / "cat3_out", max_workers=8, pool_size=4)
    m_mcp, _, _, _ = _load_mote(mote_src, home)
    passed = 0
    try:
        # 200 Clipen -> Sculta -> Jolteon
        for i in range(200):
            w, h = rng.randint(80, 190), rng.randint(56, 130)
            r = rng.randint(4, 18)
            hole = rng.randint(6, 18)
            shape = rng.choice(["g2", "circular"])
            az, el = rng.randint(12, 82), rng.randint(16, 48)
            txt, err = m_mcp.use("wrong-planner", "achieve", {
                "session": f"c3_clip_{i % 10}",
                "goals": ["profile", "shot"],
                "products": {
                    "profile": {
                        "engine": "clipen",
                        "code": f'plate = rect({w},{h},at=(20,20)) | fill("#7a8b99") | fillet(all,{r},shape="{shape}") | diff(circle({hole},at=({20 + w // 2},{20 + h // 2})))',
                        "output": {"sculta": f"p{i}.sculta", "svg": f"p{i}.svg"},
                    },
                    "cad": {"engine": "sculta", "code": "${profile:sculta}", "output": f"p{i}.glb"},
                    "shot": {"engine": "jolteon", "code": _jolt('import("${cad}")', az, el), "output": f"p{i}.png", "png_size": [48, 48]},
                },
            })
            assert not err, f"3A[{i}]: {txt}"
            res = json.loads(txt)
            _verify_file(res, "profile", "svg", b"<svg")
            _verify_file(res, "shot", "file", b"\x89PNG")
            passed += 1

        # 200 Sculta -> Hullyeah -> Sculta load_scene -> Jolteon
        for i in range(200):
            bx, by, bz = round(rng.uniform(0.6, 1.5), 3), round(rng.uniform(0.5, 1.2), 3), round(rng.uniform(0.15, 0.35), 3)
            pr = round(rng.uniform(0.07, 0.16), 3)
            hulls = rng.randint(2, 5)
            az, el = rng.randint(15, 85), rng.randint(18, 45)
            txt, err = m_mcp.use("wrong-planner", "achieve", {
                "session": f"c3_hull_{i % 10}",
                "goals": ["clean", "shot"],
                "products": {
                    "raw": {"engine": "sculta", "code": f"base = box({bx},{by},{bz})\npost = cyl({pr},0.45,at=(0.15,0,{bz/2 + 0.225:.3f}))", "output": f"r{i}.glb"},
                    "cond": {"engine": "hullyeah", "code": f'asset = load("${{raw}}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true,max_hulls={hulls})', "output": f"c{i}.glb"},
                    "clean": {"engine": "sculta", "code": 'load_scene("${cond}")', "output": f"cl{i}.glb"},
                    "shot": {"engine": "jolteon", "code": _jolt('import("${clean}")', az, el), "output": f"s{i}.png", "png_size": [48, 48]},
                },
            })
            assert not err, f"3B[{i}]: {txt}"
            res = json.loads(txt)
            _verify_file(res, "clean", "file", b"glTF")
            _verify_file(res, "shot", "file", b"\x89PNG")
            passed += 1

        # 150 Rootcause + Sculta -> Jolteon hero(false)
        for i in range(150):
            rseed = rng.randint(1, 2000)
            sx, sy = round(rng.uniform(1.0, 2.5), 2), round(rng.uniform(0.9, 2.2), 2)
            az = rng.randint(10, 85)
            txt, err = m_mcp.use("wrong-planner", "achieve", {
                "session": f"c3_rc_{i % 8}",
                "goals": ["world", "scene"],
                "products": {
                    "world": {"engine": "rootcause", "code": f"rk = rock(seed={rseed})", "output": f"w{i}.glb"},
                    "pav": {"engine": "sculta", "code": f"pav = box({sx},{sy},0.8,at=(0,-3.5,0.4)) | shell(0.1)", "output": f"pav{i}.glb"},
                    "scene": {"engine": "jolteon", "code": _jolt('import("${world}") | hero(false)\nimport("${pav}")', az, 26), "output": f"sc{i}.png", "png_size": [48, 48]},
                },
            })
            assert not err, f"3C[{i}]: {txt}"
            res = json.loads(txt)
            _verify_file(res, "world", "file", b"glTF")
            _verify_file(res, "scene", "file", b"\x89PNG")
            passed += 1

        # 150 BoneDry -> Sculta load_solid -> Jolteon
        for i in range(150):
            spd = round(rng.uniform(1.5, 8.0), 2)
            sp = rng.choice(["oak", "pine"])
            az = rng.randint(15, 78)
            txt, err = m_mcp.use("wrong-planner", "achieve", {
                "session": f"c3_bd_{i % 8}",
                "goals": ["solid", "shot"],
                "products": {
                    "rig": {"engine": "bonedry", "code": f'r = tree_rig("{sp}", res=8)\nclip = r | animate(name="w",duration=1,fps=4) | wind_sway(speed={spd})', "output": f"t{i}.glb"},
                    "solid": {"engine": "sculta", "code": 's = load_solid("${rig}")', "output": f"st{i}.glb"},
                    "shot": {"engine": "jolteon", "code": _jolt('import("${solid}")', az, 24), "output": f"b{i}.png", "png_size": [48, 48]},
                },
            })
            assert not err, f"3D[{i}]: {txt}"
            res = json.loads(txt)
            _verify_file(res, "solid", "file", b"glTF")
            _verify_file(res, "shot", "file", b"\x89PNG")
            passed += 1

        # 150 Parallel 5-node fan-out DAGs
        for i in range(150):
            b1, b2 = round(rng.uniform(0.4, 0.9), 2), round(rng.uniform(0.3, 0.8), 2)
            rseed = rng.randint(1, 5000)
            txt, err = m_mcp.use("wrong-planner", "achieve", {
                "session": f"c3_fan_{i % 6}",
                "goals": ["prof", "p1", "p2", "rk", "comp"],
                "products": {
                    "prof": {"engine": "clipen", "code": f'q = rect({60 + i % 40},44) | fill("#667788")', "output": f"f{i}.svg"},
                    "p1": {"engine": "sculta", "code": f"a = box({b1},{b1},0.4,at=(0,-3.5,0.2)) | bevel(all,0.03)", "output": f"a{i}.glb"},
                    "p2": {"engine": "sculta", "code": f"b = cyl({b2/2:.3f},0.7,at=(1.2,-3.5,0.35))", "output": f"b{i}.glb"},
                    "rk": {"engine": "rootcause", "code": f"rk = rock(seed={rseed})", "output": f"rk{i}.glb"},
                    "comp": {"engine": "jolteon", "code": _jolt('import("${rk}") | hero(false)\nimport("${p1}")\nimport("${p2}")', 36, 26), "output": f"c{i}.png", "png_size": [48, 48]},
                },
            })
            assert not err, f"3E[{i}]: {txt}"
            res = json.loads(txt)
            assert res["ran"] == ["prof", "p1", "p2", "rk", "comp"]
            _verify_file(res, "comp", "file", b"\x89PNG")
            passed += 1

        # 150 Stateful multi-turn CAS + early-cutoff + revert lifecycles (each counts as 1 rich multi-turn case)
        for i in range(150):
            sess = f"c3_life_{i % 30}"
            w1 = round(rng.uniform(0.7, 1.6), 3)
            w2 = round(w1 + 0.35, 3)
            p_v1 = {
                "solid": {"engine": "sculta", "code": f"part = box({w1},1.0,0.5) | bevel(all,0.04)\n# v1_{i}", "output": f"s{i}.glb"},
                "view": {"engine": "jolteon", "code": _jolt('import("${solid}")', 34, 25), "output": f"v{i}.png", "png_size": [48, 48]},
            }
            t1, e1 = m_mcp.use("wrong-planner", "achieve", {"session": sess, "goals": ["view"], "products": p_v1})
            assert not e1, t1
            r1 = json.loads(t1)
            # Comment-only edit -> early cutoff skips view
            t_ec, e_ec = m_mcp.use("wrong-planner", "achieve", {
                "session": sess, "revision": r1["revision"], "receipt": "changed", "goals": ["view"],
                "products": {"solid": {"engine": "sculta", "code": f"part = box({w1},1.0,0.5) | bevel(all,0.04)\n# noop_{i}", "output": f"s{i}.glb"}},
            })
            assert not e_ec, t_ec
            r_ec = json.loads(t_ec)
            assert r_ec["ran"] == ["solid"], f"early cutoff failed: {r_ec}"
            # Geometry v2 -> rebuilds both
            t2, e2 = m_mcp.use("wrong-planner", "achieve", {
                "session": sess, "revision": r_ec["revision"], "goals": ["view"],
                "products": {"solid": {"engine": "sculta", "code": f"part = box({w2},1.0,0.5) | bevel(all,0.04)", "output": f"s{i}.glb"}},
            })
            assert not e2, t2
            r2 = json.loads(t2)
            assert r2["ran"] == ["solid", "view"]
            # Revert back to v1 -> 0ms CAS hit
            t_rev, e_rev = m_mcp.use("wrong-planner", "achieve", {
                "session": sess, "revision": r2["revision"], "receipt": "changed", "goals": ["view"],
                "products": {"solid": p_v1["solid"]},
            })
            assert not e_rev, t_rev
            r_rev = json.loads(t_rev)
            assert r_rev["ran"] == []
            assert r_rev["products"]["view"]["sha256"] == r1["products"]["view"]["sha256"]
            passed += 1
    finally:
        m_mcp.close_all()

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 4: 500 Rigid Mechanism Recipe Builds, Cache Expansion & Fuzz Cases
# ---------------------------------------------------------------------------

def run_cat4_rigid_recipe_fuzz(mote_src: Path, base: Path, seed: int, n: int = 500) -> dict[str, Any]:
    rng = random.Random(seed + 4004)
    t0 = time.perf_counter()
    home = base / "cat4_home"
    scaffold_mote_home(home, variant="planner-only", output_dir=base / "cat4_out", max_workers=6, pool_size=3)
    m_mcp, _, _, _ = _load_mote(mote_src, home)
    hinge_geom = (FIXTURES / "hinge.sculta").read_text(encoding="utf-8")
    hinge_motion = (FIXTURES / "hinge.bd").read_text(encoding="utf-8")
    passed = 0
    try:
        # 25 cold + incremental multi-turn rigid mechanism sessions (25 x 12 = 300 real recipe ops)
        for s_idx in range(25):
            sess = f"rigid_{s_idx}"
            angle = rng.randint(45, 110)
            motion = hinge_motion.replace("to=90", f"to={angle}")
            # Turn 1: cold build animated + preview frame 0
            t, e = m_mcp.use("wrong-planner", "achieve", {
                "session": sess, "goals": ["animated", "preview"],
                "geometry": hinge_geom, "motion": motion, "frames": [0],
            })
            assert not e, f"4A[{s_idx}] cold: {t}"
            r = json.loads(t)
            assert r["verified"]["samples_matching_motion_per_link"] == 25
            rev = r["revision"]
            passed += 1

            # 11 incremental operations per session: warm hits, partial preview cache expansions, azimuth orbits
            for op in range(11):
                if op % 3 == 0:
                    frames = [0, 12]
                    az = 35
                elif op % 3 == 1:
                    frames = [0, 12, 24]
                    az = 35
                else:
                    frames = [0, 24]
                    az = rng.choice([35, 60, 85])
                t2, e2 = m_mcp.use("wrong-planner", "achieve", {
                    "session": sess, "revision": rev, "goals": ["preview"],
                    "azimuth": az, "frames": frames,
                })
                assert not e2, f"4A[{s_idx}:{op}]: {t2}"
                r2 = json.loads(t2)
                assert "animated" not in r2["ran"], f"rigid cache unexpectedly rebuilt animated: {r2['ran']}"
                rev = r2["revision"]
                passed += 1

        # 200 rigid recipe adversarial/rollback mutation fuzz cases
        for i in range(200):
            sess = f"rigid_{i % 25}"
            bad = rng.choice([
                {"session": sess, "goals": ["preview"], "frames": [-1]},
                {"session": sess, "goals": ["preview"], "frames": ["zero"]},
                {"session": sess, "goals": ["preview"], "geometry": ""},
                {"session": sess, "goals": ["preview"], "motion": "   "},
                {"session": sess, "goals": ["preview"], "preferred_condition": ""},
                {"session": sess, "goals": ["preview"], "world_offset": [1, 2]},
                {"session": sess, "goals": ["preview"], "revision": 99999},
                {"session": sess, "goals": ["preview"], "geometry": "broken syntax ==="},
                {"session": sess, "goals": ["preview"], "motion": "rig = nonexistent_fn()"},
                {"session": sess, "goals": ["preview"], "azimuth": "north"},
            ])
            t, e = m_mcp.use("wrong-planner", "achieve", bad)
            assert e, f"4B[{i}] expected error on {bad!r}, got {t}"
            passed += 1
    finally:
        m_mcp.close_all()

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 5: 500 Worker Error-Recovery, Folder-Leak & SIGTERM Soak Cycles
# ---------------------------------------------------------------------------

def run_cat5_error_recovery_and_sigterm_soak(mote_src: Path, base: Path, seed: int, n: int = 500) -> dict[str, Any]:
    rng = random.Random(seed + 5005)
    t0 = time.perf_counter()
    home = base / "cat5_home"
    out_dir = base / "cat5_out"
    scaffold_mote_home(home, variant="planner-only", output_dir=out_dir, max_workers=4, pool_size=2)
    m_mcp, _, _, _ = _load_mote(mote_src, home)
    passed = 0
    try:
        # 475 interleaved real-engine error -> rollback -> healthy recovery pairs across all 6 engines
        rev = 0
        for i in range(475):
            if i % 2 == 0:
                eng = ENGINES[i % len(ENGINES)]
                bad_code = rng.choice([
                    "undefined_fn(1, 2, 3)",
                    "part = box(-5, 0, 0)",
                    "syntax error (((",
                ])
                out_name = "bad.svg" if eng == "clipen" else ("bad.png" if eng == "jolteon" else "bad.glb")
                t, e = m_mcp.use("wrong-planner", "achieve", {
                    "session": "soak", "goals": ["bad"],
                    "products": {"bad": {"engine": eng, "code": bad_code, "output": out_name}},
                })
                assert e, f"5A[{i}] expected real engine error for {eng}: {t}"
                # Verify revision unchanged
                pt, pe = m_mcp.use("wrong-planner", "achieve", {"session": "soak"})
                assert not pe and json.loads(pt)["revision"] == rev
            else:
                sz = round(0.5 + 0.01 * (i % 50), 3)
                t, e = m_mcp.use("wrong-planner", "achieve", {
                    "session": "soak", "revision": rev, "goals": ["ok"],
                    "products": {"ok": {"engine": "sculta", "code": f"p = box({sz},1,0.5)", "output": "ok.glb"}},
                })
                assert not e, f"5A[{i}] recovery build failed: {t}"
                r = json.loads(t)
                _verify_file(r, "ok", "file", b"glTF")
                rev = r["revision"]
            passed += 1
    finally:
        m_mcp.close_all()

    # 25 full spawn -> real build -> SIGTERM close_all -> zero-orphan PID verification cycles
    for c in range(25):
        h = base / f"cat5_sig_{c}"
        scaffold_mote_home(h, variant="planner-only", output_dir=base / f"cat5_sig_out_{c}", max_workers=2, pool_size=2)
        m_mcp2, _, _, _ = _load_mote(mote_src, h)
        t, e = m_mcp2.use("wrong-planner", "achieve", {
            "goals": ["a", "b"],
            "products": {
                "a": {"engine": "sculta", "code": f"p = box(1,{1 + c * 0.01:.2f},0.5)", "output": "a.glb"},
                "b": {"engine": "clipen", "code": 'q = rect(50,30) | fill("#667788")', "output": "b.svg"},
            },
        })
        assert not e, t
        gw_pid = m_mcp2._live["wrong-planner"].transport.proc.pid
        kids = _child_pids(gw_pid)
        m_mcp2.close_all()
        time.sleep(0.12)
        survivors = []
        for pid in [gw_pid, *kids]:
            try:
                os.kill(pid, 0)
                survivors.append(pid)
            except OSError:
                pass
        assert not survivors, f"cat5 SIGTERM cycle {c}: surviving PIDs {survivors}"
        passed += 1

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 6: 1,000 16-Thread Concurrent Multi-Session Race Stress Ops
# ---------------------------------------------------------------------------

def run_cat6_concurrent_multisession_stress(base: Path, seed: int, n: int = 1000) -> dict[str, Any]:
    t0 = time.perf_counter()
    ops = Operations(base / "cat6_conc", max_workers=8, max_idle_per_engine=4)
    n_threads = 16
    per_thread = n // n_threads  # 62 x 16 = 992, plus 8 extra = 1000
    extras = n - per_thread * n_threads
    errors: list[str] = []

    def _thread_job(tid: int) -> int:
        rng = random.Random(seed + 6000 + tid)
        sess = f"thr_{tid}"
        rev = 0
        done = 0
        count = per_thread + (1 if tid < extras else 0)
        for step in range(count):
            op = step % 5
            try:
                if op == 0:
                    # Build new Sculta solid
                    sz = round(0.4 + 0.05 * tid + 0.007 * step, 4)
                    r = ops.execute_request("achieve", {
                        "session": sess, "revision": rev, "goals": ["s"],
                        "products": {"s": {"engine": "sculta", "code": f"p = box({sz},1.0,0.4)", "output": "s.glb"}},
                    })
                    assert r["session"] == sess and r["revision"] == rev + 1
                    _verify_file(r, "s", "file", b"glTF")
                    rev = r["revision"]
                elif op == 1:
                    # Warm 0ms cache hit
                    r = ops.execute_request("achieve", {"session": sess, "revision": rev, "goals": ["s"]})
                    assert r["ran"] == [] and r["revision"] == rev + 1
                    rev = r["revision"]
                elif op == 2:
                    # plan_only must NOT bump revision
                    r = ops.execute_request("achieve", {"session": sess, "goals": ["s"], "plan_only": True})
                    assert r["revision"] == rev
                elif op == 3:
                    # Intentional revision mismatch must fail & leave rev intact
                    try:
                        ops.execute_request("achieve", {"session": sess, "revision": rev + 99, "goals": ["s"]})
                        raise AssertionError("expected revision error")
                    except ValueError:
                        pass
                else:
                    # Catalog cards lookup under heavy concurrency
                    c = ops.execute_request("achieve", {"session": sess, "catalog": "cards"})
                    assert len(c["engines"]) == 6
                done += 1
            except Exception as exc:
                errors.append(f"tid={tid} step={step} op={op}: {exc!r}")
                break
        return done

    try:
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            totals = list(ex.map(_thread_job, range(n_threads)))
        if errors:
            raise AssertionError(f"concurrency errors: {errors[:5]}")
        passed = sum(totals)
        assert passed == n, f"expected {n}, got {passed}"
    finally:
        ops.close()

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 7: 1,000 `mote.recall`, `jit_router`, `mote_kit` & `mote.serve` Fuzz
# ---------------------------------------------------------------------------

def run_cat7_recall_jit_kit_serve_fuzz(mote_src: Path, base: Path, seed: int, n: int = 1000) -> dict[str, Any]:
    rng = random.Random(seed + 7007)
    t0 = time.perf_counter()
    passed = 0

    # 7A: 400 recall + jit_router fuzz cases (200 adversarial coding traps + 200 weird regex/Unicode recall queries)
    h7 = base / "cat7_home"
    scaffold_mote_home(h7, variant="planner-only", output_dir=base / "cat7_out")
    _, m_recall, _, _ = _load_mote(mote_src, h7)
    os.environ["PLUGIN_DATA"] = str(base / "cat7_jit")

    coding_traps = [
        "Fix CSS cascade overflow on PNG thumbnails in React view",
        "Migrate SQLAlchemy ORM schema and run pytest via uvx",
        "Profile B-tree index lookup and step through binary search in lldb",
        "Render an SVG chart component in React and save a PNG via Playwright",
        "Refactor Redis HTTP response cache invalidation and retry backoff",
        "Debug Docker compose network bridge timeout in CI",
        "Update PostgreSQL JSONB query planner stats and analyze slow queries",
        "Build a TypeScript WebSocket client with exponential backoff",
    ]
    for i in range(200):
        prompt = f"{coding_traps[i % len(coding_traps)]} (ticket #{i})"
        j = jit_router.route_payload({"conversationId": f"c7_neg_{i}", "invocationNum": 0, "lastUserInput": prompt})
        assert j == {}, f"7A[{i}] JIT false positive on {prompt!r}: {j}"
        r = m_recall.recall(prompt)
        assert isinstance(r, str)
        passed += 1

    weird_queries = [
        "", "a", "ab", "---", "--help", "-e", ".*+?^$()[]{}|\\",
        "clipen [fillet] (g2)", "sculta^bevel$shell", "hullyeah|uv_pack",
        "🚀🔥λ bonedry rig_from_parts", "jolteon camera(fov=36) | hero(false)",
        "rootcause uplift_ridge && stamp_pad", "receipt changed revision",
    ]
    for i in range(200):
        q = weird_queries[i % len(weird_queries)] if i < 100 else _rand_str(rng, 0, 60)
        r = m_recall.recall(q)
        assert isinstance(r, str)
        passed += 1

    # 7B: 300 mote_kit scaffolding & prompt-budget fuzz cases
    for i in range(300):
        if i % 15 == 14:
            try:
                scaffold_mote_home(base / f"c7_bad_{i}", variant=f"bad_{i}")
                raise AssertionError("expected ValueError")
            except ValueError:
                pass
        else:
            v = VARIANTS[i % len(VARIANTS)]
            hd = base / f"c7_kit_{i % 20}"
            s = scaffold_mote_home(hd, variant=v, seed_skill_files=bool(i % 2 == 0))
            b = measure_prompt_budget(hd)
            assert s["variant"] == v and b["body_prompt_chars"] <= 4000 and b["skills_prompt_chars"] == 0
        passed += 1

    # 7C: 300 live `mote.serve` HTTP / SSE / auth / `/v1/state` GET+PATCH fuzz + real-engine turns
    class StubOpenAI(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            msgs = body.get("messages", [])
            user_id = "u0"
            for m in msgs:
                c = m.get("content", "")
                if isinstance(c, str) and "this message is from `" in c:
                    user_id = c.split("this message is from `", 1)[1].split("`", 1)[0]
            has_tool = any(m.get("role") == "tool" for m in msgs)
            if not has_tool:
                call = {
                    "server": "wrong-planner",
                    "tool": "achieve",
                    "args": {
                        "session": user_id,
                        "goals": ["solid"],
                        "products": {"solid": {"engine": "sculta", "code": "p = box(1,1,0.5)", "output": "s.glb"}},
                    },
                }
                chunks = [
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"tc_{user_id}", "function": {"name": "mcp", "arguments": json.dumps(call)}}]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}},
                ]
            else:
                last = json.loads([m for m in msgs if m.get("role") == "tool"][-1]["content"])
                chunks = [
                    {"choices": [{"delta": {"content": f"ok:{last['session']}:{last['revision']}"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 10}},
                ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    llm = ThreadingHTTPServer(("127.0.0.1", 0), StubOpenAI)
    threading.Thread(target=llm.serve_forever, daemon=True).start()
    h_srv = base / "cat7_serve_home"
    scaffold_mote_home(
        h_srv, variant="mote-serve", provider="openai", model="stub",
        base_url=f"http://127.0.0.1:{llm.server_address[1]}/v1",
        key_env="FUZZ_LLM_KEY", learn_after=0, output_dir=base / "cat7_serve_out",
    )
    os.environ["FUZZ_LLM_KEY"] = "sk-fuzz-1234567890"
    m_mcp, _, m_serve, _ = _load_mote(mote_src, h_srv)
    key = "heavy-fuzz-mote-serve-secret-9999"
    api = ThreadingHTTPServer(("127.0.0.1", 0), m_serve.handler(key))
    threading.Thread(target=api.serve_forever, daemon=True).start()
    url_base = f"http://127.0.0.1:{api.server_address[1]}"

    def _req(method: str, path: str, raw_body: bytes | None = None, auth: str = key) -> int:
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {auth}"
        req = urllib.request.Request(url_base + path, data=raw_body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                resp.read()
                return resp.status
        except urllib.error.HTTPError as he:
            he.read()
            return he.code

    try:
        # 20 real end-to-end /v1/chat/completions turns across 10 users (streaming & non-streaming)
        for i in range(20):
            u = f"u{i % 10}"
            payload = json.dumps({"model": "auto", "user": u, "stream": bool(i % 2), "messages": [{"role": "user", "content": f"build #{i}"}]}).encode()
            code = _req("POST", "/v1/chat/completions", payload)
            assert code == 200, f"7C turn {i} got HTTP {code}"
            passed += 1

        # 280 HTTP / auth / state / PATCH fuzz requests
        for i in range(280):
            kind = i % 7
            if kind == 0:
                code = _req("POST", "/v1/chat/completions", b"{}", auth="bad-key")
                assert code == 401
            elif kind == 1:
                code = _req("POST", "/v1/chat/completions", b"{not json")
                assert code == 400
            elif kind == 2:
                code = _req("POST", "/v1/chat/completions", json.dumps({"model": "unknown-model", "user": "u0", "messages": [{"role": "user", "content": "hi"}]}).encode())
                assert code == 404
            elif kind == 3:
                code = _req("GET", f"/v1/state?user=u{i % 10}")
                assert code == 200
            elif kind == 4:
                code = _req("GET", "/v1/state")
                assert code == 404
            elif kind == 5:
                code = _req("PATCH", f"/v1/state?user=u{i % 10}", json.dumps({"client": {"step": i, "orbit": i % 360}}).encode())
                assert code == 200
            else:
                bad_patch = rng.choice([b"{bad", b'{"state":"idle"}', b'{"client":NaN}', b"[]"])
                code = _req("PATCH", f"/v1/state?user=u{i % 10}", bad_patch)
                assert code == 400
            passed += 1
    finally:
        m_mcp.close_all()
        api.shutdown()
        api.server_close()
        llm.shutdown()
        llm.server_close()
        os.environ.pop("FUZZ_LLM_KEY", None)

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Category 8: 600 Differential Direct vs Planner Cases (100 x 6 Engines)
# ---------------------------------------------------------------------------

def run_cat8_differential_600(mote_src: Path, base: Path, seed: int, per_engine: int = 100) -> dict[str, Any]:
    rng = random.Random(seed + 8008)
    t0 = time.perf_counter()
    home = base / "cat8_home"
    scaffold_mote_home(home, variant="per-engine-direct")
    mcp_path = home / "mcp.json"
    mcp_data = json.loads(mcp_path.read_text(encoding="utf-8"))
    mcp_data["mcpServers"]["wrong-planner"] = build_mcp_config("planner-only", output_dir=base / "cat8_out", max_workers=4, pool_size=2)["mcpServers"]["wrong-planner"]
    mcp_path.write_text(json.dumps(mcp_data, indent=2), encoding="utf-8")

    m_mcp, _, _, _ = _load_mote(mote_src, home)
    work = base / "cat8_direct"
    work.mkdir()
    passed = 0
    try:
        seed_glb = work / "seed.glb"
        t, e = m_mcp.use("sculta", "eval", {"code": "p = box(1,1,0.5) | bevel(all,0.04)", "scene": True, "strict": True, "out": [str(seed_glb)]})
        assert not e, t

        # 100 clipen
        for i in range(per_engine):
            w, h, r = rng.randint(50, 160), rng.randint(40, 110), rng.randint(3, 14)
            code = f'plate = rect({w},{h},at=(10,10)) | fill("#778899") | fillet(all,{r},shape="g2")'
            m_mcp.use("clipen", "tx", {"action": "reset"})
            t, e = m_mcp.use("clipen", "eval", {"code": code, "strict": True})
            assert not e, t
            d_svg = work / f"c_{i}.svg"
            t, e = m_mcp.use("clipen", "export", {"format": "svg", "path": str(d_svg)})
            assert not e, t
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "d_clip", "goals": ["g"], "products": {"g": {"engine": "clipen", "code": code, "output": f"c_{i}.svg"}}})
            assert not ep, tp
            p_svg = _verify_file(json.loads(tp), "g", "file", b"<svg")
            assert d_svg.read_bytes() == p_svg.read_bytes()
            passed += 1

        # 100 sculta
        for i in range(per_engine):
            x, y, z = round(rng.uniform(0.3, 2.2), 3), round(rng.uniform(0.3, 2.2), 3), round(rng.uniform(0.2, 1.1), 3)
            code = f"part = box({x},{y},{z}) | bevel(all,0.03)"
            d_glb = work / f"s_{i}.glb"
            m_mcp.use("sculta", "tx", {"action": "reset"})
            t, e = m_mcp.use("sculta", "eval", {"code": code, "scene": True, "strict": True, "out": [str(d_glb)]})
            assert not e, t
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "d_sc", "goals": ["g"], "products": {"g": {"engine": "sculta", "code": code, "output": f"s_{i}.glb"}}})
            assert not ep, tp
            p_glb = _verify_file(json.loads(tp), "g", "file", b"glTF")
            assert d_glb.read_bytes() == p_glb.read_bytes()
            passed += 1

        # 100 hullyeah
        for i in range(per_engine):
            hulls = rng.randint(2, 6)
            d_glb = work / f"h_{i}.glb"
            m_mcp.use("hullyeah", "tx", {"action": "reset"})
            t, e = m_mcp.use("hullyeah", "eval", {"code": f'asset = load("{seed_glb}") | fix_normals() | decompose(per_part=true,max_hulls={hulls})'})
            assert not e, t
            t, e = m_mcp.use("hullyeah", "export", {"path": str(d_glb)})
            assert not e, t
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "d_hy", "goals": ["g"], "inputs": {"seed": str(seed_glb)}, "products": {"g": {"engine": "hullyeah", "code": f'asset = load("${{seed}}") | fix_normals() | decompose(per_part=true,max_hulls={hulls})', "output": f"h_{i}.glb"}}})
            assert not ep, tp
            p_glb = _verify_file(json.loads(tp), "g", "file", b"glTF")
            assert d_glb.read_bytes().startswith(b"glTF") and p_glb.read_bytes().startswith(b"glTF")
            passed += 1

        # 100 bonedry
        for i in range(per_engine):
            spd = round(rng.uniform(1.0, 8.0), 2)
            code = f'rig = tree_rig("oak", res=8)\nclip = rig | animate(name="w",duration=1,fps=4) | wind_sway(speed={spd})'
            d_glb = work / f"b_{i}.glb"
            m_mcp.use("bonedry", "tx", {"action": "reset"})
            t, e = m_mcp.use("bonedry", "eval", {"code": code, "strict": True, "out": [str(d_glb)]})
            assert not e, t
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "d_bd", "goals": ["g"], "products": {"g": {"engine": "bonedry", "code": code, "output": f"b_{i}.glb"}}})
            assert not ep, tp
            p_glb = _verify_file(json.loads(tp), "g", "file", b"glTF")
            assert d_glb.read_bytes().startswith(b"glTF") and p_glb.read_bytes().startswith(b"glTF")
            passed += 1

        # 100 jolteon
        for i in range(per_engine):
            az, el = rng.randint(10, 85), rng.randint(15, 48)
            d_png = work / f"j_{i}.png"
            m_mcp.use("jolteon", "tx", {"action": "reset"})
            t, e = m_mcp.use("jolteon", "eval", {"code": _jolt(f'import("{seed_glb}")', az, el, 48)})
            assert not e, t
            t, e = m_mcp.use("jolteon", "export", {"path": str(d_png)})
            assert not e, t
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "d_j", "goals": ["g"], "inputs": {"seed": str(seed_glb)}, "products": {"g": {"engine": "jolteon", "code": _jolt('import("${seed}")', az, el, 48), "output": f"j_{i}.png", "png_size": [48, 48]}}})
            assert not ep, tp
            p_png = _verify_file(json.loads(tp), "g", "file", b"\x89PNG")
            assert d_png.read_bytes() == p_png.read_bytes()
            passed += 1

        # 100 rootcause
        for i in range(per_engine):
            rseed = rng.randint(1, 5000)
            code = f"r = rock(seed={rseed})"
            rc_d = work / f"rc_{i}"
            rc_d.mkdir()
            m_mcp.use("rootcause", "tx", {"op": "reset"})
            t, e = m_mcp.use("rootcause", "eval", {"script": code, "out": ["glb"], "out_dir": str(rc_d)})
            assert not e, t
            d_glb = next(rc_d.glob("*.glb"))
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "d_rc", "goals": ["g"], "products": {"g": {"engine": "rootcause", "code": code, "output": f"rc_{i}.glb"}}})
            assert not ep, tp
            p_glb = _verify_file(json.loads(tp), "g", "file", b"glTF")
            assert d_glb.read_bytes() == p_glb.read_bytes()
            passed += 1
    finally:
        m_mcp.close_all()

    return {"cases": passed, "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10,100-case real-engine fuzz & workflow stress campaign.")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    mote_src = _find_mote_src()
    for eng in ENGINES:
        _discover_binary(eng)

    t_all = time.perf_counter()
    summary: dict[str, Any] = {"seed": args.seed, "categories": {}}

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        runners = [
            ("cat1_protocol_fuzz", lambda: run_cat1_protocol_fuzz(base, args.seed, 2500)),
            ("cat2_dag_session_security_fuzz", lambda: run_cat2_dag_security_fuzz(mote_src, base, args.seed, 3000)),
            ("cat3_real_6engine_workflows", lambda: run_cat3_real_workflows(mote_src, base, args.seed, 1000)),
            ("cat4_rigid_recipe_and_fuzz", lambda: run_cat4_rigid_recipe_fuzz(mote_src, base, args.seed, 500)),
            ("cat5_error_recovery_and_sigterm_soak", lambda: run_cat5_error_recovery_and_sigterm_soak(mote_src, base, args.seed, 500)),
            ("cat6_16thread_multisession_stress", lambda: run_cat6_concurrent_multisession_stress(base, args.seed, 1000)),
            ("cat7_recall_jit_kit_serve_fuzz", lambda: run_cat7_recall_jit_kit_serve_fuzz(mote_src, base, args.seed, 1000)),
            ("cat8_differential_6_engines", lambda: run_cat8_differential_600(mote_src, base, args.seed, 100)),
        ]
        for name, fn in runners:
            res = fn()
            summary["categories"][name] = res
            print(f"[PASS] {name}: {res['cases']} cases in {res['elapsed_s']}s", flush=True)

    summary["total_cases"] = sum(v["cases"] for v in summary["categories"].values())
    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    print("\n=== HEAVY FUZZ CAMPAIGN COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
