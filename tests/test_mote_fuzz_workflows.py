"""1,060-case real-workflow & adversarial fuzzing suite for `mote` <-> `wrong-planner`.

Exercises real `slavingia/mote` (`mote.mcp`, `mote.recall`, `mote.tools`) against all 6 native
Rust engine binaries (`clipen`, `sculta`, `hullyeah`, `bonedry`, `jolteon`, `rootcause`):
  - Suite 1 (200 cases): Real parametric multi-engine workflows & stateful lifecycles via `mote.mcp`
  - Suite 2 (260 cases): JSON-RPC 2.0 stdio framing & protocol fuzzer against live `gateway.py`
  - Suite 3 (320 cases): `achieve` DAG, session, path-traversal, and Pipe-spec mutation fuzzer
  - Suite 4 (160 cases): `mote.recall`, `jit_router`, `mote_kit`, and concurrent multi-session stress
  - Suite 5 (120 cases): Differential direct-engine vs `wrong-planner` verification across all 6 engines

Run directly for a full breakdown:
  MOTE_SRC=... STACK_REPOS=... SCULTA_MCP_BIN=... python3 tests/test_mote_fuzz_workflows.py --seed 42
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugin" / "hooks"))

import jit_router
from planner.engines import ENGINES, _discover_binary
from planner.mote_kit import VARIANTS, measure_prompt_budget, scaffold_mote_home
from planner.server import Operations

SEED = int(os.environ.get("MOTE_FUZZ_SEED", "42"))


def _find_mote_src() -> Path | None:
    env_src = os.environ.get("MOTE_SRC")
    if env_src and (Path(env_src) / "mote" / "mcp.py").is_file():
        return Path(env_src).resolve()
    try:
        mod = importlib.import_module("mote.mcp")
        return Path(mod.__file__).resolve().parents[1]
    except Exception:
        return None


def _has_all_native_engines() -> bool:
    try:
        for eng in ENGINES:
            _discover_binary(eng)
        return True
    except ValueError:
        return False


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

    return m_mcp, m_recall


def _jolt_code(imports: str, az: int, el: int, res: int = 64) -> str:
    return (
        f"{imports}\n"
        f"camera(fov=36) | frame(fill=0.62,az={az},el={el})\n"
        f'env("studio_3point")\n'
        f'render(engine="fast",res=({res},{res}),tone="agx")'
    )


def _check_artifact(tc: unittest.TestCase, response: dict[str, Any], goal: str, slot: str = "file", magic: bytes | None = None) -> Path:
    entry = response["products"][goal]
    path = Path(entry["files"][slot])
    raw = path.read_bytes()
    tc.assertGreater(len(raw), 0, f"empty artifact for {goal}:{slot}")
    tc.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"][slot])
    if magic is not None:
        tc.assertTrue(raw.lstrip().startswith(magic) if magic == b"<svg" else raw.startswith(magic), f"bad magic for {goal}:{slot}: {raw[:16]!r}")
    return path


class MoteProtocolFuzzTest(unittest.TestCase):
    """Suite 2 (260 cases): Runs everywhere against live `gateway.py` stdio process."""

    COUNTS: dict[str, int] = {}

    def test_260_jsonrpc_stdio_protocol_fuzzer(self) -> None:
        rng = random.Random(SEED + 200)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "proto"
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "gateway.py"), "--output", str(out_dir), "--pool-size", "0"],
                cwd=tmp,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                # Handshake
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}) + "\n")
                proc.stdin.flush()
                init_reply = json.loads(proc.stdout.readline())
                self.assertIn("result", init_reply)

                passed = 0
                bad_payloads: list[tuple[str, bool]] = [
                    ("{not json", True),
                    ("[]", True),
                    ("null", True),
                    ("12345", True),
                    ('"string"', True),
                    ("true", True),
                    (json.dumps({"jsonrpc": "2.0", "id": 1}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 2, "method": 999}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 3, "method": ""}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 4, "method": "nope/method"}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call"}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": []}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "bogus"}}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "achieve", "arguments": []}}), True),
                    (json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "achieve", "arguments": "bad"}}), True),
                ]
                for i in range(260):
                    if i < len(bad_payloads):
                        line, expect_reply = bad_payloads[i]
                    else:
                        kind = rng.choice(["notif", "malformed", "bad_method", "bad_call", "ping", "tools_list", "empty_probe", "unicode_id", "huge_junk"])
                        req_id: Any = i + 100
                        if kind == "notif":
                            line = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {"n": i}})
                            expect_reply = False
                        elif kind == "malformed":
                            line = rng.choice(["{", '{"id":1,"method":', "}{", "nan", "[1,2", '{"a":\x00}'])
                            expect_reply = True
                        elif kind == "bad_method":
                            line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": f"fuzz/{rng.randint(0, 9999)}"})
                            expect_reply = True
                        elif kind == "bad_call":
                            bad_args = rng.choice([None, [], "x", 42, {"goals": "not_a_list"}, {"catalog": "nope"}, {"session": "../pwn"}])
                            line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "achieve", "arguments": bad_args}})
                            expect_reply = True
                        elif kind == "ping":
                            line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "ping"})
                            expect_reply = True
                        elif kind == "tools_list":
                            line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}})
                            expect_reply = True
                        elif kind == "empty_probe":
                            line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "achieve", "arguments": {}}})
                            expect_reply = True
                        elif kind == "unicode_id":
                            line = json.dumps({"jsonrpc": "2.0", "id": f"λ-🚀-{i}", "method": "ping"})
                            expect_reply = True
                        else:
                            line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "achieve", "arguments": {"goals": [f"g{'x'*rng.randint(1,500)}"]}}})
                            expect_reply = True

                    proc.stdin.write(line + "\n")
                    proc.stdin.flush()
                    if expect_reply:
                        raw = proc.stdout.readline()
                        self.assertTrue(raw, f"server crashed on fuzz case {i}: {line[:120]!r}")
                        parsed = json.loads(raw)
                        self.assertEqual(parsed.get("jsonrpc"), "2.0")
                    passed += 1

                # Final health ping confirms gateway survived all 260 fuzz inputs intact
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 99999, "method": "ping"}) + "\n")
                proc.stdin.flush()
                self.assertEqual(json.loads(proc.stdout.readline())["id"], 99999)
                self.assertEqual(passed, 260)
                self.COUNTS["suite2_protocol_fuzz"] = passed
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                proc.stdin.close()
                proc.stdout.close()


@unittest.skipUnless(_find_mote_src() is not None and _has_all_native_engines(), "requires local mote checkout and all 6 native engines")
class RealMoteWorkflowAndFuzzSuite(unittest.TestCase):
    """Suites 1, 3, 4, 5 (800 cases) exercising real `mote` + all 6 real Rust engine binaries."""

    COUNTS: dict[str, int] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.mote_src = _find_mote_src()
        assert cls.mote_src is not None
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_200_real_parametric_multi_engine_workflows_via_mote_mcp(self) -> None:
        """Suite 1: 200 real multi-engine parametric workflows through real `mote.mcp`."""
        rng = random.Random(SEED + 100)
        home = self.base / "s1_home"
        scaffold_mote_home(home, variant="planner-only", output_dir=self.base / "s1_out", max_workers=6, pool_size=4)
        m_mcp, _ = _load_mote(self.mote_src, home)
        self.addCleanup(m_mcp.close_all)

        passed = 0

        # 1A: 40 Clipen -> Sculta -> Jolteon workflows
        for i in range(40):
            w, h = rng.randint(90, 180), rng.randint(60, 120)
            r = rng.randint(6, 18)
            hole = rng.randint(8, 18)
            shape = rng.choice(["g2", "circular"])
            az, el = rng.randint(15, 75), rng.randint(18, 45)
            txt, err = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": f"clipen_{i % 5}",
                    "goals": ["profile", "beauty"],
                    "products": {
                        "profile": {
                            "engine": "clipen",
                            "code": f'plate = rect({w}, {h}, at=(20, 20)) | fill("#7a8b99") | fillet(all, {r}, shape="{shape}") | diff(circle({hole}, at=({20 + w // 2}, {20 + h // 2})))',
                            "output": {"sculta": f"p_{i}.sculta", "svg": f"p_{i}.svg"},
                        },
                        "extruded": {"engine": "sculta", "code": "${profile:sculta}", "output": f"p_{i}.glb"},
                        "beauty": {
                            "engine": "jolteon",
                            "code": _jolt_code('import("${extruded}")', az, el),
                            "output": f"p_{i}.png",
                            "png_size": [64, 64],
                        },
                    },
                },
            )
            self.assertFalse(err, f"1A[{i}] failed: {txt}")
            res = json.loads(txt)
            _check_artifact(self, res, "profile", "svg", b"<svg")
            _check_artifact(self, res, "beauty", "file", b"\x89PNG")
            passed += 1

        # 1B: 40 Sculta -> Hullyeah -> Sculta load_scene -> Jolteon workflows
        for i in range(40):
            bx = round(rng.uniform(0.7, 1.4), 3)
            by = round(rng.uniform(0.6, 1.1), 3)
            bz = round(rng.uniform(0.15, 0.35), 3)
            pr = round(rng.uniform(0.08, 0.16), 3)
            hulls = rng.randint(2, 4)
            az, el = rng.randint(20, 80), rng.randint(20, 42)
            txt, err = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": f"hull_{i % 5}",
                    "goals": ["clean", "render"],
                    "products": {
                        "raw": {
                            "engine": "sculta",
                            "code": f"base = box({bx},{by},{bz})\npost = cyl({pr},0.45,at=(0.15,0,{bz/2 + 0.225:.3f}))",
                            "output": f"raw_{i}.glb",
                        },
                        "cond": {
                            "engine": "hullyeah",
                            "code": f'asset = load("${{raw}}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true,max_hulls={hulls})',
                            "output": f"cond_{i}.glb",
                        },
                        "clean": {"engine": "sculta", "code": 'load_scene("${cond}")', "output": f"clean_{i}.glb"},
                        "render": {
                            "engine": "jolteon",
                            "code": _jolt_code('import("${clean}")', az, el),
                            "output": f"r_{i}.png",
                            "png_size": [64, 64],
                        },
                    },
                },
            )
            self.assertFalse(err, f"1B[{i}] failed: {txt}")
            res = json.loads(txt)
            _check_artifact(self, res, "clean", "file", b"glTF")
            _check_artifact(self, res, "render", "file", b"\x89PNG")
            passed += 1

        # 1C: 30 Rootcause + Sculta -> Jolteon hero(false) composites
        for i in range(30):
            rseed = rng.randint(1, 500)
            sx = round(rng.uniform(1.2, 2.4), 2)
            sy = round(rng.uniform(1.0, 2.0), 2)
            az = rng.randint(10, 85)
            txt, err = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": f"rc_{i % 4}",
                    "goals": ["world", "scene"],
                    "products": {
                        "world": {"engine": "rootcause", "code": f"alpine = rock(seed={rseed})", "output": f"w_{i}.glb"},
                        "struct": {"engine": "sculta", "code": f"pav = box({sx},{sy},0.8,at=(0,-3.2,0.4)) | shell(0.1)", "output": f"s_{i}.glb"},
                        "scene": {
                            "engine": "jolteon",
                            "code": _jolt_code('import("${world}") | hero(false)\nimport("${struct}")', az, 28),
                            "output": f"sc_{i}.png",
                            "png_size": [64, 64],
                        },
                    },
                },
            )
            self.assertFalse(err, f"1C[{i}] failed: {txt}")
            res = json.loads(txt)
            _check_artifact(self, res, "world", "file", b"glTF")
            _check_artifact(self, res, "scene", "file", b"\x89PNG")
            passed += 1

        # 1D: 30 BoneDry -> Sculta load_solid / Hullyeah -> Jolteon workflows
        for i in range(30):
            spd = round(rng.uniform(2.0, 7.5), 2)
            species = rng.choice(["oak", "pine"])
            az = rng.randint(15, 75)
            txt, err = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": f"bd_{i % 4}",
                    "goals": ["static", "shot"],
                    "products": {
                        "rig": {
                            "engine": "bonedry",
                            "code": f'r = tree_rig("{species}", res=8)\nclip = r | animate(name="w",duration=1,fps=4) | wind_sway(speed={spd})',
                            "output": f"t_{i}.glb",
                        },
                        "static": {"engine": "sculta", "code": 's = load_solid("${rig}")', "output": f"st_{i}.glb"},
                        "shot": {
                            "engine": "jolteon",
                            "code": _jolt_code('import("${static}")', az, 22),
                            "output": f"sh_{i}.png",
                            "png_size": [64, 64],
                        },
                    },
                },
            )
            self.assertFalse(err, f"1D[{i}] failed: {txt}")
            res = json.loads(txt)
            _check_artifact(self, res, "static", "file", b"glTF")
            _check_artifact(self, res, "shot", "file", b"\x89PNG")
            passed += 1

        # 1E: 30 wide parallel fan-out DAGs (4 independent branches -> 1 composite)
        for i in range(30):
            b1 = round(rng.uniform(0.4, 0.9), 2)
            b2 = round(rng.uniform(0.3, 0.8), 2)
            rseed = rng.randint(10, 999)
            txt, err = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": f"fan_{i % 3}",
                    "goals": ["prof", "p1", "p2", "rock", "comp"],
                    "products": {
                        "prof": {"engine": "clipen", "code": f'q = rect({60 + i % 30}, 40) | fill("#667788")', "output": f"f_{i}.svg"},
                        "p1": {"engine": "sculta", "code": f"a = box({b1},{b1},0.4,at=(0,-3.4,0.2)) | bevel(all,0.03)", "output": f"a_{i}.glb"},
                        "p2": {"engine": "sculta", "code": f"b = cyl({b2/2:.3f},0.7,at=(1.2,-3.4,0.35))", "output": f"b_{i}.glb"},
                        "rock": {"engine": "rootcause", "code": f"rk = rock(seed={rseed})", "output": f"rk_{i}.glb"},
                        "comp": {
                            "engine": "jolteon",
                            "code": _jolt_code('import("${rock}") | hero(false)\nimport("${p1}")\nimport("${p2}")', 36, 26),
                            "output": f"c_{i}.png",
                            "png_size": [64, 64],
                        },
                    },
                },
            )
            self.assertFalse(err, f"1E[{i}] failed: {txt}")
            res = json.loads(txt)
            self.assertEqual(res["ran"], ["prof", "p1", "p2", "rock", "comp"])
            _check_artifact(self, res, "comp", "file", b"\x89PNG")
            passed += 1

        # 1F: 30 multi-turn stateful lifecycles (cold -> comment early-cutoff -> v2 -> CAS revert A->B->A)
        for i in range(30):
            sess = f"life_{i}"
            w1 = round(rng.uniform(0.8, 1.5), 3)
            w2 = round(w1 + 0.4, 3)
            prod_v1 = {
                "solid": {"engine": "sculta", "code": f"part = box({w1}, 1.0, 0.5) | bevel(all, 0.04)\n# comment v1", "output": "s.glb"},
                "view": {"engine": "jolteon", "code": _jolt_code('import("${solid}")', 32, 24), "output": "v.png", "png_size": [64, 64]},
            }
            t1, e1 = m_mcp.use("wrong-planner", "achieve", {"session": sess, "goals": ["view"], "products": prod_v1})
            self.assertFalse(e1, t1)
            r1 = json.loads(t1)
            self.assertEqual(r1["ran"], ["solid", "view"])

            # Comment-only upstream edit -> early cutoff skips Jolteon!
            t_ec, e_ec = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": sess,
                    "revision": r1["revision"],
                    "receipt": "changed",
                    "goals": ["view"],
                    "products": {"solid": {"engine": "sculta", "code": f"part = box({w1}, 1.0, 0.5) | bevel(all, 0.04)\n# comment changed only", "output": "s.glb"}},
                },
            )
            self.assertFalse(e_ec, t_ec)
            r_ec = json.loads(t_ec)
            self.assertEqual(r_ec["ran"], ["solid"])

            # True geometry edit v2 -> rebuilds both
            t2, e2 = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": sess,
                    "revision": r_ec["revision"],
                    "goals": ["view"],
                    "products": {"solid": {"engine": "sculta", "code": f"part = box({w2}, 1.0, 0.5) | bevel(all, 0.04)", "output": "s.glb"}},
                },
            )
            self.assertFalse(e2, t2)
            r2 = json.loads(t2)
            self.assertEqual(r2["ran"], ["solid", "view"])
            self.assertNotEqual(r2["products"]["view"]["sha256"], r1["products"]["view"]["sha256"])

            # Revert back to v1 -> 0ms multi-revision CAS hit (`ran == []`)!
            t_rev, e_rev = m_mcp.use(
                "wrong-planner",
                "achieve",
                {
                    "session": sess,
                    "revision": r2["revision"],
                    "receipt": "changed",
                    "goals": ["view"],
                    "products": {"solid": prod_v1["solid"]},
                },
            )
            self.assertFalse(e_rev, t_rev)
            r_rev = json.loads(t_rev)
            self.assertEqual(r_rev["ran"], [])
            self.assertEqual(r_rev["products"]["view"]["sha256"], r1["products"]["view"]["sha256"])
            passed += 1

        self.assertEqual(passed, 200)
        self.COUNTS["suite1_real_workflows"] = passed

    def test_320_achieve_dag_session_security_fuzzer(self) -> None:
        """Suite 3: 320 adversarial DAG, session, path-traversal, and Pipe-spec fuzz cases via `mote.mcp`."""
        rng = random.Random(SEED + 300)
        home = self.base / "s3_home"
        out_root = self.base / "s3_out"
        scaffold_mote_home(home, variant="planner-only", output_dir=out_root, max_workers=2, pool_size=1)
        m_mcp, _ = _load_mote(self.mote_src, home)
        self.addCleanup(m_mcp.close_all)

        # Establish revision 1 in session "guard"
        init_txt, init_err = m_mcp.use(
            "wrong-planner",
            "achieve",
            {"session": "guard", "goals": ["ok"], "products": {"ok": {"engine": "sculta", "code": "p = box(1,1,1)", "output": "ok.glb"}}},
        )
        self.assertFalse(init_err, init_txt)
        guard_rev = json.loads(init_txt)["revision"]

        escape_marker = self.base / "SHOULD_NEVER_EXIST.glb"
        passed = 0

        categories = [
            "self_cycle", "two_cycle", "three_cycle", "missing_dep", "bad_slot",
            "path_traversal", "abs_path", "nul_output", "bad_session", "bad_engine",
            "depends_key", "bad_revision", "bad_receipt", "bad_plan_only", "bad_refresh",
            "bad_png_size", "bad_world_offset", "kind_mismatch", "inline_export",
            "jolt_camera_az", "jolt_unpiped_frame", "jolt_load_verb", "hull_import_verb",
            "sculta_attr_mat", "rootcause_bare_var", "script_path_dsl", "unknown_opt",
            "empty_goals", "bad_products_type", "bad_catalog",
        ]

        for i in range(320):
            cat = categories[i % len(categories)]
            args: dict[str, Any] = {"session": "guard"}
            if cat == "self_cycle":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": 'p = load("${a}")', "output": "a.glb"}})
            elif cat == "two_cycle":
                args.update(goals=["a"], products={
                    "a": {"engine": "sculta", "code": 'p = load("${b}")', "output": "a.glb"},
                    "b": {"engine": "sculta", "code": 'q = load("${a}")', "output": "b.glb"},
                })
            elif cat == "three_cycle":
                args.update(goals=["a"], products={
                    "a": {"engine": "sculta", "code": 'p = load("${b}")', "output": "a.glb"},
                    "b": {"engine": "sculta", "code": 'q = load("${c}")', "output": "b.glb"},
                    "c": {"engine": "sculta", "code": 'r = load("${a}")', "output": "c.glb"},
                })
            elif cat == "missing_dep":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": f'p = load("${{ghost_{i}}}")', "output": "a.glb"}})
            elif cat == "bad_slot":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": 'p = load("${ok:nosuchslot}")', "output": "a.glb"}})
            elif cat == "path_traversal":
                evil = rng.choice(["../SHOULD_NEVER_EXIST.glb", "../../etc/passwd", "sub/../../SHOULD_NEVER_EXIST.glb", ".."])
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": "p = box(1,1,1)", "output": evil}})
            elif cat == "abs_path":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": "p = box(1,1,1)", "output": str(escape_marker)}})
            elif cat == "nul_output":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": "p = box(1,1,1)", "output": f"bad\x00_{i}.glb"}})
            elif cat == "bad_session":
                args["session"] = rng.choice(["", "../pwn", "a/b", "a\\b", "..", "a..b", ".dot", "-dash", "x" * 70, "bad\x00s", 123, ["s"]])
                args["goals"] = ["ok"]
            elif cat == "bad_engine":
                args.update(goals=["a"], products={"a": {"engine": f"unknown_{i}", "code": "x=1", "output": "a.glb"}})
            elif cat == "depends_key":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "depends": ["ok"], "code": "p = box(1,1,1)", "output": "a.glb"}})
            elif cat == "bad_revision":
                args.update(goals=["ok"], revision=rng.choice([999, -1, "1", True, 1.5]))
            elif cat == "bad_receipt":
                args.update(goals=["ok"], receipt=rng.choice(["none", "delta", 123, True]))
            elif cat == "bad_plan_only":
                args.update(goals=["ok"], plan_only=rng.choice(["true", 1, []]))
            elif cat == "bad_refresh":
                args.update(goals=["ok"], refresh=rng.choice(["false", 0, {}]))
            elif cat == "bad_png_size":
                args.update(goals=["r"], products={"r": {"engine": "jolteon", "code": _jolt_code('import("${ok}")', 30, 25, 64), "output": "r.png", "png_size": [128, 128]}})
            elif cat == "bad_world_offset":
                args.update(goals=["ok"], world_offset=rng.choice([[1, 2], [1, "x", 3], "bad", [float("nan"), 0, 0]]))
            elif cat == "kind_mismatch":
                args.update(goals=["b"], products={
                    "a": {"engine": "sculta", "kind": "skinned", "code": "p = box(1,1,1)", "output": "a.glb"},
                    "b": {"engine": "sculta", "requires": {"a": "cad"}, "code": 'q = load("${a}")', "output": "b.glb"},
                })
            elif cat == "inline_export":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": 'p = box(1,1,1)\nexport(p, "a.glb")', "output": "a.glb"}})
            elif cat == "jolt_camera_az":
                args.update(goals=["r"], products={"r": {"engine": "jolteon", "code": 'import("${ok}")\ncamera(fov=36, az=30, el=25)\nrender(engine="fast",res=(64,64))', "output": "r.png"}})
            elif cat == "jolt_unpiped_frame":
                args.update(goals=["r"], products={"r": {"engine": "jolteon", "code": 'import("${ok}")\ncamera(fov=36)\nframe(fill=0.6,az=30,el=25)\nrender(engine="fast",res=(64,64))', "output": "r.png"}})
            elif cat == "jolt_load_verb":
                args.update(goals=["r"], products={"r": {"engine": "jolteon", "code": 'load("${ok}")\nrender(engine="fast",res=(64,64))', "output": "r.png"}})
            elif cat == "hull_import_verb":
                args.update(goals=["h"], products={"h": {"engine": "hullyeah", "code": 'import("${ok}")', "output": "h.glb"}})
            elif cat == "sculta_attr_mat":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "code": 'p = box(1,1,1)\np.material = "steel"', "output": "a.glb"}})
            elif cat == "rootcause_bare_var":
                args.update(goals=["w"], products={"w": {"engine": "rootcause", "code": "r = rock(seed=1)\nr", "output": "w.glb"}})
            elif cat == "script_path_dsl":
                args.update(goals=["a"], products={"a": {"engine": "sculta", "script_path": "p = box(1,1,1)", "output": "a.glb"}})
            elif cat == "unknown_opt":
                args.update(goals=["ok"], unknown_option_xyz=i)
            elif cat == "empty_goals":
                args.update(goals=[])
            elif cat == "bad_products_type":
                args.update(goals=["ok"], products=rng.choice([[], "bad", 42]))
            elif cat == "bad_catalog":
                args.update(catalog=rng.choice(["nope", [], ["sculta", "nope"], 123]))

            txt, err = m_mcp.use("wrong-planner", "achieve", args)
            self.assertTrue(err, f"3[{i}:{cat}] expected error but succeeded: {txt}")
            passed += 1

        # Verify zero filesystem escapes and session "guard" revision completely untouched!
        self.assertFalse(escape_marker.exists())
        probe_txt, probe_err = m_mcp.use("wrong-planner", "achieve", {"session": "guard"})
        self.assertFalse(probe_err, probe_txt)
        self.assertEqual(json.loads(probe_txt)["revision"], guard_rev)
        self.assertEqual(passed, 320)
        self.COUNTS["suite3_dag_session_security_fuzz"] = passed

    def test_160_mote_recall_jit_router_kit_and_concurrency_fuzzer(self) -> None:
        """Suite 4: 60 recall/JIT cases + 50 mote_kit fuzz cases + 50 concurrent multi-session real-engine runs."""
        rng = random.Random(SEED + 400)
        home = self.base / "s4_home"
        scaffold_mote_home(home, variant="planner-only", output_dir=self.base / "s4_out")
        _, m_recall = _load_mote(self.mote_src, home)

        os.environ["PLUGIN_DATA"] = str(self.base / "s4_jit")
        self.addCleanup(lambda: os.environ.pop("PLUGIN_DATA", None))

        passed = 0

        # 4A: 30 3D recall + JIT tests (recall covers single- AND multi-engine; JIT covers multi-engine prompts)
        queries_3d = [
            ("clipen g2 fillet faceplate extrude in sculta and render in jolteon", "clipen", True),
            ("sculta bevel shell cut", "sculta", False),
            ("hullyeah uv_pack bake_maps decompose and render in jolteon", "hullyeah", True),
            ("bonedry rig_from_parts joint actuate hinge with ucx collision hulls", "bonedry", True),
            ("jolteon camera frame hero render of a sculta bracket", "jolteon", True),
            ("rootcause uplift_ridge erode_analytical stamp_pad with sculta pavilion", "rootcause", True),
            ("rigid mechanism bind_clip animated preview hinge ucx_ orm", "bind_clip", True),
            ("load_scene strips ucx collision hulls re-import conditioned glb", "load_scene", True),
            ("typed alternatives kind requires pruned skinned cad routing", "requires", True),
            ("incremental revision receipt changed achieve", "receipt", False),
        ]
        for i in range(30):
            q, expected, expect_jit = queries_3d[i % len(queries_3d)]
            noise = rng.choice(["please help with", "how do I wire", "syntax for", "debug"])
            rec = m_recall.recall(f"{noise} {q}")
            self.assertIn(expected, rec.lower(), f"4A[{i}] recall missed {expected!r}")
            if expect_jit:
                jit_res = jit_router.route_payload({"conversationId": f"s4_3d_{i}", "invocationNum": 0, "lastUserInput": f"Build a 3D workflow using {q}"})
                self.assertIn("injectSteps", jit_res, f"4A[{i}] jit missed 3D prompt {q!r}")
            passed += 1

        # 4B: 30 adversarial coding negative-control prompts (must have 0% JIT false positives & no recall crash)
        neg_templates = [
            "Fix the CSS cascade overflow on PNG thumbnails in React component #{i}",
            "Migrate SQLAlchemy ORM schema and run pytest via uvx on branch #{i}",
            "Profile B-tree lookup and step through binary search in lldb #{i}",
            "Render an SVG chart in React and save a PNG screenshot with Playwright #{i}",
            "Refactor Redis HTTP response cache invalidation in service #{i}",
            "Debug Docker compose network bridge timeout in staging #{i}",
        ]
        for i in range(30):
            prompt = neg_templates[i % len(neg_templates)].format(i=i)
            jit_res = jit_router.route_payload({"conversationId": f"s4_neg_{i}", "invocationNum": 0, "lastUserInput": prompt})
            self.assertEqual(jit_res, {}, f"4B[{i}] JIT false positive on {prompt!r}")
            rec = m_recall.recall(prompt)
            self.assertIsInstance(rec, str)
            passed += 1

        # 4C: 50 mote_kit variant/config/budget fuzz cases
        for i in range(50):
            if i % 10 == 9:
                with self.assertRaises(ValueError):
                    scaffold_mote_home(self.base / f"bad_kit_{i}", variant=f"invalid_{i}")
            else:
                v = VARIANTS[i % len(VARIANTS)]
                hdir = self.base / f"kit_{i}"
                s = scaffold_mote_home(
                    hdir,
                    variant=v,
                    max_workers=rng.choice([None, 1, 2, 4]),
                    pool_size=rng.choice([None, 0, 2]),
                    seed_skill_files=bool(i % 2 == 0),
                )
                b = measure_prompt_budget(hdir)
                self.assertEqual(s["variant"], v)
                self.assertLessEqual(b["body_prompt_chars"], 4000)
                self.assertEqual(b["skills_prompt_chars"], 0)
            passed += 1

        # 4D: 50 concurrent real-engine multi-session runs (10 rounds x 5 threads sharing 1 Operations + WorkerPool)
        ops = Operations(self.base / "s4_conc", max_workers=6, max_idle_per_engine=4)
        self.addCleanup(ops.close)
        for rd in range(10):
            def _worker(tid: int, rnum: int = rd) -> tuple[int, dict[str, Any]]:
                sess = f"conc_u{tid}"
                sz = round(0.5 + 0.1 * tid + 0.03 * rnum, 3)
                res = ops.execute_request(
                    "achieve",
                    {
                        "session": sess,
                        "revision": rnum,
                        "goals": ["solid"],
                        "products": {"solid": {"engine": "sculta", "code": f"p = box({sz}, 1.0, 0.5)", "output": "p.glb"}},
                    },
                )
                return tid, res

            with ThreadPoolExecutor(max_workers=5) as ex:
                outs = list(ex.map(_worker, range(5)))
            shas = set()
            for tid, res in outs:
                self.assertEqual(res["session"], f"conc_u{tid}")
                self.assertEqual(res["revision"], rd + 1)
                _check_artifact(self, res, "solid", "file", b"glTF")
                shas.add(res["products"]["solid"]["sha256"]["file"])
                passed += 1
            self.assertEqual(len(shas), 5, f"4D round {rd}: session outputs collided!")

        self.assertEqual(passed, 160)
        self.COUNTS["suite4_recall_kit_concurrency"] = passed

    def test_120_differential_direct_engine_vs_planner_via_mote_mcp(self) -> None:
        """Suite 5: 120 differential tests (20 per engine x 6 engines) comparing direct `mote.mcp` vs `wrong-planner`."""
        rng = random.Random(SEED + 500)
        home = self.base / "s5_home"
        # Hybrid home with planner + all 6 direct servers wired into mcp.json
        scaffold_mote_home(home, variant="per-engine-direct")
        mcp_path = home / "mcp.json"
        mcp_data = json.loads(mcp_path.read_text(encoding="utf-8"))
        from planner.mote_kit import build_mcp_config

        planner_cfg = build_mcp_config("planner-only", output_dir=self.base / "s5_planner_out", max_workers=4, pool_size=2)
        mcp_data["mcpServers"]["wrong-planner"] = planner_cfg["mcpServers"]["wrong-planner"]
        mcp_path.write_text(json.dumps(mcp_data, indent=2), encoding="utf-8")

        m_mcp, _ = _load_mote(self.mote_src, home)
        self.addCleanup(m_mcp.close_all)

        work = self.base / "s5_direct"
        work.mkdir()
        passed = 0

        # Pre-generate 1 seed GLB for Hullyeah & Jolteon direct inputs
        seed_glb = work / "seed.glb"
        t_s, e_s = m_mcp.use("sculta", "eval", {"code": "p = box(1,1,0.5) | bevel(all,0.04)", "scene": True, "strict": True, "out": [str(seed_glb)]})
        self.assertFalse(e_s, t_s)

        # 20 x clipen
        for i in range(20):
            w, h = rng.randint(60, 140), rng.randint(40, 100)
            code = f'plate = rect({w},{h},at=(10,10)) | fill("#8899aa") | fillet(all,6,shape="g2")'
            # Direct
            t1, e1 = m_mcp.use("clipen", "tx", {"action": "reset"})
            self.assertFalse(e1, t1)
            t2, e2 = m_mcp.use("clipen", "eval", {"code": code, "strict": True})
            self.assertFalse(e2, t2)
            d_svg = work / f"clip_{i}.svg"
            t3, e3 = m_mcp.use("clipen", "export", {"format": "svg", "path": str(d_svg)})
            self.assertFalse(e3, t3)
            # Planner
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "diff_clip", "goals": ["g"], "products": {"g": {"engine": "clipen", "code": code, "output": f"p_{i}.svg"}}})
            self.assertFalse(ep, tp)
            p_svg = _check_artifact(self, json.loads(tp), "g", "file", b"<svg")
            self.assertEqual(d_svg.read_bytes(), p_svg.read_bytes())
            passed += 1

        # 20 x sculta
        for i in range(20):
            x, y, z = round(rng.uniform(0.4, 2.0), 3), round(rng.uniform(0.4, 2.0), 3), round(rng.uniform(0.2, 1.0), 3)
            code = f"part = box({x},{y},{z}) | bevel(all,0.03)"
            d_glb = work / f"sc_{i}.glb"
            m_mcp.use("sculta", "tx", {"action": "reset"})
            t, e = m_mcp.use("sculta", "eval", {"code": code, "scene": True, "strict": True, "out": [str(d_glb)]})
            self.assertFalse(e, t)
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "diff_sc", "goals": ["g"], "products": {"g": {"engine": "sculta", "code": code, "output": f"s_{i}.glb"}}})
            self.assertFalse(ep, tp)
            p_glb = _check_artifact(self, json.loads(tp), "g", "file", b"glTF")
            self.assertEqual(d_glb.read_bytes(), p_glb.read_bytes())
            passed += 1

        # 20 x hullyeah
        for i in range(20):
            hulls = rng.randint(2, 5)
            d_code = f'asset = load("{seed_glb}") | fix_normals() | decompose(per_part=true,max_hulls={hulls})'
            p_code = f'asset = load("${{seed}}") | fix_normals() | decompose(per_part=true,max_hulls={hulls})'
            d_glb = work / f"hy_{i}.glb"
            m_mcp.use("hullyeah", "tx", {"action": "reset"})
            t1, e1 = m_mcp.use("hullyeah", "eval", {"code": d_code})
            self.assertFalse(e1, t1)
            t2, e2 = m_mcp.use("hullyeah", "export", {"path": str(d_glb)})
            self.assertFalse(e2, t2)
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "diff_hy", "goals": ["g"], "inputs": {"seed": str(seed_glb)}, "products": {"g": {"engine": "hullyeah", "code": p_code, "output": f"h_{i}.glb"}}})
            self.assertFalse(ep, tp)
            p_glb = _check_artifact(self, json.loads(tp), "g", "file", b"glTF")
            self.assertTrue(d_glb.read_bytes().startswith(b"glTF") and p_glb.read_bytes().startswith(b"glTF"))
            passed += 1

        # 20 x bonedry
        for i in range(20):
            spd = round(rng.uniform(1.5, 6.5), 2)
            code = f'rig = tree_rig("oak", res=8)\nclip = rig | animate(name="w",duration=1,fps=4) | wind_sway(speed={spd})'
            d_glb = work / f"bd_{i}.glb"
            m_mcp.use("bonedry", "tx", {"action": "reset"})
            t, e = m_mcp.use("bonedry", "eval", {"code": code, "strict": True, "out": [str(d_glb)]})
            self.assertFalse(e, t)
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "diff_bd", "goals": ["g"], "products": {"g": {"engine": "bonedry", "code": code, "output": f"b_{i}.glb"}}})
            self.assertFalse(ep, tp)
            p_glb = _check_artifact(self, json.loads(tp), "g", "file", b"glTF")
            self.assertTrue(d_glb.read_bytes().startswith(b"glTF") and p_glb.read_bytes().startswith(b"glTF"))
            passed += 1

        # 20 x jolteon
        for i in range(20):
            az, el = rng.randint(10, 80), rng.randint(15, 45)
            d_code = _jolt_code(f'import("{seed_glb}")', az, el, 64)
            p_code = _jolt_code('import("${seed}")', az, el, 64)
            d_png = work / f"j_{i}.png"
            m_mcp.use("jolteon", "tx", {"action": "reset"})
            t1, e1 = m_mcp.use("jolteon", "eval", {"code": d_code})
            self.assertFalse(e1, t1)
            t2, e2 = m_mcp.use("jolteon", "export", {"path": str(d_png)})
            self.assertFalse(e2, t2)
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "diff_j", "goals": ["g"], "inputs": {"seed": str(seed_glb)}, "products": {"g": {"engine": "jolteon", "code": p_code, "output": f"j_{i}.png", "png_size": [64, 64]}}})
            self.assertFalse(ep, tp)
            p_png = _check_artifact(self, json.loads(tp), "g", "file", b"\x89PNG")
            self.assertEqual(d_png.read_bytes(), p_png.read_bytes())
            passed += 1

        # 20 x rootcause
        for i in range(20):
            rseed = rng.randint(1, 500)
            code = f"r = rock(seed={rseed})"
            rc_dir = work / f"rc_{i}"
            rc_dir.mkdir()
            m_mcp.use("rootcause", "tx", {"op": "reset"})
            t, e = m_mcp.use("rootcause", "eval", {"script": code, "out": ["glb"], "out_dir": str(rc_dir)})
            self.assertFalse(e, t)
            d_glbs = list(rc_dir.glob("*.glb"))
            self.assertEqual(len(d_glbs), 1)
            tp, ep = m_mcp.use("wrong-planner", "achieve", {"session": "diff_rc", "goals": ["g"], "products": {"g": {"engine": "rootcause", "code": code, "output": f"rc_{i}.glb"}}})
            self.assertFalse(ep, tp)
            p_glb = _check_artifact(self, json.loads(tp), "g", "file", b"glTF")
            self.assertEqual(d_glbs[0].read_bytes(), p_glb.read_bytes())
            passed += 1

        self.assertEqual(passed, 120)
        self.COUNTS["suite5_differential_6_engines"] = passed


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Run 1,060 real-workflow & fuzz tests for mote <-> wrong-planner.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    os.environ["MOTE_FUZZ_SEED"] = str(args.seed)
    globals()["SEED"] = args.seed

    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0

    counts = {**MoteProtocolFuzzTest.COUNTS, **RealMoteWorkflowAndFuzzSuite.COUNTS}
    total_cases = sum(counts.values())
    print("\n=== MOTE + WRONG-PLANNER FUZZ & WORKFLOW SUMMARY ===")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} passed")
    print(f"  TOTAL CASES: {total_cases} in {elapsed:.2f}s (seed={args.seed})")
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    _run_cli()
