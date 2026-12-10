"""Comprehensive `mote` (slavingia/mote) <-> `wrong-planner` MCP integration tests.

Covers:
  1. Core `wrong-planner` compatibility with `mote`'s lazy MCP client (160-char description,
     empty-args discovery probe, multi-session isolation, SIGTERM WorkerPool cleanup, and
     `mote_kit` scaffolding across all 5 integration variants).
  2. Live tests importing the real `mote` runtime (`mote.mcp`, `mote.recall`, `mote.tools`,
     `mote.serve`, `mote.home`) against all 6 real Rust engine MCP binaries when `MOTE_SRC`
     (or a local `mote` checkout) and native binaries are present.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))

from planner.client import Client
from planner.engines import ENGINES, _discover_binary
from planner.mote_kit import (
    VARIANTS,
    build_mcp_config,
    measure_prompt_budget,
    render_body_routing,
    scaffold_mote_home,
)
from planner.server import PLANNER, Operations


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


def _child_pids(parent_pid: int) -> list[int]:
    res = subprocess.run(["pgrep", "-P", str(parent_pid)], capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        return []
    return [int(x) for x in res.stdout.strip().splitlines() if x.strip().isdigit()]


def _load_mote_in_home(mote_src: Path, home_dir: Path):
    """Import/reload `mote` modules bound to `home_dir` cleanly."""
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
    import mote.serve as m_serve
    import mote.state as m_state
    import mote.tools as m_tools

    return m_home, m_mcp, m_recall, m_serve, m_state, m_tools


class MoteCompatibilityCoreTest(unittest.TestCase):
    """Runs everywhere (CI + local) with zero external dependencies."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_planner_description_fits_mote_160_char_signature_budget(self) -> None:
        head = " ".join(PLANNER["description"].split())[:160]
        self.assertIn('{"catalog":"cards"}', head)
        self.assertIn("${goal}", head)
        self.assertIn("Sculta", head)
        self.assertIn("Jolteon", head)

    def test_empty_args_probe_returns_actionable_discovery_not_error(self) -> None:
        out_dir = self.base / "probe_out"
        client = Client([sys.executable, str(ROOT / "gateway.py"), "--output", str(out_dir)], self.base)
        self.addCleanup(client.close)

        # Pure empty probe (what mote sends when probing an optional-arg tool) succeeds cleanly
        probe = json.loads(client.call("achieve"))
        self.assertIn("cards", probe["hint"])
        self.assertEqual(probe["engines"], list(ENGINES))
        self.assertEqual(probe["revision"], 0)
        self.assertIn("goals", probe["example"])

        # Named-session empty probe echoes session & revision
        sess_probe = json.loads(client.call("achieve", session="ada"))
        self.assertEqual(sess_probe["session"], "ada")
        self.assertEqual(sess_probe["revision"], 0)

        # Partial malformed call (products without goals) still errors cleanly
        res = client.request(
            "tools/call",
            {"name": "achieve", "arguments": {"products": {"a": {"engine": "sculta", "code": "x=1", "output": "a.glb"}}}},
        )
        self.assertTrue(res.get("isError"))

    def test_sigterm_shuts_down_worker_pool_with_zero_orphans(self) -> None:
        from tests.test_unit_dag import MOCK_MCP_SERVER

        pid_log = self.base / "worker_pids.txt"
        pid_hook = f'import os\nwith open({str(pid_log)!r}, "a") as _f: _f.write(f"{{os.getpid()}}\\n")\n'
        bindir = self.base / "bin"
        bindir.mkdir()
        mock_bin = bindir / "sculta-mcp"
        lines = MOCK_MCP_SERVER.splitlines(keepends=True)
        mock_bin.write_text(lines[0] + pid_hook + "".join(lines[1:]), encoding="utf-8")
        mock_bin.chmod(0o755)

        env = dict(os.environ)
        env["SCULTA_MCP_BIN"] = str(mock_bin)
        out_dir = self.base / "sigterm_out"
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "gateway.py"), "--output", str(out_dir), "--pool-size", "2"],
            cwd=self.base,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.addCleanup(lambda: proc.kill() if proc.poll() is None else None)

        def rpc(req_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mote", "version": "0.1"}})
        # Run 2 parallel products so 2 pooled mock workers stay idle inside the gateway
        r = rpc(
            2,
            "tools/call",
            {
                "name": "achieve",
                "arguments": {
                    "goals": ["a", "b"],
                    "products": {
                        "a": {"engine": "sculta", "code": "p = box(1,1,1)", "output": "a.glb"},
                        "b": {"engine": "sculta", "code": "q = box(2,2,2)", "output": "b.glb"},
                    },
                },
            },
        )
        self.assertFalse(r["result"].get("isError"))
        children_before = [int(x) for x in pid_log.read_text(encoding="utf-8").splitlines() if x.strip().isdigit()]
        self.assertGreaterEqual(len(children_before), 1, "expected at least one pooled engine worker alive")

        # Send SIGTERM (exact teardown signal used by mote/mcp.py `self.proc.terminate()`)
        proc.terminate()
        proc.wait(timeout=5)
        if proc.stdin:
            proc.stdin.close()
        if proc.stdout:
            proc.stdout.close()
        time.sleep(0.15)
        # Verify every single pooled worker PID exited cleanly
        survivors = []
        for pid in children_before:
            try:
                os.kill(pid, 0)
                survivors.append(pid)
            except OSError:
                pass
        self.assertEqual(survivors, [], f"orphaned worker PIDs survived SIGTERM: {survivors}")

    def test_multisession_isolation_and_invalid_session_rejection(self) -> None:
        from tests.test_unit_dag import MOCK_MCP_SERVER

        bindir = self.base / "bin"
        bindir.mkdir()
        mock_bin = bindir / "sculta-mcp"
        mock_bin.write_text(MOCK_MCP_SERVER, encoding="utf-8")
        mock_bin.chmod(0o755)
        old = os.environ.get("SCULTA_MCP_BIN")
        os.environ["SCULTA_MCP_BIN"] = str(mock_bin)
        self.addCleanup(lambda: os.environ.pop("SCULTA_MCP_BIN", None) if old is None else os.environ.__setitem__("SCULTA_MCP_BIN", old))

        ops = Operations(self.base / "multi", max_workers=4, max_idle_per_engine=4)
        self.addCleanup(ops.close)

        # Invalid session names rejected with ValueError
        for bad in ("", " ", "../escape", "a/b", "a\\b", "..", "a..b", ".dot", "-dash", "x" * 65, "a\x00b", 123, ["a"]):
            with self.subTest(bad_session=bad):
                with self.assertRaises(ValueError):
                    ops.execute_request("achieve", {"session": bad, "goals": ["x"], "products": {"x": {"engine": "sculta", "code": "a=1", "output": "x.glb"}}})

        # Interleaved sessions keep independent revisions, products, and directories
        r_ada_1 = ops.execute_request(
            "achieve",
            {"session": "ada", "goals": ["p"], "products": {"p": {"engine": "sculta", "code": "ada_v1", "output": "p.glb"}}},
        )
        r_bob_1 = ops.execute_request(
            "achieve",
            {"session": "bob", "goals": ["p"], "products": {"p": {"engine": "sculta", "code": "bob_v1", "output": "p.glb"}}},
        )
        self.assertEqual(r_ada_1["revision"], 1)
        self.assertEqual(r_bob_1["revision"], 1)
        self.assertEqual(r_ada_1["session"], "ada")
        self.assertEqual(r_bob_1["session"], "bob")
        self.assertNotEqual(r_ada_1["products"]["p"]["sha256"], r_bob_1["products"]["p"]["sha256"])
        self.assertIn("/sessions/ada/", r_ada_1["products"]["p"]["files"]["file"])
        self.assertIn("/sessions/bob/", r_bob_1["products"]["p"]["files"]["file"])

        # Updating bob does not touch ada's revision or warm cache
        r_bob_2 = ops.execute_request(
            "achieve",
            {"session": "bob", "revision": 1, "goals": ["p"], "products": {"p": {"engine": "sculta", "code": "bob_v2", "output": "p.glb"}}},
        )
        self.assertEqual(r_bob_2["revision"], 2)
        r_ada_warm = ops.execute_request("achieve", {"session": "ada", "revision": 1, "goals": ["p"]})
        self.assertEqual(r_ada_warm["ran"], [])
        self.assertEqual(r_ada_warm["revision"], 2)
        self.assertEqual(r_ada_warm["products"]["p"]["sha256"], r_ada_1["products"]["p"]["sha256"])

        # Concurrent execution across 8 distinct sessions shares WorkerPool with zero bleed
        def run_user(uid: int) -> tuple[int, dict[str, Any]]:
            res = ops.execute_request(
                "achieve",
                {
                    "session": f"user_{uid}",
                    "goals": ["part"],
                    "products": {"part": {"engine": "sculta", "code": f"payload_user_{uid}", "output": "part.glb"}},
                },
            )
            return uid, res

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(run_user, range(8)))
        for uid, res in results:
            self.assertEqual(res["revision"], 1)
            raw = Path(res["products"]["part"]["files"]["file"]).read_bytes()
            self.assertEqual(raw, f"glTFpayload_user_{uid}".encode("utf-8"))

    def test_mote_kit_scaffolds_all_five_variants_cleanly(self) -> None:
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                home = self.base / f"home_{variant}"
                summary = scaffold_mote_home(home, variant=variant)
                budget = measure_prompt_budget(home)
                self.assertEqual(summary["variant"], variant)
                self.assertTrue((home / "mcp.json").is_file())
                self.assertTrue((home / "config.json").is_file())
                self.assertTrue((home / "SOUL.md").is_file())
                self.assertTrue((home / "BODY.md").is_file())
                self.assertEqual(summary["skills_seeded"], 7)  # 1 master + 6 engines
                self.assertLessEqual(budget["body_prompt_chars"], 4000)
                self.assertEqual(budget["skills_prompt_chars"], 0)
                if variant == "locked-down":
                    self.assertEqual(summary["tools"], ["mcp", "read"])
                else:
                    self.assertEqual(summary["tools"], ["bash", "read", "edit", "mcp"])
                if variant == "per-engine-direct":
                    self.assertEqual(set(summary["servers"]), set(ENGINES))
                elif variant == "hybrid":
                    self.assertEqual(set(summary["servers"]), {"wrong-planner", "sculta", "wrong-systems"})
                else:
                    self.assertEqual(summary["servers"], ["wrong-planner"])

        # CLI entrypoint `gateway.py mote-init` works end-to-end
        cli_home = self.base / "cli_home"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "gateway.py"), "mote-init", "--dir", str(cli_home), "--variant", "mote-serve"],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertEqual(out["variant"], "mote-serve")
        self.assertIn("session", (cli_home / "BODY.md").read_text(encoding="utf-8"))


@unittest.skipUnless(_find_mote_src() is not None and _has_all_native_engines(), "requires local mote checkout and all 6 native engines")
class RealMoteRuntimeIntegrationTest(unittest.TestCase):
    """Exercises real `slavingia/mote` modules directly against real 6-engine Rust binaries."""

    def setUp(self) -> None:
        self.mote_src = _find_mote_src()
        assert self.mote_src is not None
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_real_mote_mcp_planner_only_six_engine_workflows_and_zero_orphan_close(self) -> None:
        home = self.base / "mote_planner_only"
        scaffold_mote_home(home, variant="planner-only", output_dir=self.base / "out_po")
        _, m_mcp, m_recall, _, _, m_tools = _load_mote_in_home(self.mote_src, home)
        self.addCleanup(m_mcp.close_all)

        # 1. Server list + 160-char tool signature + empty probe
        servers_txt, is_err = m_mcp.use()
        self.assertFalse(is_err)
        self.assertEqual(servers_txt, "wrong-planner")

        sig_txt, is_err = m_mcp.use("wrong-planner")
        self.assertFalse(is_err)
        self.assertIn('{"catalog":"cards"}', sig_txt)
        self.assertIn("${goal}", sig_txt)

        probe_txt, is_err = m_mcp.use("wrong-planner", "achieve", {})
        self.assertFalse(is_err)
        probe = json.loads(probe_txt)
        self.assertEqual(probe["engines"], list(ENGINES))

        # 2. Catalog cards & batched native tool schemas
        cards_txt, is_err = m_mcp.use("wrong-planner", "achieve", {"catalog": "cards"})
        self.assertFalse(is_err)
        self.assertEqual(set(json.loads(cards_txt)["engines"]), set(ENGINES))

        # 3. Full 6-engine workflow via real mote.mcp: Clipen -> Sculta -> Hullyeah -> Sculta load_scene + Rootcause -> Jolteon
        res_txt, is_err = m_mcp.use(
            "wrong-planner",
            "achieve",
            {
                "goals": ["profile", "terrain", "clean_part", "beauty"],
                "products": {
                    "profile": {
                        "engine": "clipen",
                        "code": 'plate = rect(120, 80, at=(20, 20)) | fill("#64748b") | fillet(all, 14, shape="g2") | diff(circle(16, at=(80, 60)))',
                        "output": {"sculta": "plate.sculta", "svg": "plate.svg"},
                    },
                    "extruded": {
                        "engine": "sculta",
                        "code": "${profile:sculta}",
                        "output": "plate.glb",
                    },
                    "cond": {
                        "engine": "hullyeah",
                        "code": 'asset = load("${extruded}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | decompose(per_part=true, max_hulls=3)',
                        "output": "cond.glb",
                    },
                    "clean_part": {
                        "engine": "sculta",
                        "code": 'load_scene("${cond}")',
                        "output": "clean.glb",
                    },
                    "terrain": {
                        "engine": "rootcause",
                        "code": "alpine = rock(seed=11)",
                        "output": "rock.glb",
                    },
                    "beauty": {
                        "engine": "jolteon",
                        "code": 'import("${terrain}") | hero(false)\nimport("${clean_part}")\ncamera(fov=36) | frame(hero,fill=0.62,az=32,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(96,96),tone="agx")',
                        "output": "beauty.png",
                        "png_size": [96, 96],
                    },
                },
            },
        )
        self.assertFalse(is_err, res_txt)
        built = json.loads(res_txt)
        self.assertEqual(built["ran"], ["profile", "terrain", "extruded", "cond", "clean_part", "beauty"])
        png_path = Path(built["products"]["beauty"]["files"]["file"])
        self.assertTrue(png_path.read_bytes().startswith(b"\x89PNG"))

        # 4. mote's `read` tool natively reads the Jolteon PNG as an image block
        ctx = m_tools.Ctx(cwd=str(self.base), cfg={"output_cap": 8000, "tools": ["mcp", "read"]})
        img_res, img_err = m_tools.read(ctx, str(png_path))
        self.assertFalse(img_err)
        self.assertIsInstance(img_res, list)
        self.assertEqual(img_res[0]["type"], "image")
        self.assertEqual(img_res[0]["source"]["media_type"], "image/png")

        # 5. mote.recall finds every seeded engine & planner skill accurately
        for query, expected in (
            ("clipen fillet extrude2d", "clipen"),
            ("sculta bevel load_scene", "sculta"),
            ("hullyeah decompose preserve_parts", "hullyeah"),
            ("bonedry rig_from_parts actuate", "bonedry"),
            ("jolteon hero camera frame", "jolteon"),
            ("rootcause uplift_ridge stamp_pad", "rootcause"),
            ("bind_clip rigid mechanism", "bind_clip"),
        ):
            recalled = m_recall.recall(query)
            self.assertIn(expected, recalled.lower(), f"recall({query!r}) missed {expected!r}: {recalled}")

        # 6. Multi-session isolation over the SAME persistent mote._live["wrong-planner"] server!
        ada_txt, ada_err = m_mcp.use(
            "wrong-planner",
            "achieve",
            {
                "session": "ada",
                "goals": ["solid"],
                "products": {"solid": {"engine": "sculta", "code": "a = box(1,1,1)", "output": "a.glb"}},
            },
        )
        bob_txt, bob_err = m_mcp.use(
            "wrong-planner",
            "achieve",
            {
                "session": "bob",
                "goals": ["solid"],
                "products": {"solid": {"engine": "sculta", "code": "b = cyl(0.5,2)", "output": "b.glb"}},
            },
        )
        self.assertFalse(ada_err, ada_txt)
        self.assertFalse(bob_err, bob_txt)
        ada, bob = json.loads(ada_txt), json.loads(bob_txt)
        self.assertEqual(ada["revision"], 1)
        self.assertEqual(bob["revision"], 1)
        self.assertNotEqual(ada["products"]["solid"]["sha256"], bob["products"]["solid"]["sha256"])

        # 6b. Multi-session rigid mechanism recipe isolation (regression for shared WorkerPool cwd anchoring)
        hinge_geom = (FIXTURES / "hinge.sculta").read_text(encoding="utf-8")
        hinge_motion = (FIXTURES / "hinge.bd").read_text(encoding="utf-8")
        r_rig_a, err_a = m_mcp.use(
            "wrong-planner",
            "achieve",
            {
                "session": "rigid_ada",
                "goals": ["animated", "preview"],
                "geometry": hinge_geom,
                "motion": hinge_motion,
                "frames": [0, 24],
            },
        )
        self.assertFalse(err_a, r_rig_a)
        rig_a = json.loads(r_rig_a)
        self.assertEqual(rig_a["session"], "rigid_ada")
        self.assertEqual(rig_a["verified"]["samples_matching_motion_per_link"], 25)
        self.assertTrue((Path(rig_a["directory"]) / rig_a["files"]["animated"]).is_file())
        self.assertIn("/sessions/rigid_ada", rig_a["directory"])

        # Follow-up orbit on rigid_ada reuses animated & expands preview cache cleanly
        r_rig_a2, err_a2 = m_mcp.use(
            "wrong-planner",
            "achieve",
            {"session": "rigid_ada", "revision": rig_a["revision"], "goals": ["preview"], "azimuth": 60, "frames": [0, 12, 24]},
        )
        self.assertFalse(err_a2, r_rig_a2)
        self.assertNotIn("animated", json.loads(r_rig_a2)["ran"])

        # 7. Verify mote.mcp.close_all() leaves ZERO orphaned Rust engine subprocesses
        gw_pid = m_mcp._live["wrong-planner"].transport.proc.pid
        engine_pids = _child_pids(gw_pid)
        self.assertGreaterEqual(len(engine_pids), 1)
        m_mcp.close_all()
        time.sleep(0.25)
        survivors = []
        for pid in [gw_pid, *engine_pids]:
            try:
                os.kill(pid, 0)
                survivors.append(pid)
            except OSError:
                pass
        self.assertEqual(survivors, [], f"orphaned processes survived mote.mcp.close_all(): {survivors}")

    def test_real_mote_mcp_per_engine_direct_all_six_servers(self) -> None:
        home = self.base / "mote_direct"
        scaffold_mote_home(home, variant="per-engine-direct")
        _, m_mcp, _, _, _, _ = _load_mote_in_home(self.mote_src, home)
        self.addCleanup(m_mcp.close_all)

        servers_txt, is_err = m_mcp.use()
        self.assertFalse(is_err)
        for eng in ENGINES:
            self.assertIn(eng, servers_txt)

        # Call every single one of the 6 native engine servers directly via mote.mcp
        work = self.base / "direct_work"
        work.mkdir()

        # Clipen
        t, e = m_mcp.use("clipen", "eval", {"code": 'p = rect(80, 50) | fill("#8899aa")', "strict": True})
        self.assertFalse(e, t)
        svg_path = work / "p.svg"
        t, e = m_mcp.use("clipen", "export", {"format": "svg", "path": str(svg_path)})
        self.assertFalse(e, t)
        self.assertTrue(svg_path.read_text().lstrip().startswith("<svg"))

        # Sculta
        sculta_glb = work / "box.glb"
        t, e = m_mcp.use("sculta", "eval", {"code": "part = box(1,1,1) | bevel(all,0.05)", "scene": True, "strict": True, "out": [str(sculta_glb)]})
        self.assertFalse(e, t)
        self.assertTrue(sculta_glb.read_bytes().startswith(b"glTF"))

        # Hullyeah
        hull_glb = work / "hull.glb"
        t, e = m_mcp.use("hullyeah", "eval", {"code": f'asset = load("{sculta_glb}") | fix_normals()'})
        self.assertFalse(e, t)
        t, e = m_mcp.use("hullyeah", "export", {"path": str(hull_glb)})
        self.assertFalse(e, t)
        self.assertTrue(hull_glb.read_bytes().startswith(b"glTF"))

        # BoneDry
        bd_glb = work / "tree.glb"
        t, e = m_mcp.use("bonedry", "eval", {"code": 'rig = tree_rig("oak", res=8)\nclip = rig | animate(name="w",duration=1,fps=4) | wind_sway(speed=4)', "strict": True, "out": [str(bd_glb)]})
        self.assertFalse(e, t)
        self.assertTrue(bd_glb.read_bytes().startswith(b"glTF"))

        # Rootcause
        t, e = m_mcp.use("rootcause", "eval", {"script": "r = rock(seed=3)", "out": ["glb"], "out_dir": str(work)})
        self.assertFalse(e, t)
        self.assertTrue(any(p.suffix == ".glb" for p in work.iterdir()))

        # Jolteon
        jolt_png = work / "render.png"
        t, e = m_mcp.use("jolteon", "eval", {"code": f'import("{hull_glb}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(64,64),tone="agx")'})
        self.assertFalse(e, t)
        t, e = m_mcp.use("jolteon", "export", {"path": str(jolt_png)})
        self.assertFalse(e, t)
        self.assertTrue(jolt_png.read_bytes().startswith(b"\x89PNG"))

    def test_real_mote_serve_http_sse_state_and_multisession_end_to_end(self) -> None:
        """Boots a real `mote serve` HTTP server backed by a deterministic local OpenAI-compatible mock LLM
        that invokes `wrong-planner:achieve`, reads the Jolteon PNG, and verifies multi-user `/v1/chat/completions`,
        SSE streaming, `/v1/state` GET + PATCH, and bearer auth!
        """
        # 1. Start a deterministic OpenAI-compatible stub LLM on localhost:0
        turn_counter: dict[str, int] = {"n": 0}

        class FakeOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                msgs = body.get("messages", [])
                # Detect which user session from the harness prefix `(From the harness... this message is from `<name>`)`
                session_user = "ada"
                for m in msgs:
                    content = m.get("content", "")
                    if isinstance(content, str) and "this message is from `" in content:
                        session_user = content.split("this message is from `", 1)[1].split("`", 1)[0]
                has_tool_result = any(m.get("role") == "tool" for m in msgs)
                if not has_tool_result:
                    # Emit a real MCP tool call to wrong-planner:achieve with session=session_user
                    size = 1.0 if session_user == "ada" else 2.5
                    call_args = {
                        "server": "wrong-planner",
                        "tool": "achieve",
                        "args": {
                            "session": session_user,
                            "goals": ["poster"],
                            "products": {
                                "shape": {"engine": "sculta", "code": f"part = box({size}, 1, 0.5) | bevel(all, 0.04)", "output": "shape.glb"},
                                "poster": {
                                    "engine": "jolteon",
                                    "code": 'import("${shape}")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")\nrender(engine="fast",res=(64,64),tone="agx")',
                                    "output": "poster.png",
                                    "png_size": [64, 64],
                                },
                            },
                        },
                    }
                    chunks = [
                        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"call_{session_user}", "function": {"name": "mcp", "arguments": json.dumps(call_args)}}]}}]},
                        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 120, "completion_tokens": 45}},
                    ]
                else:
                    # Extract the produced path from tool result and return concise final answer
                    last_tool = [m for m in msgs if m.get("role") == "tool"][-1]["content"]
                    parsed = json.loads(last_tool)
                    poster_path = parsed["products"]["poster"]["files"]["file"]
                    answer = f"Built for {parsed['session']} (rev {parsed['revision']}): {poster_path}"
                    chunks = [
                        {"choices": [{"delta": {"content": answer}}]},
                        {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 180, "completion_tokens": 25}},
                    ]
                turn_counter["n"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        llm_srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
        llm_port = llm_srv.server_address[1]
        threading.Thread(target=llm_srv.serve_forever, daemon=True).start()
        self.addCleanup(llm_srv.server_close)
        self.addCleanup(llm_srv.shutdown)

        # 2. Scaffold a real mote-serve home pointing to the local fake OpenAI server
        home = self.base / "mote_serve_home"
        scaffold_mote_home(
            home,
            variant="mote-serve",
            provider="openai",
            model="test-model",
            base_url=f"http://127.0.0.1:{llm_port}/v1",
            key_env="DUMMY_LLM_KEY",
            learn_after=0,
            output_dir=self.base / "serve_outputs",
        )
        os.environ["DUMMY_LLM_KEY"] = "sk-local-test-key-1234"
        self.addCleanup(lambda: os.environ.pop("DUMMY_LLM_KEY", None))

        _, m_mcp, _, m_serve, _, _ = _load_mote_in_home(self.mote_src, home)
        self.addCleanup(m_mcp.close_all)

        # 3. Boot real `mote.serve` ThreadingHTTPServer on ephemeral port
        serve_key = "test-mote-serve-secret-key-9999"
        api_srv = ThreadingHTTPServer(("127.0.0.1", 0), m_serve.handler(serve_key))
        api_port = api_srv.server_address[1]
        threading.Thread(target=api_srv.serve_forever, daemon=True).start()
        self.addCleanup(api_srv.server_close)
        self.addCleanup(api_srv.shutdown)

        base_url = f"http://127.0.0.1:{api_port}"

        def http_json(method: str, path: str, body: dict[str, Any] | None = None, key: str = serve_key) -> tuple[int, Any]:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            req = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        # Auth check: bad bearer token rejected with 401
        code, _ = http_json("POST", "/v1/chat/completions", {"user": "ada", "messages": [{"role": "user", "content": "hi"}]}, key="wrong")
        self.assertEqual(code, 401)

        # User 1 ("ada"): non-streaming turn through mote serve -> wrong-planner -> real Sculta + Jolteon!
        code, r_ada = http_json(
            "POST",
            "/v1/chat/completions",
            {"model": "auto", "user": "ada", "messages": [{"role": "user", "content": "Build my beveled box and render it"}]},
        )
        self.assertEqual(code, 200)
        ada_text = r_ada["choices"][0]["message"]["content"]
        self.assertIn("Built for ada (rev 1):", ada_text)
        ada_png = Path(ada_text.split(": ", 1)[1].strip())
        self.assertTrue(ada_png.read_bytes().startswith(b"\x89PNG"))
        self.assertIn("/sessions/ada/", str(ada_png))

        # User 2 ("bob"): streaming SSE turn over the SAME mote serve + SAME wrong-planner process!
        req = urllib.request.Request(
            base_url + "/v1/chat/completions",
            data=json.dumps({"model": "auto", "user": "bob", "stream": True, "messages": [{"role": "user", "content": "Build bob's wide box"}]}).encode("utf-8"),
            headers={"Authorization": f"Bearer {serve_key}", "Content-Type": "application/json"},
            method="POST",
        )
        streamed_chunks: list[str] = []
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    payload = json.loads(line[6:])
                    delta = payload["choices"][0].get("delta", {})
                    if "content" in delta:
                        streamed_chunks.append(delta["content"])
        bob_text = "".join(streamed_chunks)
        self.assertIn("Built for bob (rev 1):", bob_text)
        bob_png = Path(bob_text.split(": ", 1)[1].strip())
        self.assertTrue(bob_png.read_bytes().startswith(b"\x89PNG"))
        self.assertIn("/sessions/bob/", str(bob_png))
        self.assertNotEqual(hashlib.sha256(ada_png.read_bytes()).hexdigest(), hashlib.sha256(bob_png.read_bytes()).hexdigest())

        # GET /v1/state & PATCH /v1/state client merge-patch
        code, st_ada = http_json("GET", "/v1/state?user=ada")
        self.assertEqual(code, 200)
        self.assertEqual(st_ada["state"], "idle")
        self.assertEqual(st_ada["user"], "ada")

        code, patched = http_json("PATCH", "/v1/state?user=ada", {"client": {"viewport": "3d", "orbit_az": 45}})
        self.assertEqual(code, 200)
        self.assertEqual(patched["client"], {"viewport": "3d", "orbit_az": 45})


if __name__ == "__main__":
    unittest.main()
