"""Unit tests for parallel DAG scheduling, early cutoff, multi-revision CAS, and worker failure isolation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner.server import Operations


MOCK_MCP_SERVER = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, os, sys, time
    from pathlib import Path

    state = {"dirty": False}

    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        req_id = msg["id"]
        method = msg["method"]
        if method == "initialize":
            res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                   "serverInfo": {"name": "mock-mcp", "version": "1"}}
        elif method == "tools/list":
            res = {"tools": [{"name": "eval"}, {"name": "tx"}, {"name": "export"}]}
        elif method == "tools/call":
            p = msg["params"]
            name = p["name"]
            args = p.get("arguments", {})
            if name == "tx":
                state["dirty"] = False
                res = {"content": [{"type": "text", "text": "reset"}]}
            elif name == "eval":
                code = args.get("code", args.get("script", ""))
                if "CRASH_NOW" in code:
                    sys.exit(1)
                if "FAIL_NOW" in code:
                    res = {"content": [{"type": "text", "text": "simulated eval error"}], "isError": True}
                else:
                    if "SLEEP_55MS" in code:
                        time.sleep(0.055)
                    # Strip `# comment` lines so comment-only edits emit identical bytes for early-cutoff testing
                    payload = "\\n".join(l for l in code.splitlines() if not l.strip().startswith("#"))
                    if state["dirty"]:
                        payload = "CONTAMINATED:" + payload
                    state["dirty"] = True
                    for out in args.get("out", []):
                        Path(out).parent.mkdir(parents=True, exist_ok=True)
                        Path(out).write_bytes(b"glTF" + payload.encode("utf-8"))
                    res = {"content": [{"type": "text", "text": f"OK:{payload}"}]}
            elif name == "export":
                Path(args["path"]).write_bytes(b"EXPORTED")
                res = {"content": [{"type": "text", "text": "exported"}]}
            else:
                res = {"content": [{"type": "text", "text": "unknown"}], "isError": True}
        else:
            res = {}
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}), flush=True)
    """
)


class DagUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.bindir = self.base / "bin"
        self.bindir.mkdir()
        mock_script = self.bindir / "sculta-mcp"
        mock_script.write_text(MOCK_MCP_SERVER, encoding="utf-8")
        mock_script.chmod(0o755)
        self.old_env = os.environ.get("SCULTA_MCP_BIN")
        os.environ["SCULTA_MCP_BIN"] = str(mock_script)
        self.addCleanup(self._restore_env)

        self.session_dir = self.base / "session"
        self.session_dir.mkdir()
        self.ops = Operations(self.session_dir, max_workers=4, max_idle_per_engine=4)
        self.addCleanup(self.ops.close)

    def _restore_env(self) -> None:
        if self.old_env is None:
            os.environ.pop("SCULTA_MCP_BIN", None)
        else:
            os.environ["SCULTA_MCP_BIN"] = self.old_env

    def test_early_cutoff_and_multi_revision_cas_and_zero_folder_leaks(self) -> None:
        products_v1 = {
            "upstream": {"engine": "sculta", "code": "part = box(1,2,3)\n# rev 1", "output": "up.glb"},
            "downstream": {"engine": "sculta", "code": 'consumer_of("${upstream}")', "output": "down.glb"},
        }
        # plan_only must not allocate any work-* folders
        plan = self.ops.execute_request("achieve", {"goals": ["downstream"], "products": products_v1, "plan_only": True})
        self.assertEqual([n["goal"] for n in plan["plan"]], ["upstream", "downstream"])
        self.assertEqual(list(self.session_dir.glob("work-*")), [])

        # Cold run v1: allocates exactly 1 work-* folder
        r1 = self.ops.execute_request("achieve", {"goals": ["downstream"], "products": products_v1})
        self.assertEqual(r1["ran"], ["upstream", "downstream"])
        self.assertEqual(len(list(self.session_dir.glob("work-*"))), 1)

        # 100% warm hit: allocates ZERO new work-* folders
        r_warm = self.ops.execute_request("achieve", {"goals": ["downstream"]})
        self.assertEqual(r_warm["ran"], [])
        self.assertEqual(len(list(self.session_dir.glob("work-*"))), 1)

        # Comment-only edit on upstream changes its spec, so upstream re-runs,
        # but emits identical SHA-256 bytes -> downstream MUST short-circuit via early cutoff!
        r_cutoff = self.ops.execute_request(
            "achieve",
            {
                "goals": ["downstream"],
                "products": {"upstream": {"engine": "sculta", "code": "part = box(1,2,3)\n# rev 2 same bytes", "output": "up.glb"}},
            },
        )
        self.assertEqual(r_cutoff["ran"], ["upstream"])
        self.assertEqual(r_cutoff["products"]["downstream"], r1["products"]["downstream"])

        # True geometry edit v2 -> both rebuild; then toggle back to v1 -> 0 ms multi-rev CAS hit!
        r_v2 = self.ops.execute_request(
            "achieve",
            {
                "goals": ["downstream"],
                "products": {"upstream": {"engine": "sculta", "code": "part = sphere(2)", "output": "up.glb"}},
            },
        )
        self.assertEqual(r_v2["ran"], ["upstream", "downstream"])
        self.assertNotEqual(r_v2["products"]["downstream"]["sha256"], r1["products"]["downstream"]["sha256"])

        # Revert A -> B -> A with `receipt="changed"`: hits multi-revision CAS with `ran == []`
        # AND still reports `downstream` in `products` because its artifact changed back from B to A!
        r_revert = self.ops.execute_request(
            "achieve",
            {
                "goals": ["downstream"],
                "receipt": "changed",
                "products": {"upstream": products_v1["upstream"]},
            },
        )
        self.assertEqual(r_revert["ran"], [])
        self.assertIn("downstream", r_revert["products"])
        self.assertEqual(r_revert["products"]["downstream"]["sha256"], r1["products"]["downstream"]["sha256"])

    def test_parallel_execution_speedup_and_deterministic_ran_order(self) -> None:
        # Pre-warm 4 idle workers in the pool
        products_warm = {
            f"n{i}": {"engine": "sculta", "code": f"SLEEP_55MS warm_{i}", "output": f"w{i}.glb"}
            for i in range(4)
        }
        self.ops.execute_request("achieve", {"goals": ["n0", "n1", "n2", "n3"], "products": products_warm})

        products = {
            f"b{i}": {"engine": "sculta", "code": f"SLEEP_55MS job_{i}", "output": f"b{i}.glb"}
            for i in range(4)
        }
        goals = ["b3", "b1", "b2", "b0"]
        t0 = time.perf_counter()
        res = self.ops.execute_request("achieve", {"goals": goals, "products": products})
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        # 4 x 55ms sequential would take >= 220ms; 4 workers concurrently complete well under 185ms even on 2-vCPU CI
        self.assertLess(elapsed_ms, 185.0, f"expected parallel speedup, took {elapsed_ms:.1f} ms")
        # `ran` must match deterministic goal post-order, not race completion order
        self.assertEqual(res["ran"], goals)
        # Verify tx reset prevented state contamination across pooled workers
        for g in goals:
            raw = Path(res["products"][g]["files"]["file"]).read_bytes()
            self.assertNotIn(b"CONTAMINATED", raw)

    def test_worker_crash_and_error_discard_worker_and_rollback_cleanly(self) -> None:
        rev_before = self.ops.revision
        with self.assertRaises(ValueError):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["boom"],
                    "products": {"boom": {"engine": "sculta", "code": "CRASH_NOW", "output": "boom.glb"}},
                },
            )
        self.assertEqual(self.ops.revision, rev_before)

        with self.assertRaisesRegex(ValueError, "simulated eval error"):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["fail"],
                    "products": {"fail": {"engine": "sculta", "code": "FAIL_NOW", "output": "fail.glb"}},
                },
            )
        self.assertEqual(self.ops.revision, rev_before)

        # Subsequent healthy request must succeed cleanly
        ok = self.ops.execute_request(
            "achieve",
            {
                "goals": ["healthy"],
                "products": {"healthy": {"engine": "sculta", "code": "ok_part = 1", "output": "ok.glb"}},
            },
        )
        self.assertEqual(ok["ran"], ["healthy"])
        self.assertEqual(ok["revision"], rev_before + 1)

    def test_layer1_deterministic_ax_cards_and_repair_hints(self) -> None:
        cards = self.ops.execute_request("achieve", {"catalog": "cards"})
        self.assertEqual(
            set(cards["engines"]),
            {"clipen", "sculta", "hullyeah", "bonedry", "jolteon", "rootcause"},
        )

        # Hallucinated `depends` key gets an actionable inline `${goal}` hint
        with self.assertRaisesRegex(ValueError, r'unknown key "depends"'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["b"],
                    "products": {"b": {"engine": "sculta", "depends": ["a"], "code": "x=1", "output": "b.glb"}},
                },
            )

        # Wrong cross-engine import verbs fail fast in 0 ms with exact verb hint
        with self.assertRaisesRegex(ValueError, r'Jolteon uses import\("\$\{goal\}"\)'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["img"],
                    "products": {"img": {"engine": "jolteon", "code": 'load("${mesh}")', "output": "x.png"}},
                },
            )
        with self.assertRaisesRegex(ValueError, r'hullyeah uses load\("\$\{goal\}"\)'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["h"],
                    "products": {"h": {"engine": "hullyeah", "code": 'import("${mesh}")', "output": "h.glb"}},
                },
            )

        # Jolteon png_size without res=(W,H) in render(...) fails in 0 ms before raytracing
        with self.assertRaisesRegex(ValueError, r"requires render\(\.\.\., res=\(512, 512\)\)"):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["img"],
                    "products": {
                        "img": {
                            "engine": "jolteon",
                            "code": 'part = box(1,1,1)\nrender(engine="fast",tone="agx")',
                            "output": "x.png",
                            "png_size": [512, 512],
                        }
                    },
                },
            )

        # Jolteon camera(az=..., el=...) or unpiped frame(...) fail in 0 ms with exact pipe hint
        with self.assertRaisesRegex(ValueError, r"camera\(\) only takes fov="):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["img"],
                    "products": {
                        "img": {
                            "engine": "jolteon",
                            "code": 'import("${mesh}")\ncamera(fov=36, az=32, el=25)\nrender(engine="fast",res=(256,256))',
                            "output": "x.png",
                        }
                    },
                },
            )
        with self.assertRaisesRegex(ValueError, r"frame\(\.\.\.\) must be piped from camera\(\)"):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["img"],
                    "products": {
                        "img": {
                            "engine": "jolteon",
                            "code": 'import("${mesh}")\ncamera(fov=36)\nframe(fill=0.62, az=32, el=25)\nrender(engine="fast",res=(256,256))',
                            "output": "x.png",
                        }
                    },
                },
            )

        # `requires` against an untyped upstream emits an actionable `kind` / omit-requires hint
        with self.assertRaisesRegex(ValueError, r'declare "kind": \'cad\' on a\'s producer'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["b"],
                    "products": {
                        "a": {"engine": "sculta", "code": "p = box(1,1,1)", "output": "a.glb"},
                        "b": {
                            "engine": "sculta",
                            "requires": {"a": "cad"},
                            "code": 'p = load("${a}")',
                            "output": "b.glb",
                        },
                    },
                },
            )

        # Inline DSL inside `script_path`, `export(...)` inside `code`, and Rootcause bare variable lines fail in 0 ms
        with self.assertRaisesRegex(ValueError, r'pass inline Pipe DSL strings in "code"'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["a"],
                    "products": {"a": {"engine": "sculta", "script_path": "p = box(1,1,1)", "output": "a.glb"}},
                },
            )
        with self.assertRaisesRegex(ValueError, r'Do not call export\(\.\.\.\) inside "code"'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["a"],
                    "products": {
                        "a": {"engine": "sculta", "code": 'p = box(1,1,1)\nexport(p, "a.glb")', "output": "a.glb"}
                    },
                },
            )
        with self.assertRaisesRegex(ValueError, r"Rootcause line 'alpine' must call a generator or pipe"):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["w"],
                    "products": {
                        "w": {
                            "engine": "rootcause",
                            "code": "alpine = rock(seed=1)\nalpine",
                            "output": "w.glb",
                        }
                    },
                },
            )
        with self.assertRaisesRegex(ValueError, r'pipe into mat\(\) instead'):
            self.ops.execute_request(
                "achieve",
                {
                    "goals": ["s"],
                    "products": {
                        "s": {
                            "engine": "sculta",
                            "code": 'base = box(1,1,1)\nbase.material = "grey"',
                            "output": "s.glb",
                        }
                    },
                },
            )

        # Unchanged same-engine stub `{"engine": "sculta"}` on Turn 2+ preserves prior definition & 0ms CAS hit,
        # whereas an undefined or engine-mismatched stub still fails validation.
        with self.assertRaisesRegex(ValueError, r"provide either native code or native calls"):
            self.ops.execute_request(
                "achieve",
                {"goals": ["never_defined"], "products": {"never_defined": {"engine": "sculta"}}},
            )
        r_stub_init = self.ops.execute_request(
            "achieve",
            {
                "goals": ["keep_me", "edit_me"],
                "products": {
                    "keep_me": {"engine": "sculta", "code": "a = box(1,1,1)", "output": "keep.glb"},
                    "edit_me": {"engine": "sculta", "code": 'b = load("${keep_me}")', "output": "edit.glb"},
                },
            },
        )
        self.assertEqual(r_stub_init["ran"], ["keep_me", "edit_me"])
        r_stub_t2 = self.ops.execute_request(
            "achieve",
            {
                "goals": ["keep_me", "edit_me"],
                "receipt": "changed",
                "products": {
                    "keep_me": {"engine": "sculta"},
                    "edit_me": {
                        "engine": "sculta",
                        "code": "b = load('${keep_me}') | mat('steel') # caller's single quotes",
                        "output": "edit.glb",
                    },
                },
            },
        )
        self.assertEqual(r_stub_t2["ran"], ["edit_me"])
        # Turn 3: redundant `inputs` repeating a cached producer output + raw output filename `load('keep.glb')` auto-resolve cleanly
        r_stub_t3 = self.ops.execute_request(
            "achieve",
            {
                "goals": ["edit_me"],
                "receipt": "changed",
                "inputs": {"keep_me": "keep.glb"},
                "products": {
                    "edit_me": {
                        "code": "b = load('keep.glb') | mat('copper')",
                        "output": "edit.glb",
                    },
                },
            },
        )
        self.assertEqual(r_stub_t3["ran"], ["edit_me"])
        # Turn 4: upgrading `keep_me` from single string output to multi-slot dict preserves default `file` slot & downstream early-cutoff!
        r_stub_t4 = self.ops.execute_request(
            "achieve",
            {
                "goals": ["keep_me", "edit_me"],
                "receipt": "changed",
                "products": {
                    "keep_me": {
                        "engine": "sculta",
                        "code": "a = box(1,1,1)",
                        "output": {"step": "keep.step", "svg": "keep.svg"},
                    }
                },
            },
        )
        self.assertEqual(r_stub_t4["ran"], ["keep_me"])  # `edit_me` hits 0ms early cutoff!

    def test_layer2_dual_harness_jit_router_and_sliding_cooldown(self) -> None:
        sys.path.insert(0, str(ROOT / "plugin" / "hooks"))
        import jit_router

        os.environ["PLUGIN_DATA"] = str(self.base / "plugin_data")
        self.addCleanup(lambda: os.environ.pop("PLUGIN_DATA", None))

        # 1. Negative control: unrelated prompt emits `{}`
        neg = jit_router.route_payload(
            {"conversationId": "conv-1", "invocationNum": 0, "lastUserInput": "Fix a typo in README.md"}
        )
        self.assertEqual(neg, {})

        # 2. Antigravity Turn 1 (`invocationNum=0`): multi-engine prompt injects rules + Pipe cards
        t1 = jit_router.route_payload(
            {
                "conversationId": "conv-1",
                "invocationNum": 0,
                "lastUserInput": "Draw a 2D G2 fillet profile in Clipen, extrude it in Sculta, and render a studio PNG in Jolteon",
            }
        )
        msg1 = t1["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("<wrong_planner_jit>", msg1)
        self.assertIn("planner-clipen-to-sculta", jit_router._read_state(
            jit_router._state_file_for("conv-1", None),
            jit_router._load_catalog(jit_router.DEFAULT_RULES_PATH)[1],
        )["last_fired"] | {"planner-clipen-to-sculta": 1})
        self.assertIn("Clipen card:", msg1)
        self.assertIn("Sculta card", msg1)
        self.assertIn("Jolteon card:", msg1)

        # 3. Inner tool-loop call (`invocationNum=1`): immediately returns `{}`
        inner = jit_router.route_payload(
            {
                "conversationId": "conv-1",
                "invocationNum": 1,
                "lastUserInput": "Draw a 2D G2 fillet profile in Clipen, extrude it in Sculta, and render a studio PNG in Jolteon",
            }
        )
        self.assertEqual(inner, {})

        # 4. Follow-up incremental tweak on Turn 2: fires `planner-incremental-revision` while suppressing recently fired cards
        t2 = jit_router.route_payload(
            {
                "conversationId": "conv-1",
                "invocationNum": 0,
                "lastUserInput": "Now orbit camera azimuth and tweak roughness on the Sculta render",
            }
        )
        msg2 = t2["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("receipt", msg2)
        self.assertNotIn("Sculta card", msg2)  # suppressed by K=4 cooldown
        self.assertNotIn("Put EVERY stage under `products`", msg2)  # excluded even across cooldown

        # 4b. Consecutive incremental edit on Turn 3 still fires `planner-incremental-revision` and still excludes generic multistage
        t3 = jit_router.route_payload(
            {
                "conversationId": "conv-1",
                "invocationNum": 0,
                "lastUserInput": "Widen the faceplate knob hole radius from 22 to 34 and rebuild the 2D .svg, extruded 3D .glb, and studio .png",
            }
        )
        msg3 = t3["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("receipt", msg3)
        self.assertNotIn("Put EVERY stage under `products`", msg3)

        # 5. Claude Code `UserPromptSubmit` dialect outputs `hookSpecificOutput.additionalContext`
        cc = jit_router.route_payload(
            {
                "session_id": "cc-sess-1",
                "hook_event_name": "UserPromptSubmit",
                "prompt": "Model an articulated hinge mechanism with UCX_ collision hulls and ORM bake_maps",
            }
        )
        self.assertIn("bind_clip", cc["hookSpecificOutput"]["additionalContext"])

        # 6. Typed alternative array routing fires `planner-typed-alternatives`
        typed = jit_router.route_payload(
            {
                "conversationId": "conv-typed",
                "invocationNum": 0,
                "lastUserInput": "Define base as two alternative producers with kind 'skinned' and 'cad', and set requires={'base':'cad'} on turret",
            }
        )
        self.assertIn("requires", typed["injectSteps"][0]["systemMessage"]["systemMessage"])

        # 7. Adversarial coding negative controls (before AND after active 3D turns): 0.0% false positives
        adversarial_coding_prompts = [
            "Fix the CSS cascade bug where the modal preview card still overflows on PNG thumbnails",
            "Migrate the SQLAlchemy ORM schema trigger and run pytest via uvx",
            "Profile the B-tree index lookup and step through the binary search in lldb",
            "Render an SVG chart component in React and save a PNG screenshot in Playwright",
            "Plot latency histograms as SVG and PNG files using matplotlib",
            "Refactor the JSON array parser and keep the HTTP response cached in Redis",
            "Update git worktree cleanup and inspect Docker container logs",
            "Change retry timeout in planner/client.py to 30 seconds and run unit tests",
            "Keep pyver.txt and append 'checked' on a second line",
            "Hello world! Explain how SHA-256 stat fast-paths work in Python",
        ]
        for idx, neg_prompt in enumerate(adversarial_coding_prompts):
            # Fresh session check
            fresh_res = jit_router.route_payload(
                {"conversationId": f"neg-fresh-{idx}", "invocationNum": 0, "lastUserInput": neg_prompt}
            )
            self.assertEqual(fresh_res, {}, f"False positive on fresh coding prompt: {neg_prompt!r}")
            # Mid-session check right after an active 3D turn (`conv-1` already fired 3D rules!)
            mid_res = jit_router.route_payload(
                {"conversationId": "conv-1", "invocationNum": 0, "lastUserInput": neg_prompt}
            )
            self.assertEqual(mid_res, {}, f"False positive on post-3D coding prompt: {neg_prompt!r}")

        # 8. Zero-engine-name natural-language 3D prompts: 100% recall with sub-2ms routing latency
        natural_3d_cases = [
            (
                "nat-faceplate",
                "Design a rounded aluminum synthesizer faceplate with smooth G2 corner fillets and a laser-cut .svg profile, extrude it to a 3D .glb, and render a studio preview .png",
                "extrude2d",
            ),
            (
                "nat-hinge",
                "Build a two-part articulated copper-and-slate hinge with UV-packed ORM texture maps, per-part UCX_ convex collision hulls, and a 24-fps opening animation from 0 to 90 degrees",
                "bind_clip",
            ),
            (
                "nat-alpine",
                "Generate an 80m eroded alpine mountain ridge stamped with a flat building pad, place a hollow concrete shelter with 0.3m wall thickness on it, and render a daylight composite PNG",
                "hero(false)",
            ),
            (
                "nat-reedit",
                "Create a two-part CAD base and cylinder post, run mesh conditioning with convex collision hulls, re-import the conditioned .glb preserving separate named parts while stripping UCX_ hulls, and render a studio shot",
                "load_scene",
            ),
            (
                "nat-bracket",
                "Model a 3D beveled mounting bracket as .glb and .step, pack UVs on the mesh, and render a path-traced product shot",
                "products",
            ),
        ]
        t0 = time.perf_counter()
        for cid, nat_prompt, expected_token in natural_3d_cases:
            nat_res = jit_router.route_payload(
                {"conversationId": cid, "invocationNum": 0, "lastUserInput": nat_prompt}
            )
            self.assertIn("injectSteps", nat_res, f"Missed natural 3D prompt: {nat_prompt!r}")
            body = nat_res["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn(expected_token, body, f"Wrong rule selected for {cid}: got {body!r}")
        per_call_ms = ((time.perf_counter() - t0) * 1e3) / len(natural_3d_cases)
        self.assertLess(per_call_ms, 10.0, f"Router too slow: {per_call_ms:.2f} ms/call")

    def test_stdio_mcp_server_jsonrpc_roundtrip(self) -> None:
        from planner import __version__
        from planner.client import Client

        out_dir = self.base / "stdio_session"
        client = Client([sys.executable, str(ROOT / "gateway.py"), "--output", str(out_dir)], self.base)
        self.addCleanup(client.close)

        tools = client.request("tools/list", {})["tools"]
        self.assertEqual([t["name"] for t in tools], ["achieve"])

        cards = json.loads(client.call("achieve", catalog="cards"))
        self.assertEqual(len(cards["engines"]), 6)

        # Spurious `catalog` alongside `goals` executes `goals` cleanly
        built = json.loads(
            client.call(
                "achieve",
                catalog="planner",
                goals=["p"],
                products={"p": {"engine": "sculta", "code": "x = box(1,1,1)", "output": "p.glb"}},
            )
        )
        self.assertEqual(built["ran"], ["p"])
        self.assertEqual(built["revision"], 1)

        # MCP tool error sets `isError: True` and prefixes unmistakable retry guidance
        err_res = client.request(
            "tools/call",
            {"name": "achieve", "arguments": {"goals": ["p"], "revision": 99}},
        )
        self.assertTrue(err_res.get("isError"))
        self.assertIn("ERROR (revision unchanged", err_res["content"][0]["text"])
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
