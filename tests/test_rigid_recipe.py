"""Native integration tests for the rigid assembly recipe (`planner`, `sdk`, and `receipt` modes)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))

from planner.client import Client
from planner.engines import _discover_binary
from planner.recipes import CONDITION, read_glb, validate_animated_asset, write_glb


def _has_rigid_engines() -> bool:
    try:
        for eng in ("sculta", "hullyeah", "bonedry", "jolteon"):
            _discover_binary(eng)
        return True
    except ValueError:
        return False


def _has_sculta_and_hullyeah() -> bool:
    try:
        for eng in ("sculta", "hullyeah"):
            _discover_binary(eng)
        return True
    except ValueError:
        return False


class RigidGatewayTest(unittest.TestCase):
    def connect(self, *mode: str) -> Client:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        client = Client([sys.executable, str(ROOT / "gateway.py"), *mode, "--output", str(root / "sessions")], root)
        self.addCleanup(client.close)
        return client

    def test_advertised_tools(self) -> None:
        for mode, expected in [((), ["achieve"]), (("sdk",), ["execute"]), (("receipt",), ["run", "inspect"])]:
            with self.subTest(mode=mode):
                client = self.connect(*mode)
                tools = client.request("tools/list", {})["tools"]
                self.assertEqual([tool["name"] for tool in tools], expected)

    @unittest.skipUnless(_has_sculta_and_hullyeah(), "requires sculta-mcp and hullyeah-mcp binaries")
    def test_live_sculta_to_hullyeah_multipart_quad_pbr_and_cube_sphere_dag(self) -> None:
        client = self.connect()
        products = {
            "cad": {
                "engine": "sculta",
                "code": (FIXTURES / "hinge.sculta").read_text(),
                "output": "cad.glb",
            },
            "conditioned": {
                "engine": "hullyeah",
                "code": (
                    'asset = load("${cad}", preserve_parts=true) '
                    "| weld(preserve_parts=true) | fix_normals() "
                    "| quadrify(retopo=true, all_quads=true) | uv_pack() "
                    "| bake_maps(res=64) | decompose(per_part=true, max_hulls=6)"
                ),
                "output": "conditioned.glb",
            },
            "sn_cad": {
                "engine": "sculta",
                "code": "part = sphere(1.5) | add(cyl(0.55, 2.2, at=(0,0,1.2)))",
                "output": "sn_cad.glb",
            },
            "sn_quad": {
                "engine": "hullyeah",
                "code": 'asset = load("${sn_cad}") | quadrify(retopo=true, all_quads=true) | uv_pack()',
                "output": "sn_quad.glb",
            },
        }
        res = json.loads(client.call("achieve", goals=["conditioned", "sn_quad"], products=products))
        self.assertCountEqual(res["ran"], ["cad", "conditioned", "sn_cad", "sn_quad"])

        def prim_quad_count(prim: dict) -> int:
            ext = prim.get("extras", {})
            return sum(run[1] for run in ext.get("quad_tris", [])) + len(ext.get("quad_pairs", []))

        cond_path = Path(res["products"]["conditioned"]["files"]["file"])
        doc, _ = read_glb(cond_path)
        self.assertEqual(len(doc["images"]), 3)
        root_nodes = [doc["nodes"][i] for i in doc["scenes"][0]["nodes"]]
        visual_nodes = [n for n in root_nodes if not n["name"].startswith("UCX_")]
        hull_names = [n["name"] for n in root_nodes if n["name"].startswith("UCX_")]
        self.assertEqual({n["name"] for n in visual_nodes}, {"base", "arm"})
        for node in visual_nodes:
            self.assertTrue(
                any(hn.startswith(f"UCX_{node['name']}") for hn in hull_names),
                f"expected per-part UCX hull node for {node['name']!r}, got {hull_names}",
            )
            prims = doc["meshes"][node["mesh"]]["primitives"]
            for prim in prims:
                n_quads = prim_quad_count(prim)
                idx_cnt = doc["accessors"][prim["indices"]]["count"]
                self.assertGreater(n_quads, 0, f"expected quad_tris/quad_pairs on part {node['name']!r}")
                self.assertEqual(n_quads * 6, idx_cnt, "expected 100% pure-quad index count")

        sn_path = Path(res["products"]["sn_quad"]["files"]["file"])
        sn_doc, _ = read_glb(sn_path)
        sn_prim = sn_doc["meshes"][0]["primitives"][0]
        self.assertIn("TEXCOORD_0", sn_prim["attributes"])
        sn_quads = prim_quad_count(sn_prim)
        self.assertGreater(sn_quads, 0)
        self.assertEqual(sn_quads * 6, sn_doc["accessors"][sn_prim["indices"]]["count"])

    @unittest.skipUnless(_has_rigid_engines(), "requires native rigid-stack engine MCP binaries")
    def test_recover_condition_then_reuse_verified_asset(self) -> None:
        client = self.connect()

        def achieve(**fields):
            return json.loads(client.call("achieve", goals=["preview"], **fields))

        with self.assertRaisesRegex(ValueError, "supply geometry"):
            achieve()
        built = achieve(
            geometry=(FIXTURES / "hinge.sculta").read_text(),
            motion=(FIXTURES / "hinge.bd").read_text(),
            frames=[0, 24],
            preferred_condition="| weld(preserve_parts=true)",
        )
        self.assertEqual(built["revision"], 1)
        self.assertEqual(len(built["repairs"]), 1)
        self.assertEqual(built["verified"]["maps_preserved"], 3)
        self.assertEqual(built["verified"]["samples_matching_motion_per_link"], 25)
        self.assertTrue(all(built["verified"]["attached_hulls"].values()))
        model = Path(built["directory"]) / built["files"]["animated"]
        original = model.read_bytes()

        with self.assertRaisesRegex(ValueError, "current revision is 1"):
            achieve(revision=0, azimuth=-40)
        with self.assertRaisesRegex(ValueError, "frame must be"):
            achieve(revision=1, frames=[0, 25])

        edited = achieve(revision=1, azimuth=-40)
        self.assertEqual(edited["revision"], 2)
        self.assertEqual(edited["ran"], ["preview", "preview"])
        self.assertEqual(edited["repairs"], [])
        self.assertEqual(edited["files"], built["files"])
        self.assertEqual(edited["verified"], built["verified"])
        self.assertEqual([(v["azimuth"], v["frame"]) for v in edited["previews"]], [(-40, 0), (-40, 24)])
        self.assertEqual(model.read_bytes(), original)

        # Warm repeat of identical (azimuth, frame) previews hits preview_cache with 0 engine calls
        folders_before = set(Path(edited["directory"]).glob("work-*"))
        warm = achieve(revision=2, azimuth=-40)
        self.assertEqual(warm["revision"], 3)
        self.assertEqual(warm["ran"], [])
        self.assertEqual(set(Path(warm["directory"]).glob("work-*")), folders_before)

        # Adding one intermediate keyframe renders only the new frame (frame 12)
        partial = achieve(revision=3, azimuth=-40, frames=[0, 12, 24])
        self.assertEqual(partial["ran"], ["preview"])
        self.assertEqual([v["frame"] for v in partial["previews"]], [0, 12, 24])

        # Parallel 5-keyframe orbit fans out across pooled Jolteon workers while preserving frame order
        five = achieve(revision=4, azimuth=55, frames=[0, 6, 12, 18, 24])
        self.assertEqual(five["ran"], ["preview"] * 5)
        self.assertEqual([(v["azimuth"], v["frame"]) for v in five["previews"]], [(55, f) for f in (0, 6, 12, 18, 24)])

    @unittest.skipUnless(_has_rigid_engines(), "requires native rigid-stack engine MCP binaries")
    def test_scripted_workflow(self) -> None:
        client = self.connect("sdk")
        source = dict(
            geometry=(FIXTURES / "hinge.sculta").read_text(),
            motion=(FIXTURES / "hinge.bd").read_text(),
        )
        first = json.loads(client.call("execute", **source, program="cad()\nvisual()\nanimated()"))
        second = json.loads(
            client.call("execute", revision=first["revision"], program="for f in [0,24]:\n    preview(32,f)")
        )
        self.assertEqual(second["files"]["animated"], first["files"]["animated"])
        self.assertEqual([p["frame"] for p in second["previews"]], [0, 24])


@unittest.skipUnless(_has_rigid_engines(), "requires native rigid-stack engine MCP binaries")
class ConditionTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = temp.name
        self.root = Path(directory)
        self.client = Client([sys.executable, str(ROOT / "gateway.py"), "receipt", "--output", directory], self.root)
        self.addCleanup(self.client.close)
        self.source = {
            "geometry": (FIXTURES / "hinge.sculta").read_text(),
            "motion": (FIXTURES / "hinge.bd").read_text(),
        }

    def run_scene(self, **args):
        return json.loads(self.client.call("run", **args))

    def test_reject_then_retry_and_preserve_last_good_revision(self) -> None:
        with self.assertRaisesRegex(ValueError, "Omit condition"):
            self.run_scene(**self.source, condition="strict Jolteon")
        first = self.run_scene(**self.source)
        directory = Path(json.loads(self.client.call("inspect", stage="files"))["directory"])
        original = (directory / first["animated"]).read_bytes()
        for pipe, message in [
            ("| weld(preserve_parts=true) | fix_normals()", "collision hull"),
            ("| uv_pack() | bake_maps(res=64)", "collision hull"),
            ("| decompose(per_part=true,max_hulls=3)", "bake"),
        ]:
            with self.subTest(pipe=pipe), self.assertRaisesRegex(ValueError, message):
                self.run_scene(revision=1, condition=pipe)
            self.assertFalse((directory / "r2").exists())
            self.assertEqual((directory / first["animated"]).read_bytes(), original)
        self.assertEqual(self.run_scene(revision=1, azimuth=-40)["ran"], ["jolteon"])
        custom = self.run_scene(revision=2, condition=CONDITION.replace("res=128", "res=64"))
        self.assertEqual(custom["revision"], 3)
        doc, _ = read_glb(directory / custom["animated"])
        self.assertEqual(len(doc["images"]), 3)

    def test_check_bindings_and_hulls_on_the_published_mesh(self) -> None:
        self.run_scene(**self.source)
        files = json.loads(self.client.call("inspect", stage="files"))
        directory = Path(files["directory"])
        cad = directory / files["cad"]
        animated = directory / files["animated"]
        candidate = self.root / "candidate.glb"

        doc, binary = read_glb(animated)
        arm = next(node for node in doc["nodes"] if node["name"] == "arm")
        arm.pop("children")
        write_glb(candidate, doc, binary)
        with self.assertRaisesRegex(ValueError, "arm has no attached collision hull"):
            validate_animated_asset(cad, candidate)

        doc, binary = read_glb(animated)
        material = doc["materials"][0]
        material["pbrMetallicRoughness"].pop("baseColorTexture")
        write_glb(candidate, doc, binary)
        with self.assertRaisesRegex(ValueError, "missing embedded baseColorTexture"):
            validate_animated_asset(cad, candidate)

    def test_single_material_bake(self) -> None:
        result = self.run_scene(
            geometry="base = box(1,1,0.2)",
            motion='rig = assembly | rig_from_parts(root="asset",name="single")\nclip = rig | animate(name="spin",duration=1,fps=4) | turntable()\n',
        )
        self.assertEqual(result["revision"], 1)

    def test_quad_retopo_condition_preserves_parts_quads_and_baked_pbr(self) -> None:
        quad_cond = (
            "| weld(preserve_parts=true) | fix_normals() "
            "| quadrify(retopo=true,all_quads=true) | uv_pack() "
            "| bake_maps(res=64) | decompose(per_part=true,max_hulls=6)"
        )
        result = self.run_scene(**self.source, condition=quad_cond, frames=[0, 24])
        self.assertEqual(result["revision"], 1)
        self.assertEqual(result["verified"]["maps_preserved"], 3)
        self.assertTrue(all(result["verified"]["attached_hulls"].values()))
        files = json.loads(self.client.call("inspect", stage="files"))
        doc, _ = read_glb(Path(files["directory"]) / result["animated"])
        root_nodes = [doc["nodes"][i] for i in doc["scenes"][0]["nodes"]]
        self.assertEqual({n["name"] for n in root_nodes}, {"base", "arm"})
        for node in root_nodes:
            prims = doc["meshes"][node["mesh"]]["primitives"]
            self.assertTrue(
                any(
                    "quad_tris" in p.get("extras", {}) or "quad_pairs" in p.get("extras", {})
                    for p in prims
                ),
                f"expected pure-quad topology extras on conditioned part {node['name']!r}",
            )


if __name__ == "__main__":
    unittest.main()
