"""Ultra-compact (~55 tokens/engine) Pipe syntax & handoff cards for cold-start discovery."""

from __future__ import annotations

from typing import Any

PLANNER_WIRING_CARD: dict[str, Any] = {
    "dependencies": 'Reference upstream products inline via "${goal}" or "${goal:slot}" inside code, script, or calls (never add a "depends" key).',
    "incremental": 'Session persists products, inputs, revision, and SHA-256 CAS. On follow-up turns send only changed products with revision:<last> and receipt:"changed".',
    "typed_alternatives": 'Goal entries in products may be a single producer object or an array of alternative producers tagged with "kind": "cad"|"conditioned"|"skinned", pruned by downstream "requires": {"<dep>": "<kind>"}.',
    "rigid_recipe": 'For articulated multi-part CAD needing UVs + ORM maps + UCX_* hulls + animation + verified renders, use top-level geometry + motion with goals:["animated","preview"].',
    "multi_session": 'For shared multi-user gateways (such as `mote serve`), pass "session": "<user_id>" to isolate revision, product state, and output folders while sharing one warm WorkerPool.',
}

ENGINE_CARDS: dict[str, dict[str, str]] = {
    "clipen": {
        "role": "2D vector & G2 NURBS profiles",
        "import": 'tx(action="import"|"trace", path="${scan}")',
        "skeleton": 'plate = rect(148, 96, at=(26, 28)) | fill("#8a9ba8") | fillet(all, 22, shape="g2") | diff(circle(26, at=(78, 76)))',
        "outputs": '.sculta/.forma (2D extrude2d script), .svg, .ai, .pdf, .dxf, .png, .json',
        "gotcha": 'Include fill(...) on closed shapes exported to .sculta; consume in Sculta via "script": "${profile:sculta}".',
    },
    "sculta": {
        "role": "3D watertight CSG & analytic B-rep CAD (Z-up, meters default)",
        "import": 'load("${mesh}"), load_scene("${conditioned}") (preserves named parts, skips UCX_*/LODs), load_solid("${mesh}"), or "script": "${profile:sculta}"',
        "skeleton": 'part = box(1, 2, 0.5) | bevel(all, 0.08) | cut(cyl(0.2, 1.0)) | mat("steel", color=(0.6,0.7,0.8), metallic=0.9, roughness=0.25)',
        "outputs": '.glb, .step, .3mf, .stl, .obj, .svg, .png',
        "gotcha": 'bevel(selector, width) requires an edge selector (all, vertical, top); prefix helper cutters with _ in multi-part assemblies.',
    },
    "hullyeah": {
        "role": "Mesh repair, UV packing, ORM/AO map baking & UCX_* convex collision hulls",
        "import": 'asset = load("${solid}")',
        "skeleton": 'asset = load("${solid}") | weld(preserve_parts=true) | fix_normals() | uv_pack() | bake_maps(res=128) | decompose(per_part=true, max_hulls=6)',
        "outputs": '.glb, .usdz, .usda, .obj, .stl, .tscn, .xml (MJCF), .urdf, .png',
        "gotcha": 'Pass preserve_parts=true on weld() and per_part=true on decompose() for multi-link mechanisms.',
    },
    "bonedry": {
        "role": "3D/2D procedural & assembly rigging, XPBD kinematics, CCD & RL rollouts",
        "import": 'assembly = load("${visual}")',
        "skeleton": 'assembly = load("${visual}")\nrig = assembly | rig_from_parts(root="base", name="mech") | joint("j1", parent="base", child="arm", type="hinge", anchor=(0,0,0.05), axis=(0,1,0))\nclip = rig | animate(name="act", duration=1, fps=24) | actuate("j1", from=0, to=90)',
        "outputs": '.glb, .png, .mjcf, .urdf, .usda, .puffer.py',
        "gotcha": 'Standalone BoneDry .glb exports untextured link geometry; use the built-in rigid recipe (geometry + motion) to bind clips onto Hullyeah PBR textures.',
    },
    "jolteon": {
        "role": "Headless PBR studio & path-traced renderer with 9-invariant strict oracle",
        "import": 'import("${shape}") or import("${world}") | hero(false) for background terrain/scenery',
        "skeleton": 'import("${shape}")\ncamera(fov=36) | frame(hero, fill=0.62, az=32, el=25)\nenv("studio_3point")\nrender(engine="fast", res=(512,512), tone="agx")',
        "outputs": '.png, .exr',
        "gotcha": 'camera() only takes fov=... (pipe into | frame(fill=0.62, az=32, el=25) for angles); pair "png_size": [W, H] with render(..., res=(W, H)); pipe background terrain through | hero(false).',
    },
    "rootcause": {
        "role": "Procedural eroded terrains, stamped building pads, hydrology, rocks & flora",
        "import": "Procedural sources (uplift_ridge, rock, tree, grow_tree, world_tile, ...)",
        "skeleton": 'alpine = uplift_ridge(size=80, peak_m=260) | erode_analytical(time_myr=0.9) | stamp_pad(x=12, y=-8, width_m=20, length_m=14)',
        "outputs": 'Single .glb via "code" + "output": "world.glb"; multi-format/asset exports via explicit "calls".',
        "gotcha": 'Pipe starts with a generator (uplift_ridge, alpine_massif, world_tile, rock, tree, grow_tree); tag terrain | hero(false) when compositing in Jolteon.',
    },
}


def cards_catalog() -> dict[str, Any]:
    return {"wiring": PLANNER_WIRING_CARD, "engines": ENGINE_CARDS}
