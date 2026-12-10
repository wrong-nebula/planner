---
name: planner
description: Plan and execute multi-engine 2D and 3D deliverable DAGs backward across Clipen, Sculta, Hullyeah, BoneDry, Jolteon, and Rootcause using the `achieve` MCP tool with parallel execution, persistent engine workers, and early-cutoff SHA-256 caching.
---

# Goal Planner (`achieve`)

Use `achieve` whenever a task spans **two or more engines** across the Wrong.Systems stack (`clipen`, `sculta`, `hullyeah`, `bonedry`, `jolteon`, `rootcause`). For single-engine iterative modeling, call that engine's 4-tool MCP server (`eval`, `inspect`, `tx`, `export`) directly.

## Core Wiring Rules

1. **Declare dependencies inline via `${goal}` or `${goal:slot}`** inside `code`, `script_path`, or `calls` — never add a `"depends"` key, and never call `export(...)` inside `"code"` (declared `"output"` files are exported automatically).
2. **Engine import verbs & critical syntax:**
   - **Clipen → Sculta:** Clipen's `.sculta` export already contains `extrude2d(...)`; pass `"code": "${profile:sculta}"` directly to Sculta (never `load()`).
   - **Sculta:** `load("${mesh}")`, `load_scene("${conditioned}")` (preserves separate named parts, strips `UCX_*` hulls/LODs), or `load_solid("${rig}")` (converts procedural BoneDry rigs to static solids).
   - **Hullyeah:** `asset = load("${solid}") | weld(preserve_parts=true) | fix_normals() | uv_pack()`
   - **BoneDry:** `assembly = load("${visual}")`
   - **Rootcause:** Single `.glb` via `"code": "alpine = uplift_ridge(...) | erode_analytical(...) | stamp_pad(...)"` + `"output": "world.glb"` (no trailing bare variable lines).
   - **Jolteon:** `import("${shape}")` (pipe large background terrains through `import("${world}") | hero(false)` so strict `CLIP=0` passes), pipe camera angles via `camera(fov=36) | frame(fill=0.62, az=32, el=25)` (`camera()` only takes `fov=`), and pair `"png_size": [W, H]` with `render(..., res=(W, H))`.
3. **Rigid mechanisms needing UVs + ORM maps + `UCX_*` hulls + animation + verified renders:** Use the built-in rigid recipe (`goals: ["animated", "preview"]`, top-level `geometry` in Sculta-Pipe keeping parts separate with `_tmp` cutters, and `motion` in BoneDry-Pipe referencing preloaded `assembly`; omit `products`), which binds motion onto Hullyeah's textured/hulled GLB automatically.
4. **Typed alternatives (`kind` / `requires`):** A `products.<goal>` entry may be a JSON array `[...]` of alternative producers tagged with `"kind": "cad" | "conditioned" | "skinned"`, pruned before execution by downstream `"requires": {"<dep>": "<kind>"}`.
5. **Incremental edits:** A session persists `products`, `inputs`, `revision`, and multi-revision SHA-256 CAS caches. On follow-up turns, send **only changed/added products**, `revision: <last>`, and `"receipt": "changed"`.
6. **Zero-spawn discovery:** Fetch compact 6-engine Pipe skeletons in `<0.1 ms` via `{"catalog": "cards"}`, or batch native tool schemas via `{"catalog": ["sculta", "jolteon"]}`.
7. **Multi-user sessions & `mote`:** Pass `"session": "<user_id>"` when multiplexing multiple callers (e.g. `mote serve`) over one pooled gateway so revisions and outputs stay isolated while sharing one `WorkerPool`. Bootstrap a `mote` home with `python3 gateway.py mote-init --dir ~/.mote --variant planner-only`.
