---
name: planner
description: Plan and execute multi-engine 2D and 3D deliverable DAGs backward across Clipen, Sculta, Hullyeah, BoneDry, Jolteon, and Rootcause using the `achieve` MCP tool with parallel execution, persistent engine workers, and early-cutoff SHA-256 caching.
---

# Goal Planner (`achieve`)

Use `achieve` whenever a task spans **two or more engines** across the Wrong.Systems stack (`clipen`, `sculta`, `hullyeah`, `bonedry`, `jolteon`, `rootcause`). For single-engine iterative modeling, call that engine's 4-tool MCP server (`eval`, `inspect`, `tx`, `export`) directly.

## Core Wiring Rules

1. **Declare dependencies inline via `${goal}` or `${goal:slot}`** inside `code`, `script`, or `calls` — never add a `"depends"` key.
2. **Engine import verbs:**
   - **Jolteon:** `import("${shape}")` (and pair `"png_size": [W, H]` with `render(..., res=(W, H))`)
   - **Sculta:** `load("${mesh}")`, `load_scene("${baked}")` (preserves named parts, strips `UCX_*` hulls/LODs), `load_solid("${mesh}")`, or `"script": "${profile:sculta}"` for Clipen 2D extrusion scripts
   - **Hullyeah:** `asset = load("${solid}") | weld(preserve_parts=true) | fix_normals()`
   - **BoneDry:** `assembly = load("${visual}")`
3. **Rigid mechanisms needing UVs + ORM maps + `UCX_*` hulls + animation + verified renders:** Use the built-in rigid recipe (`goals: ["animated", "preview"]`, top-level `geometry` in Sculta-Pipe keeping parts separate with `_tmp` cutters, and `motion` in BoneDry-Pipe referencing preloaded `assembly`), which binds motion onto Hullyeah's textured/hulled GLB automatically.
4. **Incremental edits:** A session persists `products`, `inputs`, `revision`, and multi-revision CAS caches. On follow-up turns, send **only changed products**, `revision: <last>`, and `"receipt": "changed"`.
5. **Batch schema lookup:** Fetch multiple backend schemas in one turn with `{"catalog": ["sculta", "jolteon"]}` (or `"all"`).
