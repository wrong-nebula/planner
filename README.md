# Goal Planner (`achieve`)

Zero-dependency cross-engine MCP gateway that resolves deliverable DAGs backward across **Clipen**, **Sculta**, **Hullyeah**, **BoneDry**, **Jolteon**, and **Rootcause**, executes independent branches concurrently over persistent MCP worker pools, and caches artifacts by early-cutoff SHA-256 receipts.

## Start the Gateway

Requires Python 3.10+ and release binaries for the engines your graph uses (in sibling checkouts under `STACK_REPOS` or on `PATH`).

```sh
python3 gateway.py --output /tmp/goal-planner
```

Optional flags:
- `--max-workers N` — Maximum concurrent DAG nodes (default: `min(8, cpu_count)`).
- `--pool-size N` — Retained persistent MCP workers per engine (default: `4`; `0` disables pooling).

## Example: Render a Model Across Two Engines

```json
{
  "goals": ["poster"],
  "products": {
    "poster": {
      "engine": "jolteon",
      "code": "import(\"${shape}\")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv(\"studio_3point\")\nrender(engine=\"fast\",res=(128,128),tone=\"agx\")",
      "output": "poster.png",
      "png_size": [128, 128]
    },
    "shape": {
      "engine": "sculta",
      "code": "part = box(1, 2, 0.5) | bevel(all, 0.08)",
      "output": "shape.glb"
    }
  }
}
```

## Capabilities

- **Parallel wave execution:** Independent branches run concurrently through a deadlock-free Kahn ready-queue while `ran` preserves deterministic topological order.
- **Persistent MCP worker pool:** Keeps hot engine processes per backend (`tx` reset on checkout; automatic teardown on error), cutting cold per-node overhead by up to 15×.
- **Early-cutoff multi-revision CAS:** Cache keys fingerprint canonical specs, engine binaries, and referenced upstream `sha256` digests (excluding ephemeral paths), skipping downstream renders when upstream rebuilds emit identical bytes and hitting in `0 ms` across A → B → A toggles.
- **Six-engine native coverage:** Supports Clipen multi-format exports (`.sculta`/`.forma`, `.svg`, `.ai`, `.pdf`, `.dxf`, `.png`) + `"script": "${profile:sculta}"` handoff into Sculta, Rootcause single-`.glb` `"code"` sugar or explicit `"calls"`, typed `kind`/`requires` contracts, `"receipt": "changed"` deltas, batched `{"catalog": ["sculta", "jolteon"]}`, and the verified rigid-assembly recipe (`cad`, `visual`, `animated`, `preview`, `world`, `scene_preview`).

## Tests & Benchmarks

```sh
python3 -m unittest discover -s tests -v
python3 bench/bench_planner.py
```
