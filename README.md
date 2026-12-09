# Goal Planner (`achieve`)

Zero-dependency cross-engine MCP gateway that resolves deliverable DAGs backward across **Clipen**, **Sculta**, **Hullyeah**, **BoneDry**, **Jolteon**, and **Rootcause**, executes independent branches concurrently over persistent MCP worker pools, and caches artifacts by early-cutoff SHA-256 receipts.

## Start the Gateway

Requires Python 3.10+ and release binaries for the engines your graph uses (in sibling checkouts under `STACK_REPOS` or on `PATH`).

```sh
python3 gateway.py --output /tmp/goal-planner
```

Optional flags:
- `--max-workers N` — Maximum concurrent DAG nodes (default: `min(8, cpu_count)`).
- `--pool-size N` — Retained persistent MCP workers per engine (default: match `--max-workers`; `0` disables pooling).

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
python3 bench/bench_workflows.py --rounds 7
```

### Graded 12-Workflow Benchmark (`bench/workflows_results.json`)

Measured across 7 scored rounds per configuration at `480×480` render resolution on an 8-core Apple M1 (medians in ms):

| ID | Workflow | Nodes / Waves / Engines | Seq Cold | Parallel + Pooled | Leaf Edit | Early Cutoff | CAS Revert | Warm Hit |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `W01` | 36-bolt turbine flange | `1 / 1 / 1` | `309.1` | `306.4` (`1.01×`) | `316.3` | — | `0.21` | `0.09` |
| `W02` | Machined instrument enclosure | `2 / 2 / 2` | `64.9` | `46.0` (`1.41×`) | `38.9` | `6.68` | `0.28` | `0.12` |
| `W03` | Anodized synthesizer faceplate | `3 / 3 / 3` | `93.6` | `104.3` (`0.90×`) | `40.7` | `12.39` | `0.42` | `0.19` |
| `W04` | Conditioned valve manifold | `4 / 3 / 3` | `248.1` | `221.5` (`1.12×`) | `38.6` | `27.93` | `0.51` | `0.20` |
| `W05` | Typed optical turret routing | `4 / 3 / 2` | `278.6` | `66.1` (`4.21×`) | `35.7` | `24.61` | `0.47` | `0.29` |
| `W06` | 7-node parallel CAD studio | `7 / 2 / 2` | `242.4` | `103.4` (`2.34×`) | `49.2` | `8.70` | `0.79` | `0.33` |
| `W07` | Verified articulated hinge (`3` frames) | `6 / 4 / 4` | `197.9` | `188.4` (`1.05×`) | `103.0` | — | — | `1.55` |
| `W08` | Eroded alpine ridge & shelter | `4 / 2 / 3` | `277.7` | `186.9` (`1.49×`) | `79.0` | `1.68` | `0.54` | `0.22` |
| `W09` | 5-engine botanical courtyard | `6 / 3 / 5` | `220.2` | `111.8` (`1.97×`) | `32.0` | `12.99` | `0.59` | `0.30` |
| `W10` | All-6-engine chronometer showcase | `9 / 4 / 6` | `472.2` | `281.6` (`1.68×`) | `46.6` | `10.21` | `0.90` | `0.41` |
| `W11` | 16-node modular robotics kit | `16 / 3 / 4` | `262.2` | `96.2` (`2.73×`) | `32.5` | `3.93` | `1.35` | `0.68` |
| `W12` | 24-node 6-engine pump pipeline | `24 / 4 / 6` | `609.6` | `229.0` (`2.66×`) | `45.4` | `4.90` | `2.00` | `1.07` |
