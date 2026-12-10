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
- **Six-engine native coverage:** Supports Clipen multi-format exports (`.sculta`/`.forma`, `.svg`, `.ai`, `.pdf`, `.dxf`, `.png`) + `"script": "${profile:sculta}"` handoff into Sculta, Rootcause single-`.glb` `"code"` sugar or explicit `"calls"`, typed `kind`/`requires` contracts, `"receipt": "changed"` deltas, batched `{"catalog": ["sculta", "jolteon"]}`, optional `"session"` multiplexing for multi-user servers (`mote serve`), clean `SIGTERM` worker teardown, and the verified rigid-assembly recipe (`cad`, `visual`, `animated`, `preview`, `world`, `scene_preview`).

## Using with `mote` (`github.com/slavingia/mote`)

Scaffold a ready-to-run `MOTE_HOME` (`mcp.json`, `config.json`, `SOUL.md`, prompt-cached `BODY.md` routing table, and seeded `skills/wrong-systems/` searchable via `mote recall`):

```sh
python3 gateway.py mote-init --dir ~/.mote --variant planner-only
```

Supported `--variant` profiles:
- `planner-only` *(default)* — 1 pooled `wrong-planner` stdio server (all 6 engines + parallel DAGs + SHA-256 CAS).
- `mote-serve` — `planner-only` + per-user `"session"` multiplexing and `mote state display` live render updates for `mote serve`.
- `locked-down` — `tools: ["mcp", "read"]` (no shell/file editing) for safe hosted embedding (`~1,368` fixed tokens/step).
- `hybrid` — `wrong-planner` + direct `sculta` + remote `https://wrong.systems/mcp`.
- `per-engine-direct` — 6 direct native engine MCP servers (baseline comparison).

## Tests & Benchmarks

```sh
python3 -m unittest discover -s tests -v
python3 tests/test_mote_fuzz_workflows.py --seed 42
python3 bench/soak_workers.py --rounds 50
python3 bench/bench_planner.py
python3 bench/bench_workflows.py --rounds 7
python3 bench/bench_mote_variants.py --rounds 5
python3 bench/eval_planner_ax.py --self-test --suite all
```

### Graded 12-Workflow Benchmark (`bench/workflows_results.json`)

Measured across 7 scored rounds per configuration at `480×480` render resolution on an 8-core Apple M1 (medians in ms):

| ID | Workflow | Nodes / Waves / Engines | Seq Cold | Parallel + Pooled | Leaf Edit | Early Cutoff | CAS Revert | Warm Hit |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `W01` | 36-bolt turbine flange | `1 / 1 / 1` | `161.3` | `154.4` (`1.04×`) | `154.8` | — | `0.18` | `0.10` |
| `W02` | Machined instrument enclosure | `2 / 2 / 2` | `53.7` | `38.6` (`1.39×`) | `33.4` | `5.35` | `0.26` | `0.11` |
| `W03` | Anodized synthesizer faceplate | `3 / 3 / 3` | `87.0` | `68.5` (`1.27×`) | `36.9` | `11.86` | `0.43` | `0.18` |
| `W04` | Conditioned valve manifold | `4 / 3 / 3` | `221.5` | `184.9` (`1.20×`) | `32.5` | `17.19` | `0.43` | `0.21` |
| `W05` | Typed optical turret routing | `4 / 3 / 2` | `90.4` | `48.2` (`1.87×`) | `30.3` | `13.06` | `0.47` | `0.19` |
| `W06` | 7-node parallel CAD studio | `7 / 2 / 2` | `179.3` | `71.4` (`2.51×`) | `34.5` | `4.78` | `0.64` | `0.30` |
| `W07` | Verified articulated hinge (`3` frames) | `6 / 4 / 4` | `162.9` | `150.5` (`1.08×`) | `64.4` | — | — | `0.74` |
| `W08` | Eroded alpine ridge & shelter | `4 / 2 / 3` | `264.8` | `157.9` (`1.68×`) | `69.5` | `1.51` | `0.44` | `0.21` |
| `W09` | 5-engine botanical courtyard | `6 / 3 / 5` | `214.5` | `114.2` (`1.88×`) | `28.3` | `14.29` | `0.62` | `0.33` |
| `W10` | All-6-engine chronometer showcase | `9 / 4 / 6` | `494.8` | `276.2` (`1.79×`) | `42.3` | `9.39` | `0.90` | `0.41` |
| `W11` | 16-node modular robotics kit | `16 / 3 / 4` | `266.6` | `83.5` (`3.19×`) | `29.3` | `3.09` | `1.42` | `0.69` |
| `W12` | 24-node 6-engine pump pipeline | `24 / 4 / 6` | `586.7` | `189.5` (`3.10×`) | `43.1` | `4.31` | `2.00` | `0.98` |

### 5-Turn Multi-Engine Agent Experience Benchmark (`bench/ax_complex5_results.jsonl`)

Live `gemini-2.5-flash` evaluation across 4 five-turn workflows (`20` turns / `16` stateful cache transitions per arm, spanning typed `kind`/`requires` alternative pruning, the verified rigid mechanism recipe + partial `preview_cache` expansion, 5-engine `load_solid` + `load_scene` early cutoff, and an all-6-engine chronometer DAG with multi-revision CAS undo):

| Arm | Tasks Passed | Turn Compliance | Cache Discipline | LLM Calls *(min 40)* | `catalog` Detours | MCP Errors | Total Tokens | Median 5-Turn Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer1_fast` *(no JIT)* | `1/4` | `5/20` | `4/16` | `99` | `8` | `78` | `997,463` | `43.28 s` |
| `eager_all_skills` *(all 7 `SKILL.md` static)* | `1/4` | `5/20` | `5/16` | `73` | `2` | `43` | `2,071,239` | `49.46 s` |
| **`unified_jit` (`plugin/hooks/rules.yaml` v1.2)** | **`4/4`** | **`20/20`** | **`16/16`** | **`41`** | **`0`** | **`1`** | **`217,083`** | **`12.96 s`** |

### 216-Turn Cross-Model Mixed Coding + Zero-Keyword Benchmark (`bench/ax_natural_mixed_results.jsonl`)

Evaluates 4 six-turn mixed sessions (`24` turns/arm: `16` zero-engine-name natural-language 3D turns interleaved with `8` adversarial coding negative-control traps such as `CSS cascade`, `SQLAlchemy ORM uvx`, `B-tree profile step`, and `React <svg> PNG`) under a neutral general-purpose coding system prompt:

| Model | Arm | Tasks Passed | Turn Compliance | Cache / Control | JIT FP | LLM Calls | MCP Errors | Total Tokens | Median 6-Turn Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-2.5-flash` | `layer1_fast` | `0/4` | `9/24` | `8/20` | `0/8` | `101` | `48` | `833,933` | `34.52 s` |
| `gemini-2.5-flash` | `eager_all_skills` | `0/4` | `11/24` | `10/20` | `0/8` | `96` | `44` | `2,599,587` | `48.95 s` |
| `gemini-2.5-flash` | **`unified_jit` (v1.3)** | **`4/4`** | **`24/24`** | **`20/20`** | **`0/8`** | **`57`** | **`4`** | **`276,137`** | **`14.46 s`** |
| `gemini-3-flash-preview` | `layer1_fast` | `0/4` | `11/24` | `8/20` | `0/8` | `84` | `25` | `635,793` | `95.77 s` |
| `gemini-3-flash-preview` | `eager_all_skills` | `1/4` | `17/24` | `13/20` | `0/8` | `67` | `14` | `1,701,734` | `71.57 s` |
| `gemini-3-flash-preview` | **`unified_jit` (v1.3)** | **`4/4`** | **`24/24`** | **`20/20`** | **`0/8`** | **`53`** | **`5`** | **`249,008`** | **`33.69 s`** |
| `gemini-2.5-flash-lite` | `layer1_fast` | `0/4` | `8/24` | `8/20` | `0/8` | `64` | `46` | `219,250` | `32.09 s` |
| `gemini-2.5-flash-lite` | `eager_all_skills` | `0/4` | `8/24` | `8/20` | `0/8` | `47` | `15` | `1,017,215` | `49.27 s` |
| `gemini-2.5-flash-lite` | **`unified_jit` (v1.3.2)** | **`3/4`** | **`22/24`** | **`18/20`** | **`0/8`** | **`46`** | **`0`** | **`147,837`** | **`24.53 s`** |
| **3-Model Combined** | `layer1_fast` | `0/12` | `28/72` | `24/60` | `0/24` | `249` | `119` | `1,688,976` | — |
| **3-Model Combined** | `eager_all_skills` | `1/12` | `36/72` | `31/60` | `0/24` | `210` | `73` | `5,318,536` | — |
| **3-Model Combined** | **`unified_jit` (v1.3.2)** | **`11/12`** | **`70/72`** | **`58/60`** | **`0/24`** | **`156`** | **`9`** | **`672,982` (`7.90×` less)** | — |

### `mote` Integration Variants Benchmark (`bench/mote_variants_results.json`)

Measured against real `slavingia/mote` (`mote.mcp`, `mote.recall`, `mote.serve`) and all 6 native Rust binaries at `256×256` across 5 scored rounds (medians in ms):

| Workflow | MCP Calls (`planner` vs `direct`) | `planner-only` Steady | `per-engine-direct` Steady | Leaf Edit | Early Cutoff | CAS Revert |
|---|---:|---:|---:|---:|---:|---:|
| `M1` 2-engine Sculta → Jolteon | **`1`** vs `5` | **`10.15`** (`1.30×`) | `13.23` | `8.20` | `1.41` | `0.42` |
| `M2` 3-engine Clipen → Sculta → Jolteon | **`1`** vs `9` | `16.60` | `10.91` | `12.73` | `3.15` | `0.61` |
| `M3` 4-stage Hullyeah `load_scene` | **`1`** vs `10` | `14.17` | `12.64` | `7.48` | `1.51` | `0.46` |
| `M4` 5-node parallel fan-out | **`1`** vs `12` | **`97.08`** (`1.04×`) | `101.02` | `19.06` | `1.64` | `0.69` |
| `M5` All-6-engine showcase | **`1`** vs `16` | **`127.93`** (`1.22×`) | `156.09` | **`20.25`** (`7.7×`) | **`2.29`** (`68×`) | **`0.72`** (`217×`) |

- **Prompt budget:** `1,368–1,612` est. fixed tokens (`3.12×–3.67×` less than eager 6-engine MCP preloading at `+3,481` tokens/request; `0` prompt tokens for `12.9 KB` seeded skills).
- **Multi-user `mote serve`:** Multiplexed `"session"` over 1 pooled gateway runs `4` concurrent users in `40.97 ms` cold / `18.04 ms` leaf edit vs `76.76 ms` / `57.76 ms` (`1.87×–3.20×` faster) for isolated per-user gateways.
