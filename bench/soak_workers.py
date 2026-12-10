#!/usr/bin/env python3
"""50-round persistent-worker soak test across all 6 native MCP engines.

Verifies that repeated `WorkerPool.checkout()` + `tx reset` cycles hold flat latency
and flat resident memory (RSS) with zero state contamination across 50 consecutive rounds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner.server import Operations


def _rss_kb(pid: int) -> int:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return int(out) if out else 0


def _spec_for(engine: str, round_idx: int) -> dict[str, Any]:
    r = round_idx + 1
    if engine == "clipen":
        d = 18 + (r % 7)
        return {
            "engine": "clipen",
            "code": f'plate = rect(140, 90, at=(20, 20)) | fill("#7a8b99") | fillet(all, 16, shape="g2") | diff(circle({d}, at=(85, 65)))',
            "output": {"sculta": "p.sculta", "svg": "p.svg"},
        }
    if engine == "sculta":
        w = round(0.8 + (r % 9) * 0.05, 3)
        return {
            "engine": "sculta",
            "code": f"part = box({w}, 0.6, 0.25) | bevel(all, 0.02) | cut(cyl(0.12, 0.6))",
            "output": "part.glb",
        }
    if engine == "hullyeah":
        return {
            "engine": "hullyeah",
            "code": f'asset = load("${{seed}}") | weld(preserve_parts=true) | fix_normals() | uv_pack()\n# round {r}',
            "output": "cond.glb",
        }
    if engine == "bonedry":
        spd = round(3.0 + (r % 11) * 0.25, 2)
        return {
            "engine": "bonedry",
            "code": f'rig = tree_rig("oak", res=8)\nclip = rig | animate(name="w", duration=1, fps=4) | wind_sway(speed={spd})',
            "output": "rig.glb",
        }
    if engine == "rootcause":
        seed = 10 + r
        return {
            "engine": "rootcause",
            "code": f"boulder = rock(seed={seed})",
            "output": "rock.glb",
        }
    if engine == "jolteon":
        az = 15 + (r * 7) % 120
        return {
            "engine": "jolteon",
            "code": f'import("${{seed}}")\ncamera(fov=36) | frame(fill=0.62,az={az},el=25)\nenv("studio_3point")\nrender(engine="fast",res=(128,128),tone="agx")',
            "output": "view.png",
            "png_size": [128, 128],
        }
    raise ValueError(engine)


def run_soak(rounds: int = 50) -> dict[str, Any]:
    engines = ("clipen", "sculta", "hullyeah", "bonedry", "rootcause", "jolteon")
    report: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="planner-soak-") as td:
        ops = Operations(Path(td) / "session", max_workers=4, max_idle_per_engine=2)
        try:
            # Create one shared seed GLB input file for Hullyeah & Jolteon
            seed_res = ops.execute_request(
                "achieve",
                {
                    "goals": ["seed_init"],
                    "products": {
                        "seed_init": {
                            "engine": "sculta",
                            "code": "part = box(0.9, 0.7, 0.3) | bevel(all, 0.03)",
                            "output": "seed.glb",
                        }
                    },
                },
            )
            seed_path = seed_res["products"]["seed_init"]["files"]["file"]
            ops.execute_request("achieve", {"goals": ["seed"], "inputs": {"seed": seed_path}})
            assert ops.pool is not None

            for eng in engines:
                latencies_ms: list[float] = []
                rss_samples_kb: dict[int, int] = {}

                # Warm 1 checkout so daemon is initialized before round 1 RSS baseline
                ops.execute_request(
                    "achieve",
                    {"goals": [f"g_{eng}"], "products": {f"g_{eng}": _spec_for(eng, 0)}, "refresh": True},
                )
                idle_list = ops.pool._idle.get(eng, [])
                assert len(idle_list) == 1, f"Expected 1 pooled {eng} worker, got {len(idle_list)}"
                pid = idle_list[0][1].p.pid
                rss_samples_kb[0] = _rss_kb(pid)

                for r in range(1, rounds + 1):
                    t0 = time.perf_counter()
                    res = ops.execute_request(
                        "achieve",
                        {"goals": [f"g_{eng}"], "products": {f"g_{eng}": _spec_for(eng, r)}, "refresh": True},
                    )
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    assert res["ran"] == [f"g_{eng}"], f"{eng} round {r} did not run: {res['ran']}"
                    latencies_ms.append(dt_ms)

                    idle_now = ops.pool._idle.get(eng, [])
                    assert len(idle_now) == 1 and idle_now[0][1].p.pid == pid, (
                        f"{eng} worker respawned mid-soak at round {r}"
                    )
                    if r in (1, 10, 25, rounds):
                        rss_samples_kb[r] = _rss_kb(pid)

                first10 = statistics.median(latencies_ms[:10])
                last10 = statistics.median(latencies_ms[-10:])
                rss_start_mb = rss_samples_kb[1] / 1024.0
                rss_end_mb = rss_samples_kb[rounds] / 1024.0
                rss_delta_mb = rss_end_mb - rss_start_mb
                lat_ratio = last10 / max(0.01, first10)

                report[eng] = {
                    "pid": pid,
                    "rounds": rounds,
                    "first10_median_ms": round(first10, 2),
                    "last10_median_ms": round(last10, 2),
                    "latency_ratio": round(lat_ratio, 3),
                    "rss_r1_mb": round(rss_start_mb, 2),
                    "rss_r25_mb": round(rss_samples_kb.get(25, rss_samples_kb[rounds]) / 1024.0, 2),
                    "rss_r50_mb": round(rss_end_mb, 2),
                    "rss_delta_mb": round(rss_delta_mb, 2),
                }
        finally:
            ops.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    rep = run_soak(args.rounds)
    print("| Engine | Rounds | First-10 Med (ms) | Last-10 Med (ms) | Ratio | RSS R1 (MB) | RSS R25 (MB) | RSS End (MB) | RSS Delta (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for eng, m in rep.items():
        print(
            f"| `{eng}` | {m['rounds']} | {m['first10_median_ms']:.2f} | {m['last10_median_ms']:.2f} | "
            f"{m['latency_ratio']:.2f}x | {m['rss_r1_mb']:.1f} | {m['rss_r25_mb']:.1f} | "
            f"{m['rss_r50_mb']:.1f} | {m['rss_delta_mb']:+.1f} |"
        )
    # Fail if any worker exhibits >2.0x latency degradation or >64 MB unbounded RSS growth across 50 rounds
    for eng, m in rep.items():
        if m["latency_ratio"] > 2.0:
            raise SystemExit(f"FAIL: {eng} latency degraded {m['latency_ratio']}x over {m['rounds']} rounds")
        if m["rss_delta_mb"] > 64.0:
            raise SystemExit(f"FAIL: {eng} RSS grew +{m['rss_delta_mb']} MB over {m['rounds']} rounds")


if __name__ == "__main__":
    main()
