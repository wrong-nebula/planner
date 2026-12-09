#!/usr/bin/env python3
"""Four-stage Goal Planner benchmark across all 6 native Wrong.Systems engines."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner.server import Operations

CAMERA_128 = (
    '\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")'
    '\nrender(engine="fast",res=(128,128),tone="agx")'
)


def make_six_engine_dag(i: int) -> dict:
    """8-node, 6-engine DAG exercising Clipen, Sculta, Hullyeah, BoneDry, Rootcause, and Jolteon."""
    return {
        "goals": ["studio_iso", "studio_top", "rig", "world"],
        "products": {
            "profile": {
                "engine": "clipen",
                "code": f'p = rect({110 + i}, 80, at=(20, 20)) | fill("#7a8b99") | fillet(all, 14, shape="g2")',
                "output": {"sculta": "profile.sculta", "svg": "profile.svg"},
            },
            "extruded": {
                "engine": "sculta",
                "script": "${profile:sculta}",
                "output": "extruded.glb",
            },
            "pillar": {
                "engine": "sculta",
                "code": f"c = cyl(0.25, 0.{5 + i % 4}) | bevel(all, 0.03) | move(0.6, 0, 0)",
                "output": "pillar.glb",
            },
            "conditioned": {
                "engine": "hullyeah",
                "code": 'asset = load("${pillar}") | weld(preserve_parts=true) | fix_normals()',
                "output": "conditioned.glb",
            },
            "rig": {
                "engine": "bonedry",
                "code": f'r = tree_rig("oak", res=12)\nclip = r | animate(name="wind",duration=1,fps=4) | wind_sway(speed=5.{1 + i % 8})',
                "output": "tree.glb",
            },
            "world": {
                "engine": "rootcause",
                "code": f"boulder = rock(seed={20 + i})",
                "output": "boulder.glb",
            },
            "studio_iso": {
                "engine": "jolteon",
                "code": 'import("${extruded}")\nimport("${conditioned}")' + CAMERA_128,
                "output": "iso.png",
                "png_size": [128, 128],
            },
            "studio_top": {
                "engine": "jolteon",
                "code": 'import("${world}",as="environment")\nimport("${conditioned}") | move(0, -3.2, 0.5)'
                + CAMERA_128.replace("az=32,el=25", "az=0,el=78"),
                "output": "top.png",
                "png_size": [128, 128],
            },
        },
    }


def make_cad_studio_dag(i: int) -> dict:
    """7-node CAD Studio DAG (4x Sculta -> 3x Jolteon 128x128)."""
    return {
        "goals": ["view_iso", "view_top", "view_front"],
        "products": {
            "p1": {"engine": "sculta", "code": f"a = box(1.{i}, 1, 0.5) | bevel(all, 0.05)", "output": "p1.glb"},
            "p2": {"engine": "sculta", "code": f"b = cyl(0.3, 1.{i}) | move(1.1, 0, 0)", "output": "p2.glb"},
            "p3": {"engine": "sculta", "code": f"c = sphere(0.{3 + i % 5}) | move(-1.1, 0, 0)", "output": "p3.glb"},
            "p4": {"engine": "sculta", "code": "d = torus(0.6, 0.15) | move(0, 1.1, 0)", "output": "p4.glb"},
            "view_iso": {
                "engine": "jolteon",
                "code": 'import("${p1}")\nimport("${p2}")\nimport("${p3}")\nimport("${p4}")' + CAMERA_128,
                "output": "iso.png",
                "png_size": [128, 128],
            },
            "view_top": {
                "engine": "jolteon",
                "code": 'import("${p1}")\nimport("${p2}")' + CAMERA_128.replace("az=32,el=25", "az=0,el=80"),
                "output": "top.png",
                "png_size": [128, 128],
            },
            "view_front": {
                "engine": "jolteon",
                "code": 'import("${p3}")\nimport("${p4}")' + CAMERA_128.replace("az=32,el=25", "az=90,el=10"),
                "output": "front.png",
                "png_size": [128, 128],
            },
        },
    }


def bench_suite(label: str, make_fn, rounds: int = 7) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # Warm OS page cache
        d_warm = root / "warm"
        d_warm.mkdir()
        ow = Operations(d_warm, max_workers=8, max_idle_per_engine=4)
        ow.execute_request("achieve", make_fn(0))
        ow.close()

        # 1 & 2. Sequential cold + stat-guarded warm + plan_only (fresh process per node: max_workers=1, pool=0)
        d_seq = root / "seq"
        d_seq.mkdir()
        o_seq = Operations(d_seq, max_workers=1, max_idle_per_engine=0)
        plan_cold, plan_cached, seq_cold, warm_hits = [], [], [], []
        for i in range(1, rounds + 1):
            dag = make_fn(i)
            t0 = time.perf_counter()
            o_seq.execute_request("achieve", {**dag, "plan_only": True})
            plan_cold.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            o_seq.execute_request("achieve", dag)
            seq_cold.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            o_seq.execute_request("achieve", {"goals": dag["goals"], "plan_only": True})
            plan_cached.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            o_seq.execute_request("achieve", {"goals": dag["goals"]})
            warm_hits.append((time.perf_counter() - t0) * 1e3)
        o_seq.close()

        # 3. Parallel DAG (fresh process per node: max_workers=8, pool=0)
        d_par = root / "par"
        d_par.mkdir()
        o_par = Operations(d_par, max_workers=8, max_idle_per_engine=0)
        par_cold = []
        for i in range(1, rounds + 1):
            t0 = time.perf_counter()
            o_par.execute_request("achieve", make_fn(i))
            par_cold.append((time.perf_counter() - t0) * 1e3)
        o_par.close()

        # 4. Parallel DAG + Persistent Worker Pool (max_workers=8, pool=4)
        d_pool = root / "pool"
        d_pool.mkdir()
        o_pool = Operations(d_pool, max_workers=8, max_idle_per_engine=4)
        o_pool.execute_request("achieve", make_fn(99))  # pre-populate persistent workers
        pool_cold = []
        for i in range(1, rounds + 1):
            t0 = time.perf_counter()
            o_pool.execute_request("achieve", make_fn(i))
            pool_cold.append((time.perf_counter() - t0) * 1e3)
        o_pool.close()

    m_seq = statistics.median(seq_cold)
    m_par = statistics.median(par_cold)
    m_pool = statistics.median(pool_cold)
    summary = {
        "workload": label,
        "plan_only_new_ms": round(statistics.median(plan_cold), 3),
        "plan_only_cached_ms": round(statistics.median(plan_cached), 3),
        "sequential_cold_ms": round(m_seq, 2),
        "parallel_fresh_ms": round(m_par, 2),
        "parallel_pooled_ms": round(m_pool, 2),
        "warm_stat_hit_ms": round(statistics.median(warm_hits), 3),
        "speedup_parallel": round(m_seq / m_par, 2),
        "speedup_parallel_pooled": round(m_seq / m_pool, 2),
        "pooled_series_ms": [round(x, 2) for x in pool_cold],
    }
    print(f"\n=== {label} ({rounds} scored rounds) ===")
    print(f"  1a. plan_only (new graph)                : {summary['plan_only_new_ms']:7.3f} ms")
    print(f"  1b. plan_only (cached graph)             : {summary['plan_only_cached_ms']:7.3f} ms")
    print(f"  2a. Sequential cold (legacy baseline)    : {summary['sequential_cold_ms']:7.2f} ms")
    print(f"  2b. Warm stat-guarded CAS hit            : {summary['warm_stat_hit_ms']:7.3f} ms")
    print(f"  3.  Parallel DAG (fresh procs)           : {summary['parallel_fresh_ms']:7.2f} ms  ({summary['speedup_parallel']:.2f}x)")
    print(f"  4.  Parallel DAG + Persistent Pool       : {summary['parallel_pooled_ms']:7.2f} ms  ({summary['speedup_parallel_pooled']:.2f}x)")
    print(f"      Pooled round series (ms)             : {summary['pooled_series_ms']}")
    return summary


if __name__ == "__main__":
    results = [
        bench_suite("8-Node All-6-Engine DAG (Clipen -> Sculta -> Hullyeah + BoneDry + Rootcause -> 2x Jolteon)", make_six_engine_dag),
        bench_suite("7-Node CAD Studio DAG (4x Sculta -> 3x Jolteon 128x128)", make_cad_studio_dag),
    ]
    out_path = ROOT / "bench" / "latest_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
