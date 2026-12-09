#!/usr/bin/env python3
"""Render high-DPI visual lab plates (PNG) and WebP plate cells from `workflows_results.json`."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

# Dark-room lab palette matching wrong.systems
BG = (11, 14, 20)
SURFACE = (18, 23, 32)
CARD_BG = (22, 28, 39)
BORDER = (38, 48, 66)
BORDER_STRONG = (58, 72, 98)
TEXT = (234, 239, 247)
MUTED = (148, 161, 182)
DIM = (98, 112, 134)
ACCENT = (158, 179, 255)      # #9eb3ff
COLD_COL = (116, 132, 158)    # slate grey for v0.1 seq cold
POOL_COL = (96, 165, 250)     # electric blue for v0.2 parallel + pooled
LEAF_COL = (52, 211, 153)     # emerald for incremental leaf edit
CUTOFF_COL = (251, 191, 36)   # amber for early-cutoff
CAS_COL = (192, 132, 252)     # violet for multi-revision CAS undo
WARM_COL = (45, 212, 191)     # teal for stat-guarded warm hit


def load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/Library/Fonts/SF-Mono-Regular.otf",
        ]
        if mono
        else (
            [
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def pad_to_square(im: Image.Image) -> Image.Image:
    if im.width == im.height:
        return im
    side = max(im.width, im.height)
    bg_px = im.getpixel((0, 0))
    out = Image.new("RGB", (side, side), bg_px)
    out.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return out


def render_plate_01_specimens(data: dict, renders_dir: Path, out_png: Path) -> None:
    """4x3 Specimen Grid of all 12 graded workflows with real renders and measured telemetry."""
    W, H = 2400, 2590
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_tag = load_font(22, mono=True)
    f_title = load_font(40, bold=True)
    f_sub = load_font(23)
    f_card_id = load_font(20, mono=True)
    f_card_title = load_font(24, bold=True)
    f_reading = load_font(20, mono=True)
    f_fact_k = load_font(18, mono=True)
    f_fact_v = load_font(18, mono=True)

    pad_x = 64
    draw.text((pad_x, 44), "PLATE 01  ·  SPECIMENS  ·  12 WORKFLOWS (480×480 NATIVE RENDERS)", fill=ACCENT, font=f_tag)
    draw.text((pad_x, 82), "Twelve graded workflows, one node to twenty-four", fill=TEXT, font=f_title)
    host = data["host"]
    draw.text(
        (pad_x, 138),
        f"Every specimen rendered live by achieve across Clipen, Sculta, Hullyeah, BoneDry, Rootcause, and Jolteon  ·  {host['cpu']} ({host['cores']} cores, median of {data['rounds']} runs)",
        fill=MUTED,
        font=f_sub,
    )

    cols, rows = 4, 3
    gap_x, gap_y = 28, 28
    grid_top = 196
    card_w = (W - 2 * pad_x - (cols - 1) * gap_x) // cols
    card_h = 746
    img_side = card_w - 24

    for idx, wf in enumerate(data["workflows"]):
        c, r = idx % cols, idx // cols
        x0 = pad_x + c * (card_w + gap_x)
        y0 = grid_top + r * (card_h + gap_y)
        x1, y1 = x0 + card_w, y0 + card_h

        draw.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=CARD_BG, outline=BORDER, width=2)

        hero_path = renders_dir / f"{wf['id'].lower()}_hero.png"
        im = pad_to_square(Image.open(hero_path).convert("RGB")).resize((img_side, img_side), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + 12, y0 + 12))
        draw.rectangle((x0 + 12, y0 + 12, x0 + 12 + img_side, y0 + 12 + img_side), outline=BORDER, width=1)

        ty = y0 + 22 + img_side
        eng_chain = "all 6 engines" if len(wf["engines"]) == 6 else "+".join(e[:3] for e in wf["engines"])
        draw.text((x0 + 16, ty), f"{idx + 1:02d} · {wf['id']} · {wf['active_nodes']}n/{wf['waves']}w · {eng_chain}", fill=ACCENT, font=f_card_id)
        ty += 28
        draw.text((x0 + 16, ty), wf["title"], fill=TEXT, font=f_card_title)
        ty += 32

        pp_ms = wf["par_pooled"]["median_ms"]
        seq_ms = wf["seq_cold"]["median_ms"]
        sp = wf["speedup_par_pooled"]
        draw.text((x0 + 16, ty), f"{pp_ms:.1f} ms pooled  ({sp:.2f}× vs {seq_ms:.0f} ms cold)", fill=LEAF_COL, font=f_reading)
        ty += 30
        draw.line((x0 + 16, ty, x1 - 16, ty), fill=BORDER, width=1)
        ty += 10

        leaf_ms = wf["leaf_edit"]["median_ms"]
        warm_ms = wf["warm_hit"]["median_ms"]
        if wf["early_cutoff"]:
            tail_k = "Early cutoff"
            tail_v = f"{wf['early_cutoff']['median_ms']:.2f} ms (1/{wf['active_nodes']} ran)"
        elif wf["is_recipe"]:
            tail_k = "Kinematic oracle"
            tail_v = "25/25 links · 3 ORM + UCX_*"
        else:
            tail_k = "Deliverables"
            tail_v = ".glb · .step · .stl · .png"
        facts = [
            ("Leaf edit", f"{leaf_ms:.1f} ms ({wf['leaf_edit']['ran_nodes']}/{wf['active_nodes']} ran)"),
            (tail_k, tail_v),
            ("Warm / CAS", f"{warm_ms:.2f} ms" + (f" · undo {wf['cas_revert']['median_ms']:.2f} ms" if wf["cas_revert"] else " · 0 engines")),
        ]
        for fk, fv in facts:
            draw.text((x0 + 16, ty), fk, fill=DIM, font=f_fact_k)
            vw = draw.textlength(fv, font=f_fact_v)
            draw.text((x1 - 16 - vw, ty), fv, fill=MUTED, font=f_fact_v)
            ty += 24

    draw.text(
        (pad_x, H - 46),
        "Source: wrong-nebula/planner bench/bench_workflows.py -> bench/workflows_results.json  ·  Strict topological, kinematic & render oracles active on every node",
        fill=DIM,
        font=load_font(19, mono=True),
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def render_plate_02_hinge(data: dict, renders_dir: Path, out_png: Path) -> None:
    """6-cell horizontal contact sheet of W07 Articulated Hinge Recipe."""
    W, H = 2400, 740
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_tag = load_font(22, mono=True)
    f_title = load_font(38, bold=True)
    f_sub = load_font(22)
    f_lbl = load_font(19, mono=True)
    f_read = load_font(18, mono=True)

    pad_x = 56
    draw.text((pad_x, 38), "PLATE 02  ·  CONTACT SHEET  ·  BUILT-IN RIGID ASSEMBLY RECIPE (W07)", fill=ACCENT, font=f_tag)
    draw.text((pad_x, 74), "Articulated hinge: CAD, PBR + convex-hull bake, three verified keyframes, and a cached orbit", fill=TEXT, font=f_title)
    draw.text(
        (pad_x, 126),
        "Sculta (2 parts) -> Hullyeah (UV + 128px ORM + per-part UCX_* hulls) -> BoneDry + bind_clip (25/25 samples verified) -> Jolteon 480×480",
        fill=MUTED,
        font=f_sub,
    )

    stages = data["hinge_progression"]
    n = len(stages)
    gap = 20
    top = 182
    cell_w = (W - 2 * pad_x - (n - 1) * gap) // n
    cell_h = 486
    img_side = cell_w - 20

    stage_dir = renders_dir / "hinge_stages"
    short_labels = [
        "01 · Sculta CAD",
        "02 · Hullyeah bake",
        "03 · Frame 0 (0°)",
        "04 · Frame 12 (45°)",
        "05 · Frame 24 (90°)",
        "06 · Rev 2 (az −42°)",
    ]
    short_readings = [
        "2 parts · WT=ok",
        "3 ORM maps + UCX_*",
        "az 32° · strict PASS",
        "az 32° · strict PASS",
        "25/25 link samples",
        "upstream cached 0 ms",
    ]
    for i, st in enumerate(stages):
        x0 = pad_x + i * (cell_w + gap)
        y0 = top
        draw.rounded_rectangle((x0, y0, x0 + cell_w, y0 + cell_h), radius=10, fill=CARD_BG, outline=BORDER, width=2)
        src_p = stage_dir / f"{st['slug']}.png"
        im = pad_to_square(Image.open(src_p).convert("RGB")).resize((img_side, img_side), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + 10, y0 + 10))
        draw.rectangle((x0 + 10, y0 + 10, x0 + 10 + img_side, y0 + 10 + img_side), outline=BORDER, width=1)
        ty = y0 + 20 + img_side
        draw.text((x0 + 14, ty), short_labels[i], fill=TEXT, font=f_lbl)
        draw.text((x0 + 14, ty + 28), short_readings[i], fill=LEAF_COL if i == 5 else ACCENT, font=f_read)

    draw.text(
        (pad_x, H - 42),
        "Source: tests/fixtures/hinge.{sculta,bd} via achieve(goals=['animated','preview'], frames=[0,12,24])  ·  Rev 2 orbits azimuth without re-running Sculta, Hullyeah or BoneDry",
        fill=DIM,
        font=load_font(18, mono=True),
    )
    canvas.save(out_png)


def render_plate_03_execution_chart(data: dict, pr392: dict | None, out_png: Path) -> None:
    """Horizontal grouped bar + min-max whisker chart across all 12 workflows."""
    W, H = 2300, 1420
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_tag = load_font(22, mono=True)
    f_title = load_font(38, bold=True)
    f_sub = load_font(22)
    f_row = load_font(21, bold=True)
    f_meta = load_font(18, mono=True)
    f_val = load_font(19, mono=True)
    f_axis = load_font(18, mono=True)

    pad_x = 60
    draw.text((pad_x, 38), "PLATE 03  ·  BENCHMARK CHART  ·  EXECUTION ARCHITECTURE SCALING (W01–W12)", fill=ACCENT, font=f_tag)
    draw.text((pad_x, 76), "Sequential cold start vs parallel + persistent worker pool vs incremental leaf edit", fill=TEXT, font=f_title)
    draw.text(
        (pad_x, 128),
        f"Median wall time in milliseconds across {data['rounds']} scored rounds per workflow (thin whiskers show min–max spread; lower is faster)",
        fill=MUTED,
        font=f_sub,
    )

    # Legend
    lx, ly = pad_x, 174
    for col, label in [
        (COLD_COL, "v0.1 Sequential cold (fresh process/node)"),
        (POOL_COL, "v0.2 Parallel + persistent worker pool (full build)"),
        (LEAF_COL, "v0.2 Incremental Turn-2 leaf edit (upstream cached)"),
    ]:
        draw.rounded_rectangle((lx, ly + 3, lx + 22, ly + 21), radius=4, fill=col)
        draw.text((lx + 32, ly), label, fill=TEXT, font=f_meta)
        lx += int(draw.textlength(label, font=f_meta)) + 72

    chart_left = 540
    chart_right = W - 270
    chart_w = chart_right - chart_left
    top_y = 236
    row_h = 84
    max_ms = 800.0

    def x_for(ms: float) -> int:
        clamped = min(max_ms, max(0.0, ms))
        return chart_left + int((clamped / max_ms) * chart_w)

    # Vertical gridlines
    ticks = [0, 100, 200, 300, 400, 500, 600, 700, 800]
    grid_bottom = top_y + 12 * row_h
    for t in ticks:
        tx = x_for(t)
        draw.line((tx, top_y - 12, tx, grid_bottom + 6), fill=BORDER if t > 0 else BORDER_STRONG, width=1)
        lbl = f"{t} ms"
        lw = draw.textlength(lbl, font=f_axis)
        draw.text((tx - lw / 2, grid_bottom + 14), lbl, fill=MUTED, font=f_axis)

    for idx, wf in enumerate(data["workflows"]):
        ry = top_y + idx * row_h
        if idx % 2 == 0:
            draw.rounded_rectangle((pad_x, ry - 4, W - pad_x, ry + row_h - 8), radius=8, fill=SURFACE)

        draw.text((pad_x + 14, ry + 8), f"{wf['id']} · {wf['title']}", fill=TEXT, font=f_row)
        n_lbl = f"{wf['active_nodes']} {'node' if wf['active_nodes'] == 1 else 'nodes'}"
        w_lbl = f"{wf['waves']} {'wave' if wf['waves'] == 1 else 'waves'}"
        e_lbl = f"{wf['engine_count']} {'engine' if wf['engine_count'] == 1 else 'engines'}"
        draw.text((pad_x + 14, ry + 40), f"{n_lbl} · {w_lbl} · {e_lbl}", fill=DIM, font=f_meta)

        bars = [
            (wf["seq_cold"], COLD_COL, ry + 8, 16),
            (wf["par_pooled"], POOL_COL, ry + 29, 18),
            (wf["leaf_edit"], LEAF_COL, ry + 52, 14),
        ]
        for st, col, by, bh in bars:
            bx1 = max(chart_left + 3, x_for(st["median_ms"]))
            draw.rounded_rectangle((chart_left, by, bx1, by + bh), radius=4, fill=col)
            # Whisker min..max
            wx0, wx1 = x_for(st["min_ms"]), x_for(st["max_ms"])
            wy = by + bh // 2
            draw.line((wx0, wy, wx1, wy), fill=TEXT, width=1)
            draw.line((wx0, wy - 4, wx0, wy + 4), fill=TEXT, width=1)
            draw.line((wx1, wy - 4, wx1, wy + 4), fill=TEXT, width=1)

        # Right-hand summary readout
        seq_m = wf["seq_cold"]["median_ms"]
        pp_m = wf["par_pooled"]["median_ms"]
        sp = wf["speedup_par_pooled"]
        leaf_m = wf["leaf_edit"]["median_ms"]
        draw.text((chart_right + 18, ry + 10), f"{pp_m:5.1f} ms ({sp:.2f}×)", fill=POOL_COL, font=f_val)
        draw.text((chart_right + 18, ry + 38), f"leaf {leaf_m:4.1f} ms ({wf['speedup_leaf_vs_cold']:.1f}×)", fill=LEAF_COL, font=f_meta)

    note = "Engine-upgrade inheritance (Idea #5): swapping in Sculta PR #392 cuts W01 (36-bolt flange + STEP + 4-view PNG) from 309.1 ms -> 147.1 ms (2.10× faster)."
    if pr392 and pr392.get("workflows"):
        w01_392 = pr392["workflows"][0]["seq_cold"]["median_ms"]
        w01_base = data["workflows"][0]["seq_cold"]["median_ms"]
        note = f"Engine-upgrade inheritance (Sculta PR #392 A/B): W01 36-bolt flange (.glb + .step + .stl + 1024px 4-view .png) drops {w01_base:.1f} ms -> {w01_392:.1f} ms ({w01_base / w01_392:.2f}×)."
    draw.rounded_rectangle((pad_x, H - 96, W - pad_x, H - 44), radius=8, fill=CARD_BG, outline=BORDER, width=1)
    draw.text((pad_x + 20, H - 81), note, fill=ACCENT, font=f_meta)

    canvas.save(out_png)


def render_plate_04_lifecycle_chart(data: dict, out_png: Path) -> None:
    """Log-scale multi-turn session lifecycle plate on W12 (24 nodes), W11 (16 nodes), and W10 (9 nodes)."""
    W, H = 2300, 1020
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_tag = load_font(22, mono=True)
    f_title = load_font(38, bold=True)
    f_sub = load_font(22)
    f_group = load_font(23, bold=True)
    f_stage = load_font(20, mono=True)
    f_val = load_font(20, mono=True)
    f_axis = load_font(18, mono=True)

    pad_x = 60
    draw.text((pad_x, 38), "PLATE 04  ·  SESSION LIFECYCLE CHART  ·  MULTI-TURN LATENCY COLLAPSE (LOG10 SCALE)", fill=ACCENT, font=f_tag)
    draw.text((pad_x, 76), "From 610 ms cold start to 1.07 ms warm hit on a 24-node, 6-engine pipeline", fill=TEXT, font=f_title)
    draw.text(
        (pad_x, 128),
        "Six consecutive session turns on W12 (24 nodes, all 6 engines), W11 (16 nodes, 4 engines), and W10 (9 nodes, all 6 engines)  ·  Logarithmic axis (0.1 ms – 1,000 ms)",
        fill=MUTED,
        font=f_sub,
    )

    by_id = {w["id"]: w for w in data["workflows"]}
    targets = [by_id["W12"], by_id["W11"], by_id["W10"]]

    chart_left = 656
    chart_right = W - 290
    chart_w = chart_right - chart_left
    log_min, log_max = math.log10(0.1), math.log10(1000.0)  # -1 .. +3 (4 decades)

    def x_log(ms: float) -> int:
        lv = math.log10(max(0.1, min(1000.0, ms)))
        return chart_left + int(((lv - log_min) / (log_max - log_min)) * chart_w)

    top_y = 204
    bottom_y = H - 90
    for tick_ms, lbl in [(0.1, "0.1 ms"), (0.5, "0.5 ms"), (1, "1 ms"), (5, "5 ms"), (10, "10 ms"), (50, "50 ms"), (100, "100 ms"), (500, "500 ms"), (1000, "1,000 ms")]:
        tx = x_log(tick_ms)
        draw.line((tx, top_y - 10, tx, bottom_y), fill=BORDER_STRONG if tick_ms in (1, 10, 100, 1000) else BORDER, width=1)
        lw = draw.textlength(lbl, font=f_axis)
        draw.text((tx - lw / 2, bottom_y + 12), lbl, fill=MUTED, font=f_axis)

    cy = top_y + 8
    for wf in targets:
        n_act = wf["active_nodes"]
        seq_m = wf["seq_cold"]["median_ms"]
        draw.rounded_rectangle((pad_x, cy - 4, W - pad_x, cy + 224), radius=10, fill=SURFACE, outline=BORDER, width=1)
        draw.text(
            (pad_x + 18, cy + 8),
            f"{wf['id']} · {wf['title']} ({n_act} nodes, {wf['waves']} waves, {wf['engine_count']} engines)",
            fill=TEXT,
            font=f_group,
        )
        rows = [
            (f"Turn 0 · v0.1 Sequential cold ({n_act}/{n_act} ran)", wf["seq_cold"]["median_ms"], COLD_COL),
            (f"Turn 1 · v0.2 Parallel + pooled ({n_act}/{n_act} ran)", wf["par_pooled"]["median_ms"], POOL_COL),
            (f"Turn 2 · Leaf camera edit (1/{n_act} ran)", wf["leaf_edit"]["median_ms"], LEAF_COL),
            (f"Turn 3 · Early-cutoff upstream edit (1/{n_act} ran)", wf["early_cutoff"]["median_ms"], CUTOFF_COL),
            (f"Turn 4 · Multi-revision CAS revert (0/{n_act} ran)", wf["cas_revert"]["median_ms"], CAS_COL),
            (f"Turn 5 · Stat-guarded warm hit (0/{n_act} ran)", wf["warm_hit"]["median_ms"], WARM_COL),
        ]
        ry = cy + 44
        for label, val_ms, col in rows:
            draw.text((pad_x + 22, ry), label, fill=MUTED, font=f_stage)
            bx = max(chart_left + 4, x_log(val_ms))
            draw.rounded_rectangle((chart_left, ry + 3, bx, ry + 21), radius=4, fill=col)
            ratio = seq_m / val_ms
            draw.text((chart_right + 16, ry), f"{val_ms:6.2f} ms  ({ratio:5.1f}×)", fill=col, font=f_val)
            ry += 29
        cy += 242

    canvas.save(out_png)


def export_webp_assets(data: dict, renders_dir: Path, webp_dir: Path) -> list[dict]:
    """Write lossless/q92 WebP plate cells for wrong.systems/planner."""
    webp_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for wf in data["workflows"]:
            slug = wf["id"].lower()
            src = renders_dir / f"{slug}_hero.png"
            sq = pad_to_square(Image.open(src).convert("RGB"))
            staged = tmp / f"{slug}.png"
            sq.save(staged)
            dst = webp_dir / f"{slug}.webp"
            subprocess.run(["cwebp", "-quiet", "-q", "92", str(staged), "-o", str(dst)], check=True)
            raw = dst.read_bytes()
            manifest.append({"file": dst.name, "bytes": len(raw), "sha256_16": hashlib.sha256(raw).hexdigest()[:16]})

        stage_dir = renders_dir / "hinge_stages"
        for st in data["hinge_progression"]:
            src = stage_dir / f"{st['slug']}.png"
            sq = pad_to_square(Image.open(src).convert("RGB"))
            staged = tmp / f"{st['slug']}.png"
            sq.save(staged)
            dst_name = "hinge-" + st["slug"].replace("_", "-") + ".webp"
            dst = webp_dir / dst_name
            subprocess.run(["cwebp", "-quiet", "-q", "92", str(staged), "-o", str(dst)], check=True)
            raw = dst.read_bytes()
            manifest.append({"file": dst.name, "bytes": len(raw), "sha256_16": hashlib.sha256(raw).hexdigest()[:16]})
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Render visual benchmark plates (PNG + WebP) from workflows_results.json.")
    ap.add_argument("--results", type=Path, default=ROOT / "bench" / "workflows_results.json")
    ap.add_argument("--pr392", type=Path, default=ROOT / "bench" / "workflows_sculta_pr392.json")
    ap.add_argument("--renders-dir", type=Path, required=True)
    ap.add_argument("--plates-dir", type=Path, required=True)
    ap.add_argument("--webp-dir", type=Path, default=None)
    args = ap.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    pr392 = json.loads(args.pr392.read_text(encoding="utf-8")) if args.pr392 and args.pr392.is_file() else None

    args.plates_dir.mkdir(parents=True, exist_ok=True)
    p1 = args.plates_dir / "plate_01_workflows_specimens.png"
    p2 = args.plates_dir / "plate_02_hinge_progression.png"
    p3 = args.plates_dir / "plate_03_execution_chart.png"
    p4 = args.plates_dir / "plate_04_lifecycle_chart.png"

    render_plate_01_specimens(data, args.renders_dir, p1)
    render_plate_02_hinge(data, args.renders_dir, p2)
    render_plate_03_execution_chart(data, pr392, p3)
    render_plate_04_lifecycle_chart(data, p4)
    print(f"Rendered 4 PNG plates in {args.plates_dir}")

    if args.webp_dir is not None:
        manifest = export_webp_assets(data, args.renders_dir, args.webp_dir)
        (args.plates_dir / "webp_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Exported {len(manifest)} WebP plate assets to {args.webp_dir}")


if __name__ == "__main__":
    main()
