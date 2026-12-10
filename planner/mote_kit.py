"""Turnkey `mote` (github.com/slavingia/mote) integration kit for Wrong.Systems & Goal Planner.

Scaffolds ready-to-run `MOTE_HOME` directories across five concrete architectures:
  - `planner-only`:       1 pooled `wrong-planner` stdio server (all 6 engines + CAS + parallel DAGs)
  - `per-engine-direct`:  6 native engine MCP servers wired directly into `mcp.json`
  - `hybrid`:             `wrong-planner` + direct `sculta` + remote `https://wrong.systems/mcp`
  - `mote-serve`:         `planner-only` + multi-session `achieve(session=...)` & `mote state display` rules
  - `locked-down`:        `planner-only` with `tools: ["mcp", "read"]` (no `bash` / `edit` shell access)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from .cards import ENGINE_CARDS, PLANNER_WIRING_CARD
from .engines import ENGINES, EngineRegistry

ROOT = Path(__file__).resolve().parents[1]
GATEWAY_PY = ROOT / "gateway.py"
PLUGIN_SKILL = ROOT / "plugin" / "skills" / "planner" / "SKILL.md"
PLUGIN_RULES = ROOT / "plugin" / "hooks" / "rules.yaml"

VARIANTS: tuple[str, ...] = (
    "planner-only",
    "per-engine-direct",
    "hybrid",
    "mote-serve",
    "locked-down",
)

REMOTE_MCP_URL = "https://wrong.systems/mcp"

DEFAULT_SOUL = """You are a concise, technically rigorous 2D/3D engineering agent for Wrong.Systems.
Prefer verified outputs over prose. Report produced file paths, revisions, and any failed checks directly.
When a render (.png) is produced, inspect it with `read` before declaring visual work complete when appropriate.
"""


def _pass_through_engine_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if os.environ.get("STACK_REPOS"):
        env["STACK_REPOS"] = os.environ["STACK_REPOS"]
    for eng in ENGINES:
        key = f"{eng.upper()}_MCP_BIN"
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def build_mcp_config(
    variant: str = "planner-only",
    *,
    output_dir: Path | str = "/tmp/goal-planner",
    python_exe: str | None = None,
    gateway_path: Path | str | None = None,
    max_workers: int | None = None,
    pool_size: int | None = None,
    include_remote: bool = False,
    registry: EngineRegistry | None = None,
) -> dict[str, Any]:
    """Build a `mote`-compatible `mcp.json` dict for the requested integration variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} (expected one of {', '.join(VARIANTS)})")

    py = python_exe or sys.executable
    gw = str(Path(gateway_path or GATEWAY_PY).resolve())
    out = str(output_dir)
    env = _pass_through_engine_env()

    planner_args = [gw, "--output", out]
    if max_workers is not None:
        planner_args.extend(["--max-workers", str(max_workers)])
    if pool_size is not None:
        planner_args.extend(["--pool-size", str(pool_size)])

    planner_entry: dict[str, Any] = {"command": py, "args": planner_args}
    if env:
        planner_entry["env"] = dict(env)

    servers: dict[str, Any] = {}
    if variant in ("planner-only", "hybrid", "mote-serve", "locked-down"):
        servers["wrong-planner"] = planner_entry

    if variant in ("per-engine-direct", "hybrid"):
        reg = registry or EngineRegistry()
        target_engines = ENGINES if variant == "per-engine-direct" else ("sculta",)
        for eng in target_engines:
            try:
                cmd = reg.command_for(eng)
                entry: dict[str, Any] = {"command": cmd[0], "args": cmd[1:]}
            except ValueError:
                # Portable npx fallback when local Rust release binaries are not built yet.
                pkg_map = {
                    "clipen": ("clipen-2d", "clipen-mcp"),
                    "sculta": ("sculta-3d", "sculta-mcp"),
                    "hullyeah": ("hullyeah-3d", "hullyeah-3d-mcp"),
                    "bonedry": ("bonedry-3d", "bonedry-mcp"),
                    "jolteon": ("jolteon-3d", "jolteon-mcp"),
                    "rootcause": ("rootcause-3d", "rootcause-mcp"),
                }
                pkg, bin_name = pkg_map[eng]
                entry = {"command": "npx", "args": ["-y", "-p", pkg, bin_name]}
            servers[eng] = entry

    if variant == "hybrid" or include_remote:
        servers["wrong-systems"] = {"type": "http", "url": REMOTE_MCP_URL}

    return {"mcpServers": servers}


def render_body_routing(variant: str = "planner-only") -> str:
    """Compact (~350-450 token) static routing block for `BODY.md` (stays 100% prompt-cached)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")

    if variant == "per-engine-direct":
        return (
            "# Wrong.Systems Direct Engines\n"
            "- Six native MCP servers are configured: `clipen`, `sculta`, `hullyeah`, `bonedry`, `jolteon`, `rootcause`.\n"
            "- Before authoring Pipe DSL for an engine, run `mote recall <engine>` to fetch its syntax & gotchas.\n"
            "- Each server exposes `eval`, `inspect`, `tx`, `export`. Export intermediate `.glb`/`.sculta` files to `/tmp` and pass absolute paths downstream.\n"
            "- Never hand-write raw `<svg>` or shell Python `trimesh`/`bpy`/`PIL` when an engine covers the task.\n"
        )

    lines = [
        "# Wrong.Systems Goal Planner (`wrong-planner:achieve`)",
        "",
        "## Routing",
        "- Use `mcp(server=\"wrong-planner\", tool=\"achieve\", args=...)` for any 2D/3D CAD, mesh, rigging, terrain, or render workflow.",
        "- Never hand-write `<svg>` or shell Python `trimesh`/`bpy`/`PIL` when the engines cover it.",
        "- Cold start: call `achieve({\"catalog\":\"cards\"})` or `mote recall <engine>` before writing complex Pipe DSL.",
        "",
        "## Wiring & Verbs",
        "- Declare dependencies inline via `\"${goal}\"` or `\"${goal:slot}\"` (never add `depends`; never call `export()` inside `code`).",
        "- Clipen->Sculta: pass `\"code\":\"${profile:sculta}\"` directly (never `load()`).",
        "- Sculta: `load()`, `load_scene()` (strips `UCX_*`), `load_solid()`. Hullyeah/BoneDry: `load()`.",
        "- Jolteon: `import()` (`| hero(false)` for terrain), `camera(fov=36) | frame(fill=0.62,az=32,el=25)`, `png_size:[W,H]` == `render(...,res=(W,H))`.",
        "",
        "## Rigid Mechanisms & Incremental Edits",
        "- Articulated mechanisms (UVs + ORM + `UCX_*` hulls + animation + previews): use top-level `geometry` + `motion` + `goals:[\"animated\",\"preview\"]` (omit `products`).",
        "- Follow-up edits: send ONLY changed/added `products`, plus `revision:<last>` and `receipt:\"changed\"` for 0 ms SHA-256 CAS.",
    ]
    if variant == "mote-serve":
        lines.extend([
            "",
            "## Multi-User (`mote serve`)",
            "- ALWAYS pass `\"session\": \"<user_id>\"` on `achieve` calls using the harness user id to isolate `revision` and outputs.",
            "- After a Jolteon `.png` render, call `mote state display '{\"image\":\"<path>\",\"width\":<W>,\"height\":<H>}'`.",
        ])
    elif variant == "locked-down":
        lines.extend([
            "",
            "## Hosted Sandbox",
            "- Only `mcp` and `read` tools are enabled. Use `achieve({\"catalog\":\"cards\"})` for syntax and `read` to inspect `.png` renders.",
        ])
    elif variant == "hybrid":
        lines.extend([
            "",
            "## Hybrid Routing",
            "- Use `wrong-planner` for multi-engine DAGs/CAS; use direct `sculta` for interactive single-engine probes, or `wrong-systems` for live docs.",
        ])
    return "\n".join(lines) + "\n"


def seed_skills(home_dir: Path, *, extra_skills_root: Path | None = None) -> list[Path]:
    """Populate `skills/wrong-systems/` with thick Markdown skills searchable via `mote recall`."""
    skills_base = Path(home_dir) / "skills" / "wrong-systems"
    skills_base.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Master planner skill (combines plugin SKILL.md + wiring cards + rules.yaml templates)
    sections: list[str] = []
    if PLUGIN_SKILL.is_file():
        sections.append(PLUGIN_SKILL.read_text(encoding="utf-8").strip())
    else:
        sections.append("# Wrong.Systems Goal Planner (`achieve`)\n")

    sections.append("## Wiring Reference Cards\n")
    for k, v in PLANNER_WIRING_CARD.items():
        sections.append(f"- **{k}**: {v}")

    if PLUGIN_RULES.is_file():
        rules_data = json.loads(PLUGIN_RULES.read_text(encoding="utf-8"))
        sections.append("\n## Canonical Multi-Engine Templates\n")
        for rule in rules_data.get("rules", ()):
            sections.append(f"### {rule['id']}\n\n{rule['reminder']}\n")

    master_path = skills_base / "SKILL.md"
    master_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    written.append(master_path)

    # 2. Per-engine skill files (cards + optional upstream SKILL.md append)
    for eng, card in ENGINE_CARDS.items():
        eng_dir = skills_base / eng
        eng_dir.mkdir(parents=True, exist_ok=True)
        body_parts = [
            f"# {eng} — {card['role']}\n",
            f"- **Import:** `{card['import']}`",
            f"- **Outputs:** {card['outputs']}",
            f"- **Critical gotcha:** {card['gotcha']}",
            f"\n## Pipe Skeleton\n\n```\n{card['skeleton']}\n```",
        ]
        if extra_skills_root is not None:
            upstream = Path(extra_skills_root) / eng / "SKILL.md"
            if upstream.is_file():
                body_parts.append("\n## Upstream Engine Guide\n\n" + upstream.read_text(encoding="utf-8").strip())
        eng_path = eng_dir / "SKILL.md"
        eng_path.write_text("\n".join(body_parts) + "\n", encoding="utf-8")
        written.append(eng_path)

    return written


def scaffold_mote_home(
    home_dir: Path | str,
    *,
    variant: str = "planner-only",
    owner: str = "Wrong.Systems Engineer (WrongNebula)",
    provider: str = "anthropic",
    model: str = "claude-sonnet-4-5",
    base_url: str = "",
    key_env: str = "",
    output_dir: Path | str | None = None,
    learn_after: int = 8,
    max_workers: int | None = None,
    pool_size: int | None = None,
    extra_skills_root: Path | None = None,
    seed_skill_files: bool = True,
) -> dict[str, Any]:
    """Create a complete, runnable `MOTE_HOME` for the chosen integration variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} (expected one of {', '.join(VARIANTS)})")

    home = Path(home_dir).expanduser().resolve()
    for sub in ("skills", "users", "calendar", "connectors", "sessions"):
        (home / sub).mkdir(parents=True, exist_ok=True)

    out_dir = Path(output_dir).resolve() if output_dir else (home / "planner-outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    tools = ["mcp", "read"] if variant == "locked-down" else ["bash", "read", "edit", "mcp"]
    cfg: dict[str, Any] = {
        "owner": owner,
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "key": key_env,
        "learn_after": 0 if variant == "locked-down" else learn_after,
        "body_in_prompt": 4000,
        "output_cap": 8000,
        "tools": tools,
        "parallel": True,
    }
    (home / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    mcp_cfg = build_mcp_config(
        variant,
        output_dir=out_dir,
        max_workers=max_workers,
        pool_size=pool_size,
    )
    (home / "mcp.json").write_text(json.dumps(mcp_cfg, indent=2) + "\n", encoding="utf-8")
    (home / "SOUL.md").write_text(DEFAULT_SOUL, encoding="utf-8")
    (home / "BODY.md").write_text(render_body_routing(variant), encoding="utf-8")

    seeded: list[Path] = []
    if seed_skill_files:
        seeded = seed_skills(home, extra_skills_root=extra_skills_root)

    return {
        "home": str(home),
        "variant": variant,
        "servers": list(mcp_cfg["mcpServers"]),
        "tools": tools,
        "skills_seeded": len(seeded),
        "output_dir": str(out_dir),
    }


def measure_prompt_budget(home_dir: Path | str) -> dict[str, Any]:
    """Estimate fixed per-request prompt characters and tokens (~3.8 chars/token) for a `MOTE_HOME`."""
    home = Path(home_dir).resolve()
    soul = (home / "SOUL.md").read_text(encoding="utf-8") if (home / "SOUL.md").is_file() else ""
    cfg = json.loads((home / "config.json").read_text(encoding="utf-8")) if (home / "config.json").is_file() else {}
    body_cap = int(cfg.get("body_in_prompt", 4000))
    body_full = (home / "BODY.md").read_text(encoding="utf-8") if (home / "BODY.md").is_file() else ""
    body_prompt = body_full[:body_cap]
    mcp_cfg = json.loads((home / "mcp.json").read_text(encoding="utf-8")) if (home / "mcp.json").is_file() else {}
    servers = list((mcp_cfg.get("mcpServers") or {}).keys())
    skill_files = sorted((home / "skills").rglob("SKILL.md")) if (home / "skills").is_dir() else []
    skills_bytes = sum(p.stat().st_size for p in skill_files)
    # mote PROMPT.md + 4 tool schemas is ~3,800 chars baseline (or ~2,950 without bash/edit)
    tools = cfg.get("tools", ["bash", "read", "edit", "mcp"])
    tool_overhead = 420 * len(tools) + 2950
    connector_line = f"Servers: {', '.join(servers)}" if servers else ""
    fixed_chars = len(soul) + len(body_prompt) + len(connector_line) + tool_overhead
    return {
        "servers": servers,
        "server_count": len(servers),
        "tools": tools,
        "soul_chars": len(soul),
        "body_prompt_chars": len(body_prompt),
        "fixed_prompt_chars": fixed_chars,
        "est_fixed_tokens": round(fixed_chars / 3.8),
        "skill_count": len(skill_files),
        "skills_on_disk_chars": skills_bytes,
        "skills_prompt_chars": 0,  # mote searches skills on demand; never lists them in the prompt
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scaffold a Wrong.Systems mote home directory.")
    parser.add_argument("--dir", type=Path, default=Path("~/.mote"), help="target MOTE_HOME directory")
    parser.add_argument("--variant", choices=VARIANTS, default="planner-only", help="integration variant")
    parser.add_argument("--owner", default="Wrong.Systems Engineer (WrongNebula)", help="mote config owner string")
    parser.add_argument("--provider", default="anthropic", choices=("anthropic", "openai", "vertex"))
    parser.add_argument("--model", default="claude-sonnet-4-5")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--key-env", default="")
    parser.add_argument("--output", type=Path, default=None, help="planner artifact output directory")
    parser.add_argument("--skills-source", type=Path, default=None, help="optional directory containing upstream <engine>/SKILL.md files")
    parser.add_argument("--no-skills", action="store_true", help="skip seeding skills/wrong-systems/")
    args = parser.parse_args(argv)

    summary = scaffold_mote_home(
        args.dir,
        variant=args.variant,
        owner=args.owner,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        key_env=args.key_env,
        output_dir=args.output,
        extra_skills_root=args.skills_source,
        seed_skill_files=not args.no_skills,
    )
    budget = measure_prompt_budget(summary["home"])
    print(json.dumps({**summary, "budget": budget}, indent=2))


if __name__ == "__main__":
    main()
