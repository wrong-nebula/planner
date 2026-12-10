"""Six-engine registry, memoized binary discovery, native call lowering, and path rewriting."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any

HERE = Path(__file__).resolve().parent

# Canonical public engines across the WrongNebula stack.
ENGINES: tuple[str, ...] = ("clipen", "sculta", "hullyeah", "bonedry", "jolteon", "rootcause")
ENGINE_ALIASES: dict[str, str] = {"forma": "sculta"}
SCHEMA_ENGINES: tuple[str, ...] = (*ENGINES, *ENGINE_ALIASES)

CLIPEN_EXPORT_FORMATS: dict[str, str] = {
    ".svg": "svg",
    ".ai": "ai",
    ".ai8": "ai8",
    ".pdf": "pdf",
    ".dxf": "dxf",
    ".forma": "forma",
    ".sculta": "forma",
    ".png": "png",
    ".json": "manifest",
}


def canonical_engine(engine: str) -> str:
    """Normalize compatibility aliases (such as 'forma' -> 'sculta')."""
    return ENGINE_ALIASES.get(engine, engine)


def clipen_format_for(filename: str) -> str:
    """Map an output filename suffix to Clipen's explicit MCP export format."""
    ext = Path(filename).suffix.lower()
    fmt = CLIPEN_EXPORT_FORMATS.get(ext)
    if fmt is None:
        supported = ", ".join(sorted(CLIPEN_EXPORT_FORMATS))
        raise ValueError(f"unsupported Clipen output extension {ext!r} in {filename!r} (expected {supported})")
    return fmt


@dataclass(frozen=True)
class EngineBinary:
    engine: str
    command: tuple[str, ...]
    fingerprint: tuple[int, int]  # (st_mtime_ns, st_size) of target executable/script


def _stat_fingerprint(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def _discover_binary(engine: str) -> EngineBinary:
    canon = canonical_engine(engine)
    if canon not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}")

    env_override = os.environ.get(f"{canon.upper()}_MCP_BIN")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            cmd = (str(p), "mcp") if canon in ("bonedry", "rootcause", "clipen") and not p.name.endswith("-mcp") else (str(p),)
            return EngineBinary(canon, cmd, _stat_fingerprint(p))

    explicit_repos = "STACK_REPOS" in os.environ
    repos = Path(os.environ["STACK_REPOS"]) if explicit_repos else HERE.parents[1]

    # Candidate native binaries in sibling checkouts: (relative_path, extra_args)
    local_candidates: list[tuple[Path, tuple[str, ...]]] = []
    if canon == "sculta":
        local_candidates.extend([
            (repos / "sculta" / "target" / "release" / "sculta-mcp", ()),
            (repos / "forma" / "target" / "release" / "sculta-mcp", ()),
            (repos / "forma" / "target" / "release" / "forma-mcp", ()),
            (repos / "angelo" / "bin" / "sculta-mcp", ()),
        ])
    elif canon == "clipen":
        local_candidates.extend([
            (repos / "clipen" / "target" / "release" / "clipen-mcp", ()),
            (repos / "clipen" / "target" / "release" / "clipen", ("mcp",)),
        ])
    elif canon == "hullyeah":
        local_candidates.append((repos / "hullyeah" / "target" / "release" / "hullyeah-mcp", ()))
    elif canon == "bonedry":
        local_candidates.append((repos / "bonedry" / "target" / "release" / "bonedry", ("mcp",)))
    elif canon == "jolteon":
        local_candidates.extend([
            (repos / "jolteon" / "target" / "release" / "jolteon-mcp", ()),
            (repos / "angelo" / "bin" / "jolteon-mcp", ()),
        ])
    elif canon == "rootcause":
        local_candidates.append((repos / "rootcause" / "target" / "release" / "rootcause", ("mcp",)))

    for candidate, extra in local_candidates:
        if candidate.is_file():
            return EngineBinary(canon, (str(candidate), *extra), _stat_fingerprint(candidate))

    # Check PATH next
    path_probes: list[tuple[str, tuple[str, ...]]] = []
    if canon == "sculta":
        path_probes.extend([("sculta-mcp", ()), ("forma-mcp", ())])
    elif canon == "clipen":
        path_probes.extend([("clipen-mcp", ()), ("clipen", ("mcp",))])
    elif canon == "hullyeah":
        path_probes.extend([("hullyeah-mcp", ()), ("hullyeah-3d-mcp", ())])
    elif canon in ("bonedry", "rootcause"):
        path_probes.extend([(f"{canon}-mcp", ()), (canon, ("mcp",))])
    else:
        path_probes.append((f"{canon}-mcp", ()))

    for binary_name, extra in path_probes:
        found = shutil.which(binary_name)
        if found:
            resolved = Path(found).resolve()
            return EngineBinary(canon, (found, *extra), _stat_fingerprint(resolved))

    # Optional Node/WASM wrapper fallback in sibling repos when STACK_REPOS isn't restricted
    node = shutil.which("node")
    if node:
        mjs_candidates: list[Path] = []
        if canon == "sculta":
            mjs_candidates.extend([
                repos / "sculta" / "bin" / "sculta-mcp.mjs",
                repos / "forma" / "bin" / "sculta-mcp.mjs",
                repos / "forma" / "bin" / "forma-mcp.mjs",
            ])
        else:
            mjs_candidates.append(repos / canon / "bin" / f"{canon}-mcp.mjs")
        for mjs in mjs_candidates:
            if mjs.is_file():
                return EngineBinary(canon, (node, str(mjs)), _stat_fingerprint(mjs))

    expected_bin = canon if canon in ("bonedry", "rootcause", "clipen") else f"{canon}-mcp"
    raise ValueError(f"build {expected_bin} in {repos / canon} or put it on PATH")


class EngineRegistry:
    """Per-session memoized engine binary resolver."""

    def __init__(self) -> None:
        self._cache: dict[str, EngineBinary] = {}

    def resolve(self, engine: str) -> EngineBinary:
        canon = canonical_engine(engine)
        entry = self._cache.get(canon)
        if entry is not None:
            exe = Path(entry.command[-1] if entry.command[0].endswith("node") else entry.command[0])
            if exe.is_file():
                fp = _stat_fingerprint(exe)
                if fp == entry.fingerprint:
                    return entry
        entry = _discover_binary(canon)
        self._cache[canon] = entry
        return entry

    def command_for(self, engine: str) -> list[str]:
        return list(self.resolve(engine).command)


def command_for(engine: str) -> list[str]:
    """Stateless helper compatible with legacy stack.command_for callers."""
    return list(_discover_binary(engine).command)


def reset_arguments(engine: str) -> dict[str, str]:
    """Return the dialect-appropriate `tx` reset payload for `engine`."""
    if canonical_engine(engine) == "rootcause":
        return {"op": "reset"}
    return {"action": "reset"}


def native_calls(spec: dict[str, Any], output_paths: list[str], script_text: str | None = None) -> list[dict[str, Any]]:
    """Lower a producer spec (`code` / `script` / `calls`) into native MCP tool calls."""
    if "calls" in spec:
        return spec["calls"]

    canon = canonical_engine(spec["engine"])
    code_parts = [part for part in (script_text, spec.get("code")) if part]
    combined_code = "\n".join(code_parts)

    if canon == "rootcause":
        args: dict[str, Any] = {"script": combined_code}
        if output_paths:
            args.update(out=["glb"], out_dir=".")
        return [{"tool": "eval", "args": args}]

    if canon == "clipen":
        calls: list[dict[str, Any]] = [{"tool": "eval", "args": {"code": combined_code, "strict": True}}]
        png_size = spec.get("png_size")
        for path in output_paths:
            fmt = clipen_format_for(path)
            export_args: dict[str, Any] = {"format": fmt, "path": path}
            if fmt == "png" and png_size:
                export_args["width"], export_args["height"] = png_size
            calls.append({"tool": "export", "args": export_args})
        return calls

    args = {"code": combined_code}
    calls = [{"tool": "eval", "args": args}]
    if output_paths and canon == "sculta":
        args.update(scene=True, strict=True, out=output_paths)
    elif output_paths and canon == "bonedry":
        args.update(strict=True, out=output_paths)
    else:
        calls.extend({"tool": "export", "args": {"path": path}} for path in output_paths)
    return calls


def _resolve_rel(path_str: str, directory: Path) -> str:
    p = Path(path_str)
    if p.is_absolute():
        return path_str
    return str(directory / p)


def rewrite_calls_for_pool(engine: str, calls: list[dict[str, Any]], directory: Path) -> list[dict[str, Any]]:
    """Rewrite relative file/directory arguments in MCP calls against `directory`.

    Pooled workers run with `cwd` pinned to the session root rather than each
    product's staging directory, so relative `out`, `path`, `paths`, `out_dir`,
    `load_path`, and `script_path` fields are anchored explicitly to `directory`.
    """
    canon = canonical_engine(engine)
    rewritten: list[dict[str, Any]] = []
    for call in calls:
        tool = call["tool"]
        args = dict(call.get("args", {}))
        if tool in ("eval", "export", "tx"):
            if "path" in args and isinstance(args["path"], str) and args["path"]:
                args["path"] = _resolve_rel(args["path"], directory)
            if "paths" in args and isinstance(args["paths"], list):
                args["paths"] = [
                    _resolve_rel(item, directory) if isinstance(item, str) and item else item
                    for item in args["paths"]
                ]
            # Rootcause `eval` uses `out` for format names (`["glb"]`), not file paths.
            if "out" in args and not (canon == "rootcause" and tool == "eval"):
                if isinstance(args["out"], str) and args["out"]:
                    args["out"] = _resolve_rel(args["out"], directory)
                elif isinstance(args["out"], list):
                    args["out"] = [
                        _resolve_rel(item, directory) if isinstance(item, str) and item else item
                        for item in args["out"]
                    ]
            if canon == "rootcause" and tool == "eval" and "out" in args and "out_dir" not in args:
                args["out_dir"] = str(directory)
            elif "out_dir" in args and isinstance(args["out_dir"], str) and args["out_dir"]:
                args["out_dir"] = _resolve_rel(args["out_dir"], directory)
            for key in ("load_path", "script_path"):
                if key in args and isinstance(args[key], str) and args[key]:
                    args[key] = _resolve_rel(args[key], directory)
        rewritten.append({"tool": tool, "args": args})
    return rewritten
