"""Operations session controller and stdio JSON-RPC 2.0 MCP server."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

from .cache import ArtifactCache, PlanCache
from .cards import cards_catalog
from .client import Client, EngineObserveFn, WorkerPool
from .dag import EXAMPLE, GRAPH_FIELDS, USAGE, ProductPlan, normalize_pipe_quotes
from .engines import ENGINES, SCHEMA_ENGINES, canonical_engine
from .recipes import DEPENDENCIES, SOURCE_FIELDS, TOOLS, Request, Stack, VerifiedStack, schema

# Allow `catalog` to accept either a single engine name or a batched list of engines.
_PLANNER_PROPS: dict[str, Any] = {
    **GRAPH_FIELDS,
    **SOURCE_FIELDS,
    "catalog": {
        "oneOf": [
            {"enum": ["planner", "cards", "all", *SCHEMA_ENGINES]},
            {"type": "array", "minItems": 1, "items": {"enum": list(SCHEMA_ENGINES)}},
        ],
        "description": "Inspect planner examples ('planner'), compact 6-engine Pipe cards ('cards'), one engine's native tool schemas, or a batched array of engines.",
    },
    "goals": {"type": "array", "minItems": 1, "items": {"type": "string"}},
    "azimuth": {"type": "number"},
    "frames": {"type": "array", "items": {"type": "integer", "minimum": 0}},
}

PLANNER = schema(
    "achieve",
    "Plan named outputs across Clipen, Sculta, Hullyeah, BoneDry, Jolteon, and Rootcause. "
    + USAGE
    + ' Load upstream files with "${solid}" in native code. For size-specific renders set png_size:[w,h] and Jolteon render(res=(w,h)). '
    'Use {"catalog":"jolteon"} (or {"catalog":["sculta","jolteon"]}) for tool schemas. Optional assembly recipe goals: '
    "cad, visual, animated, preview, world, scene_preview.",
    _PLANNER_PROPS,
)
PLANNER["inputSchema"]["oneOf"] = [{"required": ["goals"]}, {"required": ["catalog"]}]

PROGRAM = schema(
    "execute",
    "Execute a bounded program over persistent native operations. Send geometry and motion "
    "as source strings on first use. Use cad(), visual(), animated(), preview(azimuth,frame) in dependency "
    "order. For optional scenery call world() then scene_preview(azimuth,frame). Supports for loops over literal lists, variables, and if available('animated'). "
    "Artifacts and verified paths return automatically. Repeat calls reuse valid outputs.",
    {**SOURCE_FIELDS, "program": {"type": "string"}},
)
PROGRAM["inputSchema"]["required"] = ["program"]


class Operations(Stack):
    """Stateful cross-engine planner session supporting parallel DAGs and persistent worker pools."""

    def __init__(
        self,
        directory: Path,
        observe: EngineObserveFn | None = None,
        *,
        max_workers: int | None = None,
        max_idle_per_engine: int | None = None,
    ) -> None:
        super().__init__(directory, observe)
        workers = max_workers if max_workers is not None else min(8, max(2, os.cpu_count() or 4))
        idle_cap = workers if max_idle_per_engine is None else max_idle_per_engine
        self.executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        self.pool: WorkerPool | None = (
            WorkerPool(self.directory, self.registry, observe=observe, max_idle_per_engine=idle_cap)
            if idle_cap > 0
            else None
        )
        self.plan_cache = PlanCache()
        self.product_state: tuple[dict[str, Any], dict[str, Any], ArtifactCache] = ({}, {}, ArtifactCache())
        self._last_goal_outputs: dict[str, Any] = {}

    def product_client(self, engine: str, directory: Path) -> Client:
        listener = (
            None
            if self.observe is None
            else (lambda m, p, r: self.observe(engine, m, p, r))  # type: ignore[misc]
        )
        return Client(self.registry.command_for(engine), directory, listener)

    def _catalog_for(self, target: Any) -> dict[str, Any]:
        if target == "cards":
            return cards_catalog()
        if target == "planner":
            return {
                "example": EXAMPLE,
                "handoff": {
                    "engine": "hullyeah",
                    "code": 'asset = load("${solid}") | weld(preserve_parts=true) | fix_normals()',
                    "output": "clean.glb",
                },
                "usage": (
                    "Add the handoff under products.clean and request goals=[clean]. "
                    "No engine order is required. Products persist across requests."
                ),
                "engines": ENGINES,
            }
        if target == "all":
            target = list(ENGINES)
        if isinstance(target, list):
            if not target or any(not isinstance(e, str) or e not in SCHEMA_ENGINES for e in target):
                raise ValueError(f"catalog array must name engines from {ENGINES}")
            unique = list(dict.fromkeys(target))
            if self.executor is not None and len(unique) > 1:
                futs = {e: self.executor.submit(self._single_engine_tools, e) for e in unique}
                return {"catalogs": {e: f.result() for e, f in futs.items()}}
            return {"catalogs": {e: self._single_engine_tools(e) for e in unique}}
        if not isinstance(target, str) or target not in SCHEMA_ENGINES:
            raise ValueError('Use {"catalog":"planner"} for planner examples or {"catalog":"sculta"} for native tools.')
        return self._single_engine_tools(target)

    def _single_engine_tools(self, engine: str) -> Any:
        if self.pool is not None:
            with self.pool.checkout(engine) as client:
                return client.request("tools/list", {})
        return self.client(engine).request("tools/list", {})

    def execute_request(self, method: str, arguments: dict[str, Any]) -> dict[str, Any]:
        options = dict(arguments)
        if method == "achieve" and "catalog" in options:
            target = options.pop("catalog")
            if "goals" not in options:
                if options:
                    raise ValueError('Use {"catalog":"planner"} for planner examples or {"catalog":"sculta"} for native tools.')
                return self._catalog_for(target)

        if "revision" in options:
            expected = options.pop("revision")
            if type(expected) is not int or expected != self.revision:
                raise ValueError(f"current revision is {self.revision}")

        sources = self.config.copy()
        files = self.files.copy()
        for field, invalidate in (
            ("geometry", ("cad", "visual", "animated", "motion")),
            ("motion", ("animated", "motion")),
            ("world_source", ("world",)),
            ("preferred_condition", ("visual", "animated", "motion")),
        ):
            if field not in options:
                continue
            text = options.pop(field)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"expected nonempty {field} source")
            if field in ("geometry", "motion", "world_source"):
                text = normalize_pipe_quotes(text)
            if sources.get(field) != text:
                sources[field] = text
                for key in invalidate:
                    files.pop(key, None)
        if "world_offset" in options:
            offset = options.pop("world_offset")
            if (
                not isinstance(offset, list)
                or len(offset) != 3
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in offset)
            ):
                raise ValueError("world_offset must contain three finite coordinates")
            sources["world_offset"] = offset

        job = Request(self, sources, files)
        graph: ProductPlan | None = None
        try:
            if method == "achieve":
                if "goals" not in options:
                    raise ValueError(USAGE)
                goals = options.pop("goals")
                graph = ProductPlan(
                    job,
                    self.product_state,
                    options.pop("products", {}),
                    options.pop("inputs", {}),
                    DEPENDENCIES,
                    options.pop("refresh", False),
                )
                plan_only = options.pop("plan_only", False)
                receipt = options.pop("receipt", "all")
                if receipt not in ("all", "changed"):
                    raise ValueError("receipt must be all or changed")
                if type(plan_only) is not bool or type(graph.refresh) is not bool:
                    raise ValueError("plan_only and refresh must be booleans")
                if options.keys() - {"azimuth", "frames"}:
                    raise ValueError("unknown planner option. " + USAGE)
                graph.resolve(goals)
                if plan_only:
                    return {"revision": self.revision, "plan": graph.describe()}
                outputs = graph.achieve(goals, options)
                if graph.used_recipe:
                    result = job.receipt()
                else:
                    result = {"directory": str(self.directory), "ran": []}
                result["ran"] = graph.ran
                full_outputs = dict(outputs)
                if any(g in graph.definitions or g in graph.inputs for g in goals):
                    if receipt == "changed":
                        ran_set = set(graph.ran)
                        outputs = {
                            g: entry
                            for g, entry in outputs.items()
                            if g in ran_set or g in graph.inputs or self._last_goal_outputs.get(g) != entry
                        }
                    result["products"] = outputs
            elif method == "execute":
                job.program(**options)
                result = job.receipt()
            else:
                raise ValueError(f"unknown action {method}")
        except Exception:
            job.cleanup_folder()
            self.loaded = None
            raise

        if graph is not None:
            self.product_state = (graph.definitions, graph.inputs, graph.cache)
            self._last_goal_outputs.update(full_outputs)
        self.config, self.files, self.clip = sources, files, job.clip
        self.revision += 1
        return {**result, "revision": self.revision}

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        super().close()


def serve_tools(tools: list[dict[str, Any]], actions: dict[str, Callable[..., Any]]) -> None:
    for line in sys.stdin:
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": None}
        try:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            body["id"] = msg["id"]
            method = msg["method"]
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "goal-planner", "version": "0.2.1"},
                }
            elif method == "tools/list":
                result = {"tools": tools}
            elif method == "ping":
                result = {}
            elif method == "tools/call":
                params = msg["params"]
                try:
                    action = actions[params["name"]]
                    value = action(**params.get("arguments", {}))
                    result = {
                        "content": [{"type": "text", "text": json.dumps(value, separators=(",", ":"))}]
                    }
                except (KeyError, ValueError, TypeError, OSError) as e:
                    result = {
                        "content": [{"type": "text", "text": f"ERROR (revision unchanged — fix and re-call achieve): {e}"}],
                        "isError": True,
                    }
            else:
                raise LookupError(method)
            body["result"] = result
        except (LookupError, ValueError, TypeError) as e:
            body["error"] = {"code": -32601 if isinstance(e, LookupError) else -32600, "message": str(e)}
        print(json.dumps(body, separators=(",", ":")), flush=True)


def serve(mode: str, stack: Stack) -> None:
    if mode == "receipt":
        serve_tools(TOOLS, {"run": stack.run, "inspect": stack.inspect})
        return
    assert isinstance(stack, Operations)
    tool = PLANNER if mode == "planner" else PROGRAM
    name = tool["name"]
    serve_tools([tool], {name: lambda **args: stack.execute_request(name, args)})


def main(prefix: str = "goal-planner-", argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-engine Goal Planner MCP gateway.")
    parser.add_argument(
        "mode",
        nargs="?",
        default="planner",
        choices=("planner", "sdk", "receipt"),
        help="planner (default `achieve` tool), bounded scripting (`execute`), or `run`/`inspect` receipt interface",
    )
    parser.add_argument("--output", type=Path, default=Path.cwd(), help="parent directory for isolated session outputs")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="maximum concurrent DAG tasks (default: min(8, cpu_count); 1 for sequential)",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=None,
        help="maximum retained persistent MCP workers per engine (default: match --max-workers; 0 disables pooling)",
    )
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=args.output.resolve()))
    if args.mode == "receipt":
        stack: Stack = VerifiedStack(directory)
    else:
        stack = Operations(
            directory,
            max_workers=args.max_workers,
            max_idle_per_engine=args.pool_size,
        )
    try:
        serve(args.mode, stack)
    finally:
        stack.close()
