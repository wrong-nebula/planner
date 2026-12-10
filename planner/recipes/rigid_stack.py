"""Built-in rigid assembly recipe (`Stack`, `VerifiedStack`, `Request`, and bounded AST `program`)."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

from ..client import Client, EngineObserveFn
from ..engines import EngineRegistry, canonical_engine
from .rigid_glb import bind_clip, pose_code
from .verification import ConditioningError, validate_animated_asset, verify_asset, verify_preview

CONDITION = (
    "| weld(preserve_parts=true) | fix_normals() | uv_pack() "
    "| bake_maps(res=128) | decompose(per_part=true,max_hulls=6)"
)
LIGHTS = (
    'env("studio_3point",ev=0.45,rot=25)'
    ' + area_light("key",size=(2.8,1.8),ev=4,temp=5500) | aim(az=38,el=42,dist=5.5)'
    ' + area_light("rim",size=(1.4,2.4),ev=3.4,temp=7200) | aim(az=-138,el=28,dist=4.6)'
)
DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "cad": (),
    "visual": ("cad",),
    "animated": ("visual",),
    "preview": ("animated",),
    "world": (),
    "scene_preview": ("animated", "world"),
}
SOURCE_FIELDS: dict[str, Any] = {
    "geometry": {
        "type": "string",
        "description": "Built-in rigid assembly recipe only (for goals cad/visual/animated/preview): Sculta-Pipe source defining separate named parts.",
    },
    "motion": {
        "type": "string",
        "description": "Built-in rigid assembly recipe only (for goal animated/preview): BoneDry-Pipe source rigging preloaded `assembly`.",
    },
    "revision": {"type": "integer", "minimum": 0, "description": "Expected current session revision, if supplied."},
    "world_source": {
        "type": "string",
        "description": "Built-in rigid assembly recipe only (for recipe goal world/scene_preview): Rootcause-Pipe script assigning `world = ...`.",
    },
    "world_offset": {"type": "array", "items": {"type": "number"}, "description": "World asset offset in Jolteon Z-up metres."},
    "preferred_condition": {
        "type": "string",
        "description": "Built-in rigid assembly recipe only: Hullyeah pipe starting with |. Omit to bake ORM maps and attach per-part UCX_* hulls.",
    },
}


def schema(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "additionalProperties": False},
    }


TOOLS = [
    schema(
        "run",
        "Build or revise a rigid assembly. First supply Sculta geometry and BoneDry motion "
        "(input variable assembly). Later send only changed fields. Frame numbers start at zero.",
        {
            "geometry": {"type": "string"},
            "condition": {
                "type": "string",
                "pattern": r"^\s*\|",
                "description": "Optional Hullyeah pipe override. Omit for baked PBR maps and per-part hulls. Lighting and camera settings belong outside this field.",
            },
            "motion": {"type": "string"},
            "frames": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 0}},
            "azimuth": {"type": "number"},
            "revision": {"type": "integer", "description": "Expected current revision"},
        },
    ),
    schema(
        "inspect",
        "Show current paths, parts, frame times and renderer diagnostics on demand.",
        {"stage": {"enum": ["files", "motion", "render", "sculta", "forma", "hullyeah", "bonedry"]}},
    ),
]


class Stack:
    """Persistent engine session stack for the rigid assembly recipe and catalog lookups."""

    def __init__(self, directory: Path, observe: EngineObserveFn | None = None) -> None:
        self.directory = Path(directory)
        self.registry = EngineRegistry()
        self.clients: dict[str, Client] = {}
        self.observe = observe
        self.revision = 0
        self.config: dict[str, Any] = {}
        self.files: dict[str, Any] = {}
        self.logs: dict[str, Any] = {}
        self.clip: Any = None
        self.loaded: Any = None
        self.preview_cache: dict[tuple[str, str | None, tuple[float, ...], float, int], str] = {}
        self.verified_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def client(self, engine: str) -> Client:
        canon = canonical_engine(engine)
        if canon not in self.clients or not self.clients[canon].alive():
            if canon in self.clients:
                self.clients.pop(canon).close()
            listener = (
                None
                if self.observe is None
                else (lambda method, params, result: self.observe(engine, method, params, result))  # type: ignore[misc]
            )
            self.clients[canon] = Client(self.registry.command_for(canon), self.directory, listener)
        return self.clients[canon]

    def close(self) -> None:
        for client in self.clients.values():
            client.close()
        self.clients.clear()

    def run(self, revision: int | None = None, **changes: Any) -> dict[str, Any]:
        if revision is not None and revision != self.revision:
            raise ValueError(f"current revision is {self.revision}")
        config: dict[str, Any] = {"condition": CONDITION, "frames": [0], "azimuth": 32, **self.config, **changes}
        for key in ("geometry", "motion", "condition"):
            if not isinstance(config.get(key), str) or not config[key].strip():
                raise ValueError(f"supply {key} source")
        if not config["condition"].lstrip().startswith("|"):
            raise ValueError(
                "condition must start with | and contain Hullyeah pipe stages. "
                "Omit condition to use the default bake and per-part hulls."
            )
        frames = config["frames"]
        if not isinstance(frames, list) or not frames or any(type(f) is not int or f < 0 for f in frames):
            raise ValueError("frames must be a nonempty array of nonnegative integer indices")
        if type(config["azimuth"]) not in (int, float) or not math.isfinite(config["azimuth"]):
            raise ValueError("azimuth must be finite")
        if changes.keys() - {"geometry", "condition", "motion", "frames", "azimuth"}:
            raise ValueError("unknown run argument")
        if config == self.config:
            return self.receipt([])
        new = self.revision + 1
        folder = self.directory / f"r{new}"
        folder.mkdir()
        files = self.files.copy()
        logs = self.logs.copy()
        built: list[str] = []
        clip = self.clip
        try:
            if config["geometry"] != self.config.get("geometry"):
                cad = self.client("sculta")
                cad.call("tx", action="reset")
                files["cad"] = f"r{new}/cad.glb"
                logs["sculta"] = cad.call(
                    "eval", code=config["geometry"], strict=True, scene=True, out=[files["cad"]]
                )
                logs["forma"] = logs["sculta"]
                if not (self.directory / files["cad"]).is_file():
                    cad.call("export", scene=True, path=files["cad"])
                built.append("sculta")
            if built or config["condition"] != self.config.get("condition"):
                hull = self.client("hullyeah")
                hull.call("tx", action="reset")
                source = f'asset = load("{files["cad"]}") {config["condition"]}'
                logs["hullyeah"] = hull.call("eval", code=source, strict=True)
                files["visual"] = f"r{new}/visual.glb"
                hull.call("export", path=files["visual"])
                built.append("hullyeah")
            if built or config["motion"] != self.config.get("motion"):
                bones = self.client("bonedry")
                bones.call("tx", action="reset")
                source = f'assembly = load("{files["visual"]}")\n{config["motion"]}'
                files["motion"] = f"r{new}/motion.glb"
                logs["bonedry"] = bones.call("eval", code=source, strict=True, out=[files["motion"]])
                files["animated"] = f"r{new}/animated.glb"
                clip = bind_clip(*(self.directory / files[key] for key in ("visual", "motion", "animated")))
                validate_animated_asset(self.directory / files["cad"], self.directory / files["animated"])
                built.append("bonedry")
            tracks, children, times = clip
            if max(frames) >= len(times):
                raise ValueError(f"clip has frames 0..{len(times) - 1}")
            renderer = self.client("jolteon")
            if self.loaded != files["visual"]:
                self.loaded = None
                renderer.call("tx", action="reset")
                source = f'import("{files["animated"]}",as="stack-visual")\ncamera(fov=36) | frame(fill=0.62)\n{LIGHTS}'
                renderer.call("eval", code=source, strict=True)
                renderer.call("tx", action="checkpoint", tag="rest")
                self.loaded = files["visual"]
            files["previews"] = {}
            logs["render"] = {}
            for frame in dict.fromkeys(frames):
                renderer.call("tx", action="rollback", tag="rest")
                source = (
                    f'camera(fov=36) | frame(fill=0.62,az={config["azimuth"]},el=25)\n'
                    + pose_code(tracks, children, frame)
                    + '\nrender(engine="fast",res=(480,480),tone="agx")'
                )
                logs["render"][frame] = renderer.call("eval", code=source, strict=True)
                path = f"r{new}/f{frame}.png"
                renderer.call("export", path=path)
                files["previews"][frame] = path
            built.append("jolteon")
        except Exception:
            self.loaded = None
            shutil.rmtree(folder, ignore_errors=True)
            raise
        self.config, self.files, self.logs = config, files, logs
        self.revision, self.clip = new, clip
        return self.receipt(built)

    def receipt(self, built: list[str]) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "ran": built,
            "animated": self.files["animated"],
            "previews": self.files["previews"],
        }

    def inspect(self, stage: str = "files") -> Any:
        if not self.revision:
            raise ValueError("run a scene first")
        if stage == "files":
            return {"directory": str(self.directory), **self.files}
        if stage == "motion":
            _, children, times = self.clip
            return {"attachments": children, "frame_seconds": times}
        return self.logs[stage]


class VerifiedStack(Stack):
    def run(self, revision: int | None = None, **changes: Any) -> dict[str, Any]:
        previous = self.revision, self.config, self.files, self.logs, self.clip
        try:
            return super().run(revision=revision, **changes)
        except Exception:
            if self.revision != previous[0]:
                rejected = self.directory / f"r{self.revision}"
                self.revision, self.config, self.files, self.logs, self.clip = previous
                self.loaded = None
                shutil.rmtree(rejected, ignore_errors=True)
            raise

    def receipt(self, built: list[str]) -> dict[str, Any]:
        result = super().receipt(built)
        checks = verify_asset(self.directory, self.files)
        for frame, relative in self.files["previews"].items():
            verify_preview(self.directory / relative, self.logs["render"][frame])
        return {**result, "directory": str(self.directory), "verified": checks}


class Request:
    """Per-request execution context with lazy `work-*` directory allocation."""

    def __init__(self, stack: Stack, sources: dict[str, Any], files: dict[str, Any]) -> None:
        self.stack = stack
        self.folder: Path | None = None
        self.sources = sources
        self.files = files
        self.clip = stack.clip if "animated" in files else None
        self.previews: dict[tuple[float | int, int, bool], str] = {}
        self.repairs: list[dict[str, str]] = []
        self.built: list[str] = []
        self.checks: dict[str, Any] | None = None
        self.steps = 0

    def ensure_folder(self) -> Path:
        if self.folder is None:
            self.stack.directory.mkdir(parents=True, exist_ok=True)
            self.folder = Path(tempfile.mkdtemp(prefix="work-", dir=self.stack.directory))
        return self.folder

    def cleanup_folder(self) -> None:
        if self.folder is not None and self.folder.exists():
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None

    def path(self, name: str) -> str:
        return str((self.ensure_folder() / name).relative_to(self.stack.directory))

    def run(self, goal: str, *args: Any) -> None:
        self.steps += 1
        if self.steps > 128:
            raise ValueError("program exceeded 128 operations")
        if goal not in ("preview", "scene_preview") and args:
            raise ValueError(f"{goal} takes no arguments")
        if goal in self.files:
            return
        missing = [dep for dep in DEPENDENCIES[goal] if dep not in self.files]
        if missing:
            raise ValueError(f"{goal} requires {', '.join(missing)}")
        before_previews = len(self.previews)
        ran_step = getattr(self, "make_" + goal)(*args)
        if ran_step is not False and (goal not in ("preview", "scene_preview") or len(self.previews) > before_previews):
            self.built.append(goal)

    def source(self, field: str) -> str:
        if field not in self.sources:
            raise ValueError(f"supply {field} source for this goal")
        return self.sources[field]

    def _checkout_or_client(self, engine: str):
        from contextlib import contextmanager

        pool = getattr(self.stack, "pool", None)
        if pool is not None:
            return pool.checkout(engine)

        @contextmanager
        def _singleton():
            client = self.stack.client(engine)
            client.call("tx", **({"op": "reset"} if canonical_engine(engine) == "rootcause" else {"action": "reset"}))
            yield client

        return _singleton()

    def _abs(self, rel_path: str) -> str:
        return str((self.stack.directory / rel_path).resolve())

    def make_cad(self) -> None:
        geometry = self.source("geometry")
        path = self.path("cad.glb")
        abs_path = self._abs(path)
        with self._checkout_or_client("sculta") as engine:
            engine.call("eval", code=geometry, scene=True, strict=True, out=[abs_path])
            if not (self.stack.directory / path).is_file():
                engine.call("export", scene=True, path=abs_path)
        self.files["cad"] = path

    def make_visual(self) -> None:
        path = self.path("visual.glb")
        condition = self.sources.get("preferred_condition", CONDITION)
        if not condition.lstrip().startswith("|"):
            raise ConditioningError("conditioning preference must start with a Hullyeah pipe")
        with self._checkout_or_client("hullyeah") as engine:
            try:
                engine.call("eval", code=f'asset = load("{self._abs(self.files["cad"])}") {condition}', strict=True)
            except ValueError as error:
                raise ConditioningError(str(error)) from error
            engine.call("export", path=self._abs(path))
        self.files["visual"] = path

    def make_animated(self) -> None:
        motion_source = self.source("motion")
        motion, output = self.path("motion.glb"), self.path("animated.glb")
        with self._checkout_or_client("bonedry") as engine:
            engine.call(
                "eval",
                code=f'assembly = load("{self._abs(self.files["visual"])}")\n{motion_source}',
                strict=True,
                out=[self._abs(motion)],
            )
        root = self.stack.directory
        self.clip = bind_clip(root / self.files["visual"], root / motion, root / output)
        published = dict(self.files, motion=motion, animated=output)
        self.checks = verify_asset(root, published)
        self.stack.verified_cache[(published["cad"], output)] = self.checks
        self.files.update(published)

    def make_world(self) -> None:
        world_source = self.source("world_source")
        folder = self.ensure_folder()
        with self._checkout_or_client("rootcause") as engine:
            engine.call("eval", script=world_source, out=["glb"], out_dir=str(folder))
        candidates = list(folder.rglob("world.glb"))
        if len(candidates) != 1:
            raise ValueError("expected one world.glb from RootCause")
        self.files["world"] = str(candidates[0].relative_to(self.stack.directory))

    def make_scene_preview(self, azimuth: float, frame: int) -> bool:
        return self.make_preview(azimuth, frame, world=self.files["world"])

    def make_preview(self, azimuth: float, frame: int, *, world: str | None = None) -> bool:
        if type(azimuth) not in (float, int) or not math.isfinite(azimuth):
            raise ValueError("expected finite numeric azimuth")
        tracks, children, times = self.clip
        if type(frame) is not int or not 0 <= frame < len(times):
            raise ValueError(f"frame must be in 0..{len(times) - 1}")
        animated = self.files["animated"]
        offset = tuple(float(x) for x in self.sources.get("world_offset", (0, 0, 0))) if world else ()
        key = (azimuth, frame, bool(world))
        if key in self.previews:
            return False
        cache_key = (animated, world, offset, float(azimuth), frame)
        if not getattr(self, "refresh", False):
            cached_rel = self.stack.preview_cache.get(cache_key)
            if cached_rel and (self.stack.directory / cached_rel).is_file():
                self.previews[key] = cached_rel
                return False
        engine = self.stack.client("jolteon")
        if self.stack.loaded != (animated, world, offset):
            engine.call("tx", action="reset")
            scenery = f'import("{self._abs(world)}",as="environment")\n' if world else ""
            if world and any(offset):
                scenery += f"world | move({offset[0]},{offset[1]},{offset[2]})\n"
            engine.call(
                "eval",
                code=scenery + f'import("{self._abs(animated)}",as="stack-visual")\ncamera(fov=36) | frame(fill=0.62)\n{LIGHTS}',
                strict=True,
            )
            engine.call("tx", action="checkpoint", tag="rest")
            self.stack.loaded = (animated, world, offset)
        engine.call("tx", action="rollback", tag="rest")
        source = (
            f"camera(fov=36) | frame(fill=0.62,az={azimuth},el=25)\n"
            + pose_code(tracks, children, frame)
            + '\nrender(engine="fast",res=(480,480),tone="agx")'
        )
        log = engine.call("eval", code=source, strict=True)
        path = self.path(f"view-{len(self.previews)}.png")
        engine.call("export", path=self._abs(path))
        verify_preview(self.stack.directory / path, log)
        self.previews[key] = path
        self.stack.preview_cache[cache_key] = path
        return True

    def _render_single_frame_isolated(
        self,
        azimuth: float,
        frame: int,
        rel_path: str,
        *,
        world: str | None,
        offset: tuple[float, ...],
    ) -> None:
        """Render one keyframe in an isolated/pooled Jolteon worker for concurrent fan-out."""
        tracks, children, _ = self.clip
        animated = self.files["animated"]
        abs_rel = self._abs(rel_path)
        scenery = f'import("{self._abs(world)}",as="environment")\n' if world else ""
        if world and any(offset):
            scenery += f"world | move({offset[0]},{offset[1]},{offset[2]})\n"
        code = (
            scenery
            + f'import("{self._abs(animated)}",as="stack-visual")\n'
            + f"{LIGHTS}\n"
            + f"camera(fov=36) | frame(fill=0.62,az={azimuth},el=25)\n"
            + pose_code(tracks, children, frame)
            + '\nrender(engine="fast",res=(480,480),tone="agx")'
        )
        pool = getattr(self.stack, "pool", None)
        if pool is not None:
            with pool.checkout("jolteon") as engine:
                log = engine.call("eval", code=code, strict=True)
                engine.call("export", path=abs_rel)
        else:
            listener = (
                None
                if self.stack.observe is None
                else (lambda method, params, result: self.stack.observe("jolteon", method, params, result))  # type: ignore[misc]
            )
            client = Client(self.stack.registry.command_for("jolteon"), self.stack.directory, listener)
            try:
                log = client.call("eval", code=code, strict=True)
                client.call("export", path=abs_rel)
            finally:
                client.close()
        verify_preview(self.stack.directory / rel_path, log)

    def _run_preview_batch(self, goal: str, azimuth: float, frames: list[int]) -> None:
        if type(azimuth) not in (float, int) or not math.isfinite(azimuth):
            raise ValueError("expected finite numeric azimuth")
        _, _, times = self.clip
        world = self.files["world"] if goal == "scene_preview" else None
        offset = tuple(float(x) for x in self.sources.get("world_offset", (0, 0, 0))) if world else ()
        animated = self.files["animated"]
        refresh = getattr(self, "refresh", False)

        for frame in frames:
            self.steps += 1
            if self.steps > 128:
                raise ValueError("program exceeded 128 operations")
            if type(frame) is not int or not 0 <= frame < len(times):
                raise ValueError(f"frame must be in 0..{len(times) - 1}")

        pending: list[tuple[int, tuple[float | int, int, bool], tuple[str, str | None, tuple[float, ...], float, int], str]] = []
        ordered_keys: list[tuple[float | int, int, bool]] = []
        cached_paths: dict[tuple[float | int, int, bool], str] = {}
        reserved = len(self.previews)
        seen_in_batch: set[tuple[float | int, int, bool]] = set(self.previews.keys())
        for frame in frames:
            key = (azimuth, frame, bool(world))
            if key in seen_in_batch:
                continue
            seen_in_batch.add(key)
            ordered_keys.append(key)
            cache_key = (animated, world, offset, float(azimuth), frame)
            if not refresh:
                cached_rel = self.stack.preview_cache.get(cache_key)
                if cached_rel and (self.stack.directory / cached_rel).is_file():
                    cached_paths[key] = cached_rel
                    continue
            rel_path = self.path(f"view-{reserved}.png")
            reserved += 1
            pending.append((frame, key, cache_key, rel_path))

        if not pending:
            for key in ordered_keys:
                self.previews[key] = cached_paths[key]
            return

        executor = getattr(self.stack, "executor", None)
        pool = getattr(self.stack, "pool", None)
        if executor is None and pool is None:
            for key in ordered_keys:
                if key in cached_paths:
                    self.previews[key] = cached_paths[key]
                else:
                    if self.make_preview(azimuth, key[1], world=world):
                        self.built.append(goal)
            return

        rendered_paths: dict[tuple[float | int, int, bool], str] = {}
        if len(pending) == 1 or executor is None:
            for frame, key, cache_key, rel_path in pending:
                self._render_single_frame_isolated(azimuth, frame, rel_path, world=world, offset=offset)
                rendered_paths[key] = rel_path
                self.stack.preview_cache[cache_key] = rel_path
                self.built.append(goal)
        else:
            futures = [
                executor.submit(
                    self._render_single_frame_isolated,
                    azimuth,
                    frame,
                    rel_path,
                    world=world,
                    offset=offset,
                )
                for frame, _, _, rel_path in pending
            ]
            first_err: BaseException | None = None
            for fut in futures:
                try:
                    fut.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err
            for _, key, cache_key, rel_path in pending:
                rendered_paths[key] = rel_path
                self.stack.preview_cache[cache_key] = rel_path
                self.built.append(goal)

        for key in ordered_keys:
            self.previews[key] = cached_paths[key] if key in cached_paths else rendered_paths[key]

    def plan(self, goals: list[str], azimuth: float | None = None, frames: list[int] | None = None) -> None:
        if not isinstance(goals, list) or not goals or len(goals) > 8:
            raise ValueError("supply 1–8 product goals")
        resolved_frames = self.sources.get("frames", [0]) if frames is None else frames
        resolved_azimuth = self.sources.get("azimuth", 32) if azimuth is None else azimuth
        if (
            not isinstance(resolved_frames, list)
            or not 1 <= len(resolved_frames) <= 64
            or any(type(f) is not int or f < 0 for f in resolved_frames)
        ):
            raise ValueError("supply 1–64 nonnegative integer frames")
        if type(resolved_azimuth) not in (float, int) or not math.isfinite(resolved_azimuth):
            raise ValueError("expected finite numeric azimuth")
        if any(goal in ("preview", "scene_preview") for goal in goals):
            self.sources.update(frames=resolved_frames, azimuth=resolved_azimuth)

        def obtain(goal: str) -> None:
            if goal not in DEPENDENCIES:
                raise ValueError(f"unsupported product {goal}")
            if goal in self.files:
                return
            for dep in DEPENDENCIES[goal]:
                obtain(dep)
            if goal in ("preview", "scene_preview"):
                self._run_preview_batch(goal, resolved_azimuth, resolved_frames)
            else:
                self.run(goal)

        for goal in goals:
            try:
                obtain(goal)
            except ConditioningError as error:
                preference = self.sources.get("preferred_condition", CONDITION)
                if preference == CONDITION:
                    raise
                self.repairs.append({"failed_condition": preference, "reason": str(error)[:180]})
                self.sources["preferred_condition"] = CONDITION
                for key in ("visual", "animated", "motion"):
                    self.files.pop(key, None)
                obtain(goal)

    def program(self, program: str) -> None:
        if not isinstance(program, str) or not 0 < len(program) <= 8192:
            raise ValueError("expected a program of 1–8192 characters")
        try:
            tree = ast.parse(program)
        except SyntaxError as e:
            raise ValueError(str(e)) from e
        if sum(1 for _ in ast.walk(tree)) > 160:
            raise ValueError("program exceeds 160 syntax nodes")
        variables: dict[str, Any] = {}

        def value(expr: ast.AST) -> Any:
            if isinstance(expr, ast.Constant) and type(expr.value) in (int, float, str):
                return expr.value
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
                return -value(expr.operand)
            if isinstance(expr, ast.Name) and expr.id in variables:
                return variables[expr.id]
            raise ValueError("expected a literal or loop variable")

        def statements(body: list[ast.stmt]) -> None:
            for statement in body:
                self.steps += 1
                if self.steps > 128:
                    raise ValueError("program exceeded its step budget")
                if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                    call = statement.value
                    if not isinstance(call.func, ast.Name) or call.func.id not in DEPENDENCIES or call.keywords:
                        raise ValueError("expected cad(), visual(), animated(), or preview(azimuth,frame)")
                    self.run(call.func.id, *(value(arg) for arg in call.args))
                elif (
                    isinstance(statement, ast.For)
                    and isinstance(statement.target, ast.Name)
                    and isinstance(statement.iter, (ast.List, ast.Tuple))
                    and not statement.orelse
                ):
                    for item in statement.iter.elts:
                        variables[statement.target.id] = value(item)
                        statements(statement.body)
                elif isinstance(statement, ast.If):
                    test = statement.test
                    negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                    if negated:
                        test = test.operand
                    if not (
                        isinstance(test, ast.Call)
                        and isinstance(test.func, ast.Name)
                        and test.func.id == "available"
                        and len(test.args) == 1
                        and not test.keywords
                    ):
                        raise ValueError("use if available('product') or if not available('product')")
                    exists = value(test.args[0]) in self.files
                    statements(statement.body if exists != negated else statement.orelse)
                else:
                    raise ValueError("unsupported statement in bounded program")

        statements(tree.body)

    def receipt(self) -> dict[str, Any]:
        if "animated" in self.files and self.checks is None:
            vkey = (self.files["cad"], self.files["animated"])
            cached_v = self.stack.verified_cache.get(vkey)
            if cached_v is not None and not getattr(self, "refresh", False):
                self.checks = cached_v
            else:
                self.checks = verify_asset(self.stack.directory, self.files)
                self.stack.verified_cache[vkey] = self.checks
        return {
            "directory": str(self.stack.directory),
            "files": self.files,
            "previews": [
                {"azimuth": a, "frame": f, "world": w, "path": p}
                for (a, f, w), p in self.previews.items()
            ],
            "verified": self.checks,
            "ran": self.built,
            "repairs": self.repairs,
        }
