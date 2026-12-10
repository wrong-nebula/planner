"""Backward backtracking goal resolver and concurrent Kahn ready-queue DAG executor."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import queue
import re
import threading
from typing import Any

from .cache import compute_content_key, dependency_fingerprint
from .engines import (
    ENGINES,
    SCHEMA_ENGINES,
    canonical_engine,
    clipen_format_for,
    native_calls,
    rewrite_calls_for_pool,
)

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_-]*)(?::([A-Za-z0-9_-]+))?\}")

PRODUCER: dict[str, Any] = {
    "type": "object",
    "required": ["engine"],
    "additionalProperties": False,
    "properties": {
        "engine": {"enum": list(SCHEMA_ENGINES)},
        "png_size": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {"type": "integer", "minimum": 1},
            "description": "Require these actual PNG dimensions. For Jolteon set render(res=(width,height)) in code too.",
        },
        "kind": {"type": "string", "description": "Artifact kind, such as cad, conditioned or skinned."},
        "requires": {
            "type": "object",
            "additionalProperties": {"type": "string"},
            "description": "Required artifact kind for referenced goals, keyed by goal name.",
        },
        "code": {
            "type": "string",
            "description": "Inline native Pipe DSL code (or a single ${goal:slot} reference to a generated .sculta/.forma script file).",
        },
        "script_path": {
            "type": "string",
            "description": "Existing file path or ${goal:slot} reference to a generated script file (never inline DSL code).",
        },
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["tool"],
                "properties": {"tool": {"type": "string"}, "args": {"type": "object"}},
            },
            "description": "Ordered native tool calls in one engine session, instead of code.",
        },
        "output": {
            "oneOf": [
                {"type": "string"},
                {"type": "object", "additionalProperties": {"type": "string"}},
            ],
            "description": "Relative file or named files. Omit for the last native text result.",
        },
    },
}

GRAPH_FIELDS: dict[str, Any] = {
    "products": {
        "type": "object",
        "additionalProperties": {
            "oneOf": [PRODUCER, {"type": "array", "minItems": 1, "items": PRODUCER}]
        },
        "description": "Named producers or ordered alternatives. Use ${goal} or ${goal:slot} for upstream files or text.",
    },
    "inputs": {
        "type": "object",
        "additionalProperties": {
            "oneOf": [
                {"type": "string"},
                {
                    "type": "object",
                    "required": ["path", "kind"],
                    "additionalProperties": False,
                    "properties": {"path": {"type": "string"}, "kind": {"type": "string"}},
                },
            ]
        },
        "description": "Named existing file paths, absolute or relative to gateway launch.",
    },
    "plan_only": {
        "type": "boolean",
        "description": "Dry-run dependency plan ONLY without building files (omit when producing artifacts).",
    },
    "receipt": {
        "enum": ["all", "changed"],
        "description": "Use changed when the caller retains earlier receipts.",
    },
    "refresh": {
        "type": "boolean",
        "description": "Rebuild reachable native products even if cached.",
    },
    "catalog": {
        "oneOf": [
            {"enum": ["planner", "cards", "all", *SCHEMA_ENGINES]},
            {"type": "array", "minItems": 1, "items": {"enum": list(SCHEMA_ENGINES)}},
        ],
        "description": "Standalone schema lookup ONLY (omit catalog whenever goals is provided).",
    },
}

EXAMPLE: dict[str, Any] = {
    "goals": ["solid"],
    "products": {"solid": {"engine": "sculta", "code": "part = box(1,2,3)", "output": "part.glb"}},
}
USAGE = "Example: " + json.dumps(EXAMPLE, separators=(",", ":")) + '. For examples use {"catalog":"planner"}.'

_ALLOWED_SPEC_KEYS = {"engine", "code", "script", "script_path", "calls", "output", "png_size", "kind", "requires"}
_REL_LOAD_IN_CODE = re.compile(r'\b(?:load|load_scene|load_solid|import)\(\s*"(?!/|\$\{)')
_RAW_FILE_LOAD = re.compile(r'\b(load|load_scene|load_solid|import)(\(\s*)"([^"$/\n]+)"')
_JOLTEON_BAD_LOAD = re.compile(r'\bload(?:_scene|_solid)?\s*\(\s*"\$\{')
_JOLTEON_BAD_CAMERA_ANGLES = re.compile(r"\bcamera\s*\([^)]*\b(?:az|azimuth|el|elevation)\s*=")
_JOLTEON_UNPIPED_FRAME = re.compile(r"(?:^|[;\n])\s*frame\s*\(")
_NON_JOLTEON_BAD_IMPORT = re.compile(r'\bimport\s*\(\s*"\$\{')
_JOLTEON_RENDER_CALL = re.compile(r"\brender\s*\(([^)]*)\)")
_INLINE_EXPORT_CALL = re.compile(r"(?:^|[;\n])\s*(?:export|\.[A-Za-z_]*save[A-Za-z_]*)\s*\(")
_DOT_ATTR_ASSIGN = re.compile(r"(?:^|[;\n])\s*[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\s*=")
_BARE_IDENT_LINE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BARE_ALIAS_LINE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)")


def normalize_pipe_quotes(code: str) -> str:
    """Convert non-comment single-quoted Pipe DSL string literals ('...') to double-quoted ("...")."""
    if "'" not in code:
        return code
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "#":
            nl = code.find("\n", i)
            if nl == -1:
                out.append(code[i:])
                break
            out.append(code[i : nl + 1])
            i = nl + 1
        elif ch == '"':
            j = i + 1
            while j < n:
                if code[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if code[j] in ('"', "\n"):
                    if code[j] == '"':
                        j += 1
                    break
                j += 1
            out.append(code[i:j])
            i = j
        elif ch == "'":
            j = i + 1
            inner: list[str] = []
            closed = False
            while j < n and code[j] != "\n":
                if code[j] == "\\" and j + 1 < n and code[j + 1] in ("'", "\\"):
                    inner.append("'" if code[j + 1] == "'" else "\\\\")
                    j += 2
                    continue
                if code[j] == "'":
                    closed = True
                    j += 1
                    break
                inner.append('\\"' if code[j] == '"' else code[j])
                j += 1
            if closed:
                out.append('"' + "".join(inner) + '"')
                i = j
            else:
                out.append(ch)
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _check_code_ax_hints(canon: str, spec: dict[str, Any]) -> None:
    code = spec.get("code")
    if not isinstance(code, str):
        return
    if spec.get("output") and canon != "jolteon" and _INLINE_EXPORT_CALL.search(code):
        raise ValueError(
            'Do not call export(...) inside "code"; achieve exports the declared "output" file(s) automatically'
        )
    if canon == "jolteon":
        if _JOLTEON_BAD_LOAD.search(code):
            raise ValueError('Jolteon uses import("${goal}"), not load("${goal}")')
        if _JOLTEON_BAD_CAMERA_ANGLES.search(code):
            raise ValueError(
                "Jolteon camera() only takes fov=...; pipe into frame() for angles: "
                "camera(fov=36) | frame(fill=0.62, az=32, el=25)"
            )
        if _JOLTEON_UNPIPED_FRAME.search(code):
            raise ValueError(
                "Jolteon frame(...) must be piped from camera(): "
                "camera(fov=36) | frame(fill=0.62, az=32, el=25)"
            )
        if "png_size" in spec:
            renders = list(_JOLTEON_RENDER_CALL.finditer(code))
            if renders and not any("res=" in m.group(1) for m in renders):
                w, h = spec["png_size"]
                raise ValueError(
                    f"Jolteon png_size [{w}, {h}] requires render(..., res=({w}, {h})) in code"
                )
    elif canon in ("sculta", "hullyeah", "bonedry"):
        if _NON_JOLTEON_BAD_IMPORT.search(code):
            verb = (
                'load("${goal}"), load_scene("${goal}"), or load_solid("${goal}")'
                if canon == "sculta"
                else 'load("${goal}")'
            )
            raise ValueError(f"{canon} uses {verb}, not import(\"${{goal}}\")")
        if canon == "sculta":
            if _DOT_ATTR_ASSIGN.search(code):
                raise ValueError(
                    'Sculta does not use attribute assignment like "part.material = ..."; '
                    'pipe into mat() instead: part = box(1,1,1) | mat("steel", color=(0.6,0.7,0.8), metallic=0.8, roughness=0.3)'
                )
            for raw_line in code.splitlines():
                stripped = raw_line.strip().rstrip(";")
                m = _BARE_ALIAS_LINE.fullmatch(stripped)
                if m and not m.group(1).startswith("_") and m.group(2) not in ("true", "false"):
                    raise ValueError(
                        f"Sculta line {stripped!r} duplicates part {m.group(2)!r} into an overlapping mesh; "
                        "assign directly to a single part name instead"
                    )
    elif canon == "rootcause":
        for raw_line in code.splitlines():
            stripped = raw_line.strip().rstrip(";")
            if not stripped or stripped.startswith("#"):
                continue
            if _BARE_IDENT_LINE.fullmatch(stripped) or _BARE_ALIAS_LINE.fullmatch(stripped):
                raise ValueError(
                    f"Rootcause line {stripped!r} must call a generator or pipe (e.g. world = uplift_ridge(...) | ...); "
                    'remove bare variable/alias lines ("output" exports the last assigned asset automatically)'
                )


def map_strings(value: Any, transform: Any) -> Any:
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, list):
        return [map_strings(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: map_strings(item, transform) for key, item in value.items()}
    return value


def references(spec: dict[str, Any]) -> list[tuple[str, str | None]]:
    refs: dict[tuple[str, str | None], None] = {}

    def collect(text: str) -> str:
        for ref in REF.finditer(text):
            refs[ref.groups()] = None  # type: ignore[index]
        return text

    for field in ("script_path", "script", "code", "calls"):
        if field in spec:
            map_strings(spec[field], collect)
    return list(refs)


def dependencies(spec: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(name for name, _ in references(spec)))


def output_files(spec: dict[str, Any]) -> dict[str, str]:
    value = spec.get("output", {})
    if isinstance(value, str):
        value = {"file": value}
    if not isinstance(value, dict):
        raise ValueError("output must name a file or map slots to files")
    for slot, filename in value.items():
        if not isinstance(slot, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", slot) or not isinstance(filename, str):
            raise ValueError("invalid output slot or filename")
        if "\x00" in filename or not filename.strip():
            raise ValueError(f"output must be a relative product file: {filename!r}")
        path = Path(filename)
        if not path.parts or path.is_absolute() or ".." in path.parts or "${" in filename:
            raise ValueError(f"output must be a relative product file: {filename}")
    return value


def valid_kind(value: Any) -> bool:
    return isinstance(value, str) and NAME.fullmatch(value) is not None


def input_path(spec: str | dict[str, str]) -> str:
    return spec["path"] if isinstance(spec, dict) else spec


def input_kind(spec: str | dict[str, str] | None) -> str | None:
    return spec.get("kind") if isinstance(spec, dict) else None


def validate(spec: Any) -> None:
    if not isinstance(spec, dict) or spec.get("engine") not in SCHEMA_ENGINES:
        raise ValueError(f"producer requires an engine from {ENGINES}")
    unknown_keys = set(spec) - _ALLOWED_SPEC_KEYS
    if unknown_keys & {"depends", "dependencies", "needs"}:
        raise ValueError(
            'unknown key "depends": wire dependencies inline with "${goal}" or "${goal:slot}" inside code, script, or calls'
        )
    has_code_or_script = any(k in spec for k in ("code", "script", "script_path"))
    has_calls = "calls" in spec
    if unknown_keys or has_code_or_script == has_calls:
        raise ValueError("provide either native code or native calls for each product")

    files = output_files(spec)
    if "png_size" in spec:
        size = spec["png_size"]
        if (
            not files
            or not isinstance(size, list)
            or len(size) != 2
            or any(type(x) is not int or x < 1 for x in size)
        ):
            raise ValueError("png_size requires a declared file and two positive integer dimensions")

    canon = canonical_engine(spec["engine"])
    if has_code_or_script:
        for text_key in ("code", "script", "script_path"):
            if text_key in spec and (not isinstance(spec[text_key], str) or not spec[text_key].strip()):
                raise ValueError(f"{text_key} must be a nonempty string")
        if "script_path" in spec:
            sp = spec["script_path"]
            if "\n" in sp or any(tok in sp for tok in ("=", "(", "|")):
                raise ValueError(
                    'script_path expects a file path or "${goal:slot}" reference; pass inline Pipe DSL strings in "code"'
                )
        if canon == "clipen":
            for filename in files.values():
                clipen_format_for(filename)
        elif canon == "rootcause" and files:
            only_files = list(files.values())
            if len(only_files) != 1 or not only_files[0].lower().endswith(".glb"):
                raise ValueError("use native eval/export calls to select the RootCause asset and formats")
        _check_code_ax_hints(canon, spec)
    else:
        calls = spec["calls"]
        if not isinstance(calls, list) or not calls:
            raise ValueError("calls must be a nonempty list")
        for call in calls:
            if (
                not isinstance(call, dict)
                or not isinstance(call.get("tool"), str)
                or set(call) - {"tool", "args"}
                or not isinstance(call.get("args", {}), dict)
            ):
                raise ValueError("expected a native tool name and optional args object")

    if "kind" in spec and (not files or not valid_kind(spec["kind"])):
        raise ValueError("kind requires an output file and an artifact kind name")
    required = spec.get("requires", {})
    if (
        not isinstance(required, dict)
        or set(required) - set(dependencies(spec))
        or not all(valid_kind(v) for v in required.values())
    ):
        raise ValueError("requires must map referenced goal names to artifact kinds")


def _needs_isolated_cwd(spec: dict[str, Any], calls: list[dict[str, Any]]) -> bool:
    """Detect rare multi-call specs whose inline DSL code loads a relative local sidecar."""
    if "calls" not in spec or len(calls) <= 1:
        return False
    for call in calls[1:]:
        args = call.get("args", {})
        for key in ("code", "script"):
            text = args.get(key)
            if isinstance(text, str) and _REL_LOAD_IN_CODE.search(text):
                return True
    return False


class ProductPlan:
    """Resolve and execute a cross-engine deliverable DAG."""

    def __init__(
        self,
        job: Any,
        state: tuple[dict[str, Any], dict[str, Any], Any],
        products: dict[str, Any],
        inputs: dict[str, Any],
        recipe_names: dict[str, tuple[str, ...]],
        refresh: bool,
    ) -> None:
        self.job = job
        self.definitions = dict(state[0])
        self.inputs = dict(state[1])
        self.cache = state[2].clone()
        self.recipe_names = recipe_names
        self.refresh = refresh
        self.results: dict[str, dict[str, Any]] = {}
        self.selected: dict[str, dict[str, Any] | None] = {}
        self.used_recipe = False
        self.ran: list[str] = []
        self._recipe_lock = threading.Lock()
        self._ran_lock = threading.Lock()
        self._ran_recipes: list[str] = []

        for updates, table in ((products, self.definitions), (inputs, self.inputs)):
            if not isinstance(updates, dict):
                raise ValueError("products and inputs must be keyed by goal name")
            for name, value in updates.items():
                if not NAME.fullmatch(name):
                    raise ValueError(f"invalid goal name {name!r}")
                if table is self.definitions:
                    if name in self.definitions and isinstance(value, dict):
                        if value.get("input") == f"${{{name}}}" and not any(
                            k in value for k in ("code", "script", "script_path", "calls")
                        ):
                            continue
                        existing = self.definitions[name]
                        existing_specs = existing if isinstance(existing, list) else [existing]
                        if len(existing_specs) == 1:
                            prev_spec = existing_specs[0]
                            same_eng = "engine" not in value or (
                                value.get("engine") in SCHEMA_ENGINES
                                and canonical_engine(value["engine"]) == canonical_engine(prev_spec["engine"])
                            )
                            if (
                                same_eng
                                and not any(k in value for k in ("code", "script", "script_path", "calls"))
                                and set(value) <= {"engine", "output", "kind", "png_size", "requires"}
                            ):
                                out_ok = True
                                for k, v in value.items():
                                    if k == "engine":
                                        continue
                                    if k == "output" and isinstance(v, dict) and isinstance(prev_spec.get("output"), dict):
                                        if not all(prev_spec["output"].get(sk) == sv for sk, sv in v.items()):
                                            out_ok = False
                                    elif prev_spec.get(k) != v:
                                        out_ok = False
                                if out_ok:
                                    continue
                            if "engine" not in value and any(
                                k in value for k in ("code", "script", "script_path", "calls", "output")
                            ):
                                value = {"engine": prev_spec["engine"], **value}
                            if (
                                isinstance(prev_spec.get("output"), str)
                                and isinstance(value.get("output"), dict)
                                and "file" not in value["output"]
                                and prev_spec["output"] not in value["output"].values()
                            ):
                                has_unslotted_ref = any(
                                    oname != name
                                    and oname not in products
                                    and isinstance(odef, dict)
                                    and (name, None) in references(odef)
                                    for oname, odef in self.definitions.items()
                                )
                                if has_unslotted_ref:
                                    value = dict(
                                        value,
                                        output={"file": prev_spec["output"], **value["output"]},
                                    )
                    raw_choices = value if isinstance(value, list) else [value]
                    if not raw_choices:
                        raise ValueError("a goal needs at least one producer")
                    norm_choices: list[Any] = []
                    for spec in raw_choices:
                        if isinstance(spec, dict):
                            spec = dict(spec)
                            for tk in ("code", "script"):
                                if isinstance(spec.get(tk), str):
                                    spec[tk] = normalize_pipe_quotes(spec[tk])
                        validate(spec)
                        norm_choices.append(spec)
                    value = norm_choices if isinstance(value, list) else norm_choices[0]
                elif isinstance(value, dict):
                    if (
                        set(value) != {"path", "kind"}
                        or not valid_kind(value["kind"])
                        or not isinstance(value["path"], str)
                        or not value["path"]
                    ):
                        raise ValueError("a typed input requires path and kind")
                elif not isinstance(value, str) or not value:
                    raise ValueError("an input requires a file path")
                if table is self.inputs and name not in products and name in self.definitions:
                    val_p = value["path"] if isinstance(value, dict) else value
                    existing_def = self.definitions[name]
                    if (
                        isinstance(existing_def, dict)
                        and not Path(val_p).is_absolute()
                        and not Path(val_p).is_file()
                        and val_p in output_files(existing_def).values()
                    ):
                        continue
                table[name] = value
        if self.definitions.keys() & self.inputs.keys():
            raise ValueError("an input and a producer cannot have the same name")

        if products:
            file_to_ref: dict[str, tuple[str, str] | None] = {}
            for gname, gval in self.definitions.items():
                if not isinstance(gval, dict) or "output" not in gval:
                    continue
                raw_out = gval["output"]
                entries = (
                    [(raw_out, f"${{{gname}}}")]
                    if isinstance(raw_out, str)
                    else [(fn, f"${{{gname}:{slot}}}") for slot, fn in raw_out.items()]
                )
                for fn, ref_tok in entries:
                    prev = file_to_ref.get(fn, (gname, ref_tok))
                    file_to_ref[fn] = (gname, ref_tok) if prev is not None and prev[0] == gname else None
            for pname in products:
                pspec = self.definitions.get(pname)
                if not isinstance(pspec, dict) or not isinstance(pspec.get("code"), str):
                    continue

                def _rewrite_raw_load(m: re.Match[str], _cur: str = pname) -> str:
                    fn = m.group(3)
                    mapped = file_to_ref.get(fn)
                    if mapped is not None and mapped[0] != _cur and not Path(fn).is_file():
                        return f'{m.group(1)}{m.group(2)}"{mapped[1]}"'
                    return m.group(0)

                new_code = _RAW_FILE_LOAD.sub(_rewrite_raw_load, pspec["code"])
                if new_code != pspec["code"]:
                    updated = dict(pspec, code=new_code)
                    validate(updated)
                    self.definitions[pname] = updated

    def _plan_cache_key(self, goals: list[str]) -> str:
        inputs_state = [
            (name, spec, Path(input_path(spec)).is_file())
            for name, spec in sorted(self.inputs.items())
        ]
        payload = [
            goals,
            self.definitions,
            inputs_state,
            sorted(self.job.sources.keys()),
            sorted(self.job.files.keys()),
        ]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def resolve(self, goals: list[str]) -> None:
        """Choose the first satisfiable producer for each goal, in dependency order."""
        if not isinstance(goals, list) or not goals or not all(isinstance(g, str) for g in goals):
            raise ValueError("supply a nonempty array of goal names")

        plan_cache = getattr(self.job.stack, "plan_cache", None)
        cache_key = self._plan_cache_key(goals) if plan_cache is not None else None
        if plan_cache is not None and cache_key is not None:
            cached_plan = plan_cache.get(cache_key)
            if cached_plan is not None:
                # Re-verify engines are still present (memoized stat check)
                try:
                    for spec in cached_plan.values():
                        if spec is not None:
                            self.job.stack.registry.resolve(spec["engine"])
                    self.selected = cached_plan
                    return
                except ValueError:
                    pass

        def check_kind(name: str, kind: str | None, required: str | None) -> None:
            if required is not None and kind != required:
                hint = (
                    f' (declare "kind": {required!r} on {name}\'s producer, or omit "requires" when {name} is untyped)'
                    if kind is None
                    else ""
                )
                raise ValueError(f"{name} requires kind {required!r}, got {kind or 'undeclared'!r}{hint}")

        def check_output(
            name: str,
            spec: dict[str, Any] | None,
            required: str | None,
            slot: str | None,
            dependency: tuple[str, ...],
        ) -> None:
            source = spec or self.inputs.get(name)
            check_kind(name, source.get("kind") if isinstance(source, dict) else None, required)
            if spec is not None and dependency:
                slots = output_files(spec)
                if (slot is not None and slot not in slots) or (
                    slot is None and len(slots) > 1 and "file" not in slots
                ):
                    raise ValueError(f"select an output of {name} from {list(slots)}")
            elif name in self.inputs and slot not in (None, "file"):
                raise ValueError(f"input {name} has one slot named file")

        def resolve_requests(
            pending: list[tuple[str, tuple[str, ...], str | None, str | None]],
            selected: dict[str, dict[str, Any] | None],
        ) -> dict[str, dict[str, Any] | None]:
            while pending:
                name, ancestors, required, slot = pending.pop()
                if name in ancestors:
                    raise ValueError("dependency cycle: " + " -> ".join((*ancestors, name)))
                if name in selected:
                    check_output(name, selected[name], required, slot, ancestors)
                    continue
                if name not in self.definitions:
                    check_output(name, None, required, slot, ancestors)
                    if name in self.inputs:
                        if not Path(input_path(self.inputs[name])).is_file():
                            raise ValueError(f"missing input file for {name}")
                    elif name in self.recipe_names:
                        self.check_recipe(name)
                    else:
                        raise ValueError(f"no input or producer for goal {name!r}. {USAGE}")
                    selected[name] = None
                    continue

                choices = self.definitions[name]
                options = choices if isinstance(choices, list) else [choices]
                failures: list[str] = []
                for spec in options:
                    try:
                        check_output(name, spec, required, slot, ancestors)
                        self.job.stack.registry.resolve(spec["engine"])
                        deps = [
                            (dep, (*ancestors, name), spec.get("requires", {}).get(dep), dep_slot)
                            for dep, dep_slot in reversed(references(spec))
                        ]
                        if len(options) > 1:
                            return resolve_requests(pending + deps, {**selected, name: spec})
                        selected[name] = spec
                        pending.extend(deps)
                        break
                    except ValueError as error:
                        failures.append(str(error))
                else:
                    raise ValueError(f"cannot produce {name}: " + "; ".join(failures))
            return selected

        try:
            choices = resolve_requests([(goal, (), None, None) for goal in reversed(goals)], {})

            def schedule(name: str) -> None:
                if name not in self.selected:
                    spec = choices[name]
                    if spec is not None:
                        for dep in dependencies(spec):
                            schedule(dep)
                    self.selected[name] = spec

            for goal in goals:
                schedule(goal)

            # Semantic cross-node preflight: catch Sculta load("${clipen_script}") vs "script": "${clipen_script}"
            for name, spec in self.selected.items():
                if spec is None or canonical_engine(spec["engine"]) != "sculta" or "code" not in spec:
                    continue
                code_str = spec["code"]
                for dep, dep_slot in references({"code": code_str}):
                    dep_spec = self.selected.get(dep)
                    if dep_spec is None or canonical_engine(dep_spec["engine"]) != "clipen":
                        continue
                    dep_files = output_files(dep_spec)
                    chosen_file = dep_files.get(dep_slot or "file", next(iter(dep_files.values()), ""))
                    if Path(chosen_file).suffix.lower() in (".sculta", ".forma") and re.search(
                        rf'\bload(?:_scene|_solid)?\s*\(\s*"\$\{{{re.escape(dep)}(?::[A-Za-z0-9_-]+)?\}}"',
                        code_str,
                    ):
                        ref_token = f"${{{dep}:{dep_slot}}}" if dep_slot else f"${{{dep}}}"
                        raise ValueError(
                            f'{name} cannot load() Clipen script {chosen_file!r} as a mesh; '
                            f'Clipen .sculta already contains extrude2d(...), so set "code": "{ref_token}" (or "script_path": "{ref_token}") on {name}'
                        )
        except RecursionError as error:
            raise ValueError("product dependency nesting exceeds the interpreter limit") from error

        if plan_cache is not None and cache_key is not None:
            plan_cache.put(cache_key, self.selected)

    def check_recipe(self, name: str) -> None:
        if name in self.job.files:
            return
        source = {"cad": "geometry", "animated": "motion", "world": "world_source"}.get(name)
        for dep in self.recipe_names[name]:
            self.check_recipe(dep)
        if source:
            self.job.source(source)

    def describe(self) -> list[dict[str, Any]]:
        plan: list[dict[str, Any]] = []
        for name, spec in self.selected.items():
            if spec is not None:
                plan.append({"goal": name, "engine": spec["engine"], "needs": dependencies(spec)})
            else:
                plan.append({"goal": name, "source": "input" if name in self.inputs else "recipe"})
        return plan

    def _lookup_from(self, dep_results: dict[str, dict[str, Any]], ref: re.Match[str]) -> str:
        name, slot = ref.groups()
        result = dep_results[name]
        if slot is None and "text" in result:
            return result["text"]
        files = result.get("files", {})
        if slot is None and (len(files) == 1 or "file" in files):
            return files["file"] if "file" in files else next(iter(files.values()))
        if slot not in files:
            raise ValueError(f"select an output of {name} from {list(files)}")
        return files[slot]

    def _selected_kind(self, name: str) -> str | None:
        spec = self.selected.get(name)
        if spec is not None:
            return spec.get("kind")
        if name in self.inputs:
            return input_kind(self.inputs[name])
        return None

    def _produce_node(
        self,
        name: str,
        dep_results: dict[str, dict[str, Any]],
        ran_products: set[str],
    ) -> dict[str, Any]:
        spec = self.selected[name]
        assert spec is not None
        engine_label = spec["engine"]
        canon = canonical_engine(engine_label)
        binary = self.job.stack.registry.resolve(canon)

        refs = references(spec)
        dep_fps = [
            (dep, slot, dependency_fingerprint(dep_results[dep], slot, self._selected_kind(dep)))
            for dep, slot in refs
        ]
        content_key = compute_content_key(canon, binary.fingerprint, spec, dep_fps)

        if not self.refresh:
            cached_result = self.cache.lookup(name, content_key)
            if cached_result is not None:
                return cached_result

        sub = lambda s: REF.sub(lambda m: self._lookup_from(dep_results, m), s)
        script_chunks: list[str] = []
        for path_field in ("script_path", "script"):
            if path_field in spec:
                resolved_val = sub(spec[path_field]).strip()
                cand_path = Path(resolved_val)
                if cand_path.is_file():
                    script_chunks.append(cand_path.read_text(encoding="utf-8"))
                elif path_field == "script_path":
                    raise ValueError(f"missing script_path file for {name}: {resolved_val}")
                else:
                    # Tolerate models treating `"script"` as inline DSL code when it isn't a file path.
                    if "\n" not in resolved_val and (resolved_val.startswith("/") or resolved_val.endswith((".sculta", ".forma", ".jolt"))):
                        raise ValueError(f"missing script file for {name}: {resolved_val}")
                    script_chunks.append(resolved_val)

        inline_code: str | None = None
        if "code" in spec:
            resolved_code = sub(spec["code"])
            stripped_code = resolved_code.strip()
            # Allow `"code": "${profile:sculta}"` directly when it points to an exported script file!
            if "\n" not in stripped_code and Path(stripped_code).is_file():
                script_chunks.append(Path(stripped_code).read_text(encoding="utf-8"))
            else:
                inline_code = resolved_code

        script_text = "\n".join(script_chunks) if script_chunks else None
        spec_for_calls = dict(spec)
        if inline_code is not None:
            spec_for_calls["code"] = inline_code
        else:
            spec_for_calls.pop("code", None)

        declared_outputs = output_files(spec)
        raw_calls = native_calls(spec_for_calls, list(declared_outputs.values()), script_text=script_text)
        substituted_calls = map_strings(raw_calls, sub)

        folder = self.job.ensure_folder()
        directory = folder / "products" / name
        directory.mkdir(parents=True, exist_ok=True)
        files = {slot: directory / filename for slot, filename in declared_outputs.items()}
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)

        text = ""
        if getattr(self.job.stack, "pool", None) is not None and not _needs_isolated_cwd(spec, substituted_calls):
            pooled_calls = rewrite_calls_for_pool(canon, substituted_calls, directory)
            with self.job.stack.pool.checkout(engine_label) as client:
                for call in pooled_calls:
                    text = client.call(call["tool"], **call.get("args", {}))
        else:
            client = self.job.stack.product_client(engine_label, directory)
            try:
                for call in substituted_calls:
                    text = client.call(call["tool"], **call.get("args", {}))
            finally:
                client.close()

        # Rootcause single-GLB `code` sugar names the exported file after the DSL binding.
        if canon == "rootcause" and "calls" not in spec and len(files) == 1:
            target = next(iter(files.values()))
            if not target.is_file():
                candidates = [p for p in directory.rglob("*.glb") if p.is_file() and p.stat().st_size > 0]
                if len(candidates) == 1:
                    candidates[0].replace(target)

        resolved_dir = directory.resolve()
        for path in files.values():
            if not path.resolve().is_relative_to(resolved_dir) or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"{name} did not produce a nonempty file at {path.name}")

        if files:
            result, stats = self.cache.file_result(files, seal=True)
        else:
            result, stats = {"text": text}, {}

        if "png_size" in spec:
            actual = result.get("png_size", {})
            if not actual or any(size != spec["png_size"] for size in actual.values()):
                raise ValueError(
                    f"{name} PNG sizes {actual}, expected {spec['png_size']}. "
                    "For Jolteon use render(res=(width,height)) before export."
                )

        self.cache.store(name, content_key, result, stats)
        with self._ran_lock:
            ran_products.add(name)
        return result

    def _execute_node(
        self,
        name: str,
        dep_results: dict[str, dict[str, Any]],
        options: dict[str, Any],
        ran_products: set[str],
    ) -> dict[str, Any]:
        if name in self.definitions:
            return self._produce_node(name, dep_results, ran_products)
        if name in self.inputs:
            return self.cache.external_input_result(Path(input_path(self.inputs[name])))
        with self._recipe_lock:
            self.used_recipe = True
            self.job.refresh = self.refresh
            if self.refresh:
                for key in ("cad", "visual", "animated", "motion", "world"):
                    self.job.files.pop(key, None)
            start = len(self.job.built)
            self.job.plan([name], **options)
            self._ran_recipes.extend(self.job.built[start:])
            if name in ("preview", "scene_preview"):
                files = {
                    str(frame): self.job.stack.directory / path
                    for (_, frame, world), path in self.job.previews.items()
                    if world == (name == "scene_preview")
                }
            else:
                files = {"file": self.job.stack.directory / self.job.files[name]}
            result, _ = self.cache.file_result(files, seal=False)
            return result

    def achieve(self, goals: list[str], options: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Execute all selected DAG nodes concurrently via a deadlock-free Kahn ready queue."""
        nodes = list(self.selected.keys())
        if not nodes:
            return {}

        ran_products: set[str] = set()
        executor: ThreadPoolExecutor | None = getattr(self.job.stack, "executor", None)

        # Single-node fast path avoids thread handoff overhead altogether.
        if len(nodes) == 1 or executor is None:
            for name in nodes:
                spec = self.selected[name]
                deps = dependencies(spec) if spec is not None else []
                dep_res = {d: self.results[d] for d in deps}
                self.results[name] = self._execute_node(name, dep_res, options, ran_products)
            self._finalize_ran(ran_products)
            return {g: self.results[g] for g in goals}

        in_degree: dict[str, int] = {}
        dependents: dict[str, list[str]] = {name: [] for name in nodes}
        node_deps: dict[str, list[str]] = {}
        for name in nodes:
            spec = self.selected[name]
            deps = dependencies(spec) if spec is not None else []
            node_deps[name] = deps
            in_degree[name] = len(deps)
            for dep in deps:
                dependents[dep].append(name)

        events: queue.SimpleQueue[tuple[str, dict[str, Any] | None, BaseException | None]] = queue.SimpleQueue()
        abort = threading.Event()

        def run_task(target: str, dep_snapshot: dict[str, dict[str, Any]]) -> None:
            if abort.is_set():
                events.put((target, None, RuntimeError("cancelled")))
                return
            try:
                res = self._execute_node(target, dep_snapshot, options, ran_products)
                events.put((target, res, None))
            except BaseException as exc:
                abort.set()
                events.put((target, None, exc))

        in_flight = 0
        for name, deg in in_degree.items():
            if deg == 0:
                in_flight += 1
                executor.submit(run_task, name, {})

        first_error: BaseException | None = None
        completed = 0
        total = len(nodes)

        while in_flight > 0:
            finished_name, res, err = events.get()
            in_flight -= 1
            if err is not None:
                if first_error is None and not (abort.is_set() and isinstance(err, RuntimeError) and str(err) == "cancelled"):
                    first_error = err
                continue
            assert res is not None
            self.results[finished_name] = res
            completed += 1
            if not abort.is_set():
                for child in dependents[finished_name]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        dep_snapshot = {d: self.results[d] for d in node_deps[child]}
                        in_flight += 1
                        executor.submit(run_task, child, dep_snapshot)

        if first_error is not None:
            raise first_error
        if completed != total:
            raise RuntimeError("incomplete DAG execution")

        self._finalize_ran(ran_products)
        return {g: self.results[g] for g in goals}

    def _finalize_ran(self, ran_products: set[str]) -> None:
        ordered: list[str] = []
        recipe_iter = iter(self._ran_recipes)
        recipe_placed = False
        for name in self.selected:
            if name in self.definitions:
                if name in ran_products:
                    ordered.append(name)
            elif name not in self.inputs and not recipe_placed:
                ordered.extend(recipe_iter)
                recipe_placed = True
        self.ran = ordered
