"""Content-addressed multi-revision artifact cache, stat-guarded digests, and plan memoizer."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
from typing import Any

# External user inputs below 256 KB are hashed directly (~0.04 ms); larger external
# scans/terrains use (st_dev, st_ino, st_size, st_mtime_ns) to avoid redundant MB reads.
EXTERNAL_STAT_GUARD_MIN_BYTES = 256 * 1024

StatKey = tuple[int, int, int, int]  # (st_dev, st_ino, st_size, st_mtime_ns)


def stat_key(path: Path) -> StatKey:
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def png_dimensions(path: Path) -> list[int] | None:
    with path.open("rb") as stream:
        head = stream.read(24)
    if len(head) == 24 and head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
        return list(struct.unpack(">II", head[16:24]))
    return None


def seal_readonly(path: Path) -> None:
    """Mark planner-owned cached artifacts read-only so stat metadata stays invariant."""
    try:
        mode = path.stat().st_mode
        os.chmod(path, mode & ~0o222)
    except OSError:
        pass


@dataclass(frozen=True)
class CachedRecord:
    result: dict[str, Any]
    stats: dict[str, StatKey]


class ArtifactCache:
    """Thread-safe multi-revision CAS supporting early cutoff and stat-guarded hits."""

    def __init__(self, max_entries: int = 512) -> None:
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], CachedRecord] = OrderedDict()
        self._external_digests: OrderedDict[str, tuple[StatKey, dict[str, Any]]] = OrderedDict()

    def clone(self) -> ArtifactCache:
        """Create an isolated transactional snapshot for atomic rollback on failed requests."""
        copy = ArtifactCache(self.max_entries)
        with self._lock:
            copy._entries = OrderedDict(self._entries)
            copy._external_digests = OrderedDict(self._external_digests)
        return copy

    def file_result(self, files: dict[str, Path], *, seal: bool = False) -> tuple[dict[str, Any], dict[str, StatKey]]:
        if seal:
            for path in files.values():
                seal_readonly(path)
        file_map = {slot: str(path) for slot, path in files.items()}
        sha_map = {slot: digest(path) for slot, path in files.items()}
        stats = {slot: stat_key(path) for slot, path in files.items()}
        result: dict[str, Any] = {"files": file_map, "sha256": sha_map}
        for slot, path in files.items():
            dims = png_dimensions(path)
            if dims is not None:
                result.setdefault("png_size", {})[slot] = dims
        return result, stats

    def external_input_result(self, path: Path) -> dict[str, Any]:
        resolved = path.resolve()
        key = str(resolved)
        current_stat = stat_key(resolved)
        if current_stat[2] >= EXTERNAL_STAT_GUARD_MIN_BYTES:
            with self._lock:
                cached = self._external_digests.get(key)
                if cached is not None and cached[0] == current_stat:
                    self._external_digests.move_to_end(key)
                    return cached[1]
        result, _ = self.file_result({"file": resolved}, seal=False)
        if current_stat[2] >= EXTERNAL_STAT_GUARD_MIN_BYTES:
            with self._lock:
                self._external_digests[key] = (current_stat, result)
                while len(self._external_digests) > self.max_entries:
                    self._external_digests.popitem(last=False)
        return result

    def lookup(self, goal: str, content_key: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._entries.get((goal, content_key))
            if record is not None:
                self._entries.move_to_end((goal, content_key))
        if record is None:
            return None

        # Verify on-disk artifacts still exist and match either their sealed stat or SHA-256.
        for slot, path_str in record.result.get("files", {}).items():
            p = Path(path_str)
            try:
                current = stat_key(p)
            except OSError:
                return None
            if current[2] <= 0:
                return None
            expected_stat = record.stats.get(slot)
            if expected_stat == current:
                continue
            if digest(p) != record.result["sha256"][slot]:
                return None
        return record.result

    def store(self, goal: str, content_key: str, result: dict[str, Any], stats: dict[str, StatKey]) -> None:
        record = CachedRecord(result=result, stats=stats)
        with self._lock:
            self._entries[(goal, content_key)] = record
            self._entries.move_to_end((goal, content_key))
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)


def dependency_fingerprint(result: dict[str, Any], slot: str | None, kind: str | None) -> dict[str, Any]:
    """Extract only content-addressed fields for a referenced upstream dependency.

    Crucially excludes ephemeral `work-*` file paths so an upstream rebuild that
    produces byte-identical outputs triggers early cutoff for downstream nodes.
    """
    if slot is None and "text" in result:
        return {"mode": "text", "text": result["text"], "kind": kind}
    sha_map = result.get("sha256", {})
    if slot is None and (len(sha_map) == 1 or "file" in sha_map):
        only_slot = "file" if "file" in sha_map else next(iter(sha_map))
        return {"mode": "file", "slot": only_slot, "sha256": sha_map[only_slot], "kind": kind}
    return {"mode": "file", "slot": slot, "sha256": sha_map.get(slot or ""), "kind": kind}


def compute_content_key(
    canonical_engine_name: str,
    binary_fingerprint: tuple[int, int],
    spec: dict[str, Any],
    dep_fingerprints: list[tuple[str, str | None, dict[str, Any]]],
) -> str:
    normalized_spec = {k: v for k, v in spec.items() if k != "engine"}
    payload = [canonical_engine_name, binary_fingerprint, normalized_spec, dep_fingerprints]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PlanCache:
    """Bounded cache for resolved dependency plans so repeat goal queries skip backtracking."""

    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[str, dict[str, dict[str, Any] | None]] = OrderedDict()

    def get(self, key: str) -> dict[str, dict[str, Any] | None] | None:
        found = self._entries.get(key)
        if found is not None:
            self._entries.move_to_end(key)
            return dict(found)
        return None

    def put(self, key: str, selected: dict[str, dict[str, Any] | None]) -> None:
        self._entries[key] = dict(selected)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
