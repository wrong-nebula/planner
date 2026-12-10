"""Stdio JSON-RPC 2.0 MCP client and keyed persistent engine worker pool."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable, Iterator

from .engines import EngineRegistry, canonical_engine, reset_arguments

ObserveFn = Callable[[str, Any, Any], None]
EngineObserveFn = Callable[[str, str, Any, Any], None]


class Client:
    """Line-delimited JSON-RPC 2.0 stdio client for a native MCP engine."""

    def __init__(
        self,
        command: list[str] | tuple[str, ...],
        cwd: Path | str,
        observe: ObserveFn | None = None,
    ) -> None:
        self.command = list(command)
        self.p = subprocess.Popen(
            self.command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.seq = 0
        self.observe = observe
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "goal-planner", "version": "0.2.1"},
            },
        )
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def alive(self) -> bool:
        return self.p.poll() is None

    def send(self, msg: dict[str, Any]) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
        self.p.stdin.flush()

    def request(self, method: str, params: dict[str, Any]) -> Any:
        assert self.p.stdout is not None
        self.seq += 1
        req_id = self.seq
        self.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        while line := self.p.stdout.readline():
            response = json.loads(line)
            if response.get("id") != req_id:
                continue
            if "error" in response:
                raise ValueError(str(response["error"]))
            result = response["result"]
            if self.observe is not None:
                self.observe(method, params, result)
            return result
        raise ValueError(f"{self.command[0]} closed its MCP connection")

    def call(self, name: str, /, **arguments: Any) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        body = "\n".join(b["text"] for b in result.get("content", ()) if b.get("type") == "text")
        if result.get("isError"):
            raise ValueError(f"{Path(self.command[0]).name}: {body}")
        return body

    def close(self) -> None:
        try:
            if self.p.stdin is not None and not self.p.stdin.closed:
                self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        try:
            if self.p.stdout is not None and not self.p.stdout.closed:
                self.p.stdout.close()
        except OSError:
            pass


class WorkerPool:
    """Thread-safe pool of persistent MCP stdio workers keyed by canonical engine.

    Multiple workers for the same engine can run concurrently across parallel DAG
    branches. Idle workers are retained up to `max_idle_per_engine`, reset cleanly
    via `tx` before each reuse, and killed immediately on any failed or broken call
    so contaminated session state never leaks across products.
    """

    def __init__(
        self,
        directory: Path,
        registry: EngineRegistry,
        observe: EngineObserveFn | None = None,
        max_idle_per_engine: int = 4,
    ) -> None:
        self.directory = directory
        self.registry = registry
        self.observe = observe
        self.max_idle_per_engine = max(0, max_idle_per_engine)
        self._lock = threading.Lock()
        self._idle: dict[str, list[tuple[tuple[int, int], Client]]] = defaultdict(list)
        self._closed = False
        self.spawns = 0
        self.reuses = 0

    def _listener_for(self, engine_label: str) -> ObserveFn | None:
        if self.observe is None:
            return None
        obs = self.observe
        return lambda method, params, result: obs(engine_label, method, params, result)

    @contextmanager
    def checkout(self, engine: str) -> Iterator[Client]:
        canon = canonical_engine(engine)
        binary = self.registry.resolve(canon)
        listener = self._listener_for(engine)
        client: Client | None = None
        reused = False

        while True:
            with self._lock:
                pool = self._idle.get(canon)
                cand = pool.pop() if pool else None
            if cand is None:
                break
            fp, existing = cand
            if fp != binary.fingerprint or not existing.alive():
                existing.close()
                continue
            existing.observe = listener
            try:
                existing.call("tx", **reset_arguments(canon))
                client = existing
                reused = True
                break
            except Exception:
                existing.close()

        if client is None:
            client = Client(binary.command, self.directory, listener)
            with self._lock:
                self.spawns += 1
        else:
            with self._lock:
                self.reuses += 1

        healthy = False
        try:
            yield client
            healthy = client.alive()
        finally:
            client.observe = None
            if healthy and self.max_idle_per_engine > 0:
                returned = False
                with self._lock:
                    if not self._closed and len(self._idle[canon]) < self.max_idle_per_engine:
                        self._idle[canon].append((binary.fingerprint, client))
                        returned = True
                if not returned:
                    client.close()
            else:
                client.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = [client for stack in self._idle.values() for _, client in stack]
            self._idle.clear()
        for client in clients:
            client.close()
