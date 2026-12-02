"""Atomic execution state and provider-separated response recording."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import time
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "results" / "orchestration"


def provider_root(provider: str) -> pathlib.Path:
    return ARTIFACTS / provider


def atomic_write(path: pathlib.Path, text: str, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing response overwrite: {path}")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def load_json(path: pathlib.Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def record_response(provider: str, pid: str, text: str, metadata: dict,
                    response_dir: pathlib.Path | None = None, overwrite: bool = False) -> dict:
    base = provider_root(provider) if response_dir is None else response_dir
    out = base / "responses" / f"{pid}.txt"
    atomic_write(out, text, overwrite=overwrite)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rec = dict(metadata)
    rec.update(pid=pid, sha256=sha, recorded_at=datetime.now(timezone.utc).isoformat(),
               provider=provider, response_path=str(out))
    manifest = base / "execution_state.json"
    state = load_json(manifest, {"provider": provider, "runs": {}})
    state.setdefault("runs", {})[pid] = rec
    atomic_write(manifest, json.dumps(state, indent=2, sort_keys=True), overwrite=True)
    return rec


def completed(provider: str, pid: str) -> bool:
    state = load_json(provider_root(provider)/"execution_state.json", {"runs": {}})
    return pid in state.get("runs", {})


def begin_request(provider: str, pid: str, metadata: dict) -> None:
    base = provider_root(provider)
    manifest = base / "execution_state.json"
    state = load_json(manifest, {"provider": provider, "runs": {}})
    state.setdefault("runs", {})[pid] = dict(metadata, pid=pid, provider=provider,
                                           status="in_progress",
                                           started_at=datetime.now(timezone.utc).isoformat())
    atomic_write(manifest, json.dumps(state, indent=2, sort_keys=True), overwrite=True)


def mark_interrupted(provider: str, pid: str, reason: str) -> None:
    base = provider_root(provider)
    manifest = base / "execution_state.json"
    state = load_json(manifest, {"provider": provider, "runs": {}})
    rec = state.setdefault("runs", {}).get(pid, {"pid": pid})
    rec.update(status="interrupted", interruption_reason=reason,
               interrupted_at=datetime.now(timezone.utc).isoformat())
    state["runs"][pid] = rec
    atomic_write(manifest, json.dumps(state, indent=2, sort_keys=True), overwrite=True)


def execution_status(provider: str, pid: str):
    state = load_json(provider_root(provider) / "execution_state.json", {"runs": {}})
    return state.get("runs", {}).get(pid, {}).get("status")
