"""JSONL/JSON checkpointing for resumable experiments."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def atomic_write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def load_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class CheckpointStore:
    """Stage-level resume helper.

    Completed stage keys are recorded in manifest.json. Per-stage artifacts live
    as files under the run directory.
    """

    def __init__(self, run_dir: str | Path):
        self.run_dir = ensure_dir(run_dir)
        self.manifest_path = self.run_dir / "manifest.json"
        self.manifest = load_json(self.manifest_path, default={"completed_stages": {}})

    def stage_done(self, stage: str) -> bool:
        return stage in self.manifest.get("completed_stages", {})

    def mark_done(self, stage: str, meta: dict[str, Any] | None = None) -> None:
        self.manifest.setdefault("completed_stages", {})[stage] = meta or {}
        atomic_write_json(self.manifest_path, self.manifest)

    def path(self, *parts: str) -> Path:
        return self.run_dir.joinpath(*parts)

    def save_stage_json(self, stage: str, filename: str, data: Any) -> Path:
        out = self.path(stage, filename)
        atomic_write_json(out, data)
        return out

    def load_stage_json(self, stage: str, filename: str, default: Any = None) -> Any:
        return load_json(self.path(stage, filename), default=default)
