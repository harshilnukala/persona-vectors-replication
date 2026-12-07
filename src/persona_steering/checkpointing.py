"""JSONL/JSON/tensor/CSV checkpointing for resumable experiments.

All write helpers create parent directories before touching the filesystem so
callers never need ad-hoc ``mkdir`` calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import torch


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed; return it as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepare_write_path(path: str | Path) -> Path:
    """Return ``path`` after ensuring its parent directory exists.

    Use this before any raw writer (``torch.save``, ``DataFrame.to_csv``,
    ``Path.write_text``, etc.).
    """
    p = Path(path)
    if p.parent.as_posix() not in ("", "."):
        ensure_dir(p.parent)
    return p


def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def atomic_write_json(path: str | Path, data: Any) -> Path:
    path = prepare_write_path(path)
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
    return path


def load_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    path = prepare_write_path(path)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    return path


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


def save_torch(path: str | Path, obj: Any) -> Path:
    """``torch.save`` with automatic parent-directory creation."""
    path = prepare_write_path(path)
    torch.save(obj, path)
    return path


def save_csv(df: Any, path: str | Path, **kwargs: Any) -> Path:
    """``DataFrame.to_csv`` with automatic parent-directory creation."""
    path = prepare_write_path(path)
    df.to_csv(path, **kwargs)
    return path


def save_text(path: str | Path, text: str) -> Path:
    path = prepare_write_path(path)
    path.write_text(text, encoding="utf-8")
    return path


class CheckpointStore:
    """Stage-level resume helper.

    Completed stage keys are recorded in manifest.json. Per-stage artifacts live
    as files under the run directory.

    ``path(...)`` always prepares parent directories so downstream writers
    (torch/pandas/json) can resume safely without mkdir boilerplate.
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
        """Return a path under the run dir, creating parent directories first."""
        return prepare_write_path(self.run_dir.joinpath(*parts))

    def save_stage_json(self, stage: str, filename: str, data: Any) -> Path:
        out = self.path(stage, filename)
        atomic_write_json(out, data)
        return out

    def load_stage_json(self, stage: str, filename: str, default: Any = None) -> Any:
        return load_json(self.path(stage, filename), default=default)

    def save_torch(self, *parts: str, obj: Any) -> Path:
        return save_torch(self.path(*parts), obj)

    def save_csv(self, *parts: str, df: Any, **kwargs: Any) -> Path:
        return save_csv(df, self.path(*parts), **kwargs)
