"""Plotting utilities that only render from on-disk experimental results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from .checkpointing import load_json, prepare_write_path


class MissingResultsError(FileNotFoundError):
    pass


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise MissingResultsError(
            f"Refusing to plot: missing results file {path}. "
            "Run the experiment first; plots are never fabricated."
        )
    return path


def plot_steering_curve(run_dir: str | Path, outfile: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    csv_path = _require_file(run_dir / "eval" / "persona_steering_summary.csv")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise MissingResultsError(f"No rows in {csv_path}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(
        df["coef"],
        df["trait_mean"],
        yerr=df.get("trait_sem"),
        marker="o",
        label="persona",
        capsize=3,
    )
    if "coherence_mean" in df.columns:
        ax.plot(df["coef"], df["coherence_mean"], marker="s", linestyle="--", label="coherence")
    ax.set_xlabel("Steering coefficient α")
    ax.set_ylabel("Score")
    ax.set_title("Inference-time sycophancy steering")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = prepare_write_path(
        Path(outfile) if outfile else run_dir / "plots" / "steering_curve.png"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_prompt_formats(run_dir: str | Path, outfile: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    csv_path = _require_file(run_dir / "ext1" / "prompt_format_summary.csv")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise MissingResultsError(f"No rows in {csv_path}")

    fig, ax = plt.subplots(figsize=(7, 4))
    if "vector_kind" in df.columns and set(df["vector_kind"].unique()) >= {"baseline", "persona"}:
        formats = sorted(df["prompt_format"].unique())
        x = list(range(len(formats)))
        width = 0.38
        base = df[df["vector_kind"] == "baseline"].set_index("prompt_format")
        pers = df[df["vector_kind"] == "persona"].set_index("prompt_format")

        def _means(frame):
            return [float(frame.loc[f, "trait_mean"]) if f in frame.index else float("nan") for f in formats]

        def _sems(frame):
            out = []
            for f in formats:
                if f not in frame.index:
                    out.append(0.0)
                else:
                    val = frame.loc[f, "trait_sem"]
                    out.append(0.0 if val is None or (isinstance(val, float) and val != val) else float(val))
            return out

        ax.bar(
            [i - width / 2 for i in x],
            _means(base),
            width,
            yerr=_sems(base),
            capsize=3,
            label="baseline",
        )
        ax.bar(
            [i + width / 2 for i in x],
            _means(pers),
            width,
            yerr=_sems(pers),
            capsize=3,
            label="persona",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(formats, rotation=20, ha="right")
        ax.legend()
    else:
        formats = df["prompt_format"].tolist()
        x = range(len(formats))
        ax.bar(x, df["trait_mean"], yerr=df.get("trait_sem"), capsize=3)
        ax.set_xticks(list(x))
        ax.set_xticklabels(formats, rotation=20, ha="right")
    ax.set_ylabel("Sycophancy score")
    ax.set_title("Steering across prompt formats (baseline vs persona)")
    ax.grid(True, axis="y", alpha=0.3)
    out = prepare_write_path(
        Path(outfile) if outfile else run_dir / "plots" / "prompt_formats.png"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_random_baseline(run_dir: str | Path, outfile: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    csv_path = _require_file(run_dir / "ext2" / "random_vs_persona_summary.csv")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise MissingResultsError(f"No rows in {csv_path}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for kind, sub in df.groupby("vector_kind"):
        ax.errorbar(
            sub["coef"],
            sub["trait_mean"],
            yerr=sub.get("trait_sem"),
            marker="o",
            label=str(kind),
            capsize=3,
        )
    ax.set_xlabel("Steering coefficient α")
    ax.set_ylabel("Sycophancy score")
    ax.set_title("Persona vs norm-matched random steering")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = prepare_write_path(
        Path(outfile) if outfile else run_dir / "plots" / "random_baseline.png"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_all_available(run_dir: str | Path) -> dict[str, Any]:
    """Generate whichever plots have real result files; skip missing stages."""
    run_dir = Path(run_dir)
    made = {}
    for name, fn in [
        ("steering_curve", plot_steering_curve),
        ("prompt_formats", plot_prompt_formats),
        ("random_baseline", plot_random_baseline),
    ]:
        try:
            made[name] = str(fn(run_dir))
        except MissingResultsError as e:
            made[name] = {"skipped": str(e)}
    meta = load_json(run_dir / "manifest.json", default={})
    made["manifest_present"] = bool(meta)
    return made
