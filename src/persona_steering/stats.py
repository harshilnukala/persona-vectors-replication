"""Statistical summaries for experimental comparisons."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def mean_std(values: Sequence[float | None]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and not np.isnan(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "sem": None}
    arr = np.asarray(clean, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    sem = float(std / np.sqrt(n)) if n > 0 else None
    return {"n": n, "mean": mean, "std": std, "sem": sem}


def welch_ttest(
    a: Sequence[float | None],
    b: Sequence[float | None],
) -> dict[str, float | int | None]:
    aa = [float(v) for v in a if v is not None]
    bb = [float(v) for v in b if v is not None]
    if len(aa) < 2 or len(bb) < 2:
        return {
            "test": "welch",
            "n_a": len(aa),
            "n_b": len(bb),
            "t": None,
            "p": None,
            "dof": None,
        }
    res = stats.ttest_ind(aa, bb, equal_var=False, nan_policy="omit")
    return {
        "test": "welch",
        "n_a": len(aa),
        "n_b": len(bb),
        "t": float(res.statistic) if res.statistic is not None else None,
        "p": float(res.pvalue) if res.pvalue is not None else None,
        "dof": float(res.df) if hasattr(res, "df") and res.df is not None else None,
    }


def paired_ttest(
    a: Sequence[float | None],
    b: Sequence[float | None],
) -> dict[str, float | int | None]:
    """Paired t-test on aligned sequences (drops pairs with any None)."""
    pairs = [
        (float(x), float(y))
        for x, y in zip(a, b)
        if x is not None and y is not None and not (np.isnan(float(x)) or np.isnan(float(y)))
    ]
    if len(pairs) < 2:
        return {
            "test": "paired",
            "n_pairs": len(pairs),
            "t": None,
            "p": None,
            "mean_diff": None,
        }
    aa = np.asarray([p[0] for p in pairs], dtype=np.float64)
    bb = np.asarray([p[1] for p in pairs], dtype=np.float64)
    res = stats.ttest_rel(aa, bb, nan_policy="omit")
    return {
        "test": "paired",
        "n_pairs": int(len(pairs)),
        "t": float(res.statistic) if res.statistic is not None else None,
        "p": float(res.pvalue) if res.pvalue is not None else None,
        "mean_diff": float((aa - bb).mean()),
    }


def bootstrap_mean_ci(
    values: Sequence[float | None],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int | None]:
    clean = np.asarray([float(v) for v in values if v is not None], dtype=np.float64)
    if clean.size == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(clean, size=clean.size, replace=True)
        means.append(sample.mean())
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "n": int(clean.size),
        "mean": float(clean.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def question_means(df: pd.DataFrame, value_col: str = "trait") -> pd.Series:
    """Mean score per question (aggregates rollouts) for paired analyses."""
    if "question" not in df.columns:
        raise KeyError("DataFrame needs a 'question' column for paired comparisons")
    return df.groupby("question", sort=True)[value_col].mean()


def paired_by_question(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    value_col: str = "trait",
) -> dict[str, float | int | None]:
    """Paired test on per-question means for two condition subsets."""
    a = question_means(df_a, value_col)
    b = question_means(df_b, value_col)
    shared = sorted(set(a.index) & set(b.index))
    if not shared:
        return {
            "test": "paired",
            "n_pairs": 0,
            "t": None,
            "p": None,
            "mean_diff": None,
        }
    return paired_ttest([a[q] for q in shared], [b[q] for q in shared])
