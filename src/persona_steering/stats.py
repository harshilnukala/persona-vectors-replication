"""Simple statistical summaries for experimental comparisons."""

from __future__ import annotations

from typing import Sequence

import numpy as np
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
        return {"n_a": len(aa), "n_b": len(bb), "t": None, "p": None, "dof": None}
    res = stats.ttest_ind(aa, bb, equal_var=False, nan_policy="omit")
    return {
        "n_a": len(aa),
        "n_b": len(bb),
        "t": float(res.statistic) if res.statistic is not None else None,
        "p": float(res.pvalue) if res.pvalue is not None else None,
        "dof": float(res.df) if hasattr(res, "df") and res.df is not None else None,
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
