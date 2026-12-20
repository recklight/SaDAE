"""Paired comparisons of two systems scored on the same files, with a talker bootstrap.

Files of one talker are not independent (same voice, same sentences across the
noise x SNR grid), so confidence intervals resample *talkers*, not files: each
bootstrap draw picks talkers with replacement and weights their files by how
often the talker was drawn. ``seed_talker_diff`` also resamples the training seeds
of systems trained more than once.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

B = 2000


def _weights(n_talkers: int, n: int, seed: int) -> np.ndarray:
    """``(n, n_talkers)`` how often each talker is drawn in each of *n* resamples."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_talkers, size=(n, n_talkers))
    return np.stack([np.bincount(d, minlength=n_talkers) for d in draws])


def paired_diff(diff: pd.Series, talker: pd.Series, n: int = B, seed: int = 0,
                level: float = 0.95) -> Tuple[float, float, float]:
    """Mean of the per-file differences *diff* and its talker-bootstrap interval."""
    g = pd.DataFrame({"d": diff.to_numpy(), "t": talker.to_numpy()}).groupby("t")["d"]
    s, c = g.sum().to_numpy(), g.count().to_numpy()
    w = _weights(len(s), n, seed)
    boot = (w @ s) / (w @ c)
    a = (1 - level) / 2
    lo, hi = np.quantile(boot, [a, 1 - a])
    return float(diff.mean()), float(lo), float(hi)


def seed_talker_diff(terms: Union[np.ndarray, Sequence[Tuple[float, np.ndarray]]],
                     talker: pd.Series, n: int = B, seed: int = 0,
                     level: float = 0.95) -> Tuple[float, float, float]:
    """A seed-mean of per-file values and its interval from a bootstrap over seeds and talkers.

    *terms* is an ``(n_seeds, n_files)`` array, one row per training seed (e.g. the per-file
    SaDAE - DDAE of seed k, so the two stay paired within a seed), or a list of
    ``(coef, array)`` for a contrast of independently trained groups, e.g. the gain of one
    backbone minus that of another, ``[(1, D_a), (-1, D_b)]``. The statistic is
    ``sum_g coef_g * mean(array_g)``. Each resample draws the talkers with replacement, the
    same draw for every term (they are scored on the same files), and, independently for
    each term, its seeds with replacement. A term with one seed adds no seed variation, so
    with one seed this is ``paired_diff`` (the same talker draws). With three seeds the seed
    draw has only ten distinct outcomes and understates the seed variance by a third.
    """
    if isinstance(terms, np.ndarray):
        terms = [(1.0, terms)]
    codes, uniq = pd.factorize(pd.Series(np.asarray(talker)), sort=True)
    nt = len(uniq)
    w = _weights(nt, n, seed)                                   # (n, talkers)
    den = w @ np.bincount(codes, minlength=nt)
    est, boot = 0.0, np.zeros(n)
    for g, (coef, d) in enumerate(terms):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        if d.shape[1] != len(codes):
            raise ValueError("each row of a term must have one value per file")
        k = d.shape[0]
        s = np.stack([np.bincount(codes, weights=row, minlength=nt) for row in d])   # (k, talkers)
        u = np.ones((n, 1)) if k == 1 else _weights(k, n, seed + 1 + g) / k          # (n, k)
        boot += coef * ((u @ s) * w).sum(axis=1) / den
        est += coef * d.mean()
    a = (1 - level) / 2
    lo, hi = np.quantile(boot, [a, 1 - a])
    return float(est), float(lo), float(hi)


def retention(num: pd.Series, den: pd.Series, talker: pd.Series, n: int = B, seed: int = 0,
              level: float = 0.95) -> Tuple[float, float, float]:
    """``mean(num) / mean(den)`` and its talker-bootstrap interval.

    The share of a gain that survives a change, e.g. num = SaDAE with another
    talker's feature - DDAE, den = SaDAE with its own feature - DDAE.
    """
    df = pd.DataFrame({"n": num.to_numpy(), "d": den.to_numpy(), "t": talker.to_numpy()})
    g = df.groupby("t")
    sn, sd = g["n"].sum().to_numpy(), g["d"].sum().to_numpy()
    w = _weights(len(sn), n, seed)
    boot = (w @ sn) / (w @ sd)
    a = (1 - level) / 2
    lo, hi = np.quantile(boot, [a, 1 - a])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def compare(a: pd.DataFrame, b: pd.DataFrame, metric: str,
            talker_col: str = "speaker") -> Optional[Tuple[float, float, float]]:
    """``paired_diff`` of ``b - a`` on *metric*, matching rows by their index (file)."""
    if metric not in a or metric not in b:
        return None
    a, b = a.sort_index(), b.sort_index()
    if not a.index.equals(b.index):
        raise ValueError("the two systems were scored on different files")
    return paired_diff(b[metric] - a[metric], a[talker_col])
