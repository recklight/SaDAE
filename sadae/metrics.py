"""Per-utterance metrics, all through :func:`kudio.score` (kudio >= 3.7).

PESQ is the paper's: raw narrow-band ITU-T P.862 (``pesq_mode='nb'``,
``pesq_scale='raw'``), the score ``pesq.exe +16000`` printed for the original
results. SDI is ``sum((x - x^)^2) / sum(x^2)``, as compute_sdi.m.

Beside the paper's three: segmental SNR, SI-SDR, ESTOI (extended STOI), and
``pesq_wb``, wide-band PESQ (ITU-T P.862.2), which has no raw score and is
reported as MOS-LQO.

On request (not in :data:`METRICS`): the VoiceBank+DEMAND table's composite
measures ``csig``, ``cbak``, ``covl`` and its segmental SNR ``ssnr``
(:mod:`sadae.composite`); :data:`VB_METRICS` is that table's set.
"""
from __future__ import annotations

import importlib.util
import logging
from typing import Dict, Sequence

import kudio
import numpy as np

log = logging.getLogger(__name__)

#: metric names as kudio.score takes them; pesq / stoi / sdi are the paper's
METRICS = ("pesq", "stoi", "sdi", "segsnr", "si_sdr", "estoi", "pesq_wb")
#: the VoiceBank+DEMAND table: wide-band PESQ, the composite measures, SSNR, STOI
VB_METRICS = ("pesq_wb", "csig", "cbak", "covl", "ssnr", "stoi")
#: the ones that need the ``pesq`` package (the composite measures include wide-band PESQ)
_PESQ = ("pesq", "pesq_wb")
_COMPOSITE = ("csig", "cbak", "covl", "ssnr")


def available(metrics: Sequence[str] = METRICS) -> tuple:
    """*metrics* without PESQ when the ``pesq`` package is missing."""
    if any(m in metrics for m in _PESQ + _COMPOSITE[:3]) and importlib.util.find_spec("pesq") is None:
        log.warning("the `pesq` package is not installed; PESQ and CSIG/CBAK/COVL are skipped")
        return tuple(m for m in metrics if m not in _PESQ + _COMPOSITE[:3])
    return tuple(metrics)


def score(ref: np.ndarray, deg: np.ndarray, sr: int,
          metrics: Sequence[str] = METRICS) -> Dict[str, float]:
    """``{metric: value}`` for one (clean reference, degraded / enhanced) pair.

    PESQ's C library rejects some inputs outright (e.g. no utterance found);
    that file then gets PESQ = NaN instead of stopping a 7,000-file evaluation.
    """
    out = {}
    want_comp = [m for m in metrics if m in _COMPOSITE]
    if "pesq_wb" in metrics or any(m != "ssnr" for m in want_comp):
        out["pesq_wb"] = _pesq(ref, deg, sr, mode="wb", scale="lqo")
    if "pesq" in metrics:
        out["pesq"] = _pesq(ref, deg, sr, mode="nb", scale="raw")
    if want_comp:
        from sadae.composite import composite
        wb = out.get("pesq_wb", float("nan"))
        out.update({k: v for k, v in composite(ref, deg, sr, pesq_wb=wb).items() if k in want_comp})
    rest = [m for m in metrics if m not in _PESQ + _COMPOSITE]
    if rest:
        out.update(kudio.score(ref, deg, sr, rest))
    return {m: out[m] for m in metrics}


def _pesq(ref: np.ndarray, deg: np.ndarray, sr: int, mode: str, scale: str) -> float:
    try:
        return float(kudio.pesq(ref, deg, sr, mode=mode, scale=scale))
    except Exception as e:  # noqa: BLE001 - the pesq package raises its own types
        log.warning("PESQ (%s) failed (%s: %s); recorded as NaN", mode, type(e).__name__, e)
        return float("nan")
