"""Composite quality measures (Hu & Loizou, 2008): CSIG, CBAK, COVL, and SSNR.

The VoiceBank+DEMAND literature reports these beside wide-band PESQ and STOI.
Written here from the published definitions, vectorised over frames:

* LLR -- log-likelihood ratio of LPC models (order 16 at 16 kHz, 10 below 10 kHz);
* WSS -- Klatt's (1982) weighted spectral slope over 25 Gaussian critical bands
  (Kmax 20, Klocmax 1), normalised by the sum of the weights;
* SSNR -- segmental SNR, each frame clipped to [-10, 35] dB;
* all on 30 ms Hann frames with a 7.5 ms hop; LLR and WSS average the best 95 %
  of the frames; the PESQ term is wide-band MOS-LQO (P.862.2); each composite is
  clipped to [1, 5]:

  CSIG = 3.093 - 1.029 LLR + 0.603 PESQ - 0.009 WSS
  CBAK = 1.634 + 0.478 PESQ - 0.007 WSS + 0.063 SSNR
  COVL = 1.594 + 0.805 PESQ - 0.512 LLR - 0.007 WSS

Frame counts, the Hann window ``0.5 (1 - cos(2 pi n / (N + 1)))`` and the peak
search follow Loizou's composite.m as the common VB-DMD evaluation scripts carry
it (e.g. CMGAN's ``compute_metrics.py``). One scale matters: the reference WSS
divides each frame by 32768, i.e. it expects 16-bit sample values. Fed float
audio in [-1, 1] it divides twice, the critical-band energies sink towards its
1e-10 floor and WSS comes out too small (18.2 instead of 34.2 on the Noisy
VoiceBank+DEMAND test set), which lifts CSIG / CBAK / COVL by about 0.1. Here
WSS takes the float samples as they are -- the reference on 16-bit input -- and
the Noisy row comes out 3.334 / 2.441 / 2.624 against the published 3.35 / 2.44
/ 2.63 (wide-band PESQ 1.967 and SSNR 1.680 match too). Not in kudio yet.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

#: fraction of frames (the best ones) that LLR and WSS average over
ALPHA = 0.95
_EPS = np.spacing(1)

#: Klatt's critical bands: centre frequencies and bandwidths (Hz)
_CENT = np.array([50.0, 120.0, 190.0, 260.0, 330.0, 400.0, 470.0, 540.0, 617.372, 703.378,
                  798.717, 904.128, 1020.38, 1148.30, 1288.72, 1442.54, 1610.70, 1794.16,
                  1993.93, 2211.08, 2446.71, 2701.97, 2978.04, 3276.17, 3597.63])
_BAND = np.array([70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 77.3724, 86.0056, 95.3398,
                  105.411, 116.256, 127.914, 140.423, 153.823, 168.154, 183.457, 199.776,
                  217.153, 235.631, 255.255, 276.072, 298.126, 321.465, 346.136])


def _setup(sr: int):
    win = int(round(30 * sr / 1000))
    return win, win // 4, 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, win + 1) / (win + 1)))


def _frames(x: np.ndarray, win: int, hop: int, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, win)[::hop][:n]


def _n_frames(length: int, win: int, hop: int) -> int:
    return int(length / hop - win / hop)


def segmental_snr(ref: np.ndarray, deg: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame segmental SNR (dB), clipped to [-10, 35]."""
    win, hop, w = _setup(sr)
    n = _n_frames(len(ref), win, hop)
    c, p = _frames(ref, win, hop, n) * w, _frames(deg, win, hop, n) * w
    sig, noise = (c ** 2).sum(1), ((c - p) ** 2).sum(1)
    return np.clip(10 * np.log10(sig / (noise + _EPS) + _EPS), -10.0, 35.0)


def _lpc(frames: np.ndarray, order: int):
    """Autocorrelation lags ``(n, order + 1)`` and LPC polynomials ``[1, -a]``."""
    n, length = frames.shape
    r = np.stack([(frames[:, :length - k] * frames[:, k:]).sum(1) for k in range(order + 1)], 1)
    a = np.zeros((n, order))
    e = r[:, 0].copy()
    for i in range(order):
        acc = (a[:, :i] * r[:, i:0:-1]).sum(1) if i else 0.0
        k = (r[:, i + 1] - acc) / e
        prev = a[:, :i].copy()
        a[:, i] = k
        if i:
            a[:, :i] = prev - k[:, None] * prev[:, ::-1]
        e = (1 - k * k) * e
    return r, np.concatenate([np.ones((n, 1)), -a], 1)


def llr(ref: np.ndarray, deg: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame log-likelihood ratio of the degraded LPC model under the clean one."""
    win, hop, w = _setup(sr)
    order = 10 if sr < 10000 else 16
    n = int((len(ref) - win) / hop)
    r_c, a_c = _lpc(_frames(ref, win, hop, n) * w, order)
    _, a_p = _lpc(_frames(deg, win, hop, n) * w, order)
    lag = np.abs(np.arange(order + 1)[:, None] - np.arange(order + 1)[None, :])
    toe = r_c[:, lag]                                       # (n, order+1, order+1)
    num = np.einsum("ni,nij,nj->n", a_p, toe, a_p)
    den = np.einsum("ni,nij,nj->n", a_c, toe, a_c)
    return np.log(num / den)


def _critical_filters(sr: int, half: int) -> np.ndarray:
    top = sr / 2
    j = np.arange(half)
    f0, bw = _CENT / top * half, _BAND / top * half
    filt = np.exp(-11 * ((j[None, :] - np.floor(f0)[:, None]) / bw[:, None]) ** 2
                  + (np.log(_BAND[0]) - np.log(_BAND))[:, None])
    return np.where(filt > math.exp(-30.0 / (2.0 * 2.303)), filt, 0.0)


def _peaks(energy: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Energy of the spectral peak each band's slope points to (composite.m's search).

    A rising slope searches right until the slope stops rising, a falling one
    left until it rises; the reference then reads the band one short of the
    stopping point on the right (``n - 1``) and one past it on the left
    (``n + 1``), which is kept as is so the numbers match the literature.
    """
    nb = slope.shape[1]
    up = slope > 0
    stop_r = np.full(slope.shape, nb)                       # first j >= i with slope <= 0
    stop_l = np.full(slope.shape, -1)                       # last j <= i with slope > 0
    nxt = np.full(slope.shape[0], nb)
    for i in range(nb - 1, -1, -1):
        nxt = np.where(~up[:, i], i, nxt)
        stop_r[:, i] = nxt
    prv = np.full(slope.shape[0], -1)
    for i in range(nb):
        prv = np.where(up[:, i], i, prv)
        stop_l[:, i] = prv
    idx = np.where(up, np.minimum(stop_r, nb) - 1, stop_l + 1)
    return np.take_along_axis(energy, idx, 1)


def wss(ref: np.ndarray, deg: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame weighted spectral slope distance."""
    win, hop, w = _setup(sr)
    n = _n_frames(len(ref), win, hop)
    n_fft = int(2 ** np.ceil(np.log2(2 * win)))
    half = n_fft // 2
    filt = _critical_filters(sr, half)
    out = []
    for x in (ref, deg):
        # float samples in [-1, 1] are the reference's int16 samples / 32768
        spec = np.abs(np.fft.fft(_frames(x, win, hop, n) * w, n_fft, axis=1)) ** 2
        out.append(10 * np.log10(np.maximum(spec[:, :half] @ filt.T, 1e-10)))
    e_c, e_p = out
    s_c, s_p = np.diff(e_c, axis=1), np.diff(e_p, axis=1)
    pk_c, pk_p = _peaks(e_c, s_c), _peaks(e_p, s_p)
    nb = s_c.shape[1]
    w_c = 20.0 / (20.0 + e_c.max(1, keepdims=True) - e_c[:, :nb]) * \
        (1.0 / (1.0 + pk_c - e_c[:, :nb]))
    w_p = 20.0 / (20.0 + e_p.max(1, keepdims=True) - e_p[:, :nb]) * \
        (1.0 / (1.0 + pk_p - e_p[:, :nb]))
    weight = (w_c + w_p) / 2
    return (weight * (s_c - s_p) ** 2).sum(1) / weight.sum(1)


def _best_mean(values: np.ndarray) -> float:
    v = np.sort(values)
    return float(np.mean(v[:round(len(v) * ALPHA)]))


def composite(ref: np.ndarray, deg: np.ndarray, sr: int,
              pesq_wb: Optional[float] = None) -> Dict[str, float]:
    """``{csig, cbak, covl, ssnr, llr, wss}`` of one pair.

    *pesq_wb* (wide-band MOS-LQO) is computed when not given. Unequal lengths
    are cut to the shorter one, with a tiny offset as in the reference script.
    """
    ref = np.asarray(ref, dtype=np.float64)
    deg = np.asarray(deg, dtype=np.float64)
    if len(ref) != len(deg):
        m = min(len(ref), len(deg))
        ref, deg = ref[:m] + _EPS, deg[:m] + _EPS
    if pesq_wb is None:
        import kudio
        pesq_wb = float(kudio.pesq(ref, deg, sr, mode="wb", scale="lqo"))
    w = _best_mean(wss(ref, deg, sr))
    l = _best_mean(llr(ref, deg, sr))
    s = float(np.mean(segmental_snr(ref, deg, sr)))
    clip = lambda v: float(np.clip(v, 1.0, 5.0))            # noqa: E731 - NaN stays NaN
    return {"csig": clip(3.093 - 1.029 * l + 0.603 * pesq_wb - 0.009 * w),
            "cbak": clip(1.634 + 0.478 * pesq_wb - 0.007 * w + 0.063 * s),
            "covl": clip(1.594 + 0.805 * pesq_wb - 0.512 * l - 0.007 * w),
            "ssnr": s, "llr": l, "wss": w}
