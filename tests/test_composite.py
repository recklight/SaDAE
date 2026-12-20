"""CSIG / CBAK / COVL / SSNR (sadae.composite) against a frame-by-frame loop.

The loop below is a direct transcription of the definitions (as in composite.m);
the module computes the same thing vectorised. The published VoiceBank+DEMAND
Noisy row is checked separately on the real test set.
"""
import math
import unittest

import numpy as np

from sadae import composite as C


def _loop_wss(ref, deg, sr):
    win, hop, w = C._setup(sr)
    n = C._n_frames(len(ref), win, hop)
    n_fft = int(2 ** np.ceil(np.log2(2 * win)))
    half = n_fft // 2
    filt = C._critical_filters(sr, half)
    nc = len(C._CENT)
    out = []
    for f in range(n):
        e = []
        for x in (ref, deg):
            fr = x[f * hop:f * hop + win] * w        # float samples = int16 / 32768
            spec = np.abs(np.fft.fft(fr, n_fft)) ** 2
            e.append(10 * np.log10(np.maximum(filt @ spec[:half], 1e-10)))
        ec, ep = e
        sc, sp = ec[1:] - ec[:-1], ep[1:] - ep[:-1]
        peaks = []
        for en, sl in ((ec, sc), (ep, sp)):
            pk = np.empty(nc - 1)
            for i in range(nc - 1):
                if sl[i] > 0:
                    k = i
                    while k < nc - 1 and sl[k] > 0:
                        k += 1
                    pk[i] = en[k - 1]
                else:
                    k = i
                    while k >= 0 and sl[k] <= 0:
                        k -= 1
                    pk[i] = en[k + 1]
            peaks.append(pk)
        wc = 20 / (20 + ec.max() - ec[:-1]) * (1 / (1 + peaks[0] - ec[:-1]))
        wp = 20 / (20 + ep.max() - ep[:-1]) * (1 / (1 + peaks[1] - ep[:-1]))
        wt = (wc + wp) / 2
        out.append(np.dot(wt, (sc - sp) ** 2) / wt.sum())
    return np.array(out)


def _loop_llr(ref, deg, sr):
    win, hop, w = C._setup(sr)
    order = 16
    n = int((len(ref) - win) / hop)
    out = []
    for f in range(n):
        lp = []
        for x in (ref, deg):
            fr = x[f * hop:f * hop + win] * w
            r = np.array([np.dot(fr[:win - k], fr[k:]) for k in range(order + 1)])
            a, e = np.zeros(order), r[0]          # Levinson-Durbin
            for i in range(order):
                k = (r[i + 1] - np.dot(a[:i], r[i:0:-1])) / e
                a[:i] = a[:i] - k * a[:i][::-1]
                a[i] = k
                e *= 1 - k * k
            lp.append((r, np.concatenate([[1.0], -a])))
        (rc, ac), (_, ap) = lp
        t = rc[np.abs(np.arange(order + 1)[:, None] - np.arange(order + 1)[None, :])]
        out.append(math.log((ap @ t @ ap) / (ac @ t @ ac)))
    return np.array(out)


class CompositeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        t = np.arange(16000) / 16000
        # a voiced-ish signal with a moving formant, plus noise
        self.clean = 0.3 * np.sin(2 * np.pi * (150 + 50 * t) * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) \
            + 0.01 * rng.standard_normal(len(t))
        self.noisy = self.clean + 0.1 * rng.standard_normal(len(t))

    def test_wss_matches_the_frame_loop(self):
        np.testing.assert_allclose(C.wss(self.clean, self.noisy, 16000),
                                   _loop_wss(self.clean, self.noisy, 16000), rtol=1e-9)

    def test_llr_matches_the_frame_loop(self):
        np.testing.assert_allclose(C.llr(self.clean, self.noisy, 16000),
                                   _loop_llr(self.clean, self.noisy, 16000), rtol=1e-7, atol=1e-10)

    def test_identical_signals(self):
        self.assertTrue(np.allclose(C.wss(self.clean, self.clean, 16000), 0))
        self.assertTrue(np.allclose(C.llr(self.clean, self.clean, 16000), 0))
        self.assertTrue(np.all(C.segmental_snr(self.clean, self.clean, 16000) == 35.0))
        out = C.composite(self.clean, self.clean, 16000, pesq_wb=4.64)
        self.assertEqual((out["csig"], out["cbak"], out["covl"]), (5.0, 5.0, 5.0))

    def test_formulas_and_clipping(self):
        out = C.composite(self.clean, self.noisy, 16000, pesq_wb=2.0)
        l, w, s = out["llr"], out["wss"], out["ssnr"]
        self.assertAlmostEqual(out["csig"], float(np.clip(3.093 - 1.029 * l + 1.206 - 0.009 * w, 1, 5)))
        self.assertAlmostEqual(out["cbak"], float(np.clip(1.634 + 0.956 - 0.007 * w + 0.063 * s, 1, 5)))
        self.assertAlmostEqual(out["covl"], float(np.clip(1.594 + 1.61 - 0.512 * l - 0.007 * w, 1, 5)))
        self.assertTrue(math.isnan(C.composite(self.clean, self.noisy, 16000, pesq_wb=float("nan"))["csig"]))

    def test_llr_ignores_gain(self):
        np.testing.assert_allclose(C.llr(self.clean, 3 * self.noisy, 16000),
                                   C.llr(self.clean, self.noisy, 16000), rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
