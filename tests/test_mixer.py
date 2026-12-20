import unittest

import kudio
import numpy as np
import torch

from sadae.mixer import Mixer

SR = 16000


def _speechlike(rng, n):
    t = np.arange(n) / SR
    f0 = rng.uniform(90, 250)
    voiced = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6)) / h for h in range(1, 20))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 5) * t) ** 2
    return (0.05 * voiced * envelope + 0.003 * rng.normal(size=n) + 0.01).astype(np.float32)


def _reference(clean, noise, snr, start):
    """kudio.Synthesizer's mixing rule for one given crop."""
    n = len(clean)
    seg = np.tile(noise, n // len(noise) + 1)[:n] if len(noise) < n else noise[start:start + n]
    seg = seg.astype(np.float64) - np.mean(seg)
    var = np.mean(clean.astype(np.float64) ** 2) / 10 ** (snr / 10)
    return clean + np.sqrt(var) * seg / np.std(seg)


class MixerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.clean = [_speechlike(rng, n) for n in (8000, 12345, 20000, 4097, 31000)]
        cls.noises = [(rng.normal(size=40000) * 0.2 + 0.05).astype(np.float32),
                      np.cumsum(rng.normal(size=25000)).astype(np.float32) * 0.01,
                      (rng.normal(size=6000) * 0.1).astype(np.float32)]   # shorter than some
        cls.stft = kudio.STFT(sr=SR, n_fft=512, hop_length=256, window="hamming")
        frames = np.concatenate([cls.stft.forward(c) for c in cls.clean])
        cls.std = kudio.Standardizer().fit(frames)
        cls.rows = np.concatenate([[0], np.cumsum([cls.stft.n_frames(len(c)) for c in cls.clean])])
        cls.mixer = Mixer(cls.clean, cls.rows[:-1], cls.noises, [-5, 0, 7], cls.stft, cls.std,
                          "cpu", group=2)
        cls.draws = {"noise": torch.tensor([0, 1, 2, 0, 2]),
                     "snr": torch.tensor([-5.0, 0.0, 7.0, 7.0, -5.0], dtype=torch.float64),
                     "start": torch.tensor([100, 9000, 0, 35000, 0])}

    def test_mixtures_follow_the_synthesizer(self):
        got = self.mixer.waveforms(range(5), self.draws)
        for i, (c, m) in enumerate(zip(self.clean, got)):
            d = self.draws
            ref = _reference(c, self.noises[int(d["noise"][i])], float(d["snr"][i]), int(d["start"][i]))
            np.testing.assert_allclose(m, ref, atol=1e-5, rtol=1e-5)
            self.assertAlmostEqual(kudio.snr(c, m), float(d["snr"][i]), places=3)

    def test_frames_match_kudio_features(self):
        out = torch.zeros(int(self.rows[-1]), 257)
        self.mixer.mix_into(out, self.draws)
        for i, c in enumerate(self.clean):
            d = self.draws
            ref = _reference(c, self.noises[int(d["noise"][i])], float(d["snr"][i]), int(d["start"][i]))
            expect = self.std.transform(self.stft.forward(ref.astype(np.float32)))
            got = out[self.rows[i]:self.rows[i + 1]].numpy()
            self.assertEqual(got.shape, expect.shape)
            np.testing.assert_allclose(got, expect, atol=2e-3)

    def test_draws_stay_in_range(self):
        g = torch.Generator().manual_seed(3)
        for _ in range(20):
            d = self.mixer.draw(g)
            span = np.maximum(np.array([len(self.noises[k]) for k in d["noise"]])
                              - np.array([len(c) for c in self.clean]), 0) + 1
            self.assertTrue(np.all(d["start"].numpy() < span))
            self.assertTrue(set(d["snr"].tolist()) <= {-5.0, 0.0, 7.0})


if __name__ == "__main__":
    unittest.main()
