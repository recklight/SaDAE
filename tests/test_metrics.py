import importlib.util
import math
import unittest
from pathlib import Path

import kudio
import numpy as np

from sadae import metrics

TIMIT = Path(__file__).resolve().parent.parent / "data" / "TIMIT"


class ScoreTest(unittest.TestCase):
    def setUp(self):
        t = np.arange(16000) / 16000
        self.x = np.sin(2 * np.pi * 220 * t)

    def test_sdi_is_the_paper_definition(self):
        self.assertEqual(metrics.score(self.x, self.x, 16000, ["sdi"])["sdi"], 0.0)
        self.assertAlmostEqual(metrics.score(self.x, 0.5 * self.x, 16000, ["sdi"])["sdi"], 0.25)

    def test_keys(self):
        names = [m for m in metrics.available() if m != "pesq"]   # PESQ needs speech
        rng = np.random.default_rng(0)
        noisy = self.x + 0.1 * rng.standard_normal(len(self.x))
        self.assertEqual(set(metrics.score(self.x, noisy, 16000, names)), set(names))


@unittest.skipUnless(importlib.util.find_spec("pesq") and TIMIT.is_dir(),
                     "needs the pesq package and data/TIMIT")
class PesqTest(unittest.TestCase):
    def test_raw_score_is_p862_1_inverted(self):
        ref, sr = kudio.file_load(TIMIT / "test" / "dr1" / "felc0" / "si1386.wav")
        deg = kudio.add_noise_snr(ref, np.random.default_rng(1).standard_normal(len(ref)), 5, seed=1)
        raw = metrics.score(ref, deg, sr, ["pesq"])["pesq"]
        lqo = kudio.pesq(ref, deg, sr, mode="nb", scale="lqo")
        self.assertTrue(-0.5 <= raw <= 4.5)
        self.assertAlmostEqual(lqo, 0.999 + 4 / (1 + math.exp(-1.4945 * raw + 4.6607)), places=5)


if __name__ == "__main__":
    unittest.main()
