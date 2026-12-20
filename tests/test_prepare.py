"""What prepare relies on kudio.Synthesizer (>= 3.7) to do: take a file list,
mirror it below root=, write float, hit the requested SNR, and give 'reg' mode
every noise x SNR combination."""
import tempfile
import unittest
from pathlib import Path

import kudio
import numpy as np

from sadae.prepare import synthesize, verify

SR = 16000


def _write(path: Path, seconds: float, seed: int, level: float) -> None:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    y = level * (np.sin(2 * np.pi * (150 + 40 * seed) * t) + 0.3 * rng.standard_normal(len(t)))
    kudio.save_wave(path, y.astype(np.float32), SR, subtype="FLOAT")


class SynthesizeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root / "corpus"
        names = ["dr1/aaa0/si1", "dr1/aaa0/sx2", "dr1/bbb0/sx2", "dr2/ccc0/si3",
                 "dr2/ccc0/sx4", "dr2/ddd0/si5", "dr2/ddd0/sx6", "dr2/ddd0/sx7"]
        self.clean = [self.root / f"{n}.wav" for n in names]
        for i, path in enumerate(self.clean):
            _write(path, 0.5, i, 0.05)
        _write(self.root / "dr1" / "aaa0" / "sa1.wav", 0.5, 99, 0.05)   # not in the list
        self.noise = [root / "noise" / "hum.wav", root / "noise" / "hiss.wav"]
        for i, path in enumerate(self.noise):
            _write(path, 1.0, 10 + i, 2.0)          # loud enough to pass full scale
        self.out = root / "noisy"

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_input_mirrored_float_and_exact_snr(self):
        pairs = synthesize(self.clean, self.root, [str(n) for n in self.noise],
                           self.out, [-10, 0], "reg", seed=1)
        self.assertEqual(len(pairs), len(self.clean))
        self.assertEqual({Path(p.clean).name for p in pairs}, {c.name for c in self.clean})
        for p in pairs:   # same <dr>/<speaker> folder as its clean file
            self.assertEqual(Path(p.noisy).parent.relative_to(self.out),
                             Path(p.clean).parent.relative_to(self.root))
        # two speakers read sx2: both mixtures exist
        self.assertEqual(sum(Path(p.noisy).name.startswith("sx2_") for p in pairs), 2)
        check = verify(pairs)
        self.assertLess(check["max_snr_error_db"], 0.05)

    def test_reg_meets_every_combination(self):
        # 2 noises x 4 SNRs share a factor; kudio < 3.7 produced only 4 of the 8 pairs
        pairs = synthesize(self.clean, self.root, [str(n) for n in self.noise],
                           self.out, [-5, 0, 5, 10], "reg", seed=1)
        self.assertEqual(len({(p.noise, p.snr_db) for p in pairs}), 8)

    def test_reproducible(self):
        a = synthesize(self.clean[:2], self.root, [str(self.noise[0])], self.out / "a", [0], "reg", 7)
        b = synthesize(self.clean[:2], self.root, [str(self.noise[0])], self.out / "b", [0], "reg", 7)
        for pa, pb in zip(a, b):
            np.testing.assert_array_equal(kudio.file_load(pa.noisy)[0], kudio.file_load(pb.noisy)[0])


if __name__ == "__main__":
    unittest.main()
