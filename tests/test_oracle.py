import unittest

import numpy as np

from sadae.config import Config
from sadae.features import logspec
from sadae.oracle import Oracle


class OracleTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        t = np.arange(16000) / 16000
        self.clean = (0.1 * np.sin(2 * np.pi * 440 * t) * (1 + np.sin(2 * np.pi * 3 * t))
                      ).astype(np.float32)
        self.noisy = (self.clean + 0.03 * rng.standard_normal(len(t))).astype(np.float32)
        self.cfg = Config()

    def test_mask_never_amplifies(self):
        o = Oracle(self.cfg, "oracle_mask")
        y = logspec(o.stft, self.noisy)
        target = o.target(self.noisy, self.clean)
        self.assertTrue(np.all(target <= y))
        self.assertTrue(np.all(target <= logspec(o.stft, self.clean)))

    def test_lps_of_clean_input_gives_clean(self):
        # clean magnitude with its own phase: the inverse STFT returns the signal
        out = Oracle(self.cfg, "oracle_lps")(self.clean, self.clean)
        self.assertEqual(out.shape, self.clean.shape)
        np.testing.assert_allclose(out, self.clean, atol=1e-4)

    def test_mask_is_closer_to_clean_than_noisy(self):
        out = Oracle(self.cfg, "oracle_mask")(self.noisy, self.clean)
        self.assertEqual(out.shape, self.noisy.shape)
        err = lambda x: np.mean((x - self.clean) ** 2)
        self.assertLess(err(out), err(self.noisy))

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            Oracle(self.cfg, "oracle_phase")


if __name__ == "__main__":
    unittest.main()
