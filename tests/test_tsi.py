import unittest
from pathlib import Path

import numpy as np

from sadae import timit
from sadae.tsi import RELATIONS, draw, gender, mix


def utt(split, speaker, u):
    return timit.Utterance(split, "dr1", speaker, u, Path(f"{split}/dr1/{speaker}/{u}.wav"))


class MixTest(unittest.TestCase):
    def test_sir_is_exact_and_dc_removed(self):
        rng = np.random.default_rng(0)
        t = rng.standard_normal(16000).astype(np.float32) * 0.1
        i = rng.standard_normal(16000) * 0.3 + 0.5            # strong DC offset
        for sir in (0, 5, 10):
            y = mix(t, i, sir).astype(np.float64)
            r = y - t
            self.assertAlmostEqual(r.mean(), 0.0, places=5)
            self.assertAlmostEqual(10 * np.log10(np.mean(t.astype(np.float64) ** 2) /
                                                 np.mean(r ** 2)), sir, places=3)

    def test_length_must_match(self):
        with self.assertRaises(ValueError):
            mix(np.zeros(10), np.ones(11), 0)


class DrawTest(unittest.TestCase):
    def setUp(self):
        self.targets = [utt("test", s, u) for s in ("fcore0", "mcore0") for u in ("si1", "sx2")]
        self.pool = [utt("test", s, u) for s in ("fa0", "fb0", "ma0", "mb0", "mc0")
                     for u in ("si3", "sx4", "sx5")]

    def test_gender_relations(self):
        plan = draw(self.targets, self.pool, seed=1)
        self.assertEqual(len(plan), len(self.targets) * len(RELATIONS))
        for d in plan:
            same = gender(d["speaker"]) == gender(d["target"].speaker)
            self.assertEqual(same, d["relation"] == "same")
            self.assertEqual({u.speaker for u in d["order"]}, {d["speaker"]})
            self.assertEqual(len(d["order"]), 3)              # all of the talker's sentences

    def test_seeded(self):
        a = [(d["speaker"], [u.utt for u in d["order"]], d["u"]) for d in draw(self.targets, self.pool, 1)]
        b = [(d["speaker"], [u.utt for u in d["order"]], d["u"]) for d in draw(self.targets, self.pool, 1)]
        c = [(d["speaker"], [u.utt for u in d["order"]], d["u"]) for d in draw(self.targets, self.pool, 2)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
