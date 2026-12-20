"""Pairing rules of the speaker-feature swap test and the bootstrap statistics."""
import unittest

import numpy as np
import pandas as pd

from sadae import stats
from sadae.swap import CONDITIONS, Item, source, stratified


def grid():
    """2 female + 2 male talkers x 3 sentences x 2 noises x 2 SNRs."""
    items = []
    for spk in ("fabc0", "fdef0", "mghi0", "mjkl0"):
        for u in ("sa1", "si2", "sx3"):
            for noise in ("babble", "street"):
                for snr in (-5.0, 5.0):
                    items.append(Item(spk, u, noise, snr, f"n/{spk}/{u}_{noise}_{snr}.wav",
                                      f"c/{spk}/{u}.wav"))
    return items


class SourceTest(unittest.TestCase):
    def setUp(self):
        self.items = grid()

    def test_every_condition_follows_its_rule(self):
        for i, t in enumerate(self.items):
            for c in CONDITIONS:
                kind, j = source(self.items, i, c)
                if c == "self":
                    self.assertEqual((kind, j), ("noisy", i))
                    continue
                if c == "clean":
                    self.assertEqual((kind, j), ("clean", i))
                    continue
                if c == "train_mean":
                    self.assertEqual((kind, j), ("mean", None))
                    continue
                s = self.items[j]
                if c == "enroll_clean":                        # another sentence, clean
                    self.assertEqual(kind, "clean")
                    self.assertEqual(s.speaker, t.speaker)
                    self.assertNotEqual(s.utt, t.utt)
                    continue
                self.assertEqual(kind, "noisy")
                self.assertNotEqual(j, i)                       # never the target mixture
                self.assertNotEqual(s.noisy, t.noisy)
                if c == "utt_other_mix":
                    self.assertEqual((s.speaker, s.utt), (t.speaker, t.utt))
                    self.assertNotEqual(s.noise, t.noise)
                    self.assertNotEqual(s.snr, t.snr)
                elif c.startswith("spk_"):
                    self.assertEqual(s.speaker, t.speaker)
                    self.assertNotEqual(s.utt, t.utt)           # another sentence
                    self.assertEqual(s.snr, t.snr)
                    self.assertEqual(s.noise == t.noise, c == "spk_other_utt")
                else:
                    self.assertNotEqual(s.speaker, t.speaker)
                    self.assertEqual((s.noise, s.snr), (t.noise, t.snr))
                    self.assertEqual(s.gender == t.gender, c == "other_same_gender")

    def test_pairing_is_fixed_by_the_seed(self):
        a = [source(self.items, i, "other_same_gender", seed=7) for i in range(len(self.items))]
        b = [source(self.items, i, "other_same_gender", seed=7) for i in range(len(self.items))]
        c = [source(self.items, i, "other_same_gender", seed=8) for i in range(len(self.items))]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_existing_pairings_unchanged_by_new_conditions(self):
        # a condition's pairing is seeded by its index in CONDITIONS
        self.assertEqual(CONDITIONS[:8], ("self", "clean", "utt_other_mix", "spk_other_utt",
                                          "spk_other_utt_noise", "other_same_gender",
                                          "other_cross_gender", "train_mean"))

    def test_enrolment_sentences_equally_likely(self):
        # one candidate per sentence, not per mixture
        picks = {self.items[source(self.items, 0, "enroll_clean", seed=s)[1]].utt
                 for s in range(40)}
        self.assertEqual(picks, {"si2", "sx3"})

    def test_unknown_condition(self):
        with self.assertRaises(ValueError):
            source(self.items, 0, "nobody")

    def test_stratified_subset_keeps_every_cell(self):
        keep = stratified(self.items, 0.34, seed=1)
        cells = {(self.items[j].speaker, self.items[j].noise, self.items[j].snr) for j in keep}
        self.assertEqual(len(cells), 4 * 2 * 2)
        self.assertEqual(len(keep), 16)                            # one of three sentences per cell
        self.assertEqual(stratified(self.items, 1.0), list(range(len(self.items))))


class StatsTest(unittest.TestCase):
    def test_paired_diff_interval_brackets_the_mean(self):
        rng = np.random.default_rng(0)
        talker = pd.Series(np.repeat(np.arange(20), 30))
        diff = pd.Series(0.05 + 0.02 * rng.standard_normal(600) + np.repeat(rng.normal(0, 0.01, 20), 30))
        m, lo, hi = stats.paired_diff(diff, talker)
        self.assertAlmostEqual(m, diff.mean())
        self.assertLess(lo, m)
        self.assertLess(m, hi)
        self.assertGreater(lo, 0)

    def test_constant_difference_has_no_spread(self):
        talker = pd.Series(np.repeat(np.arange(5), 4))
        m, lo, hi = stats.paired_diff(pd.Series(np.full(20, 0.1)), talker)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)

    def test_one_seed_is_the_talker_bootstrap(self):
        rng = np.random.default_rng(1)
        talker = pd.Series(np.repeat(np.arange(12), 8))
        diff = pd.Series(0.03 + 0.05 * rng.standard_normal(96))
        a = stats.paired_diff(diff, talker)
        b = stats.seed_talker_diff(diff.to_numpy()[None], talker)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=12)

    def test_seed_spread_widens_the_interval(self):
        rng = np.random.default_rng(2)
        talker = pd.Series(np.repeat(np.arange(24), 10))
        base = 0.01 + 0.03 * rng.standard_normal(240)
        d = np.stack([base + off for off in (0.03, -0.01, 0.005)])       # seed offsets
        m, lo, hi = stats.seed_talker_diff(d, talker)
        m0, lo0, hi0 = stats.paired_diff(pd.Series(d.mean(axis=0)), talker)
        self.assertAlmostEqual(m, m0)
        self.assertLess(lo, lo0)
        self.assertGreater(hi, hi0)

    def test_identical_seeds_add_no_spread(self):
        talker = pd.Series(np.repeat(np.arange(5), 4))
        m, lo, hi = stats.seed_talker_diff(np.full((3, 20), 0.1), talker)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)

    def test_contrast_of_two_groups(self):
        rng = np.random.default_rng(3)
        talker = pd.Series(np.repeat(np.arange(8), 6))
        da, db = 0.05 + 0.01 * rng.standard_normal((3, 48)), 0.02 + 0.01 * rng.standard_normal((2, 48))
        m, lo, hi = stats.seed_talker_diff([(1, da), (-1, db)], talker)
        self.assertAlmostEqual(m, da.mean() - db.mean())
        self.assertLess(lo, m)
        self.assertLess(m, hi)
        with self.assertRaises(ValueError):
            stats.seed_talker_diff(np.zeros((2, 47)), talker)

    def test_retention_of_half_the_gain(self):
        talker = pd.Series(np.repeat(np.arange(6), 5))
        den = pd.Series(np.linspace(0.05, 0.1, 30))
        r, lo, hi = stats.retention(den / 2, den, talker)
        self.assertAlmostEqual(r, 0.5)
        self.assertAlmostEqual(lo, 0.5)
        self.assertAlmostEqual(hi, 0.5)


if __name__ == "__main__":
    unittest.main()
