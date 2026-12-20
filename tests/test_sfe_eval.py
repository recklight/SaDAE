import unittest

import numpy as np

from sadae.data import held_out_utterances, split_utterances
from sadae.sfe_eval import _unit, eer, nearest_talker, pair_eer


class EerTest(unittest.TestCase):
    def test_separable_scores_have_zero_eer(self):
        self.assertEqual(eer(np.array([0.9, 0.8, 0.7]), np.array([0.1, 0.2, 0.3])), 0.0)

    def test_identical_distributions_are_near_half(self):
        rng = np.random.default_rng(0)
        self.assertAlmostEqual(eer(rng.normal(size=20000), rng.normal(size=20000)), 0.5, delta=0.02)

    def test_gaussian_eer_matches_theory(self):
        # targets N(1,1) vs non-targets N(-1,1): EER = Phi(-1) = 0.1587
        rng = np.random.default_rng(1)
        got = eer(rng.normal(1, 1, 50000), rng.normal(-1, 1, 50000))
        self.assertAlmostEqual(got, 0.1587, delta=0.005)


class NearestTalkerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.centres = rng.normal(size=(3, 8)) * 5
        self.spk = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]
        self.utt = [f"u{i}" for i in range(9)]
        self.e = _unit(np.repeat(self.centres, 3, axis=0) + rng.normal(size=(9, 8)) * 0.1)

    def test_clustered_talkers_are_found(self):
        self.assertEqual(nearest_talker(self.e, self.spk, self.utt, self.e, self.spk, self.utt), 1.0)
        self.assertEqual(pair_eer(self.e, self.spk), 0.0)

    def test_the_test_utterance_never_enrols(self):
        # talker 'd' has one utterance; leave-one-out leaves it no centroid of its own,
        # so it must not be found -- unlike when it enrols itself
        e = np.vstack([self.e, np.full((1, 8), 8 ** -0.5)])
        spk, utt = self.spk + ["d"], self.utt + ["only"]
        loo = nearest_talker(e, spk, utt, e, spk, utt)
        self.assertAlmostEqual(loo, 9 / 10)

    def test_enrolment_excludes_the_same_utterance_only(self):
        # a noisy copy is matched against clean enrolments of the other utterances
        noisy = self.e + 0.01
        acc = nearest_talker(_unit(noisy), self.spk, self.utt, self.e, self.spk, self.utt)
        self.assertEqual(acc, 1.0)


class HeldOutTest(unittest.TestCase):
    def test_matches_split_utterances(self):
        offsets = np.array([0, 3, 5, 9, 10, 14])
        held = held_out_utterances(5, 0.4, seed=7)
        _, va = split_utterances(offsets, 0.4, seed=7, versions=1)
        expect = np.concatenate([np.arange(offsets[u], offsets[u + 1]) for u in sorted(held)])
        np.testing.assert_array_equal(va, expect)


if __name__ == "__main__":
    unittest.main()
