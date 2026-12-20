import unittest

import numpy as np

from sadae.probe import cross_val_predict, eta_squared, sentence_folds, speaker_folds


class FoldTest(unittest.TestCase):
    def setUp(self):
        self.talkers = [f"f{i}" for i in range(8)] + [f"m{i}" for i in range(16)]
        rows = [(s, f"sx{u}", n) for s in self.talkers for u in range(8) for n in range(4)]
        self.speaker = [r[0] for r in rows]
        self.utt = [r[1] for r in rows]

    def test_sentence_folds_hold_one_sentence_per_talker(self):
        folds = sentence_folds(self.speaker, self.utt)
        for k in range(8):
            sel = folds == k
            held = {(s, u) for s, u, f in zip(self.speaker, self.utt, sel) if f}
            self.assertEqual(sorted(s for s, _ in held), sorted(self.talkers))
        # every mixture of a sentence is in the same fold
        by_sentence = {}
        for s, u, k in zip(self.speaker, self.utt, folds):
            by_sentence.setdefault((s, u), set()).add(int(k))
        self.assertTrue(all(len(v) == 1 for v in by_sentence.values()))

    def test_speaker_folds_are_talker_disjoint_and_balanced(self):
        folds = speaker_folds(self.speaker)
        for k in range(8):
            held = {s for s, f in zip(self.speaker, folds) if f == k}
            self.assertEqual(sum(s.startswith("f") for s in held), 1)
            self.assertEqual(sum(s.startswith("m") for s in held), 2)


class EtaSquaredTest(unittest.TestCase):
    def test_pure_group_effect_and_noise(self):
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(4), 50)
        x = np.eye(4)[groups] * 10
        self.assertAlmostEqual(eta_squared(x, groups), 1.0)
        self.assertLess(eta_squared(rng.standard_normal((200, 3)), groups), 0.05)

    def test_crossed_factors_add_up(self):
        a, b = np.meshgrid(np.arange(3), np.arange(5), indexing="ij")
        a, b = a.ravel(), b.ravel()
        x = np.stack([a * 1.0, b * 2.0], 1)
        self.assertAlmostEqual(eta_squared(x, a) + eta_squared(x, b), 1.0)


class ProbeTest(unittest.TestCase):
    def test_separable_classes_are_found(self):
        rng = np.random.default_rng(1)
        y = np.repeat(np.array(["a", "b", "c"]), 40)
        x = rng.standard_normal((120, 5)) + 4 * np.eye(5)[np.repeat([0, 1, 2], 40)]
        folds = np.tile(np.arange(4), 30)
        self.assertGreater((cross_val_predict(x, y, folds) == y).mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
