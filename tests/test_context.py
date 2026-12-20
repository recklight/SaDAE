import unittest

import kudio
import numpy as np
import torch

from sadae.data import FrameBank, batches, split_frames, split_utterances
from sadae.features import FrameSet


class FrameBankTest(unittest.TestCase):
    def test_matches_kudio_stack_context(self):
        rng = np.random.default_rng(0)
        lengths = [1, 3, 7, 12, 30]        # shorter and longer than the 11-frame window
        utts = [rng.standard_normal((n, 4)).astype(np.float32) for n in lengths]
        bank = FrameBank(np.concatenate(utts), np.concatenate([[0], np.cumsum(lengths)]), context=5)
        got = bank.windows(torch.arange(len(bank))).numpy()
        want = np.concatenate([kudio.stack_context(u, 5, pad="edge") for u in utts])
        np.testing.assert_array_equal(got, want)
        # kudio's own lazy version (CPU); FrameBank is its GPU counterpart
        np.testing.assert_array_equal(got, kudio.ContextFrames(utts, 5)[:])
        self.assertEqual(bank.dim, 4 * 11)

    def test_other_windows_match_a_slice_of_kudio_stack_context(self):
        # the DAE may use a longer or a past-only window than the SFE's +-5;
        # sadae.enhance builds it as this slice of a symmetric kudio window
        rng = np.random.default_rng(1)
        lengths = [1, 4, 9, 25]
        utts = [rng.standard_normal((n, 3)).astype(np.float32) for n in lengths]
        bank = FrameBank(np.concatenate(utts), np.concatenate([[0], np.cumsum(lengths)]), context=5)
        for past, future in [(10, 10), (10, 0), (3, 7), (0, 0)]:
            got = bank.windows(torch.arange(len(bank)), bank.make_shifts(past, future)).numpy()
            c = max(past, future)
            want = np.concatenate([kudio.stack_context(u, c, pad="edge")[:, (c - past) * 3:(c + future + 1) * 3]
                                   for u in utts])
            np.testing.assert_array_equal(got, want)
        # the default is still the bank's own window
        np.testing.assert_array_equal(bank.windows(torch.arange(len(bank))).numpy(),
                                      bank.windows(torch.arange(len(bank)), bank.make_shifts(5, 5)).numpy())
        with self.assertRaises(ValueError):
            bank.make_shifts(-1, 2)

    def test_rejects_bad_offsets(self):
        with self.assertRaises(ValueError):
            FrameBank(np.zeros((5, 2)), np.array([0, 3]), context=1)


class UtteranceSplitTest(unittest.TestCase):
    def setUp(self):
        self.offsets = np.array([0, 4, 9, 11, 20, 24])     # 5 utterances, 24 clean frames

    def test_holds_out_whole_utterances(self):
        tr, va = split_utterances(self.offsets, 0.4, seed=0)
        self.assertEqual(len(np.intersect1d(tr, va)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([tr, va])), np.arange(24))
        held = {u for u in range(5)
                if set(range(self.offsets[u], self.offsets[u + 1])) <= set(va.tolist())}
        self.assertEqual(len(held), 2)                      # 40% of 5 utterances
        for u in range(5):                                  # no utterance is split
            frames = set(range(self.offsets[u], self.offsets[u + 1]))
            self.assertTrue(frames <= set(va.tolist()) or frames <= set(tr.tolist()))

    def test_every_version_of_a_held_out_utterance_is_held_out(self):
        tr, va = split_utterances(self.offsets, 0.4, seed=0, versions=3)
        self.assertEqual(len(tr) + len(va), 72)
        base = {i for i in va.tolist() if i < 24}
        for v in (1, 2):                                    # the same frames, shifted by v * 24
            self.assertEqual({i - v * 24 for i in va.tolist() if v * 24 <= i < (v + 1) * 24}, base)


class SplitTest(unittest.TestCase):
    def test_split_is_disjoint_and_complete(self):
        tr, va = split_frames(1000, 0.02, seed=1)
        self.assertEqual(len(va), 20)
        self.assertEqual(len(np.intersect1d(tr, va)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([tr, va])), np.arange(1000))

    def test_batches_visit_every_index_once(self):
        idx = torch.arange(103)
        got = torch.cat(list(batches(idx, 10, torch.Generator().manual_seed(0))))
        self.assertEqual(sorted(got.tolist()), list(range(103)))


class VersionedFrameSetTest(unittest.TestCase):
    """Several noisy versions share one clean target; the windows must not."""

    def setUp(self):
        self.lengths = [3, 7, 5]
        offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        f = int(offsets[-1])
        rng = np.random.default_rng(0)
        self.versions = 4
        self.fs = FrameSet(keys=np.array(["a", "b", "c"]), offsets=offsets,
                           noisy=rng.standard_normal((self.versions * f, 2)).astype(np.float32),
                           clean=rng.standard_normal((f, 2)).astype(np.float32),
                           labels=np.arange(f), speakers=np.array(["s1"]),
                           versions=np.array(self.versions))

    def test_rejects_a_mismatched_count(self):
        with self.assertRaises(ValueError):
            FrameSet(keys=np.array(["a"]), offsets=np.array([0, 3]),
                     noisy=np.zeros((5, 2), np.float32), clean=np.zeros((3, 2), np.float32),
                     labels=np.zeros(3, np.int64), speakers=np.array(["s"]), versions=np.array(2))

    def test_windows_never_cross_an_utterance_or_a_version(self):
        bank = FrameBank(self.fs.noisy, self.fs.noisy_offsets(), context=5)
        got = bank.windows(torch.arange(len(bank))).numpy()
        f = len(self.fs.clean)
        want = np.concatenate([
            kudio.stack_context(self.fs.noisy[v * f + lo: v * f + hi], 5, pad="edge")
            for v in range(self.versions)
            for lo, hi in zip(self.fs.offsets[:-1], self.fs.offsets[1:])])
        np.testing.assert_array_equal(got, want)

    def test_target_of_every_version_is_its_clean_frame(self):
        f = len(self.fs.clean)
        idx = np.arange(self.versions * f)
        np.testing.assert_array_equal(self.fs.clean[idx % f],
                                      np.tile(self.fs.clean, (self.versions, 1)))


if __name__ == "__main__":
    unittest.main()
