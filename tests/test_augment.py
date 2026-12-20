import unittest

import torch

from sadae.augment import mask_windows


class MaskWindowsTest(unittest.TestCase):
    def test_off_returns_the_input(self):
        x = torch.randn(4, 3 * 5)
        self.assertIs(mask_windows(x, 3), x)

    def test_masks_one_band_and_one_run_per_window(self):
        torch.manual_seed(0)
        n_frames, bins = 11, 20
        x = torch.ones(2000, n_frames * bins)
        v = mask_windows(x, n_frames, freq_width=6, time_width=3).view(-1, n_frames, bins)
        zero = v == 0
        # a masked bin is masked in every frame, a masked frame in every bin
        freq = zero.all(1)
        time = zero.all(2)
        self.assertTrue(torch.equal(zero, freq[:, None, :] | time[:, :, None]))
        self.assertLessEqual(int(freq.sum(1).max()), 6)
        self.assertLessEqual(int(time.sum(1).max()), 3)
        # widths run from 0 to the maximum, and every position can be hit
        self.assertEqual(int(freq.sum(1).min()), 0)
        self.assertTrue(freq.any(0).all())
        self.assertTrue(time.any(0).all())
        # each band is contiguous
        f = freq.float()
        starts = ((f[:, 1:] - f[:, :-1]) == 1).sum(1) + f[:, 0]
        self.assertLessEqual(int(starts.max()), 1)

    def test_input_is_not_modified(self):
        x = torch.ones(8, 11 * 4)
        mask_windows(x, 11, freq_width=2, time_width=2)
        self.assertTrue(bool((x == 1).all()))


if __name__ == "__main__":
    unittest.main()
