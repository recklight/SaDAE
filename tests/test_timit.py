"""Checks against the real corpus; skipped when data/TIMIT is absent."""
import unittest
from pathlib import Path

from sadae import timit

ROOT = Path(__file__).resolve().parent.parent / "data" / "TIMIT"


@unittest.skipUnless(ROOT.is_dir(), "data/TIMIT not present")
class TimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utts = timit.scan(ROOT)

    def test_complete_corpus(self):
        self.assertEqual(len(self.utts), 6300)

    def test_paper_split(self):
        train, test = timit.training_set(self.utts), timit.core_test_set(self.utts)
        self.assertEqual((len(train), len({u.speaker for u in train})), (3696, 462))
        self.assertEqual((len(test), len({u.speaker for u in test})), (192, 24))

    def test_calibration_set_covers_every_training_speaker(self):
        sa = timit.calibration_set(self.utts)
        self.assertEqual(len(sa), 924)
        self.assertEqual({u.speaker for u in sa},
                         {u.speaker for u in timit.training_set(self.utts)})
        self.assertEqual({u.utt for u in sa}, {"sa1", "sa2"})

    def test_babble_pool_is_unseen(self):
        pool = {u.speaker for u in timit.babble_pool(self.utts)}
        self.assertEqual(len(pool), 144)
        self.assertFalse(pool & {u.speaker for u in timit.training_set(self.utts)})
        self.assertFalse(pool & timit.CORE_TEST_SPEAKERS)


if __name__ == "__main__":
    unittest.main()
