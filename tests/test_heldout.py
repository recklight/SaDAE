import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from sadae import heldout


class ChooseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        lines = [";ID |SEX| SUBSET | MINUTES | NAME",
                 "1   | F | test-clean | 8.0 | A", "2   | M | test-clean | 8.0 | B",
                 "3   | M | train-clean-100 | 25.0 | C"]
        (self.root / "SPEAKERS.TXT").write_text("\n".join(lines), encoding="utf-8")
        for spk in ("1", "2"):
            d = self.root / "test-clean" / spk / "10"
            d.mkdir(parents=True)
            for k, sec in enumerate([1.0, 3.0, 4.0, 5.0, 11.0, 6.0, 2.5, 7.0, 8.0, 9.0, 9.5]):
                sf.write(str(d / f"{spk}-10-{k:04d}.flac"), np.zeros(int(sec * 16000)), 16000)

    def tearDown(self):
        self.tmp.cleanup()

    def test_talkers_reads_test_clean_only(self):
        self.assertEqual(heldout.talkers(self.root), {"1": "f", "2": "m"})

    def test_choose_respects_length_and_count_and_seed(self):
        a = heldout.choose(self.root, seed=1)
        self.assertEqual(len(a), 2 * heldout.PER_TALKER)
        for f in a:
            self.assertTrue(heldout.SECONDS[0] <= sf.info(str(f)).duration <= heldout.SECONDS[1])
        self.assertEqual(a, heldout.choose(self.root, seed=1))
        self.assertNotEqual(a, heldout.choose(self.root, seed=2))

    def test_too_few_utterances(self):
        for f in sorted((self.root / "test-clean" / "1" / "10").glob("*.flac"))[:5]:
            f.unlink()
        with self.assertRaises(RuntimeError):
            heldout.choose(self.root, seed=1)


if __name__ == "__main__":
    unittest.main()
