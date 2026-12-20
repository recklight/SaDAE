"""VoiceBank+DEMAND preparation (sadae.vbd) on a tiny stand-in corpus."""
import json
import tempfile
import unittest
from pathlib import Path

import kudio
import numpy as np
import soundfile as sf

from sadae import vbd
from sadae.config import from_dict


def _write(path: Path, y: np.ndarray, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, sr, subtype="PCM_16")


class VbdTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        t = np.arange(48000) / 48000
        for split, names, snr in (("train", ["p226_001", "p226_002", "p287_005"], 10.0),
                                  ("test", ["p232_001", "p257_003"], 7.5)):
            clean_dir, noisy_dir = (root / "vbd" / f for f in vbd.FOLDERS[split])
            for k, name in enumerate(names):
                clean = 0.3 * np.sin(2 * np.pi * (200 + 40 * k) * t)
                # noise below 8 kHz, so going down to 16 kHz keeps its power (white
                # noise would lose two thirds of it and read ~4.8 dB higher in SNR)
                freqs = rng.uniform(300, 4000, 40)
                noise = np.sin(2 * np.pi * freqs[:, None] * t[None, :] + rng.uniform(0, 6.3, (40, 1))).sum(0)
                noise *= np.sqrt(np.mean(clean ** 2) / 10 ** (snr / 10) / np.mean(noise ** 2))
                _write(clean_dir / f"{name}.wav", clean)
                _write(noisy_dir / f"{name}.wav", np.clip(clean + noise, -1, 1))
        self.cfg = from_dict({"paths": {"vbd": str(root / "vbd"), "work": str(root / "work")},
                              "data": {"corpus": "vbd"}})
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_speaker_and_nominal_snr(self):
        self.assertEqual(vbd.speaker("x/p226_001.wav"), "p226")
        self.assertEqual(vbd.nominal_snr(11.9, "train"), 10.0)
        self.assertEqual(vbd.nominal_snr(16.0, "test"), 17.5)

    def test_prepare_writes_16k_pairs_manifests_and_noises(self):
        summary = vbd.prepare(self.cfg)
        work = self.root / "work"
        train = kudio.load_manifest(work / "manifests" / "train.json")
        test = kudio.load_manifest(work / "manifests" / "test.json")
        self.assertEqual((len(train), len(test)), (3, 2))
        self.assertEqual(summary["train"]["speakers"], ["p226", "p287"])
        self.assertEqual({p.snr_db for p in train}, {10.0})
        self.assertEqual({p.snr_db for p in test}, {7.5})
        clean, sr = kudio.file_load(train[0].clean)
        noisy, _ = kudio.file_load(train[0].noisy)
        self.assertEqual((sr, len(clean)), (16000, 16000))
        noise, _ = kudio.file_load(work / "noise" / "train" / Path(train[0].noisy).name)
        np.testing.assert_allclose(noise, noisy.astype(np.float64) - clean, atol=1e-6)
        self.assertFalse((work / "noise" / "test").exists())     # test noise is never written
        self.assertEqual(json.loads((work / "prepare.json").read_text())["corpus"], "vbd")

    def test_missing_folders(self):
        cfg = from_dict({"paths": {"vbd": str(self.root / "nowhere"), "work": str(self.root / "w")},
                         "data": {"corpus": "vbd"}})
        with self.assertRaises(FileNotFoundError):
            vbd.prepare(cfg, ["test"])


if __name__ == "__main__":
    unittest.main()
