"""MP-SENet training loop (sadae.wave_train): runs, validates, and resumes."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from sadae import wave_train
from sadae.config import Config


def _pairs(cfg, limit=None):
    rng = np.random.default_rng(0)
    t = np.arange(9600) / 16000
    clean = [(0.3 * np.sin(2 * np.pi * (200 + 20 * i) * t)).astype(np.float32) for i in range(20)]
    noisy = [(c + 0.1 * rng.standard_normal(len(c))).astype(np.float32) for c in clean]
    return clean, noisy, [f"u{i:02d}" for i in range(20)]


class WaveTrainTest(unittest.TestCase):
    def _cfg(self, root):
        cfg = Config(name="wt")
        cfg.paths.runs = str(root)
        cfg.data.corpus = "vbd"
        cfg.train.device = "cpu"
        w = cfg.wave
        w.batch_size, w.groups, w.segment, w.val_fraction = 2, 2, 1600, 0.1
        w.val_every, w.best_from_epoch, w.pesq_workers = 3, 0, 0
        return cfg

    def test_trains_and_resumes(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(wave_train, "_load", _pairs):
            cfg = self._cfg(d)
            torch.manual_seed(0)
            wave_train.train(cfg, epochs=1)                 # 18 train utterances: 9 steps
            run = Path(d) / "wt"
            last = torch.load(run / "mpsenet_last.pt", weights_only=False)
            self.assertEqual(last["step"], 9)
            wave_train.train(cfg, epochs=2)                 # resumes at step 9, ends at 18
            with open(run / "mpsenet_log.csv", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([int(r["step"]) for r in rows], [3, 6, 9, 12, 15, 18])
            self.assertEqual([int(r["epoch"]) for r in rows], [1, 1, 1, 2, 2, 2])
            last = torch.load(run / "mpsenet_last.pt", weights_only=False)
            self.assertEqual((last["step"], last["epoch"]), (18, 1))
            # the learning rate decayed once, at the epoch boundary
            self.assertAlmostEqual(float(rows[3]["lr"]), 5e-4 * 0.99, places=10)
            # whole utterances held out, drawn with wave.seed
            held = sorted(np.random.default_rng(cfg.wave.seed).permutation(20)[:2])
            self.assertEqual((run / "val_files.txt").read_text().split(), [f"u{i:02d}" for i in held])
