"""Which noise files a config means, and reading them."""
import tempfile
import unittest
from pathlib import Path

import json

import kudio
import numpy as np
import soundfile as sf
from scipy.io import savemat

from sadae.config import Config, Data, DerivedNoise, Paths, from_dict
from sadae.noise import (NOISEX_SR, load_noise, seen_test_noise_files, stage_derived,
                         train_noise_files)
from sadae.prepare import synthesize_versions

SR = 16000


def _write(path: Path, seconds: float, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    kudio.save_wave(path, (0.1 * rng.standard_normal(int(seconds * SR))).astype(np.float32),
                    SR, subtype="FLOAT")


class NoiseFilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for rel, seconds in (("single.wav", 1.0), ("a/x1.wav", 2.0), ("a/x2.wav", 0.5),
                             ("a/x0.wav", 1.5), ("b/y1.wav", 3.0)):
            _write(self.root / rel, seconds)

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, noises, **data) -> Config:
        return Config(paths=Paths(noise_raw=str(self.root)), data=Data(train_noises=noises, **data))

    def names(self, files):
        return [p.relative_to(self.root).as_posix() for p in files]

    def test_glob_expands_in_place_sorted(self):
        files = train_noise_files(self.cfg(["single.wav", "a/*.wav", "b/y1.wav"]))
        self.assertEqual(self.names(files),
                         ["single.wav", "a/x0.wav", "a/x1.wav", "a/x2.wav", "b/y1.wav"])

    def test_explicit_list_keeps_its_order(self):
        # kudio's 'reg' pairing walks the list as written, so a configuration that lists
        # its noises one by one gets other mixtures if the order changes
        files = train_noise_files(self.cfg(["b/y1.wav", "single.wav", "a/x0.wav"]))
        self.assertEqual(self.names(files), ["b/y1.wav", "single.wav", "a/x0.wav"])

    def test_short_files_left_out(self):
        files = train_noise_files(self.cfg(["*/*.wav", "single.wav"], noise_min_seconds=1.0))
        self.assertEqual(self.names(files), ["a/x0.wav", "a/x1.wav", "b/y1.wav", "single.wav"])

    def test_shuffle_is_a_seeded_permutation(self):
        plain = train_noise_files(self.cfg(["*/*.wav", "single.wav"]))
        a = train_noise_files(self.cfg(["*/*.wav", "single.wav"], noise_order="shuffle", seed=3))
        b = train_noise_files(self.cfg(["*/*.wav", "single.wav"], noise_order="shuffle", seed=3))
        self.assertEqual(a, b)
        self.assertEqual(sorted(a), sorted(plain))
        orders = {tuple(train_noise_files(self.cfg(["*/*.wav", "single.wav"],
                                                   noise_order="shuffle", seed=s)))
                  for s in range(6)}
        self.assertGreater(len(orders), 1)
        with self.assertRaises(ValueError):
            train_noise_files(self.cfg(["single.wav"], noise_order="sorted"))

    def test_mistakes_are_errors(self):
        _write(self.root / "c" / "x1.wav", 1.0)
        with self.assertRaises(ValueError):            # two files would record as 'x1'
            train_noise_files(self.cfg(["a/*.wav", "c/x1.wav"]))
        with self.assertRaises(FileNotFoundError):
            train_noise_files(self.cfg(["nowhere/*.wav"]))
        with self.assertRaises(FileNotFoundError):
            train_noise_files(self.cfg(["missing.wav"]))
        with self.assertRaises(ValueError):            # nothing left after the length filter
            train_noise_files(self.cfg(["a/x2.wav"], noise_min_seconds=1.0))

    def test_seen_test_noises_must_be_training_noises(self):
        cfg = self.cfg(["a/*.wav"], noise_min_seconds=1.0, seen_test_noises=["a/x1.wav"])
        train = train_noise_files(cfg)
        self.assertEqual(seen_test_noise_files(cfg, train), [self.root / "a" / "x1.wav"])
        for seen in (["b/y1.wav"], ["a/x2.wav"]):      # not listed / too short to train on
            cfg.data.seen_test_noises = seen
            with self.assertRaises(ValueError):
                seen_test_noise_files(cfg, train)


class LoadNoiseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_noisex_mat_is_resampled_from_19_98_khz(self):
        t = np.arange(2 * NOISEX_SR) / NOISEX_SR
        x = 0.5 * np.sin(2 * np.pi * 440 * t)
        path = self.root / "babble.mat"
        savemat(path, {"babble": x[:, None]})                # NOISEX-92 stores a column
        y = load_noise(path, SR)
        self.assertEqual(y.dtype, np.float32)
        self.assertAlmostEqual(len(y), 2 * SR, delta=2)
        ref = 0.5 * np.sin(2 * np.pi * 440 * np.arange(len(y)) / SR)
        mid = slice(SR // 4, -SR // 4)                       # away from the filter edges
        np.testing.assert_allclose(y[mid], ref[mid], atol=2e-3)

    def test_mat_with_several_arrays_is_refused(self):
        path = self.root / "two.mat"
        savemat(path, {"a": np.zeros(10), "b": np.zeros(10)})
        with self.assertRaises(ValueError):
            load_noise(path, SR)

    def test_wav_is_resampled_to_the_target_rate(self):
        path = self.root / "n.wav"
        kudio.save_wave(path, np.zeros(8000, np.float32), 8000, subtype="FLOAT")
        self.assertEqual(len(load_noise(path, SR)), 16000)


class StageDerivedTest(unittest.TestCase):
    """stage-noise: babble summed from a speech corpus, excerpts cut from long recordings."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for i in range(6):
            _write(self.root / "speech" / f"s{i}.wav", 3.0, seed=i)
        for i in range(5):
            _write(self.root / "music" / f"m{i}.wav", 2.0 + i, seed=10 + i)
        _write(self.root / "music" / "short.wav", 0.5, seed=20)
        self.cfg = Config(paths=Paths(noise_raw=str(self.root)), data=Data(
            seed=5, train_noises=["derived/babble/*.wav", "derived/music/*.wav"],
            derived_noises={
                "derived/babble": DerivedNoise("babble", "speech/*.wav", files=4, seconds=1.0,
                                               talkers=[2, 3]),
                "derived/music": DerivedNoise("excerpt", "music/*.wav", files=3, seconds=1.0)}))

    def tearDown(self):
        self.tmp.cleanup()

    def _bytes(self):
        return {p.relative_to(self.root).as_posix(): p.read_bytes()
                for p in sorted((self.root / "derived").rglob("*.wav"))}

    def test_writes_the_requested_files_with_their_origins(self):
        report = stage_derived(self.cfg)
        self.assertEqual(report["derived/babble"]["files"], 4)
        self.assertEqual(report["derived/music"], {"kind": "excerpt", "files": 3,
                                                   "seconds": 1.0, "recordings": 5})
        for name, n in (("babble", 4), ("music", 3)):
            files = sorted((self.root / "derived" / name).glob("*.wav"))
            self.assertEqual([p.name for p in files], [f"{name}-{j:04d}.wav" for j in range(n)])
            for p in files:
                info = sf.info(str(p))
                self.assertEqual((info.frames, info.samplerate, info.subtype), (SR, SR, "PCM_16"))
        stage = json.loads((self.root / "derived" / "music" / "stage.json").read_text("utf-8"))
        self.assertEqual(stage["spec"]["kind"], "excerpt")
        sources = set()
        for entry in stage["files"]:
            (origin,) = entry["pieces"]
            sources.add(origin["source"])
            src, _ = sf.read(str(self.root / origin["source"]), frames=SR,
                             start=origin["start"], dtype="float32")
            got, _ = sf.read(str(self.root / "derived" / "music" / entry["file"]), dtype="float32")
            np.testing.assert_allclose(got, src, atol=1 / 32768)   # 16-bit rounding only
        self.assertEqual(len(sources), 3)                             # distinct recordings
        babble = json.loads((self.root / "derived" / "babble" / "stage.json").read_text("utf-8"))
        for entry in babble["files"]:
            voices = [o["source"] for o in entry["pieces"]]
            self.assertIn(len(voices), (2, 3))
            self.assertEqual(len(set(voices)), len(voices))
            y, _ = sf.read(str(self.root / "derived" / "babble" / entry["file"]), dtype="float32")
            self.assertAlmostEqual(float(np.abs(y).max()), 0.9, delta=1e-3)

    def test_staging_is_deterministic_and_rebuilds_from_scratch(self):
        stage_derived(self.cfg)
        first = self._bytes()
        (self.root / "derived" / "babble" / "stale.wav").write_bytes(b"x")
        stage_derived(self.cfg)
        self.assertEqual(self._bytes(), first)
        self.cfg.data.seed = 6
        stage_derived(self.cfg)
        self.assertNotEqual(self._bytes(), first)

    def test_train_noise_files_wants_the_folders_staged(self):
        with self.assertRaisesRegex(FileNotFoundError, "stage-noise"):
            train_noise_files(self.cfg)
        stage_derived(self.cfg)
        files = train_noise_files(self.cfg)
        self.assertEqual(len(files), 7)
        self.assertEqual(files[0].name, "babble-0000.wav")

    def test_too_few_or_too_short_recordings_are_errors(self):
        self.cfg.data.derived_noises["derived/music"].files = 6     # only 5 are 1 s long
        with self.assertRaisesRegex(ValueError, "5 recordings"):
            stage_derived(self.cfg)
        self.cfg.data.derived_noises["derived/music"].files = 3
        self.cfg.data.derived_noises["derived/babble"].talkers = [2, 7]
        with self.assertRaisesRegex(ValueError, "6 recordings"):
            stage_derived(self.cfg)
        self.cfg.data.derived_noises["derived/babble"].talkers = [1, 3]
        with self.assertRaisesRegex(ValueError, "min >= 2"):
            stage_derived(self.cfg)
        self.cfg.data.derived_noises["derived/babble"].talkers = [2, 3]
        self.cfg.data.derived_noises["derived/babble"].seconds = 4.0
        with self.assertRaisesRegex(ValueError, "4 s long"):
            stage_derived(self.cfg)
        self.cfg.data.derived_noises = {"..": DerivedNoise("excerpt", "music/*.wav", 1, 1.0)}
        with self.assertRaisesRegex(ValueError, "folder below"):
            stage_derived(self.cfg)

    def test_config_builds_the_specs(self):
        cfg = from_dict({"data": {"derived_noises": {
            "derived/babble": {"kind": "babble", "sources": "musan/speech/*/*.wav",
                               "files": 300, "seconds": 30, "talkers": [3, 7]}}}})
        spec = cfg.data.derived_noises["derived/babble"]
        self.assertIsInstance(spec, DerivedNoise)
        self.assertEqual((spec.files, spec.lufs), (300, -26.0))
        self.assertEqual(cfg.to_dict()["data"]["derived_noises"]["derived/babble"]["kind"], "babble")
        with self.assertRaises(ValueError):
            from_dict({"data": {"derived_noises": {"x": {"kind": "babble", "sources": "*",
                                                          "files": 1, "seconds": 1, "lenght": 2}}}})


class VersionsTest(unittest.TestCase):
    """Version k of utterance i takes noise (i + k * step) % n, at its own SNR."""

    def test_step_spreads_the_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = [root / "corpus" / "dr1" / f"s{i}0" / f"sx{i}.wav" for i in range(4)]
            for i, path in enumerate(clean):
                _write(path, 0.4, i)
            noises = [root / "noise" / f"n{j}.wav" for j in range(6)]
            for j, path in enumerate(noises):
                _write(path, 1.0, 10 + j)
            pairs = synthesize_versions(clean, root / "corpus", [str(n) for n in noises],
                                        root / "noisy", [-5, 0, 5], versions=3, seed=1,
                                        subtype="FLOAT", step=2)
        self.assertEqual(len(pairs), 12)
        for k in range(3):
            got = [p.noise for p in pairs[4 * k:4 * k + 4]]
            self.assertEqual(got, [f"n{(i + 2 * k) % 6}" for i in range(4)])
        for i in range(4):          # one utterance: three different noises and SNRs
            mine = [p for p in pairs if Path(p.clean) == clean[i]]
            self.assertEqual(len({p.noise for p in mine}), 3)
            self.assertEqual(len({p.snr_db for p in mine}), 3)


if __name__ == "__main__":
    unittest.main()
