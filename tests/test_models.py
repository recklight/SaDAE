import unittest

import torch

from torch import nn

from sadae.models import DAE, SFE, init_kaiming_, init_normal_, init_passthrough_


class ModelTest(unittest.TestCase):
    def test_sfe_shapes(self):
        sfe = SFE(2827, 463)
        x = torch.zeros(2, 2827)
        self.assertEqual(tuple(sfe(x).shape), (2, 463))
        self.assertEqual(tuple(sfe.embed(x).shape), (2, 1024))
        self.assertEqual(sfe.feature_dim, 1024)

    def test_speaker_feature_joins_after_hidden_layer_2(self):
        spe = DAE(2827, 257, speaker_dim=1024, concat_after=2)
        widths = [layer.in_features for layer in spe.layers]
        self.assertEqual(widths, [2827, 2048, 3072, 2048, 2048])
        y = spe(torch.zeros(3, 2827), torch.zeros(3, 1024))
        self.assertEqual(tuple(y.shape), (3, 257))

    def test_parameter_counts(self):
        def count(m):
            return sum(p.numel() for p in m.parameters())
        hidden = 2827 * 2048 + 2048 + 4 * (2048 * 2048 + 2048) + 2048 * 257 + 257
        self.assertEqual(count(DAE(2827, 257)), hidden)
        self.assertEqual(count(DAE(2827, 257, speaker_dim=1024)), hidden + 1024 * 2048)
        self.assertEqual(count(SFE(2827, 463)),
                         2827 * 1024 + 1024 + 2 * (1024 * 1024 + 1024) + 1024 * 463 + 463)

    def test_spe_ddae_requires_speaker_feature(self):
        with self.assertRaises(ValueError):
            DAE(10, 5, n_layers=3, speaker_dim=3)(torch.zeros(1, 10))

    def test_init_normal(self):
        m = DAE(2827, 257)
        init_normal_(m, 0.05)
        w = m.layers[0].weight
        self.assertAlmostEqual(w.std().item(), 0.05, places=3)
        self.assertEqual(m.layers[0].bias.abs().sum().item(), 0.0)

    def test_residual_output_starts_at_the_noisy_centre_frame(self):
        m = DAE(12, 4, hidden=8, n_layers=2, dropout=0.0, output="residual")
        m.set_input_stats(torch.full((4,), 2.0), torch.full((4,), 3.0))
        init_passthrough_(m)
        x = torch.arange(24.0).reshape(2, 12)
        torch.testing.assert_close(m(x), x[:, 4:8] * 3.0 + 2.0)   # frame 1 of 3, de-standardised

    def test_mask_output_never_exceeds_the_noisy_centre_frame(self):
        m = DAE(12, 4, hidden=8, n_layers=2, dropout=0.0, output="mask")
        init_normal_(m, 0.5)
        x = torch.randn(64, 12)
        self.assertTrue(torch.all(m(x) <= x[:, 4:8] + 1e-6))     # default stats: mean 0, std 1
        init_passthrough_(m)
        self.assertTrue(torch.all((x[:, 4:8] - m(x)).abs() < 0.02))   # ~0 dB gain to start

    def test_mapping_output_is_the_paper_network(self):
        m = DAE(12, 4, hidden=8, n_layers=2, dropout=0.0)
        self.assertEqual(m.hparams["output"], "mapping")
        self.assertFalse(hasattr(m, "in_mean"))
        with self.assertRaises(ValueError):
            m.set_input_stats(torch.zeros(4), torch.ones(4))

    def test_output_mode_round_trips_through_the_state_dict(self):
        m = DAE(12, 4, hidden=8, n_layers=2, dropout=0.0, output="mask")
        m.set_input_stats(torch.full((4,), 1.5), torch.full((4,), 0.5))
        again = DAE(**m.hparams)
        again.load_state_dict(m.state_dict())
        x = torch.randn(3, 12)
        torch.testing.assert_close(again(x), m(x))

    def test_output_mode_validation(self):
        with self.assertRaises(ValueError):
            DAE(12, 4, output="gain")
        with self.assertRaises(ValueError):
            DAE(16, 4, output="mask")      # four frames: no centre frame
        with self.assertRaises(ValueError):
            DAE(13, 4, output="residual")  # not whole frames

    def test_skip_connections_keep_the_layers_and_add_layer_norms(self):
        def count(m):
            return sum(p.numel() for p in m.parameters())
        plain = DAE(2827, 257, n_layers=7, speaker_dim=1024, activation="relu")
        skip = DAE(2827, 257, n_layers=7, speaker_dim=1024, activation="relu", skip=True)
        self.assertEqual([l.in_features for l in skip.layers], [l.in_features for l in plain.layers])
        self.assertEqual(count(skip), count(plain) + 7 * 2 * 2048)
        y = skip(torch.randn(3, 2827), torch.randn(3, 1024))
        self.assertEqual(tuple(y.shape), (3, 257))

    def test_skip_block_adds_to_its_input(self):
        m = DAE(12, 4, hidden=8, n_layers=3, dropout=0.0, activation="relu", skip=True)
        init_kaiming_(m)
        for layer in m.layers[1:]:            # silence the residual branches
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, -1.0)
        x = torch.randn(5, 12)
        h = torch.relu(m.layers[0](x))
        torch.testing.assert_close(m(x), m.out(m.norms[-1](h)))

    def test_skip_mask_network_starts_as_a_pass_through(self):
        m = DAE(12, 4, hidden=8, n_layers=4, dropout=0.0, activation="relu", speaker_dim=3,
                concat_after=2, output="mask", skip=True)
        init_kaiming_(m)
        init_passthrough_(m)
        x = torch.randn(6, 12)
        self.assertTrue(torch.all((x[:, 4:8] - m(x, torch.randn(6, 3))).abs() < 0.02))
        again = DAE(**m.hparams)
        again.load_state_dict(m.state_dict())
        s = torch.randn(6, 3)
        torch.testing.assert_close(again(x, s), m(x, s))

    def test_old_checkpoints_have_no_skip_key(self):
        hp = DAE(12, 4, hidden=8, n_layers=2).hparams
        del hp["skip"], hp["output"]            # a checkpoint saved before both options existed
        self.assertFalse(DAE(**hp).skip)



class ContextFeaturesTest(unittest.TestCase):
    def test_pooled_feature_is_mean_and_mean_square_of_centre_frames(self):
        import torch
        from sadae.models import ContextFeatures
        from sadae.speaker import pool, speech_weight
        torch.manual_seed(0)
        bins, frames = 7, 11
        x = torch.randn(30, bins * frames)
        m = ContextFeatures(bins * frames, bins)
        emb, logits = m.features(x)
        centre = x[:, 5 * bins:6 * bins]
        self.assertEqual(emb.shape, (30, 2 * bins))
        self.assertTrue(torch.all(speech_weight(logits) > 1 - 1e-6))
        pooled = pool(emb, speech_weight(logits))[0]
        torch.testing.assert_close(pooled[:bins], centre.mean(0))
        torch.testing.assert_close(pooled[bins:], (centre ** 2).mean(0))

    def test_checkpoint_round_trip(self):
        import tempfile
        from pathlib import Path
        import torch
        from sadae.models import ContextFeatures
        from sadae.train import load_model
        m = ContextFeatures(2827, 257)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sfe.pt"
            torch.save({"kind": "ctx", "hparams": m.hparams, "state_dict": m.state_dict()}, p)
            back, _ = load_model(p, torch.device("cpu"))
        self.assertIsInstance(back, ContextFeatures)
        self.assertEqual(back.feature_dim, 514)

    def test_even_window_rejected(self):
        from sadae.models import ContextFeatures
        with self.assertRaises(ValueError):
            ContextFeatures(10 * 257, 257)


if __name__ == "__main__":
    unittest.main()
