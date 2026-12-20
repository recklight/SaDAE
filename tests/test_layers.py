"""Conv frontend and recurrent block of the DAE, and the runs of frames a recurrent
DAE trains on."""
import unittest

import numpy as np
import torch

from sadae.data import FrameBank, chunks
from sadae.models import DAE, init_kaiming_, init_normal_, init_passthrough_


def count(m):
    return sum(p.numel() for p in m.parameters())


class ConvFrontendTest(unittest.TestCase):
    def test_conv_feeds_the_first_dense_layer(self):
        m = DAE(2827, 257, frontend="conv", conv_channels=(16, 32, 32), conv_strides=(1, 2, 2))
        self.assertEqual(m.layers[0].in_features, 32 * 65)       # 257 -> 257 -> 129 -> 65 bins
        self.assertEqual(tuple(m(torch.randn(4, 2827)).shape), (4, 257))

    def test_conv_sees_the_frames_as_channels(self):
        m = DAE(3 * 8, 8, hidden=6, n_layers=2, dropout=0.0, frontend="conv",
                conv_channels=(2,), conv_kernel=3, conv_strides=(1,)).eval()
        x = torch.randn(5, 24)
        direct = m.conv(x.reshape(5, 3, 8)).reshape(5, -1)
        torch.testing.assert_close(m.layers[0](direct), m.layers[0](m.conv(x.view(5, 3, 8)).flatten(1)))
        self.assertEqual(m.conv[0].in_channels, 3)

    def test_conv_mask_network_starts_as_a_pass_through(self):
        m = DAE(3 * 8, 8, hidden=6, n_layers=3, dropout=0.0, speaker_dim=2, concat_after=1,
                output="mask", frontend="conv", conv_channels=(4, 4), conv_kernel=3,
                conv_strides=(1, 2))
        init_passthrough_(m)
        x = torch.randn(7, 24)
        self.assertTrue(torch.all((x[:, 8:16] - m(x, torch.randn(7, 2))).abs() < 0.02))

    def test_conv_needs_whole_frames(self):
        with self.assertRaises(ValueError):
            DAE(25, 8, frontend="conv")
        with self.assertRaises(ValueError):
            DAE(24, 8, frontend="conv", conv_channels=(4, 4), conv_strides=(1,))


class Conv2dFrontendTest(unittest.TestCase):
    def test_first_dense_width_does_not_depend_on_the_context(self):
        for frames in (11, 21, 31):
            m = DAE(frames * 257, 257, hidden=32, n_layers=2, frontend="conv2d")
            # 16 -> 32 -> 32 channels, 257 -> 257 -> 129 -> 65 bins, time averaged to 3
            self.assertEqual(m.layers[0].in_features, 32 * 3 * 65)
            self.assertEqual(tuple(m(torch.randn(2, frames * 257)).shape), (2, 257))

    def test_conv2d_sees_time_and_frequency(self):
        m = DAE(5 * 8, 8, hidden=6, n_layers=2, dropout=0.0, frontend="conv2d",
                conv2d_channels=(2,), conv2d_kernel=(3, 3), conv2d_strides=((1, 1),),
                conv2d_time_out=5).eval()
        self.assertEqual(m.conv[0].in_channels, 1)
        x = torch.randn(3, 40)
        img = m.conv(x.reshape(3, 1, 5, 8))
        self.assertEqual(tuple(img.shape), (3, 2, 5, 8))
        # changing one frame of the window moves the neighbouring frames' features too
        y = x.clone()
        y[:, 16:24] += 1.0                                   # frame 2 of 5
        diff = (m.conv(y.reshape(3, 1, 5, 8)) - img).abs().sum((0, 1, 3))
        self.assertTrue(bool(diff[1] > 0) and bool(diff[3] > 0) and float(diff[0]) == 0.0)

    def test_round_trip_and_old_hparams(self):
        m = DAE(11 * 8, 8, hidden=6, n_layers=3, speaker_dim=2, concat_after=1, output="mask",
                skip=True, activation="relu", frontend="conv2d", conv2d_channels=(4, 4),
                conv2d_strides=((1, 1), (2, 2)))
        again = DAE(**m.hparams)
        again.load_state_dict(m.state_dict())
        self.assertIn("conv2d_channels", m.hparams)
        plain = DAE(11 * 8, 8)
        self.assertFalse(any(k.startswith("conv2d") or k == "centre" for k in plain.hparams))

    def test_conv2d_needs_whole_frames(self):
        with self.assertRaises(ValueError):
            DAE(25, 8, frontend="conv2d")
        with self.assertRaises(ValueError):
            DAE(24, 8, frontend="conv2d", conv2d_channels=(4, 4), conv2d_strides=((1, 1),))


class WindowCentreTest(unittest.TestCase):
    def test_mask_network_passes_through_the_frame_it_enhances(self):
        x = torch.randn(6, 11 * 8)
        for centre, frame in [(None, 5), (10, 10), (3, 3)]:
            m = DAE(11 * 8, 8, hidden=6, n_layers=2, dropout=0.0, output="mask", centre=centre)
            init_passthrough_(m)
            self.assertTrue(torch.all((x[:, frame * 8:(frame + 1) * 8] - m(x)).abs() < 0.02))

    def test_even_windows_need_a_centre(self):
        with self.assertRaises(ValueError):
            DAE(10 * 8, 8, output="mask")
        DAE(10 * 8, 8, output="mask", centre=9)
        with self.assertRaises(ValueError):
            DAE(11 * 8, 8, output="mask", centre=11)


class RecurrentTest(unittest.TestCase):
    def test_lstm_after_the_first_dense_layer(self):
        m = DAE(2827, 257, rnn="lstm", rnn_hidden=512, rnn_layers=2, rnn_after=1, speaker_dim=1024)
        self.assertEqual(m.layers[1].in_features, 1024)            # bidirectional 2 x 512
        self.assertEqual(m.layers[2].in_features, 2048 + 1024)     # speaker joins after layer 2
        y = m(torch.randn(3, 20, 2827), torch.randn(3, 20, 1024))
        self.assertEqual(tuple(y.shape), (3, 20, 257))

    def test_two_dimensional_input_is_one_sequence(self):
        for rnn in ("lstm", "gru"):
            m = DAE(24, 8, hidden=6, n_layers=3, dropout=0.0, rnn=rnn, rnn_hidden=4,
                    output="mask", speaker_dim=2, concat_after=2).eval()
            x, s = torch.randn(11, 24), torch.randn(11, 2)
            torch.testing.assert_close(m(x, s), m(x[None], s[None])[0])

    def test_recurrence_mixes_time_but_a_dense_network_does_not(self):
        x = torch.randn(1, 9, 24)
        y = x.clone()
        y[0, 0] += 5.0                                  # change only the first frame
        dense = DAE(24, 8, hidden=6, n_layers=2, dropout=0.0).eval()
        rnn = DAE(24, 8, hidden=6, n_layers=2, dropout=0.0, rnn="gru", rnn_hidden=4).eval()
        torch.testing.assert_close(dense(x)[0, 1:], dense(y)[0, 1:])
        self.assertFalse(torch.allclose(rnn(x)[0, 1:], rnn(y)[0, 1:]))

    def test_skip_network_with_rnn(self):
        m = DAE(24, 8, hidden=6, n_layers=4, dropout=0.0, activation="relu", skip=True,
                rnn="lstm", rnn_hidden=2, rnn_after=1, speaker_dim=3, concat_after=2)
        self.assertEqual(m.residual, [False, False, True, True])   # layer 1 reads the 4-wide RNN
        self.assertEqual(m.norms[0].normalized_shape, (4,))
        self.assertEqual(tuple(m(torch.randn(2, 5, 24), torch.randn(2, 5, 3)).shape), (2, 5, 8))

    def test_state_dict_round_trip(self):
        m = DAE(24, 8, hidden=6, n_layers=3, dropout=0.0, frontend="conv", conv_channels=(2,),
                conv_kernel=3, conv_strides=(2,), rnn="gru", rnn_hidden=3, output="mask").eval()
        again = DAE(**m.hparams).eval()
        again.load_state_dict(m.state_dict())
        x = torch.randn(10, 24)
        torch.testing.assert_close(again(x), m(x))

    def test_rnn_position_is_checked(self):
        with self.assertRaises(ValueError):
            DAE(24, 8, n_layers=3, rnn="lstm", rnn_after=3)
        with self.assertRaises(ValueError):
            DAE(24, 8, rnn="transformer")


class ChunkTest(unittest.TestCase):
    def setUp(self):
        self.lengths = [7, 3, 12, 5]
        offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        self.bank = FrameBank(np.zeros((offsets[-1], 2), np.float32), offsets, 1)
        self.offsets = offsets

    def test_training_runs_stay_inside_their_utterance(self):
        idx = torch.arange(len(self.bank))
        gen = torch.Generator().manual_seed(0)
        runs = list(chunks(idx, self.bank.first, self.bank.last, 4, 2, gen))
        self.assertEqual(sum(len(p) for p, _ in runs), len(idx) // 4)
        for pos, valid in runs:
            utt = np.searchsorted(self.offsets, pos[:, 0].numpy(), side="right") - 1
            for row, u in zip(range(len(pos)), utt):
                lo, hi = self.offsets[u], self.offsets[u + 1] - 1
                self.assertTrue(((pos[row] >= lo) & (pos[row] <= hi)).all())
                # a run is shorter than 4 only where the utterance is
                self.assertEqual(int(valid[row].sum()), min(4, hi - lo + 1))

    def test_validation_runs_cover_every_frame_once(self):
        idx = torch.arange(self.offsets[1], self.offsets[3])          # utterances 1 and 2
        seen = []
        for pos, valid in chunks(idx, self.bank.first, self.bank.last, 4, 3):
            seen += pos[valid].tolist()
        self.assertEqual(sorted(seen), idx.tolist())


class FilmTest(unittest.TestCase):
    def net(self, fusion):
        torch.manual_seed(0)
        dae = DAE(11 * 257, 257, hidden=64, n_layers=5, dropout=0.0, activation="relu",
                  speaker_dim=16, concat_after=2, output="mask", skip=True, fusion=fusion)
        init_normal_(dae, 0.05)
        init_kaiming_(dae)
        return dae.eval()

    def test_film_layers_and_widths(self):
        film = self.net("film")
        self.assertEqual(len(film.film), 3)
        self.assertEqual(film.layers[2].in_features, 64)
        self.assertEqual(self.net("both").layers[2].in_features, 64 + 16)
        self.assertIsNone(self.net("concat").film)

    def test_film_starts_unmodulated(self):
        dae = self.net("film")
        x = torch.randn(4, 11 * 257)
        a = dae(x, torch.randn(4, 16))
        b = dae(x, torch.randn(4, 16))
        torch.testing.assert_close(a, b)
        with torch.no_grad():
            dae.film[0].weight.normal_()
        self.assertFalse(torch.allclose(dae(x, torch.randn(4, 16)), b))

    def test_film_needs_skip(self):
        with self.assertRaises(ValueError):
            DAE(11 * 257, 257, hidden=64, speaker_dim=16, skip=False, fusion="film")

    def test_concat_hparams_unchanged(self):
        self.assertNotIn("fusion", self.net("concat").hparams)
        dae = self.net("both")
        again = DAE(**dae.hparams)
        again.load_state_dict(dae.state_dict())


class MicroBatchTest(unittest.TestCase):
    """train.micro_batch: a batch in pieces gives the whole batch's gradients."""

    def test_pieces_accumulate_the_whole_batch_gradient(self):
        from sadae.train import _dae_backward

        class Bank:
            def windows(self, idx, shifts=None):
                return x[idx]

        class Data:
            bank = Bank()

            def clean_index(self, idx):
                return idx

        torch.manual_seed(0)
        x, y, spk = torch.randn(37, 5 * 8).double(), torch.randn(37, 8).double(), torch.randn(37, 3).double()
        m = DAE(5 * 8, 8, hidden=16, n_layers=3, dropout=0.0, activation="relu", speaker_dim=3,
                skip=True, frontend="conv2d", conv2d_channels=(2, 4), conv2d_kernel=(3, 3),
                conv2d_strides=((1, 1), (1, 2)), conv2d_time_out=2).double()
        idx = torch.randperm(37)
        grads, losses = [], []
        for micro in (None, 10, 36):
            m.zero_grad()
            loss, n = _dae_backward(m, lambda i: spk[i], Data(), y, idx, micro=micro)
            self.assertEqual(n, 37)
            losses.append(loss)
            grads.append([p.grad.clone() for p in m.parameters()])
        for loss, g in zip(losses[1:], grads[1:]):
            self.assertAlmostEqual(loss, losses[0], places=12)
            for a, b in zip(g, grads[0]):
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
