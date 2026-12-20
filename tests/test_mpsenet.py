"""MP-SENet port (sadae.mpsenet): sizes, spectra, attention axis, losses."""
import math
import unittest

import numpy as np
import torch

from sadae import mpsenet as M


class MPSENetTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_published_size_and_shapes(self):
        m = M.build().eval()
        # the papers report 2.26 M parameters
        self.assertEqual(sum(p.numel() for p in m.parameters()), 2263372)
        y = torch.randn(2, 16000)
        mag, pha, com = M.mag_pha_stft(y)
        self.assertEqual(tuple(mag.shape), (2, 201, 161))
        with torch.no_grad():
            amp, ph, c = m(mag, pha)
        self.assertEqual(tuple(amp.shape), (2, 201, 161))
        self.assertEqual(tuple(c.shape), (2, 201, 161, 2))
        self.assertTrue(float(ph.abs().max()) <= math.pi + 1e-6)

    def test_stft_round_trip(self):
        y = torch.randn(1, 8000) * 0.1
        mag, pha, _ = M.mag_pha_stft(y)
        back = M.mag_pha_istft(mag, pha, length=8000)
        # the epsilons inside the magnitude and phase cost a little precision
        self.assertLess(float((back - y).abs().max()), 1e-3)

    def test_mask_is_bounded_by_beta(self):
        m = M.build().eval()
        mag, pha, _ = M.mag_pha_stft(torch.randn(1, 4000))
        with torch.no_grad():
            amp, _, _ = m(mag, pha)
        self.assertTrue(bool((amp <= 2.0 * mag + 1e-6).all()))

    def test_attention_axis(self):
        """batch_first=False (upstream) mixes along the first axis, True along the second."""
        for batch_first, axis in ((False, 0), (True, 1)):
            blk = M.TransformerBlock(8, 2, batch_first=batch_first).eval()
            x = torch.randn(3, 5, 8)
            with torch.no_grad():
                base = blk.attention(x, x, x, need_weights=False)[0]
                x2 = x.clone()
                if axis == 0:
                    x2[2] += 1.0                             # change one element along the first axis
                    other = blk.attention(x2, x2, x2, need_weights=False)[0]
                    # positions 0 and 1 of the first axis see the change
                    self.assertFalse(torch.allclose(base[0], other[0]))
                else:
                    x2[:, 4] += 1.0
                    other = blk.attention(x2, x2, x2, need_weights=False)[0]
                    self.assertFalse(torch.allclose(base[:, 0], other[:, 0]))

    def test_anti_wrapping(self):
        x = torch.tensor([0.0, 2 * math.pi, -2 * math.pi, math.pi / 2, 2 * math.pi + 0.1])
        np.testing.assert_allclose(M.anti_wrapping(x).numpy(), [0, 0, 0, math.pi / 2, 0.1], atol=1e-6)
        p = torch.rand(2, 5, 7) * 6 - 3
        ip, gd, iaf = M.phase_losses(p, p + 2 * math.pi)
        self.assertLess(float(ip + gd + iaf), 1e-5)

    def test_enhancer_keeps_length_and_scale(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mpsenet.pt"
            torch.save({"hparams": dict(M.HPARAMS), "generator": M.build().state_dict()}, path)
            e = M.Enhancer(path, torch.device("cpu"))
            x = np.random.default_rng(0).standard_normal(4321) * 0.01
            y = e(x)
            self.assertEqual(y.shape, x.shape)
            # input normalisation is undone: scaling the input scales the output. A
            # power of two keeps the normalised input bit-identical; any other
            # factor can flip a phase near +-pi by 2 pi, which the network sees
            np.testing.assert_allclose(e(4 * x), 4 * y, rtol=1e-6, atol=1e-9)


    def test_gradient_checkpointing_gives_the_same_gradients(self):
        torch.manual_seed(1)
        m = M.build().double().train()
        mag, pha, _ = M.mag_pha_stft(torch.randn(2, 3200).double())
        grads = []
        for ckpt in (False, True):
            m.grad_checkpoint = ckpt
            m.zero_grad()
            amp, ph, com = m(mag, pha)
            (amp.square().mean() + ph.mean() + com.abs().mean()).backward()
            grads.append([p.grad.clone() for p in m.parameters()])
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
