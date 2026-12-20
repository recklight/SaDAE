import unittest

import numpy as np
import torch

from sadae.features import FrameSet
from sadae.models import SFE
from sadae.speaker import Pooler, pool, speech_weight


class PoolTest(unittest.TestCase):
    def test_speech_weighted_mean_per_utterance(self):
        values = torch.tensor([[1.0, 0.0], [3.0, 2.0], [10.0, 10.0], [5.0, 1.0]])
        weight = torch.tensor([1.0, 3.0, 0.0, 2.0])
        group = torch.tensor([0, 0, 1, 1])
        got = pool(values, weight, group, n_groups=2)
        torch.testing.assert_close(got[0], torch.tensor([2.5, 1.5]))   # (1*1+3*3)/4, (0+6)/4
        torch.testing.assert_close(got[1], torch.tensor([5.0, 1.0]))   # the 0-weight frame drops out

    def test_utterance_without_speech_falls_back_to_the_plain_mean(self):
        values = torch.tensor([[2.0, 4.0], [4.0, 8.0]])
        got = pool(values, torch.zeros(2))
        torch.testing.assert_close(got[0], torch.tensor([3.0, 6.0]))

    def test_batched_pooler_equals_one_call(self):
        rng = torch.Generator().manual_seed(0)
        values = torch.randn(50, 4, generator=rng)
        weight = torch.rand(50, generator=rng)
        group = torch.randint(0, 5, (50,), generator=rng)
        p = Pooler(5, 4)
        for i in range(0, 50, 7):
            p.add(values[i:i + 7], weight[i:i + 7], group[i:i + 7])
        torch.testing.assert_close(p.result(), pool(values, weight, group, 5))

    def test_speech_weight_is_one_minus_p_nonspeech(self):
        logits = torch.tensor([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]])
        w = speech_weight(logits)
        self.assertLess(w[0].item(), 1e-3)
        self.assertGreater(w[1].item(), 0.999)


class SfeLayoutTest(unittest.TestCase):
    def test_no_dropout_keeps_the_original_layout(self):
        # checkpoints saved before sfe_dropout existed must still load
        keys = set(SFE(10, 4, [8, 8]).state_dict())
        self.assertEqual(keys, {"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias",
                                "head.weight", "head.bias"})

    def test_dropout_layout_and_features(self):
        sfe = SFE(10, 4, [8, 8], dropout=0.5).eval()
        x = torch.randn(3, 10)
        emb, logits = sfe.features(x)
        torch.testing.assert_close(emb, sfe.embed(x))
        torch.testing.assert_close(logits, sfe(x))
        self.assertEqual(sfe.hparams["dropout"], 0.5)


class FrameSetIndexTest(unittest.TestCase):
    def test_noisy_utterance_index_and_speakers(self):
        offsets = np.array([0, 3, 5])
        labels = np.array([0, 7, 7, 2, 0])          # utterance 0 is talker 7, utterance 1 talker 2
        fs = FrameSet(keys=np.array(["a", "b"]), offsets=offsets,
                      noisy=np.zeros((10, 2), np.float32), clean=np.zeros((5, 2), np.float32),
                      labels=labels, speakers=np.array(["s"]), versions=np.array(2))
        np.testing.assert_array_equal(fs.noisy_utterance_index(), [0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
        np.testing.assert_array_equal(fs.utterance_speaker(), [7, 2])


if __name__ == "__main__":
    unittest.main()
