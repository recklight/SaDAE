"""The three networks of the paper (Sec. 3, 4.1).

* :class:`SFE` -- frame-wise speaker classifier; its last hidden layer is the
  speaker feature S~.
* :class:`DAE` -- the DDAE baseline, or the SpE-DDAE when ``speaker_dim > 0``:
  S~ is concatenated to the output of hidden layer ``concat_after``.

Each model keeps its constructor arguments in ``hparams`` so a checkpoint can
rebuild it without the config.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "relu": nn.ReLU, "tanh": nn.Tanh}
#: what the DAE's last layer means, see :class:`DAE`
OUTPUTS = ("mapping", "residual", "mask")
FUSIONS = ("concat", "film", "both")
#: optional layer types of the DAE, see :class:`DAE`
FRONTENDS = ("dense", "conv", "conv2d")
RNNS = ("none", "lstm", "gru")
_LOG10 = math.log(10.0)


def init_normal_(module: nn.Module, std: float) -> None:
    """Keras ``kernel_initializer='normal'``: weights N(0, std), biases 0."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, std)
            nn.init.zeros_(m.bias)


class SFE(nn.Module):
    """Speaker-feature extraction DNN: ReLU hidden layers, softmax output (as logits).

    *dropout* follows each hidden layer when non-zero; at 0 the module layout
    is exactly the paper's (and the one older checkpoints were saved with).
    """

    def __init__(self, in_dim: int, n_classes: int, hidden: Sequence[int] = (1024, 1024, 1024),
                 dropout: float = 0.0):
        super().__init__()
        self.hparams = {"in_dim": in_dim, "n_classes": n_classes, "hidden": list(hidden),
                        "dropout": dropout}
        layers, d = [], in_dim
        for width in hidden:
            layers += [nn.Linear(d, width), nn.ReLU()]
            if dropout:
                layers.append(nn.Dropout(dropout))
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_classes)
        self.feature_dim = d

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Speaker feature S~: output of the last hidden layer."""
        return self.body(x)

    def features(self, x: torch.Tensor):
        """``(S~, logits)`` from one pass through the body."""
        h = self.body(x)
        return h, self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class ContextFeatures(nn.Module):
    """Stand-in for the SFE with no speaker supervision and no training (control C1).

    The "speaker feature" of a frame is the standardised centre frame of the
    input window and its square, and every frame counts as speech, so the
    utterance-pooled feature is the mean and mean square of the standardised
    noisy log-power spectrum: the long-term spectrum, which carries the noise
    type, the SNR and some talker information, without any speaker labels.
    Saved as a checkpoint of kind ``ctx``; it has no parameters.
    """

    def __init__(self, in_dim: int, bins: int):
        super().__init__()
        frames = in_dim // bins
        if in_dim % bins or frames % 2 == 0:
            raise ValueError(f"{in_dim} is not an odd number of {bins}-bin frames")
        self.hparams = {"in_dim": in_dim, "bins": bins}
        self.bins, self.centre = bins, frames // 2
        self.feature_dim = 2 * bins

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, self.centre * self.bins:(self.centre + 1) * self.bins]
        return torch.cat([z, z * z], dim=1)

    def features(self, x: torch.Tensor):
        """``(feature, logits)``; the logits put p(non-speech) at ~0 for every frame."""
        h = self.embed(x)
        logits = torch.zeros(len(x), 2, device=x.device, dtype=h.dtype)
        logits[:, 0] = -30.0
        return h, logits


class DAE(nn.Module):
    """Deep denoising autoencoder; speaker-aware (SpE-DDAE) when ``speaker_dim > 0``.

    *output* says what the last layer means:

    * ``mapping`` -- the paper: the network emits the clean log-power spectrum.
    * ``residual`` -- the noisy centre frame plus the network's correction, so
      an untrained network passes its input through and only the change is learnt.
    * ``mask`` -- the noisy centre frame plus ``log10`` of a sigmoid power mask,
      a gain in (0, 1] per bin: the network can attenuate but never amplify.

    With *skip* every hidden layer after the first is a pre-norm residual block,
    ``h + dropout(act(W LayerNorm(h)))``, and the output layer reads ``LayerNorm(h)``;
    the layer that receives the speaker feature sees ``[LayerNorm(h), S~]``.
    *fusion* ``film`` (needs *skip*) instead modulates every block from
    ``concat_after`` on: ``LayerNorm(h) * (1 + gamma(S~)) + beta(S~)``, with gamma and beta
    linear in S~ and starting at 0; ``both`` does the two. Same
    Linear layers as the plain network, plus one LayerNorm per block, so a deep
    network still passes its gradient straight back to the first layers.

    Two optional layer types beside the dense ones:

    * ``frontend="conv"`` -- convolutions along the frequency axis before the first
      dense layer: the 2 * context + 1 input frames are the channels of a 1-D
      convolution over the bins (ReLU after each), and the flattened result
      replaces the raw window as the first dense layer's input.
    * ``frontend="conv2d"`` -- 2-D convolutions over the window kept as a
      (frames x bins) image, sharing weights along time as well as frequency;
      the time axis is then averaged down to ``conv2d_time_out`` frames, so the
      first dense layer has the same width for any context.
    * ``rnn="lstm"`` or ``"gru"`` -- a recurrent block along the time axis after
      dense layer ``rnn_after``. The network then takes ``(batch, time, in_dim)``
      sequences; a 2-D input is read as one sequence, which is what enhancement
      passes for a whole utterance.

    The input window need not be centred: *centre* is the index of the frame being
    enhanced (default the middle one; the last one for a past-only window).

    The last two outputs need the centre frame back in log-power units, so they keep
    the standardiser's mean and std of one frame as buffers
    (:meth:`set_input_stats`), saved with the state dict. A ``mapping``
    network has no such buffers, and the extra layer types only add modules when
    they are switched on, so older checkpoints load unchanged.
    """

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 2048, n_layers: int = 5,
                 dropout: float = 0.67, activation: str = "sigmoid",
                 speaker_dim: int = 0, concat_after: int = 2, output: str = "mapping",
                 skip: bool = False, frontend: str = "dense",
                 conv_channels: Sequence[int] = (16, 32, 32), conv_kernel: int = 5,
                 conv_strides: Sequence[int] = (1, 2, 2), rnn: str = "none",
                 rnn_hidden: int = 512, rnn_layers: int = 2, rnn_after: int = 1,
                 rnn_bidirectional: bool = True, fusion: str = "concat",
                 conv2d_channels: Sequence[int] = (16, 32, 32),
                 conv2d_kernel: Sequence[int] = (3, 5),
                 conv2d_strides: Sequence[Sequence[int]] = ((1, 1), (2, 2), (2, 2)),
                 conv2d_time_out: int = 3, centre: Optional[int] = None):
        super().__init__()
        if speaker_dim and not 1 <= concat_after < n_layers:
            raise ValueError(f"concat_after must be in [1, {n_layers - 1}], got {concat_after}")
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        if fusion != "concat" and not skip:
            raise ValueError("FiLM fusion needs the residual blocks (skip)")
        if output not in OUTPUTS:
            raise ValueError(f"output must be one of {OUTPUTS}, got {output!r}")
        if frontend not in FRONTENDS:
            raise ValueError(f"frontend must be one of {FRONTENDS}, got {frontend!r}")
        if rnn not in RNNS:
            raise ValueError(f"rnn must be one of {RNNS}, got {rnn!r}")
        if rnn != "none" and not 1 <= rnn_after < n_layers:
            raise ValueError(f"rnn_after must be in [1, {n_layers - 1}], got {rnn_after}")
        if len(conv_channels) != len(conv_strides):
            raise ValueError("one stride per convolution layer")
        self.hparams = {"in_dim": in_dim, "out_dim": out_dim, "hidden": hidden,
                        "n_layers": n_layers, "dropout": dropout, "activation": activation,
                        "speaker_dim": speaker_dim, "concat_after": concat_after,
                        "output": output, "skip": skip, "frontend": frontend,
                        "conv_channels": list(conv_channels), "conv_kernel": conv_kernel,
                        "conv_strides": list(conv_strides), "rnn": rnn,
                        "rnn_hidden": rnn_hidden, "rnn_layers": rnn_layers,
                        "rnn_after": rnn_after, "rnn_bidirectional": rnn_bidirectional}
        if fusion != "concat":
            self.hparams["fusion"] = fusion
        # new options only enter hparams when used, so older checkpoints rebuild as before
        if frontend == "conv2d":
            self.hparams.update(conv2d_channels=list(conv2d_channels),
                                conv2d_kernel=list(conv2d_kernel),
                                conv2d_strides=[list(st) for st in conv2d_strides],
                                conv2d_time_out=conv2d_time_out)
        if centre is not None:
            self.hparams["centre"] = centre
        self.speaker_dim, self.concat_after, self.output = speaker_dim, concat_after, output
        self.skip, self.frontend = skip, frontend
        self.rnn_after = rnn_after if rnn != "none" else None
        frames, rest = divmod(in_dim, out_dim)
        first = in_dim
        if frontend == "conv":
            if rest:
                raise ValueError(f"a conv frontend needs whole {out_dim}-bin frames, got {in_dim}")
            convs, c = [], frames
            for width, stride in zip(conv_channels, conv_strides):
                convs += [nn.Conv1d(c, width, conv_kernel, stride=stride,
                                    padding=conv_kernel // 2), nn.ReLU()]
                c = width
            self.conv = nn.Sequential(*convs)
            self.frames = frames
            with torch.no_grad():
                first = self.conv(torch.zeros(1, frames, out_dim)).numel()
        elif frontend == "conv2d":
            if rest:
                raise ValueError(f"a conv2d frontend needs whole {out_dim}-bin frames, got {in_dim}")
            if len(conv2d_channels) != len(conv2d_strides):
                raise ValueError("one (time, frequency) stride per conv2d layer")
            kt, kf = conv2d_kernel
            convs, c = [], 1
            for width, (st, sf) in zip(conv2d_channels, conv2d_strides):
                convs += [nn.Conv2d(c, width, (kt, kf), stride=(st, sf),
                                    padding=(kt // 2, kf // 2)), nn.ReLU()]
                c = width
            convs.append(nn.AdaptiveAvgPool2d((conv2d_time_out, None)))
            self.conv = nn.Sequential(*convs)
            self.frames = frames
            with torch.no_grad():
                first = self.conv(torch.zeros(1, 1, frames, out_dim)).numel()
        self.recurrent = None
        rnn_out = 0
        if rnn != "none":
            cls = nn.LSTM if rnn == "lstm" else nn.GRU
            self.recurrent = cls(hidden, rnn_hidden, rnn_layers, batch_first=True,
                                 bidirectional=rnn_bidirectional,
                                 dropout=dropout if rnn_layers > 1 else 0.0)
            rnn_out = rnn_hidden * (2 if rnn_bidirectional else 1)
        # width of what reaches each dense layer, before the speaker feature joins
        base = [first] + [rnn_out if i == self.rnn_after else hidden for i in range(1, n_layers)]
        cat = speaker_dim if fusion in ("concat", "both") else 0
        self.cat_at = concat_after if cat else None
        self.layers = nn.ModuleList(
            nn.Linear(base[i] + (cat if i == self.cat_at else 0), hidden)
            for i in range(n_layers))
        self.film = None
        if speaker_dim and fusion != "concat":
            # gamma and beta of the LayerNorm output in front of blocks concat_after..n_layers-1
            self.film = nn.ModuleList(nn.Linear(speaker_dim, 2 * base[i])
                                      for i in range(concat_after, n_layers))
            for f in self.film:
                nn.init.zeros_(f.weight)
                nn.init.zeros_(f.bias)
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, out_dim)
        if skip:
            # one LayerNorm in front of every block and one in front of the output;
            # a block whose input is not *hidden* wide (right after the RNN) adds no residual
            self.norms = nn.ModuleList([nn.LayerNorm(base[i]) for i in range(1, n_layers)]
                                       + [nn.LayerNorm(hidden)])
            self.residual = [i > 0 and base[i] == hidden for i in range(n_layers)]
        if output != "mapping":
            if rest or (centre is None and frames % 2 == 0):
                raise ValueError(f"{output} output needs whole {out_dim}-bin frames, and an odd "
                                 f"number of them unless centre is given; got in_dim {in_dim}")
            c = frames // 2 if centre is None else centre
            if not 0 <= c < frames:
                raise ValueError(f"centre must index one of the {frames} input frames, got {c}")
            self.centre = slice(c * out_dim, (c + 1) * out_dim)
            self.register_buffer("in_mean", torch.zeros(out_dim))
            self.register_buffer("in_std", torch.ones(out_dim))

    def set_input_stats(self, mean, std) -> None:
        """Standardiser mean and std of one input frame (residual and mask outputs)."""
        if self.output == "mapping":
            raise ValueError("a mapping network does not use the input statistics")
        self.in_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.in_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x: torch.Tensor, speaker: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.speaker_dim and speaker is None:
            raise ValueError("this SpE-DDAE needs the speaker feature")
        one_sequence = self.recurrent is not None and x.dim() == 2
        if one_sequence:
            x = x[None]
            speaker = speaker[None] if speaker is not None else None
        h = x
        if self.frontend == "conv":
            lead = x.shape[:-1]
            h = self.conv(x.reshape(-1, self.frames, x.shape[-1] // self.frames))
            h = h.reshape(*lead, -1)
        elif self.frontend == "conv2d":
            lead = x.shape[:-1]
            h = self.conv(x.reshape(-1, 1, self.frames, x.shape[-1] // self.frames))
            h = h.reshape(*lead, -1)
        for i, layer in enumerate(self.layers):
            if i == self.rnn_after:
                h = self.drop(self.recurrent(h)[0])
            if self.skip and i > 0:
                z = self.norms[i - 1](h)
                if self.film is not None and i >= self.concat_after:
                    gamma, beta = self.film[i - self.concat_after](speaker).chunk(2, dim=-1)
                    z = z * (1 + gamma) + beta
                if self.speaker_dim and i == self.cat_at:
                    z = torch.cat([z, speaker], dim=-1)
                z = self.drop(self.act(layer(z)))
                h = h + z if self.residual[i] else z
                continue
            if self.speaker_dim and i == self.cat_at:
                h = torch.cat([h, speaker], dim=-1)
            h = self.drop(self.act(layer(h)))
        z = self.out(self.norms[-1](h) if self.skip else h)
        if self.output != "mapping":
            centre = x[..., self.centre] * self.in_std + self.in_mean   # noisy log power, centre frame
            if self.output == "residual":
                z = centre + z
            else:
                z = centre + F.logsigmoid(z) * (2.0 / _LOG10)          # + log10 of the power mask sigmoid(z)^2
        return z[0] if one_sequence else z


def init_kaiming_(dae: DAE) -> None:
    """He initialisation of the hidden layers (for ReLU networks); biases 0.

    FiLM layers go back to 0, so the network starts unmodulated.
    """
    for layer in dae.layers:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)
    for f in dae.film or ():
        nn.init.zeros_(f.weight)
        nn.init.zeros_(f.bias)


def init_passthrough_(dae: DAE) -> None:
    """Start a residual network at the identity and a mask network near 0 dB gain."""
    if dae.output == "mapping":
        raise ValueError("a mapping network cannot start as a pass-through")
    nn.init.zeros_(dae.out.weight)
    nn.init.constant_(dae.out.bias, 4.0 if dae.output == "mask" else 0.0)   # sigmoid(4) = 0.982
