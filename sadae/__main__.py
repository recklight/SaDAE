"""Command line: ``python -m sadae [--config FILE] [--run NAME] <command>``.

Pipeline order: [stage-noise ->] prepare -> features -> train sfe -> train spe / train ddae
-> evaluate. ``speaker-swap`` re-enhances the test set with swapped speaker features;
``probe`` reads out what the pooled speaker feature encodes.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from sadae.config import load_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sadae",
                                     description="SaDAE reproduction (Interspeech 2019)")
    parser.add_argument("--config", default="configs/v7.yaml")
    parser.add_argument("--run", help="run name; outputs go to runs/<run>/ (default: config stem)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. model.dropout=0.2")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="stage TIMIT and the noises, synthesise the noisy sets")
    prep.add_argument("--splits", nargs="+",
                      choices=["train", "test", "test_seen", "test_tsi", "test_libri"],
                      help="rebuild only these (default: all); the rest stay as they are")
    sub.add_parser("stage-noise", help="make the derived training noises (data.derived_noises)")
    sub.add_parser("features", help="training frames, SFE labels, input standardiser")
    train = sub.add_parser("train", help="sfe first, then spe and/or ddae")
    train.add_argument("model", choices=["sfe", "spe", "ddae", "mpsenet"],
                       help="mpsenet: waveform training on VoiceBank+DEMAND (config section wave)")
    train.add_argument("--epochs", type=int, help="override the config's epoch count")
    train.add_argument("--limit-batches", type=int,
                       help="batches per epoch (smoke tests); for mpsenet, steps in all")
    ev = sub.add_parser("evaluate", help="score systems on the test set")
    ev.add_argument("systems", nargs="*", default=["noisy", "ddae", "spe"],
                    help="any of: noisy ddae spe mpsenet (runs/<run>/mpsenet.pt), "
                         "oracle_mask oracle_lps (upper bounds with the noisy phase)")
    ev.add_argument("--limit", type=int, help="only the first N test files")
    ev.add_argument("--save-wavs", action="store_true", help="also write the enhanced audio")
    ev.add_argument("--split", default="test", choices=["test", "test_seen", "test_tsi", "test_libri"],
                    help="test: unseen noises (the paper's); test_seen: noises from training; "
                         "test_tsi: one competing talker; test_libri: the held-out set "
                         "(prepare --splits test_tsi / test_libri)")
    se = sub.add_parser("sfe-eval", help="speaker identification / embedding quality of SFEs")
    se.add_argument("runs", nargs="*",
                    help="runs whose sfe.pt to read (default: the SFE this config uses)")
    se.add_argument("--sets", nargs="+", default=["closed", "sa", "dev", "core"],
                    choices=["closed", "sa", "dev", "core"])
    sw = sub.add_parser("speaker-swap",
                        help="enhance test with the speaker feature taken from other recordings")
    sw.add_argument("--conditions", nargs="+", default=None,
                    help="any of the conditions in sadae.swap.CONDITIONS (default: all)")
    sw.add_argument("--fraction", type=float, default=1.0,
                    help="score this share of every talker x noise x SNR cell")
    sw.add_argument("--limit", type=int, help="only the first N chosen files")
    sw.add_argument("--seed", type=int, default=2019, help="seed of the source pairing")
    sw.add_argument("--split", default="test", choices=["test", "test_seen", "test_tsi", "test_libri"])
    pr = sub.add_parser("probe", help="linear probes of the pooled speaker feature")
    pr.add_argument("--split", default="test", choices=["test", "test_seen", "test_tsi", "test_libri"])
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, name=args.run, overrides=args.overrides)

    if args.command == "prepare":
        from sadae import prepare
        print(json.dumps(prepare.run(cfg, args.splits or prepare.SPLITS), indent=2,
                         ensure_ascii=False))
    elif args.command == "stage-noise":
        from sadae import noise
        print(json.dumps(noise.stage_derived(cfg), indent=2, ensure_ascii=False))
    elif args.command == "features":
        from sadae import features
        features.run(cfg)
    elif args.command == "train":
        from sadae import train
        if args.model == "sfe":
            train.train_sfe(cfg, args.epochs, args.limit_batches)
        elif args.model == "mpsenet":
            from sadae import wave_train
            wave_train.train(cfg, args.epochs, args.limit_batches)
        else:
            train.train_dae(cfg, args.model, args.epochs, args.limit_batches)
    elif args.command == "evaluate":
        from sadae import evaluate
        unknown = set(args.systems) - set(evaluate.SYSTEMS)
        if unknown:
            parser.error(f"unknown system(s): {', '.join(sorted(unknown))}")
        df = evaluate.evaluate(cfg, args.systems, args.limit, args.save_wavs, args.split)
        print(evaluate.summary(df, args.split))
    elif args.command == "sfe-eval":
        from sadae import sfe_eval
        runs = args.runs or [cfg.sfe_path.parent.name]
        print(sfe_eval.table(sfe_eval.evaluate(cfg, runs, args.sets)))
    elif args.command == "speaker-swap":
        from sadae import swap
        conditions = args.conditions or list(swap.CONDITIONS)
        unknown = set(conditions) - set(swap.CONDITIONS)
        if unknown:
            parser.error(f"unknown condition(s): {', '.join(sorted(unknown))}")
        df = swap.run(cfg, conditions, args.fraction, args.limit, args.seed, split=args.split)
        print(swap.summary(df))
    elif args.command == "probe":
        from sadae import probe
        result = probe.run(cfg, args.split)
        print(probe.summary(result["table"], result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
