"""Command-line interface: audioclf {generate-data,train,predict}."""
   
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import Config
from .predict import predict_file
from .synthetic import generate_dataset
from .train import train_and_save


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="audioclf", description="Sound classification from WAV files.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="Write labelled synthetic WAV files.")
    gen.add_argument("--per-class", type=int, default=100)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--out", type=Path, default=Path("dataset"))

    train = sub.add_parser("train", help="Train classifiers on a folder of labelled WAVs.")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--artifacts", type=Path, default=Path("artifacts"))

    pred = sub.add_parser("predict", help="Classify one WAV file.")
    pred.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    pred.add_argument("--audio", type=Path, required=True)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()

    if args.command == "generate-data":
        generate_dataset(args.out, per_class=args.per_class, cfg=cfg, seed=args.seed)
        print(f"Wrote {args.per_class} clips per class to {args.out}")

    elif args.command == "train":
        cfg = replace(cfg, artifacts_dir=args.artifacts)
        print(json.dumps(train_and_save(args.data, cfg), indent=2))

    elif args.command == "predict":
        print(json.dumps(predict_file(args.model, args.audio, cfg), indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
