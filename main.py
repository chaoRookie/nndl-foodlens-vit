"""FoodLens 任务一统一命令行入口：提供 train（训练）、infer（图片推理，支持多张）、eval（验证集评测）三个子命令。"""

import argparse
from pathlib import Path

from config import add_config_arguments, config_from_args
from data import CaptionTokenizer
from infer import caption_images, load_model_from_checkpoint
from metrics import ALL_METRICS, evaluate_checkpoint, evaluate_run_epochs
from train import LAST_CHECKPOINT, train

RESUME_LAST = "last"
STRATEGIES = ("beam", "greedy")
EVAL_SPLITS = ("val", "train", "test")


def build_parser():
    parser = argparse.ArgumentParser(prog="main.py")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = add_config_arguments(commands.add_parser("train"))
    train_parser.add_argument("--resume", nargs="?", const=RESUME_LAST, default=None)
    train_parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--num-workers", dest="num_workers", type=int, default=0)
    train_parser.add_argument("--prefetch-factor", dest="prefetch_factor", type=int, default=None)
    train_parser.add_argument("--stop-after-epoch", dest="stop_after_epoch", type=int, default=None)
    train_parser.add_argument("--log-every", dest="log_every", type=int, default=50)
    infer_parser = add_config_arguments(commands.add_parser("infer"))
    infer_parser.add_argument("--checkpoint", type=Path, required=True)
    infer_parser.add_argument("--image", dest="images", type=Path, action="append", required=True)
    infer_parser.add_argument("--strategy", choices=STRATEGIES, default=None)
    infer_parser.add_argument("--device", default=None)
    eval_parser = add_config_arguments(commands.add_parser("eval"))
    eval_parser.add_argument("--checkpoint", type=Path, default=None)
    eval_parser.add_argument("--run-dir", dest="run_dir", type=Path, default=None)
    eval_parser.add_argument("--split", choices=EVAL_SPLITS, default="val")
    eval_parser.add_argument("--strategy", choices=STRATEGIES, default=None)
    eval_parser.add_argument("--beam-size", dest="beam_size", type=int, default=None)
    eval_parser.add_argument("--length-penalty-alpha", dest="length_penalty_alpha", type=float, default=None)
    eval_parser.add_argument("--device", default=None)
    eval_parser.add_argument("--num-workers", dest="num_workers", type=int, default=0)
    eval_parser.add_argument("--metrics", nargs="+", default=list(ALL_METRICS))
    eval_parser.add_argument("--no-ptb", dest="use_ptb", action="store_false")
    eval_parser.add_argument("--no-cache", dest="use_cache", action="store_false")
    eval_parser.add_argument("--allow-test-seal-break", dest="allow_test_seal_break", action="store_true")
    eval_parser.add_argument("--eval-out", dest="eval_out", type=Path, default=None)
    return parser


def run_train(args, base_config=None):
    config = config_from_args(args, base_config)
    resume_from = args.resume
    if resume_from == RESUME_LAST:
        resume_from = Path(config.output_dir) / LAST_CHECKPOINT
    return train(
        config=config,
        device=args.device,
        resume_from=resume_from,
        pretrained=args.pretrained,
        stop_after_epoch=args.stop_after_epoch,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        log_every=args.log_every,
    )


def run_infer(args):
    encoder, decoder, config, _ = load_model_from_checkpoint(args.checkpoint, device=args.device)
    config = config_from_args(args, config)
    tokenizer = CaptionTokenizer.load(config.tokenizer_path, config)
    captions = caption_images(args.images, encoder, decoder, tokenizer, config, strategy=args.strategy)
    for image, caption in zip(args.images, captions):
        print(f"{image}\t{caption}")
    return captions


def run_eval(args, base_config=None):
    config = config_from_args(args, base_config) if base_config is not None else None
    if args.run_dir is not None:
        return evaluate_run_epochs(
            args.run_dir,
            config=config,
            device=args.device,
            num_workers=args.num_workers,
            metrics=tuple(args.metrics),
            use_ptb=args.use_ptb,
            output_dir=args.eval_out,
        )
    if args.checkpoint is None:
        raise ValueError("eval requires either --checkpoint or --run-dir")
    overrides = {}
    if args.beam_size is not None:
        overrides["beam_size"] = args.beam_size
    if args.length_penalty_alpha is not None:
        overrides["length_penalty_alpha"] = args.length_penalty_alpha
    return evaluate_checkpoint(
        args.checkpoint,
        config=config,
        split=args.split,
        allow_test_seal_break=args.allow_test_seal_break,
        strategy=args.strategy,
        device=args.device,
        num_workers=args.num_workers,
        metrics=tuple(args.metrics),
        use_ptb=args.use_ptb,
        use_cache=args.use_cache,
        output_dir=args.eval_out,
        **overrides,
    )


def main(argv=None, base_config=None):
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return run_train(args, base_config)
    if args.command == "eval":
        return run_eval(args, base_config)
    return run_infer(args)


if __name__ == "__main__":
    main()
