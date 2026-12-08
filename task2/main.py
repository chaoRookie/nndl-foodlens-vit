import argparse
import json
from pathlib import Path

from task2.config import Task2Config
from task2.data import (
    IngredientVocab,
    Seq2SeqJsonTokenizer,
    build_split_task2,
    load_jsonl_records,
)


def cmd_prepare(args):
    cfg = Task2Config(data_root=args.data_root)
    split_path = cfg.resolve_path(args.split_path or cfg.split_path)
    vocab_path = cfg.resolve_path(args.vocab_path or cfg.vocab_path)
    seq2seq_path = cfg.resolve_path(args.seq2seq_vocab_path or cfg.seq2seq_vocab_path)

    split_payload = build_split_task2(
        args.data_root,
        output_path=split_path,
        verify_images=not args.skip_image_verify,
    )
    train_records = load_jsonl_records(args.data_root, "train")
    vocab = IngredientVocab.build_from_records(train_records)
    vocab.save(vocab_path)

    seq2seq_size = None
    if not args.skip_seq2seq_vocab:
        s2s = Seq2SeqJsonTokenizer.train_from_records(train_records, vocab_size=cfg.seq2seq_vocab_size)
        s2s.save(seq2seq_path)
        seq2seq_size = len(s2s)

    print(
        json.dumps(
            {
                "split_path": str(split_path),
                "vocab_path": str(vocab_path),
                "vocab_size": len(vocab),
                "seq2seq_vocab_path": str(seq2seq_path) if seq2seq_size else None,
                "seq2seq_vocab_size": seq2seq_size,
                "counts": split_payload["counts"],
            },
            ensure_ascii=False,
        )
    )


def cmd_train(args):
    from task2.train import train_task2

    cfg = Task2Config(
        data_root=args.data_root,
        output_dir=args.output_dir,
        arch=args.arch,
        use_sam=args.use_sam,
        use_da2=args.use_da2,
        geo_feature_dir=args.geo_feature_dir or "",
        task1_checkpoint=args.task1_checkpoint or "",
        vit_pretrained=not args.no_pretrained,
        exclude_outliers=not args.keep_outliers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        early_stop_patience=args.patience,
        amp_dtype=args.amp_dtype,
        enc_lr=args.enc_lr,
        dec_lr=args.dec_lr,
        lambda_name=args.lambda_name,
        lambda_item=args.lambda_item,
        lambda_global=args.lambda_global,
    )
    meta = train_task2(cfg, device=args.device, resume=not args.no_resume)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def cmd_infer(args):
    from task2.infer import predict_split

    _, summary = predict_split(
        checkpoint_path=args.checkpoint,
        split=args.split,
        out_pred_path=args.out_pred,
        out_eval_dir=args.out_eval_dir,
        data_root=args.data_root,
        geo_feature_dir=args.geo_feature_dir,
        device=args.device,
        allow_test_unseal=args.allow_test_unseal,
        compute_text_metrics=not args.skip_text_metrics,
        use_ptb=not args.no_ptb,
        batch_size=args.batch_size,
    )
    if summary is not None:
        p = summary["primary_valid_only"]
        print(
            json.dumps(
                {
                    "split": args.split,
                    "valid_json_rate": round(p["valid_json_rate"], 4),
                    "micro_f1": round(p["micro_f1"], 4),
                    "sample_avg_f1": round(p["sample_avg_f1"], 4),
                    "raw_mean_mse": round(p["raw_mean_mse"], 2),
                    "normalized_mean_mse": round(p["normalized_mean_mse"], 4),
                    "matched_item_weight_mae": round(p["matched_item_weight_mae"], 2),
                    "text_metrics": p["text_metrics"],
                },
                ensure_ascii=False,
            )
        )


def build_parser():
    parser = argparse.ArgumentParser(description="FoodLens Task 2 unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--data-root", required=True)
    p_prep.add_argument("--split-path", default=None)
    p_prep.add_argument("--vocab-path", default=None)
    p_prep.add_argument("--seq2seq-vocab-path", default=None)
    p_prep.add_argument("--skip-image-verify", action="store_true")
    p_prep.add_argument("--skip-seq2seq-vocab", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data-root", required=True)
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--arch", choices=("b2", "seq2seq"), default="b2")
    p_tr.add_argument("--use-sam", action="store_true")
    p_tr.add_argument("--use-da2", action="store_true")
    p_tr.add_argument("--geo-feature-dir", default="")
    p_tr.add_argument("--task1-checkpoint", default="")
    p_tr.add_argument("--no-pretrained", action="store_true")
    p_tr.add_argument("--keep-outliers", action="store_true")
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--num-workers", type=int, default=4)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--patience", type=int, default=8)
    p_tr.add_argument("--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    p_tr.add_argument("--enc-lr", type=float, default=3e-5)
    p_tr.add_argument("--dec-lr", type=float, default=3e-4)
    p_tr.add_argument("--lambda-name", type=float, default=1.0)
    p_tr.add_argument("--lambda-item", type=float, default=1.0)
    p_tr.add_argument("--lambda-global", type=float, default=2.0)
    p_tr.add_argument("--device", default=None)
    p_tr.add_argument("--no-resume", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    p_inf = sub.add_parser("infer")
    p_inf.add_argument("--checkpoint", required=True)
    p_inf.add_argument("--data-root", required=True)
    p_inf.add_argument("--split", choices=("val", "test"), default="val")
    p_inf.add_argument("--out-pred", required=True)
    p_inf.add_argument("--out-eval-dir", default=None)
    p_inf.add_argument("--geo-feature-dir", default=None)
    p_inf.add_argument("--device", default=None)
    p_inf.add_argument("--batch-size", type=int, default=None)
    p_inf.add_argument("--allow-test-unseal", action="store_true")
    p_inf.add_argument("--skip-text-metrics", action="store_true")
    p_inf.add_argument("--no-ptb", action="store_true")
    p_inf.set_defaults(func=cmd_infer)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
