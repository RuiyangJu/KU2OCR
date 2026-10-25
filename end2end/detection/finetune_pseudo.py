"""Fine-tune for exactly 200 epochs and select the highest NDL training mAP50-95."""

import argparse
from functools import partial
import json
import math
import sys
from pathlib import Path


BASE = Path(__file__).resolve().parent
DETECTION_DIR = BASE.parents[1] / "detection"
# Reuse the patched YOLO checkout from the original directory.
# Resolve from this file so direct invocation works from any working directory.
sys.path.insert(0, str(DETECTION_DIR))
DEFAULT_MODEL = BASE / "yolo11l_final_177epochs/final_model.pt"
DEFAULT_DATA = BASE / "dataset_ndl"
DEFAULT_REPLAY_ROOT = DETECTION_DIR / "dataset_codh"
DEFAULT_REPLAY_RATIO = 0.25
DEFAULTS = {
    "epochs": 200, "batch": 16, "imgsz": 1280, "device": "0", "workers": 8,
    "optimizer": "SGD", "lr0": 0.001, "lrf": 0.01, "patience": 0,
    "freeze": 0, "warmup_epochs": 3.0, "save_period": -1, "max_det": 3000,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model", type=Path, help=f"Initial .pt weights (default: {DEFAULT_MODEL})")
    weights.add_argument("--resume", type=Path, help="Resume an interrupted run from its weights/last.pt")
    parser.add_argument("--data", type=Path,
                        help=f"NDL YAML or directory containing one data.yaml (default: {DEFAULT_DATA})")
    parser.add_argument("--replay-ratio", type=float, help="CODH / total images per epoch, in [0, 1); default: 0.25")
    parser.add_argument("--replay-root", type=Path, help=f"Full CODH dataset root (images/ and labels/; no folds); default: {DEFAULT_REPLAY_ROOT}")
    parser.add_argument("--early-stop", choices=("train-fitness",),
                        help="Select best by NDL training mAP50-95; early stopping is disabled")
    parser.add_argument("--output", type=Path, help="Exact output directory for a new run; must be new or empty; replaces --project/--name")
    parser.add_argument("--project", type=Path, help=f"Default: {BASE / 'runs/finetune'}")
    parser.add_argument("--name", help="Default: finetune_<initial checkpoint stem>_replay<percent>")
    for name in ("epochs", "batch", "imgsz", "workers", "patience", "freeze", "save-period", "max-det"):
        fixed = name in ("epochs", "patience", "save-period")
        help_text = ("Fixed at 200 epochs" if name == "epochs" else
                     "Fixed at 0: disable early stopping" if name == "patience" else
                     "Fixed at -1: save only weights/last.pt and weights/best.pt" if name == "save-period" else
                     f"New-run default: {DEFAULTS[name.replace('-', '_')]}")
        parser.add_argument("--" + name, type=int, help=help_text,
                            **({"choices": (DEFAULTS[name.replace('-', '_')],)} if fixed else {}))
    for name in ("lr0", "lrf", "warmup-epochs"):
        parser.add_argument("--" + name, type=float, help=f"New-run default: {DEFAULTS[name.replace('-', '_')]}")
    parser.add_argument("--optimizer", choices=("SGD", "Adam", "AdamW"), help="Default: SGD")
    parser.add_argument("--device", help="GPU indices or cpu; new-run default: 0")
    parser.add_argument("--seed", type=int, help="New-run default: 123")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Check paths/options without loading or training a model")
    args = parser.parse_args(argv)
    if args.output is not None and (args.project is not None or args.name is not None):
        parser.error("--output cannot be combined with --project or --name")
    if args.replay_ratio is not None and (not math.isfinite(args.replay_ratio) or not 0 <= args.replay_ratio < 1):
        parser.error("--replay-ratio must be in [0, 1), e.g. 0.25")
    if not args.resume and args.data is None:
        args.data = DEFAULT_DATA
    if args.resume:
        # This checkout restores all training settings from the checkpoint.
        allowed = {"resume", "data", "batch", "imgsz", "device", "dry_run"}
        unsupported = ["--" + key.replace("_", "-") for key, value in vars(args).items()
                       if key not in allowed and value is not None and value is not False]
        if unsupported:
            parser.error("--resume restores checkpoint settings; remove " + ", ".join(unsupported)
                         + "; use --model for a new run with different settings")
    return args


def existing_file(path, suffixes, label):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"{label} must use {', '.join(suffixes)}: {path}")
    return path


def training_options(args):
    weights = existing_file(args.resume or args.model or DEFAULT_MODEL, (".pt",), "YOLO checkpoint")
    from replay_data import resolve_data_yaml
    data = resolve_data_yaml(args.data) if args.data else None
    if args.resume:
        options = {"resume": str(weights)}
        for key in ("batch", "imgsz", "device"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        if data:
            options["data"] = str(data)
    else:
        options = {key: getattr(args, key) if getattr(args, key) is not None else value
                   for key, value in DEFAULTS.items()}
        options.update(plots=False)
        options.update(
            data=str(data),
            project=str((args.project or BASE / "runs/finetune").expanduser().resolve()),
            name=(args.name if args.name is not None else
                  f"finetune_{weights.stem}_replay{100*(DEFAULT_REPLAY_RATIO if args.replay_ratio is None else args.replay_ratio):g}"),
            seed=args.seed if args.seed is not None else 123,
            resume=False, exist_ok=False, save=True, val=True, amp=not args.no_amp,
            # Small learning rate; disable transformations that distort OCR geometry.
            warmup_bias_lr=0.0, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
            fliplr=0.0, flipud=0.0, degrees=0.0, shear=0.0, perspective=0.0,
            scale=0.1, translate=0.05, hsv_h=0.0, hsv_s=0.0, hsv_v=0.1,
        )
    if args.output is not None:
        output = args.output.expanduser().resolve()
        if not output.name:
            raise ValueError("--output must name a training directory")
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError(f"--output must be a new or empty directory: {output}; use --resume to continue an existing run")
        options.update(project=str(output.parent), name=output.name, exist_ok=True)
    for key in ("epochs", "batch", "imgsz", "max_det"):
        if key in options and options[key] < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be >= 1")
    for key in ("workers", "patience", "freeze"):
        if key in options and options[key] < 0:
            raise ValueError(f"--{key} must be >= 0")
    if options.get("imgsz", 1280) % 32:
        raise ValueError("--imgsz must be a multiple of 32")
    for key in ("lr0", "lrf", "warmup_epochs"):
        if key in options and not math.isfinite(options[key]):
            raise ValueError(f"--{key.replace('_', '-')} must be finite")
    if "lr0" in options and options["lr0"] <= 0:
        raise ValueError("--lr0 must be > 0")
    if "lrf" in options and not 0 < options["lrf"] <= 1:
        raise ValueError("--lrf must be in (0, 1]")
    if options.get("warmup_epochs", 0) < 0:
        raise ValueError("--warmup-epochs must be >= 0")
    if "save_period" in options and options["save_period"] != -1 and options["save_period"] < 1:
        raise ValueError("--save-period must be -1 (disabled) or >= 1")
    if "name" in options and (Path(options["name"]).name != options["name"] or options["name"] in (".", "..", "")):
        raise ValueError("--name must be a single directory name")
    return weights, options


def main(argv=None):
    args = parse_args(argv)
    weights, options = training_options(args)
    from replay_data import make_plan, plan_report, restore_plan

    replay_plan = None
    if not args.resume:
        ratio = DEFAULT_REPLAY_RATIO if args.replay_ratio is None else args.replay_ratio
        replay_plan = make_plan(options['data'], args.replay_root or DEFAULT_REPLAY_ROOT, ratio, options['seed'])
        if (isinstance(options['device'], (list, tuple)) and len(options['device']) > 1) or ',' in str(options['device']):
            raise ValueError('Detection replay currently supports one GPU or CPU')

    if args.resume:
        stopping = {'mode': 'restore_from_checkpoint'}
    else:
        stopping = {'mode': 'train-fitness', 'metric': 'mAP50-95 on NDL train', 'patience': options['patience'],
                    'max_epochs': options['epochs'], 'evaluation': 'fixed NDL training images with pseudo labels',
                    'evaluation_images': len(replay_plan['pseudo_files']), 'improvement': 'strictly higher, full precision'}
        print(f"Fixed training duration: {options['epochs']} epochs; early stopping disabled; "
              "evaluate NDL training AP50:95 every epoch and save the strictly highest mAP50-95.")
    print(json.dumps({"checkpoint": str(weights), "train": options, "early_stopping": stopping,
                      "replay": plan_report(replay_plan) if replay_plan else {"mode": "restore_from_checkpoint"}},
                     ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run complete: paths/options checked; new-run image lists and YOLO labels checked; weights were not loaded; no training files written.")
        return

    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    if model.task != "detect":
        raise ValueError(f"Expected detection weights; checkpoint task is {model.task!r}")
    # New runs use standard YOLO loss; retired monitor metadata must not carry over.
    for retired_marker in ('count_weighting', 'train_loss_stopping'):
        if getattr(model.model, retired_marker, None) is not None:
            if args.resume:
                raise ValueError(f'Resume does not support the retired {retired_marker} configuration; '
                                 'use --model <checkpoint> for a new run with standard YOLO loss')
            delattr(model.model, retired_marker)
    if args.resume:
        saved_args = model.model.args
        monitor = getattr(model.model, 'train_fitness_monitor', None)
        if (saved_args.get('epochs') != DEFAULTS['epochs']
                or saved_args.get('patience') != 0 or not monitor
                or monitor.get('metric') != 'mAP50-95 on NDL train'
                or monitor.get('patience') != 0):
            raise ValueError('Resume requires a 200-epoch mAP50-95 run with patience=0; '
                             'use --model <checkpoint> to start a new fixed 200-epoch run')
    marker = getattr(model.model, 'detection_replay', None)
    if args.resume and marker is not None:
        replay_plan = restore_plan(weights, marker, options.get('data'))
        device = options.get('device', model.model.args.get('device', '0'))
        if (isinstance(device, (list, tuple)) and len(device) > 1) or ',' in str(device):
            raise ValueError('Detection replay currently supports one GPU or CPU')
        print(json.dumps({'restored_replay': plan_report(replay_plan)}, indent=2))
    print("Labels must cover every character in each image; standard YOLO training does not consume valid_masks.")
    if replay_plan is None:
        raise ValueError('Training AP requires the saved NDL/replay data plan')
    from train_fitness import TrainFitnessTrainer
    trainer = partial(TrainFitnessTrainer, replay_plan=replay_plan)
    model.train(trainer=trainer, **options)
    print(f"Fine-tuning output: {model.trainer.save_dir}")
    # Only weights/last.pt and weights/best.pt are saved.


if __name__ == "__main__":
    main()
