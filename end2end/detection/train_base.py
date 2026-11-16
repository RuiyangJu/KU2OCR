import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import yaml


OUTPUT_DIR = Path(__file__).resolve().parent
DETECTION_DIR = OUTPUT_DIR.parents[1] / "detection"
MODEL_YAML = DETECTION_DIR / "ultralytics/cfg/models/11/yolo11l.yaml"
DEFAULT_DATA = DETECTION_DIR / "dataset_codh/folds/fold0/data.yaml"
EPOCHS = 177
LR_SCHEDULE_EPOCHS = 1000  # Preserve the schedule used by detection/train.py.


def prepare_data(source_yaml, output_dir):
    source_yaml = Path(source_yaml).resolve()
    with source_yaml.open(encoding="utf-8") as stream:
        source = yaml.safe_load(stream)
    root = Path(source.get("path", source_yaml.parent))
    if not root.is_absolute():
        root = source_yaml.parent / root
    root = root.resolve()

    images = {}
    counts = {}
    for split in ("train", "val"):
        entries = source[split]
        entries = entries if isinstance(entries, list) else [entries]
        split_images = set()
        for entry in entries:
            manifest = root / entry
            with manifest.open(encoding="utf-8") as stream:
                for line in stream:
                    line = line.strip()
                    if not line:
                        continue
                    image = Path(line)
                    if line.startswith("./"):
                        image = manifest.parent / line[2:]
                    elif not image.is_absolute():
                        image = root / image
                    image = image.resolve()
                    if not image.is_file():
                        raise FileNotFoundError(f"Image does not exist: {image}")
                    split_images.add(image)
                    images.setdefault(image, None)
        counts[split] = len(split_images)
    if not images:
        raise ValueError("No images found in train or val.")

    for image in images:
        if image.suffix.lower() in {".jpg", ".jpeg"}:
            with image.open("rb") as stream:
                stream.seek(-2, os.SEEK_END)
                if stream.read() != b"\xff\xd9":
                    raise ValueError(f"Corrupted JPEG end marker; inspect the image separately before training: {image}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "train_all.txt"
    manifest.write_text("".join(f"{image}\n" for image in images), encoding="utf-8")
    merged_yaml = output_dir / "data_all.yaml"
    merged = {
        "path": str(root),
        "train": str(manifest),
        "val": str(manifest),
    }
    for key in ("names", "nc"):
        if key in source:
            merged[key] = source[key]
    if "names" not in merged and "nc" not in merged:
        raise ValueError(f"The data configuration is missing names or nc: {source_yaml}")
    merged_yaml.write_text(yaml.safe_dump(merged, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = {
        "model": "yolo11l", "epochs": EPOCHS,
        "lr_schedule_epochs": LR_SCHEDULE_EPOCHS, "close_mosaic": 0,
        "original_train_samples": counts["train"], "original_valid_samples": counts["val"],
        "training_samples": len(images), "validation_enabled": False,
        "early_stopping_enabled": False, "source_yaml": str(source_yaml),
        "classes": merged.get("names"), "all_image_paths_verified": True,
    }
    (output_dir / "data_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Original train: {counts['train']}, original valid: {counts['val']}, merged unique images: {len(images)}")
    print(f"Full dataset configuration: {merged_yaml}")
    return merged_yaml


def make_trainer():
    from torch.optim.lr_scheduler import LambdaLR

    from ultralytics.data import dataset as dataset_module
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    class FinalTrainer(DetectionTrainer):
        def _setup_scheduler(self):
            # Train for 177 epochs using the original 1000-epoch linear LR schedule.
            self.lf = lambda x: max(1 - x / LR_SCHEDULE_EPOCHS, 0) * (1.0 - self.args.lrf) + self.args.lrf
            self.scheduler = LambdaLR(self.optimizer, lr_lambda=self.lf)

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            self.metrics = {}

        def build_dataset(self, img_path, mode="train", batch=None):
            cache_path = self.save_dir / "labels.cache"
            load_cache = dataset_module.load_dataset_cache_file
            save_cache = dataset_module.save_dataset_cache_file
            with (
                patch.object(dataset_module, "load_dataset_cache_file", lambda path: load_cache(cache_path)),
                patch.object(
                    dataset_module,
                    "save_dataset_cache_file",
                    lambda prefix, path, data, version: save_cache(prefix, cache_path, data, version),
                ),
            ):
                return super().build_dataset(img_path, mode, batch)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                return self.train_loader 
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def validate(self):
            self.best_fitness = 0.0
            return self.metrics, 0.0  

        def final_eval(self):
            for checkpoint in (self.last, self.best):
                if checkpoint.exists():
                    strip_optimizer(checkpoint, updates={
                        "training_epoch": self.epoch + 1,
                        "lr_schedule_epochs": LR_SCHEDULE_EPOCHS,
                        "validation_enabled": False,
                        "architecture": "yolo11l",
                    })

    return FinalTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="data.yaml for the original fold")
    parser.add_argument("--device", default="0", help="A single GPU index, or cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Only check data and generate the manifest/YAML; skip training")
    args = parser.parse_args()
    if "," in args.device:
        parser.error("This script uses single-GPU training; set --device to one GPU index or cpu.")
    if not MODEL_YAML.is_file():
        raise FileNotFoundError(f"Model configuration does not exist: {MODEL_YAML}")

    data_yaml = prepare_data(args.data, OUTPUT_DIR)
    print(f"Model: {MODEL_YAML}; training from scratch for {EPOCHS} epochs; batch={args.batch}; imgsz={args.imgsz}")
    print(f"Linear learning-rate schedule: {LR_SCHEDULE_EPOCHS} epochs; Mosaic enabled throughout training")
    if args.dry_run:
        return
    
    os.environ["YOLO_CONFIG_DIR"] = str(OUTPUT_DIR / ".ultralytics")
    sys.path.insert(0, str(DETECTION_DIR))
    os.chdir(OUTPUT_DIR)
    from ultralytics import YOLO

    model = YOLO(str(MODEL_YAML))
    model.train(
        trainer=make_trainer(),
        data=str(data_yaml),
        epochs=EPOCHS,
        batch=args.batch,
        imgsz=args.imgsz,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        cos_lr=False,
        close_mosaic=0,
        device=args.device,
        workers=args.workers,
        project=str(OUTPUT_DIR),
        name="yolo11l_final_177epochs",
        patience=0,
        val=False,
        cache=False,
        save=True,
        resume=False,
        pretrained=False,
        plots=False, 
    )
    final_model = OUTPUT_DIR / "final_model.pt"
    if model.trainer.epoch + 1 != EPOCHS:
        raise RuntimeError("The required 177 epochs were not completed; cannot export the final model.")
    shutil.copy2(model.trainer.last, final_model)
    print(f"Final model (epoch {EPOCHS}): {final_model}")
    print(f"Training logs and original weights: {model.trainer.save_dir}")


if __name__ == "__main__":
    main()
