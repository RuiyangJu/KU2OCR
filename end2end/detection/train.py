"""用原 train + valid 从头训练 YOLO11-L，固定 177 epochs。

运行：python /home/ju/data/KU2_OCR/end2end/detection/train.py
仅检查数据和生成配置：在上述命令后加 --dry-run。
原始图片、标签、划分文件和 YAML 均不修改；所有输出保存在本脚本目录。
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import yaml


OUTPUT_DIR = Path(__file__).resolve().parent
DETECTION_DIR = OUTPUT_DIR.parents[1] / "detection"
MODEL_YAML = DETECTION_DIR / "ultralytics/cfg/models/11/yolo11l.yaml"
DEFAULT_DATA = DETECTION_DIR / "dataset/folds/fold0/data.yaml"
EPOCHS = 177


def prepare_data(source_yaml, output_dir):
    """读取一个 fold 的 train/val，去重后写出全量训练清单和新 YAML。"""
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
                    # 与 Ultralytics 一致：./ 相对于清单，其他相对路径相对于工作目录。
                    if line.startswith("./"):
                        image = manifest.parent / line[2:]
                    image = image.resolve()
                    if not image.is_file():
                        raise FileNotFoundError(f"图片不存在：{image}")
                    split_images.add(image)
                    images.setdefault(image, None)
        counts[split] = len(split_images)
    if not images:
        raise ValueError("train 和 val 中没有图片。")

    # Ultralytics 会原地修复损坏 JPEG；先检查并报错，避免它改写原始图片。
    for image in images:
        if image.suffix.lower() in {".jpg", ".jpeg"}:
            with image.open("rb") as stream:
                stream.seek(-2, os.SEEK_END)
                if stream.read() != b"\xff\xd9":
                    raise ValueError(f"JPEG 文件尾损坏，请单独检查后再训练：{image}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "train_all.txt"
    manifest.write_text("".join(f"{image}\n" for image in images), encoding="utf-8")
    merged_yaml = output_dir / "data_all.yaml"
    # 框架要求 val 字段。这里只用它完成初始化，自定义 trainer 不执行验证。
    merged = {
        "path": str(root),
        "train": str(manifest),
        "val": str(manifest),
    }
    for key in ("names", "nc"):
        if key in source:
            merged[key] = source[key]
    if "names" not in merged and "nc" not in merged:
        raise ValueError(f"数据配置缺少 names 或 nc：{source_yaml}")
    merged_yaml.write_text(yaml.safe_dump(merged, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"原 train：{counts['train']}，原 valid：{counts['val']}，合并去重：{len(images)}")
    print(f"全量数据配置：{merged_yaml}")
    return merged_yaml


def make_trainer():
    """使用项目内的 Ultralytics，关闭包括最后一轮在内的所有验证。"""
    from ultralytics.data import dataset as dataset_module
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    class FinalTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            # cache=False 只关闭图片缓存，标签缓存必须另外重定向。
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
                return self.train_loader  # 避免重复扫描；这个 loader 不会用于验证。
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def validate(self):
            # val=False 仍会触发最终轮验证，因此必须覆盖此方法。
            # 使用固定 fitness 兼容框架保存逻辑；它不是验证指标。
            self.best_fitness = 0.0
            return self.metrics, 0.0  # 保持 results.csv 的列数一致。

        def final_eval(self):
            # 原实现还会在训练结束后验证 best.pt，这里只整理权重。
            for checkpoint in (self.last, self.best):
                if checkpoint.exists():
                    strip_optimizer(checkpoint)

    return FinalTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="原始 fold 的 data.yaml")
    parser.add_argument("--device", default="0", help="单张 GPU 编号，或 cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="只检查数据并生成清单/YAML，不训练")
    args = parser.parse_args()
    if "," in args.device:
        parser.error("此脚本使用单卡训练，--device 请填写一个 GPU 编号或 cpu。")
    if not MODEL_YAML.is_file():
        raise FileNotFoundError(f"模型配置不存在：{MODEL_YAML}")

    data_yaml = prepare_data(args.data, OUTPUT_DIR)
    print(f"模型：{MODEL_YAML}；从头训练 {EPOCHS} epochs；batch={args.batch}；imgsz={args.imgsz}")
    if args.dry_run:
        return

    # 无论从哪里启动，都使用原实验的本地代码，下载等附带输出也放在这里。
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
    )
    # 全量训练没有独立验证集，最终模型明确取第 177 轮的 last.pt。
    final_model = OUTPUT_DIR / "final_model.pt"
    shutil.copy2(model.trainer.last, final_model)
    print(f"最终模型（第 {EPOCHS} 轮）：{final_model}")
    print(f"训练日志和原始权重：{model.trainer.save_dir}")


if __name__ == "__main__":
    main()
