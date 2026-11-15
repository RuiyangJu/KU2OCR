import argparse
from pathlib import Path

from dataset_paths import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="Train a YOLO detection model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--name")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default=str(Path(__file__).resolve().parent / "runs" / "detect"))
    args = parser.parse_args()

    from ultralytics import YOLO

    model_name = Path(args.model).stem
    model = YOLO(args.model)
    # The trainer already validates the best checkpoint at the end of training.
    model.train(
        data=prepare_dataset(args.data),
        epochs=1000,
        batch=args.batch,
        imgsz=1280,
        optimizer="SGD",
        lr0=0.01,
        device="0",
        project=args.project,
        name=args.name or f"train_{model_name}",
    )


if __name__ == "__main__":
    main()
