import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Predict detection boxes for images or videos")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--project", default=str(Path(__file__).resolve().parent / "runs" / "detect"))
    args = parser.parse_args()

    from ultralytics import YOLO, RTDETR

    model_name = Path(args.model).stem
    model_type = RTDETR if "rtdetr" in args.model.lower() else YOLO
    model = model_type(args.model)
    model.predict(
        source=args.source,
        conf=0.1,
        iou=0.7,
        imgsz=640,
        batch=16,
        rect=True,
        max_det=300,
        save=False,
        save_txt=True,
        save_conf=True,
        project=args.project,
        name=f"test_{model_name}",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
