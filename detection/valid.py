import argparse
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--data", required=True)
parser.add_argument("--split", default="val")
parser.add_argument("--name")
parser.add_argument("--project", default=str(Path(__file__).resolve().parent / "runs" / "detect"))
args = parser.parse_args()

model_name = Path(args.model).stem
run_name = args.name or f"test_{model_name}"
model = YOLO(args.model)
model.val(
    data=args.data,
    split=args.split,
    conf=0.1,
    iou=0.7,
    imgsz=1280,
    batch=16,
    rect=True,
    max_det=1000,
    save_txt=True,
    save_conf=True,
    project=args.project,
    name=run_name,
    exist_ok=True,
)
