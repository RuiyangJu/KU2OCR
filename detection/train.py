import argparse
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--data", required=True)
parser.add_argument("--name")
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--project", default=str(Path(__file__).resolve().parent / "runs" / "detect"))
args = parser.parse_args()

model_name = Path(args.model).stem
run_name = args.name or f"train_{model_name}"
model = YOLO(args.model)
results = model.train(
    data=args.data,
    epochs=1000,
    batch=args.batch,
    imgsz=1280,
    optimizer="SGD",
    lr0=0.01,
    device="0",
    project=args.project,
    name=run_name,
)
metrics = model.val()