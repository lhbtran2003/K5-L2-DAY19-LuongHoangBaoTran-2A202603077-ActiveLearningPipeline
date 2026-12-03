"""Prelabel images embedded in an editor HTML using YOLO26n and output a reviewable HTML."""
import argparse
import base64
import io
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics")
)

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = ROOT / "out" / "label" / "test.html"
DEFAULT_OUTPUT = ROOT / "out" / "label" / "test_prelabeled.html"
MODEL_PATH = APP_DIR / "yolo26n.pt"

COCO_TO_LAB = {
    "car": "car",
    "truck": "truck",
    "person": "pedestrian",
}
MIN_CONF = 0.25
MIN_HEIGHT = 16.0
IMGSZ = 640

DATASET_RE = re.compile(
    r'(<script\s+type="application/json"\s+id="dataset">)(.*?)(</script>)',
    re.DOTALL,
)


def round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def decode_data_url(data_url: str) -> Image.Image:
    _, encoded = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")


def prelabel_html(input_html: Path, output_html: Path, model_path: Path) -> None:
    html = input_html.read_text(encoding="utf-8")
    match = DATASET_RE.search(html)
    if not match:
        raise RuntimeError(f"Could not find dataset JSON in {input_html}")

    dataset = json.loads(match.group(2))
    frames = dataset.get("frames", [])
    if not frames:
        raise RuntimeError("No frames found in dataset.")

    model = YOLO(str(model_path))
    class_map = {
        idx: COCO_TO_LAB[name]
        for idx, name in model.names.items()
        if name in COCO_TO_LAB
    }
    target_classes = sorted(class_map)

    images = [decode_data_url(frame["image"]) for frame in frames]
    results = model.predict(
        images,
        conf=MIN_CONF,
        imgsz=IMGSZ,
        classes=target_classes,
        agnostic_nms=True,
        verbose=False,
    )

    total_boxes = 0
    for frame, result in zip(frames, results):
        width = int(frame.get("width", 480))
        height = int(frame.get("height", 300))
        boxes = []
        for x1, y1, x2, y2, score, category in result.boxes.data.cpu().tolist():
            rx1 = max(0, min(width, round_half_up(x1)))
            rx2 = max(0, min(width, round_half_up(x2)))
            ry1 = max(0, min(height, round_half_up(y1)))
            ry2 = max(0, min(height, round_half_up(y2)))
            if rx2 > rx1 and (ry2 - ry1) >= MIN_HEIGHT:
                boxes.append({
                    "label": class_map[int(category)],
                    "x1": rx1,
                    "y1": ry1,
                    "x2": rx2,
                    "y2": ry2,
                })
        frame["boxes"] = boxes
        frame.pop("reviewed", None)
        total_boxes += len(boxes)

    updated_json = json.dumps(dataset).replace("</", "<\\/")
    updated_html = (
        html[: match.start(2)] + updated_json + html[match.end(2) :]
    )
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(updated_html, encoding="utf-8")
    print(f"Pre-labeled {len(frames)} frames with {total_boxes} boxes -> {output_html}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prelabel editor HTML with YOLO26n.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    prelabel_html(args.input, args.output, args.model)
