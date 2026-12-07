import os
import argparse

import cv2
import numpy as np
import torch
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn

from config import DEVICE, MODEL_SAVE_PATH, NUM_CLASSES


CITYSCAPES_NAMES = {
    0: "road", 1: "sidewalk", 2: "building", 3: "wall", 4: "fence",
    5: "pole", 6: "traffic light", 7: "traffic sign", 8: "vegetation",
    9: "terrain", 10: "sky", 11: "person", 12: "rider", 13: "car",
    14: "truck", 15: "bus", 16: "train", 17: "motorcycle", 18: "bicycle",
}

PASCAL_VOC_NAMES = {
    0: "background", 1: "airplane", 2: "bicycle", 3: "bird", 4: "boat",
    5: "bottle", 6: "bus", 7: "car", 8: "cat", 9: "chair", 10: "cow",
    11: "dining table", 12: "dog", 13: "horse", 14: "motorcycle",
    15: "person", 16: "potted plant", 17: "sheep", 18: "sofa", 19: "train",
    20: "tv monitor",
}

parser = argparse.ArgumentParser(description="Live camera object detection")
parser.add_argument("--camera", type=int, default=0, help="Camera device index")
parser.add_argument("--confidence", type=float, default=0.55, help="Minimum object confidence")
parser.add_argument("--width", type=int, default=960, help="Maximum preview width")
args = parser.parse_args()

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.to(DEVICE)
model.eval()
class_names = weights.meta["categories"]

cap = cv2.VideoCapture(args.camera)
if not cap.isOpened():
    cap.release()
    raise RuntimeError(
        f"Could not open camera device {args.camera}. "
        "On macOS, grant Camera access to Visual Studio Code in "
        "System Settings -> Privacy & Security -> Camera, then run the script again."
    )

print("Camera opened. Press ESC or Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read a frame from the camera.")
        break

    if frame.shape[1] > args.width:
        scale = args.width / frame.shape[1]
        frame = cv2.resize(
            frame,
            (args.width, int(frame.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(DEVICE)

    with torch.no_grad():
        detections = model([tensor])[0]

    boxes = detections["boxes"].cpu()
    scores = detections["scores"].cpu()
    labels = detections["labels"].cpu()

    detected_count = 0
    for box, score, label in zip(boxes, scores, labels):
        confidence = float(score)
        if confidence < args.confidence:
            continue

        x1, y1, x2, y2 = box.int().tolist()
        class_id = int(label)
        name = class_names[class_id] if class_id < len(class_names) else f"class {class_id}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label_text = f"{name}: {confidence:.0%}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2,
        )
        text_y = max(text_height + baseline + 4, y1)
        cv2.rectangle(
            frame,
            (x1, text_y - text_height - baseline - 4),
            (x1 + text_width + 8, text_y),
            (0, 255, 0),
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label_text,
            (x1 + 4, text_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        detected_count += 1

    cv2.putText(
        frame,
        f"Objects: {detected_count}",
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imshow("Live Object Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()