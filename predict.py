import os

import cv2
import numpy as np
import torch
from torchvision.models.segmentation import deeplabv3_resnet50

from config import DEVICE, MODEL_SAVE_PATH, NUM_CLASSES


if os.path.isfile(MODEL_SAVE_PATH):
    from model import UrbanSegmentationModel

    model = UrbanSegmentationModel(NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
else:
    print("Trained checkpoint not found; using pretrained COCO weights.")
    model = deeplabv3_resnet50(weights="DEFAULT")

model.to(DEVICE)
model.eval()

image_path = "sample.jpg"
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"Could not read input image: {image_path}")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
tensor = (
    torch.from_numpy(rgb)
    .permute(2, 0, 1)
    .float()
    .div(255.0)
    .unsqueeze(0)
    .to(DEVICE)
)

with torch.no_grad():
    output = model(tensor)
    if isinstance(output, dict):
        output = output["out"]

prediction = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
output_path = "outputs/predictions/result.png"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
if not cv2.imwrite(output_path, prediction.astype(np.uint8)):
    raise RuntimeError(f"Could not write prediction: {output_path}")

print(f"Saved prediction to {output_path}")