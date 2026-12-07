import cv2
import torch
import numpy as np

from model import UrbanSegmentationModel
from config import *

model = UrbanSegmentationModel(NUM_CLASSES)

model.load_state_dict(
    torch.load(
        MODEL_SAVE_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()

image = cv2.imread("sample.jpg")

rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

tensor = torch.tensor(
    rgb
).permute(
    2,
    0,
    1
).float()/255.0

tensor = tensor.unsqueeze(0).to(DEVICE)

with torch.no_grad():

    output = model(tensor)

prediction = torch.argmax(
    output,
    dim=1
).squeeze().cpu().numpy()

cv2.imwrite(
    "outputs/predictions/result.png",
    prediction.astype(np.uint8)
)