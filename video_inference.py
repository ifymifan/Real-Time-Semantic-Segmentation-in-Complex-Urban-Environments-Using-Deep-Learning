import cv2
import torch
import numpy as np

from model import UrbanSegmentationModel
from config import *

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap.release()
    raise RuntimeError(
        "Could not open camera device 0. Check that the camera is connected "
        "and available to this process. GitHub Codespaces does not expose your "
        "computer's webcam directly; run this script locally or provide a "
        "camera stream to the Codespace."
    )

model = UrbanSegmentationModel(NUM_CLASSES)

model.load_state_dict(
    torch.load(
        MODEL_SAVE_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(
        frame,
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

    pred = torch.argmax(
        output,
        dim=1
    ).squeeze()

    pred = pred.cpu().numpy()

    mask = cv2.applyColorMap(
        (pred * 10).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    mask = cv2.resize(
        mask,
        (frame.shape[1], frame.shape[0])
    )

    overlay = cv2.addWeighted(
        frame,
        0.6,
        mask,
        0.4,
        0
    )

    cv2.imshow(
        "Urban Segmentation",
        overlay
    )

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()