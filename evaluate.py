import torch

from torch.utils.data import DataLoader

from dataset import CityscapesDataset
from model import UrbanSegmentationModel
from config import *

dataset = CityscapesDataset(
    "data/images",
    "data/masks"
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False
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

correct = 0
total = 0

with torch.no_grad():

    for images, masks in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        preds = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            preds == masks
        ).sum().item()

        total += masks.numel()

accuracy = correct/total

print("Evaluation Accuracy:", accuracy)