import torch
from torch.utils.data import DataLoader

from config import DEVICE, MODEL_SAVE_PATH, NUM_CLASSES
from dataset import CityscapesDataset
from model import UrbanSegmentationModel


dataset = CityscapesDataset("data/images", "data/masks")
loader = DataLoader(dataset, batch_size=2, shuffle=False)

model = UrbanSegmentationModel(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

correct = 0
valid_pixels = 0

with torch.no_grad():
    for images, masks in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        valid = masks != 255
        correct += (preds[valid] == masks[valid]).sum().item()
        valid_pixels += valid.sum().item()

accuracy = correct / valid_pixels if valid_pixels else 0.0
print("Evaluation Accuracy:", accuracy)