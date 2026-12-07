import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    DEVICE,
    LEARNING_RATE,
    MODEL_SAVE_PATH,
    NUM_CLASSES,
    NUM_EPOCHS,
)
from dataset import CityscapesDataset
from model import UrbanSegmentationModel
from utils import pixel_accuracy


train_dataset = CityscapesDataset("data/images", "data/masks")
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

model = UrbanSegmentationModel(NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss(ignore_index=255)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
best_acc = 0.0

for epoch in range(NUM_EPOCHS):
    model.train()
    epoch_loss = 0.0
    epoch_acc = 0.0

    for images, masks in train_loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_acc += pixel_accuracy(outputs, masks)

    epoch_acc /= len(train_loader)
    print(
        f"Epoch {epoch + 1}/{NUM_EPOCHS} "
        f"Loss:{epoch_loss:.4f} Acc:{epoch_acc:.4f}"
    )

    if epoch_acc > best_acc:
        best_acc = epoch_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)