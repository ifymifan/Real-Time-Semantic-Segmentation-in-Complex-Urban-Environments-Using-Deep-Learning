import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import CityscapesDataset
from model import UrbanSegmentationModel
from utils import pixel_accuracy
from config import *

train_dataset = CityscapesDataset(
    "data/images",
    "data/masks"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

model = UrbanSegmentationModel(NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_acc = 0

for epoch in range(NUM_EPOCHS):

    model.train()

    epoch_loss = 0

    for images, masks in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        acc = pixel_accuracy(
            outputs,
            masks
        )

    print(
        f"Epoch {epoch+1}/{NUM_EPOCHS} "
        f"Loss:{epoch_loss:.4f} "
        f"Acc:{acc:.4f}"
    )

    if acc > best_acc:

        best_acc = acc

        torch.save(
            model.state_dict(),
            MODEL_SAVE_PATH
        )