import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 19

IMAGE_HEIGHT = 512
IMAGE_WIDTH = 1024

BATCH_SIZE = 4
LEARNING_RATE = 0.0001
NUM_EPOCHS = 50

MODEL_SAVE_PATH = "checkpoints/best_model.pth"