import torch

def pixel_accuracy(pred, target):

    pred = torch.argmax(pred, dim=1)

    correct = (pred == target).float()

    accuracy = correct.sum() / correct.numel()

    return accuracy.item()