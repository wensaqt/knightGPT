import torch

from src.constants.hyperparameters import EVAL_ITERS
from src.utils.get_batch import get_batch


@torch.no_grad
def estimate_loss(
    model,
    train_data,
    val_data,
):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split, train_data, val_data)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out
