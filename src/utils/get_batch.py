import torch

from src.constants.hyperparameters import BATCH_SIZE, BLOCK_SIZE


def get_batch(split, train_data, val_data):
    """
    Generates a batch of input and target sequences from either the training or validation data.

    Args:
        split (str): "train" or "val" to select the dataset.
        train_data (Tensor): Training data tensor.
        val_data (Tensor): Validation data tensor.

    Returns:
        Tuple[Tensor, Tensor]: A tuple (x, y) where x is the input batch and y is the target batch, both of shape (BATCH_SIZE, BLOCK_SIZE).
    """
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x, y
