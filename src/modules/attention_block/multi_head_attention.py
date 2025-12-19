import torch
from torch import nn

from src.constants.hyperparameters import (
    BLOCK_SIZE,
    DROPOUT,
    HEAD_SIZE,
    N_EMBD,
    N_HEADS,
)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(N_EMBD, HEAD_SIZE, bias=False)
        self.query = nn.Linear(N_EMBD, HEAD_SIZE, bias=False)
        self.value = nn.Linear(N_EMBD, HEAD_SIZE, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones((BLOCK_SIZE, BLOCK_SIZE))))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)  # (B, T, HEAD_SIZE)
        q = self.query(x)  # (B, T, HEAD_SIZE)
        # compute attention scores
        wei = q @ k.transpose(-2, -1) * C**-0.5  # (B, T, T)
        # apply the causal mask to ensure that attention is only applied to previous tokens
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = torch.softmax(wei, dim=-1)  # (B, T, T)
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, HEAD_SIZE)
        out = wei @ v  # (B, T, HEAD_SIZE)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(N_HEADS)])
        # linear layer to project the concatenated outputs of all heads back to N_EMBD
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat(
            [h(x) for h in self.heads], dim=-1
        )  # (B, T, HEAD_SIZE * NUM_HEADS)
        out = self.dropout(self.proj(out))  # (B, T, N_EMBD)
        return out
