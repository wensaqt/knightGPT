import torch
import torch.nn as nn
from torch.nn import functional as F

from src.constants.hyperparameters import BLOCK_SIZE, DEVICE, N_EMBD, N_LAYERS
from src.constants.vocabulary import VOCAB_SIZE
from src.modules.attention_block.attention_block import AttentionBlock


class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, N_EMBD)
        # position embedding table to add positional information to the token embeddings
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(
            *[AttentionBlock() for _ in range(N_LAYERS)],
            nn.LayerNorm(N_EMBD),
        )
        # language model head that maps the embeddings to vocabulary size
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE)

    def forward(self, idx, targets=None):
        B, T = idx.shape  # batch size and time steps

        token_embd = self.token_embedding_table(idx)  # (B, T, C (n_embd))
        position_embd = self.position_embedding_table(torch.arange(T, device=DEVICE))

        # x possesses the combined token and position embeddings
        x = token_embd + position_embd  # (B, T, C (n_embd))
        # pass through the attention blocks
        x = self.blocks(x)  # (B, T, C (n_embd))
        logits = self.lm_head(x)  # (B, T, C (vocab size))

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop idx to the last BLOCK_SIZE tokens
            idx_cond = idx[:, -BLOCK_SIZE:]
            # get the predictions
            logits, _ = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :]
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            next_idx = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, next_idx), dim=1)
        return idx
