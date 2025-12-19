from torch import nn

from src.constants.hyperparameters import N_EMBD
from src.modules.attention_block.feed_forward import FeedForward
from src.modules.attention_block.multi_head_attention import MultiHeadAttention


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ffwd = FeedForward()
        self.ln2 = nn.LayerNorm(N_EMBD)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
