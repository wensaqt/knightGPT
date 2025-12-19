import torch

N_EPOCH = 50
LEARNING_RATE = 3e-4
BLOCK_SIZE = 256
BATCH_SIZE = 64
EVAL_INTERVAL = 500
EVAL_ITERS = 200
MANUAL_SEED = 1337
MAX_ITERS = 10000
N_EMBD = 128
DROPOUT = 0.2
N_HEADS = 2
N_LAYERS = 2
HEAD_SIZE = 64
SEQ_LENGTH = 4
DEVICE = (
    "cuda" if torch.cuda.is_available() else "cpu"
)  # change to "cuda" if GPU is available
