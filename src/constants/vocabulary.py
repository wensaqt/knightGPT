with open("input.txt", "r") as file:
    TEXT = file.read()

CHARS = sorted(list(set(TEXT)))
STOI = {ch: i for i, ch in enumerate(CHARS)}
ITOS = {i: ch for i, ch in enumerate(CHARS)}

VOCAB_SIZE = len(CHARS)
