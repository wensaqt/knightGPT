import torch

from src.bigram_lm import BigramLanguageModel
from src.constants.vocabulary import ITOS

model_path = "models/model_epoch_1.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BigramLanguageModel()
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
model.to(device)

context = torch.zeros((1, 1), dtype=torch.long, device=device)

with torch.no_grad():
    generated = model.generate(context, max_new_tokens=1000)[0].tolist()


def decode(indices):
    return "".join([ITOS[i] for i in indices])


print(decode(generated))
