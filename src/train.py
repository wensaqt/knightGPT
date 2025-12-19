import torch

from src.bigram_lm import BigramLanguageModel
from src.constants.hyperparameters import (
    BATCH_SIZE,
    LEARNING_RATE,
    N_EPOCH,
)
from src.constants.vocabulary import TEXT
from src.utils.decode import decode
from src.utils.encode import encode
from src.utils.estimate_loss import estimate_loss
from src.utils.get_batch import get_batch

data = torch.tensor(encode(TEXT), dtype=torch.long)

# Split the data into training and validation sets
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Initialize the model and optimizer
model = BigramLanguageModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# Training loop with epochs and model saving
num_batches = len(train_data) // BATCH_SIZE

for epoch in range(N_EPOCH):
    for batch in range(num_batches):
        xb, yb = get_batch("train", train_data, val_data)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        global_step = epoch * num_batches + batch + 1

        # log every 100 steps
        if global_step % 100 == 0:
            losses = estimate_loss(model, train_data, val_data)
            print(
                f"epoch {epoch + 1}/{N_EPOCH}, step {global_step}: train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
            )

    # at the end of each epoch, generate a sample
    context = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(context, max_new_tokens=1000)[0].tolist()
    print(f"\n=== Sample at epoch {epoch + 1}/{N_EPOCH} ===")
    print(decode(generated))

    # save model checkpoint
    torch.save(model.state_dict(), f"model_epoch_{epoch + 1}.pt")
