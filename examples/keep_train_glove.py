
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import load_npz
from pyhealth.models.keep import KEEP, KEEPConfig

output = Path("outputs/keep")
matrix = load_npz(output / "cooccurrence_train.npz").tocoo()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)

config = KEEPConfig(
    embedding_dim=100,
    regularization="none",
    epochs=10,
    batch_size=1024,
)

model = KEEP(
    vocab_size=matrix.shape[0],
    config=config,
    initial_embeddings=None,
).to(device)

optimizer = torch.optim.Adagrad(
    model.parameters(),
    lr=config.learning_rate,
)

rows = torch.from_numpy(matrix.row.astype(np.int64))
cols = torch.from_numpy(matrix.col.astype(np.int64))
counts = torch.from_numpy(matrix.data.astype(np.float32))

for epoch in range(config.epochs):
    model.train()
    permutation = torch.randperm(len(counts))
    total_loss = 0.0

    for indices in permutation.split(config.batch_size):
        optimizer.zero_grad()
        loss = model(
            rows[indices].to(device),
            cols[indices].to(device),
            counts[indices].to(device),
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(indices)

    print(
        f"Epoch {epoch + 1}: "
        f"loss={total_loss / len(counts):.6f}",
        flush=True,
    )

np.save(
    output / "glove_embeddings2.npy",
    model.export_embeddings()
)
print("Saved standard GloVe embeddings.")

