from pathlib import Path
import numpy as np

output_dir = Path(__file__).resolve().parents[1] / "outputs" / "keep"

vocab = np.load(output_dir / "vocabulary_train.npy", allow_pickle=True)
embeddings = np.load(output_dir / "glove_embeddings2.npy")

assert len(vocab) == len(embeddings)
assert embeddings.shape[1] == 100

with open(output_dir / "glove_vectors2.txt", "w", encoding="utf-8") as f:
    for code, vector in zip(vocab, embeddings):
        f.write(f"10_{code} " + " ".join(map(str, vector)) + "\n")

print(f"Exported {len(vocab):,} vectors")