import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--dir", type=Path, default=None)
args = parser.parse_args()

root = Path(__file__).resolve().parents[1] / "outputs" / "keep"
output_dir = args.dir if args.dir else root / "reproduction"
vocab = np.load(root / "vocabulary_train.npy", allow_pickle=True)

for method in ("glove", "initialized_glove", "keep"):
    embeddings = np.load(output_dir / f"{method}_embeddings.npy")
    assert embeddings.shape == (len(vocab), 100), method
    assert np.isfinite(embeddings).all(), method
    path = output_dir / f"{method}_vectors.txt"
    with path.open("w", encoding="utf-8") as f:
        for code, vector in zip(vocab, embeddings):
            f.write(f"10_{code} " + " ".join(map(str, vector)) + "\n")
    print(f"Exported {len(vocab):,} vectors to {path}")