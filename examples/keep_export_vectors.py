from pathlib import Path
import argparse
import numpy as np

parser = argparse.ArgumentParser()

parser.add_argument(
    "--output-dir", "--dir",
    type=Path,
    default=None
)

parser.add_argument(
    "--methods",
    nargs="+",
    choices=["glove", "initialized_glove", "keep"],
    default=["glove", "initialized_glove", "keep"]
)

parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
args = parser.parse_args()

root = args.root
output_dir = args.output_dir if args.output_dir is not None else root / "reproduction"

vocab = np.load(root / "vocabulary_train.npy", allow_pickle=False)

for method in args.methods:
    embeddings = np.load(output_dir / f"{method}_embeddings.npy")

    assert embeddings.shape == (len(vocab), 100), method
    assert np.isfinite(embeddings).all(), method

    path = output_dir / f"{method}_vectors.txt"

    with path.open("w", encoding="utf-8") as f:
        for code, vector in zip(vocab, embeddings):
            f.write(f"10_{code} " + " ".join(map(str, vector)) + "\n")

    print(f"Exported {len(vocab):,} vectors to {path}")
