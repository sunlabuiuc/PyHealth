"""Align ontology vectors; zero rows mark missing references for KEEP."""
import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
    args = parser.parse_args()
    try:
        from gensim.models import KeyedVectors
    except ImportError as exc:
        raise ImportError("Install the optional Gensim dependency: pip install gensim") from exc
    vocab = np.load(args.root / "vocabulary_train.npy", allow_pickle=False)
    node2vec = KeyedVectors.load_word2vec_format(str(args.root / "node2vec_embeddings2.txt"))
    # KEEP randomizes these sentinel rows and excludes them from anchoring.
    embeddings = np.zeros((len(vocab), node2vec.vector_size), dtype=np.float32)
    matched = 0
    for i, code in enumerate(vocab):
        icd_code = code[:3] + "." + code[3:] if len(code) > 3 else code
        if icd_code in node2vec and np.any(node2vec[icd_code]):
            embeddings[i] = node2vec[icd_code]
            matched += 1
    np.save(args.root / "node2vec_initial2.npy", embeddings)
    print("Shape:", embeddings.shape)
    print("Matched:", matched)
    print("Unmatched:", len(vocab) - matched)


if __name__ == "__main__":
    main()
