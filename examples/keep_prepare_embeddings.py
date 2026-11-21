
from pathlib import Path
import numpy as np
from gensim.models import KeyedVectors

output = Path("outputs/keep")

vocab = np.load(output / "vocabulary_train.npy")
node2vec = KeyedVectors.load_word2vec_format(
    str(output / "node2vec_embeddings2.txt")
)

embeddings = np.zeros((len(vocab), 100), dtype=np.float32)

matched = 0
for i, code in enumerate(vocab):
    icd_code = code[:3] + "." + code[3:] if len(code) > 3 else code

    if icd_code in node2vec:
        embeddings[i] = node2vec[icd_code]
        matched += 1

np.save(output / "node2vec_initial2.npy", embeddings)

print("Shape:", embeddings.shape)
print("Matched:", matched)
print("Unmatched:", len(vocab) - matched)
print("Saved Node2Vec initialization matrix.")
