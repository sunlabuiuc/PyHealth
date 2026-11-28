import argparse
import json
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.sparse import load_npz
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description="Evaluate KEEP embedding correlations")
parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
parser.add_argument("--output-dir", type=Path, default=None)
args = parser.parse_args()
root = args.root
vocab = np.load(root / "vocabulary_train.npy", allow_pickle=False)
M = load_npz(root / "cooccurrence_train.npz").tocsr()
with (root / "icd10_subgraph_train.json").open(encoding="utf-8") as f:
    data = json.load(f)
G = nx.Graph()
G.add_nodes_from(data["nodes"])
G.add_edges_from(data["edges"])
rng = np.random.default_rng(0)

def dotted(c):
    return c[:3] + "." + c[3:] if len(c) > 3 else c

def cos(E, i, j):
    a, b = E[i], E[j]
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)

def evaluate(path, n_pairs=20000):
    E = np.load(path)
    onto_d, onto_s, co_c, co_s = [], [], [], []
    for _ in range(n_pairs):
        i, j = rng.integers(0, len(vocab), 2)
        if i == j:
            continue
        a, b = dotted(vocab[i]), dotted(vocab[j])
        if a in G and b in G and nx.has_path(G, a, b):
            onto_d.append(nx.shortest_path_length(G, a, b))
            onto_s.append(cos(E, i, j))
        co_c.append(np.log1p(M[i, j]))
        co_s.append(cos(E, i, j))
    return (-spearmanr(onto_d, onto_s).correlation,
            spearmanr(co_c, co_s).correlation)

for name in ["glove", "initialized_glove", "keep"]:
    o, c = evaluate((args.output_dir or root / "reproduction") / f"{name}_embeddings.npy")
    print(f"{name:18s} ontology corr={o:.3f}  cooccurrence corr={c:.3f}")