from pathlib import Path
import pickle
from node2vec import Node2Vec
from pyhealth.medcode import InnerMap

#print("Loading ICD-10-CM ontology...", flush=True)
#graph = InnerMap.load("ICD10CM").graph.to_undirected()

with open("outputs/keep/icd10_subgraph_train.pkl", "rb") as f:
    graph = pickle.load(f)

print(
    f"Graph: {graph.number_of_nodes():,} nodes, "
    f"{graph.number_of_edges():,} edges",
    flush=True,
)

print("Training Node2Vec...", flush=True)
node2vec = Node2Vec(
    graph,
    dimensions=100,
    walk_length=30,
    num_walks=750,
    p=1,
    q=1,
    workers=8,
    seed=42,
    quiet=False,
)

model = node2vec.fit(
    window=10,
    min_count=1,
    batch_words=4096,
)

output = Path("outputs/keep")
output.mkdir(parents=True, exist_ok=True)

model.wv.save_word2vec_format(
    str(output / "node2vec_embeddings2.txt")
)

print("Saved Node2Vec embeddings.", flush=True)