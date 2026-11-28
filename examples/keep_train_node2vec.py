"""Train ontology vectors; Node2Vec is an optional example dependency."""
import argparse
import json
from pathlib import Path
import networkx as nx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    try:
        from node2vec import Node2Vec
    except ImportError as exc:
        raise ImportError("Install compatible optional dependencies: pip install node2vec gensim") from exc
    with (args.root / "icd10_subgraph_train.json").open(encoding="utf-8") as f:
        data = json.load(f)
    graph = nx.Graph()
    graph.add_nodes_from(data["nodes"])
    graph.add_edges_from(data["edges"])
    print(f"Graph: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges", flush=True)
    node2vec = Node2Vec(graph, dimensions=100, walk_length=30, num_walks=750,
                       p=1, q=1, workers=args.workers, seed=42, quiet=False)
    model = node2vec.fit(window=10, min_count=1, batch_words=4096)
    model.wv.save_word2vec_format(str(args.root / "node2vec_embeddings2.txt"))
    print("Saved Node2Vec embeddings.", flush=True)


if __name__ == "__main__":
    main()
