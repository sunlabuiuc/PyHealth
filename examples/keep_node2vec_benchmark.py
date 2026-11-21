
import pickle
import time
from node2vec import Node2Vec
import os
import psutil

process = psutil.Process(os.getpid())

def total_memory_gb():
    processes = [process] + process.children(recursive=True)
    return sum(
        p.memory_info().rss
        for p in processes
        if p.is_running()
    ) / 1024**3


with open("outputs/keep/icd10_subgraph.pkl", "rb") as f:
    graph = pickle.load(f)

start = time.perf_counter()

node2vec = Node2Vec(
    graph,
    dimensions=100,
    walk_length=30,
    num_walks=5,  # Benchmark only
    p=1,
    q=1,
    workers=8,
    seed=42,
    quiet=True,
)

print(f"Memory after walks: {total_memory_gb():.2f} GB")
print(f"Walk generation: {time.perf_counter() - start:.1f}s", flush=True)

start = time.perf_counter()

model = node2vec.fit(
    window=10,
    min_count=1,
    batch_words=4096,
    epochs=1,
)
print(f"Memory after training: {total_memory_gb():.2f} GB")
print(f"Embedding training: {time.perf_counter() - start:.1f}s")