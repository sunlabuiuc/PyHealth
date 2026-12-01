"""Train embeddings with configurable reproduction settings."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import load_npz
from pyhealth.models.keep import KEEP, KEEPConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--embedding', choices=['glove', 'initialized_glove', 'keep'], required=True)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lambda-reg', type=float, default=1e-5)
    parser.add_argument('--scope', choices=['batch', 'full'], default='batch')
    parser.add_argument('--regularization', choices=['cosine', 'l2'], default='cosine')
    parser.add_argument('--x-max', type=float, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--matrix', '--cooc-path', type=Path, default=None)
    parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
    args = parser.parse_args()
    source = args.root
    args.matrix = args.matrix or source / 'cooccurrence_train.npz'
    args.output_dir = args.output_dir or source / 'reproduction'
    matrix = load_npz(args.matrix).tocoo()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    initial = None if args.embedding == 'glove' else np.load(source / 'node2vec_initial2.npy')
    config = KEEPConfig(embedding_dim=100, epochs=args.epochs,
        lambda_reg=args.lambda_reg, regularization=args.regularization if args.embedding == 'keep' else 'none',
        regularization_scope=args.scope, random_init='uniform',
        x_max=args.x_max if args.x_max is not None else max(50., float(np.percentile(matrix.data, 75))))
    if config.epochs < 1 or config.x_max <= 0:
        parser.error('epochs and x-max must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / f'{args.embedding}_embeddings.npy'
    if destination.exists():
        raise FileExistsError(f'{destination} exists; choose another --output-dir')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device, '\nConfig:', asdict(config), flush=True)
    model = KEEP(matrix.shape[0], config, initial).to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=config.learning_rate)
    rows = torch.as_tensor(matrix.row, dtype=torch.long, device=device)
    cols = torch.as_tensor(matrix.col, dtype=torch.long, device=device)
    counts = torch.as_tensor(matrix.data, dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(config.seed)
    history = []
    for epoch in range(config.epochs):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(counts), generator=generator).split(config.batch_size):
            idx = idx.to(device)
            optimizer.zero_grad()
            loss = model(rows[idx], cols[idx], counts[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        history.append(float(total / len(counts)))
        print(f'Epoch {epoch+1}/{config.epochs}: loss={history[-1]:.6f}', flush=True)
    np.save(destination, model.export_embeddings())
    destination.with_suffix('.json').write_text(json.dumps({'method': args.embedding, 'config': asdict(config), 'loss_history': history}, indent=2))
    print('Saved:', destination)


if __name__ == '__main__':
    main()
