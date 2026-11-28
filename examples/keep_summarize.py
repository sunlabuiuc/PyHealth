"""Summarize KEEP validation or test logs without exporting patient data."""
import argparse
import re
import statistics as st
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--root', type=Path, default=Path('outputs/keep'))
    parser.add_argument('--layout', choices=['pct', 'p'], default='pct',
                        help='Prefer 50pct (primary experiment) or p050 when both exist')
    args = parser.parse_args()
    split, sub = ('Test', 'test_logs') if args.test else ('Validation', 'logs')
    dirs = {100: args.root / 'reproduction'}
    for fraction in (50, 25, 10, 5):
        primary = args.root / 'sparsity' / f'{fraction:02d}pct'
        alternate = args.root / 'sparsity' / f'p{fraction:03d}'
        candidates = (primary, alternate) if args.layout == 'pct' else (alternate, primary)
        existing = [d for d in candidates if d.is_dir()]
        if existing:
            dirs[fraction] = existing[0]
            if len(existing) > 1:
                print(f'Warning: both layouts exist for {fraction}%; using {existing[0]} only')
        else:
            print(f'Warning: missing directory for {fraction}%')
    print(f'{split} results (mean ± sample SD)')
    for fraction, directory in dirs.items():
        print(f'\n{fraction}%: {directory / sub}')
        methods = ('random', 'glove', 'initialized_glove', 'keep') if fraction == 100 else ('glove', 'keep')
        for method in methods:
            vals = []
            for seed in (42, 123, 456):
                path = directory / sub / f'{method}_seed{seed}.log'
                if not path.is_file():
                    print(f'Warning: missing {path.name}')
                    continue
                t = path.read_text(encoding='utf-8', errors='replace')
                a = re.findall(rf'{split} AUROC:\s*([0-9.]+)', t)
                b = re.findall(rf'{split} AUPRC:\s*([0-9.]+)', t)
                if not a or not b:
                    print(f'Warning: incomplete {path.name}')
                    continue
                vals.append((float(a[-1]), float(b[-1])))
            if vals:
                au, pr = zip(*vals)
                sd = lambda x: st.stdev(x) if len(x) > 1 else float('nan')
                print(f'{method:<18} n={len(vals)} AUROC {st.mean(au):.4f} ± {sd(au):.4f}  AUPRC {st.mean(pr):.4f} ± {sd(pr):.4f}')


if __name__ == '__main__':
    main()
