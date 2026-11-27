"""Recreate figures from sanitized test metrics; no MIMIC-IV access needed."""
import csv
from pathlib import Path
from statistics import mean, stdev
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FRACTIONS = [100, 50, 25, 10, 5]
SEEDS = (42, 123, 456)


def main():
    with (ROOT / 'sparsity_test.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    data = {(int(r['pretraining_percent']), r['embedding'], int(r['seed'])): r for r in rows}
    assert len(data) == len(rows) == 30
    x = list(range(len(FRACTIONS)))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 150})
    def values(f, m, metric):
        return [float(data[f, m, seed][metric]) for seed in SEEDS]
    def finish(fig, ax, filename):
        ax.set_xticks(x, [f'{f}%' for f in FRACTIONS])
        ax.set_xlabel('Empirical embedding pretraining cohort retained')
        ax.grid(axis='y', alpha=.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(ROOT / filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
    for metric in ('auroc', 'auprc'):
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        for m, label, color, marker in [('glove','GloVe','#64748b','s'),('keep','KEEP','#087e8b','o')]:
            v = [values(f, m, metric) for f in FRACTIONS]
            ax.errorbar(x, [mean(a) for a in v], yerr=[stdev(a) for a in v],
                        label=label, color=color, marker=marker, capsize=4, linewidth=2)
        ax.set_ylabel(f'Test {metric.upper()}')
        ax.set_title(f'Readmission prediction: {metric.upper()} under data sparsity', loc='left', fontsize=12)
        finish(fig, ax, f'sparsity_{metric}.png')
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for metric, color, marker in [('auroc','#64748b','s'),('auprc','#087e8b','o')]:
        diffs = [[k-g for k,g in zip(values(f,'keep',metric),values(f,'glove',metric))] for f in FRACTIONS]
        ax.errorbar(x, [mean(d) for d in diffs], yerr=[stdev(d) for d in diffs],
                    color=color, marker=marker, capsize=4, linewidth=2, label=metric.upper())
    ax.axhline(0, color='black', linewidth=.8, linestyle='--')
    ax.set_ylabel('KEEP − GloVe (absolute score difference)')
    ax.set_title('Paired test improvement across downstream seeds', loc='left', fontsize=12)
    finish(fig, ax, 'sparsity_improvement.png')


if __name__ == '__main__':
    main()
