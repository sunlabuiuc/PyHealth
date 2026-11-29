# Historical reduced-budget pilot

These preserved artifacts were the original PR evidence: 2,000 train,
1,799 validation/test patients each, 20 SSL / 10 fine-tuning epochs, batch 32,
one training seed. They remain historical observations, not the current primary
results. The pilot's original manifest/source hashes are retained unchanged.

| Configuration | Test AP | ROC-AUC |
|---|---:|---:|
| A counts | 0.3745 | 0.7669 |
| B 16 bins | 0.4143 | 0.7954 |
| C presence | 0.3710 | 0.7688 |
| D no indicator | 0.4065 | 0.7860 |
| XGBoost counts | 0.4998 | 0.8512 |
| XGBoost presence | 0.4876 | 0.8483 |

Tree baselines outperformed these short neural runs. D's higher clean AP was
specific to this budget and seed. The full-budget results now lead the
[main write-up](../../README.md); the ablation ordering changed.
