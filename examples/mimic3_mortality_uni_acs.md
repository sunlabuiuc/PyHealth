# Uni-ACS Sepsis Mimic 3 mortality ablation

This ablation study is to see the effects of different hyperparameters has on
the clinical scoring predictions. This reproduction was inspried by Li. A, et
al , [*Unified Auto Clinical Scoring (Uni-ACS) with Interpretable ML
models*](https://proceedings.mlr.press/v182/li22a/li22a.pdf) (RMLR 2022).
These runs are done by using

```bash
python  examples/mimic3_mortality_uni_acs.py\
    --root /path/to/mimic-iii
    --full-pipeline (True|False)
```

## 1. Synthetic Ablation Study

Synthetic data generator was carefully created and tuned to be able to produce
a skewed dataset that is able to work well with shap values and score
prediction, and be somewhat like the MIMIC-II dataset, however the data
relations weren't attempted to be preserved. The model itself is
GradientBoostingClassifier with CalibratedClassifierCV.

Running the synthetic data run requires no arguments to be ran.

| Model type | AUROC | AUPRC |
| :---: | :---: | :---: |
| GB [demographics only (2 feat)] | 0.542555 | 0.249605 |
| GB [+ history flags (5 feat)] | 0.518036 | 0.240881 |
| GB [full (10 feat)] | 0.771466 | 0.450811 |
| Uni-ACS integer score custom GB | 0.757288 | 0.424322 |
| Uni-ACS integer score 2nd hp tuned | 0.759253 | 0.443776 |
| Uni-ACS integer score low top_k | 0.744260 | 0.406658 |
| Uni-ACS integer score high top_k | 0.748974 | 0.421263 |
| Uni-ACS integer score low bins | 0.757066 | 0.427495 |
| Uni-ACS integer score high bins | 0.747550 | 0.424982 |
| Uni-ACS integer score low cv | 0.747163 | 0.408068 |
| Uni-ACS integer score high cv | 0.753260 | 0.421186 |
| Uni-ACS integer score baseline | 0.748958 | 0.423352 |

### Discussion

Not surprisingly the GradientBoostingCLassfier with full features and no
scoring algorithm tied to it socred the best, however not too far behind
is the more fine tuned GradientBoostingClassifer with Uni-ACS. What's somewhat
surpsing is that most of the scores are fairly close to each other, while being
somewhat far parameters. While top_K makes sense, due to the top shap values
having a large effect on the scoring metric, it's very surpsing that the lower
number of bins scores higher than the higher number of binds, possibly due to
small bins having more of the shap data decreasing the amount of noise in the
mean shap values.

## 2. MIMIC-III Ablation Study

This study utilizes the MIMIC-III dataset to reproduce a smaller version of the
author's orginal dataset. Access to the datset is required, and utilizing the
root paramater is a requirements to run the dataset.

### With GradientBoostingClassifier + CalibratedClassifierCV

Besides the root, no other argument is need to be passed into the command

| Model type | AUROC | AP |
| :---: | :---: | :---: |
| GB [demographics only (2 feat)] | 0.589884 | 0.381577 |
| GB [+ history flags (5 feat)] | 0.677394 | 0.509505 |
| GB [full (11 feat)] | 0.809147 | 0.709737 |
| Uni-ACS integer score custom GB | 0.783601 | 0.639269 |
| Uni-ACS integer score 2nd hp tuned | 0.790669 | 0.656531 |
| Uni-ACS integer score low top_k | 0.778192 | 0.614721 |
| Uni-ACS integer score high top_k | 0.784900 | 0.655724 |
| Uni-ACS integer score low bins | 0.777930 | 0.632092 |
| Uni-ACS integer score high bins | 0.780714 | 0.655381 |
| Uni-ACS integer score low cv | 0.780737 | 0.651485 |
| Uni-ACS integer score high cv | 0.783900 | 0.640983 |
| Uni-ACS integer score baseline | 0.784900 | 0.655724 |

### With Full Pipeline with PyHealth XGBOOST

This study requires --full-pipeline to be set to True, and due to having to
impute the mimic data to maintain non-nan values, MIMIC-III is a requiremnt
to run full pipeline. Also due to the lack of a calibration, cv is not
hyperparmater tuned and is left out.

The model utilized is Pyhalth's inbuilt XGBoost and having native
integration with TreeShap.

| Model type | AUROC | AP |
| :---: | :---: | :---: |
| GB [demographics only (2 feat)] | 0.589884 | 0.381577 |
| GB [+ history flags (5 feat)] | 0.677394 | 0.509505 |
| GB [full (11 feat)] | 0.809147 | 0.709737 |
| Uni-ACS integer score custom GB | 0.783601 | 0.639269 |
| Uni-ACS integer score 2nd hp tuned | 0.790669 | 0.656531 |
| Uni-ACS integer score low top_k | 0.761609 | 0.565499 |
| Uni-ACS integer score high top_k | 0.760791 | 0.593675 |
| Uni-ACS integer score low bins | 0.766110 | 0.599755 |
| Uni-ACS integer score high bins | 0.762330 | 0.602591 |
| Uni-ACS integer score baseline | 0.760894 | 0.590412 |

### Dicussion

Just like in the synthetic dataset, the GradientBoostingClassifierwith no
Uni-ACS performed best on both models on the MIMIC-III dataset. Also the best
performance out of the Uni-ACS was the finer hyperparameter model. But the
models all performed fairly well against each other in the hyperparmater
ranges, which could potentially mean that the interpreter is fairly lenient
in termins of hyperparameters.

## Limitations

The total number of hyperparameters ranges tested are quite small, and really
only a single type of model was utilized. More ranged of models could be used
to test how hyperparameters effect differrent models. Also due to no
implementation of calibration for PyHealth it wasn't utilized for the XGBoost,
which the paper recommends to utilize.\
