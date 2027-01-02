pyhealth.models.GenoMLClassifier
================================

Multimodal automated machine learning classifier for Parkinson's disease
prediction from clinico-demographic, genetic (GWAS SNPs and polygenic risk
score), and transcriptomic (whole-blood RNA-seq) features, implementing the
GenoML pipeline of `Makarious et al. (npj Parkinson's Disease 2022)
<https://doi.org/10.1038/s41531-022-00288-w>`_.

The model fits its preprocessing pipeline (:class:`~pyhealth.models.GenoMLPreprocessor`)
and multi-algorithm competition once on the training split via
``model.fit(train_loader, val_loader)``, then evaluates and predicts through the
standard PyHealth ``Trainer`` and ``BaseModel`` interfaces.

.. code-block:: python

    from pyhealth.datasets import PPMIDataset, generate_synthetic_ppmi, get_dataloader, split_by_patient
    from pyhealth.models import GenoMLClassifier
    from pyhealth.tasks import ParkinsonsPredictionPPMI
    from pyhealth.trainer import Trainer

    generate_synthetic_ppmi("ppmi_demo", num_patients=120, seed=42)
    dataset = PPMIDataset(root="ppmi_demo", cache_dir="ppmi_demo/.cache")
    samples = dataset.set_task(ParkinsonsPredictionPPMI())
    train_ds, val_ds, test_ds = split_by_patient(samples, [0.6, 0.2, 0.2], seed=42)

    model = GenoMLClassifier(dataset=samples, tune=False, random_state=42)
    model.fit(get_dataloader(train_ds, 32), get_dataloader(val_ds, 32))
    metrics = Trainer(model=model).evaluate(get_dataloader(test_ds, 32))

Things to know:

- ``Trainer.train`` raises a ``TypeError`` for this model: fit it with
  ``model.fit``.
- **No train/test leakage.** Imputation, selective Z-scaling, optional OLS
  confounder residualization, ExtraTrees feature selection, and optional
  chunked VIF pruning are all fit strictly on the training split.
- **Missing modalities.** Both individual ``NaN`` entries and an omitted or
  all-``NaN`` modality at inference time are imputed using training-split
  statistics before prediction.
- **Optional XGBoost.** When ``xgboost`` is installed, ``XGBClassifier`` is
  included as the 12th GenoML candidate algorithm; otherwise the 11
  scikit-learn algorithms compete cleanly.
- **Persistence.** Use ``model.save(path)`` and ``GenoMLClassifier.load(path, dataset)``
  to round-trip the fitted preprocessor and winning scikit-learn estimator via
  ``joblib``.

Example: ``examples/genoml_parkinsons_ppmi.py`` compares clinico-demographic,
genetic, transcriptomic, and combined multimodal models on PPMI discovery and
PDBP external validation cohorts.

.. autoclass:: pyhealth.models.GenoMLClassifier
    :members: fit, forward, optimize_threshold, save, load, build_feature_matrix, predict_numpy
    :show-inheritance:

.. autoclass:: pyhealth.models.GenoMLPreprocessor
    :members: fit, transform, fit_transform
    :show-inheritance:

.. autofunction:: pyhealth.models.get_genoml_candidate_algorithms
