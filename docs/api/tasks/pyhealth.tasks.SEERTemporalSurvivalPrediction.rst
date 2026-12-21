SEERTemporalSurvivalPrediction
==============================

The task evaluates fixed-horizon survival prediction on patients diagnosed
later than the training patients. It uses ``SEERDataset`` and the labels,
features and encodings of ``SEERSurvivalPrediction``.

The cohort has two periods of diagnosis years. By default 2004-2007 is for
training and validation and 2008-2009 is for testing. A patient with tumors
in both periods has no samples, and tumors diagnosed outside both periods
are dropped.

``temporal_split`` returns the matching ``SubjectSplit``. It divides the
patients of the earlier period at random into training and validation
patients and uses the patients of the later period for testing. A
``PatientSplit`` of the same task splits the same cohort at random, which
measures how much the random split overstates performance on later years.

.. code-block:: python

    from pyhealth.datasets import SEERDataset
    from pyhealth.tasks import SEERTemporalSurvivalPrediction

    if __name__ == "__main__":
        dataset = SEERDataset("local_data", cache_dir="local_data/cache")
        task = SEERTemporalSurvivalPrediction(60, encoding="one_hot")
        split = task.temporal_split(dataset, val_ratio=0.1, seed=42)
        train, validation, test = dataset.set_task(task, split=split)

.. autoclass:: pyhealth.tasks.SEERTemporalSurvivalPrediction
    :members:
