pyhealth.datasets.UKBiobankDataset
===================================

Reads an exported `UK Biobank <https://www.ukbiobank.ac.uk>`_ participant table
(Bycroft et al., `Nature 2018 <https://doi.org/10.1038/s41586-018-0579-z>`_) and
turns diagnoses, cancers, deaths, sex and lifestyle answers into dated events.

Training Delphi-2M
------------------

This recipe uses the model size, learning rate and weight decay of
``config/train_delphi.py`` in the `reference code
<https://github.com/gerstung-lab/Delphi>`_ (Shmatko et al., `Nature 2025
<https://doi.org/10.1038/s41586-025-09529-3>`_).

.. code-block:: python

    import torch

    from pyhealth.datasets import (
        UKBiobankDataset,
        get_dataloader,
        split_by_patient,
    )
    from pyhealth.models import Delphi
    from pyhealth.tasks import DelphiTrajectoryUKB
    from pyhealth.trainer import Trainer

    if __name__ == "__main__":
        dataset = UKBiobankDataset(root="/path/to/ukb")
        samples = dataset.set_task(
            DelphiTrajectoryUKB(max_seq_len=96, require_birth=True)
        )
        train, val, test = split_by_patient(samples, [0.8, 0.1, 0.1], seed=42)
        model = Delphi(
            samples,
            n_embd=120,
            n_layer=12,
            n_head=12,
            t_min=0.1,
            # The task already gives one sample per event, so the prefix losses
            # would count early events many times.
            causal_sequence_loss=False,
        )
        trainer = Trainer(model=model, metrics=["accuracy"])
        trainer.train(
            get_dataloader(train, batch_size=128, shuffle=True),
            get_dataloader(val, batch_size=128),
            epochs=5,
            optimizer_class=torch.optim.AdamW,
            optimizer_params={"lr": 6e-4, "betas": (0.9, 0.99)},
            weight_decay=0.2,
            max_grad_norm=1.0,
        )
        # Same-day events cannot be predicted; see mask_ties in Delphi.
        later = [i for i, s in enumerate(test) if float(s["time_to_next"]) > 0]
        print(trainer.evaluate(get_dataloader(test.subset(later), batch_size=128)))

The reference training does a few things this recipe leaves out. It reads the sex
and lifestyle codes but never predicts them, and it shifts the lifestyle dates at
random. It adds random "no event" tokens, about one every five years. Its learning
rate warms up and then decays over 150,000 steps. To leave the lifestyle codes out
altogether, pass ``exclude_prefixes=("BMI_", "Smoking_", "Alcohol_")`` to the task.

.. autoclass:: pyhealth.datasets.UKBiobankDataset
    :members:
    :undoc-members:
    :show-inheritance:
