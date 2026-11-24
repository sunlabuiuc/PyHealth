pyhealth.models.TaskAug
=======================

TaskAug learns a training-time augmentation policy for a binary ECG
classification task. The classifier reads a tensor of shape
``(batch, leads, time)`` and returns one probability per trace. It accepts a
PyHealth sample dataset with one tensor input and a binary label processor.
A user who already has preprocessed tensors can omit the dataset and pass
``waveform`` and ``label`` directly.

Algorithm
---------

Each of two successive stages selects one operation from temporal warping,
baseline wander, Gaussian noise, time masking, temporal displacement,
amplitude scaling and identity. Stage-specific categorical logits select the
operation for a minibatch. The five continuous operations have two learnable
magnitudes per stage, one for each class. Masking removes a contiguous 10%
interval. At inference the network reads clean waveforms and needs no label.

A classifier step uses training loss. A separate policy step uses the clean
validation-loss gradient with respect to classifier weights and mixed
derivatives of the augmented training loss. The inverse-Hessian-vector
product is approximated by a truncated Neumann series. The default uses the
identity term and one correction. This is an independent implementation of
the method in `Raghu et al. (2022)
<https://proceedings.mlr.press/v174/raghu22a.html>`_.
The `authors' reference implementation
<https://github.com/aniruddhraghu/ecg_aug/tree/20d9903>`_ informed operation
choices and the hypergradient calculation.

The classifier uses PyHealth's four-stage 1D ResNet-18 backbone. Its
stride-2 convolution and max-pooling stem, three-sample residual kernels and
configurable channel width differ from the reference network. Temporal warp
here integrates positive, piecewise-linear random speeds rather than the
authors' stationary velocity field. Displacement is a fractional shift with
endpoint replication. The other continuous transforms use bounded ranges;
the fixed-mask baseline exposes its interval width. Validation steps keep
the classifier's batch-normalization buffers unchanged.

Training
--------

Create the optimizers once. On each classifier step, train on a batch from
the training fold. For policy training, draw fresh minibatches from the
training and validation folds. Reserve a separate test fold for evaluation.
The general PyHealth training loop can run fixed or frozen policies. The
learned condition requires the explicit second optimizer.

.. code-block:: python

    from pyhealth.models import TaskAug
    from torch.optim import Adam, RMSprop

    model = TaskAug(dataset=dataset, num_leads=12, augmentation="learned")
    classifier_optimizer = Adam(model.classifier.parameters(), lr=1e-3)
    policy_optimizer = RMSprop(model.policy.parameters(), lr=1e-2)

    model.train()
    classifier_optimizer.zero_grad()
    model(**train_batch)["loss"].backward()
    classifier_optimizer.step()

    feature, label = model.feature_keys[0], model.label_keys[0]
    model.policy_step(
        policy_train_batch[feature], policy_train_batch[label],
        validation_batch[feature], validation_batch[label],
        optimizer=policy_optimizer,
    )

    model.eval()
    probabilities = model(**{feature: test_batch[feature]})["y_prob"]

For a paired MI experiment with clean and missing-lead evaluations, see
``examples/ptbxl_mi_taskaug.py``.

API reference
-------------

.. autoclass:: pyhealth.models.TaskAug
    :members: forward, policy_step
    :show-inheritance:
