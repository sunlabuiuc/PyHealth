SACGRU
======

SACGRU is a recurrent soft actor-critic model for simulated closed-loop
blood glucose control, based on the study by Fox et al. (2020),
`Deep Reinforcement Learning for Closed-Loop Blood Glucose Control
<https://proceedings.mlr.press/v126/fox20a.html>`_.

The model uses GRU encoders for the Gaussian actor, a single Q-network,
a value network, and a target value network. The entropy temperature is
learned automatically.

Inputs and outputs
------------------

The state represents a four-hour history sampled at five-minute intervals.
A flattened observation contains 48 glucose values followed by 48 insulin
values. The model converts observations to recurrent tensors of shape
``(batch, 48, 2)``.

The following state shapes are accepted by ``prepare_state``, ``forward``,
``select_action`` and ``training_step``:

* ``(96,)``: a single flattened observation.
* ``(batch, 96)``: a batch of flattened observations.
* ``(48, 2)``: a single recurrent observation.
* ``(batch, 48, 2)``: a batch of recurrent observations.

The ``forward`` method returns the Gaussian policy parameters
``action_mean``, ``action_std`` and ``action_log_std``. The ``select_action``
method returns a tensor of shape ``(batch, 1)`` with actions squashed to
``[-1, 1]``. These are normalized policy actions, not physical insulin doses;
the simulator handles action scaling.

Training
--------

SACGRU uses its own ``training_step`` method rather than a standard
supervised PyHealth trainer. A replay transition contains the current state,
action, reward, next state and terminal indicator. For a batch of transitions,
action, reward and done must be tensors of shape ``(batch, 1)`` on the model
device. True terminal transitions disable bootstrapping; time-limit
truncations can retain bootstrapping by using ``done=0``.

The training step updates the entropy temperature, Q-network, value network,
actor and target value network. It returns a dictionary of scalar loss values
and the updated entropy temperature.

Example
-------

The following example runs a single optimization step using synthetic
transitions. It does not require the glucose simulator or patient data.

.. code-block:: python

    import torch
    from pyhealth.models import SACGRU

    model = SACGRU(hidden_size=8, num_layers=1, device="cpu")
    state = torch.zeros(2, 96)
    next_state = torch.ones(2, 96)
    action = torch.tensor([[0.2], [0.7]])
    reward = torch.tensor([[-2.0], [-4.0]])
    done = torch.tensor([[0.0], [1.0]])

    losses = model.training_step(state, action, reward, next_state, done)
    print(losses)

    model.eval()
    action = model.select_action(state, deterministic=True)
    print(action.shape)  # torch.Size([2, 1])

For simulated expert transitions, see :class:`~pyhealth.datasets.SimGlucoseDataset`
and :class:`~pyhealth.tasks.GlucoseControlTask`. The example training scripts
are located in ``examples/glucose_control/``.

API reference
-------------

.. autoclass:: pyhealth.models.SACGRU
    :members:
    :undoc-members:
    :show-inheritance:
