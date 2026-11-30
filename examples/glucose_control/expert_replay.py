"""Populate the replay buffer with basal-bolus expert experience."""

from pathlib import Path

from replay_buffer import ReplayBuffer

from pyhealth.datasets import SimGlucoseDataset, get_dataloader
from pyhealth.tasks.glucose_control import GlucoseControlTask, rl4bg_root


def initialize_expert_buffer(
    buffer: ReplayBuffer,
    patient_name: str = "adult#001",
    duration_hrs: float = 480,
    seed: int = 1,
    batch_size: int = 256,
) -> int:
    """Generate expert transitions using PyHealth and append them to a buffer.

    Args:
        buffer: Replay buffer with sufficient unused capacity.
        patient_name: Virtual patient identifier.
        duration_hrs: Requested expert simulation duration in hours.
        seed: Random seed for the expert simulation.
        batch_size: PyHealth DataLoader minibatch size.

    Returns:
        Number of expert transitions added. Early termination may reduce
        this count below the requested simulation horizon.

    Raises:
        ValueError: If no samples are generated or capacity is insufficient.
    """
    root_dir = Path(rl4bg_root())
    data_dir = root_dir / "bgp" / "simglucose" / "params"
    dataset = SimGlucoseDataset(root=str(data_dir))

    task = GlucoseControlTask(
        duration_hrs=duration_hrs,
        history_hrs=4,
        seed=seed,
        reward_fun=None,
        hist_init=True,
        patient_id=patient_name,
    )
    sample_dataset = dataset.set_task(task, num_workers=1)

    print("Expert samples:", len(sample_dataset))

    if len(sample_dataset) == 0:
        raise ValueError("No expert samples generated.")

    if len(buffer) + len(sample_dataset) > buffer.capacity:
        raise ValueError("Insufficient replay buffer capacity.")

    loader = get_dataloader(
        sample_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    initial_size = len(buffer)

    for batch in loader:
        states = batch["state"].cpu().numpy()
        actions = batch["action"].cpu().numpy()
        rewards = batch["reward"].cpu().numpy()
        next_states = batch["next_state"].cpu().numpy()
        dones = batch["done"].cpu().numpy()
        truncated = batch["truncated"].cpu().numpy()

        for i in range(len(states)):
            buffer.add(
                state=states[i],
                action=actions[i],
                reward=rewards[i],
                next_state=next_states[i],
                done=dones[i],
                truncated=truncated[i],
            )

    num_expert_samples = len(buffer) - initial_size
    assert num_expert_samples == len(sample_dataset)

    print("Expert transitions added:", num_expert_samples)
    print("Replay buffer size:", len(buffer))

    return num_expert_samples
