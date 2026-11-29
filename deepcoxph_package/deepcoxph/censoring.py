import numpy as np
import torch

def simulate_additional_censoring(
    times,
    events,
    target_censoring,
    seed=2026
):
    """
    Introduce additional independent random censoring
    to approximate a target censoring rate.
    """
    T = times.detach().cpu().numpy().copy()
    D = events.detach().cpu().numpy().copy()

    original_rate = 1.0 - D.mean()

    if not 0 <= target_censoring < 1:
        raise ValueError("Invalid target censoring rate.")

    if target_censoring <= original_rate:
        return times.clone(), events.clone()

    rng = np.random.default_rng(seed)

    # Generate unit exponential censoring times
    base_censor_times = rng.exponential(
        scale=1.0,
        size=len(T)
    )

    # Search for a suitable censoring rate parameter
    low = 0.0
    high = 1.0

    for _ in range(60):
        rate = (low + high) / 2

        C = base_censor_times / rate

        new_T = np.minimum(T, C)

        new_D = D * (T <= C)

        actual_rate = 1.0 - new_D.mean()

        if actual_rate < target_censoring:
            low = rate
        else:
            high = rate

    return (
        torch.tensor(new_T, dtype=torch.float32),
        torch.tensor(new_D, dtype=torch.float32)
    )
