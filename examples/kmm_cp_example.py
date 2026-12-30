"""KMM-CP on synthetic data: calibrate under a covariate shift, then predict sets.

Run: python examples/kmm_cp_example.py
"""

import numpy as np

from pyhealth.calib.predictionset import KMMCP
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP
from pyhealth.trainer import Trainer


def samples(rng, n, shift, name):
    x = rng.normal(shift, 1.0, size=(n, 4))
    label = np.digitize(x[:, 0] + x[:, 1] + rng.normal(0, 0.5, n), [-0.7, 0.7])
    return [{"patient_id": f"{name}{i}", "features": x[i].tolist(), "label": int(label[i])} for i in range(n)]


def main():
    rng = np.random.default_rng(0)
    train, cal, test = (samples(rng, 300, shift, name) for shift, name in ((0.0, "tr"), (0.0, "ca"), (0.5, "te")))
    data = create_sample_dataset(train + cal + test, {"features": "tensor"}, {"label": "multiclass"})
    train, cal, test = data.subset(range(300)), data.subset(range(300, 600)), data.subset(range(600, 900))
    model = MLP(data)
    Trainer(model, enable_logging=False).train(get_dataloader(train, 32, shuffle=True), epochs=3)

    predictor = KMMCP(model, alpha=0.1, permutations=20, random_state=0)
    predictor.calibrate(cal, test_dataset=test)
    out = Trainer(predictor, enable_logging=False).inference(get_dataloader(test, 32, shuffle=False),
                                                             additional_outputs=["y_predset"])
    y_true, sets = out[0].astype(int), out[3]["y_predset"]
    print(f"coverage {sets[np.arange(len(y_true)), y_true].mean():.3f}, mean set size {sets.sum(1).mean():.2f}")


if __name__ == "__main__":
    main()
