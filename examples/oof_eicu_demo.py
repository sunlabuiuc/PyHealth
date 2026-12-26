# Zhaojie Chai (ZhaojieC)
"""Supplementary patient out-of-fold analysis. Not the primary split."""

import hashlib
import json
import logging
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

from examples import yaib_eicu_demo as x


class OOF(x.Demo):
    def _train_and_test(self, task, model, seed, parts, output_dir):
        # Population materializes the same cohort once. Discard the holdout
        # partition for this separate, explicitly labelled, exploratory analysis.
        d = self.data
        ids = sorted(d.index)
        assert len(d.attrs) == sum(map(len, parts))
        predicted, expected, truth, probs = [], [], [], []
        all_test = set()
        reconstruction = {}
        for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(ids):
            train, test = ({ids[i] for i in ix} for ix in (tr, te))
            assert not train & test and train | test == set(ids)
            assert not all_test & test
            all_test.update(test)

            def extract(group):
                rows = [d.rows[i] for p in sorted(group) for i in d.index[p]]
                return (
                    [r["stay"] for r in rows],
                    torch.stack([r["x"] for r in rows]),
                    torch.stack([r["y"] for r in rows]),
                )

            def key(s):
                return x.key(s, d.attrs[s]["patient_id"])

            def observe(net, stays, y, prob, logits):
                if net.training:
                    return
                assert not torch.is_grad_enabled()
                predicted.extend(map(key, stays))
                truth.extend(y.tolist())
                probs.extend(prob.tolist())

            net = x.DensityLogit(None, observe)
            opt = torch.optim.Adam(net.parameters(), lr=0.05)
            training = extract(train)
            for _ in range(x.EPOCHS):
                opt.zero_grad()
                loss = net(*training)["loss"]
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
            held = extract(test)
            expected.extend(
                map(key, sorted(d.rows[i]["stay"] for p in test for i in d.index[p]))
            )
            net.eval()
            with torch.inference_mode():
                net(*held)
                for s in held[0]:
                    assert s not in reconstruction
                    reconstruction[s] = 1 / (
                        1 + math.exp(-net.slope.item() * d.signal[s] - net.bias.item())
                    )
        assert all_test == set(ids) and set(reconstruction) == set(d.attrs)
        assert len(predicted) == len(d.attrs) and predicted == expected
        assert all(
            abs(reconstruction[r["stay_id"]] - p) < 1e-12
            for r, p in zip(predicted, probs, strict=True)
        )
        rows = list(d.attrs.values())
        trial = x.subgroup_keyed.keyed_run(
            rows,
            predicted,
            truth,
            probs,
            expected_keys=expected,
            seed=seed,
            threshold=0.5,
        )
        self.runs.append(trial)
        report = x.subgroups.subgroup_scores(trial[1], trial[2], threshold=0.5)
        for field in ("sex", "age_group", "ethnicity", "race"):
            info = report["groups"][field]
            if field == "race":
                assert info["scores"] is None
                continue
            for g in info["counts"]:
                subset = [a for a in rows if (a[field] or "unknown") == g]
                points = [(a["label"], reconstruction[a["stay_id"]]) for a in subset]
                if len({y for y, p in points}) == 2:
                    assert abs(info["scores"][g]["auc"] - x.auc(points)) < 1e-9
        self.checks[str(seed)] = x.independent(rows, reconstruction)
        self.executed.append(seed)
        from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

        return {
            "roc_auc": float(roc_auc_score(truth, probs)),
            "accuracy": float(accuracy_score(truth, np.asarray(probs) >= 0.5)),
            "loss": float(log_loss(truth, probs)),
        }


def main():
    assert __debug__
    directory, manifest, destination = map(Path, sys.argv[1:])
    assert x.digest(manifest) == x.SOURCE
    expected = {
        n: h for h, n in (line.split() for line in manifest.read_text().splitlines())
    }
    assert all(x.digest(directory / n) == expected[n] for n in x.FILES)
    version = (
        "supplementary-5fold-demo-5aa22261-"
        + hashlib.sha256(
            (x.SOURCE + x.digest(__file__) + x.digest(x.__file__)).encode()
        ).hexdigest()
    )
    root = destination / version
    root.mkdir(parents=True, exist_ok=False)
    obj = OOF(directory, root, version)
    (ev,) = obj.run_configs
    result = obj.run()[ev]
    assert obj.executed == x.SEEDS
    x.validate(result, obj.checks)
    path = obj.run_output_dir(ev, root) / "result.json"
    assert [p for p in root.rglob("*") if p.is_file()] == [path]
    assert json.loads(path.read_text()) == {
        "version": version,
        "metrics": result.metrics,
        "metadata": result.metadata,
    }
    print(
        "PASS OOF coverage, support, pairwise checks and saved summary",
        flush=True,
    )


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Exception as err:  # noqa: BLE001 - redact data
        print(
            "Probe stopped",
            type(err).__name__,
            [
                (Path(f.filename).name, f.lineno)
                for f in traceback.extract_tb(err.__traceback__)
            ],
        )
        raise SystemExit(1) from None
