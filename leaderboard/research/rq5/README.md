# RQ5 reproduction experiments

Compare a PyHealth port with a published result and a baseline. From the
repository root, validate the fictional [example.yaml](example.yaml) without
downloading data or training models.

```sh
python -m pyhealth.reproductions leaderboard/research/rq5/example.yaml --validate-only
```

Only load trusted configurations because validation imports Python modules.
A successful check prints the paper title and resolved plan for both roles.

The [reproduction guide](../../../docs/api/reproductions.rst) covers YAML
fields, [training overrides](../../../docs/api/reproductions.rst#configure-training),
checkpoint replay, score interpretation, export rules and
the Python API. See the [RQ5 research question](../../../docs/research/rq5_port_reproducibility.rst)
for the study goals.
