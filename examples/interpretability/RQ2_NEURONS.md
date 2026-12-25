# Can a language model read a small classifier's hidden units?

This BTY-88 example gives an interpreter the weights and biases of a trained
binary MLP and the mean and population standard deviation of its eight ReLU
activations on an unlabeled calibration split. For each unit it predicts one
anonymous feature and two activation levels, one for feature absence and one
for presence. It also selects a single feature or a pair required jointly.
The interpreter receives no examples, task names, labels, feature identities,
model queries or sample tools.

## Reproduce on CPU

Use the PyHealth checkout containing this example with Python 3.12 and its
dependencies installed. The reference run used PyTorch 2.11.0 and NumPy
2.4.4. For inference install transformers 5.25.1, tokenizers 0.23.3 and
safetensors 0.8.0 with PyTorch 2.11.0. A separate inference environment can
be selected with `--llm-python /path/to/python`.

Set `QWEN_DIR` to a local snapshot of
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The required files are config.json, tokenizer.json, tokenizer_config.json,
generation_config.json and model.safetensors. The runner checks all five
digests. It does not download model files or enable remote code.

From the repository root, use fresh work and output directories.

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m examples.interpretability.run_neuron_benchmark --model-dir "$QWEN_DIR" --work /tmp/rq2-neuron-work --output-dir /tmp/rq2-neuron-results
```

The working directory holds the private mapping, blinded inputs and replies.
Publish only the aggregate result.json files. The results in this PR refer to
code commit `0d9f92edeb4818f9e98ccde391c1fea68a9cfe1d`. We ran
the export, inference and scoring stages separately, then repeated the
export and scoring with the frozen responses. The six prompts matched byte
for byte. Timings vary and greedy token decisions can vary across platforms.

To check the protocol without downloading weights, run
`python -m pytest -q tests/core/test_rq2*neurons.py tests/core/test_rq2_qwen_planted.py`.

## What is measured

- PyHealth's synthetic planted-signal generator uses a fixed dataset seed of
  42 for each task. PatientSplit and training use each of 42, 1337 and 2024.
  Each split contains 140 training, 30 calibration and 30 held-out records.
  These are repeated splits of a fixed cohort per task.
- The classifier uses binary code presence, one hidden layer and fixed
  full-batch gradient descent. The single-feature task gets a varying
  independent distractor to keep both input widths at 34. Feature names
  are permuted. This is a small custom network, separate from the BTY-87
  feature attribution leaderboard. The trained-model experiment covers
  presence and conjunction only.
- The local model runs once per network, greedily choosing valid token
  continuations. The decoder supplies JSON syntax, restricts feature indices
  to the valid range and limits nonnegative activations to tenths from
  0.0 to 9.9. The language model chooses the levels, features and rule.
  Prompt cost includes the chat template. Completion cost includes forced
  syntax. Wall time includes tokenization and decoding, excluding model load.
- Freeze all replies before reading the test split. Simulation MAE averages
  absolute errors over 30 records and eight units. A cyclic shift of the
  targets checks sensitivity to record alignment. Exact recovery requires
  the planted feature set and correct predictions on the held-out labels.
  Invalid or missing replies count as misses in recovery per attempt.
  Each metric reports the number of runs, mean and population standard
  deviation. No clinical records are used.

## Observations

| Task | Classifier accuracy | Qwen MAE | Constant mean MAE | Weights only MAE | Weights and statistics MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 1.000 | 1.382 | 0.410 | 0.270 | 0.160 |
| Conjunction | 0.967 | 1.279 | 0.339 | 0.363 | 0.289 |

Qwen produced six valid replies but selected feature 0 alone in every run.
It recovered none of the six planted rules. Both analytic controls recovered
all six. They share a rule selector based on the change in the readout
when one column is activated in isolation. Their neuron estimates differ.
One uses zero and single-column inputs, the other uses calibration statistics
and the dominant weight's sign. The statistics improved average simulation
accuracy in these controls. The constant predictor makes no rule prediction.

The six calls used 44,053 prompt tokens, 1,050 completion tokens and 223.2
seconds. Only 270 of the completion tokens required choosing among multiple
alternatives. The long numeric inputs, index order, model size and grammar
may all affect the result. These runs cannot isolate their individual effects
or establish how other language models would perform.
