# WatchSleepNet Examples

WatchSleepNet is a sleep-stage classification algorithm that uses inter-beat interval (IBI) signals derived from polysomnography (PSG) data (ECG, PPG, heart rate). The original paper utilized a two-stage pre-training process, where the model was pre-trained on a large corpus of high quality PSG data like the Sleep Heart Health Study (SHHS) and the Multi-Ethnic Study of Atherosclerosis (MESA) and then fine-tuned on a smaller set of data collected from wearable devices like the Dataset for Real-time sleep stage EstimAtion using Multisensor wearable Technology (DREAMT).

These examples run an end-to-end pipeline for processing datasets to extract IBI from signals, pre-training a model, fine-tuning, and then performing evaluation of a trained model.

Run the commands from the PyHealth repository root with the environment where PyHealth is installed.

## Synthetic Data Generation

If you do not have access to the restricted datasets (SHHS, MESA, DREAMT), the synthetic data generator script can be used to generate datasets for testing. Run the command and pass in the desired dataset to generate (`dreamt`, `mesa`, `shhs`), the number of samples, and the output folder path.

```bash
python examples/watchsleepnet/watchsleepnet_synthetic_data.py \
    --dataset shhs --num-samples 5 --output-dir synthetic/shhs
```

The script will create a folder with the same structure and simulated PSG files as the target dataset. Since the PSG files are randomly generated, they will likely result in poor model training results compared to real data but they can be used to validate the pipeline works.

Generate enough samples for a 60/20/20 train/test/validate split. Each recording defaults to 20 epochs of 30 seconds; use `--epochs` to change this, `--seed` for deterministic output, and `--overwrite` to replace a non-empty output directory. If `--output-dir` is omitted, the dataset is written to `synthetic_data/<dataset>`.

## Training Model

To train the model, specify paths to the SHHS and MESA dataset, output path, and number of epochs.

The script will perform data transformation to IBI and train the model on the extracted IBI. `--loss` accepts `ce` (default), `weighted_ce`, `focal`, or `inverse_focal`.

```bash
python examples/watchsleepnet/watchsleepnet_pretrain_shhs_mesa.py \
    --shhs-root /path/to/shhs --mesa-root /path/to/mesa --epochs 200 \
    --output-dir output/watchsleepnet-pretrain
```

The output directory contains `pretrained.pt`, `training_history.csv`, `results.csv`, `results.json`, and a reusable PyHealth cache under `cache/shhs` and `cache/mesa`.

### Ablations

Use `--quantization` to train with `fp32` (default), `bf16`, or `fp16` compute:

```bash
python examples/watchsleepnet/watchsleepnet_pretrain_shhs_mesa.py \
    --shhs-root /path/to/shhs --mesa-root /path/to/mesa --epochs 200 \
    --output-dir output/watchsleepnet-pretrain-bf16 --quantization bf16
```

Architecture flags override the defaults for one run. For example, to disable the TCN and self-attention and shrink the model:

```bash
python examples/watchsleepnet/watchsleepnet_pretrain_shhs_mesa.py \
    --shhs-root /path/to/shhs --mesa-root /path/to/mesa --epochs 200 \
    --output-dir output/watchsleepnet-no-tcn-attn \
    --use-tcn false --use-attention false \
    --hidden-dim 128 --num-heads 8 --num-layers 2 --tcn-layers 1
```

## Fine Tuning Model

After a model is trained, a `pretrained.pt` model checkpoint will be saved in the output folder. This checkpoint is used for reloading the model for further training or evaluation.

To fine tune the model, specify the checkpoint model path, the dataset, path to the fine tune dataset, number of epochs to fine tune, and the output folder for the trained model. `--loss` and the architecture flags from the pretraining section can also be overridden here.

```bash
python examples/watchsleepnet/watchsleepnet_finetune.py --dataset dreamt \
    --root /path/to/dreamt \
    --checkpoint output/watchsleepnet-pretrain/pretrained.pt \
    --epochs 5 --output-dir output/watchsleepnet-finetune
```

The output directory contains `finetuned.pt`, `training_history.csv`, `results.csv`, `results.json`, and a reusable cache under `cache`.

## Quantizing Model

A model trained at full precision `fp32` can be quantized to a lower precision `bf16` or `fp16`. 

```bash
python examples/watchsleepnet/watchsleepnet_quantize.py \
    --checkpoint output/watchsleepnet-pretrain/pretrained.pt \
    --output output/watchsleepnet-pretrain/pretrained_bf16.pt \
    --quantization bf16
```

The quantized model will be saved to a separate `.pt` file that can be loaded for further fine tuning or evaluation. A `quantization.json` report (or the path passed to `--report`) records the resulting tensor dtype counts.

## Evaluating Performance

To evaluate a trained model checkpoint, specify the dataset, path to the dataset, the trained model checkpoint, and the output folder.

To avoid reprocessing the dataset, pass `--cache-dir` pointing to the PyHealth cache generated during training or fine tuning.

```bash
python examples/watchsleepnet/watchsleepnet_evaluate.py \
    --checkpoint output/watchsleepnet-finetune/finetuned.pt \
    --dataset dreamt --root /path/to/dreamt \
    --cache-dir output/watchsleepnet-finetune/cache \
    --output-dir output/watchsleepnet-evaluate
```

Evaluation reuses the task settings stored in the checkpoint (`points_per_epoch`, `max_epochs`, `signal_source`, and `scorer`); the matching CLI flags override them. The output folder saves `results.csv`, `results.json`, and `confusion_matrix.png` with overall metrics (Accuracy, macro/weighted F1, AUROC, Cohen's Kappa) and per-class Wake/NREM/REM F1.

All real-data training and evaluation scripts accept `--peak-backend`; it defaults to `scipy` so IBI extraction is reproducible. Pass `--peak-backend auto`, `neurokit`, or `biosppy` to opt into the reference detectors, which require optional packages that PyHealth does not install.

## Additional Datasets

Two additional datasets that were not used by the original model were implemented: Sleep-Accel and ISRUC. For ISRUC, IBI signals are extracted from the ECG channel; for Sleep-Accel, they are extracted from heart rate.

For ISRUC, point `--root` at one extracted subgroup folder. Each subject folder contains `<id>/<id>.rec` plus the expert hypnograms `<id>_1.txt` and `<id>_2.txt`. The ECG channel may be named (`X2`, `ECG`, `EKG`, etc.) or, in some exports, numerically labelled; in the latter case the EDF transducer field (`EKG_Channel`) is used to locate it. Use `--scorer expert1` (default) or `expert2`.

```bash
python examples/watchsleepnet/watchsleepnet_finetune.py --dataset isruc \
    --root /path/to/ISRUC-Sleep-I \
    --checkpoint output/watchsleepnet-pretrain/pretrained.pt \
    --epochs 10 --output-dir output/watchsleepnet-finetune-isruc
```

For Sleep-Accel, point `--root` at a directory containing `heart_rate/`, `labels/`, `motion/`, and `steps/` subdirectories.

```bash
python examples/watchsleepnet/watchsleepnet_finetune.py --dataset sleep_accel \
    --root /path/to/sleep-accel \
    --checkpoint output/watchsleepnet-pretrain/pretrained.pt \
    --epochs 10 --output-dir output/watchsleepnet-finetune-sleep-accel
```

To evaluate a trained model on either dataset, use the same `--dataset` and `--root` pattern (plus `--cache-dir` to reuse the training cache).

```bash
python examples/watchsleepnet/watchsleepnet_evaluate.py \
    --checkpoint output/watchsleepnet-finetune-sleep-accel/finetuned.pt \
    --dataset sleep_accel --root /path/to/sleep-accel \
    --cache-dir output/watchsleepnet-finetune-sleep-accel/cache \
    --output-dir output/watchsleepnet-evaluate-sleep-accel
```

`sleep-accel` is not a valid dataset name; use `sleep_accel`.

