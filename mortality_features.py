"""Encode and cache newest-first MIMIC notes using frozen Bio_ClinicalBERT."""

import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from binary_training import save_checkpoint


CLINICAL_BERT = "emilyalsentzer/Bio_ClinicalBERT"
SCIBERT = "allenai/scibert_scivocab_uncased"
MAX_SEQUENCE_LENGTH = 512
MAX_CHUNKS = 30
EMBEDDING_DIM = 4 * 768
CLINICAL_FIELDS = ("age", "OASIS", "SAPS II", "SOFA")
FEATURE_DIM = EMBEDDING_DIM + len(CLINICAL_FIELDS)


def choose_device(device=None):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def load_clinical_encoder(device=None):
    from transformers import AutoModel, AutoTokenizer

    # The checkpoint has a cased vocabulary. Set casing explicitly when loading it.
    tokenizer = AutoTokenizer.from_pretrained(CLINICAL_BERT, do_lower_case=False, use_fast=True)
    model = AutoModel.from_pretrained(CLINICAL_BERT)
    model.requires_grad_(False).eval().to(choose_device(device))
    return tokenizer, model


def note_token_chunks(notes, tokenizer):
    """Yield at most 30 BERT inputs per stay, starting at the end of its newest note."""
    payload = MAX_SEQUENCE_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)
    emitted = 0
    for note in notes:
        ids = tokenizer(note, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        for end in range(len(ids), 0, -payload):
            start = max(0, end - payload)
            yield [tokenizer.cls_token_id, *ids[start:end], tokenizer.sep_token_id]
            emitted += 1
            if emitted == MAX_CHUNKS:
                return


@torch.no_grad()
def extract_stay_embeddings(samples, tokenizer, encoder, batch_size=8, *, clinical=None):
    """Return one CPU tensor per stay, with 3076 columns when clinical values are supplied."""
    if batch_size < 1:
        raise ValueError("Encoder batch size must be positive")
    if (
        encoder.config.hidden_size != 768
        or encoder.config.num_hidden_layers < 4
        or encoder.config.max_position_embeddings < MAX_SEQUENCE_LENGTH
    ):
        raise ValueError("Expected a BERT encoder with 768 hidden units, four layers, and 512 positions")
    encoder.requires_grad_(False).eval()
    device = next(encoder.parameters()).device

    def chunks_with_stay_index():
        for stay_index, sample in enumerate(samples):
            for ids in note_token_chunks(sample["notes"], tokenizer):
                yield stay_index, ids

    embeddings = [[] for _ in samples]
    chunks = chunks_with_stay_index()
    while batch := list(islice(chunks, batch_size)):
        inputs = tokenizer.pad(
            {"input_ids": [ids for _, ids in batch]}, padding=True, return_tensors="pt"
        ).to(device)
        hidden_states = encoder(**inputs, output_hidden_states=True, return_dict=True).hidden_states
        # Section 4.1 uses the hidden state at [CLS], before BERT's pooler.
        cls = torch.cat([layer[:, 0, :] for layer in hidden_states[-4:]], dim=1).float().cpu()
        if clinical is not None:
            clinical_rows = clinical[[stay_index for stay_index, _ in batch]]
            cls = torch.cat((cls, clinical_rows), dim=1)
        for (stay_index, _), vector in zip(batch, cls):
            embeddings[stay_index].append(vector)

    result = []
    for index, vectors in enumerate(embeddings):
        if not vectors:
            raise ValueError(f"ICU stay {samples[index]['visit_id']} has no tokenizable notes")
        result.append(torch.stack(vectors))
        vectors.clear()
    return result


def clinical_values(samples):
    rows = []
    for sample in samples:
        demographics = sample.get("demographics", sample)
        scores = sample["severity_scores"]
        if len(scores) != 3:
            raise ValueError("Expected severity_scores in OASIS, SAPS II, SOFA order")
        rows.append([demographics["age"], *scores])
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(CLINICAL_FIELDS))


class ClinicalTransform:
    """Fit numeric imputation and scaling on training stays only."""

    def __init__(self, training_samples):
        values = clinical_values(training_samples)
        self.medians = np.asarray([
            np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0
            for column in values.T
        ], dtype=np.float32)
        imputed = np.where(np.isfinite(values), values, self.medians)
        self.mean = imputed.mean(axis=0)
        scale = imputed.std(axis=0)
        self.scale = np.where(scale > 0, scale, 1.0)

    def __call__(self, samples):
        values = clinical_values(samples)
        imputed = np.where(np.isfinite(values), values, self.medians)
        return torch.from_numpy((imputed - self.mean) / self.scale)

    def state_dict(self):
        return {key: getattr(self, key).tolist() for key in ("medians", "mean", "scale")}

    @classmethod
    def from_state_dict(cls, state):
        transform = cls.__new__(cls)
        for key in ("medians", "mean", "scale"):
            setattr(transform, key, np.asarray(state[key], dtype=np.float32))
        return transform


def feature_fingerprint(samples, transform):
    """Bind cached rows to the input stays, their order, notes, and numerical transform."""
    digest = hashlib.sha256()
    digest.update(json.dumps([1, CLINICAL_BERT, MAX_SEQUENCE_LENGTH, MAX_CHUNKS, transform.state_dict()]).encode())
    digest.update(clinical_values(samples).tobytes())
    for sample in samples:
        row = [sample["patient_id"], sample["visit_id"], sample["notes"]]
        digest.update(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def prepare_mortality_features(train, val, test, *, cache_dir=None, batch_size=8, device=None):
    """Build full CPU feature matrices once per split and optionally reuse them from disk.

    The result is (clinical_transform, features_by_split). Each split holds one
    matrix per stay in the supplied order. Only the training covariates fit the transform.
    """
    if not len(train):
        raise ValueError("At least one training stay is needed to fit the clinical transform")
    transform = ClinicalTransform(train)
    encoder = None
    features_by_split = {}
    for name, samples in (("train", train), ("val", val), ("test", test)):
        if not len(samples):
            features_by_split[name] = []
            continue
        path = Path(cache_dir) / f"{name}.pt" if cache_dir is not None else None
        if path is not None:
            fingerprint = feature_fingerprint(samples, transform)
            if path.is_file():
                cached = torch.load(path, map_location="cpu", weights_only=True)
                if cached["fingerprint"] == fingerprint:
                    features_by_split[name] = cached["features"]
                    continue
                del cached
        if encoder is None:
            tokenizer, encoder = load_clinical_encoder(device)
        features = extract_stay_embeddings(samples, tokenizer, encoder, batch_size, clinical=transform(samples))
        if path is not None:
            save_checkpoint({"fingerprint": fingerprint, "features": features}, path)
        features_by_split[name] = features
    return transform, features_by_split
