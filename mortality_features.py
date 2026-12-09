"""Encode newest-first MIMIC notes using frozen Bio_ClinicalBERT."""

from itertools import islice

import numpy as np
import torch


CLINICAL_BERT = "emilyalsentzer/Bio_ClinicalBERT"
SCIBERT = "allenai/scibert_scivocab_uncased"
MAX_SEQUENCE_LENGTH = 512
MAX_CHUNKS = 30
EMBEDDING_DIM = 4 * 768
CLINICAL_FIELDS = ("age", "OASIS", "SAPS II", "SOFA")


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
            yield tokenizer.build_inputs_with_special_tokens(ids[start:end])
            emitted += 1
            if emitted == MAX_CHUNKS:
                return


@torch.no_grad()
def extract_stay_embeddings(samples, tokenizer, encoder, batch_size=8):
    """Return one CPU tensor of shape (number of chunks, 3072) per input sample."""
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
