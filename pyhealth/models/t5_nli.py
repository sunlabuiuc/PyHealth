"""T5NLI, the T5 classifier we used to reproduce Li et al. (2025) on MedNLI.

Contributors: Qinxi Yu, Henry Che
Paper: "Are Clinical T5 Models Better for Clinical Text?" (ML4H 2025)
    https://proceedings.mlr.press/v259/li25a.html

Input templates and the de-identification tag mapping come from the authors'
code (github.com/yli-z/ml4h_are_clinical_t5_models_better_for_clinical_text).
"""

import re
from collections.abc import Callable

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ..datasets import SampleDataset
from .base_model import BaseModel

T5_TEMPLATE = "mednli premise: {premise} hypothesis: {hypothesis}"
FLAN_TEMPLATE = (
    "Answer entailment, contradiction or neutral. "
    "Premise: {premise} Hypothesis: {hypothesis}"
)

# Order matters: the first matching key wins (e.g. "Hospital Unit Name").
# fmt: off
DEID_TO_TAG = {
    "First Name": "[Name]", "Last Name": "[Name]",
    "Clip Number (Radiology)": "[Reg#]", "Hospital": "[Company]",
    "Numeric Identifier": "[Reg#]", "Location": "[LOC]", "Initials": "[Name]",
    "Known lastname": "[Name]", "Known firstname": "[Name]",
    "Age over 90": "[Age]", "Medical Record Number": "[Reg#]",
    "Telephone/Fax": "[#]", "Name": "[Name]", "Street Address": "[LOC]",
    "Date Range": "[DR]", "Date range": "[DR]", "Serial Number": "[#]",
    "Social Security Number": "[#]", "State": "[State]",
    "E-mail address": "[CI]", "Company": "[Company]", "Pager number": "[#]",
    "Country": "[Country]", "MD Number": "[Reg#]", "Wardname": "[LOC]",
    "College": "[Company]", "Apartment Address": "[LOC]", "URL": "[URL]",
    "CC Contact Info": "[CI]", "Attending Info": "[CI]", "Job Number": "[Reg#]",
    "Year": "[YR]", "Month": "[MO]", "Day": "[DAY]", "Holiday": "[DAY]",
    "Unit Number": "[Reg#]", "PO Box": "[LOC]", "Dictator Info": "[CI]",
    "Provider Number": "[#]",
}
# fmt: on


def _span_to_tag(span: str) -> str:
    # Gives the same output as the authors' convert_deid_tags.py.
    for deid, tag in DEID_TO_TAG.items():
        if deid in span or deid.lower() in span:
            return tag
    if span.strip().isnumeric():
        return "[Reg#]"
    # Dates and months stay as text. The original raises on unknown spans;
    # we keep them as text so one odd note can't crash a long run.
    return span if span.strip() else ""


def replace_deid_tags(text: str) -> str:
    """Replaces MIMIC ``[** ... **]`` spans with short tags.

    Clinical-T5 was pretrained on notes cleaned this way, so we do the same
    to its inputs.

    Examples:
        >>> replace_deid_tags("Seen at [**Hospital1 18**] by [**Last Name 1**].")
        'Seen at  [Company]  by  [Name] .'
    """
    pieces = re.split(r"\[\*\*(.*?)\*\*\]", text)
    # re.split puts the captured spans at odd positions
    pieces = [_span_to_tag(p) if i % 2 else p for i, p in enumerate(pieces)]
    return " ".join(p for p in pieces if p)


class T5NLI(BaseModel):
    """Fine-tunes T5 to write out the label word ("entailment", etc.), as the
    paper does.

    ``predict`` can decode in two ways. ``"greedy"`` lets the model generate
    freely, and anything that isn't a label word counts as invalid (-1).
    ``"constrained"`` is our extension: it scores each label word and picks
    the most likely one, so the answer is always valid.

    Args:
        dataset: Samples with ``premise``/``hypothesis`` text and a
            multiclass ``label`` (e.g. from ``MedNLIClassification``).
        model_name: T5 checkpoint, e.g. ``"google/flan-t5-large"`` or a
            local Clinical-T5 folder.
        template: Input format; use ``FLAN_TEMPLATE`` for FLAN-T5.
        max_source_length: Longer inputs are truncated.
        text_preprocess: Optional function applied to each input string, e.g.
            ``replace_deid_tags`` for Clinical-T5.

    Examples:
        >>> model = T5NLI(train_dataset, model_name="google-t5/t5-small")
        >>> loss = model(**batch)["loss"]
        >>> preds = model.predict(decoding="constrained", **batch)["pred"]
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str = "google-t5/t5-small",
        template: str = T5_TEMPLATE,
        max_source_length: int = 256,
        text_preprocess: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if not {"premise", "hypothesis"} <= set(self.feature_keys):
            raise ValueError("T5NLI needs 'premise' and 'hypothesis' features")
        self.label_key = self.label_keys[0]
        vocab = dataset.output_processors[self.label_key].label_vocab
        self.label_words = sorted(vocab, key=vocab.get)  # index -> word
        self.template = template
        self.max_source_length = max_source_length
        self.text_preprocess = text_preprocess or (lambda s: s)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.t5 = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        labels = self.tokenizer(self.label_words, padding=True, return_tensors="pt")
        self.register_buffer("label_ids", labels.input_ids, persistent=False)
        self.register_buffer("label_mask", labels.attention_mask, persistent=False)

    def _encode(self, batch: dict) -> dict[str, torch.Tensor]:
        texts = []
        for p, h in zip(batch["premise"], batch["hypothesis"]):
            h = h.strip()
            if not h.endswith("."):  # the authors add a final period
                h += "."
            texts.append(
                self.text_preprocess(self.template.format(premise=p, hypothesis=h))
            )
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_source_length,
            return_token_type_ids=False,  # T5 has no token types
            return_tensors="pt",
        )
        return enc.to(self.device)

    def _label_scores(
        self, encoder_hidden: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """(batch, n_labels) sum of token log-probs of each label word."""
        n = self.label_ids.size(0)
        targets = self.label_ids.repeat(len(encoder_hidden), 1)
        mask = self.label_mask.repeat(len(encoder_hidden), 1)
        logits = self.t5(
            encoder_outputs=(encoder_hidden.repeat_interleave(n, dim=0),),
            attention_mask=attention_mask.repeat_interleave(n, dim=0),
            labels=targets.masked_fill(mask == 0, -100),
        ).logits
        logp = logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1))
        return (logp.squeeze(-1) * mask).sum(-1).view(-1, n)

    def forward(self, **batch) -> dict[str, torch.Tensor]:
        """Returns the loss for generating the gold label word.

        In eval mode it also returns ``y_prob``, which lets PyHealth's
        ``Trainer`` and metrics work with this model.
        """
        enc = self._encode(batch)
        y_true = batch[self.label_key].to(self.device).view(-1)
        targets = self.label_ids[y_true].masked_fill(self.label_mask[y_true] == 0, -100)
        out = self.t5(**enc, labels=targets)
        result = {"loss": out.loss, "y_true": y_true}
        if not self.training:
            logit = self._label_scores(
                out.encoder_last_hidden_state, enc.attention_mask
            )
            result.update(logit=logit, y_prob=logit.softmax(-1))
        return result

    @torch.no_grad()
    def predict(self, decoding: str = "greedy", **batch) -> dict:
        """Returns ``pred`` (label indices, -1 = invalid) and ``text``."""
        enc = self._encode(batch)
        if decoding == "constrained":
            hidden = self.t5.get_encoder()(**enc).last_hidden_state
            pred = self._label_scores(hidden, enc.attention_mask).argmax(-1).cpu()
            return {"pred": pred, "text": [self.label_words[i] for i in pred]}
        if decoding != "greedy":
            raise ValueError(f"unknown decoding {decoding!r}")
        out = self.t5.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=8)
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        index = {w: i for i, w in enumerate(self.label_words)}
        return {"pred": torch.tensor([index.get(t.strip(), -1) for t in texts]),
                "text": texts}  # fmt: skip
