"""A pretrained reader that points at the answer inside a passage."""

from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    BertConfig,
    BertForQuestionAnswering,
)

from ..datasets import SampleDataset
from .base_model import BaseModel

TINY_VOCAB = 100
MAX_ANSWER_TOKENS = 30


def _tiny_word_id(word: str) -> int:
    """Map a word into the small test vocabulary. 0 is padding."""
    number = 0
    for character in word.lower():
        number = (number * 33 + ord(character)) % (TINY_VOCAB - 5)
    return number + 5


class SleepQAReader(BaseModel):
    """Predict the answer span with a pretrained question-answering model.

    The default model is DistilBERT already trained on SQuAD. The paper's
    reader is BioBERT-BioASQ, which reached 0.61 exact match and 0.73
    token-level F1 when given the correct passage. ``tiny=True`` builds a
    one-layer model with no download. Tests use that.

    >>> from pyhealth.datasets import create_sample_dataset
    >>> from pyhealth.models import SleepQAReader
    >>> samples = [{
    ...     "patient_id": "p1",
    ...     "question": "what helps?",
    ...     "passage": "warm milk helps sleep",
    ...     "answer": "warm milk",
    ... }]
    >>> data = create_sample_dataset(
    ...     samples,
    ...     {"question": "text", "passage": "text"},
    ...     {"answer": "text"},
    ... )
    >>> model = SleepQAReader(data, tiny=True)
    >>> out = model(
    ...     question=["what helps?"],
    ...     passage=["warm milk helps sleep"],
    ...     answer=["warm milk"],
    ... )
    >>> out["loss"].ndim
    0
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str = "distilbert-base-uncased-distilled-squad",
        max_length: int = 256,
        tiny: bool = False,
    ) -> None:
        super().__init__(dataset)
        if max_length < 8:
            raise ValueError("max_length must be at least 8")
        self.model_name = model_name
        self.max_length = max_length
        self.tiny = tiny
        if tiny:
            config = BertConfig(
                vocab_size=TINY_VOCAB,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=64,
                max_position_embeddings=128,
            )
            self.encoder = BertForQuestionAnswering(config)
            self.tokenizer = None
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.encoder = AutoModelForQuestionAnswering.from_pretrained(
                model_name
            )

    def _encode_tiny(
        self, question: list[str], passage: list[str]
    ) -> dict[str, Any]:
        """Encode a batch with a plain word split. Used only by tests."""
        ids_rows = []
        offset_rows = []
        mask_rows = []
        for one_question, one_passage in zip(question, passage):
            ids = [2]
            offsets = [(0, 0)]
            is_passage = [False]
            for word in one_question.split():
                ids.append(_tiny_word_id(word))
                offsets.append((0, 0))
                is_passage.append(False)
            ids.append(3)
            offsets.append((0, 0))
            is_passage.append(False)
            pos = 0
            for word in one_passage.split():
                at = one_passage.find(word, pos)
                if at < 0:
                    break
                ids.append(_tiny_word_id(word))
                offsets.append((at, at + len(word)))
                is_passage.append(True)
                pos = at + len(word)
                if len(ids) >= 120:
                    break
            ids.append(3)
            offsets.append((0, 0))
            is_passage.append(False)
            ids_rows.append(ids)
            offset_rows.append(offsets)
            mask_rows.append(is_passage)
        return self._pad_rows(ids_rows, offset_rows, mask_rows)

    def _encode_pretrained(
        self, question: list[str], passage: list[str]
    ) -> dict[str, Any]:
        """Encode a batch with the pretrained tokenizer."""
        encoded = self.tokenizer(
            list(question),
            list(passage),
            truncation="only_second",
            max_length=self.max_length,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        width = encoded["input_ids"].size(1)
        offset_rows = encoded.pop("offset_mapping").tolist()
        mask_rows = []
        for index in range(len(question)):
            sequence_ids = encoded.sequence_ids(index) or []
            row = [sid == 1 for sid in sequence_ids]
            if len(row) < width:
                row.extend([False] * (width - len(row)))
            mask_rows.append(row[:width])
        input_ids = encoded["input_ids"].to(self.device)
        attention = encoded["attention_mask"].to(self.device)
        passage_mask = torch.tensor(mask_rows, dtype=torch.bool, device=self.device)
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "offsets": offset_rows,
            "passage_mask": passage_mask,
        }

    def _pad_rows(
        self,
        ids_rows: list[list[int]],
        offset_rows: list[list[tuple[int, int]]],
        mask_rows: list[list[bool]],
    ) -> dict[str, Any]:
        """Pad the tiny-tokenizer rows so they stack."""
        width = max(len(row) for row in ids_rows)
        input_ids = torch.zeros(
            len(ids_rows), width, dtype=torch.long, device=self.device
        )
        attention = torch.zeros(
            len(ids_rows), width, dtype=torch.long, device=self.device
        )
        passage_mask = torch.zeros(
            len(ids_rows), width, dtype=torch.bool, device=self.device
        )
        padded_offsets = []
        for index, ids in enumerate(ids_rows):
            input_ids[index, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[index, : len(ids)] = 1
            passage_mask[index, : len(mask_rows[index])] = torch.tensor(
                mask_rows[index]
            )
            offsets = list(offset_rows[index])
            offsets.extend([(0, 0)] * (width - len(offsets)))
            padded_offsets.append(offsets)
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "offsets": padded_offsets,
            "passage_mask": passage_mask,
        }

    def _encode(self, question: list[str], passage: list[str]) -> dict[str, Any]:
        """Turn questions and passages into token ids."""
        if len(question) != len(passage):
            raise ValueError("question and passage must be the same length")
        if len(question) == 0:
            raise ValueError("empty batch")
        if self.tiny:
            return self._encode_tiny(question, passage)
        return self._encode_pretrained(question, passage)

    def _answer_tokens(
        self,
        encoded: dict[str, Any],
        passage: list[str],
        answer: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Token indexes of each answer. Invalid rows are marked False."""
        starts = []
        ends = []
        valid = []
        for index, (one_passage, one_answer) in enumerate(zip(passage, answer)):
            char_start = one_passage.find(one_answer)
            token_indexes = []
            if char_start >= 0:
                char_end = char_start + len(one_answer)
                for token, (start, end) in enumerate(encoded["offsets"][index]):
                    if not bool(encoded["passage_mask"][index, token]):
                        continue
                    if end > char_start and start < char_end and end > start:
                        token_indexes.append(token)
            if token_indexes:
                starts.append(token_indexes[0])
                ends.append(token_indexes[-1])
                valid.append(True)
            else:
                starts.append(0)
                ends.append(0)
                valid.append(False)
        return (
            torch.tensor(starts, dtype=torch.long, device=self.device),
            torch.tensor(ends, dtype=torch.long, device=self.device),
            torch.tensor(valid, dtype=torch.bool, device=self.device),
        )

    def _logits(
        self, encoded: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Start and end scores, with non-passage tokens hidden."""
        output = self.encoder(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )
        hidden = ~encoded["passage_mask"]
        start_logits = output.start_logits.masked_fill(hidden, -1e9)
        end_logits = output.end_logits.masked_fill(hidden, -1e9)
        return start_logits, end_logits

    def forward(
        self,
        question: list[str],
        passage: list[str],
        answer: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Score answer tokens. Add a loss when the answer text is present."""
        encoded = self._encode(question, passage)
        start_logits, end_logits = self._logits(encoded)
        output = {
            "logit": start_logits,
            "y_prob": torch.softmax(start_logits, dim=-1),
            "start_hat": start_logits.argmax(dim=-1),
            "end_hat": end_logits.argmax(dim=-1),
        }
        if answer is None:
            return output
        start_true, end_true, valid = self._answer_tokens(encoded, passage, answer)
        if not bool(valid.any()):
            output["loss"] = start_logits.sum() * 0
            output["y_true"] = start_true
            return output
        output["loss"] = F.cross_entropy(
            start_logits[valid], start_true[valid]
        ) + F.cross_entropy(end_logits[valid], end_true[valid])
        output["y_true"] = start_true
        return output

    def predict(self, question: list[str], passage: list[str]) -> list[str]:
        """Return the predicted answer string for each row."""
        self.eval()
        encoded = self._encode(question, passage)
        with torch.no_grad():
            start_logits, end_logits = self._logits(encoded)
        texts = []
        starts = start_logits.argmax(dim=-1).tolist()
        for index, start in enumerate(starts):
            end = start
            best = -1e18
            limit = min(end_logits.size(1), start + MAX_ANSWER_TOKENS)
            for token in range(start, limit):
                if not bool(encoded["passage_mask"][index, token]):
                    continue
                score = float(end_logits[index, token])
                if score > best:
                    best = score
                    end = token
            char_start = encoded["offsets"][index][start][0]
            char_end = encoded["offsets"][index][end][1]
            if char_end <= char_start:
                texts.append("")
            else:
                texts.append(passage[index][char_start:char_end])
        return texts
