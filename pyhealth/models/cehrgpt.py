"""CEHR-GPT: a GPT model of OMOP patient timelines, for synthetic patients.

CEHR-GPT is a GPT decoder trained to predict the next token of a patient
timeline written by :class:`~pyhealth.tasks.CEHRGPTTimelineOMOP`. A synthetic
patient is sampled from a real demographic prompt and decoded into dated visits
with :func:`~pyhealth.tasks.cehrgpt_omop.decode_cehrgpt_timeline`.

Paper:
    Pang C., Jiang X., Pavinkurve N. P., et al. CEHR-GPT: Generating
    Electronic Health Records with Chronological Patient Timelines.
    arXiv:2402.04400. https://arxiv.org/abs/2402.04400

The backbone is GPT-2, as in the authors' code:
https://github.com/knatarajan-lab/cehrgpt
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from pyhealth.datasets import SampleDataset
from pyhealth.processors.cehr_processor import CehrProcessor
from pyhealth.tasks.cehrgpt_omop import (
    DEMOGRAPHIC_PROMPT_SIZE,
    END_TOKEN,
    VISIT_END,
)

from .base_model import BaseModel

IGNORE_INDEX = -100


class CEHRGPT(BaseModel):
    """CEHR-GPT generative model of patient timelines.

    :meth:`forward` is the next-token loss, so the model trains with
    :class:`~pyhealth.trainer.Trainer` on
    :class:`~pyhealth.tasks.CEHRGPTTimelineOMOP`, with no labels. Its dataset
    has no label processor, so ``mode`` is ``None`` and there is no ``y_prob``.
    :meth:`generate` samples synthetic timelines.

    A timeline longer than ``n_positions`` keeps its first tokens, as the paper
    truncates. The defaults are the paper's (Section 4.1): 16 layers, 8 heads,
    128 dimensions, a 512-token context and dropout 0.1.

    Reload a checkpoint only with the fitted processor it was trained on: the
    token ids mean nothing without it.

    Args:
        dataset: A dataset with a ``"cehr"`` field named ``concept_ids`` and no
            label, such as one from :class:`~pyhealth.tasks.CEHRGPTTimelineOMOP`.
        n_layer: Number of transformer blocks.
        n_head: Number of attention heads.
        n_embd: Embedding size.
        n_positions: Context size, including the demographic prompt.
        dropout: Dropout rate.

    Raises:
        ValueError: If ``dataset`` lacks that field or has a label, or the
            sizes do not fit.
        TypeError: If ``concept_ids`` is not a ``"cehr"`` field.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import CEHRGPT
        >>> timeline = ["year:2020", "age:40", "8507", "8527",
        ...             "[VS]", "9202", "320128", "[VE]", "[END]"]
        >>> dataset = create_sample_dataset(
        ...     [{"patient_id": f"p{i}", "concept_ids": timeline} for i in range(2)],
        ...     input_schema={"concept_ids": "cehr"},
        ...     output_schema={},
        ... )
        >>> model = CEHRGPT(dataset, n_layer=1, n_head=2, n_embd=8, n_positions=16)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> model(**batch)["loss"].backward()
        >>> synthetic = model.generate(num_samples=3, max_new_tokens=8, seed=0)
        >>> len(synthetic), synthetic[0][:2]
        (3, ['year:2020', 'age:40'])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        n_layer: int = 16,
        n_head: int = 8,
        n_embd: int = 128,
        n_positions: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(dataset=dataset)
        if self.label_processors:
            raise ValueError(
                "CEHRGPT trains without labels, so its dataset needs an empty "
                f"output_schema, not {sorted(self.label_processors)}; see "
                "CEHRGPTTimelineOMOP."
            )
        processor = dataset.input_processors.get("concept_ids")
        if processor is None:
            raise ValueError(
                "CEHRGPT needs a 'concept_ids' field; see CEHRGPTTimelineOMOP."
            )
        if not isinstance(processor, CehrProcessor):
            raise TypeError(
                "CEHRGPT needs 'concept_ids' of type 'cehr', not "
                f"{type(processor).__name__}; see CEHRGPTTimelineOMOP."
            )
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd {n_embd} must divide by n_head {n_head}.")
        if n_positions <= DEMOGRAPHIC_PROMPT_SIZE:
            raise ValueError(
                f"n_positions {n_positions} leaves no room after the "
                f"{DEMOGRAPHIC_PROMPT_SIZE} prompt tokens."
            )
        vocab = processor.vocab
        if END_TOKEN not in vocab.token_to_id:
            raise ValueError(
                f"The 'concept_ids' vocabulary has no {END_TOKEN} token, so a "
                "generated timeline could never end; build the dataset with "
                "CEHRGPTTimelineOMOP."
            )

        self.processor = processor
        self.n_positions = n_positions
        self.pad_id = vocab.pad_id
        self.end_id = vocab[END_TOKEN]
        self.id_to_token = {i: token for token, i in vocab.token_to_id.items()}
        # Padding, unknown and the processor's own specials are never part of
        # a timeline, so generation must not sample them.
        self.excluded_ids = sorted(
            i for token, i in vocab.token_to_id.items() if token.startswith("<")
        )
        config = GPT2Config(
            vocab_size=vocab.vocab_size,
            n_positions=n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
            bos_token_id=self.end_id,
            eos_token_id=self.end_id,
            pad_token_id=self.pad_id,
        )
        self.gpt = GPT2LMHeadModel(config)
        self._prompts: list[list[int]] | None = None

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Computes the next-token loss.

        Args:
            **kwargs: A batch, with ``concept_ids``.

        Returns:
            A dictionary with ``loss``, ``logit`` of shape ``[B, L, V]`` and
            ``y_true``, the next token at each position, ``-100`` where there
            is none.
        """
        ids = kwargs["concept_ids"].to(self.device).long()[:, : self.n_positions]
        if ids.size(1) == 0:
            ids = ids.new_full((len(ids), 1), self.pad_id)
        mask = ids != self.pad_id
        logits = self.gpt(input_ids=ids, attention_mask=mask.long()).logits

        targets = ids[:, 1:].masked_fill(~mask[:, 1:], IGNORE_INDEX)
        labels = F.pad(targets, (0, 1), value=IGNORE_INDEX)
        if (labels != IGNORE_INDEX).any():
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        else:
            # No timeline has a next token. A zero that keeps the graph, instead
            # of the NaN mean of nothing.
            loss = logits.sum() * 0.0
        return {"loss": loss, "logit": logits, "y_true": labels}

    def _training_prompts(self) -> list[list[int]]:
        """Demographic prompts of the training timelines, read once.

        Read by index, so the order does not depend on how the dataset was last
        shuffled, and the same seed picks the same prompts.
        """
        if self._prompts is None:
            prompts = []
            for index in range(len(self.dataset)):
                ids = self.dataset[index]["concept_ids"]
                ids = ids[:DEMOGRAPHIC_PROMPT_SIZE].tolist()
                if len(ids) == DEMOGRAPHIC_PROMPT_SIZE:
                    prompts.append(ids)
            if not prompts:
                raise ValueError("The training dataset has no demographic prompt.")
            self._prompts = prompts
        return self._prompts

    def _encode_prompts(self, prompts: Sequence[Sequence[str]]) -> list[list[int]]:
        """Maps prompt tokens to ids, rejecting tokens the model never saw."""
        vocab = self.processor.vocab.token_to_id
        encoded = []
        for prompt in prompts:
            if len(prompt) != DEMOGRAPHIC_PROMPT_SIZE:
                raise ValueError(
                    f"A prompt has {DEMOGRAPHIC_PROMPT_SIZE} tokens (year, age, "
                    f"gender, race), not {len(prompt)}: {list(prompt)}."
                )
            unknown = [token for token in prompt if token not in vocab]
            if unknown:
                raise ValueError(
                    f"Prompt tokens {unknown} are not in the model's vocabulary."
                )
            encoded.append([vocab[token] for token in prompt])
        return encoded

    def _to_tokens(self, ids: list[int]) -> list[str]:
        """Turns generated ids into a timeline.

        The timeline stops before ``[END]``. One that reached the length limit
        first is cut after its last complete visit.
        """
        if self.end_id in ids:
            ids = ids[: ids.index(self.end_id)]
            return [self.id_to_token[i] for i in ids]
        tokens = [self.id_to_token[i] for i in ids]
        body = tokens[DEMOGRAPHIC_PROMPT_SIZE:]
        if VISIT_END in body:
            last = len(body) - body[::-1].index(VISIT_END)
            return tokens[:DEMOGRAPHIC_PROMPT_SIZE] + body[:last]
        return tokens[:DEMOGRAPHIC_PROMPT_SIZE]

    @torch.no_grad()
    def generate(
        self,
        num_samples: int | None = None,
        prompts: Sequence[Sequence[str]] | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.95,
        batch_size: int = 64,
        seed: int | None = None,
    ) -> list[list[str]]:
        """Samples synthetic timelines.

        As in the paper, each timeline starts from a demographic prompt drawn
        at random from the training timelines, unless ``prompts`` are given.
        The paper samples with ``top_p`` 0.95, its best setting, or ``top_k``
        300. Pass the results to
        :func:`~pyhealth.tasks.cehrgpt_omop.decode_cehrgpt_timeline`, which
        returns ``None`` for the ones that do not decode.

        Args:
            num_samples: Number of timelines, drawn from the training prompts.
            prompts: Prompts to continue instead, each ``year:<year>``,
                ``age:<age>``, a gender and a race concept.
            max_new_tokens: Limit on generated tokens. Defaults to the room
                left in the context, which is also the most allowed.
            temperature: Softmax temperature.
            top_k: Keep only the ``top_k`` likeliest tokens; ``0`` turns it off.
            top_p: Keep the likeliest tokens up to this total probability.
            batch_size: Timelines sampled at once.
            seed: Seed for reproducible sampling, which leaves the global
                random state as it was. Without it, sampling follows the global
                torch seed.

        Returns:
            One token list per timeline, starting with its prompt, without the
            closing ``[END]``. A timeline that reached the length limit first
            is cut after its last complete visit.

        Raises:
            ValueError: If not exactly one of ``num_samples`` and ``prompts`` is
                given, or the arguments are out of range.
        """
        if (num_samples is None) == (prompts is None):
            raise ValueError("Pass exactly one of num_samples and prompts.")
        if num_samples is not None and num_samples < 1:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        if top_k < 0 or not 0 < top_p <= 1:
            raise ValueError(
                f"Need top_k >= 0 and 0 < top_p <= 1, got {top_k}, {top_p}."
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        room = self.n_positions - DEMOGRAPHIC_PROMPT_SIZE
        if max_new_tokens is None:
            max_new_tokens = room
        if not 0 < max_new_tokens <= room:
            raise ValueError(
                f"max_new_tokens must be in 1..{room} for a {self.n_positions}-"
                f"token context, got {max_new_tokens}."
            )

        encoded = self._encode_prompts(prompts) if prompts is not None else None
        pool = self._training_prompts() if encoded is None else None

        was_training = self.training
        self.eval()
        accelerated = self.device.type != "cpu"
        timelines: list[list[str]] = []
        try:
            with torch.random.fork_rng(
                devices=[self.device] if accelerated else [],
                enabled=seed is not None,
                device_type=self.device.type if accelerated else None,
            ):
                if seed is not None:
                    torch.manual_seed(seed)
                if encoded is None:
                    picks = torch.randint(len(pool), (num_samples,)).tolist()
                    encoded = [pool[i] for i in picks]
                for start in range(0, len(encoded), batch_size):
                    batch = torch.tensor(
                        encoded[start : start + batch_size], device=self.device
                    )
                    # Finished timelines are filled with [END], where
                    # _to_tokens cuts them, rather than with padding.
                    output = self.gpt.generate(
                        input_ids=batch,
                        attention_mask=torch.ones_like(batch),
                        do_sample=True,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=self.end_id,
                        pad_token_id=self.end_id,
                        suppress_tokens=self.excluded_ids,
                    )
                    timelines.extend(self._to_tokens(row) for row in output.tolist())
        finally:
            self.train(was_training)
        return timelines
