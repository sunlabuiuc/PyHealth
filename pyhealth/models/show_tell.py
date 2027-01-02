"""Show-and-Tell CNN-RNN report generator.

Authors: Caroline Stoklosinski (cstokl3), Sarah Downden (sdowden2)
Paper: William Boag, Tzu-Ming Harry Hsu, Matthew McDermott, Gabriela Berner,
    Emily Alsentzer, and Peter Szolovits. "Baselines for Chest X-Ray Report
    Generation." PMLR 116:126-140, 2020.
    https://proceedings.mlr.press/v116/boag20a.html
Architecture: Oriol Vinyals, Alexander Toshev, Samy Bengio, and Dumitru Erhan.
    "Show and Tell: A Neural Image Caption Generator." CVPR 2015.
Description:
    The neural baseline of Boag et al.: an image feature vector is projected
    to the word-embedding size and fed as the first input of an LSTM, which
    then writes the report one token at a time. Trained with token-level
    cross-entropy, teacher forcing and scheduled sampling; decoded greedily
    or with beam search and a length bonus.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..datasets import SampleDataset
from .base_model import BaseModel


class ShowTell(BaseModel):
    """Show-and-Tell CNN-RNN that generates a report from a chest X-ray.

    The input is either a precomputed image feature vector (a ``"tensor"``
    field such as the 1024-d DenseNet-121 features of
    :class:`~pyhealth.tasks.CXRReportGeneration`) or an image (an ``"image"``
    field), which is first encoded by ``image_encoder``, by default a
    DenseNet-121 whose feature map is mean-pooled to 1024 values. A linear
    layer projects the vector to ``embedding_dim``; it is the LSTM's first
    input, followed by the ``<start>`` token and the report tokens.

    During training, ``sampling_probability`` is the chance, per token and
    example, of feeding the model its own sampled previous token instead of
    the ground truth (scheduled sampling, Bengio et al. 2015). Boag et al.
    raise it by 0.05 every 16 of 64 epochs; see :meth:`sampling_schedule`.

    Args:
        dataset: The training :class:`~pyhealth.datasets.SampleDataset`. It
            must have one input field (features or image) and one
            ``"sequence"`` output field whose vocabulary contains
            ``start_token`` and ``end_token``.
        embedding_dim: Size of word embeddings and of the projected image
            vector. The paper uses 256.
        hidden_dim: LSTM hidden size.
        num_layers: Number of LSTM layers.
        dropout: Dropout on embeddings and LSTM outputs.
        sampling_probability: Initial scheduled-sampling probability.
        image_encoder: Optional module mapping a batch of images to
            ``(batch, image_encoder_dim)`` vectors. Used only for image
            inputs; defaults to a randomly initialized DenseNet-121.
        image_encoder_dim: Output size of ``image_encoder`` (1024 for the
            default DenseNet-121).
        start_token: Token that starts every target sequence.
        end_token: Token that ends every target sequence.

    Raises:
        ValueError: If the dataset does not have exactly one input field, has
            no sequence output field, or the vocabulary lacks the start or
            end token.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import ShowTell
        >>> samples = [
        ...     {"patient_id": "p0", "image_features": [0.1, 0.2, 0.3],
        ...      "findings": ["<start>", "no", "effusion", "<end>"]},
        ...     {"patient_id": "p1", "image_features": [0.3, 0.1, 0.0],
        ...      "findings": ["<start>", "small", "effusion", "<end>"]},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"image_features": "tensor"}, {"findings": "sequence"}
        ... )
        >>> model = ShowTell(dataset, embedding_dim=8, hidden_dim=8)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> output = model(**batch)
        >>> output["loss"].dim(), output["logit"].shape[:2]
        (0, torch.Size([2, 3]))
        >>> len(model.generate(beam_size=2, max_length=5, **batch))
        2
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        sampling_probability: float = 0.0,
        image_encoder: nn.Module | None = None,
        image_encoder_dim: int = 1024,
        start_token: str = "<start>",
        end_token: str = "<end>",
    ) -> None:
        super().__init__(dataset)
        if len(self.feature_keys) != 1:
            raise ValueError(
                f"ShowTell needs exactly one input field, got {self.feature_keys}"
            )
        self.feature_key = self.feature_keys[0]
        self.report_key = self._find_report_key(dataset)
        vocab = dict(dataset.output_processors[self.report_key].code_vocab)
        for token in (start_token, end_token):
            if token not in vocab:
                raise ValueError(f"vocabulary of '{self.report_key}' lacks {token}")
        self.vocab = vocab
        self.index_to_token = {index: token for token, index in vocab.items()}
        self.pad_index = vocab.get("<pad>", 0)
        self.start_index = vocab[start_token]
        self.end_index = vocab[end_token]
        self.vocab_size = max(vocab.values()) + 1
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.sampling_probability = sampling_probability

        processor = dataset.input_processors[self.feature_key]
        self.uses_images = type(processor).__name__ == "ImageProcessor"
        if self.uses_images:
            self.image_encoder = image_encoder or self.default_image_encoder(
                in_channels=dataset[0][self.feature_key].shape[0]
            )
            feature_dim = image_encoder_dim
        else:
            self.image_encoder = None
            feature_dim = int(dataset[0][self.feature_key].reshape(-1).shape[0])
        self.feature_dim = feature_dim

        self.image_projection = nn.Linear(feature_dim, embedding_dim)
        self.embedding = nn.Embedding(
            self.vocab_size, embedding_dim, padding_idx=self.pad_index
        )
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_dim, self.vocab_size)

    @staticmethod
    def _find_report_key(dataset: SampleDataset) -> str:
        keys = [
            key
            for key, processor in dataset.output_processors.items()
            if hasattr(processor, "code_vocab")
        ]
        if len(keys) != 1:
            raise ValueError(
                "ShowTell needs exactly one 'sequence' output field, got "
                f"{list(dataset.output_processors)}"
            )
        return keys[0]

    @staticmethod
    def default_image_encoder(in_channels: int = 1) -> nn.Module:
        """DenseNet-121 trunk whose final feature map is mean-pooled.

        Args:
            in_channels: Channels of the input images (1 for grayscale).

        Returns:
            A module mapping ``(batch, in_channels, H, W)`` images to
            ``(batch, 1024)`` vectors. Weights are random; load pretrained
            ones (e.g. from torchxrayvision) for real use.

        Examples:
            >>> import torch
            >>> encoder = ShowTell.default_image_encoder(in_channels=1)
            >>> encoder(torch.zeros(1, 1, 64, 64)).shape
            torch.Size([1, 1024])
        """
        from torchvision.models import densenet121

        trunk = densenet121(weights=None).features
        if in_channels != 3:
            trunk.conv0 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        return nn.Sequential(
            trunk, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1)
        )

    @staticmethod
    def sampling_schedule(
        epoch: int, every: int = 16, step: float = 0.05, maximum: float = 1.0
    ) -> float:
        """Scheduled-sampling probability for an epoch, as in Boag et al.

        Args:
            epoch: Zero-based epoch number.
            every: Epochs between increases.
            step: Increase per ``every`` epochs.
            maximum: Upper bound of the probability.

        Returns:
            ``min(maximum, (epoch // every) * step)``.

        Examples:
            >>> [ShowTell.sampling_schedule(e) for e in (0, 16, 40, 63)]
            [0.0, 0.05, 0.1, 0.15]
        """
        return min(maximum, round((epoch // every) * step, 10))

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Maps images or feature vectors to ``(batch, embedding_dim)``.

        Args:
            images: ``(batch, feature_dim)`` features, or ``(batch, C, H, W)``
                images when the model was built for image inputs.

        Returns:
            The projected image embedding, the LSTM's first input.
        """
        images = images.to(self.device).float()
        if self.image_encoder is not None:
            images = self.image_encoder(images)
        return self.image_projection(images.reshape(images.shape[0], -1))

    def _start_state(
        self, image_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Feeds the image embedding to the LSTM and returns its state."""
        _, state = self.lstm(self.dropout(image_embedding).unsqueeze(1))
        return state

    def _step(
        self, tokens: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One decoding step: token ids ``(batch,)`` to logits ``(batch, V)``."""
        embedded = self.dropout(self.embedding(tokens)).unsqueeze(1)
        output, state = self.lstm(embedded, state)
        return self.output_layer(self.dropout(output.squeeze(1))), state

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Computes next-token logits and the cross-entropy loss.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`,
                holding the input field and the padded report token ids
                ``(batch, T)`` that start with ``<start>``.

        Returns:
            A dictionary with ``logit`` ``(batch, T - 1, vocab_size)`` for
            predicting tokens 1..T-1, ``y_true`` (those token ids) and
            ``loss``, the mean cross-entropy over non-padding tokens.
        """
        reports = kwargs[self.report_key].to(self.device).long()
        state = self._start_state(self.encode_images(kwargs[self.feature_key]))
        inputs, targets = reports[:, :-1], reports[:, 1:]
        if self.training and self.sampling_probability > 0:
            logits = self._scheduled_sampling_logits(inputs, state)
        else:
            embedded = self.dropout(self.embedding(inputs))
            output, _ = self.lstm(embedded, state)
            logits = self.output_layer(self.dropout(output))
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1),
            ignore_index=self.pad_index,
        )
        return {"loss": loss, "logit": logits, "y_true": targets}

    def _scheduled_sampling_logits(
        self, inputs: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Teacher forcing where each input token is, with probability
        ``sampling_probability``, replaced by a token sampled from the model's
        previous prediction."""
        logits = []
        tokens = inputs[:, 0]
        for t in range(inputs.shape[1]):
            if t > 0:
                with torch.no_grad():
                    sampled = torch.multinomial(F.softmax(logits[-1], dim=-1), 1)
                use_sample = (
                    torch.rand(inputs.shape[0], device=inputs.device)
                    < self.sampling_probability
                )
                tokens = torch.where(use_sample, sampled.squeeze(1), inputs[:, t])
            step_logits, state = self._step(tokens, state)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    def _to_tokens(self, ids: list[int]) -> list[str]:
        tokens = []
        for index in ids:
            if index == self.end_index:
                break
            if index not in (self.pad_index, self.start_index):
                tokens.append(self.index_to_token.get(index, "<unk>"))
        return tokens

    @torch.no_grad()
    def generate(
        self,
        beam_size: int = 1,
        max_length: int = 100,
        length_bonus: float = 0.0,
        **kwargs: Any,
    ) -> list[list[str]]:
        """Writes a report for every image in a batch.

        Args:
            beam_size: 1 for greedy decoding, otherwise the beam width (the
                paper uses 4).
            max_length: Maximum number of generated tokens.
            length_bonus: Added per token to a finished beam's log-probability
                when rescoring the final candidates, which counters beam
                search's preference for short reports.
            **kwargs: A batch holding the input field (the report field, if
                present, is ignored).

        Returns:
            One token list per example, without ``<start>`` and ``<end>``.
        """
        was_training = self.training
        self.eval()
        embedding = self.encode_images(kwargs[self.feature_key])
        if beam_size <= 1:
            reports = self._greedy(embedding, max_length)
        else:
            reports = [
                self._beam_search(
                    embedding[i : i + 1], beam_size, max_length, length_bonus
                )
                for i in range(embedding.shape[0])
            ]
        self.train(was_training)
        return reports

    def _greedy(self, embedding: torch.Tensor, max_length: int) -> list[list[str]]:
        state = self._start_state(embedding)
        tokens = torch.full((embedding.shape[0],), self.start_index, device=self.device)
        generated, done = [], torch.zeros_like(tokens, dtype=torch.bool)
        for _ in range(max_length):
            logits, state = self._step(tokens, state)
            tokens = logits.argmax(dim=-1)
            generated.append(tokens)
            done |= tokens == self.end_index
            if bool(done.all()):
                break
        ids = torch.stack(generated, dim=1).tolist()
        return [self._to_tokens(row) for row in ids]

    def _beam_search(
        self,
        embedding: torch.Tensor,
        beam_size: int,
        max_length: int,
        length_bonus: float,
    ) -> list[str]:
        """Beam search for one example; returns the best report's tokens."""
        h, c = self._start_state(embedding)
        state = (h.repeat(1, beam_size, 1), c.repeat(1, beam_size, 1))
        tokens = torch.full((beam_size,), self.start_index, device=self.device)
        scores = torch.full((beam_size,), -math.inf, device=self.device)
        scores[0] = 0.0  # all beams start identical; keep one alive
        histories: list[list[int]] = [[] for _ in range(beam_size)]
        finished: list[tuple[float, list[int]]] = []
        for _ in range(max_length):
            logits, state = self._step(tokens, state)
            candidates = scores.unsqueeze(1) + F.log_softmax(logits, dim=-1)
            top_scores, top_index = candidates.reshape(-1).topk(2 * beam_size)
            keep_beams, keep_tokens, keep_scores = [], [], []
            for score, index in zip(top_scores.tolist(), top_index.tolist()):
                if score == -math.inf:
                    break
                beam, token = divmod(index, self.vocab_size)
                history = histories[beam] + [token]
                if token == self.end_index:
                    finished.append((score + length_bonus * len(history), history))
                elif len(keep_beams) < beam_size:
                    keep_beams.append(beam)
                    keep_tokens.append(token)
                    keep_scores.append(score)
            if not keep_beams:
                break
            if len(finished) >= beam_size:
                # Live scores only fall, but each later token can add at most
                # the length bonus, so stop once no live beam can catch up.
                reachable = max(keep_scores) + max(length_bonus, 0.0) * (max_length + 1)
                if max(f[0] for f in finished) >= reachable:
                    break
            beams = torch.tensor(keep_beams, device=self.device)
            pad = beam_size - len(keep_beams)
            if pad:
                beams = torch.cat([beams, beams[:1].repeat(pad)])
                keep_tokens += keep_tokens[:1] * pad
                keep_scores += [-math.inf] * pad
            state = (state[0][:, beams], state[1][:, beams])
            histories = [
                histories[b] + [t] for b, t in zip(beams.tolist(), keep_tokens)
            ]
            tokens = torch.tensor(keep_tokens, device=self.device)
            scores = torch.tensor(keep_scores, device=self.device)
        for score, history in zip(scores.tolist(), histories):
            if score > -math.inf:
                finished.append((score + length_bonus * len(history), history))
        best = max(finished, key=lambda item: item[0])[1]
        return self._to_tokens(best)
