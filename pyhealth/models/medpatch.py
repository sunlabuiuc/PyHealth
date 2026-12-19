"""MedPatch: confidence-guided multi-stage fusion of clinical modalities.

Paper:
    Al Jorf, B., & Shamout, F. E. (2025). MedPatch: Confidence-Guided
    Multi-Stage Fusion for Multimodal Clinical Data. MLHC 2025, PMLR 298.
    https://arxiv.org/abs/2508.09182

Official code: https://github.com/nyuad-cai/MedPatch (``CMSMAFusion`` in
``models/fusion.py`` and ``MSMA_Trainer`` in ``trainers/MSMA_trainer.py``).
The repository has no license, so this is a reimplementation from the paper
and a reading of that code, not a copy.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel

STAGES = ("unimodal", "confidence", "fusion")


class _Head(nn.Module):
    """LayerNorm followed by a linear layer, the official ``MLPClassifier``."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(x))


class ViTTokens(nn.Module):
    """Wraps a torchvision ``VisionTransformer`` to return all its tokens.

    The class token comes first, then one token per image patch, all after
    the encoder's final layer norm.

    Args:
        vit: A ``torchvision.models.VisionTransformer``.

    Examples:
        >>> import torch
        >>> from torchvision.models import VisionTransformer
        >>> from pyhealth.models.medpatch import ViTTokens
        >>> vit = VisionTransformer(
        ...     image_size=32, patch_size=16, num_layers=1, num_heads=2,
        ...     hidden_dim=8, mlp_dim=16,
        ... )
        >>> ViTTokens(vit)(torch.zeros(2, 3, 32, 32)).shape
        torch.Size([2, 5, 8])
    """

    def __init__(self, vit: nn.Module) -> None:
        super().__init__()
        self.vit = vit
        self.token_dim = int(vit.hidden_dim)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.vit._process_input(img)
        cls = self.vit.class_token.expand(x.shape[0], -1, -1)
        return self.vit.encoder(torch.cat([cls, x], dim=1))


def _default_vit(pretrained: bool) -> ViTTokens:
    """ImageNet ViT-B/16 from torchvision (the paper uses timm's ViT-small)."""
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    return ViTTokens(vit_b_16(weights=ViT_B_16_Weights.DEFAULT if pretrained else None))


def _expected_calibration_error(
    probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10
) -> torch.Tensor:
    """Mean over classes of the expected calibration error (ECE).

    As the official ``Calibration.compute_ece``: each class is a binary
    decision at 0.5, whose confidence ``max(p, 1 - p)`` is binned into
    ``n_bins`` equal-width bins and compared with the decision's accuracy.

    Args:
        probs: ``[N, C]`` predicted probabilities.
        labels: ``[N, C]`` binary labels.
        n_bins: Number of confidence bins.

    Returns:
        A scalar tensor.
    """
    edges = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    ece = torch.zeros((), device=probs.device)
    for c in range(probs.shape[1]):
        p, y = probs[:, c], labels[:, c].long()
        predicted = (p >= 0.5).long()
        confidence = torch.where(predicted == 1, p, 1 - p)
        correct = (predicted == y).float()
        for lower, upper in pairwise(edges):
            in_bin = (confidence > lower) & (confidence <= upper)
            if in_bin.any():
                gap = (confidence[in_bin].mean() - correct[in_bin].mean()).abs()
                ece = ece + gap * in_bin.float().mean()
    return ece / probs.shape[1]


class MedPatch(BaseModel):
    """MedPatch for EHR time series, chest X-rays and clinical notes.

    MedPatch (Al Jorf and Shamout, MLHC 2025) fuses modalities that are often
    missing, in four stages, each set with :meth:`set_stage` (or, for
    calibration, run by :meth:`calibrate`) and trained with
    :class:`~pyhealth.trainer.Trainer`:

    1. ``"unimodal"``: each modality's encoder and prediction head, with a
       binary cross-entropy loss per modality over the samples that have it.
    2. ``"confidence"``: encoders frozen, a linear confidence predictor per
       modality gives each token its own logit per class, trained with binary
       cross-entropy against the sample's label.
    3. :meth:`calibrate`: a temperature per token position and class is
       fitted on validation data, modality by modality, keeping the epoch
       with the lowest expected calibration error.
    4. ``"fusion"``: encoders and confidence frozen, the token confidence ``max(sigmoid(l / t), 1 -
       sigmoid(l / t))`` splits each modality's tokens, per class, into a
       high-confidence group (at least ``confidence_threshold``) and a low
       one. Each group is average-pooled and projected, and the groups of all
       modalities feed a high- and a low-confidence classifier (the joint
       module). A missingness classifier reads which modalities are present.
       The late module mixes the unimodal, missingness, low- and
       high-confidence logits with softmax weights, renormalized over the
       modalities present. The loss is a softmax-weighted sum of the
       high-confidence, low-confidence and late losses.

    Encoders, as in the official code: a one-layer LSTM over the EHR time
    steps (its hidden states are the tokens, its last state the sample
    feature); a ViT over the image (its tokens are projected, the class token
    is the sample feature); and a frozen BERT over each note, split into
    chunks of ``text_max_length`` tokens whose hidden states are averaged per
    position (the projected tokens are averaged into the sample feature).
    As in the official code, the encoders train only in the unimodal stage.

    The prediction (``logit``, ``y_prob``) is the late module's. Deviations
    from the official code: padded EHR time steps and padded note positions
    are left out of pooling and of the confidence loss; a missing modality
    contributes zero vectors to the joint module, as in the paper; the late
    weights are renormalized per class; the EHR temperature also applies with
    several labels; the official trainer instead reports the best of its
    high, low, late and averaged heads; and the default image encoder is
    torchvision's ViT-B/16 (the paper uses timm's ViT-small at 384 pixels;
    any torchvision ``VisionTransformer`` can be passed instead).

    Modalities come from the dataset's input schema: ``ehr_key`` is required,
    and each of ``cxr_key``, ``radiology_key`` and ``discharge_key`` is used
    when present. Notes are ``"text"`` features, an empty string meaning the
    note is missing.

    Args:
        dataset: The dataset, with one binary or multilabel label.
        ehr_key: ``[T, F]`` EHR time series. A stay ends at its last time step
            that is not all zeros (the collate function pads with zeros).
        cxr_key: ``[3, H, W]`` chest X-ray.
        cxr_mask_key: 1 when the image is present. Without it, an all-zero
            image is missing.
        radiology_key: Radiology reports, concatenated.
        discharge_key: Discharge note.
        embed_dim: Width of the EHR LSTM and of the projected tokens.
        confidence_threshold: Token confidence, in ``[0.5, 1]``, at which a
            token counts as high-confidence.
        cxr_encoder: A torchvision ``VisionTransformer``. Default ViT-B/16.
        cxr_pretrained: Whether the default ViT loads ImageNet weights.
        text_encoder: A Hugging Face BERT model, frozen here. Default
            ``text_model_name``.
        tokenizer: The fast tokenizer of ``text_encoder``.
        text_model_name: Checkpoint loaded when ``text_encoder`` is None.
        text_max_length: Tokens per note chunk.
        max_ehr_length: EHR time steps with their own temperature (later
            steps share the last one). Default: the longest stay in
            ``dataset``, found by reading every sample, so pass it for a
            large dataset.

    Examples:
        >>> import torch
        >>> from torchvision.models import VisionTransformer
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MedPatch
        >>> samples = [
        ...     {"patient_id": f"p{i}", "ehr": torch.randn(4, 3),
        ...      "cxr": torch.randn(3, 32, 32), "cxr_mask": float(i % 2),
        ...      "mortality": i % 2}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"ehr": "tensor", "cxr": "tensor", "cxr_mask": "tensor"},
        ...     output_schema={"mortality": "binary"},
        ...     dataset_name="medpatch_demo",
        ... )
        >>> vit = VisionTransformer(
        ...     image_size=32, patch_size=16, num_layers=1, num_heads=2,
        ...     hidden_dim=8, mlp_dim=16,
        ... )
        >>> model = MedPatch(dataset, embed_dim=8, cxr_encoder=vit)
        >>> model.modalities
        ['ehr', 'cxr']
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> model.set_stage("confidence")
        >>> model.set_stage("fusion")
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        ehr_key: str = "ehr",
        cxr_key: str = "cxr",
        cxr_mask_key: str = "cxr_mask",
        radiology_key: str = "radiology",
        discharge_key: str = "discharge",
        embed_dim: int = 512,
        confidence_threshold: float = 0.75,
        cxr_encoder: nn.Module | None = None,
        cxr_pretrained: bool = True,
        text_encoder: nn.Module | None = None,
        tokenizer: Any = None,
        text_model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        text_max_length: int = 512,
        max_ehr_length: int | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if len(self.label_keys) != 1:
            raise ValueError("MedPatch supports exactly one label key.")
        self.label_key = self.label_keys[0]
        if self.mode not in ("binary", "multilabel"):
            raise ValueError(
                f"MedPatch needs a binary or multilabel label; got {self.mode!r}."
            )
        if ehr_key not in self.feature_keys:
            raise ValueError(f"ehr_key {ehr_key!r} is not an input of the dataset.")
        if not 0.5 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.5, 1].")

        self.ehr_key = ehr_key
        self.cxr_key = cxr_key
        self.cxr_mask_key = cxr_mask_key
        self.note_keys = {"radiology": radiology_key, "discharge": discharge_key}
        self.confidence_threshold = confidence_threshold
        self.text_max_length = text_max_length
        self.num_labels = self.label_processor.output_size()

        self.modalities = ["ehr"]
        if cxr_key in self.feature_keys:
            self.modalities.append("cxr")
        self.modalities += [m for m, k in self.note_keys.items() if k in self.feature_keys]
        num_mods = len(self.modalities)
        c = self.num_labels

        if max_ehr_length is None:
            max_ehr_length = max(self._ehr_tensor(s[ehr_key]).shape[0] for s in dataset)
        ehr_dim = int(self._ehr_tensor(dataset[0][ehr_key]).shape[-1])
        self.ehr_lstm = nn.LSTM(ehr_dim, embed_dim, batch_first=True)

        token_dims = {"ehr": embed_dim}
        max_positions = {"ehr": max_ehr_length}
        self.unimodal_heads = nn.ModuleDict()
        self.high_proj = nn.ModuleDict()
        self.low_proj = nn.ModuleDict()

        if "cxr" in self.modalities:
            if cxr_encoder is None:
                cxr_encoder = _default_vit(cxr_pretrained)
            elif not isinstance(cxr_encoder, ViTTokens):
                cxr_encoder = ViTTokens(cxr_encoder)
            self.cxr_encoder = cxr_encoder
            image = torch.as_tensor(dataset[0][cxr_key]).float().unsqueeze(0)
            with torch.no_grad():
                num_tokens = self.cxr_encoder(image).shape[1]
            token_dims["cxr"] = self.cxr_encoder.token_dim
            max_positions["cxr"] = num_tokens
            self.cxr_proj = nn.Linear(self.cxr_encoder.token_dim, embed_dim)

        if any(m in self.modalities for m in self.note_keys):
            if text_encoder is None:
                from transformers import AutoModel, AutoTokenizer

                text_encoder = AutoModel.from_pretrained(text_model_name)
                tokenizer = AutoTokenizer.from_pretrained(text_model_name)
            if tokenizer is None:
                raise ValueError("tokenizer is required with text_encoder.")
            # Kept out of the module tree: frozen, and not saved in checkpoints.
            self._text = [text_encoder.eval().requires_grad_(False), tokenizer]
            hidden = int(text_encoder.config.hidden_size)
            self.note_fc = nn.ModuleDict()
            for m in self.modalities:
                if m in self.note_keys:
                    token_dims[m] = hidden
                    max_positions[m] = text_max_length
                    self.note_fc[m] = nn.Linear(hidden, embed_dim)

        for m in self.modalities:
            self.unimodal_heads[m] = _Head(embed_dim, c)
            if m != "ehr":
                self.high_proj[m] = nn.Linear(token_dims[m], embed_dim)
                self.low_proj[m] = nn.Linear(token_dims[m], embed_dim)

        # Stage 2-3: confidence predictors and per-position temperatures.
        self.confidence = nn.ModuleDict(
            {m: nn.Linear(token_dims[m], c) for m in self.modalities}
        )
        self.temperature = nn.ParameterDict(
            {m: nn.Parameter(torch.ones(max_positions[m], c)) for m in self.modalities}
        )

        # Stage 4: joint, missingness and late modules.
        self.high_classifier = _Head(num_mods * c * embed_dim, c)
        self.low_classifier = _Head(num_mods * c * embed_dim, c)
        self.missingness_classifier = _Head(num_mods, c)
        self.late_weights = nn.Parameter(torch.ones(num_mods + 3, c))
        self.loss_weights = nn.Parameter(torch.ones(3))
        self.register_buffer("fusion_initialized", torch.tensor(False))

        self.stage = "unimodal"
        self.set_stage("unimodal")

    @staticmethod
    def _ehr_tensor(value: Any) -> torch.Tensor:
        return torch.as_tensor(value).float()

    def set_stage(self, stage: str) -> None:
        """Selects the training stage and which parameters train.

        The encoders train only in ``"unimodal"``, the confidence predictors
        only in ``"confidence"``. ``"fusion"`` trains the unimodal heads and
        the joint, missingness and late modules; started the first time, it
        copies each modality's token projection into its high- and
        low-confidence projections, as the official ``equalize`` does.

        Args:
            stage: ``"unimodal"``, ``"confidence"`` or ``"fusion"``.

        Examples:
            >>> model.set_stage("confidence")  # doctest: +SKIP
            >>> model.calibrate(get_dataloader(val, batch_size=16))  # doctest: +SKIP
            >>> model.set_stage("fusion")  # doctest: +SKIP
        """
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}; got {stage!r}.")
        if stage == "fusion" and not bool(self.fusion_initialized):
            with torch.no_grad():
                for m in self.high_proj:
                    source = self.cxr_proj if m == "cxr" else self.note_fc[m]
                    for proj in (self.high_proj[m], self.low_proj[m]):
                        proj.load_state_dict(source.state_dict())
            self.fusion_initialized.fill_(True)
        self.stage = stage

        self.requires_grad_(False)
        encoders = [self.ehr_lstm, self.unimodal_heads]
        if "cxr" in self.modalities:
            encoders += [self.cxr_encoder, self.cxr_proj]
        if hasattr(self, "note_fc"):
            encoders.append(self.note_fc)
        if stage == "unimodal":
            trainable = encoders
        elif stage == "confidence":
            trainable = [self.confidence]
        else:
            trainable = [
                self.unimodal_heads,
                self.high_proj,
                self.low_proj,
                self.high_classifier,
                self.low_classifier,
                self.missingness_classifier,
            ]
            self.late_weights.requires_grad_(True)
            self.loss_weights.requires_grad_(True)
        for module in trainable:
            module.requires_grad_(True)

    # ----------------------------------------------------------------- encoders
    def _ehr_inputs(self, value: Any) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._ehr_tensor(value).to(self.device)
        steps = torch.arange(x.shape[1], device=x.device)
        real = (x != 0).any(dim=-1)
        lengths = torch.where(real, steps + 1, 0).amax(dim=1).clamp(min=1)
        return x, lengths

    @staticmethod
    def _run_lstm(
        lstm: nn.LSTM, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed = rnn_utils.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, (h, _) = lstm(packed)
        out, _ = rnn_utils.pad_packed_sequence(
            out, batch_first=True, total_length=x.shape[1]
        )
        return out, h[-1]

    def _encode_notes(self, notes: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-position BERT states of each note, averaged over its chunks.

        Returns:
            ``[B, text_max_length, hidden]`` states and a ``[B,
            text_max_length]`` mask of positions holding a token.
        """
        encoder, tokenizer = self._text
        if encoder.device != self.device:
            encoder.to(self.device)
        size = (len(notes), self.text_max_length)
        hidden = torch.zeros(*size, encoder.config.hidden_size, device=self.device)
        valid = torch.zeros(size, dtype=torch.bool, device=self.device)
        present = [i for i, note in enumerate(notes) if note and note.strip()]
        if not present:
            return hidden, valid
        enc = tokenizer(
            [notes[i] for i in present],
            truncation=True,
            max_length=self.text_max_length,
            padding="max_length",
            return_overflowing_tokens=True,
            return_tensors="pt",
        )
        chunk_note = enc.pop("overflow_to_sample_mapping").to(self.device)
        attention = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            states = encoder(
                input_ids=enc["input_ids"].to(self.device), attention_mask=attention
            ).last_hidden_state
        weight = attention.unsqueeze(-1).float()
        rows = torch.tensor(present, device=self.device)[chunk_note]
        hidden.index_add_(0, rows, states * weight)
        counts = torch.zeros(*size, 1, device=self.device)
        counts.index_add_(0, rows, weight)
        valid = counts.squeeze(-1) > 0
        return hidden / counts.clamp(min=1), valid

    def _encode(self, kwargs: dict[str, Any]) -> dict[str, dict[str, torch.Tensor]]:
        """Encodes each modality into tokens, its feature and availability.

        Each entry has ``feature`` ``[B, E]``, ``tokens`` ``[B, L, D]``,
        ``valid`` ``[B, L]`` and ``available`` ``[B]``.
        """
        out = {}
        x, lengths = self._ehr_inputs(kwargs[self.ehr_key])
        batch = x.shape[0]
        steps, last = self._run_lstm(self.ehr_lstm, x, lengths)
        positions = torch.arange(x.shape[1], device=x.device)
        out["ehr"] = {
            "feature": last,
            "tokens": steps,
            "valid": positions.unsqueeze(0) < lengths.unsqueeze(1),
            "available": torch.ones(batch, dtype=torch.bool, device=x.device),
        }

        if "cxr" in self.modalities:
            img = torch.as_tensor(kwargs[self.cxr_key]).float().to(self.device)
            if self.cxr_mask_key in kwargs:
                mask = torch.as_tensor(kwargs[self.cxr_mask_key]).to(self.device)
                available = mask.reshape(batch) > 0.5
            else:
                available = img.flatten(1).ne(0).any(dim=1)
            tokens = self.cxr_encoder(img)
            out["cxr"] = {
                "feature": self.cxr_proj(tokens[:, 0]),
                "tokens": tokens,
                "valid": torch.ones(tokens.shape[:2], dtype=torch.bool, device=x.device),
                "available": available,
            }

        for m, key in self.note_keys.items():
            if m not in self.modalities:
                continue
            notes = list(kwargs[key])
            hidden, valid = self._encode_notes(notes)
            projected = self.note_fc[m](hidden)
            weight = valid.unsqueeze(-1).float()
            feature = (projected * weight).sum(1) / weight.sum(1).clamp(min=1)
            out[m] = {
                "feature": feature,
                "tokens": hidden,
                "valid": valid,
                "available": valid.any(dim=1),
            }
        return out

    # --------------------------------------------------------------- confidence
    def _confidence_logits(self, m: str, tokens: torch.Tensor) -> torch.Tensor:
        """Temperature-scaled ``[B, L, C]`` token logits of modality ``m``."""
        return self._scale(m, self.confidence[m](tokens))

    def _scale(self, m: str, logits: torch.Tensor) -> torch.Tensor:
        """Divides ``[B, L, C]`` logits by modality ``m``'s temperatures."""
        temp = self.temperature[m]
        positions = torch.arange(logits.shape[1], device=logits.device)
        temp = temp[positions.clamp(max=temp.shape[0] - 1)]
        return logits / temp.clamp(min=1e-9).unsqueeze(0)

    def _token_targets(
        self, enc: dict[str, torch.Tensor], logits: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and broadcast labels of the real tokens of present samples."""
        keep = enc["valid"] & enc["available"].unsqueeze(1)
        labels = y.float().reshape(y.shape[0], 1, -1).expand(-1, logits.shape[1], -1)
        return logits[keep], labels[keep]

    def calibrate(
        self,
        dataloader: Any,
        epochs: int = 100,
        lr: float = 1e-3,
    ) -> dict[str, list[float]]:
        """Fits the token temperatures on validation data (stage 3).

        Each modality is calibrated on its own, as the official scripts do:
        only its temperatures train, with its confidence predictor's binary
        cross-entropy, and after each epoch the expected calibration error
        (ECE, see ``_expected_calibration_error``) of its token probabilities
        is measured. The temperatures of the epoch with the lowest mean ECE,
        the untrained ones included, are kept. The defaults are the official
        scripts' epochs and learning rate.

        Args:
            dataloader: Validation batches.
            epochs: Calibration epochs per modality.
            lr: Adam learning rate of the temperatures.

        Returns:
            For each modality, the ECE before training, then after each epoch.

        Raises:
            RuntimeError: Before the confidence stage.

        Examples:
            >>> eces = model.calibrate(val_loader, epochs=5)  # doctest: +SKIP
        """
        if self.stage == "unimodal":
            raise RuntimeError("Train the confidence stage before calibrate.")
        trainable = {n: p.requires_grad for n, p in self.named_parameters()}
        self.requires_grad_(False)
        was_training = self.training
        self.eval()
        # Encoders and confidence predictors are frozen, so the unscaled token
        # logits are computed once and kept on the CPU.
        batches = []
        with torch.no_grad():
            for batch in dataloader:
                encoded = self._encode(batch)
                batches.append((
                    {
                        m: {
                            "logits": self.confidence[m](enc["tokens"]).cpu(),
                            "valid": enc["valid"].cpu(),
                            "available": enc["available"].cpu(),
                        }
                        for m, enc in encoded.items()
                    },
                    batch[self.label_key].cpu(),
                ))

        histories = {}
        for m in self.modalities:
            temperature = self.temperature[m]
            temperature.requires_grad_(True)
            optimizer = torch.optim.Adam([temperature], lr=lr)
            best = self._calibration_epoch(m, batches)
            history = [best]
            best_state = temperature.detach().clone()
            for _ in range(epochs):
                self._calibration_epoch(m, batches, optimizer)
                ece = self._calibration_epoch(m, batches)
                history.append(ece)
                if ece < best:
                    best, best_state = ece, temperature.detach().clone()
            with torch.no_grad():
                temperature.copy_(best_state)
            temperature.requires_grad_(False)
            histories[m] = history

        for name, param in self.named_parameters():
            param.requires_grad_(trainable[name])
        self.train(was_training)
        return histories

    def _calibration_epoch(
        self,
        m: str,
        batches: list[tuple[dict[str, dict[str, torch.Tensor]], torch.Tensor]],
        optimizer: torch.optim.Optimizer | None = None,
    ) -> float:
        """One pass over cached logits; trains with ``optimizer``, returns ECE."""
        probs, labels = [], []
        for cached, y in batches:
            enc = {k: v.to(self.device) for k, v in cached[m].items()}
            with torch.set_grad_enabled(optimizer is not None):
                logits = self._scale(m, enc["logits"])
                sel, target = self._token_targets(enc, logits, y.to(self.device))
            if not sel.numel():
                continue
            if optimizer is not None:
                optimizer.zero_grad()
                self.label_processor.loss(sel, target).backward()
                optimizer.step()
            probs.append(torch.sigmoid(sel).detach())
            labels.append(target)
        if not probs:
            return 0.0
        return float(_expected_calibration_error(torch.cat(probs), torch.cat(labels)))

    # ------------------------------------------------------------------ forward
    def _joint(
        self, encoded: dict[str, dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """High- and low-confidence logits of the joint module."""
        high, low = [], []
        for m, enc in encoded.items():
            logits = self._confidence_logits(m, enc["tokens"])
            prob = torch.sigmoid(logits)
            confidence = torch.maximum(prob, 1 - prob)  # [B, L, C]
            valid = enc["valid"].unsqueeze(-1)
            is_high = (confidence >= self.confidence_threshold) & valid
            is_low = (confidence < self.confidence_threshold) & valid
            tokens = enc["tokens"]
            for group, proj, sink in (
                (is_high, self.high_proj, high),
                (is_low, self.low_proj, low),
            ):
                feats = tokens if m == "ehr" else proj[m](tokens)
                weight = group.float()  # [B, L, C]
                pooled = torch.einsum("blc,ble->bce", weight, feats)
                pooled = pooled / weight.sum(1).clamp(min=1).unsqueeze(-1)
                pooled = pooled * enc["available"].float().view(-1, 1, 1)
                sink.append(pooled)
        batch = high[0].shape[0]
        high_logit = self.high_classifier(torch.stack(high, 1).reshape(batch, -1))
        low_logit = self.low_classifier(torch.stack(low, 1).reshape(batch, -1))
        return high_logit, low_logit

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Forward pass of the current stage.

        Returns:
            ``logit`` and ``y_prob`` (the late prediction in the fusion stage,
            else the mean of the present modalities' unimodal logits), with
            ``loss`` and ``y_true`` when the label is given. The fusion stage
            also returns ``high_logit``, ``low_logit`` and ``missing_logit``.
        """
        encoded = self._encode(kwargs)
        available = torch.stack([encoded[m]["available"] for m in self.modalities], 1)
        unimodal = torch.stack(
            [self.unimodal_heads[m](encoded[m]["feature"]) for m in self.modalities], 1
        )  # [B, M, C]
        avail_f = available.float().unsqueeze(-1)
        y = kwargs.get(self.label_key)
        if y is not None:
            y = y.to(self.device)
        results: dict[str, torch.Tensor] = {}

        if self.stage == "fusion":
            high_logit, low_logit = self._joint(encoded)
            missing_logit = self.missingness_classifier(available.float())
            preds = torch.cat(
                [unimodal, torch.stack([missing_logit, low_logit, high_logit], 1)], 1
            )
            present = torch.cat([avail_f, torch.ones_like(preds[:, -3:, :1])], 1)
            weights = F.softmax(self.late_weights, dim=0).unsqueeze(0) * present
            weights = weights / (weights.sum(1, keepdim=True) + 1e-8)
            logit = (preds * present * weights).sum(1)
            results.update(
                high_logit=high_logit, low_logit=low_logit, missing_logit=missing_logit
            )
            if y is not None:
                beta = F.softmax(self.loss_weights, dim=0)
                loss_fn = self.label_processor.loss
                results["loss"] = (
                    beta[0] * loss_fn(high_logit, y)
                    + beta[1] * loss_fn(low_logit, y)
                    + beta[2] * loss_fn(logit, y)
                )
        else:
            logit = (unimodal * avail_f).sum(1) / avail_f.sum(1)
            if y is not None:
                losses = []
                for i, m in enumerate(self.modalities):
                    enc = encoded[m]
                    if not enc["available"].any():
                        continue
                    if self.stage == "unimodal":
                        rows = enc["available"]
                        losses.append(self.label_processor.loss(unimodal[rows, i], y[rows]))
                    else:
                        logits = self._confidence_logits(m, enc["tokens"])
                        sel, target = self._token_targets(enc, logits, y)
                        if sel.numel():
                            losses.append(self.label_processor.loss(sel, target))
                results["loss"] = torch.stack(losses).mean()

        results["logit"] = logit
        results["y_prob"] = self.label_processor.activation(logit)
        if y is not None:
            results["y_true"] = y
        return results
