"""Disentangled discrete clue alignment and staged rare-disease replacement for UDC.

Implements the paper's Stage-2 and Stage-3 representation alignment modules
for :class:`~pyhealth.models.UDC` (Zhao et al., WWW 2025):

- :func:`extract_sapbert_embeddings`: Biomedical SapBERT text view over medical
  code descriptions.
- :class:`SharedEMACodebook`: Multi-codebook residual EMA vector quantization
  shared across patient collaborative filtering (PCF) EHR embeddings and
  SapBERT text embeddings.
- :class:`ConditionAwareCalibration`: Condition-aware multi-head attention
  calibrating disease embeddings with co-occurring procedures/drugs and
  dual-view reconstruction decoders.
- :class:`TaskAwareContrastiveLoss`: Barlow-Twins-style inner/outer
  cross-correlation alignment between quantized PCF/PLM clues and task-aware
  reference representations.
- :class:`UDCDisentangledAligner`: End-to-end Stage-2 DRL module and Stage-3
  rare-disease embedding replacement helper compatible with
  :class:`~pyhealth.models.UDC` and other PyHealth 2.0 EHR models.

Paper:
    Chuang Zhao, Hui Tang, Jiheng Zhang, Xiaomeng Li. "Unveiling Discrete
    Clues: Superior Healthcare Predictions for Rare Diseases." The Web
    Conference (WWW 2025). https://arxiv.org/abs/2501.16373
    Official reference code: https://github.com/Data-Designer/UDCHealth
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "ConditionAwareCalibration",
    "SharedEMACodebook",
    "TaskAwareContrastiveLoss",
    "UDCDisentangledAligner",
    "extract_sapbert_embeddings",
]


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    """Returns a flattened view of the off-diagonal entries of a square matrix."""
    n = matrix.shape[0]
    return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def extract_sapbert_embeddings(
    code_names: Sequence[str],
    model_name: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    batch_size: int = 64,
    max_length: int = 64,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Encodes medical code descriptions with a SapBERT biomedical encoder.

    Lazily imports ``transformers`` so offline workflows can pass precomputed
    text embedding tensors directly into :class:`UDCDisentangledAligner`.

    Args:
        code_names: Ordered text descriptions corresponding to vocabulary IDs.
        model_name: Hugging Face checkpoint identifier for SapBERT.
        batch_size: Number of descriptions encoded per forward pass.
        max_length: Maximum tokenizer length.
        device: Torch device for inference (defaults to CPU).

    Returns:
        Float tensor of shape ``[len(code_names), hidden_size]`` containing
        CLS-pooled SapBERT embeddings.

    Examples:
        >>> callable(extract_sapbert_embeddings)
        True
        >>> extract_sapbert_embeddings.__defaults__[0]
        'cambridgeltl/SapBERT-from-PubMedBERT-fulltext'
    """
    from transformers import AutoModel, AutoTokenizer

    target_device = torch.device(device or "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(target_device)
    encoder.eval()

    chunks: list[torch.Tensor] = []
    texts = [str(name) if name else "blank" for name in code_names]
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(target_device)
            outputs = encoder(**encoded)
            chunks.append(outputs.last_hidden_state[:, 0, :].cpu())
    return torch.cat(chunks, dim=0)


class SharedEMACodebook(nn.Module):
    """Shared multi-codebook residual EMA vector quantizer for PCF and PLM views.

    Maintains ``n_codebook`` residual codebooks of size ``n_embeddings`` and
    updates codebook entries via exponential moving averages during training
    across both collaborative (EHR) and language-model (SapBERT) views.

    Args:
        n_embeddings: Number of discrete clue prototypes per codebook.
        n_codebook: Number of residual quantization stages.
        embedding_dim: Width of each discrete clue vector.
        commitment_cost: Weight on the VQ commitment loss.
        decay: EMA decay factor for cluster counts and sums.
        epsilon: Laplace smoothing constant for EMA normalization.

    Examples:
        >>> import torch
        >>> cb = SharedEMACodebook(n_embeddings=16, n_codebook=2, embedding_dim=8)
        >>> pcf = torch.randn(4, 8)
        >>> plm = torch.randn(4, 8)
        >>> out = cb(pcf, plm)
        >>> tuple(out["pcf_quantized"].shape)
        (4, 8)
    """

    def __init__(
        self,
        n_embeddings: int = 64,
        n_codebook: int = 3,
        embedding_dim: int = 128,
        commitment_cost: float = 0.25,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_embeddings = n_embeddings
        self.n_codebook = n_codebook
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        init_bound = 1.0 / max(n_embeddings, 16)
        codebooks = torch.empty(n_codebook, n_embeddings, embedding_dim).uniform_(
            -init_bound, init_bound
        )
        self.register_buffer("codebooks", codebooks)
        self.register_buffer("ema_count", torch.zeros(n_codebook, n_embeddings))
        self.register_buffer("ema_weight", torch.zeros_like(codebooks))

    def quantize(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Residual quantization with straight-through gradient estimator."""
        res = x.detach()
        embs: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []
        indices_list: list[torch.Tensor] = []
        perplexities: list[torch.Tensor] = []

        for stage in range(self.n_codebook):
            residuals.append(res)
            cb = self.codebooks[stage]
            dist = (
                torch.sum(res**2, dim=1, keepdim=True)
                + torch.sum(cb**2, dim=1)
                - 2.0 * torch.matmul(res, cb.t())
            )
            idx = torch.argmin(dist, dim=-1)
            emb = F.embedding(idx, cb)
            res = res - emb
            embs.append(emb)
            indices_list.append(idx)

            one_hot = F.one_hot(idx, num_classes=self.n_embeddings).float()
            avg_probs = one_hot.mean(dim=0)
            perplexities.append(
                torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
            )

        quantized_sum = torch.stack(embs, dim=-1).sum(dim=-1)
        quantized = x + (quantized_sum - x).detach()
        return (
            quantized,
            torch.stack(residuals, dim=-1),
            torch.stack(indices_list, dim=-1),
            torch.stack(perplexities).mean(),
        )

    @torch.no_grad()
    def _ema_update(
        self,
        pcf_residuals: torch.Tensor,
        pcf_indices: torch.Tensor,
        plm_residuals: torch.Tensor,
        plm_indices: torch.Tensor,
    ) -> None:
        """Updates shared EMA codebooks jointly from PCF and PLM residuals."""
        for stage in range(self.n_codebook):
            p_oh = F.one_hot(pcf_indices[:, stage], self.n_embeddings).float()
            t_oh = F.one_hot(plm_indices[:, stage], self.n_embeddings).float()

            counts = 0.5 * (p_oh.sum(dim=0) + t_oh.sum(dim=0))
            dw = 0.5 * (
                p_oh.t() @ pcf_residuals[:, :, stage]
                + t_oh.t() @ plm_residuals[:, :, stage]
            )

            self.ema_count[stage].mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
            self.ema_weight[stage].mul_(self.decay).add_(dw, alpha=1.0 - self.decay)

            active = self.ema_count[stage] > self.epsilon
            if active.any():
                self.codebooks[stage, active] = (
                    self.ema_weight[stage, active]
                    / self.ema_count[stage, active].unsqueeze(1)
                )

    def forward(
        self, pcf_feat: torch.Tensor, plm_feat: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Quantizes PCF and PLM views through the shared EMA codebook."""
        pcf_q, pcf_res, pcf_idx, pcf_perp = self.quantize(pcf_feat)
        plm_q, plm_res, plm_idx, plm_perp = self.quantize(plm_feat)

        if self.training:
            self._ema_update(pcf_res, pcf_idx, plm_res, plm_idx)

        pcf_commit = self.commitment_cost * F.mse_loss(pcf_feat, pcf_q.detach())
        plm_commit = self.commitment_cost * F.mse_loss(plm_feat, plm_q.detach())
        cmcm_loss = 0.5 * (
            F.mse_loss(pcf_feat, plm_q.detach()) + F.mse_loss(plm_feat, pcf_q.detach())
        )
        return {
            "pcf_quantized": pcf_q,
            "plm_quantized": plm_q,
            "pcf_indices": pcf_idx,
            "plm_indices": plm_idx,
            "pcf_commit_loss": pcf_commit,
            "plm_commit_loss": plm_commit,
            "cmcm_loss": cmcm_loss,
            "pcf_perplexity": pcf_perp,
            "plm_perplexity": plm_perp,
        }


class ConditionAwareCalibration(nn.Module):
    """Condition-aware attention calibration and dual-view reconstruction decoders.

    Aggregates co-occurring clinical context embeddings (procedures and
    medications) via multi-head self-attention with safe handling of fully
    masked rows, then calibrates quantized disease representations to
    reconstruct both PCF and PLM input views.

    Args:
        pcf_dim: Dimension of raw EHR disease embeddings.
        plm_dim: Dimension of raw SapBERT text embeddings.
        hidden_dim: Shared discrete clue dimension.
        num_heads: Attention head count (must divide ``hidden_dim``).
        dropout: Dropout rate.

    Examples:
        >>> import torch
        >>> cal = ConditionAwareCalibration(pcf_dim=16, plm_dim=32, hidden_dim=16, num_heads=2)
        >>> pcf_c = torch.randn(4, 3, 16)
        >>> plm_c = torch.randn(4, 3, 32)
        >>> mask = torch.tensor([[True, True, False], [False, False, False], [True, False, False], [True, True, True]])
        >>> p_ctx, t_ctx = cal.calibrate_context(pcf_c, plm_c, mask)
        >>> tuple(p_ctx.shape)
        (4, 16)
    """

    def __init__(
        self,
        pcf_dim: int,
        plm_dim: int,
        hidden_dim: int,
        num_heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pcf_ctx_proj = nn.Linear(pcf_dim, hidden_dim)
        self.plm_ctx_proj = nn.Linear(plm_dim, hidden_dim)
        self.pcf_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.plm_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.pcf_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pcf_dim),
        )
        self.plm_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, plm_dim),
        )

    def calibrate_context(
        self,
        pcf_cond: torch.Tensor,
        plm_cond: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pools co-occurring clinical context sequences into calibrated vectors."""
        p_h = self.pcf_ctx_proj(pcf_cond)
        t_h = self.plm_ctx_proj(plm_cond)

        if valid_mask is not None:
            safe_mask = valid_mask.bool().clone()
            empty_rows = ~safe_mask.any(dim=1)
            if empty_rows.any():
                safe_mask[empty_rows] = True
            key_padding_mask = ~safe_mask
            weights = valid_mask.bool().float().unsqueeze(-1)
        else:
            key_padding_mask = None
            weights = torch.ones(p_h.size(0), p_h.size(1), 1, device=p_h.device)

        p_attn, _ = self.pcf_attn(p_h, p_h, p_h, key_padding_mask=key_padding_mask)
        t_attn, _ = self.plm_attn(t_h, t_h, t_h, key_padding_mask=key_padding_mask)

        denom = weights.sum(dim=1).clamp_min(1.0)
        return (p_attn * weights).sum(dim=1) / denom, (t_attn * weights).sum(
            dim=1
        ) / denom

    def forward(
        self,
        pcf_raw: torch.Tensor,
        plm_raw: torch.Tensor,
        pcf_enc: torch.Tensor,
        plm_enc: torch.Tensor,
        pcf_vq: torch.Tensor,
        plm_vq: torch.Tensor,
        pcf_cond: torch.Tensor | None = None,
        plm_cond: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Computes condition-calibrated dual-view reconstructions and MSE losses."""
        if pcf_cond is not None and plm_cond is not None:
            pcf_ctx, plm_ctx = self.calibrate_context(pcf_cond, plm_cond, cond_mask)
        else:
            pcf_ctx = torch.zeros_like(pcf_enc)
            plm_ctx = torch.zeros_like(plm_enc)

        pcf_recon = self.pcf_decoder(torch.cat([pcf_enc, pcf_vq, pcf_ctx], dim=-1))
        plm_recon = self.plm_decoder(torch.cat([plm_enc, plm_vq, plm_ctx], dim=-1))
        return {
            "pcf_recon": pcf_recon,
            "plm_recon": plm_recon,
            "pcf_recon_loss": F.mse_loss(pcf_recon, pcf_raw),
            "plm_recon_loss": F.mse_loss(plm_recon, plm_raw),
        }


class TaskAwareContrastiveLoss(nn.Module):
    """Barlow-Twins-style task-aware inner/outer cross-correlation loss.

    Aligns quantized PCF and PLM disease clues with task-aware reference
    representations within each view (``inner_weight``) and across views
    (``outer_weight``).

    Args:
        embedding_dim: Dimension of quantized discrete clue embeddings.
        inner_weight: Weight on same-view correlation alignment.
        outer_weight: Weight on cross-view correlation alignment.
        off_diag_weight: Redundancy penalty weight on off-diagonal entries.

    Examples:
        >>> import torch
        >>> loss_fn = TaskAwareContrastiveLoss(embedding_dim=8)
        >>> a = torch.randn(4, 8)
        >>> b = torch.randn(4, 8)
        >>> val = loss_fn(a, b, a + 0.1, b + 0.1)
        >>> val.ndim
        0
    """

    def __init__(
        self,
        embedding_dim: int,
        inner_weight: float = 0.1,
        outer_weight: float = 0.01,
        off_diag_weight: float = 0.005,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.inner_weight = inner_weight
        self.outer_weight = outer_weight
        self.off_diag_weight = off_diag_weight
        self.bn = nn.BatchNorm1d(embedding_dim, affine=False)

    def _corr_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        if z1.shape[0] > 1:
            c = (self.bn(z1).t() @ self.bn(z2)) / z1.shape[0]
        else:
            c = F.normalize(z1, dim=-1).t() @ F.normalize(z2, dim=-1)
        on_diag = torch.diagonal(c).add(-1.0).pow(2).sum()
        off_diag = _off_diagonal(c).pow(2).sum()
        return on_diag + self.off_diag_weight * off_diag

    def forward(
        self,
        pcf_vq: torch.Tensor,
        plm_vq: torch.Tensor,
        pcf_ref_pos: torch.Tensor | None = None,
        plm_ref_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes inner + outer task-aware contrastive loss.

        When ``pcf_ref_pos`` or ``plm_ref_pos`` is omitted, each view falls back
        to its own detached quantized output, providing feature decorrelation
        and cross-view alignment without external task-label references. Pass
        task-conditioned reference representations to add explicit task signal.
        """
        p_ref = pcf_vq.detach() if pcf_ref_pos is None else pcf_ref_pos
        t_ref = plm_vq.detach() if plm_ref_pos is None else plm_ref_pos

        inner = self._corr_loss(pcf_vq, p_ref) + self._corr_loss(plm_vq, t_ref)
        outer = self._corr_loss(pcf_vq, t_ref) + self._corr_loss(plm_vq, p_ref)
        return self.inner_weight * inner + self.outer_weight * outer


class UDCDisentangledAligner(nn.Module):
    """Stage-2 DRL aligner and Stage-3 rare-disease embedding replacer for UDC.

    Composes :class:`SharedEMACodebook`, :class:`ConditionAwareCalibration`,
    and :class:`TaskAwareContrastiveLoss` over per-disease PCF (EHR) and PLM
    (SapBERT) embeddings, and injects calibrated discrete-clue embeddings into
    any PyHealth 2.0 model's code embedding table (including
    :class:`~pyhealth.models.UDC`) prior to Stage-3 fine-tuning.

    Args:
        pcf_dim: Width of EHR per-code embeddings (paper default: 128).
        plm_dim: Width of SapBERT text embeddings (default: 768).
        hidden_dim: Shared discrete clue width (paper default: 128).
        n_codebook: Number of residual EMA codebook stages (default: 3).
        n_embeddings: Prototypes per EMA codebook (default: 64).
        num_heads: Attention head count for condition-aware calibration.
        dropout: Dropout rate.
        commitment_cost: VQ commitment weight.
        ema_decay: EMA codebook decay factor.
        inner_weight: Inner task-aware contrastive weight.
        outer_weight: Outer task-aware contrastive weight.

    Examples:
        >>> import torch
        >>> aligner = UDCDisentangledAligner(pcf_dim=16, plm_dim=32, hidden_dim=16, n_codebook=2, n_embeddings=8)
        >>> out = aligner(torch.randn(6, 16), torch.randn(6, 32))
        >>> out["loss"].ndim
        0
    """

    def __init__(
        self,
        pcf_dim: int = 128,
        plm_dim: int = 768,
        hidden_dim: int = 128,
        n_codebook: int = 3,
        n_embeddings: int = 64,
        num_heads: int = 2,
        dropout: float = 0.1,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.99,
        inner_weight: float = 0.1,
        outer_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.pcf_dim = pcf_dim
        self.plm_dim = plm_dim
        self.hidden_dim = hidden_dim

        self.pcf_encoder = nn.Sequential(
            nn.Linear(pcf_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.plm_encoder = nn.Sequential(
            nn.Linear(plm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.codebook = SharedEMACodebook(
            n_embeddings=n_embeddings,
            n_codebook=n_codebook,
            embedding_dim=hidden_dim,
            commitment_cost=commitment_cost,
            decay=ema_decay,
        )
        cal_heads = max(1, num_heads)
        while hidden_dim % cal_heads != 0 and cal_heads > 1:
            cal_heads -= 1
        self.calibration = ConditionAwareCalibration(
            pcf_dim=pcf_dim,
            plm_dim=plm_dim,
            hidden_dim=hidden_dim,
            num_heads=cal_heads,
            dropout=dropout,
        )
        self.contrastive = TaskAwareContrastiveLoss(
            embedding_dim=hidden_dim,
            inner_weight=inner_weight,
            outer_weight=outer_weight,
        )
        self.vq_to_pcf = nn.Linear(hidden_dim, pcf_dim)

    def forward(
        self,
        pcf_emb: torch.Tensor,
        plm_emb: torch.Tensor,
        pcf_cond: torch.Tensor | None = None,
        plm_cond: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
        pcf_ref_pos: torch.Tensor | None = None,
        plm_ref_pos: torch.Tensor | None = None,
        recon_weight: float = 1.0,
        cmcm_weight: float = 1.0,
        contrastive_weight: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Computes Stage-2 disentangled discrete representation learning loss."""
        pcf_enc = self.pcf_encoder(pcf_emb)
        plm_enc = self.plm_encoder(plm_emb)
        vq = self.codebook(pcf_enc, plm_enc)
        cal = self.calibration(
            pcf_raw=pcf_emb,
            plm_raw=plm_emb,
            pcf_enc=pcf_enc,
            plm_enc=plm_enc,
            pcf_vq=vq["pcf_quantized"],
            plm_vq=vq["plm_quantized"],
            pcf_cond=pcf_cond,
            plm_cond=plm_cond,
            cond_mask=cond_mask,
        )
        nce_loss = self.contrastive(
            vq["pcf_quantized"],
            vq["plm_quantized"],
            pcf_ref_pos=pcf_ref_pos,
            plm_ref_pos=plm_ref_pos,
        )
        vq_to_pcf_loss = 0.5 * (
            F.mse_loss(self.vq_to_pcf(vq["pcf_quantized"]), pcf_emb)
            + F.mse_loss(self.vq_to_pcf(vq["plm_quantized"]), pcf_emb)
        )
        total_loss = (
            vq["pcf_commit_loss"]
            + vq["plm_commit_loss"]
            + cmcm_weight * vq["cmcm_loss"]
            + recon_weight * (cal["pcf_recon_loss"] + cal["plm_recon_loss"] + vq_to_pcf_loss)
            + contrastive_weight * nce_loss
        )
        return {
            "loss": total_loss,
            "pcf_commit_loss": vq["pcf_commit_loss"],
            "plm_commit_loss": vq["plm_commit_loss"],
            "cmcm_loss": vq["cmcm_loss"],
            "pcf_recon_loss": cal["pcf_recon_loss"],
            "plm_recon_loss": cal["plm_recon_loss"],
            "vq_to_pcf_loss": vq_to_pcf_loss,
            "contrastive_loss": nce_loss,
            "pcf_quantized": vq["pcf_quantized"],
            "plm_quantized": vq["plm_quantized"],
            "pcf_perplexity": vq["pcf_perplexity"],
            "plm_perplexity": vq["plm_perplexity"],
        }

    @staticmethod
    def _find_embedding_layer(model: nn.Module, feature_key: str) -> nn.Embedding:
        emb_model = getattr(model, "embedding_model", None)
        if emb_model is not None and feature_key in emb_model.embedding_layers:
            layer = emb_model.embedding_layers[feature_key]
            if isinstance(layer, nn.Embedding):
                return layer
            for submodule in layer.modules():
                if isinstance(submodule, nn.Embedding):
                    return submodule
        raise ValueError(
            f"Model does not expose an nn.Embedding layer for feature '{feature_key}'."
        )

    @torch.no_grad()
    def replace_rare_embeddings(
        self,
        model: nn.Module,
        feature_key: str,
        rare_indices: Sequence[int] | torch.Tensor,
        plm_embeddings: torch.Tensor,
        blend_alpha: float = 1.0,
    ) -> int:
        """Stage-3 replacement of rare-disease EHR embeddings in ``model``.

        Maps SapBERT text embeddings for ``rare_indices`` through the trained
        PLM encoder, shared EMA codebook, and PCF projection, then replaces
        (or blends into) the corresponding rows of ``model``'s embedding table.

        Args:
            model: PyHealth 2.0 model exposing ``embedding_model`` (e.g. ``UDC``).
            feature_key: Name of the sequence feature table (e.g. ``"conditions"``).
            rare_indices: Vocabulary indices of rare codes (bottom ``eta = 20%``).
            plm_embeddings: SapBERT text embeddings ``[len(rare_indices), plm_dim]``.
            blend_alpha: Replacement interpolation weight in ``[0, 1]``.

        Returns:
            Number of rare-disease embedding rows updated.
        """
        emb_layer = self._find_embedding_layer(model, feature_key)
        idx_tensor = torch.as_tensor(
            rare_indices, dtype=torch.long, device=emb_layer.weight.device
        )
        if idx_tensor.numel() == 0:
            return 0
        plm_in = plm_embeddings.to(
            device=emb_layer.weight.device, dtype=emb_layer.weight.dtype
        )
        was_training = self.codebook.training
        self.codebook.eval()
        plm_enc = self.plm_encoder(plm_in)
        plm_vq, _, _, _ = self.codebook.quantize(plm_enc)
        calibrated = self.vq_to_pcf(plm_vq)
        if was_training:
            self.codebook.train()

        alpha = float(blend_alpha)
        orig = emb_layer.weight.data[idx_tensor]
        emb_layer.weight.data[idx_tensor] = alpha * calibrated + (1.0 - alpha) * orig
        return int(idx_tensor.numel())
