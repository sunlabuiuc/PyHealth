"""Irregular Multimodal Electronic Health Records model (MultimodalMIMIC).

Paper:
    Zhang, X., Li, S., Chen, Z., Yan, X., & Petzold, L. (2023).
    Improving Medical Predictions by Irregular Multimodal Electronic Health
    Records Modeling. ICML 2023. https://arxiv.org/abs/2210.12156

Official code: https://github.com/XZhang97666/MultimodalMIMIC

This module implements the irregular multimodal EHR architecture from
Zhang et al. (ICML 2023) for PyHealth 2.0:

* Continuous-time embeddings and Multi-Time Attention (mTAN) that align
  irregularly sampled clinical time series (vitals/labs) and irregularly
  timed clinical notes onto a shared uniform reference time grid.
* Gated fusion (``GateMLP``) combining irregular time-series representations
  with forward-fill imputed regular time series at the batch, sequence, or
  feature level.
* Interleaved self- and cross-modal attention (``self_cross``) as well as
  the paper's ablation fusion modes (``mult``, ``mag_gate``, ``outer``,
  ``concat``) and time-series-only mode (``ts``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel


def forward_fill_impute(
    x_ts: torch.Tensor,
    ts_tt: torch.Tensor,
    ts_mask: torch.Tensor,
    tt_max: int = 48,
    normalized_time: bool = True,
) -> torch.Tensor:
    """Impute irregular time series onto a regular grid via forward fill.

    Follows the official MultimodalMIMIC ``F_impute`` for chronological input:
    observations are placed into integer time bins ``0 .. tt_max - 1``,
    missing slots carry forward the previous bin's value, and the binary
    observation mask is concatenated along the feature dimension. Within each
    bin the latest observed value per feature wins; equal timestamps retain
    their input order.

    Args:
        x_ts: Irregular time-series values of shape ``[batch, seq_len, n_features]``.
        ts_tt: Observation timestamps of shape ``[batch, seq_len]``. If
            ``normalized_time`` is True, values are expected in ``[0, 1]`` and
            scaled by ``tt_max`` (``1.0`` falls in the last bin); otherwise
            they are treated as raw bin units in ``[0, tt_max)``.
        ts_mask: Binary observation mask of shape ``[batch, seq_len, n_features]``
            where ``1`` indicates an observed value and ``0`` indicates missing.
        tt_max: Number of uniform output time bins. Default is 48.
        normalized_time: Whether ``ts_tt`` is normalized to ``[0, 1]``.
            Default is True.

    Returns:
        Regular time-series tensor of shape ``[batch, tt_max, 2 * n_features]``
        concatenating forward-filled values and per-bin observation masks.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import forward_fill_impute
        >>> x_ts = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
        >>> ts_mask = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        >>> ts_tt = torch.tensor([[0.0, 0.5]])
        >>> reg = forward_fill_impute(x_ts, ts_tt, ts_mask, tt_max=4)
        >>> reg.shape
        torch.Size([1, 4, 4])
    """
    batch_size, seq_len, n_features = x_ts.shape
    device = x_ts.device
    dtype = x_ts.dtype

    values = torch.zeros(
        (batch_size, tt_max, n_features), device=device, dtype=dtype
    )
    masks = torch.zeros(
        (batch_size, tt_max, n_features), device=device, dtype=dtype
    )

    order = torch.argsort(ts_tt, dim=1, stable=True)
    ts_tt = ts_tt.gather(1, order)
    feature_order = order.unsqueeze(-1).expand(-1, -1, n_features)
    x_ts = x_ts.gather(1, feature_order)
    ts_mask = ts_mask.gather(1, feature_order)

    scaled_tt = ts_tt * tt_max if normalized_time else ts_tt
    bin_idx = scaled_tt.long()
    if normalized_time:
        # The normalized range [0, 1] is closed: t == 1.0 is the last bin.
        bin_idx = bin_idx.masked_fill(scaled_tt == tt_max, tt_max - 1)
    valid_bin = (bin_idx >= 0) & (bin_idx < tt_max)

    # Place observed values into their corresponding regular time bins.
    # Later observations in the same bin overwrite earlier ones.
    for step in range(seq_len):
        b_idx = bin_idx[:, step]
        step_valid = valid_bin[:, step]
        if not step_valid.any():
            continue
        batch_ids = torch.nonzero(step_valid, as_tuple=False).squeeze(-1)
        bins = b_idx[batch_ids]
        obs_mask = ts_mask[batch_ids, step] > 0.5
        obs_vals = x_ts[batch_ids, step]
        cur_vals = values[batch_ids, bins]
        cur_masks = masks[batch_ids, bins]
        values[batch_ids, bins] = torch.where(obs_mask, obs_vals, cur_vals)
        masks[batch_ids, bins] = torch.where(
            obs_mask, torch.ones_like(cur_masks), cur_masks
        )

    # Forward-fill unobserved bins from the previous time step.
    for t in range(1, tt_max):
        observed_t = masks[:, t] > 0.5
        values[:, t] = torch.where(observed_t, values[:, t], values[:, t - 1])

    return torch.cat([values, masks], dim=-1)


class TimeEmbedding(nn.Module):
    """Continuous-time embedding combining linear and sinusoidal projections.

    Computes ``[w_0 * t + b_0, sin(W * t + b)]`` as in mTAN / MultimodalMIMIC
    (Section 3.1).

    Args:
        embed_time: Output embedding dimension (must be >= 2). Default is 64.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import TimeEmbedding
        >>> te = TimeEmbedding(embed_time=16)
        >>> te(torch.linspace(0.0, 1.0, 5).unsqueeze(0)).shape
        torch.Size([1, 5, 16])
    """

    def __init__(self, embed_time: int = 64) -> None:
        super().__init__()
        if embed_time < 2:
            raise ValueError(f"embed_time must be >= 2, got {embed_time}.")
        self.embed_time = embed_time
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, embed_time - 1)

    def forward(self, tt: torch.Tensor) -> torch.Tensor:
        """Encode continuous timestamps.

        Args:
            tt: Timestamp tensor of shape ``[batch, seq_len]``.

        Returns:
            Time embedding tensor of shape ``[batch, seq_len, embed_time]``.
        """
        tt = tt.unsqueeze(-1).float()
        linear_part = self.linear(tt)
        periodic_part = torch.sin(self.periodic(tt))
        return torch.cat([linear_part, periodic_part], dim=-1)


class MultiTimeAttention(nn.Module):
    """Multi-head continuous-time attention (mTAN) for irregular sequences.

    Maps irregularly sampled observations ``(key_times, values)`` onto a fixed
    set of reference query time points ``query_times``.

    Args:
        input_dim: Feature dimension of input values.
        hidden_dim: Output projected embedding dimension. Default is 128.
        embed_time: Continuous-time embedding dimension. Must be divisible by
            ``num_heads``. Default is 64.
        num_heads: Number of time-attention heads. Default is 8.
        dropout: Attention dropout probability. Default is 0.1.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import MultiTimeAttention
        >>> mta = MultiTimeAttention(input_dim=8, hidden_dim=16, embed_time=16, num_heads=4)
        >>> q = torch.randn(1, 12, 16)
        >>> k = torch.randn(2, 5, 16)
        >>> v = torch.randn(2, 5, 8)
        >>> m = torch.ones(2, 5, 8)
        >>> mta(q, k, v, m).shape
        torch.Size([2, 12, 16])
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        embed_time: int = 64,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_time % num_heads != 0:
            raise ValueError(
                f"embed_time ({embed_time}) must be divisible by "
                f"num_heads ({num_heads})."
            )
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embed_time = embed_time
        self.num_heads = num_heads
        self.head_dim = embed_time // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(embed_time, embed_time)
        self.k_proj = nn.Linear(embed_time, embed_time)
        self.out_proj = nn.Linear(input_dim * num_heads, hidden_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Interpolate irregular values onto query time points.

        Args:
            query: Query time embeddings of shape ``[1 or batch, tt_max, embed_time]``.
            key: Key time embeddings of shape ``[batch, seq_len, embed_time]``.
            value: Observation values of shape ``[batch, seq_len, input_dim]``.
            mask: Optional binary mask of shape ``[batch, seq_len]`` (shared
                across features, e.g., clinical notes) or
                ``[batch, seq_len, input_dim]`` (per-feature, e.g., irregular
                vitals/labs).

        Returns:
            Aligned representation of shape ``[batch, tt_max, hidden_dim]``.
        """
        batch, _, dim = value.shape
        tt_max = query.size(1)

        if query.size(0) == 1 and batch > 1:
            query = query.expand(batch, -1, -1)

        q = (
            self.q_proj(query)
            .view(batch, tt_max, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )  # [B, H, tt_max, d_k]
        k = (
            self.k_proj(key)
            .view(batch, -1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )  # [B, H, L, d_k]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # scores: [B, H, tt_max, L]

        if mask is not None and mask.dim() == 3:
            # Per-feature mask: [B, L, D] -> [B, 1, 1, L, D]
            scores_feat = scores.unsqueeze(-1).expand(-1, -1, -1, -1, dim)
            mask_exp = mask.unsqueeze(1).unsqueeze(2)
            valid_any = (mask_exp > 0).any(dim=-2, keepdim=True)
            scores_feat = scores_feat.masked_fill(mask_exp == 0, -1e4)
            p_attn = F.softmax(scores_feat, dim=-2)
            p_attn = torch.where(valid_any, p_attn, torch.zeros_like(p_attn))
            p_attn = F.dropout(p_attn, p=self.dropout, training=self.training)
            # value: [B, 1, 1, L, D]
            out = (p_attn * value.unsqueeze(1).unsqueeze(2)).sum(dim=-2)
        else:
            # Shared mask across features: [B, L] -> [B, 1, 1, L]
            if mask is not None:
                mask_exp = mask.unsqueeze(1).unsqueeze(2)
                valid_any = (mask_exp > 0).any(dim=-1, keepdim=True)
                scores = scores.masked_fill(mask_exp == 0, -1e4)
                p_attn = F.softmax(scores, dim=-1)
                p_attn = torch.where(
                    valid_any, p_attn, torch.zeros_like(p_attn)
                )
            else:
                p_attn = F.softmax(scores, dim=-1)
            p_attn = F.dropout(p_attn, p=self.dropout, training=self.training)
            # [B, H, tt_max, L] @ [B, 1, L, D] -> [B, H, tt_max, D]
            out = torch.matmul(p_attn, value.unsqueeze(1))

        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(batch, tt_max, self.num_heads * dim)
        )
        return self.out_proj(out)


class GateMLP(nn.Module):
    """Two-layer gating MLP for irregular/regular time-series mixup.

    Args:
        input_dim: Concatenated input feature dimension.
        hidden_size: Hidden layer width.
        output_dim: Output gate dimension (``1`` or ``embed_dim``).
        dropout: Dropout rate before the first linear layer. Default is 0.1.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import GateMLP
        >>> gate = GateMLP(input_dim=16, hidden_size=8, output_dim=1)
        >>> gate(torch.randn(2, 16)).shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        output_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
            nn.Sigmoid(),
        )
        for layer in self.gate:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute sigmoid gating weights in ``(0, 1)``."""
        return self.gate(hidden_states)


class MAGGate(nn.Module):
    """Multimodal Adaptation Gate for late fusion of text and time series.

    Args:
        inp1_size: Primary modality dimension (clinical notes).
        inp2_size: Secondary modality dimension (time series).
        dropout: Dropout rate. Default is 0.1.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import MAGGate
        >>> mag = MAGGate(inp1_size=16, inp2_size=16, dropout=0.1)
        >>> mag(torch.randn(2, 16), torch.randn(2, 16)).shape
        torch.Size([2, 16])
    """

    def __init__(
        self, inp1_size: int, inp2_size: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(inp1_size + inp2_size, 1)
        self.fc3 = nn.Linear(inp2_size, inp1_size)
        self.beta = nn.Parameter(torch.randn(1))
        self.norm = nn.LayerNorm(inp1_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inp1: torch.Tensor, inp2: torch.Tensor) -> torch.Tensor:
        """Shift ``inp1`` using a gated, per-sample norm-bounded update from ``inp2``."""
        w2 = torch.sigmoid(self.fc1(torch.cat([inp1, inp2], dim=-1)))
        adjust = self.fc3(w2 * inp2)
        one = torch.ones(1, device=adjust.device, dtype=adjust.dtype)
        inp1_norm = torch.linalg.vector_norm(inp1, dim=-1, keepdim=True)
        adjust_norm = torch.linalg.vector_norm(
            adjust, dim=-1, keepdim=True
        ).clamp(min=1e-8)
        alpha = torch.minimum((inp1_norm / adjust_norm) * self.beta, one)
        output = inp1 + alpha * adjust
        return self.dropout(self.norm(output))


class OuterFusion(nn.Module):
    """Tensor outer-product bilinear fusion between two modality vectors.

    Args:
        inp1_size: First modality dimension.
        inp2_size: Second modality dimension.
        n_neurons: Output dimension of the post-fusion MLP. Default is 128.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import OuterFusion
        >>> outer = OuterFusion(inp1_size=8, inp2_size=8, n_neurons=16)
        >>> outer(torch.randn(2, 8), torch.randn(2, 8)).shape
        torch.Size([2, 16])
    """

    def __init__(
        self, inp1_size: int, inp2_size: int, n_neurons: int = 128
    ) -> None:
        super().__init__()
        self.feedforward = nn.Sequential(
            nn.Linear((inp1_size + 1) * (inp2_size + 1), n_neurons),
            nn.ReLU(),
            nn.Linear(n_neurons, n_neurons),
            nn.ReLU(),
        )

    def forward(self, inp1: torch.Tensor, inp2: torch.Tensor) -> torch.Tensor:
        """Fuse ``inp1`` and ``inp2`` via augmented outer product."""
        ones = torch.ones((inp1.size(0), 1), device=inp1.device, dtype=inp1.dtype)
        a = torch.cat([inp1, ones], dim=-1)
        b = torch.cat([inp2, ones], dim=-1)
        fusion = torch.einsum("bi,bj->bij", a, b).flatten(1)
        return self.feedforward(fusion)


class UnimodalTransformerLayer(nn.Module):
    """Pre-norm Transformer encoder layer supporting self or cross attention.

    Args:
        embed_dim: Model embedding dimension.
        num_heads: Number of attention heads.
        dropout: Dropout rate for attention, FFN, and residual paths.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import UnimodalTransformerLayer
        >>> layer = UnimodalTransformerLayer(embed_dim=16, num_heads=4)
        >>> layer(torch.randn(6, 2, 16)).shape
        torch.Size([6, 2, 16])
    """

    def __init__(
        self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, 4 * embed_dim)
        self.fc2 = nn.Linear(4 * embed_dim, embed_dim)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply pre-norm attention and feed-forward network.

        Args:
            x: Query sequence of shape ``[seq_len, batch, embed_dim]``.
            x_k: Optional key sequence for cross-attention.
            x_v: Optional value sequence for cross-attention.
            key_padding_mask: Optional ``[batch, key_len]`` boolean mask,
                True at padded key positions.

        Returns:
            Encoded sequence of shape ``[seq_len, batch, embed_dim]``.
        """
        residual = x
        q = self.norm1(x)
        if x_k is None or x_v is None:
            k = v = q
        else:
            k = self.norm1(x_k)
            v = self.norm1(x_v)
        attn_out, _ = self.attn(
            q, k, v, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = residual + F.dropout(attn_out, p=self.dropout, training=self.training)

        residual = x
        h = self.norm2(x)
        h = F.dropout(F.relu(self.fc1(h)), p=self.dropout, training=self.training)
        h = F.dropout(self.fc2(h), p=self.dropout, training=self.training)
        return residual + h


class UnimodalTransformerEncoder(nn.Module):
    """Pre-norm Transformer encoder with learned positional embeddings.

    Args:
        embed_dim: Model embedding dimension.
        num_heads: Number of attention heads.
        num_layers: Number of stacked Transformer layers.
        q_seq_len: Maximum query sequence length for positional embeddings.
        kv_seq_len: Optional maximum key/value sequence length for
            cross-attention positional embeddings.
        dropout: Dropout rate. Default is 0.1.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import UnimodalTransformerEncoder
        >>> enc = UnimodalTransformerEncoder(embed_dim=16, num_heads=4, num_layers=2, q_seq_len=10)
        >>> enc(torch.randn(10, 2, 16)).shape
        torch.Size([10, 2, 16])
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        q_seq_len: int,
        kv_seq_len: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_scale = math.sqrt(embed_dim)
        self.dropout = dropout
        self.q_seq_len = q_seq_len
        self.kv_seq_len = kv_seq_len

        self.embed_positions_q = nn.Embedding(q_seq_len, embed_dim, padding_idx=0)
        nn.init.normal_(self.embed_positions_q.weight, std=0.02)
        if kv_seq_len is not None:
            self.embed_positions_kv = nn.Embedding(kv_seq_len, embed_dim)
            nn.init.normal_(self.embed_positions_kv.weight, std=0.02)
        else:
            self.embed_positions_kv = None

        self.layers = nn.ModuleList(
            [
                UnimodalTransformerLayer(embed_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x_in: torch.Tensor,
        x_in_k: torch.Tensor | None = None,
        x_in_v: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode ``x_in`` of shape ``[seq_len, batch, embed_dim]``.

        ``key_padding_mask`` (``[batch, key_len]``, True at padding) masks the
        keys: ``x_in_k`` when given, else ``x_in`` itself.
        """
        seq_len = x_in.size(0)
        pos_q = torch.arange(seq_len, device=x_in.device).clamp(
            max=self.q_seq_len - 1
        )
        x = self.embed_scale * x_in + self.embed_positions_q(pos_q).unsqueeze(1)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x_k = x_v = None
        if x_in_k is not None and x_in_v is not None:
            x_k = self.embed_scale * x_in_k
            x_v = self.embed_scale * x_in_v
            if self.embed_positions_kv is not None and self.kv_seq_len is not None:
                kv_len = x_in_k.size(0)
                pos_kv = torch.arange(kv_len, device=x_in_k.device).clamp(
                    max=self.kv_seq_len - 1
                )
                pos_emb = self.embed_positions_kv(pos_kv).unsqueeze(1)
                x_k = x_k + pos_emb
                x_v = x_v + pos_emb
            x_k = F.dropout(x_k, p=self.dropout, training=self.training)
            x_v = F.dropout(x_v, p=self.dropout, training=self.training)

        for layer in self.layers:
            x = layer(x, x_k, x_v, key_padding_mask)
        return self.layer_norm(x)


class CrossModalTransformerLayer(nn.Module):
    """Interleaved self-attention and bidirectional cross-modal attention layer.

    Implements one block of the paper's proposed ``self_cross`` fusion encoder
    (Section 3.3): modality-specific self-attention -> bidirectional cross-modal
    attention (time series <-> clinical notes) -> modality-specific FFN.

    Args:
        embed_dim: Model embedding dimension.
        num_heads: Number of attention heads.
        dropout: Dropout rate. Default is 0.1.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import CrossModalTransformerLayer
        >>> layer = CrossModalTransformerLayer(embed_dim=16, num_heads=4)
        >>> h_txt, h_ts = layer(torch.randn(6, 2, 16), torch.randn(6, 2, 16))
        >>> h_txt.shape, h_ts.shape
        (torch.Size([6, 2, 16]), torch.Size([6, 2, 16]))
    """

    def __init__(
        self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.pre_self_norm = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(2)]
        )
        self.self_attns = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=False,
                )
                for _ in range(2)
            ]
        )

        self.pre_cross_norm = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(2)]
        )
        self.cross_attn_ts_to_txt = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.cross_attn_txt_to_ts = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False,
        )

        self.pre_ffn_norm = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(2)]
        )
        self.fc1 = nn.ModuleList(
            [nn.Linear(embed_dim, 4 * embed_dim) for _ in range(2)]
        )
        self.fc2 = nn.ModuleList(
            [nn.Linear(4 * embed_dim, embed_dim) for _ in range(2)]
        )

    def forward(
        self,
        x_txt: torch.Tensor,
        x_ts: torch.Tensor,
        txt_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one interleaved self + cross-modal + FFN step.

        Args:
            x_txt: Text modality tensor of shape ``[L_txt, batch, embed_dim]``.
            x_ts: Time-series modality tensor of shape ``[tt_max, batch, embed_dim]``.
            txt_padding_mask: Optional ``[batch, L_txt]`` boolean mask, True at
                padded notes, applied wherever text is attended to.

        Returns:
            Updated ``(x_txt, x_ts)`` pair with identical shapes.
        """
        # 1. Modality-specific self-attention
        q_txt = self.pre_self_norm[0](x_txt)
        q_ts = self.pre_self_norm[1](x_ts)
        sa_txt, _ = self.self_attns[0](
            q_txt, q_txt, q_txt, key_padding_mask=txt_padding_mask,
            need_weights=False,
        )
        sa_ts, _ = self.self_attns[1](q_ts, q_ts, q_ts, need_weights=False)
        x_txt = x_txt + F.dropout(sa_txt, p=self.dropout, training=self.training)
        x_ts = x_ts + F.dropout(sa_ts, p=self.dropout, training=self.training)

        # 2. Bidirectional cross-modal attention
        c_txt = self.pre_cross_norm[0](x_txt)
        c_ts = self.pre_cross_norm[1](x_ts)
        ts_to_txt, _ = self.cross_attn_ts_to_txt(
            c_txt, c_ts, c_ts, need_weights=False
        )
        txt_to_ts, _ = self.cross_attn_txt_to_ts(
            c_ts, c_txt, c_txt, key_padding_mask=txt_padding_mask,
            need_weights=False,
        )
        x_txt = x_txt + F.dropout(
            ts_to_txt, p=self.dropout, training=self.training
        )
        x_ts = x_ts + F.dropout(
            txt_to_ts, p=self.dropout, training=self.training
        )

        # 3. Modality-specific FFN
        f_txt = self.pre_ffn_norm[0](x_txt)
        f_txt = F.dropout(
            F.relu(self.fc1[0](f_txt)), p=self.dropout, training=self.training
        )
        f_txt = F.dropout(
            self.fc2[0](f_txt), p=self.dropout, training=self.training
        )
        x_txt = x_txt + f_txt

        f_ts = self.pre_ffn_norm[1](x_ts)
        f_ts = F.dropout(
            F.relu(self.fc1[1](f_ts)), p=self.dropout, training=self.training
        )
        f_ts = F.dropout(
            self.fc2[1](f_ts), p=self.dropout, training=self.training
        )
        x_ts = x_ts + f_ts

        return x_txt, x_ts


class CrossModalTransformerEncoder(nn.Module):
    """Stack of interleaved self- and cross-modal Transformer layers.

    Args:
        embed_dim: Model embedding dimension.
        num_heads: Number of attention heads.
        num_layers: Number of stacked cross-modal layers.
        seq_len: Reference grid length for learned positional embeddings.
        dropout: Dropout rate. Default is 0.1.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import CrossModalTransformerEncoder
        >>> enc = CrossModalTransformerEncoder(embed_dim=16, num_heads=4, num_layers=2, seq_len=12)
        >>> h_txt, h_ts = enc(torch.randn(12, 2, 16), torch.randn(12, 2, 16))
        >>> h_txt.shape, h_ts.shape
        (torch.Size([12, 2, 16]), torch.Size([12, 2, 16]))
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        seq_len: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_scale = math.sqrt(embed_dim)
        self.dropout = dropout
        self.seq_len = seq_len
        self.embed_positions = nn.Embedding(seq_len, embed_dim, padding_idx=0)
        nn.init.normal_(self.embed_positions.weight, std=0.02)
        self.layers = nn.ModuleList(
            [
                CrossModalTransformerLayer(embed_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(2)]
        )

    def forward(
        self,
        x_txt: torch.Tensor,
        x_ts: torch.Tensor,
        txt_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode paired ``(x_txt, x_ts)`` sequences of shape ``[L, B, D]``.

        ``txt_padding_mask`` (``[batch, L_txt]``, True at padded notes) keeps
        padded notes out of every attention over text.
        """
        pos_txt = torch.arange(x_txt.size(0), device=x_txt.device).clamp(
            max=self.seq_len - 1
        )
        pos_ts = torch.arange(x_ts.size(0), device=x_ts.device).clamp(
            max=self.seq_len - 1
        )
        x_txt = self.embed_scale * x_txt + self.embed_positions(pos_txt).unsqueeze(1)
        x_ts = self.embed_scale * x_ts + self.embed_positions(pos_ts).unsqueeze(1)
        x_txt = F.dropout(x_txt, p=self.dropout, training=self.training)
        x_ts = F.dropout(x_ts, p=self.dropout, training=self.training)

        for layer in self.layers:
            x_txt, x_ts = layer(x_txt, x_ts, txt_padding_mask)

        return self.layer_norms[0](x_txt), self.layer_norms[1](x_ts)


class MultimodalMIMICLayer(nn.Module):
    """Core MultimodalMIMIC architecture for irregular EHR time series and notes.

    Paper:
        Zhang, X., Li, S., Chen, Z., Yan, X., & Petzold, L. (2023).
        Improving Medical Predictions by Irregular Multimodal Electronic
        Health Records Modeling. ICML 2023.

    Args:
        ts_dim: Number of irregular time-series clinical variables.
        text_dim: Embedding dimension of each clinical note (e.g., 768 for
            BioClinicalBERT / BioLongformer). Ignored when
            ``model_type="ts"``. Default is 768.
        reg_ts_dim: Feature dimension of regular imputed time series. Defaults
            to ``2 * ts_dim`` (values + masks).
        embed_dim: Hidden Transformer dimension for both modalities.
            Default is 128.
        embed_time: Continuous-time embedding dimension. Default is 64.
        num_time_heads: Number of heads in ``MultiTimeAttention``.
            Default is 8.
        num_heads: Number of attention heads in Transformer encoders.
            Default is 8.
        num_layers: Number of unimodal Transformer layers (for non-``self_cross``
            fusion modes or ``model_type="ts"``). Default is 3.
        cross_layers: Number of cross-modal Transformer layers. Default is 3.
        tt_max: Number of uniform reference time points (e.g., 48 hours for
            in-hospital mortality). Default is 48.
        kernel_size: Kernel size for 1D convolution projecting regular time
            series (or non-irregular text). Must be odd. Default is 1.
        dropout: Dropout probability. Default is 0.1.
        model_type: ``"ts_text"`` for multimodal time-series + clinical notes
            or ``"ts"`` for time-series only. Default is ``"ts_text"``.
        cross_method: Multimodal fusion strategy when ``model_type="ts_text"``:
            ``"self_cross"`` (paper's primary method), ``"mult"``,
            ``"mag_gate"``, ``"outer"``, or ``"concat"``.
            Default is ``"self_cross"``.
        use_irregular_ts: Whether to apply continuous-time attention to the
            irregular time series. Default is True.
        use_reg_ts: Whether to include the regular forward-fill time-series
            branch. Default is True.
        ts_mixup: Whether to fuse irregular and regular time series with a
            learned ``GateMLP`` (requires both ``use_irregular_ts`` and
            ``use_reg_ts``). Default is True.
        mixup_level: Granularity of the time-series fusion gate: ``"batch"``,
            ``"batch_seq"``, or ``"batch_seq_feature"``.
            Default is ``"batch_seq"``.
        use_irregular_text: Whether to align clinical notes onto the shared
            reference time grid with ``MultiTimeAttention``. Default is True.
        text_seq_num: Maximum number of notes per sample when
            ``use_irregular_text=False`` (the length of the note positional
            embedding). Default is 5.
        num_labels: Output prediction dimension. Default is 1.
        text_encoder: Optional ``nn.Module`` mapping ``(input_ids, attention_mask)``
            per note to dense ``[batch, text_dim]`` embeddings when tokenized
            clinical notes are supplied instead of pre-computed note embeddings.

    Examples:
        >>> import torch
        >>> from pyhealth.models.multimodal_mimic import MultimodalMIMICLayer
        >>> layer = MultimodalMIMICLayer(
        ...     ts_dim=6, text_dim=16, embed_dim=16, embed_time=16,
        ...     num_time_heads=4, num_heads=4, num_layers=1, cross_layers=1,
        ...     tt_max=8, num_labels=1,
        ... )
        >>> x_ts = torch.randn(2, 5, 6)
        >>> x_ts_mask = torch.ones(2, 5, 6)
        >>> ts_tt = torch.linspace(0.0, 0.9, 5).unsqueeze(0).expand(2, -1)
        >>> text = torch.randn(2, 3, 16)
        >>> text_tt = torch.linspace(0.1, 0.9, 3).unsqueeze(0).expand(2, -1)
        >>> text_mask = torch.ones(2, 3)
        >>> layer(x_ts, x_ts_mask, ts_tt, x_txt=text, text_tt=text_tt, text_mask=text_mask).shape
        torch.Size([2, 1])
    """

    VALID_MODEL_TYPES = ("ts_text", "ts")
    VALID_CROSS_METHODS = ("self_cross", "mult", "mag_gate", "outer", "concat")
    VALID_MIXUP_LEVELS = ("batch", "batch_seq", "batch_seq_feature")

    def __init__(
        self,
        ts_dim: int,
        text_dim: int = 768,
        reg_ts_dim: int | None = None,
        embed_dim: int = 128,
        embed_time: int = 64,
        num_time_heads: int = 8,
        num_heads: int = 8,
        num_layers: int = 3,
        cross_layers: int = 3,
        tt_max: int = 48,
        kernel_size: int = 1,
        dropout: float = 0.1,
        model_type: str = "ts_text",
        cross_method: str = "self_cross",
        use_irregular_ts: bool = True,
        use_reg_ts: bool = True,
        ts_mixup: bool = True,
        mixup_level: str = "batch_seq",
        use_irregular_text: bool = True,
        text_seq_num: int = 5,
        num_labels: int = 1,
        text_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if model_type not in self.VALID_MODEL_TYPES:
            raise ValueError(
                f"model_type must be one of {self.VALID_MODEL_TYPES}, "
                f"got {model_type!r}."
            )
        if cross_method not in self.VALID_CROSS_METHODS:
            raise ValueError(
                f"cross_method must be one of {self.VALID_CROSS_METHODS}, "
                f"got {cross_method!r}."
            )
        if mixup_level not in self.VALID_MIXUP_LEVELS:
            raise ValueError(
                f"mixup_level must be one of {self.VALID_MIXUP_LEVELS}, "
                f"got {mixup_level!r}."
            )
        if not use_irregular_ts and not use_reg_ts:
            raise ValueError(
                "At least one of use_irregular_ts or use_reg_ts must be True."
            )
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be a positive odd integer so the Conv1d "
                f"keeps the sequence length, got {kernel_size}."
            )

        self.ts_dim = ts_dim
        self.reg_ts_dim = reg_ts_dim if reg_ts_dim is not None else 2 * ts_dim
        self.text_dim = text_dim
        self.embed_dim = embed_dim
        self.embed_time = embed_time
        self.tt_max = tt_max
        self.dropout = dropout
        self.model_type = model_type
        self.cross_method = cross_method
        self.use_irregular_ts = use_irregular_ts
        self.use_reg_ts = use_reg_ts
        self.ts_mixup = ts_mixup and use_irregular_ts and use_reg_ts
        self.mixup_level = mixup_level
        self.use_irregular_text = use_irregular_text
        self.text_encoder = text_encoder

        # Shared reference time query grid and continuous-time embedding
        self.register_buffer("time_query", torch.linspace(0.0, 1.0, tt_max))
        if use_irregular_ts or (model_type == "ts_text" and use_irregular_text):
            self.time_embedding = TimeEmbedding(embed_time=embed_time)
        else:
            self.time_embedding = None

        # Time-series branch
        if use_irregular_ts:
            self.time_attn_ts = MultiTimeAttention(
                input_dim=2 * ts_dim,
                hidden_dim=embed_dim,
                embed_time=embed_time,
                num_heads=num_time_heads,
                dropout=dropout,
            )
        if use_reg_ts:
            self.proj_reg_ts = nn.Conv1d(
                self.reg_ts_dim,
                embed_dim,
                kernel_size=kernel_size,
                padding=math.floor((kernel_size - 1) / 2),
                bias=False,
            )
        if self.ts_mixup:
            gate_out = embed_dim if mixup_level == "batch_seq_feature" else 1
            self.moe = GateMLP(
                input_dim=2 * embed_dim,
                hidden_size=embed_dim,
                output_dim=gate_out,
                dropout=dropout,
            )

        # Clinical notes branch
        if model_type == "ts_text":
            if use_irregular_text:
                self.time_attn_txt = MultiTimeAttention(
                    input_dim=text_dim,
                    hidden_dim=embed_dim,
                    embed_time=embed_time,
                    num_heads=num_time_heads,
                    dropout=dropout,
                )
            else:
                self.proj_txt = nn.Conv1d(
                    text_dim,
                    embed_dim,
                    kernel_size=kernel_size,
                    padding=math.floor((kernel_size - 1) / 2),
                    bias=False,
                )

            txt_len = tt_max if use_irregular_text else text_seq_num
            if cross_method == "self_cross":
                self.cross_encoder = CrossModalTransformerEncoder(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    num_layers=cross_layers,
                    seq_len=max(tt_max, txt_len),
                    dropout=dropout,
                )
                head_dim = 2 * embed_dim
            else:
                self.trans_ts_mem = UnimodalTransformerEncoder(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    num_layers=num_layers,
                    q_seq_len=tt_max,
                    dropout=dropout,
                )
                self.trans_txt_mem = UnimodalTransformerEncoder(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    num_layers=num_layers,
                    q_seq_len=txt_len,
                    dropout=dropout,
                )
                if cross_method == "mult":
                    self.trans_txt_with_ts = UnimodalTransformerEncoder(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        num_layers=cross_layers,
                        q_seq_len=txt_len,
                        kv_seq_len=tt_max,
                        dropout=dropout,
                    )
                    self.trans_ts_with_txt = UnimodalTransformerEncoder(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        num_layers=cross_layers,
                        q_seq_len=tt_max,
                        kv_seq_len=txt_len,
                        dropout=dropout,
                    )
                    head_dim = 2 * embed_dim
                elif cross_method == "mag_gate":
                    self.gate_fusion = MAGGate(embed_dim, embed_dim, dropout)
                    head_dim = embed_dim
                elif cross_method == "outer":
                    self.outer_fusion = OuterFusion(
                        embed_dim, embed_dim, embed_dim
                    )
                    head_dim = embed_dim
                else:  # "concat"
                    head_dim = 2 * embed_dim
        else:
            # Time-series-only mode (TSMixed)
            self.trans_ts_mem = UnimodalTransformerEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                q_seq_len=tt_max,
                dropout=dropout,
            )
            head_dim = embed_dim

        # Residual classification head
        self.proj1 = nn.Linear(head_dim, head_dim)
        self.proj2 = nn.Linear(head_dim, head_dim)
        self.out_layer = nn.Linear(head_dim, num_labels)

    def _encode_notes(
        self,
        x_txt: torch.Tensor,
        text_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode tokenized notes via ``text_encoder`` when provided."""
        if self.text_encoder is None:
            return x_txt.float()
        # x_txt: [batch, num_notes, max_tokens]
        batch, num_notes, max_tokens = x_txt.shape
        flat_ids = x_txt.reshape(batch * num_notes, max_tokens)
        if text_attn_mask is not None:
            flat_mask = text_attn_mask.reshape(batch * num_notes, max_tokens)
            out = self.text_encoder(input_ids=flat_ids, attention_mask=flat_mask)
        else:
            out = self.text_encoder(flat_ids)
        if hasattr(out, "last_hidden_state"):
            cls_emb = out.last_hidden_state[:, 0, :]
        elif isinstance(out, tuple):
            cls_emb = out[0][:, 0, :]
        else:
            cls_emb = out
        return cls_emb.view(batch, num_notes, -1)

    def forward(
        self,
        x_ts: torch.Tensor,
        x_ts_mask: torch.Tensor,
        ts_tt: torch.Tensor,
        reg_ts: torch.Tensor | None = None,
        x_txt: torch.Tensor | None = None,
        text_tt: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        text_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning raw prediction logits.

        Args:
            x_ts: Irregular time-series values of shape ``[batch, L_ts, ts_dim]``.
            x_ts_mask: Binary observation mask of shape ``[batch, L_ts, ts_dim]``.
            ts_tt: Observation timestamps normalized to ``[0, 1]`` (e.g.
                hours / window length), of shape ``[batch, L_ts]``.
            reg_ts: Optional regular forward-filled time series of shape
                ``[batch, tt_max, reg_ts_dim]``. When ``use_reg_ts=True`` and
                ``reg_ts`` is None, it is computed via :func:`forward_fill_impute`.
            x_txt: Clinical note embeddings of shape ``[batch, L_txt, text_dim]``
                (or token IDs of shape ``[batch, L_txt, max_tokens]`` if
                ``text_encoder`` is set). Required when ``model_type="ts_text"``.
            text_tt: Note timestamps normalized to ``[0, 1]``, of shape
                ``[batch, L_txt]``. If None, uniform times over each sample's
                valid notes are used.
            text_mask: Binary note validity mask of shape ``[batch, L_txt]``.
                Padded notes must be 0; with ``use_irregular_text=False``,
                they are kept out of attention and pooling.
            text_attn_mask: Optional token-level attention mask of shape
                ``[batch, L_txt, max_tokens]`` when using ``text_encoder``.

        Returns:
            Logit tensor of shape ``[batch, num_labels]``.
        """
        time_query_emb = None
        if self.time_embedding is not None:
            time_query_emb = self.time_embedding(self.time_query.unsqueeze(0))

        # --- Time-series representation ---
        proj_x_ts_irg = None
        if self.use_irregular_ts:
            assert self.time_embedding is not None
            time_key_ts = self.time_embedding(ts_tt)
            x_ts_irg = torch.cat([x_ts, x_ts_mask], dim=-1)
            x_ts_mask_cat = torch.cat([x_ts_mask, x_ts_mask], dim=-1)
            proj_x_ts_irg = self.time_attn_ts(
                time_query_emb, time_key_ts, x_ts_irg, x_ts_mask_cat
            ).transpose(0, 1)  # [tt_max, B, embed_dim]

        proj_x_ts_reg = None
        if self.use_reg_ts:
            if reg_ts is None:
                reg_ts = forward_fill_impute(
                    x_ts, ts_tt, x_ts_mask, tt_max=self.tt_max
                )
            x_ts_reg = reg_ts.transpose(1, 2)  # [B, reg_ts_dim, tt_max]
            proj_x_ts_reg = (
                x_ts_reg
                if self.reg_ts_dim == self.embed_dim
                else self.proj_reg_ts(x_ts_reg)
            )
            proj_x_ts_reg = proj_x_ts_reg.permute(2, 0, 1)  # [tt_max, B, D]

        if self.ts_mixup:
            assert proj_x_ts_irg is not None and proj_x_ts_reg is not None
            if self.mixup_level == "batch":
                g_irg = proj_x_ts_irg.max(dim=0).values
                g_reg = proj_x_ts_reg.max(dim=0).values
                moe_gate = torch.cat([g_irg, g_reg], dim=-1)
                mixup_rate = self.moe(moe_gate).unsqueeze(0)
            else:
                moe_gate = torch.cat([proj_x_ts_irg, proj_x_ts_reg], dim=-1)
                mixup_rate = self.moe(moe_gate)
            proj_x_ts = (
                mixup_rate * proj_x_ts_irg + (1.0 - mixup_rate) * proj_x_ts_reg
            )
        elif self.use_irregular_ts:
            assert proj_x_ts_irg is not None
            proj_x_ts = proj_x_ts_irg
        else:
            assert proj_x_ts_reg is not None
            proj_x_ts = proj_x_ts_reg

        # --- Multimodal vs. TS-only encoding ---
        if self.model_type == "ts_text":
            if x_txt is None:
                raise ValueError(
                    "x_txt is required when model_type='ts_text'."
                )
            txt_emb = self._encode_notes(x_txt, text_attn_mask)
            batch_size, num_notes = txt_emb.shape[:2]
            note_pos = torch.arange(num_notes, device=txt_emb.device)
            # Notes padded in by the collate function sit at the end; a
            # sample's note count is one past its last valid note.
            note_valid = (
                text_mask > 0.5
                if text_mask is not None
                else torch.ones(
                    batch_size, num_notes, dtype=torch.bool, device=txt_emb.device
                )
            )
            note_counts = torch.where(note_valid, note_pos + 1, 0).amax(dim=1)

            txt_padding_mask = None
            last_note = None
            if self.use_irregular_text:
                assert self.time_embedding is not None
                if text_tt is None:
                    # Uniform times in [0, 1] over each sample's own notes.
                    denom = (note_counts - 1).clamp(min=1).unsqueeze(1).float()
                    text_tt = note_pos.unsqueeze(0).float() / denom
                time_key_txt = self.time_embedding(text_tt)
                proj_x_txt = self.time_attn_txt(
                    time_query_emb, time_key_txt, txt_emb, text_mask
                ).transpose(0, 1)  # [tt_max, B, embed_dim]
            else:
                x_t = txt_emb.transpose(1, 2)
                proj_x_txt = (
                    x_t if self.text_dim == self.embed_dim else self.proj_txt(x_t)
                )
                proj_x_txt = proj_x_txt.permute(2, 0, 1)
                # Keep padded notes out of attention and pool each sample
                # from its last valid note. A sample without notes attends to
                # all slots so its attention rows stay finite.
                has_notes = note_valid.any(dim=1, keepdim=True)
                txt_padding_mask = ~(note_valid | ~has_notes)
                last_note = (note_counts - 1).clamp(min=0)

            def pool_txt(h_txt: torch.Tensor) -> torch.Tensor:
                if last_note is None:
                    return h_txt[-1]
                return h_txt[last_note, torch.arange(batch_size, device=h_txt.device)]

            if self.cross_method == "self_cross":
                h_txt, h_ts = self.cross_encoder(
                    proj_x_txt, proj_x_ts, txt_padding_mask
                )
                last_hs = torch.cat([pool_txt(h_txt), h_ts[-1]], dim=-1)
            elif self.cross_method == "mult":
                h_txt_with_ts = self.trans_txt_with_ts(
                    proj_x_txt, proj_x_ts, proj_x_ts
                )
                h_ts_with_txt = self.trans_ts_with_txt(
                    proj_x_ts, proj_x_txt, proj_x_txt, txt_padding_mask
                )
                h_txt = self.trans_txt_mem(h_txt_with_ts, key_padding_mask=txt_padding_mask)
                h_ts = self.trans_ts_mem(h_ts_with_txt)
                last_hs = torch.cat([h_ts[-1], pool_txt(h_txt)], dim=-1)
            else:
                h_ts = self.trans_ts_mem(proj_x_ts)
                h_txt = self.trans_txt_mem(proj_x_txt, key_padding_mask=txt_padding_mask)
                if self.cross_method == "mag_gate":
                    last_hs = self.gate_fusion(pool_txt(h_txt), h_ts[-1])
                elif self.cross_method == "outer":
                    last_hs = self.outer_fusion(pool_txt(h_txt), h_ts[-1])
                else:  # "concat"
                    last_hs = torch.cat([pool_txt(h_txt), h_ts[-1]], dim=-1)
        else:
            h_ts = self.trans_ts_mem(proj_x_ts)
            last_hs = h_ts[-1]

        # Residual classification head
        last_hs_proj = self.proj2(
            F.dropout(
                F.relu(self.proj1(last_hs)),
                p=self.dropout,
                training=self.training,
            )
        )
        return self.out_layer(last_hs_proj + last_hs)


class MultimodalMIMIC(BaseModel):
    """PyHealth 2.0 model for irregular multimodal EHR modeling.

    Implements Zhang et al. (ICML 2023), *Improving Medical Predictions by
    Irregular Multimodal Electronic Health Records Modeling*, combining
    irregular clinical time series (vitals/labs) and irregularly timed
    clinical notes via Multi-Time Attention (mTAN), gated irregular/regular
    time-series mixup, and interleaved self-/cross-modal Transformer fusion.

    Supports both binary classification (e.g., MIMIC-III 48-hour in-hospital
    mortality) and multi-label classification (e.g., MIMIC-III 25-class
    phenotyping), as well as time-series-only operation when no clinical-note
    feature is present in the dataset.

    Args:
        dataset: A fitted :class:`~pyhealth.datasets.SampleDataset`.
        ts_key: Input key for irregular time-series values of shape
            ``[seq_len, ts_dim]`` (a ``"tensor"`` feature). Default is ``"ts"``.
        ts_mask_key: Optional input key for binary observation mask of shape
            ``[seq_len, ts_dim]``. If absent from ``dataset.input_schema``,
            the mask is inferred as ``(~isnan(x_ts)).float()`` (and NaNs are
            zero-filled), excluding the trailing all-zero steps the collate
            function adds as padding; mark missing values as NaN, or pass
            this mask when a stay can end in genuine all-zero steps.
            Default is ``"ts_mask"``.
        ts_time_key: Optional input key for timestamps of shape ``[seq_len]``,
            normalized to ``[0, 1]`` over the prediction window (e.g. hours
            / 48 for 48-hour mortality); times outside that range fall off
            the reference grid. If absent, uniform timestamps in ``[0, 1]``
            are used over each sample's unpadded length. Default is ``"ts_tt"``.
        reg_ts_key: Optional input key for pre-imputed regular time series of
            shape ``[tt_max, 2 * ts_dim]``. If absent and ``use_reg_ts=True``,
            regular time series are computed automatically via
            :func:`forward_fill_impute`. Default is ``"reg_ts"``.
        text_key: Optional input key for clinical note embeddings of shape
            ``[num_notes, text_dim]`` (or token IDs when ``text_encoder`` is
            provided). If ``None`` or absent from ``dataset.input_schema``,
            the model runs in time-series-only mode (``model_type="ts"``).
            Default is ``"text"``.
        text_time_key: Optional input key for note timestamps of shape
            ``[num_notes]``, normalized to ``[0, 1]`` like ``ts_time_key``. If
            absent, uniform timestamps in ``[0, 1]`` are used over each
            sample's valid notes. Default is ``"text_tt"``.
        text_mask_key: Optional input key for binary note validity mask of
            shape ``[num_notes]``. If absent, inferred from non-zero note rows;
            with ``text_encoder``, from notes with any attended token when
            ``text_attn_mask_key`` is given, else any non-zero token ID.
            Default is ``"text_mask"``.
        text_attn_mask_key: Optional input key for token-level attention masks
            of shape ``[num_notes, max_tokens]`` when ``text_encoder`` is
            provided. Default is ``None``.
        ts_dim: Optional explicit number of time-series features (inferred
            from ``dataset`` if omitted).
        text_dim: Optional explicit note embedding dimension (inferred from
            ``dataset`` if omitted).
        embed_dim: Transformer embedding dimension. Default is 128.
        embed_time: Continuous-time embedding dimension. Default is 64.
        num_time_heads: Number of heads in ``MultiTimeAttention``.
            Default is 8.
        num_heads: Number of heads in Transformer encoders. Default is 8.
        num_layers: Number of unimodal Transformer layers. Default is 3.
        cross_layers: Number of cross-modal Transformer layers. Default is 3.
        tt_max: Length of the uniform reference time grid. Default is 48.
        kernel_size: Conv1d kernel size for regular time-series projection.
            Must be odd. Default is 1.
        dropout: Dropout probability. Default is 0.1.
        cross_method: Fusion strategy (``"self_cross"``, ``"mult"``,
            ``"mag_gate"``, ``"outer"``, or ``"concat"``).
            Default is ``"self_cross"``.
        use_irregular_ts: Enable irregular time-series mTAN branch.
            Default is True.
        use_reg_ts: Enable regular forward-fill time-series branch.
            Default is True.
        ts_mixup: Fuse irregular and regular time series with ``GateMLP``.
            Default is True.
        mixup_level: Mixup gate granularity (``"batch"``, ``"batch_seq"``,
            or ``"batch_seq_feature"``). Default is ``"batch_seq"``.
        use_irregular_text: Enable mTAN alignment for irregular clinical notes.
            Default is True.
        text_encoder: Optional note encoder module for tokenized notes.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MultimodalMIMIC
        >>> samples = [
        ...     {
        ...         "patient_id": "p0",
        ...         "ts": [[0.5, 1.0], [0.2, 0.0], [0.8, 1.2]],
        ...         "ts_mask": [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        ...         "ts_tt": [0.1, 0.4, 0.8],
        ...         "text": [[0.1] * 8, [0.2] * 8],
        ...         "text_tt": [0.2, 0.7],
        ...         "text_mask": [1.0, 1.0],
        ...         "label": 1,
        ...     },
        ...     {
        ...         "patient_id": "p1",
        ...         "ts": [[0.1, 0.3], [0.4, 0.6], [0.2, 0.5]],
        ...         "ts_mask": [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        ...         "ts_tt": [0.2, 0.5, 0.9],
        ...         "text": [[0.3] * 8, [0.0] * 8],
        ...         "text_tt": [0.3, 0.0],
        ...         "text_mask": [1.0, 0.0],
        ...         "label": 0,
        ...     },
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={
        ...         "ts": "tensor",
        ...         "ts_mask": "tensor",
        ...         "ts_tt": "tensor",
        ...         "text": "tensor",
        ...         "text_tt": "tensor",
        ...         "text_mask": "tensor",
        ...     },
        ...     output_schema={"label": "binary"},
        ...     dataset_name="mimic_irg_demo",
        ... )
        >>> model = MultimodalMIMIC(
        ...     dataset=dataset,
        ...     embed_dim=16,
        ...     embed_time=16,
        ...     num_time_heads=4,
        ...     num_heads=4,
        ...     num_layers=1,
        ...     cross_layers=1,
        ...     tt_max=8,
        ... )
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        >>> out = model(**batch)
        >>> out["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        ts_key: str = "ts",
        ts_mask_key: str | None = "ts_mask",
        ts_time_key: str | None = "ts_tt",
        reg_ts_key: str | None = "reg_ts",
        text_key: str | None = "text",
        text_time_key: str | None = "text_tt",
        text_mask_key: str | None = "text_mask",
        text_attn_mask_key: str | None = None,
        ts_dim: int | None = None,
        text_dim: int | None = None,
        embed_dim: int = 128,
        embed_time: int = 64,
        num_time_heads: int = 8,
        num_heads: int = 8,
        num_layers: int = 3,
        cross_layers: int = 3,
        tt_max: int = 48,
        kernel_size: int = 1,
        dropout: float = 0.1,
        cross_method: str = "self_cross",
        use_irregular_ts: bool = True,
        use_reg_ts: bool = True,
        ts_mixup: bool = True,
        mixup_level: str = "batch_seq",
        use_irregular_text: bool = True,
        text_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if ts_key not in dataset.input_schema:
            raise ValueError(
                f"ts_key={ts_key!r} not found in dataset.input_schema "
                f"({list(dataset.input_schema.keys())})."
            )

        self.ts_key = ts_key
        self.ts_mask_key = (
            ts_mask_key
            if ts_mask_key and ts_mask_key in dataset.input_schema
            else None
        )
        self.ts_time_key = (
            ts_time_key
            if ts_time_key and ts_time_key in dataset.input_schema
            else None
        )
        self.reg_ts_key = (
            reg_ts_key
            if reg_ts_key and reg_ts_key in dataset.input_schema
            else None
        )
        self.text_key = (
            text_key if text_key and text_key in dataset.input_schema else None
        )
        self.text_time_key = (
            text_time_key
            if text_time_key and text_time_key in dataset.input_schema
            else None
        )
        self.text_mask_key = (
            text_mask_key
            if text_mask_key and text_mask_key in dataset.input_schema
            else None
        )
        self.text_attn_mask_key = (
            text_attn_mask_key
            if text_attn_mask_key and text_attn_mask_key in dataset.input_schema
            else None
        )

        self.label_key = next(iter(self.label_processors))
        num_labels = self.label_processor.output_size()

        sample0 = dataset[0]
        if ts_dim is None:
            ts_sample = torch.as_tensor(sample0[ts_key])
            ts_dim = int(ts_sample.shape[-1])

        reg_ts_dim = None
        if self.reg_ts_key is not None:
            reg_sample = torch.as_tensor(sample0[self.reg_ts_key])
            reg_ts_dim = int(reg_sample.shape[-1])

        model_type = "ts_text" if self.text_key is not None else "ts"
        text_seq_num = 5
        if model_type == "ts_text":
            assert self.text_key is not None
            txt_sample = torch.as_tensor(sample0[self.text_key])
            text_seq_num = int(txt_sample.shape[0])
            if not use_irregular_text:
                # Notes are positionally embedded in this mode, so size the
                # embedding for the patient with the most notes.
                text_seq_num = max(
                    len(sample[self.text_key]) for sample in dataset
                )
            if text_dim is None:
                if text_encoder is None:
                    text_dim = int(txt_sample.shape[-1])
                elif hasattr(text_encoder, "config"):
                    text_dim = int(text_encoder.config.hidden_size)
                else:
                    raise ValueError(
                        "text_dim must be given when text_encoder has no "
                        "config.hidden_size to infer it from."
                    )
        else:
            text_dim = text_dim if text_dim is not None else 768

        self.model = MultimodalMIMICLayer(
            ts_dim=ts_dim,
            text_dim=text_dim,
            reg_ts_dim=reg_ts_dim,
            embed_dim=embed_dim,
            embed_time=embed_time,
            num_time_heads=num_time_heads,
            num_heads=num_heads,
            num_layers=num_layers,
            cross_layers=cross_layers,
            tt_max=tt_max,
            kernel_size=kernel_size,
            dropout=dropout,
            model_type=model_type,
            cross_method=cross_method,
            use_irregular_ts=use_irregular_ts,
            use_reg_ts=use_reg_ts,
            ts_mixup=ts_mixup,
            mixup_level=mixup_level,
            use_irregular_text=use_irregular_text,
            text_seq_num=text_seq_num,
            num_labels=num_labels,
            text_encoder=text_encoder,
        )

    def _prepare_ts_inputs(
        self, kwargs: dict[str, object]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract and normalize ``(x_ts, x_ts_mask, ts_tt)`` from batch kwargs."""
        x_ts = torch.as_tensor(kwargs[self.ts_key], device=self.device).float()

        has_mask = self.ts_mask_key is not None and self.ts_mask_key in kwargs
        if has_mask:
            x_ts_mask = torch.as_tensor(
                kwargs[self.ts_mask_key], device=self.device
            ).float()

        # The collate function zero-pads shorter stays at the end, so a
        # sample's length is one past its last step holding a non-zero or
        # NaN value (or an observation in the explicit mask).
        positions = torch.arange(x_ts.size(1), device=self.device)
        step_real = (x_ts != 0).any(dim=-1)
        if has_mask:
            step_real = step_real | (x_ts_mask > 0).any(dim=-1)
        lengths = torch.where(step_real, positions + 1, 0).amax(dim=1)
        valid_step = positions.unsqueeze(0) < lengths.unsqueeze(1)

        if not has_mask:
            x_ts_mask = (
                ~torch.isnan(x_ts) & valid_step.unsqueeze(-1)
            ).float()
        x_ts = torch.nan_to_num(x_ts, nan=0.0)

        if self.ts_time_key is not None and self.ts_time_key in kwargs:
            ts_tt = torch.as_tensor(
                kwargs[self.ts_time_key], device=self.device
            ).float()
        else:
            # Uniform timestamps in [0, 1] over each sample's own length.
            denom = (lengths - 1).clamp(min=1).unsqueeze(1).float()
            ts_tt = (positions.unsqueeze(0).float() / denom).masked_fill(
                ~valid_step, 0.0
            )
        return x_ts, x_ts_mask, ts_tt

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation compatible with :class:`~pyhealth.trainer.Trainer`.

        Args:
            **kwargs: Batch dictionary containing the configured time-series,
                optional regular time-series, optional clinical-note, and
                optional label tensors.

        Returns:
            Dictionary containing ``logit`` and ``y_prob`` (plus ``loss`` and
            ``y_true`` when the label key is present in ``kwargs``).
        """
        x_ts, x_ts_mask, ts_tt = self._prepare_ts_inputs(kwargs)

        reg_ts = None
        if self.reg_ts_key is not None and self.reg_ts_key in kwargs:
            reg_ts = torch.as_tensor(
                kwargs[self.reg_ts_key], device=self.device
            ).float()

        x_txt = text_tt = text_mask = text_attn_mask = None
        if self.text_key is not None and self.text_key in kwargs:
            x_txt = torch.as_tensor(kwargs[self.text_key], device=self.device)
            if self.model.text_encoder is not None:
                # The "tensor" processor yields float32; token IDs must be long.
                x_txt = x_txt.long()
            if self.text_time_key is not None and self.text_time_key in kwargs:
                text_tt = torch.as_tensor(
                    kwargs[self.text_time_key], device=self.device
                ).float()
            if (
                self.text_attn_mask_key is not None
                and self.text_attn_mask_key in kwargs
            ):
                text_attn_mask = torch.as_tensor(
                    kwargs[self.text_attn_mask_key], device=self.device
                ).long()
            if self.text_mask_key is not None and self.text_mask_key in kwargs:
                text_mask = torch.as_tensor(
                    kwargs[self.text_mask_key], device=self.device
                ).float()
            elif x_txt.dim() == 3 and self.model.text_encoder is None:
                text_mask = (x_txt.abs().sum(dim=-1) > 0).float()
            elif x_txt.dim() == 3:
                # A note padded in by the collate function has no tokens.
                if text_attn_mask is not None:
                    text_mask = (text_attn_mask.sum(dim=-1) > 0).float()
                else:
                    text_mask = (x_txt != 0).any(dim=-1).float()

        logits = self.model(
            x_ts=x_ts,
            x_ts_mask=x_ts_mask,
            ts_tt=ts_tt,
            reg_ts=reg_ts,
            x_txt=x_txt,
            text_tt=text_tt,
            text_mask=text_mask,
            text_attn_mask=text_attn_mask,
        )
        y_prob = self.label_processor.activation(logits)

        result: dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": y_prob,
        }
        if self.label_key in kwargs and kwargs[self.label_key] is not None:
            y_true = kwargs[self.label_key].to(self.device)
            result["loss"] = self.label_processor.loss(logits, y_true)
            result["y_true"] = y_true
        return result
