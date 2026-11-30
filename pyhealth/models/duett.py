"""DuETT model for in-hospital mortality prediction with optional prior visit history.

Based on the dual event/time attention architecture from Labach et al. (2023):
https://proceedings.mlr.press/v219/labach23a.html
Repository:
https://github.com/layer6ai-labs/DuETT
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel


class _DuETTLayer(nn.Module):
    """Single pre-norm transformer layer (replaces x_transformers.Encoder).

    Runs 2-head self-attention and an FFN along one axis (event or time).
    """
    def __init__(self, width: int, embedding_dim: int, ff_dim: int, 
                 dropout: float)-> None:        
        super().__init__()

        # Flattened tokens to small heads before attention.
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * embedding_dim, bias=False)
        self.dropout = dropout
        self.output = nn.Linear(embedding_dim, width, bias=False)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, width)
        )

    def forward(self, tokens: Tensor) -> Tensor:
        """Run self-attention and FFN on tokens of shape [batch, length, width]."""
        batch, length, _ = tokens.shape
        heads = self.qkv(self.norm(tokens)).reshape(batch, length, 3, 2, -1)
        q, k, v = heads.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        tokens = tokens + self.output(attended.transpose(1, 2).flatten(2))
        
        return tokens + self.feedforward(tokens)

class DuETT(BaseModel):
    """DuETT model for predicting mortality using the current ICU stay and optional 
    past stays.

    Each clinical feature is embedded from its value and observation count, then
    combined with a static feature token and a final representation token. Each
    block alternates between event-axis attention and time-axis attention. If prior
    stays are included, they go through the same encoder before being aggregated
    by mean pooling or cross-attention.

    Args:
        dataset: PyHealth SampleDataset with a single binary label.
        n_features: Number of time-series features (not counting count channels).
        static_dim: Number of static features per stay.
        model_kind: How to use history: "baseline" (current stay only),
            "pooling" (mean over prior stays), or "attention" (cross-attention).
        pos_frac: Positive class ratio in the train split for class-weighted BCE.
        hidden_dim: Hidden size before the final classification head.
        num_heads: Number of attention heads for history cross-attention.
        n_bins: Number of time bins per stay.
        embedding_dim: Embedding size per feature (must be even).
        depth: Number of event/time transformer layer pairs.
        ff_dim: Hidden size inside the feedforward layers.
        dropout: Dropout rate used in the transformer blocks.

    Examples:
        >>> from pyhealth.models.duett import DuETT
        >>> model = DuETT(dataset, n_features=2, static_dim=3, n_bins=4)
        >>> loss = model(**batch)["loss"]
    """

    def __init__(
            self, dataset: SampleDataset,
            n_features: int, static_dim: int,
            model_kind: str = "pooling",
            pos_frac: float = 0.5,
            hidden_dim: int = 128,
            num_heads: int = 4,
            n_bins: int = 32,
            embedding_dim: int = 24,
            depth: int = 2,
            ff_dim: int = 512,
            dropout: float = 0.1
        ) -> None:
        
        super().__init__(dataset)
        if self.mode != "binary" or len(self.label_keys) != 1:
            raise ValueError("DuETT requires one binary output field.")
        if model_kind not in {"baseline", "pooling", "attention"}:
            raise ValueError(f"Invalid model input: {model_kind}")
        dims = (n_features, static_dim, n_bins, embedding_dim, depth,
                ff_dim, hidden_dim)
        if min(dims) < 1 or embedding_dim % 2:
            raise ValueError("Use positive dimensions and an even embedding_dim.")
        if not 0 < pos_frac < 1:
            raise ValueError("pos_frac must be between 0 and 1.")
        if model_kind == "attention" and (num_heads < 1 or hidden_dim % num_heads):
            raise ValueError("num_heads must be positive and divide hidden_dim.")

        self.model_kind = model_kind
        self.pos_frac = float(pos_frac)
        self.n_bins = n_bins
        self.n_features = n_features

        event_width = (n_bins + 1) * embedding_dim
        time_width = (n_features + 1) * embedding_dim
        self.count_embedding = nn.Embedding(16, 1)
        self.event_embeddings = nn.ModuleList(
            nn.Sequential(
                nn.Linear(2, 64),
                nn.Tanh(),
                nn.Linear(64, embedding_dim)
            )
            for _ in range(n_features)
        )
        self.static_embedding = nn.Linear(static_dim, embedding_dim)
        self.event_positions = nn.Embedding(n_features + 1, event_width)
        self.time_positions = nn.Sequential(
            nn.Linear(1, embedding_dim), 
            nn.Tanh(), 
            nn.Linear(embedding_dim, time_width)
        )
        self.rep_token = nn.Parameter(torch.zeros(embedding_dim))
        self.rep_position = nn.Parameter(torch.zeros(time_width))
        self.event_layers = nn.ModuleList(
            _DuETTLayer(event_width, embedding_dim, ff_dim, dropout)
            for _ in range(depth)
        )
        self.time_layers = nn.ModuleList(
            _DuETTLayer(time_width, embedding_dim, ff_dim, dropout) 
            for _ in range(depth)
        )
        self.cur_proj = nn.Linear(time_width, hidden_dim)
        if model_kind == "pooling":
            self.history_proj = nn.Linear(time_width, hidden_dim)
        elif model_kind == "attention":
            self.history_proj = nn.Linear(time_width, hidden_dim)
            self.attention = nn.MultiheadAttention(
                hidden_dim, num_heads, batch_first=True
            )
        head_width = hidden_dim if model_kind == "baseline" else hidden_dim * 2
        self.head = nn.Sequential(
            nn.Linear(head_width, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )

    def _encode(self, ts: Tensor, static: Tensor, times: Tensor) -> Tensor:
        """Return one representation vector per ICU stay."""
        if ts.shape[1:] != (self.n_bins, 2 * self.n_features):
            raise ValueError(f"Wrong x_ts shape: {tuple(ts.shape)}")
        
        values, counts = ts.split(self.n_features, dim=-1)
        pairs = torch.cat(
            (values.unsqueeze(-1), self.count_embedding(counts.long().clamp(0, 15))),
            dim=-1
        )
        events = [
            layer(pairs[:, :, i]) for i, layer in enumerate(self.event_embeddings)
        ]
        events.append(
            self.static_embedding(static)[:, None].expand(-1, self.n_bins, -1)
        )
        grid = torch.stack(events, dim=2)
        batch = ts.size(0)
        rep = self.rep_token.expand(batch, 1, self.n_features + 1, -1)
        grid = torch.cat((grid, rep), dim=1)
        positions = torch.cat(
            (
                self.time_positions(times.unsqueeze(-1)),
                self.rep_position.expand(batch, 1, -1)
            ), dim=1
        )
        for event_layer, time_layer in zip(self.event_layers, self.time_layers):
            by_event = grid.transpose(1, 2)
            events_z = event_layer(by_event.flatten(2) + self.event_positions.weight)
            grid = events_z.reshape_as(by_event).transpose(1, 2)
            grid = time_layer(grid.flatten(2) + positions).reshape_as(grid)
        return grid[:, -1].flatten(1)

    def _context(self, current: Tensor, history: Tensor, mask: Tensor) -> Tensor:
        """Pool valid history or attend to it, with zero context for empty rows."""
        if self.model_kind == "pooling":
            return ((history * mask.unsqueeze(-1)).sum(1) / 
                    mask.sum(1, True).clamp_min(1))
        
        active = mask.any(dim=1)
        context = torch.zeros_like(current)
        if active.any():
            attended, _ = self.attention(
                current[active, None],
                history[active],
                history[active],
                key_padding_mask=~mask[active],
                need_weights=False
            )
            context[active] = attended[:, 0]
        return context

    def forward(
        self,
        x_ts: Tensor,
        x_static: Tensor,
        times: Tensor,
        history_ts: Tensor | None = None,
        history_static: Tensor | None = None,
        history_times: Tensor | None = None,
        history_mask: Tensor | None = None,
        **batch: Tensor
    ) -> dict[str, Tensor]:
        """Predict the mortality probability for each current ICU stay.

        Pooling and attention require all four history tensors, even when V is zero.

        Args:
            x_ts: Values then observation counts, shaped [B, T, 2F].
            x_static: Static features, shaped [B, S].
            times: Bin ends in days, shaped [B, T].
            history_ts: Prior-stay measurements [B, V, T, 2F].
            history_static: Prior-stay static features [B, V, S].
            history_times: Prior-stay bin ends [B, V, T].
            history_mask: Boolean validity mask [B, V]. V may be zero.
            **batch: Optional label under the dataset's output key and metadata.

        Returns:
            logit and y_prob, each [B, 1]. Labeled batches also include
            y_true [B, 1] and a scalar class-weighted binary cross-entropy loss.
        """
        dtype = self.rep_token.dtype
        features = tuple(
            t.to(self.device, dtype=dtype) for t in (x_ts, x_static, times)
        )
        if self.model_kind == "baseline":
            fused = self.cur_proj(self._encode(*features))
        else:
            if any(
                t is None
                for t in (history_ts, history_static, history_times, history_mask)
            ):
                raise ValueError("History tensors and history_mask needed.")
            mask = history_mask.to(self.device, dtype=torch.bool)
            combined = [
                torch.cat((cur, past.to(self.device, dtype=dtype)[mask]))
                for cur, past in zip(
                    features, (history_ts, history_static, history_times)
                )
            ]
            encoded = self._encode(*combined)
            n = x_ts.size(0)
            current = self.cur_proj(encoded[:n])
            past_z = self.history_proj(encoded[n:])
            history = past_z.new_zeros((*mask.shape, past_z.shape[-1]))
            history[mask] = past_z
            fused = torch.cat((current, self._context(current, history, mask)), dim=-1)

        logits = self.head(fused)
        result = {"logit": logits, "y_prob": logits.sigmoid()}
        labels = batch.get(self.label_keys[0])
        if labels is not None:
            labels = labels.to(logits).reshape_as(logits)
            weights = torch.where(
                labels > 0, 0.5 / self.pos_frac, 0.5 / (1 - self.pos_frac)
            )
            result.update(
                y_true=labels,
                loss=F.binary_cross_entropy_with_logits(logits, labels, weight=weights)
            )
        return result
