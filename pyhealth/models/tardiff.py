# Author: Haoyang Su
# Description: TarDiff target-oriented diffusion framework for synthetic EHR time-series (KDD 2025).

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal diffusion step embedding followed by an MLP projection.
    Examples:
        >>> import torch
        >>> emb = SinusoidalTimestepEmbedding(dim=16)
        >>> emb(torch.tensor([0, 5])).shape
        torch.Size([2, 16])
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.dim:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class ConditionalDenoiser1D(nn.Module):
    """1D residual temporal denoiser conditioned on diffusion step and target label embedding.
    Examples:
        >>> import torch
        >>> den = ConditionalDenoiser1D(input_dim=8, cond_dim=16, hidden_dim=32)
        >>> den(torch.randn(2, 6, 8), torch.tensor([1, 2]), torch.randn(2, 16)).shape
        torch.Size([2, 6, 8])
    """

    def __init__(self, channels: int, hidden_dim: int = 128, cond_dim: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(channels, hidden_dim, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Conv1d(hidden_dim, channels, kernel_size=1)

    def forward(self, x_noisy: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict added Gaussian noise from ``x_noisy`` ``[B, T, D]`` and ``cond`` ``[B, cond_dim]``."""
        xt = x_noisy.transpose(1, 2)  # [B, D, T]
        h = self.in_proj(xt) + self.cond_proj(cond).unsqueeze(-1)
        h = self.act(h + self.block1(h))
        return self.out_proj(h).transpose(1, 2)


class TarDiff(BaseModel):
    """Target-oriented diffusion model for synthetic EHR time-series generation.

    Jointly trains a conditional DDPM noise predictor over EHR temporal representations
    and a target-guidance classifier head, enabling target-conditioned synthetic trajectory
    generation via :meth:`generate`.

    Paper:
        TarDiff: Target-Oriented Diffusion Framework for Synthetic EHR Time-Series
        Generation (KDD 2025).

    Args:
        dataset: PyHealth 2.0 ``SampleDataset``.
        embedding_dim: Latent representation width per timestep.
        hidden_dim: Denoiser hidden channel width.
        num_diffusion_steps: Number of discrete DDPM timesteps ``T``.
        beta_start: Starting variance schedule value.
        beta_end: Ending variance schedule value.
        guidance_weight: Relative weight on the target-prediction auxiliary loss.
    
    Examples:
        >>> # Instantiate with a PyHealth SampleDataset for EHR time-series modeling:
        >>> # model = TarDiff(dataset=dataset, embedding_dim=64, num_diffusion_steps=20)
        >>> TarDiff.__name__
        'TarDiff'
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_diffusion_steps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        guidance_weight: float = 0.25,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_diffusion_steps = int(num_diffusion_steps)
        self.guidance_weight = float(guidance_weight)

        assert len(self.label_keys) == 1, "TarDiff expects a single target label key."
        self.label_key = self.label_keys[0]
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        betas = torch.linspace(beta_start, beta_end, self.num_diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        out_size = self.label_processor.output_size()
        self.time_emb = SinusoidalTimestepEmbedding(hidden_dim)
        self.target_emb = nn.Linear(out_size, hidden_dim)
        self.denoiser = ConditionalDenoiser1D(embedding_dim, hidden_dim, cond_dim=hidden_dim)
        self.mse = nn.MSELoss()
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_size),
        )

    def _stack_temporal(self, feature_embeddings: Dict[str, torch.Tensor]) -> torch.Tensor:
        seqs = []
        for k in self.feature_keys:
            e = feature_embeddings[k]
            if e.dim() == 2:
                e = e.unsqueeze(1)
            elif e.dim() == 4:
                e = e.mean(dim=2)
            seqs.append(e)
        return torch.cat(seqs, dim=1)  # [B, sum(T_k), D]

    def _target_vector(self, y_true: Optional[torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
        out_size = self.label_processor.output_size()
        if y_true is None:
            return torch.zeros(batch_size, out_size, device=device)
        y = y_true.to(device)
        if y.dim() == 1 and out_size > 1:
            return nn.functional.one_hot(y.long().clamp(0, out_size - 1), num_classes=out_size).float()
        return y.float().view(batch_size, out_size)

    def forward_from_embedding(
        self,
        feature_embeddings: Dict[str, torch.Tensor],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        x0 = self._stack_temporal(feature_embeddings)
        bsz = x0.size(0)
        device = x0.device

        pooled = x0.mean(dim=1)
        logits = self.classifier(pooled)
        y_prob = self.label_processor.activation(logits)

        t = torch.randint(0, self.num_diffusion_steps, (bsz,), device=device)
        noise = torch.randn_like(x0)
        s_a = self.sqrt_alphas_cumprod[t].view(bsz, 1, 1)
        s_om = self.sqrt_one_minus_alphas_cumprod[t].view(bsz, 1, 1)
        x_t = s_a * x0 + s_om * noise

        y_true = kwargs.get(self.label_key)
        t_vec = self._target_vector(y_true, bsz, device)
        cond = self.time_emb(t) + self.target_emb(t_vec)
        eps_pred = self.denoiser(x_t, cond)
        diff_loss = self.mse(eps_pred, noise)

        out: Dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": y_prob,
            "diffusion_loss": diff_loss,
        }
        if y_true is not None:
            yt = y_true.to(device)
            cls_loss = self.label_processor.loss(logits, yt)
            out["y_true"] = yt
            out["cls_loss"] = cls_loss
            out["loss"] = diff_loss + self.guidance_weight * cls_loss
        else:
            out["loss"] = diff_loss
        if kwargs.get("embed", False):
            out["embed"] = pooled
        return out

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        feature_embeddings = self.embedding_model({k: kwargs[k] for k in self.feature_keys})
        return self.forward_from_embedding(feature_embeddings, **kwargs)

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        seq_len: int,
        target_condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate synthetic target-conditioned EHR trajectories of shape ``[N, seq_len, D]``."""
        device = self.betas.device
        x = torch.randn(num_samples, seq_len, self.embedding_dim, device=device)
        t_vec = self._target_vector(target_condition, num_samples, device)
        c_y = self.target_emb(t_vec)

        for step in reversed(range(self.num_diffusion_steps)):
            t = torch.full((num_samples,), step, device=device, dtype=torch.long)
            cond = self.time_emb(t) + c_y
            eps_hat = self.denoiser(x, cond)
            alpha = self.alphas[step]
            alpha_bar = self.alphas_cumprod[step]
            beta = self.betas[step]
            mean = (1.0 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps_hat)
            if step > 0:
                x = mean + torch.sqrt(beta) * torch.randn_like(x)
            else:
                x = mean
        return x
