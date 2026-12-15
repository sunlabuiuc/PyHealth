"""Diffmv: diffusion imputation of missing EHR views, with view re-weighting.

A visit has several views (diagnoses, procedures, drugs, ...), and real
visits often lack some of them. Diffmv trains one diffusion model over all
the views of a visit: a random subset of a complete visit's views is noised
and the model denoises it given the rest, the patient's earlier visits and a
prototype of similar visits. It then fills in every missing view and trains
one sequence model per view. Training up-weights the views the model learns
least from (view laziness).

Paper:
    Zhao C., Tang H., Zhao H., Li X. Diffmv: A Unified Diffusion Framework for
    Healthcare Predictions with Random Missing Views and View Laziness.
    KDD 2025. https://arxiv.org/abs/2501.16373

Written from the paper (Section 3 and Algorithm 1). The authors' code
(https://github.com/xmed-lab/MMHealth) has no license, so none of it is
copied; where the paper leaves a choice open, the docstrings say which one is
made here and whether their code makes the same one.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset, get_dataloader
from pyhealth.processors import NestedSequenceProcessor

from .base_model import BaseModel

_MODES = ("binary", "multiclass", "multilabel")
#: Indices the nested sequence processor reserves for padding and unknown codes.
_SPECIAL_TOKENS = 2
_MIN_VIEW_WEIGHT = 1e-3
_KMEANS_ITERATIONS = 20
_MIN_TIMESTEPS = 13


def _beta_schedule(num_timesteps: int) -> torch.Tensor:
    """The scaled linear schedule of latent diffusion, which the authors use.

    It is defined for 1000 steps; for another number the betas are scaled by
    ``1000 / num_timesteps`` so the last step still reaches pure noise.
    """
    scale = 1000 / num_timesteps
    start, end = math.sqrt(0.00085 * scale), math.sqrt(0.012 * scale)
    return torch.linspace(start, end, num_timesteps, dtype=torch.float64) ** 2


def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None]
    return F.pad(torch.cat([angles.cos(), angles.sin()], dim=-1), (0, dim % 2))


def _multi_hot(
    codes: torch.Tensor, size: int, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Multi-hot of code indices over a vocabulary; padding and unknown stay zero."""
    hot = torch.zeros(*codes.shape[:-1], size, dtype=dtype, device=codes.device)
    hot.scatter_(-1, codes, 1.0)
    hot[..., :_SPECIAL_TOKENS] = 0.0
    return hot


def _visit_seed(codes: Sequence[np.ndarray], row: int, visit: int) -> int:
    """A seed from a patient's codes up to a visit, the same in any batch."""
    seed = 0
    for c in codes:
        seed = zlib.crc32(np.ascontiguousarray(c[row, : visit + 1]).tobytes(), seed)
    return seed


def _kmeans(x: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    """Lloyd's k-means with k-means++ seeding; returns ``k`` centroids.

    With ``k`` or fewer points, the points themselves are the centroids
    (repeated to ``k``); with none, all centroids are zero.
    """
    n, dim = x.shape
    if n == 0:
        return x.new_zeros(k, dim)
    if n <= k:
        return x[torch.arange(k) % n]
    centroids = x[torch.randint(n, (1,), generator=generator)]
    for _ in range(1, k):
        distance = torch.cdist(x, centroids).min(dim=1).values.pow(2)
        if distance.sum() > 0:
            chosen = torch.multinomial(distance, 1, generator=generator)
        else:
            chosen = torch.randint(n, (1,), generator=generator)
        centroids = torch.cat([centroids, x[chosen]])
    for _ in range(_KMEANS_ITERATIONS):
        nearest = torch.cdist(x, centroids).argmin(dim=1)
        counts = torch.bincount(nearest, minlength=k).unsqueeze(1)
        sums = x.new_zeros(k, dim).index_add_(0, nearest, x)
        centroids = torch.where(counts > 0, sums / counts.clamp_min(1), centroids)
    return centroids


class _Block(nn.Module):
    """A pre-norm transformer block that can take a U-ViT long skip."""

    def __init__(self, dim: int, num_heads: int, skip: bool = False) -> None:
        super().__init__()
        self.skip = nn.Linear(2 * dim, dim) if skip else None
        self.layer = nn.TransformerEncoderLayer(
            dim,
            num_heads,
            4 * dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.skip is not None:
            x = self.skip(torch.cat([x, skip], dim=-1))
        return self.layer(x)


class _Denoiser(nn.Module):
    """U-ViT over a time token, the context tokens and one token per view.

    It predicts the clean view embeddings (the paper's ``g_theta``).
    """

    def __init__(self, num_views: int, dim: int, num_heads: int, depth: int) -> None:
        super().__init__()
        self.dim = dim
        self.extras = 1 + 3 * num_views
        self.position = nn.Parameter(torch.zeros(1, self.extras + num_views, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.down = nn.ModuleList(_Block(dim, num_heads) for _ in range(depth // 2))
        self.middle = _Block(dim, num_heads)
        self.up = nn.ModuleList(
            _Block(dim, num_heads, skip=True) for _ in range(depth // 2)
        )
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        time = _timestep_embedding(t, self.dim).to(context.dtype).unsqueeze(1)
        h = torch.cat([time, context, x], dim=1) + self.position
        skips = []
        for block in self.down:
            h = block(h)
            skips.append(h)
        h = self.middle(h)
        for block in self.up:
            h = block(h, skips.pop())
        return self.out(self.norm(h)[:, self.extras :])


class _ViewDiffusion(nn.Module):
    """The unified diffusion model over a visit's views (Sections 3.1-3.2)."""

    def __init__(
        self,
        vocab_sizes: Sequence[int],
        dim: int,
        num_heads: int,
        depth: int,
        num_prototypes: int,
        num_timesteps: int,
    ) -> None:
        super().__init__()
        num_views = len(vocab_sizes)
        self.num_heads = num_heads
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, dim, padding_idx=0) for size in vocab_sizes
        )
        with torch.no_grad():
            for embedding in self.embeddings:
                nn.init.normal_(embedding.weight, std=0.02)
                embedding.weight[0].zero_()
        self.rounding = nn.ModuleList(
            nn.Linear(dim, size - _SPECIAL_TOKENS) for size in vocab_sizes
        )
        self.mask_embedding = nn.Embedding(2, dim)
        self.history_query = nn.Parameter(0.02 * torch.randn(num_views, dim))
        self.history_attention = nn.ModuleList(
            nn.MultiheadAttention(dim, num_heads, batch_first=True)
            for _ in range(num_views)
        )
        self.denoiser = _Denoiser(num_views, dim, num_heads, depth)
        self.register_buffer("prototypes", torch.zeros(num_views, num_prototypes, dim))
        alpha_bar = torch.cumprod(1 - _beta_schedule(num_timesteps), dim=0)
        self.register_buffer("alpha_bar", alpha_bar.float())

    @property
    def num_timesteps(self) -> int:
        return self.alpha_bar.numel()

    def encode(self, codes: Sequence[torch.Tensor]) -> torch.Tensor:
        """Visit embeddings by summing code embeddings (Eqs. 1-2), [B, V, K, D].

        Each is scaled to norm ``sqrt(D)``, the scale of the diffusion noise; a
        sum grows with the number of codes, and the authors' code leaves it
        unscaled. A missing view stays zero.
        """
        x = torch.stack(
            [embedding(c).sum(dim=-2) for embedding, c in zip(self.embeddings, codes)],
            dim=2,
        )
        return F.normalize(x, dim=-1) * math.sqrt(x.shape[-1])

    def history(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Each visit's summary of the same view in earlier visits (Eq. 10).

        A learned query attends to the view's earlier visits where it is
        present, plus itself so a first visit gets a defined summary; the
        authors' code reads a class token the same way.
        """
        batch, visits, _, dim = x.shape
        earlier = torch.ones(visits, visits, dtype=torch.bool, device=x.device).tril(-1)
        summaries = []
        for k, attention in enumerate(self.history_attention):
            query = self.history_query[k].expand(batch, visits, dim)
            keys = torch.cat([query[:, :1], x[:, :, k]], dim=1)
            allowed = F.pad(earlier & present[:, None, :, k], (1, 0), value=True)
            blocked = ~allowed.repeat_interleave(self.num_heads, dim=0)
            summary, _ = attention(
                query, keys, keys, attn_mask=blocked, need_weights=False
            )
            summaries.append(summary)
        return torch.stack(summaries, dim=2)

    def context(
        self, x: torch.Tensor, observed: torch.Tensor, history: torch.Tensor
    ) -> torch.Tensor:
        """The condition tokens: mask, history and prototypes (Eq. 13)."""
        distance = torch.cdist(x.transpose(0, 1), self.prototypes)
        nearest = distance.argmin(dim=-1, keepdim=True).expand(-1, -1, x.shape[-1])
        prototype = torch.gather(self.prototypes, 1, nearest).transpose(0, 1)
        prototype = prototype * observed.unsqueeze(-1)
        return torch.cat(
            [self.mask_embedding(observed.long()), history, prototype], dim=1
        )

    def loss(
        self,
        x0: torch.Tensor,
        history: torch.Tensor,
        targets: Sequence[torch.Tensor],
        uncond_prob: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """The training loss on complete visits (Eqs. 9, 14 and 27).

        The denoiser predicts the hidden views' clean embeddings, and the
        rounding term is the likelihood of each view's codes given its
        embedding, summed over the vocabulary as a likelihood is (the authors'
        code averages it, which leaves a visit's few codes almost no weight).
        Each visit hides a random non-empty, proper subset of its views, so
        training sees every pattern of missing views that imputation meets.
        The paper trains with random masks; the authors' code hides one view.
        """
        n, num_views, _ = x0.shape
        device = x0.device
        pattern = torch.randint(1, 2**num_views - 1, (n,), generator=generator)
        hidden = ((pattern[:, None] >> torch.arange(num_views)) & 1).bool().to(device)
        t = torch.randint(1, self.num_timesteps + 1, (n,), generator=generator).to(
            device
        )
        noise = torch.randn(x0.shape, generator=generator).to(device)
        alpha_bar = self.alpha_bar[t - 1].view(n, 1, 1)
        noised = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise
        x_t = torch.where(hidden.unsqueeze(-1), noised, x0)

        context = self.context(x0, ~hidden, history)
        dropped = (torch.rand(n, generator=generator) < uncond_prob).to(device)
        context = context.masked_fill(dropped.view(n, 1, 1), 0.0)
        prediction = self.denoiser(x_t, t, context)

        reconstruction = (prediction - x0).pow(2).mean(dim=-1)[hidden].mean()
        rounding = torch.stack(
            [
                F.binary_cross_entropy_with_logits(
                    head(x0[:, k]), target, reduction="none"
                ).sum(dim=-1)
                for k, (head, target) in enumerate(zip(self.rounding, targets))
            ]
        ).mean()
        return reconstruction + rounding

    def predict(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """The classifier-free guided prediction of the clean embeddings.

        ``cond + s * (cond - uncond)``, as in U-ViT and the authors' code, so
        ``s = 0`` is the conditional prediction alone. Eq. 14 writes the same
        guidance as ``uncond + s' * (cond - uncond)`` with ``s' = s + 1``.
        """
        if guidance_scale == 0:
            return self.denoiser(x_t, t, context)
        both = self.denoiser(
            torch.cat([x_t, x_t]),
            torch.cat([t, t]),
            torch.cat([context, torch.zeros_like(context)]),
        )
        conditional, unconditional = both.chunk(2)
        return conditional + guidance_scale * (conditional - unconditional)

    @torch.no_grad()
    def sample(
        self,
        x0: torch.Tensor,
        observed: torch.Tensor,
        history: torch.Tensor,
        noise: torch.Tensor,
        steps: int,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Denoises the missing views from ``noise``, keeping the observed ones.

        The paper samples with DPM-Solver in 20 steps; this uses its
        first-order form (deterministic DDIM) over the same steps.
        """
        context = self.context(x0, observed, history)
        hidden = ~observed.unsqueeze(-1)
        x = torch.where(hidden, noise, x0)
        timesteps = torch.linspace(self.num_timesteps, 1, steps).round().long().tolist()
        for i, t in enumerate(timesteps):
            batch_t = torch.full((x.shape[0],), t, device=x.device)
            clean = self.predict(x, batch_t, context, guidance_scale)
            if i + 1 < len(timesteps):
                alpha_t = self.alpha_bar[t - 1]
                alpha_s = self.alpha_bar[timesteps[i + 1] - 1]
                eps = (x - alpha_t.sqrt() * clean) / (1 - alpha_t).sqrt()
                clean = alpha_s.sqrt() * clean + (1 - alpha_s).sqrt() * eps
            x = torch.where(hidden, clean, x0)
        return x

    def decode(self, h: torch.Tensor, view: int, threshold: float) -> torch.Tensor:
        """Rounds embeddings to codes: those above ``threshold``, at least one.

        Returns a multi-hot over the view's vocabulary, special tokens
        included (always zero).
        """
        prob = torch.sigmoid(self.rounding[view](h))
        hot = prob >= threshold
        hot[torch.arange(len(h), device=h.device), prob.argmax(dim=-1)] = True
        return F.pad(hot.float(), (_SPECIAL_TOKENS, 0))


class Diffmv(BaseModel):
    """Diffmv for visit sequences whose views may be missing.

    Every input field is a view: a nested sequence (visits of codes) from
    :class:`~pyhealth.processors.NestedSequenceProcessor`, aligned so that
    position ``j`` of every view is the same visit. A view with no codes in a
    visit is missing. Training has two stages, as in the paper's Algorithm 1:

    1. :meth:`fit_diffusion` trains the diffusion model on the visits that
       have every view.
    2. Train the predictor as any PyHealth model, e.g. with
       :class:`~pyhealth.trainer.Trainer`. Once the diffusion model is
       fitted, :meth:`forward` fills each missing view in with sampled codes
       (:meth:`impute`); before that, a missing view is a zero embedding.

    A visit counts as having a view when the view has a known code; codes
    unseen when the processor was fitted (``<unk>``) carry nothing to read,
    so a view with only those is imputed like an empty one.

    Imputation runs under ``torch.no_grad``. In training mode it draws from
    torch's global random generator. In eval mode each visit's noise is
    seeded from the patient's codes up to that visit, so predictions do not
    depend on batch size or order and evaluating twice gives the same result.

    The predictor encodes each view's visit sequence with its own transformer
    layer and predicts from the last visit with one head per view. Its output
    is the mixture of the heads' predictions, weighted by view weights that
    sum to one. Each training step moves the weights by the inverse advantage
    (Eqs. 17-18): a view whose head does better than a head on all views
    together loses weight, and one doing worse gains it, so a dominant view
    cannot leave the others lazy. The paper leaves open how the joint head
    is trained; here it learns from detached view representations, so it
    stays a reference and does not change the view encoders.

    Args:
        dataset: The dataset the model is trained on. Its label must be
            binary, multiclass or multilabel.
        embedding_dim: Size of every embedding.
        num_heads: Attention heads in every transformer layer.
        dropout: Dropout of the predictor.
        diffusion_depth: U-ViT depth of the denoiser: ``diffusion_depth // 2``
            blocks before a middle block and as many after it.
        num_prototypes: Prototypes per view, from k-means over the training
            visits (Eq. 11).
        num_timesteps: Diffusion steps in training.
        sample_steps: Denoising steps when imputing.
        guidance_scale: Classifier-free guidance scale: the prediction is
            ``cond + s * (cond - uncond)``, as in the authors' code (Eq. 14's
            scale is this plus one).
        uncond_prob: How often training drops the conditions, so the model
            also learns the unconditional prediction that guidance needs.
        decode_threshold: Probability above which an imputed code is kept.
        balance_weight: Step size of the view weight update (the paper's eta).

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import Diffmv
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "diagnoses": [["d1", "d2"], ["d3"]],
        ...         "drugs": [["m1"], [] if i % 2 else ["m2"]],
        ...         "label": i % 3,
        ...     }
        ...     for i in range(6)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     input_schema={"diagnoses": "nested_sequence", "drugs": "nested_sequence"},
        ...     output_schema={"label": "multiclass"},
        ... )
        >>> model = Diffmv(dataset, embedding_dim=16, num_heads=2, num_timesteps=50)
        >>> losses = model.fit_diffusion(dataset, epochs=1, batch_size=3, seed=0)
        >>> from pyhealth.datasets import get_dataloader
        >>> batch = next(iter(get_dataloader(dataset, batch_size=6)))
        >>> output = model(**batch)
        >>> output["y_prob"].shape
        torch.Size([6, 3])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        diffusion_depth: int = 2,
        num_prototypes: int = 10,
        num_timesteps: int = 1000,
        sample_steps: int = 20,
        guidance_scale: float = 0.5,
        uncond_prob: float = 0.1,
        decode_threshold: float = 0.4,
        balance_weight: float = 1e-3,
    ) -> None:
        super().__init__(dataset=dataset)
        if self.mode not in _MODES:
            raise ValueError(
                f"Diffmv needs one binary, multiclass or multilabel label; got "
                f"{len(self.label_processors)} label(s) of mode {self.mode!r}."
            )
        vocab_sizes = self._vocab_sizes(dataset)
        if embedding_dim % num_heads:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})."
            )
        if diffusion_depth < 1 or num_prototypes < 1:
            raise ValueError("diffusion_depth and num_prototypes must be at least 1.")
        if num_timesteps < _MIN_TIMESTEPS:
            raise ValueError(
                f"num_timesteps must be at least {_MIN_TIMESTEPS}; with fewer, "
                "the noise schedule's betas pass 1."
            )
        if not 1 <= sample_steps <= num_timesteps:
            raise ValueError(
                f"sample_steps ({sample_steps}) must be between 1 and "
                f"num_timesteps ({num_timesteps})."
            )
        if not 0 <= uncond_prob < 1 or not 0 < decode_threshold < 1:
            raise ValueError(
                "uncond_prob must be in [0, 1), decode_threshold in (0, 1)."
            )
        if guidance_scale < 0 or balance_weight < 0:
            raise ValueError("guidance_scale and balance_weight must not be negative.")

        self.sample_steps = sample_steps
        self.guidance_scale = guidance_scale
        self.uncond_prob = uncond_prob
        self.decode_threshold = decode_threshold
        self.balance_weight = balance_weight
        self.diffusion = _ViewDiffusion(
            vocab_sizes,
            embedding_dim,
            num_heads,
            diffusion_depth,
            num_prototypes,
            num_timesteps,
        )
        self.diffusion.requires_grad_(False)
        self.register_buffer("diffusion_fitted", torch.tensor(False))

        num_views = len(vocab_sizes)
        output_size = self.label_processor.output_size()
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim, padding_idx=0) for size in vocab_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.encoders = nn.ModuleList(
            nn.TransformerEncoderLayer(
                embedding_dim,
                num_heads,
                4 * embedding_dim,
                dropout=dropout,
                batch_first=True,
            )
            for _ in range(num_views)
        )
        self.view_heads = nn.ModuleList(
            nn.Linear(embedding_dim, output_size) for _ in range(num_views)
        )
        self.joint_head = nn.Linear(num_views * embedding_dim, output_size)
        self.register_buffer("view_weights", torch.full((num_views,), 1 / num_views))

    def _vocab_sizes(self, dataset: SampleDataset) -> list[int]:
        if len(self.feature_keys) < 2:
            raise ValueError(
                f"Diffmv needs at least two views; got {self.feature_keys}."
            )
        sizes = []
        for key in self.feature_keys:
            processor = dataset.input_processors[key]
            if not isinstance(processor, NestedSequenceProcessor):
                raise TypeError(
                    f"Diffmv views must be nested sequences; {key!r} uses "
                    f"{type(processor).__name__}."
                )
            if processor.vocab_size() <= _SPECIAL_TOKENS:
                raise ValueError(f"View {key!r} has no codes in its vocabulary.")
            sizes.append(processor.vocab_size())
        return sizes

    def _views(
        self, inputs: Mapping[str, Any]
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """The views' codes, which visits have each view and which are visits.

        A view is present, ``[B, V, K]``, when it has a known code; a visit,
        ``[B, V]``, is any position that is not padding in some view.
        """
        missing = [key for key in self.feature_keys if key not in inputs]
        if missing:
            raise ValueError(f"Missing views: {missing}.")
        codes = [inputs[key].to(self.device) for key in self.feature_keys]
        if len({c.shape[:2] for c in codes}) > 1:
            shapes = {
                key: tuple(c.shape[:2]) for key, c in zip(self.feature_keys, codes)
            }
            raise ValueError(
                f"Views must have the same visits per sample; got {shapes}."
            )
        for embedding, key, c in zip(self.embeddings, self.feature_keys, codes):
            if c.numel() and (c.min() < 0 or c.max() >= embedding.num_embeddings):
                raise ValueError(f"View {key!r} has codes outside its vocabulary.")
        present = torch.stack([c.ge(_SPECIAL_TOKENS).any(dim=-1) for c in codes], -1)
        visit = torch.stack([c.ne(0).any(dim=-1) for c in codes], dim=-1).any(-1)
        if not visit.any(dim=-1).all():
            raise ValueError("Every sample needs a visit with at least one code.")
        return codes, present, visit

    @staticmethod
    def _last_visit(visit: torch.Tensor) -> torch.Tensor:
        """Index of each sample's last visit; empty positions may come before."""
        positions = torch.arange(visit.shape[1], device=visit.device)
        return torch.where(visit, positions, -1).amax(dim=1)

    def fit_diffusion(
        self,
        dataset: SampleDataset,
        epochs: int = 50,
        batch_size: int = 16,
        lr: float = 5e-4,
        seed: int | None = None,
    ) -> list[float]:
        """Trains the diffusion model (stage 1); the predictor is untouched.

        Each sample's last visit is a training visit, so a dataset with one
        sample per visit uses every visit once; only visits with every view
        are trained on, with their earlier visits as history. Prototypes are
        refit by k-means at the start of every epoch and after the last. The defaults are the
        authors' (AdamW with betas 0.9 and 0.9). Their code also keeps an
        exponential moving average of the weights with rate 0.9999; it is
        left out, since over a few thousand steps it barely leaves the
        initial weights.

        All randomness comes from a generator seeded with ``seed``, so a run
        is reproducible and leaves torch's global random state alone.

        Args:
            dataset: Training samples, processed like the model's dataset.
            epochs: Passes over ``dataset``.
            batch_size: Samples per step.
            lr: Learning rate.
            seed: Seed of the run; None draws one from torch's generator.

        Returns:
            The mean loss per training visit in each epoch.

        Raises:
            ValueError: If the arguments are invalid, ``dataset`` uses other
                vocabularies, or none of its last visits has every view.

        Examples:
            >>> losses = model.fit_diffusion(train_dataset, seed=0)  # doctest: +SKIP
        """
        if epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("epochs and batch_size must be at least 1, lr positive.")
        for key, embedding in zip(self.feature_keys, self.embeddings):
            processor = dataset.input_processors.get(key)
            if processor is None or processor.vocab_size() != embedding.num_embeddings:
                raise ValueError(f"dataset's {key!r} vocabulary is not the model's.")
        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, ()).item())
        generator = torch.Generator().manual_seed(seed)
        loader = get_dataloader(dataset, batch_size, shuffle=True, seed=seed)
        diffusion = self.diffusion
        diffusion.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            diffusion.parameters(), lr=lr, betas=(0.9, 0.9), weight_decay=0.0
        )
        losses = []
        try:
            for _ in range(epochs):
                self._fit_prototypes(dataset, batch_size, generator)
                total, count = 0.0, 0
                for batch in loader:
                    items = self._diffusion_items(batch)
                    if items is None:
                        continue
                    loss = diffusion.loss(*items, self.uncond_prob, generator)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(items[0])
                    count += len(items[0])
                if count == 0:
                    raise ValueError(
                        "No sample's last visit has every view; the diffusion "
                        "model trains on complete visits."
                    )
                losses.append(total / count)
            self._fit_prototypes(dataset, batch_size, generator)
        finally:
            diffusion.zero_grad(set_to_none=True)
            diffusion.requires_grad_(False)
        self.diffusion_fitted.fill_(True)
        return losses

    def _diffusion_items(
        self, batch: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]] | None:
        """Embeddings, history and code targets of the complete last visits."""
        codes, present, visit = self._views(batch)
        last = self._last_visit(visit)
        rows = torch.arange(len(last), device=last.device)
        complete = present[rows, last].all(dim=-1)
        if not complete.any():
            return None
        x = self.diffusion.encode(codes)
        history = self.diffusion.history(x, present)
        rows, last = rows[complete], last[complete]
        targets = [
            _multi_hot(c[rows, last], embedding.num_embeddings)[:, _SPECIAL_TOKENS:]
            for embedding, c in zip(self.embeddings, codes)
        ]
        return x[rows, last], history[rows, last], targets

    @torch.no_grad()
    def _fit_prototypes(
        self, dataset: SampleDataset, batch_size: int, generator: torch.Generator
    ) -> None:
        """k-means over each view's embeddings of the last visits that have it."""
        found: list[list[torch.Tensor]] = [[] for _ in self.feature_keys]
        for batch in get_dataloader(dataset, batch_size):
            codes, present, visit = self._views(batch)
            last = self._last_visit(visit)
            rows = torch.arange(len(last), device=last.device)
            x = self.diffusion.encode([c[rows, last].unsqueeze(1) for c in codes])
            for k, embeddings in enumerate(found):
                embeddings.append(x[:, 0, k][present[rows, last, k]].cpu())
        prototypes = self.diffusion.prototypes
        self.diffusion.prototypes = torch.stack(
            [_kmeans(torch.cat(e), prototypes.shape[1], generator) for e in found]
        ).to(prototypes)

    @torch.no_grad()
    def impute(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Every view of every visit, with the missing views filled in.

        Args:
            **kwargs: A batch with every view.

        Returns:
            Per view, a ``[batch, visits, vocab_size]`` multi-hot of codes,
            indexed like the view's processor: the observed codes, or the
            sampled ones where the view is missing. Padding visits, unknown
            codes and visits with no known code in any view are zero.

        Raises:
            RuntimeError: If :meth:`fit_diffusion` has not been called.

        Examples:
            >>> filled = model.impute(**batch)  # doctest: +SKIP
            >>> filled["drugs"].shape  # doctest: +SKIP
            torch.Size([6, 2, 4])
        """
        if not self.diffusion_fitted:
            raise RuntimeError("Call fit_diffusion before impute.")
        codes, present, _ = self._views(kwargs)
        filled = self._sampled(codes, present)
        return {
            key: torch.where(
                present[..., k, None], _multi_hot(c, embedding.num_embeddings), hot
            )
            for k, (key, embedding, c, hot) in enumerate(
                zip(self.feature_keys, self.embeddings, codes, filled)
            )
        }

    @torch.no_grad()
    def _sampled(
        self, codes: Sequence[torch.Tensor], present: torch.Tensor
    ) -> list[torch.Tensor]:
        """Multi-hot codes sampled for the missing views; zero elsewhere."""
        batch, visits, _ = present.shape
        filled = [
            torch.zeros(batch, visits, e.num_embeddings, device=self.device)
            for e in self.embeddings
        ]
        rows = present.any(dim=-1) & ~present.all(dim=-1)
        if not rows.any():
            return filled
        x = self.diffusion.encode(codes)
        history = self.diffusion.history(x, present)
        shape = (int(rows.sum()), *x.shape[2:])
        if self.training:
            noise = torch.randn(shape, device=x.device, dtype=x.dtype)
        else:
            cpu = [c.cpu().numpy() for c in codes]
            noise = torch.stack(
                [
                    torch.randn(
                        shape[1:],
                        generator=torch.Generator().manual_seed(_visit_seed(cpu, b, j)),
                    )
                    for b, j in rows.nonzero().tolist()
                ]
            ).to(x)
        h = self.diffusion.sample(
            x[rows],
            present[rows],
            history[rows],
            noise,
            self.sample_steps,
            self.guidance_scale,
        )
        missing = ~present[rows]
        for k, hot in enumerate(filled):
            decoded = self.diffusion.decode(h[:, k], k, self.decode_threshold)
            hot[rows] = decoded.to(hot) * missing[:, k, None]
        return filled

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Predicts from every view, filling missing ones in once fitted.

        Args:
            **kwargs: A batch with every view and, for the loss, the label.

        Returns:
            ``y_prob``, the weighted mixture of the view heads' predictions,
            and with the label also ``y_true`` and ``loss``: the view losses
            weighted by the view weights, plus the joint head's loss.
        """
        codes, present, visit = self._views(kwargs)
        filled = self._sampled(codes, present) if self.diffusion_fitted else None
        last = self._last_visit(visit)
        rows = torch.arange(len(last), device=last.device)
        patients = []
        for k, (embedding, encoder, c) in enumerate(
            zip(self.embeddings, self.encoders, codes)
        ):
            e = embedding(c).sum(dim=-2)
            if filled is not None:
                imputed = filled[k].to(embedding.weight) @ embedding.weight
                e = torch.where(present[..., k, None], e, imputed)
            h = encoder(self.dropout(e), src_key_padding_mask=~visit)
            patients.append(h[rows, last])

        processor = self.label_processor
        logits = [head(u) for head, u in zip(self.view_heads, patients)]
        probs = torch.stack([processor.activation(logit) for logit in logits])
        y_prob = (self.view_weights.view(-1, *[1] * (probs.dim() - 1)) * probs).sum(0)
        results = {"y_prob": y_prob}
        label_key = self.label_keys[0]
        if label_key in kwargs:
            y_true = kwargs[label_key].to(self.device)
            losses = torch.stack([processor.loss(logit, y_true) for logit in logits])
            joint_logit = self.joint_head(torch.cat(patients, dim=-1).detach())
            joint = processor.loss(joint_logit, y_true)
            results["loss"] = (self.view_weights * losses).sum() + joint
            results["y_true"] = y_true
            if self.training and torch.is_grad_enabled():
                self._reweight(losses.detach(), joint.detach())
        return results

    def _reweight(self, losses: torch.Tensor, joint: torch.Tensor) -> None:
        """One projected step on ``r . n`` with ``n`` on the simplex (Eq. 18)."""
        advantage = (joint - losses) / joint.clamp_min(torch.finfo(joint.dtype).tiny)
        weights = (self.view_weights - self.balance_weight * advantage).clamp_min(
            _MIN_VIEW_WEIGHT
        )
        self.view_weights = weights / weights.sum()
