"""Cancer classification using a pretrained BulkRNABert encoder.

The classifier preserves the checkpoint's expression/gene embeddings and all
four attention blocks. Attention is evaluated using PyTorch SDPA instead of
materializing the complete attention matrix. No masking or padding is used:
every input contains all genes in the checkpoint's reference order.
"""

from contextlib import nullcontext
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .base_model import BaseModel

MODEL_ID = "InstaDeepAI/BulkRNABert"


def efficient_attention(
    self: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    attention_weight_bias: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute full, unmasked attention with the original learned projections.

    CUDA is restricted to fused SDPA kernels so that an unsupported kernel
    fails instead of silently allocating a quadratic attention matrix.
    The CPU path is intended for short synthetic tests only.

    Example:
        >>> import torch
        >>> from torch import nn
        >>> from types import SimpleNamespace
        >>> attention = SimpleNamespace(
        ...     w_q=nn.Linear(8, 8),
        ...     w_k=nn.Linear(8, 8),
        ...     w_v=nn.Linear(8, 8),
        ...     output=nn.Linear(8, 8),
        ...     num_heads=2,
        ...     key_size=4,
        ...     value_size=4,
        ... )
        >>> x = torch.randn(1, 4, 8)
        >>> output = efficient_attention(attention, x, x, x)
        >>> output["embeddings"].shape
        torch.Size([1, 4, 8])
    """
    if attention_mask is not None or attention_weight_bias is not None:
        raise ValueError("This classifier supports complete, unmasked profiles only.")
    q = self.w_q(query).unflatten(-1, (self.num_heads, self.key_size))
    k = self.w_k(key).unflatten(-1, (self.num_heads, self.key_size))
    v = self.w_v(value).unflatten(-1, (self.num_heads, self.value_size))
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    kernel = (
        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        if q.is_cuda
        else nullcontext()
    )
    with kernel:
        result = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    result = result.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
    return {"embeddings": self.output(result)}


class BulkRNABertClassifier(BaseModel):
    """Classify cancer types from ordered, binned RNA-seq gene expressions.
    The SDPA attention replacement uses zero attention dropout and
    default scaling. Numerical equivalence is tested against a synthetic
    reference attention calculation. Parity with the original pretrained
    checkpoint attention has not been independently validated, and its
    original training-time attention dropout has not been verified.

    Args:
        dataset: PyHealth sample dataset with ``input_ids`` and ``cancer_type``.
        finetune_mode: ``last_block``, ``full``, or ``frozen`` (head only).
        revision: Reviewed Hugging Face checkpoint commit. Loading the
            pretrained encoder executes remote repository code, so only
            trusted and reviewed commit revisions should be used.
        encoder: Optional compatible encoder for offline synthetic tests.
        hidden_dim: Width of the downstream classification head.

    Example:
        Given a prepared PyHealth sample dataset:

        >>> from pyhealth.models import BulkRNABertClassifier
        >>> model = BulkRNABertClassifier(
        ...     dataset, finetune_mode="last_block"
        ... ) # doctest: +SKIP
    """

    def __init__(
        self,
        dataset,
        finetune_mode: str = "last_block",
        revision: str = "4ee84d56647299e0b0143a6f1b91d9905209f6df",
        encoder: nn.Module | None = None,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__(dataset)
        if finetune_mode not in {"last_block", "full", "frozen"}:
            raise ValueError(f"Unknown fine-tuning mode: {finetune_mode}")
        if encoder is None:
            from transformers import AutoModel

            encoder = AutoModel.from_pretrained(
                MODEL_ID, revision=revision, trust_remote_code=True
            )
        self.encoder = encoder
        self.finetune_mode = finetune_mode
        self.n_genes = encoder.config.n_genes
        self.n_bins = encoder.config.n_expressions_bins
        if len(encoder.transformer_layers) != 4:
            raise ValueError("Expected the four-block BulkRNABert architecture.")
        for block in encoder.transformer_layers:
            block.mha.forward = MethodType(efficient_attention, block.mha)
        self.encoder.requires_grad_(finetune_mode == "full")
        if finetune_mode == "last_block":
            self.encoder.transformer_layers[-1].requires_grad_(True)
        # The masked-language-model head is not used for classification.
        self.encoder.lm_head.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Linear(encoder.config.embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.label_processor.output_size()),
        )
        self.train(True)

    def train(self, mode: bool = True) -> "BulkRNABertClassifier":
        """Keep the frozen encoder prefix in evaluation mode during training."""
        super().train(mode)
        if self.finetune_mode != "full":
            self.encoder.eval()
            if mode and self.finetune_mode == "last_block":
                self.encoder.transformer_layers[-1].train(True)
        return self

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Combine the original expression and positional gene embeddings."""
        x = self.encoder.expression_embedding_layer(ids)
        if self.encoder.config.use_gene_embedding:
            genes = torch.arange(self.n_genes, device=ids.device)
            genes = self.encoder.gene_embedding_layer(genes)
            if self.encoder.config.project_gene_embedding:
                genes = self.encoder.fc_gene_embedding(genes)
            x = x + genes
        return x

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run all four blocks and pool the final gene representations."""
        if input_ids.ndim != 2 or input_ids.shape[1] != self.n_genes:
            raise ValueError(f"Expected [batch, {self.n_genes}] input IDs.")
        ids = input_ids.to(device=self.device, dtype=torch.long)
        if self.finetune_mode == "full":
            x = self._embed(ids)
            for block in self.encoder.transformer_layers:
                x = block(x)["embeddings"]
        else:
            with torch.no_grad():
                x = self._embed(ids)
                prefix = 3 if self.finetune_mode == "last_block" else 4
                for block in self.encoder.transformer_layers[:prefix]:
                    x = block(x)["embeddings"]
            if self.finetune_mode == "last_block":
                x = self.encoder.transformer_layers[-1](x)["embeddings"]
        return x.float().mean(dim=1)

    def forward(self, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return PyHealth-compatible logits, probabilities and optional loss."""
        logits = self.head(self.encode(kwargs["input_ids"]))
        out = {"logit": logits, "y_prob": logits.float().softmax(dim=-1)}
        if "cancer_type" in kwargs:
            target = kwargs["cancer_type"].to(self.device).long().reshape(-1)
            out.update(y_true=target, loss=F.cross_entropy(logits.float(), target))
        return out
