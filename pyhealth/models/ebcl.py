"""Implementation of EBCL for event-centered clinical time series.

Contributors:
    Benjamin Bachrach (bbachrach3@gatech.edu)
    Kanzah Jamil (kjamil3@gatech.edu)

Paper:
    Event-Based Contrastive Learning for Medical Time Series.
    https://arxiv.org/abs/2312.10308
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel


class EBCL(BaseModel):
    """Event-Based Contrastive Learning (EBCL).

    EBCL learns representations of longitudinal clinical observations
    surrounding a clinical event. A shared Transformer encoder with
    attention pooling encodes observations before and after the event.
    Separate projection layers map these representations into a shared
    contrastive embedding space.

    During pretraining, a symmetric contrastive loss encourages matching
    pre-event and post-event representations to be similar while
    distinguishing representations from other events.

    During supervised fine-tuning, pre-event observations are used
    for binary outcome prediction.
    
    Paper:
        Oufattole et al. Event-Based Contrastive Learning for
        Medical Time Series. Machine Learning for Healthcare, 2024.
        https://arxiv.org/abs/2312.10308
    
    Args:
        dataset: PyHealth sample dataset with a binary output schema.
        n_variable: Number of distinct clinical variable identifiers.
            Defaults to 370.
        n_cat_value: Number of distinct categorical value identifiers.
            Defaults to 1.
        embed_size: Observation embedding dimension. Defaults to 32.
        seq_len: Maximum observation sequence length. Defaults to 512.
        dim_feedforward: Transformer feedforward dimension.
            Defaults to 128.
        projection_dim: Contrastive projection dimension.
            Defaults to 32.
        nhead: Number of Transformer attention heads. Defaults to 4.
        num_layers: Number of Transformer encoder layers. Defaults to 2.
        dropout: Dropout probability. Defaults to 0.5.

    Note:
        Supervised forward passes require pre-event observations
        and a binary label under the key "label". Contrastive
        pretraining is performed through pretrain_forward().


    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import EBCL
        >>> pre = [
        ...     {
        ...         "cont": {
        ...             "date": [-3.0, -1.0],
        ...             "variable": [0, 1],
        ...             "value": [80.0, 37.2],
        ...         },
        ...         "cat": {"date": [], "variable": [], "value": []},
        ...     },
        ...     {
        ...         "cont": {
        ...             "date": [-4.0, -1.0],
        ...             "variable": [0, 1],
        ...             "value": [110.0, 38.5],
        ...         },
        ...         "cat": {"date": [], "variable": [], "value": []},
        ...     },
        ... ]
        >>> samples = [
        ...     {"patient_id": "1", "record_id": "1",
        ...      "pre": pre[0], "label": 0},
        ...     {"patient_id": "2", "record_id": "2",
        ...      "pre": pre[1], "label": 1},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"pre": "raw"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = EBCL(dataset=dataset, n_variable=2)
        >>> output = model(pre=pre, label=[0, 1])
        >>> output["y_prob"].shape
        torch.Size([2, 1])    
    """

    def __init__(
        self,
        dataset: SampleDataset,
        n_variable: int=370,
        n_cat_value: int=1,
        embed_size: int=32,
        seq_len: int=512,
        dim_feedforward: int=128,
        projection_dim: int=32,
        nhead: int=4,
        num_layers: int=2,
        dropout: float=0.5,
    ) -> None:
        super().__init__(dataset=dataset)

        self.seq_len = seq_len
        self.pre_projection = nn.Linear(embed_size, projection_dim)
        self.post_projection = nn.Linear(embed_size, projection_dim)
        self.t = nn.Linear(1, 1)
        self.dropout = dropout

        # 1. Observation embedding layers
        self.date_embedder = nn.Linear(1, embed_size)
        self.cont_value_embedder = nn.Linear(1, embed_size)

        self.cat_value_embedder = nn.Embedding(
            n_cat_value, embed_size
        )

        self.variable_embedder = nn.Embedding(
            n_variable, embed_size
        )

        # 2. Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # 3. Feed-forward attention aggregation
        self.attention = nn.Linear(embed_size, 1)

        # 4. Binary LOS classification
        self.classifier = nn.Linear(projection_dim, 1)

    def get_embedding(self, batch: dict[str, Any], categorical: bool
    ) -> torch.Tensor:
        """Embed continuous or categorical clinical observations.

        Combines relative time, variable identity, and observed value
        embeddings through element-wise addition.

        Args:
            batch: Observation dictionary containing "date",
                "variable", and "value" sequences of equal length.
            categorical: Whether the observations contain categorical
                rather than continuous values.

        Returns:
            Observation embeddings of shape
            (num_observations, embed_size).
        """

        device = self.variable_embedder.weight.device

        date = torch.as_tensor(
            batch["date"], dtype=torch.float32, device=device
        )

        variable = torch.as_tensor(
            batch["variable"], dtype=torch.long, device=device
        )

        date_emb = self.date_embedder(date.unsqueeze(-1))
        var_emb = self.variable_embedder(variable)

        if categorical:
            value = torch.as_tensor(
                batch["value"], dtype=torch.long, device=device
            )
            val_emb = self.cat_value_embedder(value)
        else:
            value = torch.as_tensor(
                batch["value"], dtype=torch.float32, device=device
            )
            val_emb = self.cont_value_embedder(
                value.unsqueeze(-1)
            )

        # Combine time, variable and value embeddings
        embedding = date_emb + var_emb + val_emb

        return embedding

    def embed(self, batch: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed and pad a batch of clinical observation sequences.

        Args:
            batch: List of observation dictionaries, each containing
                "cont" and "cat" observation groups.

        Returns:
            A tuple containing:
                - Padded embeddings of shape
                  (batch_size, max_length, embed_size).
                - Boolean padding mask of shape
                  (batch_size, max_length), where True indicates padding.

        Raises:
            ValueError: If the batch is empty, an observation sequence
                is empty, or a sequence exceeds the maximum length.
        """
        
        if len(batch) == 0:
            raise ValueError("Observation batch cannot be empty")

        sequences = []

        for patient in batch:

            cont_emb = self.get_embedding(
                patient["cont"], categorical=False
            )

            cat_emb = self.get_embedding(
                patient["cat"], categorical=True
            )

            embedding = torch.cat(
                [cont_emb, cat_emb], dim=0
            )

            sequences.append(embedding)

        lengths = torch.tensor(
            [len(x) for x in sequences],
            device=sequences[0].device,
        )

        if (lengths == 0).any():
            raise ValueError("Empty observation sequence")

        if (lengths > self.seq_len).any():
            raise ValueError("Sequence exceeds maximum length")

        src = nn.utils.rnn.pad_sequence(
            sequences, batch_first=True
        )

        # True indicates a padded observation
        padding_mask = (
            torch.arange(src.shape[1], device=src.device)
            >= lengths.unsqueeze(1)
        )

        return src, padding_mask

    def encode(self, batch: list[dict[str, Any]]) -> torch.Tensor:
        """Encode clinical observation sequences into fixed-size vectors.

        Applies a Transformer encoder followed by attention pooling.
        Padded observations are excluded from attention aggregation.

        Args:
            batch: List of observation dictionaries containing
                continuous and categorical observation groups.

        Returns:
            Patient representations of shape (batch_size, embed_size).
        """

    # Embed observations
        src, padding_mask = self.embed(batch)

        # Transformer encoding
        encoded = self.encoder(
            src,
            src_key_padding_mask=padding_mask,
        )

        # Feed-forward attention aggregation
        scores = torch.tanh(
            self.attention(encoded)
        ).squeeze(-1)

        scores = scores.masked_fill(
            padding_mask, float("-inf")
        )

        weights = torch.softmax(scores, dim=1)

        patient_embedding = torch.sum(
            encoded * weights.unsqueeze(-1),
            dim=1,
        )
        
        return patient_embedding
    
    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Perform supervised binary outcome prediction.

        Encodes pre-event observations and applies the pretrained
        projection layer followed by activation, dropout, and
        binary classification.

        Args:
            **kwargs: Batch containing "pre" observation sequences
                and binary targets under the key "label".

        Returns:
            Dictionary containing:
                - loss: Scalar supervised classification loss.
                - y_prob: Predicted probabilities.
                - y_true: Ground-truth binary labels.
                - logit: Raw classification logits.

            Predictions, labels, and logits have shape (batch_size, 1).
        """
         
        patient_embedding = self.encode(kwargs["pre"])




    # Project pretrained representation
        pre_embeds = F.relu(self.pre_projection(patient_embedding))

        pre_embeds = F.dropout(pre_embeds,p=self.dropout,training=self.training
)

        # Binary classification
        logits = self.classifier(pre_embeds)     
        
        results = {
            "y_prob": self.label_processor.activation(logits),
            "logit": logits,
        }
        # Inference batches may come without labels; loss needs them.
        if "label" in kwargs:
            y_true = torch.as_tensor(
                kwargs["label"], dtype=torch.float32, device=logits.device
            ).reshape(-1, 1)
            # Reuse PyHealth's loss function
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        return results



    def pretrain_forward(
            self, 
            pre: list[dict[str, Any]], 
            post: list[dict[str, Any]],
            patient_id: list[str | int] | None = None
        ) -> dict[str, torch.Tensor]:
        """Perform event-based contrastive pretraining.

        Encodes paired pre-event and post-event observations,
        projects them into a shared embedding space, and computes
        a symmetric contrastive loss using scaled cosine similarity.

        Args:
            pre: List of pre-event observation dictionaries.
            post: List of corresponding post-event observation
                dictionaries in the same order as pre.
            patient_id: Optional patient identifiers used to exclude
                same-patient events from negative pairs.

        Returns:
            Dictionary containing:
                - loss: Scalar symmetric contrastive loss.
                - pre_normalized: L2-normalized pre-event projections.
                - post_normalized: L2-normalized post-event projections.
                - logits: Scaled similarity matrix with optional masking.
                - similarity: Unmasked cosine similarity matrix.

            Normalized projections have shape
            (batch_size, projection_dim). Similarity and logits
            have shape (batch_size, batch_size).

        Raises:
            ValueError: If either batch is empty, batch sizes differ,
                or the number of patient identifiers does not match
                the batch size.
        """

        if len(pre) == 0 or len(post) == 0:
            raise ValueError("Pre and post batches cannot be empty")

        if len(pre) != len(post):
            raise ValueError("Pre and post batch sizes must match")

        if patient_id is not None and len(patient_id) != len(pre):
            raise ValueError("Expected one patient ID per event")
       
       
        pre_encoded = self.encode(pre)
        post_encoded = self.encode(post)

        pre_projected = self.pre_projection(pre_encoded)
        post_projected = self.post_projection(post_encoded)

        pre_normalized = F.normalize(pre_projected, p=2, dim=1)
        post_normalized = F.normalize(post_projected, p=2, dim=1)
        
        similarity = post_normalized @ pre_normalized.T

        logits = similarity * torch.exp(self.t.weight)

        #Optional same-patient masking

        if patient_id is not None:
            same_patient = torch.tensor(
            [[a == b for b in patient_id] for a in patient_id],
            dtype=torch.bool, device=logits.device)

            diagonal = torch.eye(logits.shape[0], dtype=torch.bool,
            device=logits.device)

            mask = same_patient & ~diagonal

            logits = logits.masked_fill(mask, float("-inf"))


        labels = torch.arange(logits.shape[0], device=logits.device)

        loss_post = F.cross_entropy(logits, labels)
        loss_pre = F.cross_entropy(logits.T, labels)

        loss = (loss_pre + loss_post) / 2
        
        return {
    "loss": loss,
    "pre_normalized": pre_normalized,
    "post_normalized": post_normalized,
    "logits": logits,
    "similarity": similarity   
}


