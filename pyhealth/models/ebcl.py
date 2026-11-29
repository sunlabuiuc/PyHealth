import torch
from torch import nn
import torch.nn.functional as F
from pyhealth.models import BaseModel


class EBCL(BaseModel):

    def __init__(
        self,
        dataset,
        n_variable=370,
        n_cat_value=1,
        embed_size=32,
        seq_len=512,
        dim_feedforward=128,
        projection_dim=32,
        nhead=4,
        num_layers=2,
        dropout=0.5,
    ):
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

    def get_embedding(self, batch, categorical):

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

    def embed(self, batch):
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

    def encode(self, batch):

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
    
    def forward(self, **kwargs):

        patient_embedding = self.encode(kwargs["pre"])




    # Project pretrained representation
        pre_embeds = F.relu(self.pre_projection(patient_embedding))

        pre_embeds = F.dropout(pre_embeds,p=self.dropout,training=self.training
)

        # Binary classification
        logits = self.classifier(pre_embeds)     
        
        y_true = torch.as_tensor(kwargs["label"],dtype=torch.float32,device=logits.device,
        ).reshape(-1, 1)

        # Reuse PyHealth's loss function
        loss = self.label_processor.loss(logits, y_true)

        return {
            "loss": loss,
            "y_prob": self.label_processor.activation(logits),
            "y_true": y_true,
            "logit": logits,
        }



    def pretrain_forward(self, pre, post, patient_id=None):

        if len(pre) == 0 or len(post) == 0:
            raise ValueError("Pre and post batches cannot be empty")

        if len(pre) != len(post):
            raise ValueError("Pre and post batch sizes must match")

        if patient_id is not None:
            if len(patient_id) != len(pre):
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


