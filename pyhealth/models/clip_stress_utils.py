"""Label-free prompts and frozen text encoding for CLIPStress (Yang et al., 2025).

Contributor: Siqi Zhu (UIUC NetID: siqizhu4).
Paper: Contrastive Pretraining for Stress Detection with Multimodal Wearable
Sensor Data and Surveys (CHIL 2025).

Paper: https://proceedings.mlr.press/v287/yang25a.html

``FrozenTextEncoder`` (encoding raw descriptions on the fly, with a cache)
was added by Brian Zhao (bnzhao2), Wanting Mao (wmao8) and Aditya
Radhakrishnan (aditya63) for the PMData stress detection pipeline.
"""

import ast
import logging
import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import torch


def build_reference_stress_prompt(signal, survey, statistics: str = "reference"):
    """Author-code LifeSnaps template with the label explicitly excluded.

    ``statistics="reference"`` uses the nine rounded statistics of the public
    implementation. ``statistics="paper"`` uses the eleven statistics listed in
    the paper (Section 2.1.2), adding the 25th and 75th percentiles in the
    paper's order. Constant-channel skew/kurtosis produce the reference's
    ``nan`` text. Survey names refer to the original categorical fields, not
    ordinals. For the quantile-global experiment pass fold-normalized sensor
    values.

    Examples:
        >>> signal = np.arange(120, dtype=float).reshape(24, 5)
        >>> prompt = build_reference_stress_prompt(signal, {"gender": "FEMALE"})
        >>> prompt.startswith("steps:") and "gender: female" in prompt
        True
    """
    from scipy import stats

    if statistics not in ("reference", "paper"):
        raise ValueError("statistics must be reference or paper.")
    signal = np.asarray(signal, dtype=np.float64)
    if signal.shape != (24, 5) or not np.isfinite(signal).all():
        raise ValueError("Reference prompts require a finite (24, 5) window.")
    if any("stress" in key.lower() or key.lower() == "label" for key in survey):
        raise ValueError("Target fields must not enter prompts.")
    lines = []
    for column, name in enumerate(
        ("steps", "heart rate", "calories", "distance", "temperature")
    ):
        x = signal[:, column]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q25, q75 = np.percentile(x, [25, 75])
            values = {
                "mean": np.mean(x),
                "standard deviation": np.std(x),
                "min": np.min(x),
                "max": np.max(x),
                "25th percentile": q25,
                "median": np.median(x),
                "75th percentile": q75,
                "root mean squared": np.sqrt(np.mean(x**2)),
                "kurtosis": stats.kurtosis(x),
                "skewness": stats.skew(x),
                "interquartile range": stats.iqr(x),
            }
        if statistics == "reference":
            del values["25th percentile"], values["75th percentile"]
        lines.append(
            name
            + ": "
            + ", ".join(f"{key} is {round(value, 1)}" for key, value in values.items())
        )
    gender = survey.get("gender")
    if gender in ("MALE", "FEMALE"):
        lines.append(f"gender: {gender.lower()}")
    age = survey.get("age")
    if age in ("<30", ">=30"):
        lines.append("age: " + ("younger than 30" if age == "<30" else "older than 30"))
    bmi = {
        "<19": "less than 19",
        ">=25": "greater than 24",
        ">=30": "greater than 29",
    }.get(survey.get("bmi"))
    if bmi:
        lines.append("bmi: " + bmi)
    if isinstance(survey.get("step_goal_label"), str):
        lines.append("step goal: " + survey["step_goal_label"].lower())
    for trait in (
        "extraversion",
        "agreeableness",
        "conscientiousness",
        "stability",
        "intellect",
    ):
        value = survey.get(f"ipip_{trait}_category")
        if isinstance(value, str):
            lines.append(f"{trait}: {value.lower()}")
    activity = survey.get("activityType")
    if isinstance(activity, str):
        activities = ast.literal_eval(activity)
        lines.append("activity: " + ", ".join(item.lower() for item in activities))
    # The author's generated location is a list; its prompt branch checks str
    # and therefore omits it. Keep that template behavior for numeric parity.
    return "\n".join(lines)


def build_stress_prompt(
    signal: np.ndarray,
    channel_names: Sequence[str],
    survey: Mapping[str, str | float | int],
    target_keys: Sequence[str] = (),
) -> str:
    """Describe a wearable window using eleven statistics and survey predictors.

    Args:
        signal: Finite array shaped (time, channels), before padding. Generate
            descriptions in original units before fitting train-only scalers.
        channel_names: One descriptive name per sensor channel.
        survey: Explicitly selected predictor fields, never a complete sample.
        target_keys: Additional target/target-derived names to reject. Common
            stress label names are always rejected in both channels and surveys.

    Returns:
        A newline-separated description. Statistics use population moments;
        constant channels have zero skewness and excess kurtosis by convention.

    Raises:
        ValueError: For invalid windows, names, nonfinite values, or label fields.

    Examples:
        >>> prompt = build_stress_prompt(
        ...     np.array([[1.], [3.]]), ["steps"], {"age": 30})
        >>> "mean is 2" in prompt and "age: 30" in prompt
        True
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("signal must be a finite, nonempty (time, channels) array.")
    if len(channel_names) != x.shape[1] or len(set(channel_names)) != x.shape[1]:
        raise ValueError("Provide one unique channel name per signal column.")
    forbidden = {
        "label",
        "labels",
        "target",
        "stress",
        "stress_score",
        "stress_level",
        "stai_stress",
        "stai_stress_category",
        *[k.strip().casefold() for k in target_keys],
    }
    for key in [*channel_names, *survey]:
        if not isinstance(key, str) or not key.strip() or "\n" in key:
            raise ValueError("Feature names must be nonempty single-line strings.")
        if key.strip().casefold() in forbidden:
            raise ValueError(f"Target field {key!r} must not enter a prompt.")
    lines = []
    for index, name in enumerate(channel_names):
        values = x[:, index]
        mean = values.mean()
        std = values.std()
        centered = (values - mean) / std if std > 0 else np.zeros_like(values)
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        stats = {
            "mean": mean,
            "std": std,
            "min": values.min(),
            "max": values.max(),
            "25th percentile": q25,
            "median": median,
            "75th percentile": q75,
            "root mean square": np.sqrt(np.mean(values**2)),
            "kurtosis": np.mean(centered**4) - 3 if std > 0 else 0,
            "skewness": np.mean(centered**3),
            "IQR": q75 - q25,
        }
        lines.append(
            name
            + ": "
            + ", ".join(f"{stat} is {value:.6g}" for stat, value in stats.items())
        )
    for key, value in survey.items():
        if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
            raise ValueError(f"Survey value {key!r} must be finite.")
        if not isinstance(value, (str, int, float, np.number)) or "\n" in str(value):
            raise ValueError("Survey values must be single-line strings or numbers.")
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def encode_stress_prompts(
    prompts: Sequence[str],
    model_name: str = "bert-base-uncased",
    batch_size: int = 32,
    device: str = "cpu",
    max_length: int = 512,
    local_files_only: bool = False,
    truncation: str = "warn",
    pooling: str = "reference_mean",
    micro_batch_size: int | None = None,
) -> torch.Tensor:
    """Cache mean-pooled embeddings from a frozen pretrained text model.

    Args:
        prompts: Nonempty sequence of feature-only descriptions.
        model_name: Hugging Face model identifier or local model directory.
        batch_size: Number of descriptions encoded at once.
        device: Torch device for the text encoder.
        max_length: Token truncation limit, including special tokens.
        local_files_only: Require already downloaded model/tokenizer assets.
        truncation: ``warn`` reports descriptions exceeding max_length;
            ``error`` rejects them before loading encoder weights; ``chunk``
            encodes nonoverlapping windows and pools all their valid tokens.
            Chunking preserves feature coverage but changes the text context
            relative to encoding a single truncated sequence.
        pooling: reference_mean averages every position including padding,
            matching the author encoder. masked_mean excludes padding and is
            an explicit alternative, required for chunk mode.
        micro_batch_size: Optional memory bound for encoder forward passes.
            Padding is still determined by batch_size, preserving the reference
            pooling semantics when a logical batch is processed in pieces.

    Returns:
        CPU tensor shaped (number of prompts, language model hidden width).
        Model dropout and gradients are off. Reference pooling depends on the
        encoding batch's padded length; record batch size and sample order.

    Raises:
        ValueError: If prompts or batching parameters are invalid.

    Examples:
        >>> # Explicitly downloads model weights if they are not cached.
        >>> vectors = encode_stress_prompts(["steps: mean is 12"])  # doctest: +SKIP
        >>> vectors.shape  # doctest: +SKIP
        torch.Size([1, 768])
    """
    if (
        isinstance(prompts, str)
        or not prompts
        or any(not isinstance(p, str) or not p.strip() for p in prompts)
    ):
        raise ValueError("prompts must be a nonempty sequence of nonempty strings.")
    if batch_size <= 0 or max_length < 2:
        raise ValueError("batch_size must be positive and max_length at least 2.")
    if micro_batch_size is not None and micro_batch_size < 1:
        raise ValueError("micro_batch_size must be positive.")
    if truncation not in ("warn", "error", "chunk"):
        raise ValueError("truncation must be warn, error, or chunk.")
    if pooling not in ("reference_mean", "masked_mean"):
        raise ValueError("pooling must be reference_mean or masked_mean.")
    if truncation == "chunk" and pooling != "masked_mean":
        raise ValueError(
            "chunk requires masked_mean pooling; it is not reference encoding."
        )
    # Import and download only when this explicit preprocessing helper is called.
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, local_files_only=local_files_only
    )
    truncated = 0
    longest = 0
    for start in range(0, len(prompts), batch_size):
        lengths = tokenizer(
            list(prompts[start : start + batch_size]),
            truncation=False,
            padding=False,
            return_length=True,
            verbose=False,
        )["length"]
        truncated += sum(length > max_length for length in lengths)
        longest = max(longest, max(lengths))
    if truncated and truncation != "chunk":
        message = (
            f"{truncated} of {len(prompts)} prompts exceed max_length={max_length} "
            f"(longest: {longest} tokens). Truncation can omit survey fields; "
            "shorten descriptions or review feature coverage before training."
        )
        if truncation == "error":
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=2)
    encoder = AutoModel.from_pretrained(
        model_name, local_files_only=local_files_only
    ).to(device)
    encoder.eval().requires_grad_(False)
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            descriptions = list(prompts[start : start + batch_size])
            extra = {"return_overflowing_tokens": True} if truncation == "chunk" else {}
            tokens = tokenizer(
                descriptions,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                **extra,
            )
            if truncation == "chunk":
                mapping = tokens.pop("overflow_to_sample_mapping").to(device)
                order = tokens["attention_mask"].sum(1).argsort(descending=True)
                tokens = {key: value[order] for key, value in tokens.items()}
                mapping = mapping[order.to(device)]
                sums = None
                counts = torch.zeros(len(descriptions), 1, device=device)
                for offset in range(0, len(mapping), batch_size):
                    chunk = {
                        key: value[offset : offset + batch_size].to(device)
                        for key, value in tokens.items()
                    }
                    # Short overflow windows need not carry 512 padded positions.
                    columns = chunk["attention_mask"].bool().any(0).nonzero().flatten()
                    first, last = int(columns[0]), int(columns[-1]) + 1
                    chunk = {key: value[:, first:last] for key, value in chunk.items()}
                    hidden = encoder(**chunk).last_hidden_state
                    mask = chunk["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    if sums is None:
                        sums = hidden.new_zeros(len(descriptions), hidden.shape[-1])
                    indices = mapping[offset : offset + batch_size]
                    sums.index_add_(0, indices, (hidden * mask).sum(1))
                    counts.index_add_(0, indices, mask.sum(1).to(counts.dtype))
                embeddings.append((sums / counts.clamp_min(1)).cpu())
                logging.getLogger(__name__).debug(
                    "Encoded %d/%d prompts",
                    min(start + batch_size, len(prompts)),
                    len(prompts),
                )
                continue
            step = micro_batch_size or batch_size
            for offset in range(0, len(descriptions), step):
                piece = {
                    key: value[offset : offset + step].to(device)
                    for key, value in tokens.items()
                }
                hidden = encoder(**piece).last_hidden_state
                mask = piece["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (
                    hidden.mean(1)
                    if pooling == "reference_mean"
                    else (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                )
                embeddings.append(pooled.cpu())
    return torch.cat(embeddings)


class FrozenTextEncoder:
    """Frozen text encoder for raw descriptions, with a per-text cache.

    Lets :class:`~pyhealth.models.CLIPStress` take a task's ``"raw"`` text
    field directly instead of a precomputed ``text_embedding`` tensor. Each
    distinct text is encoded once with gradients off and its token states
    averaged over the attention mask (``masked_mean`` pooling of
    :func:`encode_stress_prompts`); later calls reuse the cached vector.

    The encoder is a plain object, not an ``nn.Module``: a model that holds
    it does not train it, count its parameters or save it in checkpoints.

    Args:
        model_name: Hugging Face model identifier or local model directory.
            Defaults to ``"bert-base-uncased"``, as in the paper.
        max_length: Token truncation limit, including special tokens.
        batch_size: Number of new texts encoded per forward pass.
        local_files_only: Require already downloaded model/tokenizer assets.

    Attributes:
        embedding_dim: Width of the returned embeddings.

    Examples:
        >>> encoder = FrozenTextEncoder()  # doctest: +SKIP
        >>> encoder(["steps: mean is 12"], torch.device("cpu")).shape  # doctest: +SKIP
        torch.Size([1, 768])
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 512,
        batch_size: int = 64,
        local_files_only: bool = False,
    ) -> None:
        if batch_size <= 0 or max_length < 2:
            raise ValueError("batch_size must be positive and max_length at least 2.")
        # Import and download only when an encoder is explicitly created.
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model.eval().requires_grad_(False)
        self.embedding_dim: int = self.model.config.hidden_size
        self.max_length = max_length
        self.batch_size = batch_size
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __call__(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        """Embeds texts, encoding only those not seen before.

        Args:
            texts: Nonempty descriptions.
            device: Device to run the encoder on and to return embeddings on.

        Returns:
            A float tensor shaped ``(len(texts), embedding_dim)``.

        Raises:
            ValueError: If ``texts`` is empty or holds a non-string.
        """
        if isinstance(texts, str) or not texts:
            raise ValueError("texts must be a nonempty sequence of strings.")
        if any(not isinstance(t, str) for t in texts):
            raise ValueError("texts must be a nonempty sequence of strings.")
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            self.model.to(device)
            for start in range(0, len(missing), self.batch_size):
                chunk = missing[start : start + self.batch_size]
                tokens = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(device)
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                for text, vector in zip(chunk, pooled.float().cpu()):
                    self._cache[text] = vector
        return torch.stack([self._cache[t] for t in texts]).to(device)
