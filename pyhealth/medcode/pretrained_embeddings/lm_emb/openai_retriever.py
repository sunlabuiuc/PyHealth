import json
import os

import requests


def embedding_retrieve(
    term: str,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> list[float]:
    """Retrieve a text embedding vector from the OpenAI Embeddings API.

    Args:
        term: Input text string to embed.
        api_key: Optional OpenAI API key. Falls back to the ``OPENAI_API_KEY``
            environment variable when omitted.
        timeout: HTTP request timeout in seconds. Default is 30.0.

    Returns:
        The embedding vector as a list of floats.

    Raises:
        RuntimeError: If neither ``api_key`` nor ``OPENAI_API_KEY`` is set.
        requests.HTTPError: If the OpenAI API returns an error status.

    Examples:
        >>> from pyhealth.medcode.pretrained_embeddings.lm_emb.openai_retriever import (
        ...     embedding_retrieve,
        ... )
        >>> embedding_retrieve("hypertension")  # doctest: +SKIP
    """
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set and no api_key was provided."
        )

    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    payload = {
        "input": term,
        "model": "text-embedding-ada-002",
    }

    response = requests.post(
        url, headers=headers, data=json.dumps(payload), timeout=timeout
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]