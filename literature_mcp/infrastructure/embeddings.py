from __future__ import annotations

import email.utils
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from literature_mcp.application.ports import EmbeddingProvider
from literature_mcp.application.settings import Settings


def normalize_vector(values: list[float]) -> bytes:
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise RuntimeError("Embedding API returned an invalid vector.")
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise RuntimeError("Embedding API returned a zero vector.")
    vector /= norm
    return vector.tobytes()


def retry_delay(retry_after: str | None, attempt: int) -> float:
    if retry_after:
        try:
            return min(max(float(retry_after), 0), 60)
        except ValueError:
            try:
                target = email.utils.parsedate_to_datetime(retry_after)
                return min(max((target - datetime.now(timezone.utc)).total_seconds(), 0), 60)
            except (TypeError, ValueError):
                pass
    return min(2**attempt, 30)


def embedding_api_key(settings: Settings) -> str | None:
    for name in ("EMBEDDING_API_KEY", "OPENCODE_API_KEY", "OPENAI_API_KEY"):
        env_key = os.environ.get(name)
        if env_key and env_key.strip():
            return env_key.strip()

    provider = os.environ.get(
        "OPENCODE_AUTH_PROVIDER",
        "opencode" if "opencode.ai" in settings.embedding_base_url else "",
    )
    if not provider:
        return None
    auth_paths = (
        [Path(os.environ["OPENCODE_AUTH_FILE"]).expanduser()]
        if os.environ.get("OPENCODE_AUTH_FILE")
        else [
            Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
            / "opencode"
            / "auth.json",
            Path.home() / ".local" / "share" / "opencode" / "auth.json",
        ]
    )
    for auth_path in auth_paths:
        try:
            auth = json.loads(auth_path.read_text(encoding="utf-8"))
            record = auth.get(provider, {})
            key = record.get("key") if isinstance(record, dict) else None
            if isinstance(key, str) and key.strip():
                return key.strip()
        except (OSError, json.JSONDecodeError):
            continue
    return None


class LocalFastEmbedProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any | None = None

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.settings.embedding_model)
        vectors = [vector.tolist() for vector in self._model.embed(texts)]
        return vectors, 0


class OpenAICompatibleEmbeddingProvider:
    RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        key = embedding_api_key(self.settings)
        if not key:
            raise RuntimeError(
                "No embedding API key found. Set EMBEDDING_API_KEY, or configure the OpenCode provider credential."
            )
        payload = json.dumps(
            {
                **self.settings.embedding_extra_params,
                "model": self.settings.embedding_model,
                "input": texts,
                "encoding_format": "float",
            }
        ).encode("utf-8")
        for attempt in range(self.settings.max_embedding_retries):
            request = urllib.request.Request(
                self.settings.embedding_url,
                data=payload,
                headers={
                    self.settings.embedding_api_key_header: (
                        f"{self.settings.embedding_api_key_prefix}{key}"
                    ),
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = json.loads(response.read())
                data = body["data"]
                ordered = (
                    sorted(data, key=lambda row: row["index"])
                    if all("index" in row for row in data)
                    else data
                )
                vectors = [row["embedding"] for row in ordered]
                if len(vectors) != len(texts):
                    raise RuntimeError("Embedding API returned an incomplete batch.")
                return vectors, int(body.get("usage", {}).get("prompt_tokens", 0))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:500]
                if (
                    error.code not in self.RETRYABLE_STATUS_CODES
                    or attempt + 1 == self.settings.max_embedding_retries
                ):
                    raise RuntimeError(
                        f"Embedding request failed (HTTP {error.code}): {detail}"
                    ) from None
                delay = retry_delay(error.headers.get("Retry-After"), attempt)
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt + 1 == self.settings.max_embedding_retries:
                    raise RuntimeError(f"Embedding request failed: {error}") from None
                delay = min(2**attempt, 30)
            time.sleep(delay)
        raise RuntimeError("Embedding request exhausted retries.")


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "local":
        return LocalFastEmbedProvider(settings)
    if settings.embedding_provider == "openai-compatible":
        return OpenAICompatibleEmbeddingProvider(settings)
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
