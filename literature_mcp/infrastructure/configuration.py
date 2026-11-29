from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from literature_mcp.application.settings import Settings


def default_data_dir(project_root: Path) -> Path:
    if os.name == "nt":
        data_dir = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "software-literature-mcp"
    else:
        data_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "software-literature-mcp"

    bundled_db = project_root / "data" / "index.sqlite3"
    user_db = data_dir / "index.sqlite3"
    if bundled_db.is_file() and not user_db.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{user_db.name}.", suffix=".tmp", dir=data_dir
        )
        os.close(descriptor)
        temporary_db = Path(temporary_name)
        try:
            shutil.copy2(bundled_db, temporary_db)
            try:
                temporary_db.replace(user_db)
            except OSError:
                if not user_db.is_file():
                    raise
        finally:
            temporary_db.unlink(missing_ok=True)
    return data_dir


def load_settings(project_root: Path) -> Settings:
    bundled_index_exists = (project_root / "data" / "index.sqlite3").is_file()
    base_url_override = os.environ.get("EMBEDDING_BASE_URL")
    provider = os.environ.get(
        "EMBEDDING_PROVIDER",
        "local" if bundled_index_exists and not base_url_override else "openai-compatible",
    ).lower()
    base_url = (
        base_url_override
        or ("local" if provider == "local" else "https://opencode.ai/inference/openai/v1")
    ).rstrip("/")
    embedding_url = os.environ.get("EMBEDDING_URL", f"{base_url}/embeddings")
    model = os.environ.get(
        "EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5" if provider == "local" else "text-embedding-3-small",
    )
    try:
        extra_params = json.loads(os.environ.get("EMBEDDING_EXTRA_PARAMS", "{}"))
    except json.JSONDecodeError as error:
        raise ValueError("EMBEDDING_EXTRA_PARAMS must be a JSON object.") from error
    if not isinstance(extra_params, dict):
        raise ValueError("EMBEDDING_EXTRA_PARAMS must be a JSON object.")

    price = float(
        os.environ.get(
            "EMBEDDING_PRICE_PER_MILLION_TOKENS",
            "0" if provider == "local" else "0.02",
        )
    )
    batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", "32"))
    if not math.isfinite(price) or price < 0:
        raise ValueError("EMBEDDING_PRICE_PER_MILLION_TOKENS must be finite and non-negative.")
    if batch_size < 1:
        raise ValueError("EMBEDDING_BATCH_SIZE must be positive.")

    data_directory = (
        Path(os.environ["LITERATURE_DATA_DIRECTORY"]).expanduser().resolve()
        if os.environ.get("LITERATURE_DATA_DIRECTORY")
        else default_data_dir(project_root).resolve()
    )
    books_directory = Path(
        os.environ.get("BOOKS_DIRECTORY", str(Path.home() / "Books"))
    ).expanduser().resolve()
    return Settings(
        books_directory=books_directory,
        data_directory=data_directory,
        embedding_provider=provider,
        embedding_base_url=base_url,
        embedding_url=embedding_url,
        embedding_model=model,
        embedding_api_key_header=os.environ.get("EMBEDDING_API_KEY_HEADER", "Authorization"),
        embedding_api_key_prefix=os.environ.get("EMBEDDING_API_KEY_PREFIX", "Bearer "),
        embedding_extra_params=extra_params,
        embedding_price_per_million_tokens=price,
        embedding_price_source=os.environ.get(
            "EMBEDDING_PRICE_SOURCE",
            "local FastEmbed (no API charge)"
            if provider == "local"
            else "https://opencode.ai/docs/console/models#embedding-pricing",
        ),
        embedding_batch_size=batch_size,
    )
