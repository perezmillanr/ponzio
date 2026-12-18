# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration, model routing, and secure secret management."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

logger = logging.getLogger(__name__)

AgentRole = Literal["coordinator", "scout", "summarizer", "strategist"]

_DEFAULT_FLASH_MODEL = "gemini-3.8-flash"
_DEFAULT_PRO_MODEL = "gemini-3.1-pro-preview"

MAX_STARTING_XI_PLAYERS = 11
MAX_FOREIGN_PLAYERS_ALLOWED = 5
SUPPORTED_FORMATIONS: dict[str, dict[str, tuple[int, int]]] = {
    "4-3-1-2": {"GK": (1, 1), "DEF": (4, 4), "MID": (2, 5), "FWD": (1, 4)},
    "4-2-3-1": {"GK": (1, 1), "DEF": (4, 4), "MID": (2, 6), "FWD": (1, 4)},
    "4-3-3": {"GK": (1, 1), "DEF": (4, 4), "MID": (2, 5), "FWD": (1, 4)},
    "3-5-2": {"GK": (1, 1), "DEF": (3, 3), "MID": (3, 6), "FWD": (1, 4)},
    "4-4-2": {"GK": (1, 1), "DEF": (4, 4), "MID": (2, 5), "FWD": (1, 4)},
}


class SecretStore(Protocol):
    """Protocol for resolving application secrets without hardcoding values."""

    def get_secret(self, secret_name: str, default: str | None = None) -> str | None:
        """Retrieve a secret value by logical name or secret ID."""


class EnvSecretStore:
    """Environment-backed secret store used for local development and tests."""

    def get_secret(self, secret_name: str, default: str | None = None) -> str | None:
        """Read secret from process environment variables."""
        return os.environ.get(secret_name, default)


class SecretManagerSecretStore:
    """Google Cloud Secret Manager store with safe env fallback.

    Lazily creates the Secret Manager client so module imports remain
    credential-free during unit tests and offline checks.
    """

    def __init__(self, project_id: str) -> None:
        self._project_id = project_id
        self._client: object | None = None
        self._cache: dict[str, str] = {}

    def _get_client(self):
        if self._client is None:
            from google.cloud import secretmanager

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def get_secret(self, secret_name: str, default: str | None = None) -> str | None:
        """Fetch latest secret version from Secret Manager or fall back to env."""
        if secret_name in self._cache:
            return self._cache[secret_name]

        env_val = os.environ.get(secret_name)
        if env_val is not None:
            return env_val

        if not self._project_id:
            return default

        resource_name = (
            f"projects/{self._project_id}/secrets/{secret_name}/versions/latest"
        )
        try:
            response = self._get_client().access_secret_version(
                request={"name": resource_name}
            )
            value = response.payload.data.decode("utf-8")
            self._cache[secret_name] = value
            return value
        except Exception as exc:
            logger.debug(
                "Secret Manager lookup skipped/failed for %s: %s", secret_name, exc
            )
            return default


def build_secret_store() -> SecretStore:
    """Build the appropriate secret store based on environment configuration."""
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    use_secret_manager = (
        os.environ.get("USE_SECRET_MANAGER", "false").lower() == "true"
    )
    if use_secret_manager and project_id:
        return SecretManagerSecretStore(project_id=project_id)
    return EnvSecretStore()


def get_cloud_sql_postgres_uri() -> str | None:
    """Build Cloud SQL asyncpg connection URI when Cloud Run SQL env vars exist."""
    from urllib.parse import quote

    instance_connection_name = os.environ.get("INSTANCE_CONNECTION_NAME", "").strip()
    db_pass = build_secret_store().get_secret("DB_PASS")
    if not instance_connection_name or not db_pass:
        return None

    db_user = os.environ.get("DB_USER", "postgres")
    db_name = os.environ.get("DB_NAME", "postgres")
    # URL-encode credentials/instance; '[' would otherwise trigger IPv6 parsing.
    encoded_user = quote(db_user, safe="")
    encoded_pass = quote(db_pass, safe="")
    encoded_instance = instance_connection_name.replace(":", "%3A")
    return (
        f"postgresql+asyncpg://{encoded_user}:{encoded_pass}@"
        f"/{db_name}?host=/cloudsql/{encoded_instance}"
    )


@dataclass(frozen=True)
class ModelRoutingConfig:
    """Strategic model routing table separating fast tasks from deep reasoning."""

    fast_model: str = field(
        default_factory=lambda: os.environ.get("FLASH_MODEL", _DEFAULT_FLASH_MODEL)
    )
    reasoning_model: str = field(
        default_factory=lambda: os.environ.get("PRO_MODEL", _DEFAULT_PRO_MODEL)
    )

    def model_for_role(self, role: AgentRole) -> str:
        """Select Flash for fast triage/scouting/compaction and Pro for strategy."""
        if role == "strategist":
            return self.reasoning_model
        return self.fast_model


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration for the River Plate Matchday XI Director."""

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent
    )
    routing: ModelRoutingConfig = field(default_factory=ModelRoutingConfig)
    local_data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "RIVER_DATA_DIR",
                str(Path(__file__).resolve().parent.parent / ".adk"),
            )
        )
    )
    model_armor_template_id: str = field(
        default_factory=lambda: os.environ.get("MODEL_ARMOR_TEMPLATE_ID", "")
    )
    google_cloud_project: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    )
    google_cloud_location: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
    )
    use_cloud_dlp: bool = field(
        default_factory=lambda: os.environ.get("USE_CLOUD_DLP", "false").lower()
        == "true"
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return cached process configuration."""
    return AppConfig()
