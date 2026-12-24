"""Fail-closed model access policy; local artifacts are the default."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

LOCAL_ONLY = "LOCAL_ONLY"
EXPLICIT_REMOTE = "EXPLICIT_REMOTE"
REMOTE_DISABLED = "REMOTE_DISABLED"
POLICY_MODES = (LOCAL_ONLY, EXPLICIT_REMOTE, REMOTE_DISABLED)
ENV_POLICY = "OCR_CORE_MODEL_POLICY"
ENV_AUTHORIZED = "OCR_CORE_REMOTE_AUTHORIZED"


class ModelArtifactMissingError(RuntimeError):
    """Raised when a required model artifact is not available locally."""


def _parse_bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelAccessPolicy:
    mode: str = LOCAL_ONLY
    remote_authorized: bool = False

    def __post_init__(self) -> None:
        if self.mode not in POLICY_MODES:
            raise ValueError(f"Unknown model access policy {self.mode!r}; expected one of {POLICY_MODES}")

    @classmethod
    def resolve(
        cls,
        mode: Optional[str] = None,
        remote_authorized: Optional[bool] = None,
    ) -> "ModelAccessPolicy":
        resolved_mode = mode if mode is not None else os.environ.get(ENV_POLICY, LOCAL_ONLY).strip()
        resolved_auth = remote_authorized if remote_authorized is not None else _parse_bool_env(ENV_AUTHORIZED)
        return cls(mode=resolved_mode, remote_authorized=bool(resolved_auth))

    def allows_remote(self) -> bool:
        return self.mode == EXPLICIT_REMOTE and self.remote_authorized


def artifact_missing_message(model_id: str, cache_dir: object) -> str:
    return (
        f"Model artifact {model_id!r} is not available locally (cache: {cache_dir}). "
        f"Policy {LOCAL_ONLY} blocks network downloads. Install the artifact locally, "
        f"or explicitly opt in with {ENV_POLICY}={EXPLICIT_REMOTE} and "
        f"{ENV_AUTHORIZED}=1."
    )
