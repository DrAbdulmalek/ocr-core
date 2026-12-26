"""Fail-closed policy for executing model-repository code (issue #107).

``trust_remote_code=True`` executes Python shipped inside a model
repository (for jina-ocr-v1: the ``auto_map`` modeling/processing files).
``LOCAL_ONLY`` (see :mod:`ocr_core.model_policy`) only stops *downloads*;
it says nothing about whether code already sitting in the local HF cache
is the code the owner reviewed.  A poisoned or silently updated cache
would be executed with the user's privileges.

This module therefore requires three independent, explicit decisions
before any such code may run:

1. **Opt-in** -- ``trust_remote_code=True`` passed explicitly, or
   ``OCR_CORE_TRUST_REMOTE_CODE=1`` in the environment.  Default: refuse.
2. **Pin** -- the exact model revision as a full 40-hex commit SHA
   (``OCR_CORE_REMOTE_CODE_REVISION``).  Branch names such as ``main``
   are refused: they move.
3. **Hash verification** -- SHA-256 of every executable file in the
   resolved snapshot (``OCR_CORE_REMOTE_CODE_SHA256_JSON``, a JSON object
   mapping snapshot-relative paths to hex digests) is checked *before*
   ``from_pretrained`` is allowed to import anything.  An executable
   file present in the snapshot but absent from the expected map, a
   missing expected file, or any digest mismatch refuses the load.

Download and execution stay separate: the caller first resolves/downloads
the pinned snapshot (honouring the LOCAL_ONLY policy), then verifies it
with :func:`verify_snapshot`, and only then loads from that local path.

Residual risk (documented, not eliminated): verification and import are
not atomic (TOCTOU if another process can write the cache), transformers
copies custom code into its modules cache, and hashing proves the code
is the reviewed code -- it does not prove the reviewed code is benign.
Config files that steer loading (see ``PINNED_CONFIG_FILES``) must be
pinned whenever present; weights/tokenizer files are only checked if
the owner includes them in the expected map.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Mapping

ENV_TRUST_REMOTE_CODE = "OCR_CORE_TRUST_REMOTE_CODE"
ENV_REMOTE_CODE_REVISION = "OCR_CORE_REMOTE_CODE_REVISION"
ENV_REMOTE_CODE_SHA256_JSON = "OCR_CORE_REMOTE_CODE_SHA256_JSON"

#: File suffixes whose presence in a snapshot means "code that can run".
#: ``.pyc``/``.pyw``/``.pyd`` are importable just like ``.py`` -- the
#: pinned jina-ocr-v1 snapshot even ships a ``__pycache__/*.pyc``.
EXECUTABLE_SUFFIXES = frozenset(
    {".py", ".pyw", ".pyc", ".pyd", ".so", ".dll", ".dylib", ".sh"}
)

#: Config files that steer which code ``from_pretrained`` imports
#: (``auto_map`` lives in ``config.json``) or how it is invoked.  If one
#: is present in the snapshot it must be pinned too; verifying only the
#: ``.py`` files would let a poisoned cache redirect execution to
#: different -- still verified -- code, or change processor/tokenizer
#: behaviour, without touching any hashed file.
PINNED_CONFIG_FILES = frozenset({
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "chat_template.jinja",
})

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RemoteCodeError(RuntimeError):
    """Base class: remote-code execution was refused (fail closed)."""


class RemoteCodeNotAuthorizedError(RemoteCodeError):
    """No explicit trust_remote_code opt-in was given."""


class RemoteCodeUnpinnedError(RemoteCodeError):
    """Opt-in given, but revision and/or expected hashes are missing."""


class RemoteCodeVerificationError(RemoteCodeError):
    """Snapshot contents do not match the expected hashes."""


def _parse_bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_hashes_env() -> dict:
    raw = os.environ.get(ENV_REMOTE_CODE_SHA256_JSON, "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RemoteCodeUnpinnedError(
            f"{ENV_REMOTE_CODE_SHA256_JSON} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise RemoteCodeUnpinnedError(
            f"{ENV_REMOTE_CODE_SHA256_JSON} must be a JSON object "
            "mapping snapshot-relative paths to SHA-256 hex digests"
        )
    return parsed


@dataclass(frozen=True)
class RemoteCodePolicy:
    """Explicit opt-in + pinned revision + expected executable hashes."""

    trust_remote_code: bool = False
    revision: str | None = None
    expected_sha256: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def resolve(
        cls,
        trust_remote_code: bool | None = None,
        revision: str | None = None,
        expected_sha256: Mapping[str, str] | None = None,
    ) -> RemoteCodePolicy:
        """Constructor arguments win; environment is the fallback."""
        resolved_trust = (
            trust_remote_code
            if trust_remote_code is not None
            else _parse_bool_env(ENV_TRUST_REMOTE_CODE)
        )
        resolved_revision = (
            revision
            if revision is not None
            else os.environ.get(ENV_REMOTE_CODE_REVISION, "").strip() or None
        )
        resolved_hashes = (
            dict(expected_sha256)
            if expected_sha256 is not None
            else _parse_hashes_env()
        )
        return cls(
            trust_remote_code=bool(resolved_trust),
            revision=resolved_revision.strip().lower() if resolved_revision else None,
            expected_sha256=resolved_hashes,
        )

    def require_authorized(self, model_id: str) -> None:
        """Raise unless opt-in, pin and hashes are all present and sane.

        Call this *before* importing transformers or resolving the model,
        so a refusal never downloads or executes anything.
        """
        if not self.trust_remote_code:
            raise RemoteCodeNotAuthorizedError(
                f"Refusing to load {model_id!r}: it requires executing "
                "Python code shipped in the model repository "
                "(trust_remote_code), which is disabled by default. "
                "Review that code at a pinned revision, then opt in "
                f"explicitly (trust_remote_code=True or "
                f"{ENV_TRUST_REMOTE_CODE}=1) together with "
                f"{ENV_REMOTE_CODE_REVISION}=<40-hex commit> and "
                f"{ENV_REMOTE_CODE_SHA256_JSON}=<path->sha256 JSON>. "
                "See docs/jina_ocr_v1.md (remote-code audit, #107)."
            )
        if not self.revision or not _REVISION_RE.match(self.revision):
            raise RemoteCodeUnpinnedError(
                f"Refusing to execute remote code for {model_id!r}: "
                "revision must be pinned to a full 40-hex commit SHA "
                f"(got {self.revision!r}); branch names move and are "
                "not a pin."
            )
        if not self.expected_sha256:
            raise RemoteCodeUnpinnedError(
                f"Refusing to execute remote code for {model_id!r}: no "
                "expected SHA-256 hashes recorded. Record the reviewed "
                "snapshot's executable files first (see "
                "ocr_core.remote_code.compute_code_hashes)."
            )
        for rel_path, digest in self.expected_sha256.items():
            path = Path(rel_path)
            if path.is_absolute() or ".." in path.parts:
                raise RemoteCodeUnpinnedError(
                    f"Expected-hash path must stay inside the snapshot: "
                    f"{rel_path!r}"
                )
            if not _SHA256_RE.match(str(digest).strip().lower()):
                raise RemoteCodeUnpinnedError(
                    f"Expected SHA-256 for {rel_path!r} is not a 64-hex "
                    f"digest: {digest!r}"
                )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_snapshot(snapshot_dir: Path):
    """Yield every file in the snapshot, following symlinked dirs.

    ``Path.rglob`` does not descend into symlinked directories, so a
    poisoned cache could hide executable code behind a directory link
    that ``from_pretrained`` would happily follow.  Walk with
    ``followlinks=True`` and a visited-set of real paths so link cycles
    terminate instead of looping.
    """
    import os

    visited = set()
    for root, dirs, files in os.walk(snapshot_dir, followlinks=True):
        real_root = os.path.realpath(root)
        if real_root in visited:
            dirs[:] = []
            continue
        visited.add(real_root)
        for name in files:
            yield Path(root) / name


def _executable_files(snapshot_dir: Path) -> dict:
    found = {}
    for path in _walk_snapshot(snapshot_dir):
        if path.is_file() and path.suffix.lower() in EXECUTABLE_SUFFIXES:
            found[path.relative_to(snapshot_dir).as_posix()] = path
    return found


def _pinned_config_files(snapshot_dir: Path) -> dict:
    found = {}
    for path in _walk_snapshot(snapshot_dir):
        rel = path.relative_to(snapshot_dir).as_posix()
        if path.is_file() and rel in PINNED_CONFIG_FILES:
            found[rel] = path
    return found


def compute_code_hashes(snapshot_dir) -> dict:
    """SHA-256 of every executable file in a snapshot (executes nothing).

    Intended for the one-time, reviewed recording step: download the
    pinned revision explicitly, read the code, then record these hashes
    in configuration so later loads can verify them.
    """
    snapshot = Path(snapshot_dir)
    if not snapshot.is_dir():
        raise RemoteCodeVerificationError(f"Snapshot not found: {snapshot}")
    files = _executable_files(snapshot)
    files.update(_pinned_config_files(snapshot))
    return {
        rel_path: sha256_file(path)
        for rel_path, path in sorted(files.items())
    }


def verify_snapshot(snapshot_dir, expected_sha256: Mapping[str, str]) -> None:
    """Verify a resolved snapshot against the expected hashes.

    Every executable file present must be expected, and every expected
    file (executable or not, e.g. weights/config the owner chose to pin)
    must exist with a matching digest.  Any deviation raises
    :class:`RemoteCodeVerificationError` before anything is imported.
    """
    snapshot = Path(snapshot_dir)
    if not snapshot.is_dir():
        raise RemoteCodeVerificationError(f"Snapshot not found: {snapshot}")
    expected = {
        Path(rel_path).as_posix(): str(digest).strip().lower()
        for rel_path, digest in expected_sha256.items()
    }
    unrecorded = sorted(set(_executable_files(snapshot)) - set(expected))
    if unrecorded:
        raise RemoteCodeVerificationError(
            "Snapshot contains executable files with no recorded hash; "
            f"refusing to execute unreviewed code: {unrecorded}"
        )
    unrecorded_config = sorted(
        set(_pinned_config_files(snapshot)) - set(expected)
    )
    if unrecorded_config:
        raise RemoteCodeVerificationError(
            "Snapshot contains config files that steer code loading "
            "(auto_map / processor / tokenizer) with no recorded hash; "
            f"refusing to execute: {unrecorded_config}"
        )
    for rel_path, digest in sorted(expected.items()):
        target = snapshot / rel_path
        if not target.is_file():
            raise RemoteCodeVerificationError(
                f"Expected file missing from snapshot: {rel_path}"
            )
        actual = sha256_file(target)
        if actual != digest:
            raise RemoteCodeVerificationError(
                f"SHA-256 mismatch for {rel_path}: expected {digest}, "
                f"got {actual}. The cached code is not the reviewed "
                "code; refusing to execute it."
            )
