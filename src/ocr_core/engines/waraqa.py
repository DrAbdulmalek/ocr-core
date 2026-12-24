"""Waraqa engine — external-CLI adapter on the OCREngine contract.

Waraqa is an Arabic book-OCR model distributed as a standalone CLI
(Apache-2.0; attribution: the Waraqa project and its model weights remain
under their own Apache-2.0 licence). This adapter bundles **no weights**
and imports no model code: it shells out to a ``waraqa`` binary the user
installed separately, so ocr-core (MIT) stays free of model artefacts and
the licence boundary is the process boundary — the same firewall pattern
``docs/CONTRACT.md`` prescribes for non-permissive engines.

CLI contract (verified against the Phase 0 baseline run,
``docs/phase0-baseline-waraqa-v1.md``)::

    waraqa --page --version v1|v1-int8 -o <outdir> <image>

which writes ``<outdir>/book.jsonl`` — one JSON record per page with
``page``, ``printed_page``, ``text`` and a ``parts`` mapping
(headers/headings/matn/body/poetry/marginalia/footnotes/tables).

Binary resolution order: explicit ``binary=`` argument, then the
``WARAQA_BIN`` environment variable, then ``waraqa`` on ``PATH``.

Confidence policy (``engines/base.py``): Waraqa reports no per-page
confidence, so ``confidence`` stays ``0.0`` = unknown — never invented.
Empty output and possible truncation are surfaced in ``meta`` instead of
being silently returned as a successful empty page.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from ocr_core.engines.base import OCREngine, OCRResult

SUPPORTED_VERSIONS = ("v1", "v1-int8")

# A page whose text ends mid-word/mid-sentence is *possibly* truncated
# (generation cap hit). This is a heuristic flag for routing/review, not
# a verdict: Arabic book pages legitimately end without terminal
# punctuation, so consumers must not discard text on this flag alone.
_TERMINAL_CHARS = set(".!?؟…:;؛،)]}»\"'”’")


def _resolve_binary(binary: Optional[str] = None) -> Optional[str]:
    candidate = binary or os.environ.get("WARAQA_BIN") or "waraqa"
    found = shutil.which(candidate)
    if found:
        return found
    # An explicit path that exists but is not on PATH.
    if os.path.sep in candidate and Path(candidate).is_file():
        return candidate
    return None


def _looks_truncated(text: str, stderr: str = "") -> bool:
    if "truncat" in stderr.lower():
        return True
    stripped = text.strip()
    if not stripped:
        return False
    return stripped[-1] not in _TERMINAL_CHARS


class WaraqaEngine(OCREngine):
    """Run the external ``waraqa`` CLI for one page image."""

    name = "waraqa"

    def __init__(
        self,
        binary: Optional[str] = None,
        version: str = "v1",
        timeout: float = 1800.0,
    ) -> None:
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(
                f"waraqa version must be one of {SUPPORTED_VERSIONS}, got {version!r}"
            )
        self._binary_arg = binary
        self.version = version
        self.timeout = timeout

    @property
    def binary(self) -> Optional[str]:
        return _resolve_binary(self._binary_arg)

    def available(self) -> bool:
        return self.binary is not None

    def process_image(self, image_path) -> OCRResult:
        started = time.perf_counter()
        meta = {
            "version": self.version,
            "weights_license": "Apache-2.0 (external waraqa CLI; no weights bundled)",
            "confidence_unknown": True,
        }

        def fail(message: str, **extra) -> OCRResult:
            return OCRResult(
                text="",
                engine=self.name,
                confidence=0.0,
                processing_time=time.perf_counter() - started,
                error=message,
                meta={**meta, **extra},
            )

        image = Path(image_path)
        if not image.is_file():
            return fail(f"image not found: {image_path}")
        binary = self.binary
        if binary is None:
            return fail(
                "waraqa binary not found — install the waraqa CLI or set "
                "WARAQA_BIN to its path"
            )
        meta["binary"] = Path(binary).name

        with tempfile.TemporaryDirectory(prefix="ocr-core-waraqa-") as tmp:
            outdir = Path(tmp) / "out"
            outdir.mkdir()
            cmd = [
                binary,
                "--page",
                "--version",
                self.version,
                "-o",
                str(outdir),
                str(image),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return fail(f"waraqa timed out after {self.timeout:g}s")
            except OSError as exc:  # binary vanished / not executable
                return fail(f"could not run waraqa binary: {exc}")

            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-500:]
                return fail(
                    f"waraqa exited with code {proc.returncode}"
                    + (f": {tail}" if tail else ""),
                    returncode=proc.returncode,
                )

            book = outdir / "book.jsonl"
            if not book.is_file():
                return fail(
                    "waraqa produced no book.jsonl in the output directory",
                    empty=True,
                )
            records = []
            for line in book.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    return fail(f"waraqa book.jsonl is not valid JSONL: {exc}")

        if not records:
            return fail("waraqa produced an empty book.jsonl (no page records)",
                        empty=True)

        texts = [str(r.get("text") or "") for r in records]
        text = "\n".join(t for t in texts if t.strip())
        parts_counts: dict[str, int] = {}
        for record in records:
            parts = record.get("parts") or {}
            if isinstance(parts, dict):
                for key, value in parts.items():
                    if isinstance(value, list):
                        parts_counts[key] = parts_counts.get(key, 0) + len(value)

        meta.update(
            {
                "empty": not text.strip(),
                "possibly_truncated": _looks_truncated(text, proc.stderr or ""),
                "printed_pages": [r.get("printed_page") for r in records],
                "parts_counts": parts_counts,
            }
        )
        if not text.strip():
            return OCRResult(
                text="",
                engine=self.name,
                confidence=0.0,
                processing_time=time.perf_counter() - started,
                error="waraqa returned empty text for this page",
                pages=len(records),
                meta=meta,
            )
        return OCRResult(
            text=text,
            engine=self.name,
            confidence=0.0,  # unknown — Waraqa reports no confidence
            processing_time=time.perf_counter() - started,
            pages=len(records),
            meta=meta,
        )
