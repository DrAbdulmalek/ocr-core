"""Jina adapter — wrap ``JinaVLMEngine`` in the OCREngine contract.

``ocr_core.engines.jina_vlm.JinaVLMEngine`` predates the unified
contract: it exposes ``extract() -> VLMResult`` (Markdown, no bounding
boxes) instead of ``process_image() -> OCRResult``. This adapter is the
thin bridge so the registry, ensemble and router can treat Jina like
every other engine.

Licence / hardware boundary (must stay visible to consumers):

- Code here is MIT; the jina-ocr-v1 **weights are CC BY-NC 4.0**
  (non-commercial) and are downloaded at runtime from HuggingFace —
  nothing is bundled with ocr-core.
- Inference needs a GPU in practice (~7 GB VRAM in FP16); CPU runs are
  slower than one page per minute (``docs/jina_ocr_v1.md``).
- The model reports no confidence, so ``confidence`` stays ``0.0`` =
  unknown (``engines/base.py`` policy). The legacy
  ``extract_with_confidence()`` helper is deliberately **not** used.

Importing this module imports no heavy dependency: ``torch`` /
``transformers`` are only touched when the wrapped engine is first
constructed/used, and a stub engine can be injected for tests.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from ocr_core.engines.base import OCREngine, OCRResult

_META_BASE = {
    "weights_license": "CC BY-NC 4.0 (non-commercial; weights downloaded at runtime, not bundled)",
    "requires_gpu": True,
    "vram_gb_fp16": 7,
    "output_format": "markdown",
    "bounding_boxes": False,
    "confidence_unknown": True,
}


class JinaEngine(OCREngine):
    """OCREngine-contract wrapper around ``JinaVLMEngine``.

    ``engine`` injects a pre-built (or stub) object exposing
    ``extract(image_path)``; otherwise a real ``JinaVLMEngine`` is
    constructed lazily on first use from ``**engine_kwargs``.
    """

    name = "jina-vlm"

    def __init__(self, engine: Optional[Any] = None, **engine_kwargs: Any) -> None:
        self._engine = engine
        self._engine_kwargs = engine_kwargs

    def _wrapped(self):
        if self._engine is None:
            from ocr_core.engines.jina_vlm import JinaVLMEngine

            self._engine = JinaVLMEngine(**self._engine_kwargs)
        return self._engine

    def available(self) -> bool:
        if self._engine is not None:
            probe = getattr(self._engine, "available", None)
            if callable(probe):
                return bool(probe())
            return True  # injected engine/stub is usable by construction
        try:
            from ocr_core.engines.jina_vlm import is_available

            return bool(is_available())
        except Exception:
            return False

    def process_image(self, image_path) -> OCRResult:
        started = time.perf_counter()
        meta = dict(_META_BASE)

        def fail(message: str) -> OCRResult:
            return OCRResult(
                text="",
                engine=self.name,
                confidence=0.0,
                processing_time=time.perf_counter() - started,
                error=message,
                meta=meta,
            )

        if not Path(image_path).is_file():
            return fail(f"image not found: {image_path}")
        try:
            result = self._wrapped().extract(str(image_path))
        except Exception as exc:  # report, never raise (contract policy)
            return fail(f"jina-vlm extraction failed: {exc}")

        # Accept VLMResult, a mapping, or a plain string (stubs).
        if isinstance(result, str):
            text, model_id, duration_ms = result, None, None
        elif isinstance(result, dict):
            text = result.get("markdown") or result.get("text") or ""
            model_id = result.get("model_id")
            duration_ms = result.get("duration_ms")
        else:
            text = getattr(result, "markdown", "") or ""
            model_id = getattr(result, "model_id", None)
            duration_ms = getattr(result, "duration_ms", None)

        if model_id:
            meta["model_id"] = model_id
        meta["empty"] = not str(text).strip()
        processing_time = time.perf_counter() - started
        if duration_ms:
            meta["model_duration_ms"] = duration_ms
        return OCRResult(
            text=str(text),
            engine=self.name,
            confidence=0.0,  # unknown — the VLM reports no confidence
            processing_time=processing_time,
            meta=meta,
        )
