"""Optional PaddleOCR-VL-1.8 document-layout and recognition adapter.

Install in an isolated environment with:
    pip install "marathon-ocr-core[paddle-vl]"

This adapter does not download weights at import time. The upstream pipeline may
download model assets on first inference unless an offline model cache is set up.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any, Mapping

from ocr_core.engines.base import OCREngine, OCRResult


class PaddleOCRVL18Engine(OCREngine):
    """PaddleOCR-VL-1.8 adapter preserving Markdown and layout block metadata.

    Confidence is always 0.0 (unknown): the VLM output does not provide a
    calibrated document-level OCR confidence score.
    """

    name = "paddleocr-vl-1.8"

    def __init__(
        self,
        device: str | None = None,
        restructure_pages: bool = False,
        use_layout_deform: bool = True,
        use_doc_orientation_classify: bool = True,
        use_doc_unwarping: bool = True,
    ) -> None:
        self.device = device
        self.restructure_pages_enabled = bool(restructure_pages)
        self.use_layout_deform = bool(use_layout_deform)
        self.use_doc_orientation_classify = bool(use_doc_orientation_classify)
        self.use_doc_unwarping = bool(use_doc_unwarping)
        self._pipeline = None
        self._import_error: str | None = None

    def available(self) -> bool:
        try:
            module = importlib.import_module("paddleocr")
            return hasattr(module, "PaddleOCRVL")
        except (ImportError, OSError) as exc:
            self._import_error = str(exc)
            return False

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            module = importlib.import_module("paddleocr")
            pipeline_cls = getattr(module, "PaddleOCRVL")
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "PaddleOCR-VL requires PaddleOCR 3.8.x; install "
                "'marathon-ocr-core[paddle-vl]' in a dedicated environment."
            ) from exc

        kwargs: dict[str, Any] = {"pipeline_version": "v1.8"}
        if self.device:
            kwargs["device"] = self.device
        self._pipeline = pipeline_cls(**kwargs)
        return self._pipeline

    @staticmethod
    def _as_mapping(value: Any) -> Mapping[str, Any]:
        return value if isinstance(value, Mapping) else {}

    @classmethod
    def _find_layout_blocks(cls, value: Any) -> list[dict[str, Any]]:
        """Find PaddleX layout blocks without serializing image/binary payloads."""
        if isinstance(value, Mapping):
            for key in ("parsing_res_list", "layout_blocks", "blocks"):
                candidate = value.get(key)
                if isinstance(candidate, list) and any(
                    isinstance(item, Mapping)
                    and any(k in item for k in ("block_label", "block_content", "label"))
                    for item in candidate
                ):
                    allowed = (
                        "block_bbox", "block_label", "block_content",
                        "block_id", "block_order",
                    )
                    return [
                        {k: item[k] for k in allowed if k in item}
                        for item in candidate if isinstance(item, Mapping)
                    ]
            for child in value.values():
                found = cls._find_layout_blocks(child)
                if found:
                    return found
        elif isinstance(value, list):
            for child in value:
                found = cls._find_layout_blocks(child)
                if found:
                    return found
        return []

    @classmethod
    def _extract_page(cls, result: Any) -> tuple[str, list[dict[str, Any]]]:
        markdown_value = getattr(result, "markdown", None)
        markdown = cls._as_mapping(markdown_value)
        text = ""
        for key in ("markdown_texts", "text", "markdown_text"):
            candidate = markdown.get(key)
            if isinstance(candidate, str) and candidate.strip():
                text = candidate.strip()
                break
            if isinstance(candidate, (list, tuple)):
                parts = [str(part).strip() for part in candidate if str(part).strip()]
                if parts:
                    text = "\n\n".join(parts)
                    break

        raw_json = getattr(result, "json", None)
        if callable(raw_json):
            raw_json = raw_json()
        payload = cls._as_mapping(raw_json)
        if not text:
            nested_markdown = cls._as_mapping(payload.get("markdown"))
            candidate = nested_markdown.get("text") or nested_markdown.get("markdown_text")
            if isinstance(candidate, str):
                text = candidate.strip()

        blocks = cls._find_layout_blocks(payload)
        if not text and blocks:
            text = "\n".join(
                str(block.get("block_content", "")).strip()
                for block in blocks
                if block.get("block_content")
            ).strip()
        return text, blocks

    def _run(self, path: Path, *, is_pdf: bool, max_pages: int | None = None) -> OCRResult:
        started = time.perf_counter()
        if not path.is_file():
            return OCRResult(engine=self.name, error=f"file not found: {path}")
        if is_pdf and max_pages is not None:
            return OCRResult(
                engine=self.name,
                error=(
                    "max_pages is not supported by this adapter yet; "
                    "split/render the PDF explicitly before calling it."
                ),
            )

        try:
            pipeline = self._get_pipeline()
            pages = list(pipeline.predict(
                str(path),
                use_layout_deform=self.use_layout_deform,
                use_doc_orientation_classify=self.use_doc_orientation_classify,
                use_doc_unwarping=self.use_doc_unwarping,
            ))
            if not pages:
                return OCRResult(
                    engine=self.name,
                    error="PaddleOCR-VL returned no page results.",
                    processing_time=time.perf_counter() - started,
                    pages=0,
                )
            did_restructure = False
            if (
                is_pdf
                and self.restructure_pages_enabled
                and len(pages) > 1
            ):
                restructure = getattr(pipeline, "restructure_pages", None)
                if not callable(restructure):
                    raise RuntimeError(
                        "Installed PaddleOCR pipeline does not expose restructure_pages()."
                    )
                pages = list(restructure(pages))
                did_restructure = True

            page_texts: list[str] = []
            page_meta: list[dict[str, Any]] = []
            for index, page in enumerate(pages):
                text, blocks = self._extract_page(page)
                page_texts.append(text)
                page_meta.append({
                    "page_index": index,
                    "layout_blocks": blocks,
                })

            document_text = "\n\n".join(part for part in page_texts if part).strip()
            if not document_text:
                return OCRResult(
                    engine=self.name,
                    error="PaddleOCR-VL returned no extractable Markdown/text.",
                    processing_time=time.perf_counter() - started,
                    pages=len(pages),
                    meta={
                        "model": "PaddleOCR-VL-1.8-0.9B",
                        "pipeline_version": "v1.8",
                        "confidence_status": "unknown",
                        "page_results": page_meta,
                    },
                )
            return OCRResult(
                text=document_text,
                engine=self.name,
                confidence=0.0,
                processing_time=time.perf_counter() - started,
                pages=len(pages),
                meta={
                    "provider": "PaddlePaddle",
                    "model": "PaddleOCR-VL-1.8-0.9B",
                    "pipeline_version": "v1.8",
                    "output_format": "markdown",
                    "confidence_status": "unknown",
                    "restructure_pages": did_restructure,
                    "page_results": page_meta,
                },
            )
        except Exception as exc:
            return OCRResult(
                engine=self.name,
                error=f"{type(exc).__name__}: {exc}",
                processing_time=time.perf_counter() - started,
            )

    def process_image(self, image_path) -> OCRResult:
        return self._run(Path(image_path), is_pdf=False)

    def process_pdf(self, pdf_path, max_pages: int | None = None) -> OCRResult:
        return self._run(Path(pdf_path), is_pdf=True, max_pages=max_pages)
