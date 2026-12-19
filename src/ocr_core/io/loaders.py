"""Unified document loading — images pass through, PDF pages render to PNG.

The loader turns one document into an ordered list of pages that every
path-based engine (``OCREngine.process_image``) can consume. Nothing is
recognised here and no image is rewritten; files are written only when a PDF
has to be rendered, into ``out_dir`` when given, otherwise into a fresh
temporary directory — never next to the caller's document.

``pymupdf`` is optional (``pip install "marathon-ocr-core[pdf]"``): without it
images still load and PDFs fail with ``OptionalDependencyError``.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PDF_SUFFIX = ".pdf"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"})


class OptionalDependencyError(RuntimeError):
    """Raised when a document needs an optional extra that is not installed."""


@dataclass(frozen=True)
class LoadedPage:
    """One page ready for an engine: its position, the image, and where it came from."""

    index: int  # zero-based page index inside the source document
    image_path: Path
    source: Path
    dpi: Optional[int] = None  # render DPI of a PDF page; None for a passed-through image


class DocumentLoader:
    """Load images as-is and render PDF pages to PNG files."""

    def __init__(self, dpi: int = 300) -> None:
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
            raise ValueError("dpi يجب أن يكون عدداً صحيحاً موجباً")
        self.dpi = dpi

    def load(self, path, out_dir=None, max_pages: Optional[int] = None) -> list[LoadedPage]:
        """Return the pages of ``path`` in reading order.

        ``max_pages`` caps the number of PDF pages rendered; ``out_dir`` is the
        folder that receives the PNG files.
        """
        if max_pages is not None and (
                isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1):
            raise ValueError("max_pages يجب أن يكون عدداً صحيحاً موجباً أو None")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"الملف غير موجود: {path}")
        suffix = path.suffix.lower()
        if suffix != PDF_SUFFIX and suffix not in IMAGE_SUFFIXES:
            raise ValueError(
                f"نوع ملف غير مدعوم: '{path.suffix}' — الصور {', '.join(sorted(IMAGE_SUFFIXES))} أو PDF")
        if suffix != PDF_SUFFIX:
            return [LoadedPage(0, path, path)]
        return self._render_pdf(path, out_dir, max_pages)

    def _render_pdf(self, path: Path, out_dir, max_pages: Optional[int]) -> list[LoadedPage]:
        pdf = _import_pymupdf()
        with pdf.open(path) as doc:  # فشل الفتح لا يترك مجلداً فارغاً خلفه
            out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="ocr_core_"))
            out.mkdir(parents=True, exist_ok=True)
            limit = len(doc) if max_pages is None else min(len(doc), max_pages)
            pages = []
            for i in range(limit):
                image_path = out / f"{path.stem}_p{i + 1:04d}.png"
                doc[i].get_pixmap(dpi=self.dpi).save(image_path)
                pages.append(LoadedPage(i, image_path, path, self.dpi))
        return pages  # مرتّبة بترتيب القراءة أصلاً


def _import_pymupdf():
    try:
        import pymupdf  # PyMuPDF >= 1.24
        return pymupdf
    except ImportError:
        pass
    try:
        import fitz  # older PyMuPDF (deprecated alias of pymupdf)
    except ImportError as exc:
        raise OptionalDependencyError(
            "تحميل PDF يحتاج PyMuPDF: pip install \"marathon-ocr-core[pdf]\"") from exc
    return fitz
