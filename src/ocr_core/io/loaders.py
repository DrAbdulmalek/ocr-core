"""Unified document loading — images pass through, PDF pages render to PNG.

PDF output is never allowed to overwrite caller data. Rendering is staged in a
private subdirectory and published with an exclusive hard-link operation.
Temporary output remains alive while returned LoadedPage objects are alive.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PDF_SUFFIX = ".pdf"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"})
MAX_DPI = 600  # سقف دفاعي للذاكرة/القرص مع PDF كبيرة (متابعة مراجعة PR #103)

class OptionalDependencyError(RuntimeError):
    """Raised when a document needs an optional extra that is not installed."""

@dataclass(frozen=True)
class LoadedPage:
    """One page ready for an engine; temporary output is owned by this page set."""
    index: int
    image_path: Path
    source: Path
    dpi: Optional[int] = None
    _temporary_owner: Optional[object] = field(default=None, repr=False, compare=False)

class DocumentLoader:
    """Load images as-is and render PDF pages without overwriting existing files.

    When out_dir is omitted, returned pages retain ownership of a temporary
    directory. It is cleaned when the last returned page is released.
    Caller-supplied out_dir is never automatically deleted.
    """
    def __init__(self, dpi: int = 300) -> None:
        if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
            raise ValueError("dpi يجب أن يكون عدداً صحيحاً موجباً")
        if dpi > MAX_DPI:
            raise ValueError(
                f"dpi={dpi} يتجاوز الحد الأعلى {MAX_DPI} — خطر ذاكرة/قرص مع PDF كبيرة؛ "
                "رفع السقف قرار واعٍ في الكود لا قيمة مرور من المستدعي")
        self.dpi = dpi

    def load(self, path, out_dir=None, max_pages: Optional[int] = None) -> list[LoadedPage]:
        """Return pages in reading order; max_pages caps PDF rendering."""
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
        with pdf.open(path) as doc:
            owner = None
            if out_dir is None:
                owner = tempfile.TemporaryDirectory(prefix="ocr_core_")
                out = Path(owner.name)
            else:
                out = Path(out_dir)
                if out.exists() and not out.is_dir():
                    raise NotADirectoryError(f"out_dir ليس مجلداً: {out}")
                out.mkdir(parents=True, exist_ok=True)

            limit = len(doc) if max_pages is None else min(len(doc), max_pages)
            targets = [out / f"{path.stem}_p{i + 1:04d}.png" for i in range(limit)]
            collisions = [target for target in targets if target.exists() or target.is_symlink()]
            if collisions:
                if owner is not None:
                    owner.cleanup()
                raise FileExistsError(
                    "رفض الكتابة فوق ملفات موجودة: " + ", ".join(str(p) for p in collisions))

            stage = Path(tempfile.mkdtemp(prefix=".ocr_core_stage_", dir=out))
            created: list[Path] = []
            pages: list[LoadedPage] = []
            try:
                for i, target in enumerate(targets):
                    staged = stage / target.name
                    doc[i].get_pixmap(dpi=self.dpi).save(staged)
                    # Atomic and non-overwriting: fails if target appeared after preflight.
                    os.link(staged, target)
                    created.append(target)
                    pages.append(LoadedPage(i, target, path, self.dpi, owner))
            except Exception:
                for target in created:
                    try:
                        target.unlink()
                    except FileNotFoundError:
                        pass
                if owner is not None:
                    owner.cleanup()
                raise
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        return pages

def _import_pymupdf():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        pass
    try:
        import fitz
    except ImportError as exc:
        raise OptionalDependencyError(
            "تحميل PDF يحتاج PyMuPDF: pip install \"marathon-ocr-core[pdf]\"") from exc
    return fitz
