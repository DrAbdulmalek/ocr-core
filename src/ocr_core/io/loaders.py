"""Unified document loading: images as-is, PDF pages rendered to PNG."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

@dataclass
class LoadedPage:
    index: int
    image_path: Path

class DocumentLoader:
    def __init__(self, dpi=300):
        self.dpi = dpi
    def load(self, path, out_dir=None):
        path = Path(path)
        if path.suffix.lower() != ".pdf":
            return [LoadedPage(0, path)]
        try:
            import fitz
        except ImportError as e:
            raise RuntimeError("PDF loading needs pymupdf: pip install pymupdf") from e
        out = Path(out_dir or path.parent)
        out.mkdir(parents=True, exist_ok=True)
        pages = []
        with fitz.open(path) as doc:
            for i, page in enumerate(doc):
                img = out / f"{path.stem}_p{i+1:04d}.png"
                page.get_pixmap(dpi=self.dpi).save(img)
                pages.append(LoadedPage(i, img))
        return pages
