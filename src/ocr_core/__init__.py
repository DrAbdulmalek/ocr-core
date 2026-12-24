"""ocr-core — the central OCR package.

Stable consumer import surface (centralization phase 1)::

    from ocr_core import OCREngine, OCRResult, __version__
    from ocr_core.engines.registry import get_engine, list_engines

``OCREngine``/``OCRResult`` are loaded lazily (PEP 562) so importing
``ocr_core`` alone never pulls in an engine or an optional dependency.
"""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("marathon-ocr-core")
except PackageNotFoundError:  # source checkout without installation
    __version__ = "0.0.0.dev0"

__all__ = ["OCREngine", "OCRResult", "__version__"]


def __getattr__(name: str):
    if name in ("OCREngine", "OCRResult"):
        from ocr_core.engines.base import OCREngine, OCRResult

        return {"OCREngine": OCREngine, "OCRResult": OCRResult}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
