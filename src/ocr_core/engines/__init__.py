"""Engines subpackage — base protocol + lazy registry (optional deps stay lazy).

    from ocr_core.engines import get_engine, list_engines
    engine = get_engine("waraqa")  # imports only that engine's module
"""
from ocr_core.engines.base import OCRResult, OCREngine  # noqa: F401
from ocr_core.engines.registry import engine_names, get_engine, list_engines  # noqa: F401

__all__ = [
    "OCRResult",
    "OCREngine",
    "engine_names",
    "get_engine",
    "list_engines",
]
