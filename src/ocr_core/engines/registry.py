"""Engine registry — one lazy discovery point for every OCR engine.

Centralization phase 1: consumers (clipboard tools, intelli-file-manager,
omni-medical-suite, dictionary pipelines, handwriting) should not each
hard-code engine imports. They ask the registry::

    from ocr_core.engines.registry import get_engine, list_engines

    engine = get_engine("waraqa")          # imports only that engine
    infos = list_engines()                 # metadata, imports nothing
    infos = list_engines(probe=True)       # + real availability

Laziness is the contract: registering/listing an engine must not import
its optional dependencies (paddleocr, easyocr, torch, …). A factory is
only invoked by :func:`get_engine` (or by an availability probe), and
each engine module itself keeps its heavy imports inside methods.

Availability semantics: ``available`` is ``None`` when not probed, a bool
after probing. Probing instantiates the engine and calls its
``available()``; for paddle/easyocr/jina that imports the optional
dependency, so probing is opt-in — never a side effect of listing.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ocr_core.engines.base import OCREngine


@dataclass(frozen=True)
class EngineInfo:
    """Static registration record for one engine."""

    name: str
    module: str
    class_name: str
    description: str = ""
    extra: Optional[str] = None  # pip extra that provides the dependency
    license_note: str = ""
    aliases: tuple = field(default_factory=tuple)

    def to_dict(self, available: Optional[bool] = None) -> dict:
        return {
            "name": self.name,
            "module": self.module,
            "class_name": self.class_name,
            "description": self.description,
            "extra": self.extra,
            "license_note": self.license_note,
            "aliases": list(self.aliases),
            "available": available,
        }


_REGISTRY: dict[str, EngineInfo] = {}
_FACTORIES: dict[str, Callable[..., OCREngine]] = {}
_ALIASES: dict[str, str] = {}


def register_engine(
    info: EngineInfo,
    factory: Optional[Callable[..., OCREngine]] = None,
) -> EngineInfo:
    """Register (or replace) an engine. ``factory`` defaults to importing
    ``info.module`` and instantiating ``info.class_name`` lazily."""
    _REGISTRY[info.name] = info
    if factory is not None:
        _FACTORIES[info.name] = factory
    else:
        _FACTORIES.pop(info.name, None)
    for alias in info.aliases:
        _ALIASES[alias] = info.name
    return info


def _canonical(name: str) -> str:
    key = str(name).strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown OCR engine {name!r}; registered engines: {known}")
    return key


def get_engine(name: str, **kwargs: Any) -> OCREngine:
    """Instantiate the named engine, importing only its module.

    ``get_engine("ensemble")`` without an ``engines=`` mapping wires the
    ensemble with the concrete registered engines (tesseract, paddle,
    easyocr, waraqa); unavailable members report per-engine errors in
    the ensemble result instead of aborting it. Pass ``engines={...}``
    to override the membership.
    """
    key = _canonical(name)
    factory = _FACTORIES.get(key)
    if factory is not None:
        return factory(**kwargs)
    info = _REGISTRY[key]
    if key == "ensemble" and "engines" not in kwargs:
        kwargs["engines"] = {
            member: get_engine(member)
            for member in ("tesseract", "paddle", "easyocr", "waraqa")
        }
    module = importlib.import_module(info.module)
    return getattr(module, info.class_name)(**kwargs)


def _probe(name: str) -> bool:
    try:
        return bool(get_engine(name).available())
    except Exception:
        return False


def list_engines(
    probe: bool = False,
    available_only: bool = False,
) -> list[dict]:
    """List registered engines as plain dicts (JSON-friendly).

    With ``probe=False`` (default) nothing is imported and each entry's
    ``available`` is ``None``. With ``probe=True`` each engine is
    instantiated and asked; ``available_only=True`` implies probing and
    filters to engines usable in this environment.
    """
    if available_only:
        probe = True
    infos = []
    for name in sorted(_REGISTRY):
        available = _probe(name) if probe else None
        if available_only and not available:
            continue
        infos.append(_REGISTRY[name].to_dict(available=available))
    return infos


def engine_names() -> list[str]:
    """Registered canonical engine names, sorted. Imports nothing."""
    return sorted(_REGISTRY)


# -- built-in registrations (metadata only; no engine module is imported) --

for _info in (
    EngineInfo(
        name="tesseract",
        module="ocr_core.engines.tesseract",
        class_name="TesseractEngine",
        description="Tesseract LSTM (ara+eng); confidence unknown (0.0)",
        extra="tesseract",
        license_note="Apache-2.0 (external binary + pytesseract)",
    ),
    EngineInfo(
        name="paddle",
        module="ocr_core.engines.paddle",
        class_name="PaddleEngine",
        description="PaddleOCR with Arabic/medical detection settings; real confidence",
        extra="paddle",
        license_note="Apache-2.0",
        aliases=("paddleocr",),
    ),
    EngineInfo(
        name="easyocr",
        module="ocr_core.engines.easyocr",
        class_name="EasyOCREngine",
        description="EasyOCR Arabic/English; real confidence",
        extra="easyocr",
        license_note="Apache-2.0",
        aliases=("easy-ocr",),
    ),
    EngineInfo(
        name="ensemble",
        module="ocr_core.engines.ensemble",
        class_name="EnsembleEngine",
        description="Runs member engines and ranks results; unknown-confidence tier kept separate",
        license_note="MIT (this package)",
    ),
    EngineInfo(
        name="waraqa",
        module="ocr_core.engines.waraqa",
        class_name="WaraqaEngine",
        description="External waraqa CLI for Arabic book pages; confidence unknown (0.0)",
        license_note="Apache-2.0 (external CLI; no weights bundled)",
    ),
    EngineInfo(
        name="jina",
        module="ocr_core.engines.jina_adapter",
        class_name="JinaEngine",
        description="jina-ocr-v1 VLM document-to-Markdown; confidence unknown (0.0), GPU",
        extra="jina",
        license_note="Weights CC BY-NC 4.0 (non-commercial); code MIT",
        aliases=("jina-vlm", "jina-ocr-v1"),
    ),
):
    register_engine(_info)

__all__ = [
    "EngineInfo",
    "engine_names",
    "get_engine",
    "list_engines",
    "register_engine",
]
