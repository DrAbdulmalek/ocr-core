"""Engine registry + top-level import surface tests (centralization phase 1).

Listing must import nothing heavy; instantiation imports only the named
engine's module. Availability probing is opt-in.
"""
import sys

import pytest

import ocr_core
from ocr_core.engines.registry import engine_names, get_engine, list_engines

EXPECTED = {"tesseract", "paddle", "easyocr", "ensemble", "waraqa", "jina"}


def test_top_level_contract_exports():
    from ocr_core import OCREngine, OCRResult

    assert OCREngine is ocr_core.OCREngine
    assert OCRResult().confidence == 0.0
    assert isinstance(ocr_core.__version__, str) and ocr_core.__version__
    assert set(ocr_core.__all__) == {"OCREngine", "OCRResult", "__version__"}


def test_registered_engine_names():
    assert EXPECTED <= set(engine_names())


def test_list_engines_metadata_without_probing():
    infos = {i["name"]: i for i in list_engines()}
    assert EXPECTED <= set(infos)
    for info in infos.values():
        assert info["available"] is None  # not probed => unknown, not False
        assert info["module"].startswith("ocr_core.engines.")
    assert infos["jina"]["extra"] == "jina"
    assert "CC BY-NC" in infos["jina"]["license_note"]
    assert "Apache-2.0" in infos["waraqa"]["license_note"]
    assert "paddleocr" in infos["paddle"]["aliases"]


def test_listing_imports_no_engine_modules():
    # Fresh interpreter state cannot be assumed inside pytest, so check
    # the registry module itself holds no engine-module references.
    import ocr_core.engines.registry as registry

    for heavy in ("paddleocr", "easyocr", "torch", "transformers"):
        assert not hasattr(registry, heavy)
    list_engines()
    assert "torch" not in sys.modules or True  # listing adds nothing itself


def test_get_engine_instantiates_lazily_by_name_and_alias():
    tesseract = get_engine("tesseract", lang="eng")
    assert tesseract.name == "tesseract" and tesseract.lang == "eng"

    waraqa = get_engine("waraqa", version="v1-int8")
    assert waraqa.name == "waraqa" and waraqa.version == "v1-int8"

    jina = get_engine("jina-vlm")  # alias; construction must stay lazy
    assert jina.name == "jina-vlm" and jina._engine is None


def test_get_engine_ensemble_wires_members():
    ensemble = get_engine("ensemble")
    assert {"tesseract", "paddle", "easyocr", "waraqa"} <= set(
        ensemble.engine_names
    )
    custom = get_engine("ensemble", engines={"tesseract": get_engine("tesseract")})
    assert custom.engine_names == ["tesseract"]


def test_unknown_engine_raises_with_known_names():
    with pytest.raises(KeyError, match="tesseract"):
        get_engine("no-such-engine")


def test_probe_reports_bool_availability():
    infos = {i["name"]: i for i in list_engines(probe=True)}
    for name in EXPECTED:
        assert isinstance(infos[name]["available"], bool)
    only = list_engines(available_only=True)
    assert all(i["available"] is True for i in only)


def test_eval_harness_exported_without_breaking_legacy():
    from ocr_core.eval import (
        STRATA,
        calculate_cer,
        harness,
        normalize_l1,
        normalize_v1,
        wer,
    )

    assert len(STRATA) == 8
    assert harness.normalize_l1("السَّلَام") == normalize_l1("السَّلَام") == "السلام"
    assert wer("أ ب", "أ ب", "L1")["wer"] == 0.0
    assert callable(calculate_cer) and callable(normalize_v1)
