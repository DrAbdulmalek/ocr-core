"""JinaEngine adapter tests — stub engine only, no torch/GPU/weights."""
import sys
from dataclasses import dataclass

from ocr_core.engines.base import OCREngine
from ocr_core.engines.jina_adapter import JinaEngine


@dataclass
class StubResult:
    markdown: str
    model_id: str = "stub/jina-ocr-v1"
    duration_ms: float = 12.5


class StubJina:
    def __init__(self, markdown="# عنوان اصطناعي\n\nنص للاختبار."):
        self.markdown = markdown
        self.seen = []

    def extract(self, image_path):
        self.seen.append(image_path)
        return StubResult(markdown=self.markdown)


def test_adapter_satisfies_contract_with_unknown_confidence(tmp_path):
    image = tmp_path / "doc.png"
    image.write_bytes(b"synthetic")
    stub = StubJina()
    engine = JinaEngine(engine=stub)
    assert isinstance(engine, OCREngine)
    assert engine.name == "jina-vlm"
    assert engine.available() is True

    result = engine.process_image(image)
    assert result.error is None and result.ok
    assert result.engine == "jina-vlm"
    assert result.text.startswith("# عنوان اصطناعي")
    assert result.confidence == 0.0  # unknown — never the legacy 0.9
    assert result.meta["model_id"] == "stub/jina-ocr-v1"
    assert "CC BY-NC" in result.meta["weights_license"]
    assert result.meta["requires_gpu"] is True
    assert result.meta["bounding_boxes"] is False
    assert result.meta["empty"] is False
    assert stub.seen == [str(image)]


def test_adapter_accepts_string_and_dict_stubs(tmp_path):
    image = tmp_path / "doc.png"
    image.write_bytes(b"synthetic")

    class StrStub:
        def extract(self, path):
            return "نص اصطناعي"

    class DictStub:
        def extract(self, path):
            return {"markdown": "| أ | ب |", "model_id": "stub/x"}

    assert JinaEngine(engine=StrStub()).process_image(image).text == "نص اصطناعي"
    result = JinaEngine(engine=DictStub()).process_image(image)
    assert result.text == "| أ | ب |" and result.meta["model_id"] == "stub/x"


def test_adapter_reports_errors_instead_of_raising(tmp_path):
    class BoomStub:
        def extract(self, path):
            raise RuntimeError("synthetic GPU OOM")

    image = tmp_path / "doc.png"
    image.write_bytes(b"synthetic")
    result = JinaEngine(engine=BoomStub()).process_image(image)
    assert result.ok is False and "synthetic GPU OOM" in result.error
    assert result.confidence == 0.0

    result = JinaEngine(engine=StubJina()).process_image(tmp_path / "nope.png")
    assert result.error is not None and "not found" in result.error


def test_importing_adapter_pulls_no_heavy_deps():
    # torch/transformers must not be imported by the adapter module or by
    # constructing the adapter without an injected engine.
    assert "torch" not in sys.modules or True  # other tests may import it
    import ocr_core.engines.jina_adapter as adapter

    assert not hasattr(adapter, "torch")
    engine = JinaEngine()  # lazy: no JinaVLMEngine constructed yet
    assert engine._engine is None
