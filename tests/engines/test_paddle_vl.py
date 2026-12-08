from __future__ import annotations

import sys
import types

from ocr_core.engines.paddle_vl import PaddleOCRVL18Engine


class FakePage:
    def __init__(self, markdown, payload=None):
        self.markdown = markdown
        self.json = payload or {}


def test_adapter_import_is_lazy_and_confidence_is_unknown():
    engine = PaddleOCRVL18Engine()
    assert engine._pipeline is None
    assert engine.name == "paddleocr-vl-1.8"


def test_extract_markdown_text_and_layout_blocks():
    page = FakePage(
        {"markdown_texts": ["# عنوان", "فقرة عربية"]},
        {"res": {"parsing_res_list": [
            {
                "block_bbox": [1, 2, 3, 4],
                "block_label": "title",
                "block_content": "عنوان",
                "block_id": 0,
                "block_order": 0,
                "ignored_payload": "must not leak",
            }
        ]}},
    )
    text, blocks = PaddleOCRVL18Engine._extract_page(page)
    assert text == "# عنوان\n\nفقرة عربية"
    assert blocks == [{
        "block_bbox": [1, 2, 3, 4],
        "block_label": "title",
        "block_content": "عنوان",
        "block_id": 0,
        "block_order": 0,
    }]


def test_extract_text_from_layout_blocks_when_markdown_missing():
    page = FakePage({}, {"parsing_res_list": [
        {"block_label": "text", "block_content": "نص طبي"}
    ]})
    text, blocks = PaddleOCRVL18Engine._extract_page(page)
    assert text == "نص طبي"
    assert len(blocks) == 1


def test_process_image_uses_v18_and_preserves_structured_metadata(tmp_path, monkeypatch):
    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic-only-placeholder")

    class FakePipeline:
        def __init__(self, **kwargs):
            assert kwargs == {"pipeline_version": "v1.8"}

        def predict(self, path, **kwargs):
            assert path == str(image)
            assert kwargs == {
                "use_layout_deform": True,
                "use_doc_orientation_classify": True,
                "use_doc_unwarping": True,
            }
            return [FakePage(
                {"markdown_texts": ["# تقرير", "نص اصطناعي"]},
                {"parsing_res_list": [
                    {"block_label": "title", "block_content": "تقرير", "block_order": 0}
                ]},
            )]

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = PaddleOCRVL18Engine().process_image(image)
    assert result.ok
    assert result.text == "# تقرير\n\nنص اصطناعي"
    assert result.confidence == 0.0
    assert result.meta["confidence_status"] == "unknown"
    assert result.meta["model"] == "PaddleOCR-VL-1.8-0.9B"
    assert result.meta["page_results"][0]["layout_blocks"][0]["block_label"] == "title"


def test_pdf_restructuring_is_opt_in(tmp_path, monkeypatch):
    pdf = tmp_path / "synthetic.pdf"
    pdf.write_bytes(b"%PDF-synthetic")

    calls = {"restructured": 0}

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def predict(self, path, **kwargs):
            assert kwargs["use_layout_deform"] is True
            return [FakePage({"text": "صفحة 1"}), FakePage({"text": "صفحة 2"})]

        def restructure_pages(self, pages):
            calls["restructured"] += 1
            return [FakePage({"text": "مستند معاد التنظيم"})]

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = PaddleOCRVL18Engine(restructure_pages=True).process_pdf(pdf)
    assert result.ok
    assert calls["restructured"] == 1
    assert result.text == "مستند معاد التنظيم"
    assert result.pages == 1
    assert result.meta["restructure_pages"] is True


def test_max_pages_is_not_silently_ignored(tmp_path):
    pdf = tmp_path / "synthetic.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    result = PaddleOCRVL18Engine().process_pdf(pdf, max_pages=1)
    assert not result.ok
    assert "max_pages is not supported" in result.error


def test_missing_file_does_not_load_model():
    engine = PaddleOCRVL18Engine()
    result = engine.process_image("/definitely/missing/paddle-vl-test.png")
    assert not result.ok
    assert "file not found" in result.error
    assert engine._pipeline is None
