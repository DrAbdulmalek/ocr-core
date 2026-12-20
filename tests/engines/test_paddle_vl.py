from __future__ import annotations

import sys
import types

from ocr_core.engines.paddle_vl import PaddleOCRVL18Engine


class FakePage:
    def __init__(self, markdown, payload=None):
        self.markdown = markdown
        self.json = payload or {}


def _model_dirs(tmp_path, names=("layout", "vl")):
    result = {}
    for name in names:
        path = tmp_path / name
        path.mkdir()
        (path / "model.pdparams").write_text("synthetic", encoding="utf-8")
        result[name] = path
    return result


def _engine(dirs, **kwargs):
    return PaddleOCRVL18Engine(
        layout_detection_model_dir=dirs["layout"],
        vl_rec_model_dir=dirs["vl"],
        **kwargs,
    )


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


def test_missing_local_model_dirs_fail_closed_before_provider_init(tmp_path, monkeypatch):
    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic-only-placeholder")
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = PaddleOCRVL18Engine().process_image(image)
    assert not result.ok
    assert "pre-staged local model directory" in result.error
    assert calls == []


def test_process_image_passes_only_local_model_dirs_and_defaults_off(tmp_path, monkeypatch):
    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic-only-placeholder")
    dirs = _model_dirs(tmp_path)
    calls = {}

    class FakePipeline:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def predict(self, path, **kwargs):
            calls["predict"] = kwargs
            return [FakePage(
                {"markdown_texts": ["# تقرير", "نص اصطناعي"]},
                {"parsing_res_list": [
                    {"block_label": "title", "block_content": "تقرير", "block_order": 0}
                ]},
            )]

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = _engine(dirs).process_image(image)
    assert result.ok
    assert result.text == "# تقرير\n\nنص اصطناعي"
    assert result.confidence == 0.0
    assert result.meta["confidence_status"] == "unknown"
    assert result.meta["local_model_assets"] is True
    assert calls["init"]["pipeline_version"] == "v1.8"
    assert calls["init"]["layout_detection_model_dir"] == str(dirs["layout"].resolve())
    assert calls["init"]["vl_rec_model_dir"] == str(dirs["vl"].resolve())
    assert calls["init"]["use_doc_orientation_classify"] is False
    assert calls["init"]["use_doc_unwarping"] is False
    assert calls["predict"] == {
        "use_layout_deform": False,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
    }


def test_enabled_optional_models_require_local_dirs(tmp_path, monkeypatch):
    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic-only-placeholder")
    dirs = _model_dirs(tmp_path)
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = _engine(dirs, use_doc_orientation_classify=True).process_image(image)
    assert not result.ok
    assert "doc_orientation_classify_model_dir" in result.error
    assert calls == []


def test_optional_model_dirs_are_passed_when_enabled(tmp_path, monkeypatch):
    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic-only-placeholder")
    dirs = _model_dirs(tmp_path, ("layout", "vl", "orientation", "unwarping"))
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def predict(self, path, **kwargs):
            return [FakePage({"text": "synthetic output"})]

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    engine = _engine(
        dirs,
        doc_orientation_classify_model_dir=dirs["orientation"],
        doc_unwarping_model_dir=dirs["unwarping"],
        use_doc_orientation_classify=True,
        use_doc_unwarping=True,
    )
    result = engine.process_image(image)
    assert result.ok
    assert calls[0]["doc_orientation_classify_model_dir"] == str(dirs["orientation"].resolve())
    assert calls[0]["doc_unwarping_model_dir"] == str(dirs["unwarping"].resolve())


def test_symlink_model_dir_is_rejected(tmp_path, monkeypatch):
    image = tmp_path / "synthetic.png"
    image.write_bytes(b"synthetic-only-placeholder")
    dirs = _model_dirs(tmp_path)
    link = tmp_path / "layout-link"
    link.symlink_to(dirs["layout"], target_is_directory=True)
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = PaddleOCRVL18Engine(
        layout_detection_model_dir=link,
        vl_rec_model_dir=dirs["vl"],
    ).process_image(image)
    assert not result.ok
    assert "must not be a symlink" in result.error
    assert calls == []


def test_pdf_restructuring_requires_local_bundle(tmp_path, monkeypatch):
    pdf = tmp_path / "synthetic.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    dirs = _model_dirs(tmp_path)
    monkeypatch.delenv("PADDLEX_DOC_POSTPROCESS_MODELS", raising=False)
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = _engine(dirs, restructure_pages=True).process_pdf(pdf)
    assert not result.ok
    assert "PADDLEX_DOC_POSTPROCESS_MODELS" in result.error
    assert calls == []


def test_pdf_restructuring_uses_local_bundle_when_configured(tmp_path, monkeypatch):
    pdf = tmp_path / "synthetic.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    dirs = _model_dirs(tmp_path)
    bundle = tmp_path / "postprocess"
    bundle.mkdir()
    (bundle / "bundle.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PADDLEX_DOC_POSTPROCESS_MODELS", str(bundle))

    calls = {"restructured": 0}

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def predict(self, path, **kwargs):
            return [FakePage({"text": "صفحة 1"}), FakePage({"text": "صفحة 2"})]

        def restructure_pages(self, pages):
            calls["restructured"] += 1
            return [FakePage({"text": "مستند معاد التنظيم"})]

    monkeypatch.setitem(
        sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline)
    )
    result = _engine(dirs, restructure_pages=True).process_pdf(pdf)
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
