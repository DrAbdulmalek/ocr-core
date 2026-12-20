from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_paddle_vl.py"
SPEC = importlib.util.spec_from_file_location("benchmark_paddle_vl", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_arabic_normalization_and_character_word_error_rates():
    assert MODULE.normalize_arabic("إِبْرَاهِيمـ ى") == "ابراهيم ي"
    assert MODULE.error_rate("دواء جديد", "دواء جديد") == 0
    assert MODULE.error_rate("دواء جديد", "دواء", words=True) == 0.5


def test_empty_reference_is_explicitly_penalized():
    assert MODULE.error_rate("", "نص") == 1.0
    assert MODULE.error_rate("", "") == 0.0


def test_markdown_table_cells_skip_separator_rows():
    text = "| الدواء | الجرعة |\n|---|---|\n| دواء أ | 5 mg |"
    assert MODULE._markdown_table_cells(text) == ["الدواء", "الجرعة", "دواء ا", "5 mg"]


def test_exact_medication_and_dose_checks_are_separate():
    hits, total = MODULE._exact_phrase_rate(["دواء أ", "دواء ب"], "تم وصف دواء أ بجرعة 5 mg")
    assert (hits, total) == (1, 2)


def test_label_precision_recall_empty_and_nonempty():
    assert MODULE._precision_recall(["title", "table"], ["title"]) == (1.0, 0.5)
    assert MODULE._precision_recall([], []) == (1.0, 1.0)


def test_manifest_rejects_unbounded_batches_and_unapproved_strata(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        '{"path":"a.png","stratum":"synthetic_other","reference_text":"x"}\n'
        '{"path":"b.png","stratum":"patient_name_or_identifier","reference_text":"y"}\n',
        encoding="utf-8",
    )
    try:
        MODULE._load_manifest(manifest)
    except ValueError as exc:
        assert "unsupported stratum category" in str(exc)
    else:
        raise AssertionError("unapproved stratum must be rejected")

    manifest.write_text(
        "".join(
            '{"path":"case-%02d.png","stratum":"synthetic_other","reference_text":"x"}\n' % i
            for i in range(34)
        ),
        encoding="utf-8",
    )
    try:
        MODULE._load_manifest(manifest)
    except ValueError as exc:
        assert "limit of 33" in str(exc)
    else:
        raise AssertionError("more than 33 cases must be rejected")


def test_manifest_rejects_non_image_extensions(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        '{"path":"payload.txt","stratum":"synthetic_other","reference_text":"x"}\n',
        encoding="utf-8",
    )
    try:
        MODULE._load_manifest(manifest)
    except ValueError as exc:
        assert "unsupported file extension" in str(exc)
    else:
        raise AssertionError("non-image extension must be rejected")


def test_case_paths_cannot_escape_manifest_directory(tmp_path):
    manifest = tmp_path / "corpus" / "manifest.jsonl"
    manifest.parent.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"synthetic")
    try:
        MODULE._resolve_case_path(manifest, "../outside.png")
    except ValueError as exc:
        assert "escapes the manifest directory" in str(exc)
    else:
        raise AssertionError("path traversal must be rejected")


def test_run_emits_aggregate_only_and_keeps_case_content_private(tmp_path, monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    import ocr_core.engines.paddle_vl as paddle_vl

    image = tmp_path / "PRIVATE_PATH_SENTINEL.png"
    image.write_bytes(b"synthetic-image-placeholder")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({
            "path": image.name,
            "stratum": "synthetic_other",
            "reference_text": "PRIVATE_REFERENCE_SENTINEL",
            "medication_names": ["PRIVATE_MEDICATION_SENTINEL"],
        }) + "\n",
        encoding="utf-8",
    )

    class FakeEngine:
        name = "paddleocr-vl-1.8"

        def __init__(self, device=None, layout_detection_model_dir=None, vl_rec_model_dir=None):
            assert layout_detection_model_dir == "/models/layout"
            assert vl_rec_model_dir == "/models/vl"

        def process_image(self, path):
            return SimpleNamespace(
                ok=True,
                text="PRIVATE_OCR_SENTINEL",
                meta={"page_results": []},
            )

    monkeypatch.setattr(paddle_vl, "PaddleOCRVL18Engine", FakeEngine)
    output = tmp_path / "aggregate.json"
    MODULE.run(
        manifest, output, None, engine_name="paddle-vl",
        layout_model_dir=Path("/models/layout"),
        vl_rec_model_dir=Path("/models/vl"),
    )
    stdout = capsys.readouterr().out
    report_text = output.read_text(encoding="utf-8")
    for secret in (
        "PRIVATE_PATH_SENTINEL",
        "PRIVATE_REFERENCE_SENTINEL",
        "PRIVATE_MEDICATION_SENTINEL",
        "PRIVATE_OCR_SENTINEL",
    ):
        assert secret not in stdout
        assert secret not in report_text
    assert '"cases_succeeded": 1' in stdout
    assert '"per_stratum"' in stdout
    assert '"synthetic_other"' in stdout


def test_critical_phrase_matching_uses_token_boundaries():
    assert MODULE._exact_phrase_rate(["5 mg"], "15 mg and 5 mg") == (1, 1)
    assert MODULE._exact_phrase_rate(["دواء"], "دواءان") == (0, 1)
    assert MODULE._exact_phrase_rate(["دواء"], "دواء موصوف") == (1, 1)


def test_manifest_rejects_unknown_fields_absolute_paths_and_bad_annotations(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    invalid_rows = [
        '{"path":"a.png","stratum":"synthetic_other","patient_id":"x"}',
        '{"path":"/tmp/a.png","stratum":"synthetic_other"}',
        '{"path":"a.png","stratum":"synthetic_other","dose_units":"5 mg"}',
        '{"path":"a.png","stratum":["synthetic_other"]}',
    ]
    for row in invalid_rows:
        manifest.write_text(row + "\n", encoding="utf-8")
        try:
            MODULE._load_manifest(manifest)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid manifest schema must be rejected")


def test_reading_order_requires_exact_sequence_including_no_extra_blocks():
    expected = ["title", "text"]
    assert MODULE._reading_order_matches(expected, ["title", "text"])
    assert not MODULE._reading_order_matches(expected, ["title", "text", "footer"])
    assert not MODULE._reading_order_matches(expected, ["text", "title"])


def test_engine_factory_requires_local_paddle_vl_model_dirs():
    try:
        MODULE._make_engine("paddle-vl", "cpu")
    except ValueError as exc:
        assert "--layout-model-dir" in str(exc)
    else:
        raise AssertionError("PaddleOCR-VL must require explicit local model directories")


def test_engine_factory_passes_local_paths_to_paddle_vl(monkeypatch):
    import ocr_core.engines.paddle_vl as paddle_vl

    class FakeEngine:
        name = "paddleocr-vl-1.8"

        def __init__(self, device=None, layout_detection_model_dir=None, vl_rec_model_dir=None):
            assert device == "cpu"
            assert layout_detection_model_dir == Path("/models/layout")
            assert vl_rec_model_dir == Path("/models/vl")

    monkeypatch.setattr(paddle_vl, "PaddleOCRVL18Engine", FakeEngine)
    assert MODULE._make_engine(
        "paddle-vl", "cpu", Path("/models/layout"), Path("/models/vl")
    ).name == "paddleocr-vl-1.8"


def test_engine_factory_selects_existing_non_vl_adapters():
    assert MODULE._make_engine("paddle-legacy", "cpu").name == "paddle"
    assert MODULE._make_engine("easyocr", "cpu").name == "easyocr"
    assert MODULE._make_engine("tesseract", None).name == "tesseract"


def test_engine_factory_rejects_unsupported_device_combinations():
    for name, device in (("paddle-legacy", "npu"), ("easyocr", "xpu"), ("tesseract", "gpu")):
        try:
            MODULE._make_engine(name, device)
        except ValueError:
            pass
        else:
            raise AssertionError("unsupported engine/device pair must be rejected")


def test_structure_metrics_are_not_required_from_text_only_engines():
    # Text-only baselines expose no layout blocks; structural support is N/A,
    # not a measured zero-accuracy result.
    assert MODULE._reading_order_matches([], [])
