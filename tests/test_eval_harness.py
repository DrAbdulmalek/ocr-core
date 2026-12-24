"""اختبارات حزام قياس Phase 0 — عينات اصطناعية فقط، بلا أي محتوى خاص.

الاستيراد من ``src`` عبر sys.path حتى يعمل الملف من مجلد build
المستقل كما يعمل داخل المستودع (حيث pythonpath=src في pyproject).
"""

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    harness = importlib.import_module("ocr_core.eval.harness")
except ImportError:  # حزمة مثبّتة قديمة تظلّل src — حمّل من المسار مباشرة
    _spec = importlib.util.spec_from_file_location(
        "eval_harness_under_test", _SRC / "ocr_core" / "eval" / "harness.py"
    )
    harness = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(harness)


# ---------------------------------------------------------------------------
# التطبيع L0 / L1 / L2
# ---------------------------------------------------------------------------

def test_l0_nfc_and_whitespace_only():
    assert harness.normalize_l0("cafe\u0301") == "café"
    assert len(harness.normalize_l0("cafe\u0301")) == 4
    assert harness.normalize_l0("  أ\t ب\n\nج\u00a0د  ") == "أ ب ج د"
    # L0 لا يحذف تشكيلاً ولا تطويلاً
    assert harness.normalize_l0("بًـ") == "بًـ"


def test_l1_removes_diacritics_tatweel_and_bidi():
    assert harness.normalize_l1("السَّلَامُ عليــكم") == "السلام عليكم"
    assert harness.normalize_l1("هٰذا\u200f نص\u202a مخفي\u2066 الاتجاه\ufeff") == "هذا نص مخفي الاتجاه"
    assert harness.normalize_l1(None) == ""


def test_l1_does_not_fold_letters_or_hamza():
    text = "مدرسة على أحمد إلى مؤمن"
    assert harness.normalize_l1(text) == text


def test_l1_preserves_eastern_digits():
    assert harness.normalize_l1("٥٠٠ و ۵۰۰ و 500") == "٥٠٠ و ۵۰۰ و 500"


def test_l2_folds_for_search_only():
    assert harness.normalize_l2("أإآٱ ى ة") == "اااا ي ه"
    # ؤ/ئ لا تُطوى في L2
    assert harness.normalize_l2("مؤمن سائل") == "مؤمن سائل"


def test_normalize_rejects_unknown_level():
    with pytest.raises(ValueError):
        harness.normalize("نص", "L3")


# ---------------------------------------------------------------------------
# WER / CER وتفكيك S/D/I
# ---------------------------------------------------------------------------

def test_alignment_substitution_and_deletion():
    counts = harness.edit_counts(["a", "b", "c", "d"], ["a", "x", "c"])
    assert counts["substitutions"] == 1
    assert counts["deletions"] == 1
    assert counts["insertions"] == 0
    assert counts["correct"] == 2
    assert counts["rate"] == 0.5


def test_alignment_insertion():
    counts = harness.edit_counts(["a", "c"], ["a", "b", "c"])
    assert counts["insertions"] == 1
    assert counts["errors"] == 1


def test_wer_l1_vs_l2_and_search_only_tag():
    ref, hyp = "مدرسة كبيرة", "مدرسه كبيره"
    assert harness.wer(ref, hyp, "L1")["wer"] == 1.0
    assert harness.wer(ref, hyp, "L2")["wer"] == 0.0
    scored = harness.score_all_levels(ref, hyp)
    assert set(scored) == {"L0", "L1", "L2"}
    assert scored["L2"]["l2_search_only"] is True
    assert "warning" in scored["L2"]
    assert scored["L1"]["l2_search_only"] is False


def test_cer_excludes_spaces():
    assert harness.cer("ab cd", "ab cd")["ref_len"] == 4
    result = harness.cer("abcd", "abxd")
    assert result["substitutions"] == 1
    assert result["cer"] == 0.25


def test_empty_reference_rates():
    assert harness.wer("", "")["wer"] == 0.0
    result = harness.wer("", "كلمة زائدة")
    assert result["wer"] == 1.0
    assert result["insertions"] == 2


# ---------------------------------------------------------------------------
# همزة وأرقام منفصلة
# ---------------------------------------------------------------------------

def test_hamza_errors_separate():
    result = harness.hamza_errors("أحمد ذهب إلى المدرسة", "احمد ذهب الى المدرسة")
    assert result["ref_words"] == 2
    assert result["error_words"] == 2
    assert result["error_rate"] == 1.0


def test_hamza_inserted_and_none_rate():
    result = harness.hamza_errors("ذهب الولد", "ذهب الولد أحمد")
    assert result["ref_words"] == 0
    assert result["inserted_words"] == 1
    assert result["error_rate"] is None


def test_digit_errors_by_script_no_eastern_conversion():
    result = harness.digit_errors("الجرعة ٥٠٠ ملغ ثم 10", "الجرعة 500 ملغ ثم 10")
    assert result["ref_words"] == 2
    assert result["error_words"] == 1
    assert result["by_script"]["eastern"]["error_words"] == 1
    assert result["by_script"]["western"]["error_words"] == 0


# ---------------------------------------------------------------------------
# المقاطع الحرجة
# ---------------------------------------------------------------------------

def test_extract_critical_spans_kinds():
    spans = harness.extract_critical_spans("Metformin 500 mg, O2 ≤ 5, dose 10 IU")
    texts = [s["text"] for s in spans]
    kinds = [s["kind"] for s in spans]
    assert texts == ["Metformin 500 mg", "O2", "≤ 5", "10 IU"]
    assert kinds == ["drug_dose", "code", "comparison_dose", "dose"]


def test_critical_exact_match_o2_not_02():
    result = harness.critical_span_accuracy("O2 at 500 mg", "02 at 500 mg")
    assert result["total"] == 2
    assert result["matched"] == 1
    assert result["critical_errors"] == 1
    assert result["accuracy"] == 0.5


def test_critical_multiset_and_boundary():
    repeated = harness.critical_span_accuracy("5 mg ثم 5 mg", "5 mg")
    assert repeated["total"] == 2
    assert repeated["matched"] == 1
    # 5 mg داخل 15 mg ليست مطابقة
    inside = harness.critical_span_accuracy("5 mg", "15 mg")
    assert inside["matched"] == 0


def test_critical_no_spans_accuracy_is_none():
    result = harness.critical_span_accuracy("نص عادي", "نص عادي")
    assert result["total"] == 0
    assert result["accuracy"] is None


def test_critical_l2_refused_with_warning():
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        harness.critical_span_accuracy("500 mg", "500 mg", level="L2")


def test_critical_drug_lexicon():
    result = harness.critical_span_accuracy(
        "أعط Paracetamol الآن",
        "أعط Paracetamo1 الآن",
        drug_lexicon=["Paracetamol"],
    )
    assert result["total"] == 1
    assert result["matched"] == 0
    assert result["spans"][0]["kind"] == "drug"


def test_critical_arabic_dose_and_comparison_sign():
    result = harness.critical_span_accuracy("الجرعة ٥٠٠ ملغ و القيمة ≥ 10", "الجرعة ٥٠٠ ملغ و القيمة ≥ 10")
    assert result["total"] == 2
    assert result["accuracy"] == 1.0


# ---------------------------------------------------------------------------
# خلايا الجداول
# ---------------------------------------------------------------------------

def test_table_cells_exact_cer_dimensions_and_signs():
    ref = [(0, 0, "الاسم"), (0, 1, "≤ 5"), (1, 0, "أ"), (1, 1, "10 mg")]
    hyp = [(0, 0, "الاسم"), (0, 1, "> 5"), (1, 0, "أ")]
    result = harness.evaluate_table_cells(ref, hyp)
    assert result["ref_cells"] == 4
    assert result["matched_positions"] == 3
    assert result["missing_cells"] == 1
    assert result["exact_match_cells"] == 2
    assert result["cell_exact_match_rate"] == 0.5
    assert result["cell_cer"] > 0
    assert result["row_count_error"] == 0
    assert result["col_count_error"] == 0
    assert result["comparison_signs"]["ref_signs"] == 1
    assert result["comparison_signs"]["matched_signs"] == 0
    assert result["comparison_signs"]["sign_accuracy"] == 0.0


def test_table_cells_extra_row_and_dict_input():
    ref = [{"row": 0, "col": 0, "text": "a"}]
    hyp = [
        {"r": 0, "c": 0, "text": "a"},
        {"r": 1, "c": 0, "text": "b"},
        {"r": 1, "c": 1, "text": "c"},
    ]
    result = harness.evaluate_table_cells(ref, hyp)
    assert result["extra_cells"] == 2
    assert result["row_count_error"] == 1
    assert result["col_count_error"] == 1
    assert result["cell_exact_match_rate"] == 1.0
    assert result["extra_cell_chars"] == 2


def test_table_cells_duplicate_and_l2_refused():
    with pytest.raises(ValueError):
        harness.evaluate_table_cells([(0, 0, "a"), (0, 0, "b")], [])
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        harness.evaluate_table_cells([(0, 0, "a")], [(0, 0, "a")], level="L2")


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_single_deterministic_and_brackets_point():
    pages = [(100, 10), (100, 20), (100, 5), (100, 15)] * 5
    first = harness.bootstrap_wer_ci(pages, n_resamples=200, seed=7)
    second = harness.bootstrap_wer_ci(pages, n_resamples=200, seed=7)
    assert first == second
    assert first["wer"] == pytest.approx(0.125)
    assert first["ci_low"] <= first["wer"] <= first["ci_high"]
    assert first["n_resamples"] == 200


def test_bootstrap_identical_pages_zero_width():
    result = harness.bootstrap_wer_ci([(100, 10)] * 10, n_resamples=100)
    assert result["ci_low"] == result["ci_high"] == 0.1


def test_paired_bootstrap_diff_b_better():
    pages = [(100, 10, 5)] * 10
    result = harness.paired_bootstrap_wer_diff(pages, n_resamples=100, seed=3)
    assert result["wer_a"] == 0.1
    assert result["wer_b"] == 0.05
    assert result["diff_b_minus_a"] == pytest.approx(-0.05)
    assert result["ci_low"] == result["ci_high"] == pytest.approx(-0.05)
    assert result["p_value_two_sided"] == 0.0


def test_bootstrap_rejects_empty_and_zero_reference():
    with pytest.raises(ValueError):
        harness.bootstrap_wer_ci([])
    with pytest.raises(ValueError):
        harness.paired_bootstrap_wer_diff([(0, 0, 0)])


# ---------------------------------------------------------------------------
# مخطط العينة الذهبية
# ---------------------------------------------------------------------------

_SHA = "a" * 64


def test_golden_sample_valid_and_dict_roundtrip():
    sample = harness.validate_golden_sample(
        {
            "sample_id": "synthetic-001",
            "stratum": "table",
            "sha256": "A" * 64,
            "source_policy": "private_only",
            "language": "mixed",
        }
    )
    assert sample.sha256 == _SHA
    assert sample.to_dict()["stratum"] == "table"
    assert len(harness.STRATA) == 8


@pytest.mark.parametrize(
    "patch",
    [
        {"stratum": "unknown_stratum"},
        {"source_policy": "public"},
        {"sha256": "xyz"},
        {"sample_id": "bad id!"},
        {"language": "fr"},
        {"unexpected_field": 1},
    ],
)
def test_golden_sample_rejects_invalid(patch):
    data = {"sample_id": "synthetic-001", "stratum": "table", "sha256": _SHA}
    data.update(patch)
    with pytest.raises(ValueError):
        harness.validate_golden_sample(data)


def test_golden_manifest_counts_and_duplicates():
    manifest = [
        {"sample_id": "s-1", "stratum": "table", "sha256": "a" * 64},
        {"sample_id": "s-2", "stratum": "prose", "sha256": "b" * 64},
    ]
    summary = harness.validate_golden_manifest(manifest)
    assert summary["count"] == 2
    assert summary["by_stratum"]["table"] == 1
    assert "figure_label" in summary["missing_strata"]
    with pytest.raises(ValueError):
        harness.validate_golden_manifest(manifest + [manifest[0]])


# ---------------------------------------------------------------------------
# evaluate_pages
# ---------------------------------------------------------------------------

def _synthetic_pages():
    return [
        {
            "sample_id": "syn-001",
            "stratum": "prose",
            "reference": "أحمد أخذ 500 mg",
        },
        {
            "sample_id": "syn-002",
            "stratum": "table",
            "reference": "القيمة ≤ 5",
            "ref_cells": [(0, 0, "≤ 5"), (0, 1, "10 IU")],
        },
    ]


def test_evaluate_pages_structure_json_and_aggregates():
    result = harness.evaluate_pages(
        _synthetic_pages(),
        ["احمد أخذ 500 mg", "القيمة ≤ 5"],
    )
    json.dumps(result, ensure_ascii=False)  # قابل لتسلسل JSON
    assert result["page_count"] == 2
    assert result["l2_search_only"] is True
    assert set(result["by_stratum"]) == {"prose", "table"}
    # صفحة 1: كلمة همزة واحدة أخطأت من 4 كلمات إجمالاً في L1
    assert result["pages"][0]["hamza"]["error_words"] == 1
    assert result["total"]["levels"]["L1"]["wer"]["ref_len"] == 7
    assert result["total"]["levels"]["L1"]["wer"]["errors"] == 1
    assert result["total"]["critical_spans"]["total"] >= 2
    # لا فرضية خلايا → جدول مقابل خلايا فارغة
    assert result["pages"][1]["table"]["missing_cells"] == 2
    assert result["by_stratum"]["table"]["page_count"] == 1


def test_evaluate_pages_dict_hypotheses_cells_and_bootstrap():
    result = harness.evaluate_pages(
        _synthetic_pages(),
        {
            "syn-001": "أحمد أخذ 500 mg",
            "syn-002": {
                "text": "القيمة ≤ 5",
                "hyp_cells": [(0, 0, "≤ 5"), (0, 1, "10 IU")],
            },
        },
        include_bootstrap=True,
        n_resamples=100,
        seed=11,
    )
    assert result["total"]["levels"]["L1"]["wer"]["wer"] == 0.0
    assert result["pages"][1]["table"]["cell_exact_match_rate"] == 1.0
    ci = result["total"]["wer_l1_bootstrap_ci"]
    assert ci["ci_low"] == ci["ci_high"] == 0.0
    counts = harness.page_wer_counts(result)
    assert counts[0] == {"sample_id": "syn-001", "ref_words": 4, "errors": 0}


def test_evaluate_pages_rejects_bad_inputs():
    with pytest.raises(ValueError):
        harness.evaluate_pages(_synthetic_pages(), {"syn-001": "x"})  # فرضية ناقصة
    bad = _synthetic_pages()
    bad[0]["stratum"] = "not_a_stratum"
    with pytest.raises(ValueError):
        harness.evaluate_pages(bad, ["x", "y"])
    with pytest.raises(ValueError):
        harness.evaluate_pages([], [])


def test_harness_has_no_ocr_core_imports():
    source = (_SRC / "ocr_core" / "eval" / "harness.py").read_text(encoding="utf-8")
    assert "from ocr_core" not in source
    assert "import ocr_core" not in source
