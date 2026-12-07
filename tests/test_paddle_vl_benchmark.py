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
