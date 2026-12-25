"""اختبارات اصطناعية لأفكار Gemini: مقاييس ترتيب، تخطيط، اقتراحات معجمية."""
from __future__ import annotations

import pytest

from ocr_core.eval.order_metrics import (
    bow_f1,
    critical_span_exact,
    insertion_hallucination,
)
from ocr_core.postprocess.lexical_suggestions import (
    attach_to_meta,
    suggest_lexical,
    visual_cost,
    zero_touch_reason,
)
from ocr_core.layout_prototypes import (
    detect_orientation_axis,
    ink_from_image,
    mask_figure_labels,
    split_columns_rtl,
    table_grid_cells,
)

# ---------------------------------------------------------------- metrics


def test_bow_ignores_order_but_counts_repeats():
    ref = "الكسور العلاج الكسور"
    shuffled = "العلاج الكسور الكسور"
    assert bow_f1(ref, shuffled)["f1"] == 1.0
    missing_repeat = bow_f1(ref, "العلاج الكسور")
    assert missing_repeat["fn"] == 1
    assert missing_repeat["recall"] == pytest.approx(2 / 3)


def test_bow_empty_edges():
    assert bow_f1("", "")["f1"] == 1.0
    assert bow_f1("كلمة", "")["f1"] == 0.0
    assert bow_f1("", "كلمة")["f1"] == 0.0


def test_insertion_and_hallucination():
    ref = "علاج الكسور بالجبس"
    hyp = "علاج الكسور بالجبس زقزقةقزق"
    out = insertion_hallucination(ref, hyp)
    assert out["insertions"] == 1
    assert out["insertion_ratio"] == pytest.approx(1/3)
    assert out["hallucinated"] == 1
    # كلمة مشوّهة بحرف واحد ليست هلوسة
    near = insertion_hallucination(ref, "علاج الكسور بالجبش")
    assert near["hallucinated"] == 0


def test_critical_span_exact_counts_extra_and_missed():
    ref = "Metformin 500 mg و O2"
    ok = critical_span_exact(ref, "O2 ثم Metformin 500 mg")
    assert ok["matched"] >= 2 and ok["missed"] == 0 and ok["extra"] == 0
    changed = critical_span_exact(ref, "Metformin 5OO mg و O2")
    assert changed["missed"] >= 1
    invented = critical_span_exact("علاج", "علاج 500 mg")
    assert invented["extra"] >= 1 and invented["precision"] == 0.0
    with pytest.raises(ValueError):
        critical_span_exact(ref, ref, level="L2")


# ----------------------------------------------------------------- layout


def _blank(h, w):
    return [[False] * w for _ in range(h)]


def test_orientation_axis_horizontal_vs_vertical_and_blank():
    horiz = _blank(20, 40)
    for y in (2, 6, 10, 14):
        for x in range(2, 38):
            horiz[y][x] = True
    assert detect_orientation_axis(horiz)["axis"] == "horizontal"
    vert = [list(row) for row in zip(*horiz)]
    out = detect_orientation_axis(vert)
    assert out["axis"] == "vertical" and out["ambiguous_opposite"] is True
    assert detect_orientation_axis(_blank(5, 5))["axis"] is None


def test_split_columns_rtl_right_first():
    img = _blank(10, 41)
    for y in range(1, 9):
        for x in list(range(0, 15)) + list(range(26, 41)):
            img[y][x] = (x % 3 != 0)
    boxes = split_columns_rtl(img, min_gutter=5)
    assert len(boxes) == 2
    assert boxes[0]["x0"] >= 26  # الأيمن أولاً (RTL)
    assert boxes[1]["x1"] <= 15
    assert len(split_columns_rtl(_blank(4, 10))) == 1


def test_table_grid_cells_from_separators():
    img = _blank(21, 31)
    for x in range(31):
        img[0][x] = img[10][x] = img[20][x] = True
    for y in range(21):
        img[y][0] = img[y][15] = img[y][30] = True
    out = table_grid_cells(img)
    assert len(out["cells"]) == 4
    assert {(c["row"], c["col"]) for c in out["cells"]} == {
        (0, 0), (0, 1), (1, 0), (1, 1)}
    assert len(table_grid_cells(_blank(5, 5))["cells"]) == 1


def test_mask_figure_labels_hides_body_and_leader():
    img = _blank(30, 60)
    for y in range(5, 25):          # جسم الرسم: كتلة مهيمنة
        for x in range(20, 45):
            img[y][x] = True
    for x in range(45, 58):        # خط إشارة رفيع طويل
        img[10][x] = True
    for y in range(8, 12):          # تسمية صغيرة منفصلة
        for x in range(2, 8):
            img[y][x] = True
    out = mask_figure_labels(img)
    assert out["body_box"] is not None
    assert len(out["label_boxes"]) == 1
    assert out["label_boxes"][0]["x0"] == 2
    assert not any(out["masked"][10][x] for x in range(45, 58))


def test_ink_from_image_requires_cv2_or_works():
    try:
        import cv2  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            ink_from_image(object())
    else:
        import numpy as np

        ink = ink_from_image(np.array([[0, 255], [255, 0]], dtype="uint8"))
        assert ink == [[True, False], [False, True]]


# ---------------------------------------------------------------- lexical


def test_zero_touch_guard():
    for tok in ("fractvre-5", "500mg", "٥٠٠", "HIV", "ACL", "mg", "a/b",
                "≤5", "كسور2", "علاجHIV", "0.9%"):
        assert zero_touch_reason(tok) is not None, tok
    assert zero_touch_reason("الجراتيم") is None
    assert zero_touch_reason("fracture") is None


def test_visual_cost_weights():
    assert visual_cost("الجراتيم", "الجراثيم") == pytest.approx(0.3)
    assert visual_cost("علاج", "علاج") == 0.0
    assert visual_cost("علاج", "علاك") == pytest.approx(1.0)  # ج/ك غير متشابهين
    assert visual_cost("rnodern", "modern") == pytest.approx(0.3)


def test_suggest_requires_doc_frequency_and_never_touches_text():
    lexicon = ["الجراثيم"]
    rare = "الجراثيم الجراتيم"  # مرشح مرة واحدة: البوابة ترفض
    assert suggest_lexical(rare, lexicon) == []
    text = "الجراثيم الجراثيم الجراثيم الجراثيم الجراتيم"
    out = suggest_lexical(text, lexicon)
    assert len(out) == 1
    s = out[0]
    assert s["raw"] == "الجراتيم" and s["candidate"] == "الجراثيم"
    assert s["decision"] == "pending" and s["doc_freq_cand"] == 4
    assert text[s["start"]:s["end"]] == "الجراتيم"
    meta = attach_to_meta({"text": text}, out)
    assert meta["text"] == text and meta["lexical_suggestion_count"] == 1


def test_suggest_protects_codes_and_known_and_vocab():
    text = "fractvre-5 HIV الجراثيم الجراثيم الجراثيم تعرف"
    out = suggest_lexical(text, ["الجراثيم", "تعرق"],
                          general_vocabulary=["تعرف"])
    assert out == []
