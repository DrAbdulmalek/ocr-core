"""مقاييس تفصل خطأ التعرّف عن خطأ ترتيب القراءة (أفكار Gemini، 2026-12-25).

WER/CER حساسان للترتيب: صفحة قُرئت كلماتها صحيحة لكن بأعمدة مخلوطة
تنهار نتيجتها. هذه الوحدة تضيف، عند مستوى التطبيع نفسه (L1 افتراضياً):

- ``bow_f1``: F1 على متعدد مجموعة الكلمات (multiset) — مستقل عن الترتيب.
  BoW مرتفع مع WER مرتفع = النص موجود والترتيب خاطئ؛ كلاهما منخفض =
  النص ضائع فعلاً.
- ``insertion_hallucination``: نسبة الإدراج من محاذاة الكلمات، وكلمات
  «مهلوسة» لا تشبه أي كلمة مرجع (CER كلمة > 0.7 مقابل أقرب مرجع).
- ``critical_span_exact``: مطابقة تامة متعددة المجموعة للمقاطع الحرجة
  (جرعات/أدوية/رموز/مقارنات) مع عدّ الزائد في الفرضية أيضاً — بخلاف
  ``harness.critical_span_accuracy`` التي تقيس الاسترجاع فقط. أي تغيير
  رقم أو وحدة فشل حرج لا تعوّضه سلاسة النثر.

مكتبة قياسية فقط. L2 مرفوض للمقاطع الحرجة كما في harness (بحث فقط).
لا شيء هنا يعدّل نصاً؛ قياس فقط، ولا أرقام مخترعة: المقام الصفري يعيد
``None`` حيث لا معنى للنسبة.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from ocr_core.eval.harness import (
    edit_counts,
    extract_critical_spans,
    levenshtein_align,
    normalize,
)

__all__ = ["bow_f1", "critical_span_exact", "insertion_hallucination"]


def _tokens(text: str | None, level: str) -> list[str]:
    norm = normalize(text, level)
    return norm.split(" ") if norm else []


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None:
        return precision, recall, None
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def bow_f1(reference: str | None, hypothesis: str | None, level: str = "L1") -> dict:
    """Bag-of-words F1 (multiset، مستقل عن الترتيب) عند مستوى تطبيع واحد.

    التكرار محسوب: كلمة مرجع مكررة مرتين تحتاج ظهورين في الفرضية.
    مرجع وفرضية فارغان: F1 = 1.0 (لا شيء ضاع)؛ أحدهما فارغ: 0.0.
    """
    ref = Counter(_tokens(reference, level))
    hyp = Counter(_tokens(hypothesis, level))
    tp = sum((ref & hyp).values())
    fp = sum((hyp - ref).values())
    fn = sum((ref - hyp).values())
    precision, recall, f1 = _prf(tp, fp, fn)
    if not ref and not hyp:
        precision = recall = f1 = 1.0
    elif not ref or not hyp:
        f1 = 0.0
    return {
        "level": level.strip().upper(),
        "tp": tp, "fp": fp, "fn": fn,
        "ref_tokens": sum(ref.values()), "hyp_tokens": sum(hyp.values()),
        "precision": precision, "recall": recall, "f1": f1,
    }


def _word_cer(a: str, b: str) -> float:
    if not a:
        return 0.0 if not b else 1.0
    return edit_counts(list(a), list(b))["errors"] / len(a)


def insertion_hallucination(
    reference: str | None, hypothesis: str | None,
    level: str = "L1", *, cer_threshold: float = 0.7,
) -> dict:
    """إدراج وهلوسة: كم أضافت الفرضية مما لا أصل له في المرجع.

    - ``insertion_ratio``: كلمات مُدرجة (من محاذاة Levenshtein) / كلمات
      المرجع. مرجع فارغ وفرضية غير فارغة: 1.0.
    - كلمة فرضية «مهلوسة» إن لم تكن في متعدد مجموعة المرجع وكان CER
      مقابل أقرب كلمة مرجع > ``cer_threshold`` (افتراضي 0.7). كلمة
      مشوّهة قليلاً (خطأ OCR عادي) ليست هلوسة بهذا التعريف.
    - ``hallucination_rate``: مهلوسة / كلمات الفرضية (``None`` إن فارغة).
    """
    ref_tokens = _tokens(reference, level)
    hyp_tokens = _tokens(hypothesis, level)
    ops = levenshtein_align(ref_tokens, hyp_tokens)
    insertions = sum(1 for op, _, _ in ops if op == "insert")
    if ref_tokens:
        insertion_ratio = insertions / len(ref_tokens)
    else:
        insertion_ratio = 0.0 if not hyp_tokens else 1.0

    remaining = Counter(ref_tokens)
    unique_ref = list(dict.fromkeys(ref_tokens))
    hallucinated: list[str] = []
    for tok in hyp_tokens:
        if remaining.get(tok, 0) > 0:
            remaining[tok] -= 1
            continue
        nearest = min((_word_cer(tok, r) for r in unique_ref), default=1.0)
        if nearest > cer_threshold:
            hallucinated.append(tok)
    return {
        "level": level.strip().upper(),
        "ref_tokens": len(ref_tokens), "hyp_tokens": len(hyp_tokens),
        "insertions": insertions,
        "insertion_ratio": insertion_ratio,
        "hallucinated_tokens": hallucinated,
        "hallucinated": len(hallucinated),
        "hallucination_rate": (len(hallucinated) / len(hyp_tokens)) if hyp_tokens else None,
        "cer_threshold": cer_threshold,
    }


def critical_span_exact(
    reference: str | None, hypothesis: str | None,
    level: str = "L1", drug_lexicon: Iterable[str] | None = None,
) -> dict:
    """مطابقة تامة للمقاطع الحرجة بمتعدد مجموعة، مع الزائد والمفقود.

    بخلاف استرجاع harness وحده: مقطع حرج زائد في الفرضية (جرعة مخترعة)
    يُعدّ ``extra`` ويخفض الدقة. المطابقة على نص المقطع المطبّع L1
    حرفياً — ``500 mg`` لا تساوي ``5OO mg`` ولا ``٥٠٠ mg``.
    ``accuracy``/``f1`` ‏``None`` إن لم توجد مقاطع في أي طرف.
    """
    # extract_critical_spans ترفض L2 وترفع ValueError — عقد harness نفسه.
    ref_spans = extract_critical_spans(reference, level, drug_lexicon)
    hyp_spans = extract_critical_spans(hypothesis, level, drug_lexicon)
    ref_counts = Counter(s["text"] for s in ref_spans)
    hyp_counts = Counter(s["text"] for s in hyp_spans)
    tp = sum((ref_counts & hyp_counts).values())
    fn = sum((ref_counts - hyp_counts).values())
    fp = sum((hyp_counts - ref_counts).values())
    precision, recall, f1 = _prf(tp, fp, fn)
    return {
        "level": level.strip().upper(),
        "ref_spans": len(ref_spans), "hyp_spans": len(hyp_spans),
        "matched": tp, "missed": fn, "extra": fp,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": recall,
        "missed_texts": sorted((ref_counts - hyp_counts).elements()),
        "extra_texts": sorted((hyp_counts - ref_counts).elements()),
    }
