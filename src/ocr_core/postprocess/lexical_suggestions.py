"""اقتراحات معجمية محافظة — meta فقط، لا تمس النص أبداً (Gemini 2026-12-25).

القياس السابق على نص حقيقي: تصحيح الحرف المتشابه وحده أعطى 6 صحيحة
مقابل 20 خاطئة. هذه الوحدة تضيف بوابات فوقه ولا تستبدل
``DictionaryCorrector``:

1. **درع عدم اللمس** (``zero_touch_reason``): أي رمز فيه رقم (بأي نظام
   أرقام)، أو شرطة/كسرة/رمز مقارنة/نسبة، أو خلط عربي-لاتيني، أو
   اختصار لاتيني كبير قصير، أو وحدة قياس — لا اقتراح له أصلاً.
   ``fractvre-5`` و``500mg`` و``HIV`` محمية بنيوياً.
2. **بوابة تردد الوثيقة**: لا يُقترح مرشح إلا إن تكرر في الوثيقة نفسها
   ≥ 3 مرات و≥ 3 أضعاف تردد الصيغة الخام (المصطلح الصحيح يتكرر،
   وخطأ OCR يظهر مرة).
3. **كلفة التباس بصرية موزونة** (``visual_cost``): استبدال حرف بمتشابهه
   بصرياً 0.3، وأي استبدال آخر 1.0، والإدخال/الحذف 1.0؛ و``rn↔m``
   و``cl↔d`` كلفتهما 0.3. الاقتراح يتطلب كلفة ≤ 0.3 افتراضياً.
4. **سجل تدقيق meta-only**: كل اقتراح قاموس فيه ``rule_id`` والترددان
   والكلفة و``decision="pending"``. ``attach_to_meta`` يعيد meta جديداً؛
   النص الأصلي لا يُعدَّل ولا يُعاد كتابته في أي مسار.

المطابقة على صيغة L1 (بلا تشكيل)؛ المرشح يُعاد بصيغته المعجمية.
كلمة معروفة في المعجم أو المفردات العامة لا تُقترح. لا ثقة مخترعة:
الكلفة مسافة تحرير موزونة، ليست احتمالاً.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping

from ocr_core.dictionaries import DEFAULT_CONFUSIONS
from ocr_core.eval.harness import normalize_l1

__all__ = [
    "attach_to_meta",
    "suggest_lexical",
    "visual_cost",
    "zero_touch_reason",
]

_UNITS = frozenset({
    "mg", "ml", "mcg", "iu", "kg", "g", "l", "cm", "mm", "ng",
    "mg/dl", "g/dl", "mmol/l", "meq/l", "mmhg", "cmh2o",
    "ملغ", "غرام", "مل", "لتر", "سم", "مم", "وحدة", "وحدات",
})
_SYMBOL_RE = re.compile(r"[-/+<>≤≥%=_]")
_DIGIT_RE = re.compile(r"[0-9٠-٩۰-۹]")
_ARABIC_RE = re.compile(r"[\u0621-\u064a]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# رمز واحد شامل الشرطات والكسور حتى يُحمى كاملاً ولا يُجزَّأ.
_TOKEN_RE = re.compile(r"[^\s،,؛;:!?؟.()\[\]{}«»\"']+")

_CONFUSABLE: dict[str, frozenset[str]] = {}
for _group in DEFAULT_CONFUSIONS:
    for _ch in _group:
        _CONFUSABLE[_ch] = _CONFUSABLE.get(_ch, frozenset()) | frozenset(
            c for c in _group if c != _ch)
# أزواج Gemini الإضافية (لاتينية): l/i/1 الرقم محمي أصلاً، فتبقى l/i.
for _a, _b in (("l", "i"), ("v", "w"), ("o", "a"), ("c", "e")):
    _CONFUSABLE[_a] = _CONFUSABLE.get(_a, frozenset()) | {_b}
    _CONFUSABLE[_b] = _CONFUSABLE.get(_b, frozenset()) | {_a}
_DIGRAPHS = (("rn", "m"), ("cl", "d"))


def zero_touch_reason(token: str) -> str | None:
    """سبب حماية الرمز من أي اقتراح، أو ``None`` إن كان قابلاً للنظر."""
    if not token:
        return "empty"
    if _DIGIT_RE.search(token):
        return "contains_digit"
    if _SYMBOL_RE.search(token):
        return "contains_symbol"
    if _ARABIC_RE.search(token) and _LATIN_RE.search(token):
        return "mixed_script"
    if token.lower() in _UNITS:
        return "unit"
    letters = [c for c in token if c.isalpha()]
    if letters and len(token) <= 5 and all(c.isupper() for c in letters) \
            and _LATIN_RE.search(token):
        return "latin_abbreviation"
    return None


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if b in _CONFUSABLE.get(a, frozenset()) or b.lower() in _CONFUSABLE.get(a.lower(), frozenset()):
        return 0.3
    return 1.0


def visual_cost(a: str, b: str) -> float:
    """مسافة تحرير موزونة بصرياً بين صيغتين (L1 مفترضة من المستدعي)."""
    la, lb = len(a), len(b)
    dp = [[float(j) for j in range(lb + 1)] for _ in range(la + 1)]
    for i in range(1, la + 1):
        dp[i][0] = float(i)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            best = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + _sub_cost(a[i - 1], b[j - 1]),
            )
            for x, y in _DIGRAPHS:
                if a[i - len(x):i] == x and b[j - len(y):j] == y and i >= len(x) and j >= len(y):
                    best = min(best, dp[i - len(x)][j - len(y)] + 0.3)
                if a[i - len(y):i] == y and b[j - len(x):j] == x and i >= len(y) and j >= len(x):
                    best = min(best, dp[i - len(y)][j - len(x)] + 0.3)
            dp[i][j] = best
    return dp[la][lb]


def suggest_lexical(
    text: str,
    lexicon: Iterable[str],
    *,
    general_vocabulary: Iterable[str] | None = None,
    max_visual_cost: float = 0.3,
    min_candidate_doc_freq: int = 3,
    min_freq_ratio: float = 3.0,
) -> list[dict]:
    """اقتراحات لمراجع بشري — لا تعديل نص، ولا اقتراح بلا بوابات.

    ``lexicon`` مصطلحات معروفة؛ ``general_vocabulary`` كلمات لغة سليمة
    تبقى كما قُرئت. كل اقتراح: موضع الرمز وترتيبه، الخام وصيغته L1،
    المرشح، ``rule_id``، الكلفة البصرية، ترددا الوثيقة، و``pending``.
    مرشح وحيد بأدنى كلفة فقط؛ التعادل بين مرشحين = لا اقتراح.
    """
    terms = {normalize_l1(t): t for t in lexicon if normalize_l1(t)}
    vocab = {normalize_l1(w) for w in (general_vocabulary or ()) if normalize_l1(w)}
    tokens = [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text or "")]
    doc_freq = Counter(normalize_l1(tok) for tok, _, _ in tokens)

    suggestions: list[dict] = []
    for idx, (raw, start, end) in enumerate(tokens):
        if zero_touch_reason(raw) is not None:
            continue
        l1 = normalize_l1(raw)
        if not l1 or l1 in terms or l1 in vocab:
            continue
        raw_freq = doc_freq[l1]
        scored: list[tuple[float, str]] = []
        for cand_l1, cand in terms.items():
            if abs(len(cand_l1) - len(l1)) > 1:
                continue
            cost = visual_cost(l1, cand_l1)
            if cost <= max_visual_cost:
                scored.append((cost, cand))
        if not scored:
            continue
        scored.sort()
        if len(scored) > 1 and scored[1][0] == scored[0][0]:
            continue  # تعادل مرشحين: لا تخمين
        cost, candidate = scored[0]
        cand_freq = doc_freq[normalize_l1(candidate)]
        if cand_freq < min_candidate_doc_freq or cand_freq < min_freq_ratio * raw_freq:
            continue  # بوابة تردد الوثيقة
        suggestions.append({
            "token_idx": idx,
            "raw": raw,
            "l1": l1,
            "candidate": candidate,
            "start": start,
            "end": end,
            "rule_id": "visual_confusion+doc_frequency",
            "visual_cost": cost,
            "doc_freq_raw": raw_freq,
            "doc_freq_cand": cand_freq,
            "decision": "pending",
        })
    return suggestions


def attach_to_meta(meta: Mapping | None, suggestions: list[dict]) -> dict:
    """meta جديد يحمل الاقتراحات تحت ``lexical_suggestions`` فقط.

    لا يمس أي حقل آخر (ولا النص، فهو ليس هنا أصلاً) ولا يعدّل المدخل.
    """
    new_meta = dict(meta or {})
    new_meta["lexical_suggestions"] = list(suggestions)
    new_meta["lexical_suggestion_count"] = len(suggestions)
    return new_meta
