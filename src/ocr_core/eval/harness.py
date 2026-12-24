"""حزام قياس OCR موحّد (Phase 0) — مكتبة قياسية فقط.

هذا الملف مستقل عمداً: لا يستورد أي شيء من حزمة ``ocr_core`` حتى يمكن
اختباره ومراجعته بمعزل عن بقية المستودع، ولا يحتاج أي تبعية خارجية.

مستويات التطبيع (العقد)
------------------------
L0
    NFC + توحيد المسافات فقط (كل تتابع مسافات Unicode ← مسافة واحدة،
    وحذف مسافات الطرفين). لا حذف تشكيل، لا توحيد حروف.
L1
    L0 + حذف التشكيل U+064B–U+065F وU+0670، والتطويل U+0640،
    ومحارف الاتجاه/صفر العرض (U+200B–U+200F، U+202A–U+202E،
    U+2060–U+2064، U+2066–U+2069، U+061C، U+FEFF، U+00AD).
    **لا** توحيد ة/ه ولا ي/ى ولا الهمزات، و**لا** تحويل للأرقام
    المشرقية (٠-٩ / ۰-۹) إلى غربية؛ اختلاف نظام الأرقام يُقاس في
    حقل منفصل (``digits``) بدل إخفائه بالتطبيع.
    L1 هو المستوى المرجعي للحكم على الأدوية والجرعات والجداول.
L2
    L1 + أ/إ/آ/ٱ→ا، ى→ي، ة→ه. **للبحث والاسترجاع فقط**
    (``l2_search_only=True`` في كل نتيجة). ممنوع معياراً للأدوية:
    ``critical_span_accuracy(..., level="L2")`` و
    ``evaluate_table_cells(..., level="L2")`` يرفعان ``ValueError``.

تعريفات القياس
--------------
- WER: Levenshtein على الكلمات (فصل بالمسافات بعد التطبيع)، مع
  تفكيك S/D/I بمحاذاة وتتبّع خلفي حتمي (عند التعادل: قطري ثم حذف
  ثم إدخال).
- CER: Levenshtein على الأحرف **دون المسافات** (فصل الكلمات يقيسه
  WER)، مع S/D/I.
- التجميع (per-stratum / total) مجهري (micro): مجموع الأخطاء على
  مجموع وحدات المرجع، لا متوسط نسب الصفحات.
- مرجع فارغ وفرضية غير فارغة: النسبة 1.0 (وعدد الإدخالات ظاهر في
  العدّادات). مرجع وفرضية فارغان: 0.0.
- لا تطبيع O/0 ولا I/1 ولا l/1 في أي مستوى؛ ``O2`` ≠ ``02`` خطأ حرج.
"""

from __future__ import annotations

import random
import re
import unicodedata
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

__all__ = [
    "HAMZA_CHARS",
    "LEVELS",
    "STRATA",
    "STRATUM_DESCRIPTIONS",
    "GoldenSample",
    "bootstrap_wer_ci",
    "cer",
    "critical_span_accuracy",
    "digit_errors",
    "edit_counts",
    "evaluate_pages",
    "evaluate_table_cells",
    "extract_critical_spans",
    "hamza_errors",
    "levenshtein_align",
    "normalize",
    "normalize_l0",
    "normalize_l1",
    "normalize_l2",
    "page_wer_counts",
    "paired_bootstrap_wer_diff",
    "score_all_levels",
    "score_pair",
    "validate_golden_manifest",
    "validate_golden_sample",
    "wer",
]

LEVELS = ("L0", "L1", "L2")

# الطبقات الثماني للعينة الذهبية الخاصة (Phase 0).
STRATA = (
    "prose",
    "two_column_small",
    "diacritized",
    "table",
    "form",
    "caption",
    "figure_label",
    "english_codes_doses",
)

STRATUM_DESCRIPTIONS = {
    "prose": "نثر مطبوع",
    "two_column_small": "عمودان بخط صغير (معجمي)",
    "diacritized": "نص مشكّل طبياً",
    "table": "جداول (خلايا وصفوف وأعمدة)",
    "form": "نماذج وحقول",
    "caption": "تعليقات صور صغيرة",
    "figure_label": "تسميات رسوم تشريحية مبعثرة",
    "english_codes_doses": "إنجليزي/رموز/جرعات حرجة",
}

HAMZA_CHARS = "ءآأؤإئ"
_WESTERN_DIGITS = "0123456789"
_EASTERN_DIGITS = "٠١٢٣٤٥٦٧٨٩"  # U+0660–U+0669
_EXTENDED_DIGITS = "۰۱۲۳۴۵۶۷۸۹"  # U+06F0–U+06F9
_ALL_DIGITS = _WESTERN_DIGITS + _EASTERN_DIGITS + _EXTENDED_DIGITS

_L1_REMOVE = frozenset(
    [chr(c) for c in range(0x064B, 0x0660)]  # التشكيل U+064B–U+065F
    + ["\u0670", "\u0640"]  # ألف خنجرية + تطويل
    + [chr(c) for c in range(0x200B, 0x2010)]  # صفر العرض + علامتا اتجاه
    + [chr(c) for c in range(0x202A, 0x202F)]  # تضمين/تجاوز اتجاه
    + [chr(c) for c in range(0x2060, 0x2065)]  # word joiner وأخواتها
    + [chr(c) for c in range(0x2066, 0x206A)]  # عزل اتجاه
    + ["\u061c", "\ufeff", "\u00ad"]  # علامة حرف عربي، BOM، واصلة لينة
)

_L2_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
    }
)

_WS_RE = re.compile(r"\s+")


def _check_level(level: str) -> str:
    if not isinstance(level, str):
        raise TypeError(f"level must be one of {LEVELS}, got {level!r}")
    lvl = level.strip().upper()
    if lvl not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    return lvl


def normalize_l0(text: str | None) -> str:
    """L0: NFC + توحيد مسافات فقط."""
    if text is None:
        return ""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", str(text))).strip()


def normalize_l1(text: str | None) -> str:
    """L1: L0 + حذف تشكيل/تطويل/محارف اتجاه وصفر عرض. لا توحيد حروف/أرقام."""
    base = unicodedata.normalize("NFC", "" if text is None else str(text))
    kept = "".join(ch for ch in base if ch not in _L1_REMOVE)
    return normalize_l0(kept)


def normalize_l2(text: str | None) -> str:
    """L2: L1 + طيّ همزات/ى/ة. للبحث فقط — ليس معيار أدوية أبداً."""
    return normalize_l1(text).translate(_L2_MAP)


def normalize(text: str | None, level: str = "L1") -> str:
    lvl = _check_level(level)
    if lvl == "L0":
        return normalize_l0(text)
    if lvl == "L1":
        return normalize_l1(text)
    return normalize_l2(text)


# ---------------------------------------------------------------------------
# محاذاة Levenshtein مع تتبّع خلفي وتفكيك S/D/I
# ---------------------------------------------------------------------------

def levenshtein_align(ref: Sequence, hyp: Sequence) -> list[tuple[str, object, object]]:
    """محاذاة حتمية بين تتابعين (كلمات أو أحرف).

    تعيد قائمة ``(op, ref_item, hyp_item)`` حيث op إحدى
    ``equal|substitute|delete|insert`` والعنصر الغائب ``None``.
    كسر التعادل عند تساوي الكلفة: قطري، ثم حذف، ثم إدخال.
    """
    ref = list(ref)
    hyp = list(hyp)
    n, m = len(ref), len(hyp)
    # dp[i][j] = كلفة محاذاة ref[:i] مع hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub_cost,  # equal / substitute
                dp[i - 1][j] + 1,  # delete
                dp[i][j - 1] + 1,  # insert
            )
    ops: list[tuple[str, object, object]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                op = "equal" if sub_cost == 0 else "substitute"
                ops.append((op, ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("delete", ref[i - 1], None))
            i -= 1
            continue
        # insert (لا بد أن يتحقق هنا)
        ops.append(("insert", None, hyp[j - 1]))
        j -= 1
    ops.reverse()
    return ops


def _counts_from_ops(ops: list[tuple[str, object, object]], ref_len: int, hyp_len: int) -> dict:
    subs = sum(1 for op, _, _ in ops if op == "substitute")
    dels = sum(1 for op, _, _ in ops if op == "delete")
    ins = sum(1 for op, _, _ in ops if op == "insert")
    correct = sum(1 for op, _, _ in ops if op == "equal")
    errors = subs + dels + ins
    if ref_len == 0:
        rate = 0.0 if hyp_len == 0 else 1.0
    else:
        rate = errors / ref_len
    return {
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "errors": errors,
        "correct": correct,
        "ref_len": ref_len,
        "hyp_len": hyp_len,
        "rate": rate,
    }


def edit_counts(ref: Sequence, hyp: Sequence) -> dict:
    """عدّادات S/D/I لتتابعين جاهزين (كلمات أو أحرف)."""
    ref, hyp = list(ref), list(hyp)
    return _counts_from_ops(levenshtein_align(ref, hyp), len(ref), len(hyp))


def _tokens(text: str | None, level: str) -> list[str]:
    norm = normalize(text, level)
    return norm.split(" ") if norm else []


def _chars(text: str | None, level: str) -> list[str]:
    # CER دون المسافات: فصل الكلمات يقيسه WER.
    return list(normalize(text, level).replace(" ", ""))


def wer(reference: str | None, hypothesis: str | None, level: str = "L1") -> dict:
    """WER مع S/D/I عند مستوى تطبيع واحد."""
    lvl = _check_level(level)
    counts = edit_counts(_tokens(reference, lvl), _tokens(hypothesis, lvl))
    return {"level": lvl, "wer": counts["rate"], **counts}


def cer(reference: str | None, hypothesis: str | None, level: str = "L1") -> dict:
    """CER (دون مسافات) مع S/D/I عند مستوى تطبيع واحد."""
    lvl = _check_level(level)
    counts = edit_counts(_chars(reference, lvl), _chars(hypothesis, lvl))
    return {"level": lvl, "cer": counts["rate"], **counts}


# ---------------------------------------------------------------------------
# أخطاء الهمزة والأرقام (قياس منفصل، محاذاة كلمات L1)
# ---------------------------------------------------------------------------

def _word_error_profile(reference, hypothesis, predicate) -> dict:
    """كلمات مرجع تحقق predicate: كم منها أخطأ (استبدال/حذف) في المحاذاة."""
    ref_tokens = _tokens(reference, "L1")
    hyp_tokens = _tokens(hypothesis, "L1")
    ops = levenshtein_align(ref_tokens, hyp_tokens)
    total = errors = inserted = 0
    for op, ref_tok, hyp_tok in ops:
        if op == "insert":
            if predicate(hyp_tok):
                inserted += 1
            continue
        if predicate(ref_tok):
            total += 1
            if op != "equal":
                errors += 1
    return {
        "ref_words": total,
        "error_words": errors,
        "correct_words": total - errors,
        "inserted_words": inserted,
        "error_rate": (errors / total) if total else None,
    }


def hamza_errors(reference: str | None, hypothesis: str | None) -> dict:
    """خطأ الهمزة منفصلاً: كلمات المرجع الحاوية همزة (ء آ أ ؤ إ ئ)."""
    profile = _word_error_profile(
        reference, hypothesis, lambda w: any(ch in HAMZA_CHARS for ch in w)
    )
    return {"level": "L1", **profile}


def _digit_script(word: str) -> str | None:
    scripts = set()
    for ch in word:
        if ch in _WESTERN_DIGITS:
            scripts.add("western")
        elif ch in _EASTERN_DIGITS:
            scripts.add("eastern")
        elif ch in _EXTENDED_DIGITS:
            scripts.add("extended_eastern")
    if not scripts:
        return None
    return scripts.pop() if len(scripts) == 1 else "mixed"


def digit_errors(reference: str | None, hypothesis: str | None) -> dict:
    """خطأ الأرقام منفصلاً، مع تفكيك حسب نظام الأرقام في كلمة المرجع.

    لا تحويل مشرقية→غربية في L1، لذا ``٥٠٠`` مقابل ``500`` خطأ يُعدّ
    هنا ويظهر سببه في ``by_script`` بدل إخفائه.
    """
    ref_tokens = _tokens(reference, "L1")
    hyp_tokens = _tokens(hypothesis, "L1")
    ops = levenshtein_align(ref_tokens, hyp_tokens)
    by_script: dict[str, dict] = {}
    total = errors = inserted = 0
    for op, ref_tok, hyp_tok in ops:
        if op == "insert":
            if _digit_script(hyp_tok):
                inserted += 1
            continue
        script = _digit_script(ref_tok)
        if script is None:
            continue
        bucket = by_script.setdefault(script, {"ref_words": 0, "error_words": 0})
        bucket["ref_words"] += 1
        total += 1
        if op != "equal":
            bucket["error_words"] += 1
            errors += 1
    for bucket in by_script.values():
        bucket["error_rate"] = (
            bucket["error_words"] / bucket["ref_words"] if bucket["ref_words"] else None
        )
    return {
        "level": "L1",
        "ref_words": total,
        "error_words": errors,
        "correct_words": total - errors,
        "inserted_words": inserted,
        "error_rate": (errors / total) if total else None,
        "by_script": by_script,
    }


# ---------------------------------------------------------------------------
# المقاطع الحرجة: دواء / جرعة / وحدة / رموز مقارنة / رموز مثل O2
# ---------------------------------------------------------------------------

_DIGIT_CLASS = "0-9٠-٩۰-۹"
_NUMBER = rf"[{_DIGIT_CLASS}]+(?:[.,][{_DIGIT_CLASS}]+)?"
_RANGE_NUMBER = rf"{_NUMBER}(?:\s*[-–]\s*{_NUMBER})?"
_LATIN_UNIT = (
    r"(?:mg/kg/day|mcg/kg/day|mg/kg|mcg/kg|mg/day|mcg/day|IU/day|units/day"
    r"|mmol/L|mEq/L|mg/dL|g/dL|mmHg|cmH2O|mcg|µg|μg|mg|ng|kg|IU|ml|mL|cm|mm|g|L|%)"
)
_ARABIC_UNIT = (
    r"(?:وحدة دولية|وحدات دولية|ميكروغرام|ملليغرام|ملغ/كغ|ملغ|غرام"
    r"|وحدات|وحدة|لتر|مل|سم|مم)"
)
_UNIT = rf"(?:{_LATIN_UNIT}|{_ARABIC_UNIT})"
_UNIT_END = r"(?![A-Za-z\u0621-\u064a])"
_DOSE = rf"{_RANGE_NUMBER}\s*{_UNIT}{_UNIT_END}"

_CRITICAL_PATTERNS: list[tuple[str, re.Pattern]] = [
    # مقارنة + رقم (+ وحدة): ≤5، > 10 mg، <= 5
    (
        "comparison_dose",
        re.compile(rf"(?:<=|>=|≤|≥|<|>)\s*{_RANGE_NUMBER}(?:\s*{_UNIT}{_UNIT_END})?"),
    ),
    # دواء لاتيني مبدوء بحرف كبير + جرعة: Metformin 500 mg / Vitamin D 1000 IU
    (
        "drug_dose",
        re.compile(
            rf"[A-Z][a-z]{{2,}}(?:-[A-Z][a-z]+)?"
            rf"(?:\s+(?:[A-Z][a-z]{{2,}}|[A-Z]))?\s+{_DOSE}"
        ),
    ),
    # جرعة: 500 mg / 10 IU / ٥٠٠ ملغ
    ("dose", re.compile(_DOSE)),
    # وحدة عربية قبل الرقم: ملغ 500
    ("dose", re.compile(rf"{_ARABIC_UNIT}\s+{_RANGE_NUMBER}")),
    # رموز غازات/أكسجين — حساسة لحالة الحرف، O لا تساوي 0
    (
        "code",
        re.compile(r"(?<![A-Za-z0-9])(?:SpO2|FiO2|PaCO2|PaO2|EtCO2|CO2|O2|H2O)(?![A-Za-z0-9])"),
    ),
    # رمز مقارنة وحيد: a < b
    ("comparison", re.compile(r"(?:<=|>=|≤|≥|<|>)")),
]


def _reject_l2_for_critical(level: str, what: str) -> str:
    lvl = _check_level(level)
    if lvl == "L2":
        warnings.warn(
            "L2 is search-only and must not be used as a drug/critical criterion",
            UserWarning,
            stacklevel=3,
        )
        raise ValueError(
            f"L2 is search-only (l2_search_only=True); refusing to score {what} at L2. "
            "Use L1 (reference level for drugs/doses/table)."
        )
    return lvl


def extract_critical_spans(
    text: str | None,
    level: str = "L1",
    drug_lexicon: Iterable[str] | None = None,
) -> list[dict]:
    """استخراج المقاطع الحرجة من نص (بعد تطبيع L0/L1؛ L2 مرفوض).

    الأنواع: ``comparison_dose``، ``drug_dose`` (اسم لاتيني مبدوء
    بحرف كبير متبوع بجرعة — حدس موثّق، والمعجم الصريح أدق)،
    ``dose``، ``drug`` (من ``drug_lexicon`` إن مُرّر)، ``code``
    (O2/CO2/SpO2…)، ``comparison`` وحيد. المقاطع غير متداخلة؛
    عند التداخل يفوز الأسبق ثم الأطول.
    """
    lvl = _reject_l2_for_critical(level, "critical spans")
    norm = normalize(text, lvl)
    candidates: list[tuple[int, int, str]] = []
    for kind, pattern in _CRITICAL_PATTERNS:
        for match in pattern.finditer(norm):
            candidates.append((match.start(), match.end(), kind))
    if drug_lexicon:
        names = sorted({str(n).strip() for n in drug_lexicon if str(n).strip()},
                       key=len, reverse=True)
        for name in names:
            pattern = re.compile(
                rf"(?<![A-Za-z0-9\u0621-\u064a]){re.escape(normalize(name, lvl))}"
                rf"(?![A-Za-z0-9\u0621-\u064a])",
                re.IGNORECASE,
            )
            for match in pattern.finditer(norm):
                candidates.append((match.start(), match.end(), "drug"))
    candidates.sort(key=lambda c: (c[0], -(c[1] - c[0])))
    accepted: list[tuple[int, int, str]] = []
    for start, end, kind in candidates:
        if any(start < a_end and end > a_start for a_start, a_end, _ in accepted):
            continue
        accepted.append((start, end, kind))
    accepted.sort()
    return [
        {"text": norm[start:end], "kind": kind, "start": start, "end": end}
        for start, end, kind in accepted
    ]


def _find_exact_occurrences(span: str, haystack: str) -> list[tuple[int, int]]:
    """مواضع مطابقة تامة لspan في haystack بحدود كلمة عند الحاجة.

    حدّ أيسر/أيمن يُشترط فقط إن بدأ/انتهى المقطع بحرف أو رقم
    (حتى لا تُطابَق ``5 mg`` داخل ``15 mg``، وتُطابَق ``≤10``
    داخل ``5≤10``). لا طيّ O/0 ولا حالة أحرف.
    """
    left = r"(?<![A-Za-z0-9\u0621-\u064a])" if span and (span[0].isalnum()) else ""
    right = r"(?![A-Za-z0-9\u0621-\u064a])" if span and (span[-1].isalnum() or span[-1] == "%") else ""
    pattern = re.compile(left + re.escape(span) + right)
    return [(m.start(), m.end()) for m in pattern.finditer(haystack)]


def critical_span_accuracy(
    reference: str | None,
    hypothesis: str | None,
    level: str = "L1",
    drug_lexicon: Iterable[str] | None = None,
) -> dict:
    """دقة المقاطع الحرجة: كل مقطع مرجع يجب أن يظهر حرفياً في الفرضية.

    المطابقة متعددة المجموعة (multiset): تكرار المقطع في المرجع
    يتطلب تكراراً مقابلاً غير متداخل في الفرضية. ``accuracy`` هي
    ``None`` إن لم توجد مقاطع حرجة في المرجع (لا تُضخَّم النتيجة).
    """
    lvl = _reject_l2_for_critical(level, "critical spans")
    ref_spans = extract_critical_spans(reference, lvl, drug_lexicon)
    hyp_norm = normalize(hypothesis, lvl)
    used: list[tuple[int, int]] = []
    details = []
    matched = 0
    for span in ref_spans:
        hit = None
        for start, end in _find_exact_occurrences(span["text"], hyp_norm):
            if any(start < u_end and end > u_start for u_start, u_end in used):
                continue
            hit = (start, end)
            break
        if hit is not None:
            used.append(hit)
            matched += 1
        details.append({**span, "matched": hit is not None})
    total = len(ref_spans)
    return {
        "level": lvl,
        "l2_search_only": False,
        "total": total,
        "matched": matched,
        "missed": total - matched,
        "critical_errors": total - matched,
        "accuracy": (matched / total) if total else None,
        "spans": details,
    }


# ---------------------------------------------------------------------------
# قياس زوج واحد بكل المستويات
# ---------------------------------------------------------------------------

def score_pair(
    reference: str | None,
    hypothesis: str | None,
    level: str = "L1",
    drug_lexicon: Iterable[str] | None = None,
) -> dict:
    """WER/CER عند مستوى واحد؛ الهمزة/الأرقام/الحرج تُضاف عند L1 فقط."""
    lvl = _check_level(level)
    result = {
        "level": lvl,
        "l2_search_only": lvl == "L2",
        "wer": wer(reference, hypothesis, lvl),
        "cer": cer(reference, hypothesis, lvl),
    }
    if lvl == "L2":
        result["warning"] = (
            "L2 folds hamza/ى/ة and is for search only; "
            "never use it as a drug/dose criterion."
        )
    if lvl == "L1":
        result["hamza"] = hamza_errors(reference, hypothesis)
        result["digits"] = digit_errors(reference, hypothesis)
        result["critical_spans"] = critical_span_accuracy(
            reference, hypothesis, "L1", drug_lexicon
        )
    return result


def score_all_levels(
    reference: str | None,
    hypothesis: str | None,
    drug_lexicon: Iterable[str] | None = None,
) -> dict:
    """نتائج L0/L1/L2 مع وسم ``l2_search_only=True`` على L2."""
    return {lvl: score_pair(reference, hypothesis, lvl, drug_lexicon) for lvl in LEVELS}


# ---------------------------------------------------------------------------
# دقة خلايا الجداول
# ---------------------------------------------------------------------------

def _cell_map(cells: Iterable | None, label: str) -> dict[tuple, str]:
    result: dict[tuple, str] = {}
    for cell in cells or []:
        if isinstance(cell, Mapping):
            row = cell.get("row", cell.get("r"))
            col = cell.get("col", cell.get("c"))
            text = cell.get("text", "")
        else:
            row, col, text = cell  # (r, c, text)
        key = (row, col)
        if key in result:
            raise ValueError(f"duplicate {label} cell at (r={row!r}, c={col!r})")
        result[key] = "" if text is None else str(text)
    return result


_SIGN_RE = re.compile(r"<=|>=|≤|≥|<|>")


def evaluate_table_cells(
    reference_cells: Iterable | None,
    hypothesis_cells: Iterable | None,
    level: str = "L1",
) -> dict:
    """دقة خلايا جدول: مطابقة (r,c)، تطابق تام، Cell-CER، أبعاد، إشارات.

    المدخل قوائم ``(r, c, text)`` أو قواميس ``{row/r, col/c, text}``.
    ``r``/``c`` معرّفات موضعية (0-based أو 1-based لا يهم ما دامت
    متسقة)؛ عدد الصفوف/الأعمدة = عدد القيم المميزة.
    Cell-CER مجهري على أحرف (دون مسافات) كل خلايا المرجع، وخلية
    مفقودة = حذف كامل، وأحرف الخلايا الزائدة تُحسب إدخالات في
    البسط وتُفصَّل في ``extra_cell_chars``.
    دقة الإشارات: لكل خلية مرجع، إشارات المقارنة (≤≥<> و<= >=)
    كمتعدد مجموعة مقابل خلية الفرضية في الموضع نفسه.
    """
    lvl = _reject_l2_for_critical(level, "table cells")
    ref = _cell_map(reference_cells, "reference")
    hyp = _cell_map(hypothesis_cells, "hypothesis")
    ref_norm = {k: normalize(v, lvl) for k, v in ref.items()}
    hyp_norm = {k: normalize(v, lvl) for k, v in hyp.items()}

    matched_positions = sorted(set(ref) & set(hyp), key=lambda k: (str(k[0]), str(k[1])))
    missing = sorted(set(ref) - set(hyp), key=lambda k: (str(k[0]), str(k[1])))
    extra = sorted(set(hyp) - set(ref), key=lambda k: (str(k[0]), str(k[1])))
    exact = sum(1 for k in ref if k in hyp and ref_norm[k] == hyp_norm[k])

    char_errors = ref_chars = 0
    subs = dels = ins = 0
    per_cell = []
    for key in sorted(ref, key=lambda k: (str(k[0]), str(k[1]))):
        ref_chars_list = list(ref_norm[key].replace(" ", ""))
        hyp_chars_list = list(hyp_norm.get(key, "").replace(" ", ""))
        counts = edit_counts(ref_chars_list, hyp_chars_list)
        subs += counts["substitutions"]
        dels += counts["deletions"]
        ins += counts["insertions"]
        char_errors += counts["errors"]
        ref_chars += counts["ref_len"]
        per_cell.append(
            {
                "row": key[0],
                "col": key[1],
                "present_in_hypothesis": key in hyp,
                "exact_match": key in hyp and ref_norm[key] == hyp_norm[key],
                "cell_cer": counts["rate"],
                "char_errors": counts["errors"],
                "ref_chars": counts["ref_len"],
            }
        )
    extra_chars = sum(len(hyp_norm[k].replace(" ", "")) for k in extra)
    ins += extra_chars
    char_errors += extra_chars

    # إشارات المقارنة
    ref_signs = matched_signs = 0
    sign_cells = sign_cells_exact = 0
    for key, text in ref_norm.items():
        signs = _SIGN_RE.findall(text)
        if not signs:
            continue
        sign_cells += 1
        hyp_signs = _SIGN_RE.findall(hyp_norm.get(key, ""))
        if signs == hyp_signs:
            sign_cells_exact += 1
        remaining = list(hyp_signs)
        for sign in signs:
            ref_signs += 1
            if sign in remaining:
                remaining.remove(sign)
                matched_signs += 1

    ref_rows = len({r for r, _ in ref})
    hyp_rows = len({r for r, _ in hyp})
    ref_cols = len({c for _, c in ref})
    hyp_cols = len({c for _, c in hyp})
    return {
        "level": lvl,
        "l2_search_only": False,
        "ref_cells": len(ref),
        "hyp_cells": len(hyp),
        "matched_positions": len(matched_positions),
        "missing_cells": len(missing),
        "extra_cells": len(extra),
        "exact_match_cells": exact,
        "cell_exact_match_rate": (exact / len(ref)) if ref else None,
        "cell_cer": (char_errors / ref_chars) if ref_chars else (0.0 if not extra_chars else 1.0),
        "cell_char_errors": char_errors,
        "cell_char_substitutions": subs,
        "cell_char_deletions": dels,
        "cell_char_insertions": ins,
        "cell_ref_chars": ref_chars,
        "extra_cell_chars": extra_chars,
        "ref_rows": ref_rows,
        "hyp_rows": hyp_rows,
        "row_count_error": abs(ref_rows - hyp_rows),
        "ref_cols": ref_cols,
        "hyp_cols": hyp_cols,
        "col_count_error": abs(ref_cols - hyp_cols),
        "comparison_signs": {
            "ref_signs": ref_signs,
            "matched_signs": matched_signs,
            "sign_accuracy": (matched_signs / ref_signs) if ref_signs else None,
            "ref_sign_cells": sign_cells,
            "exact_sign_cells": sign_cells_exact,
            "sign_cell_exact_rate": (sign_cells_exact / sign_cells) if sign_cells else None,
        },
        "per_cell": per_cell,
    }


# ---------------------------------------------------------------------------
# فواصل ثقة bootstrap على مستوى الصفحة
# ---------------------------------------------------------------------------

def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    # nearest-rank: ceil(pct/100 * n), محصور في [1, n]
    scaled = pct * len(sorted_values) / 100.0
    rank = int(scaled) if scaled == int(scaled) else int(scaled) + 1
    rank = max(1, min(rank, len(sorted_values)))
    return sorted_values[rank - 1]


def _ci(values: list[float], confidence: float) -> tuple[float, float]:
    ordered = sorted(values)
    alpha = (1.0 - confidence) / 2.0
    return _percentile(ordered, alpha * 100), _percentile(ordered, (1 - alpha) * 100)


def _check_bootstrap_args(n_pages: int, n_resamples: int, confidence: float) -> None:
    if n_pages == 0:
        raise ValueError("bootstrap needs at least one page")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")


def _single_page_counts(pages: Iterable) -> list[tuple[int, int]]:
    counts = []
    for page in pages:
        if isinstance(page, Mapping):
            ref_words = page.get("ref_words", page.get("ref_len"))
            errors = page.get("errors")
        else:
            ref_words, errors = page
        if ref_words is None or errors is None:
            raise ValueError("each page needs ref_words and errors")
        counts.append((int(ref_words), int(errors)))
    return counts


def bootstrap_wer_ci(
    pages: Iterable,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """فاصل ثقة WER لمحرك واحد بإعادة سحب الصفحات (بذرة ثابتة).

    ``pages``: قوائم/قواميس لكل صفحة ``(ref_words, errors)`` أو
    ``{"ref_words":…, "errors":…}``. WER مجهري في كل إعادة سحب.
    """
    counts = _single_page_counts(pages)
    _check_bootstrap_args(len(counts), n_resamples, confidence)
    total_ref = sum(r for r, _ in counts)
    if total_ref == 0:
        raise ValueError("bootstrap WER undefined: total ref_words is 0")
    point = sum(e for _, e in counts) / total_ref
    rng = random.Random(seed)
    estimates = []
    for _ in range(n_resamples):
        sample = [counts[rng.randrange(len(counts))] for _ in counts]
        ref_sum = sum(r for r, _ in sample)
        if ref_sum:
            estimates.append(sum(e for _, e in sample) / ref_sum)
    low, high = _ci(estimates, confidence)
    return {
        "wer": point,
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "n_pages": len(counts),
        "n_resamples": n_resamples,
        "seed": seed,
        "method": "page-level bootstrap, micro WER, percentile CI",
    }


def paired_bootstrap_wer_diff(
    pages: Iterable,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """مقارنة محركين بإعادة سحب الصفحات نفسها (paired bootstrap).

    ``pages`` لكل صفحة: ``(ref_words, errors_a, errors_b)`` أو قاموس
    ``{"ref_words":…, "errors_a":…, "errors_b":…}``.
    ``diff_b_minus_a`` سالب يعني B أفضل (WER أقل).
    """
    rows = []
    for page in pages:
        if isinstance(page, Mapping):
            ref_words = page.get("ref_words", page.get("ref_len"))
            errors_a, errors_b = page.get("errors_a"), page.get("errors_b")
        else:
            ref_words, errors_a, errors_b = page
        if ref_words is None or errors_a is None or errors_b is None:
            raise ValueError("each page needs ref_words, errors_a and errors_b")
        rows.append((int(ref_words), int(errors_a), int(errors_b)))
    _check_bootstrap_args(len(rows), n_resamples, confidence)
    total_ref = sum(r for r, _, _ in rows)
    if total_ref == 0:
        raise ValueError("paired bootstrap undefined: total ref_words is 0")
    wer_a = sum(a for _, a, _ in rows) / total_ref
    wer_b = sum(b for _, _, b in rows) / total_ref
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_resamples):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        ref_sum = sum(r for r, _, _ in sample)
        if ref_sum:
            diffs.append(
                (sum(b for _, _, b in sample) - sum(a for _, a, _ in sample)) / ref_sum
            )
    low, high = _ci(diffs, confidence)
    frac_le = sum(1 for d in diffs if d <= 0) / len(diffs)
    frac_ge = sum(1 for d in diffs if d >= 0) / len(diffs)
    return {
        "wer_a": wer_a,
        "wer_b": wer_b,
        "diff_b_minus_a": wer_b - wer_a,
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "p_value_two_sided": min(1.0, 2.0 * min(frac_le, frac_ge)),
        "n_pages": len(rows),
        "n_resamples": n_resamples,
        "seed": seed,
        "method": "paired page-level bootstrap, micro WER diff (B-A), percentile CI",
    }


def page_wer_counts(evaluation: Mapping, level: str = "L1") -> list[dict]:
    """استخراج عدّادات WER لكل صفحة من ناتج ``evaluate_pages`` للـbootstrap."""
    lvl = _check_level(level)
    return [
        {
            "sample_id": page["sample_id"],
            "ref_words": page["levels"][lvl]["wer"]["ref_len"],
            "errors": page["levels"][lvl]["wer"]["errors"],
        }
        for page in evaluation["pages"]
    ]


# ---------------------------------------------------------------------------
# مخطط العينة الذهبية (بيانات وصفية فقط — النص/الصورة يبقيان خاصين)
# ---------------------------------------------------------------------------

_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_LANGUAGES = ("ar", "en", "mixed")


@dataclass(frozen=True)
class GoldenSample:
    """سجل عينة ذهبية واحدة: معرّف وطبقة وبصمات فقط، بلا محتوى.

    ``sha256`` بصمة ملف الصورة/الصفحة، و``reference_sha256`` بصمة
    نص المرجع إن وُجدت. ``source_policy`` يجب أن تكون
    ``private_only`` حرفياً — أي قيمة أخرى تُرفض.
    """

    sample_id: str
    stratum: str
    sha256: str
    source_policy: str = "private_only"
    language: str = "ar"
    reference_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not _SAMPLE_ID_RE.match(self.sample_id):
            raise ValueError(f"invalid sample_id: {self.sample_id!r}")
        if self.stratum not in STRATA:
            raise ValueError(f"stratum must be one of {STRATA}, got {self.stratum!r}")
        if self.source_policy != "private_only":
            raise ValueError(
                f"source_policy must be 'private_only', got {self.source_policy!r}"
            )
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise ValueError("sha256 must be 64 hex characters")
        object.__setattr__(self, "sha256", self.sha256.lower())
        if self.reference_sha256 is not None:
            if not _SHA256_RE.match(str(self.reference_sha256)):
                raise ValueError("reference_sha256 must be 64 hex characters")
            object.__setattr__(self, "reference_sha256", str(self.reference_sha256).lower())
        if self.language not in _LANGUAGES:
            raise ValueError(f"language must be one of {_LANGUAGES}, got {self.language!r}")

    def to_dict(self) -> dict:
        return asdict(self)


_GOLDEN_FIELDS = {"sample_id", "stratum", "sha256", "source_policy", "language",
                  "reference_sha256"}


def validate_golden_sample(data: Mapping) -> GoldenSample:
    """تحقق صارم من قاموس عينة ذهبية (يرفض مفاتيح مجهولة/ناقصة)."""
    if not isinstance(data, Mapping):
        raise TypeError(f"golden sample must be a mapping, got {type(data).__name__}")
    unknown = set(data) - _GOLDEN_FIELDS
    if unknown:
        raise ValueError(f"unknown golden-sample fields: {sorted(unknown)}")
    missing = {"sample_id", "stratum", "sha256"} - set(data)
    if missing:
        raise ValueError(f"missing golden-sample fields: {sorted(missing)}")
    return GoldenSample(**dict(data))


def validate_golden_manifest(samples: Iterable[Mapping | GoldenSample]) -> dict:
    """تحقق من قائمة عينات: تفرّد المعرّفات والبصمات وعدّ الطبقات."""
    validated = [
        s if isinstance(s, GoldenSample) else validate_golden_sample(s) for s in samples
    ]
    ids = [s.sample_id for s in validated]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate sample_id values: {dupes}")
    hashes = [s.sha256 for s in validated]
    if len(set(hashes)) != len(hashes):
        raise ValueError("duplicate sha256 values in golden manifest")
    by_stratum = {stratum: 0 for stratum in STRATA}
    for sample in validated:
        by_stratum[sample.stratum] += 1
    return {
        "count": len(validated),
        "by_stratum": by_stratum,
        "missing_strata": [s for s, n in by_stratum.items() if n == 0],
        "source_policy": "private_only",
    }


# ---------------------------------------------------------------------------
# evaluate_pages: أرقام لكل صفحة ولكل طبقة وإجمالي (قابل لتسلسل JSON)
# ---------------------------------------------------------------------------

def _page_parts(page, index: int) -> tuple[str, str, str, object]:
    """(sample_id, stratum, reference, ref_cells) من صيغ إدخال مدعومة."""
    if isinstance(page, Mapping):
        sample_id = page.get("sample_id", page.get("id")) or f"page-{index + 1:03d}"
        stratum = page.get("stratum") or "unspecified"
        reference = None
        for key in ("reference", "reference_text", "ground_truth", "ref", "text"):
            if page.get(key) is not None:
                reference = page[key]
                break
        if reference is None:
            raise ValueError(f"page {sample_id!r} has no reference text")
        ref_cells = page.get("ref_cells", page.get("table_cells", page.get("cells")))
        return str(sample_id), str(stratum), str(reference), ref_cells
    if isinstance(page, (tuple, list)) and len(page) == 3:
        sample_id, stratum, reference = page
        return str(sample_id), str(stratum), str(reference), None
    raise ValueError(f"unsupported page entry at index {index}: {type(page).__name__}")


def _hypothesis_map(pages_meta: list[tuple[str, str, str, object]], hypotheses) -> dict:
    """توحيد الفرضيات إلى {sample_id: (text, hyp_cells)}."""
    result: dict[str, tuple[str, object]] = {}
    if isinstance(hypotheses, Mapping):
        items = hypotheses.items()
        for sample_id, value in items:
            if isinstance(value, Mapping):
                text = value.get("hypothesis", value.get("text", value.get("hyp", "")))
                cells = value.get("hyp_cells", value.get("table_cells", value.get("cells")))
            else:
                text, cells = value, None
            result[str(sample_id)] = ("" if text is None else str(text), cells)
        return result
    hypotheses = list(hypotheses)
    if len(hypotheses) != len(pages_meta):
        raise ValueError(
            f"hypotheses length {len(hypotheses)} != pages length {len(pages_meta)}"
        )
    for (sample_id, _, _, _), value in zip(pages_meta, hypotheses):
        if isinstance(value, Mapping):
            sid = str(value.get("sample_id", value.get("id", sample_id)))
            text = value.get("hypothesis", value.get("text", value.get("hyp", "")))
            cells = value.get("hyp_cells", value.get("table_cells", value.get("cells")))
        else:
            sid, text, cells = sample_id, value, None
        if sid in result:
            raise ValueError(f"duplicate hypothesis for sample_id {sid!r}")
        result[sid] = ("" if text is None else str(text), cells)
    return result


def _aggregate(page_results: list[dict]) -> dict:
    """تجميع مجهري لقائمة نتائج صفحات (من evaluate_pages)."""
    levels: dict[str, dict] = {}
    for lvl in LEVELS:
        entry: dict = {"level": lvl, "l2_search_only": lvl == "L2"}
        for metric in ("wer", "cer"):
            subs = sum(p["levels"][lvl][metric]["substitutions"] for p in page_results)
            dels = sum(p["levels"][lvl][metric]["deletions"] for p in page_results)
            ins = sum(p["levels"][lvl][metric]["insertions"] for p in page_results)
            ref_len = sum(p["levels"][lvl][metric]["ref_len"] for p in page_results)
            hyp_len = sum(p["levels"][lvl][metric]["hyp_len"] for p in page_results)
            errors = subs + dels + ins
            rate = (errors / ref_len) if ref_len else (0.0 if hyp_len == 0 else 1.0)
            entry[metric] = {
                "substitutions": subs,
                "deletions": dels,
                "insertions": ins,
                "errors": errors,
                "ref_len": ref_len,
                "hyp_len": hyp_len,
                "rate": rate,
                metric: rate,
            }
        levels[lvl] = entry

    def _profile(key: str) -> dict:
        total = sum(p[key]["ref_words"] for p in page_results)
        errors = sum(p[key]["error_words"] for p in page_results)
        return {
            "ref_words": total,
            "error_words": errors,
            "correct_words": total - errors,
            "inserted_words": sum(p[key]["inserted_words"] for p in page_results),
            "error_rate": (errors / total) if total else None,
        }

    digits = _profile("digits")
    by_script: dict[str, dict] = {}
    for page in page_results:
        for script, bucket in page["digits"]["by_script"].items():
            agg = by_script.setdefault(script, {"ref_words": 0, "error_words": 0})
            agg["ref_words"] += bucket["ref_words"]
            agg["error_words"] += bucket["error_words"]
    for bucket in by_script.values():
        bucket["error_rate"] = (
            bucket["error_words"] / bucket["ref_words"] if bucket["ref_words"] else None
        )
    digits["by_script"] = by_script

    crit_total = sum(p["critical_spans"]["total"] for p in page_results)
    crit_matched = sum(p["critical_spans"]["matched"] for p in page_results)

    table = [p["table"] for p in page_results if p.get("table") is not None]
    table_agg = None
    if table:
        ref_cells = sum(t["ref_cells"] for t in table)
        exact = sum(t["exact_match_cells"] for t in table)
        char_errors = sum(t["cell_char_errors"] for t in table)
        ref_chars = sum(t["cell_ref_chars"] for t in table)
        ref_signs = sum(t["comparison_signs"]["ref_signs"] for t in table)
        matched_signs = sum(t["comparison_signs"]["matched_signs"] for t in table)
        table_agg = {
            "table": len(table),
            "ref_cells": ref_cells,
            "hyp_cells": sum(t["hyp_cells"] for t in table),
            "missing_cells": sum(t["missing_cells"] for t in table),
            "extra_cells": sum(t["extra_cells"] for t in table),
            "exact_match_cells": exact,
            "cell_exact_match_rate": (exact / ref_cells) if ref_cells else None,
            "cell_cer": (char_errors / ref_chars) if ref_chars else None,
            "cell_char_errors": char_errors,
            "cell_ref_chars": ref_chars,
            "row_count_error": sum(t["row_count_error"] for t in table),
            "col_count_error": sum(t["col_count_error"] for t in table),
            "comparison_signs": {
                "ref_signs": ref_signs,
                "matched_signs": matched_signs,
                "sign_accuracy": (matched_signs / ref_signs) if ref_signs else None,
            },
        }

    return {
        "page_count": len(page_results),
        "levels": levels,
        "hamza": _profile("hamza"),
        "digits": digits,
        "critical_spans": {
            "total": crit_total,
            "matched": crit_matched,
            "missed": crit_total - crit_matched,
            "critical_errors": crit_total - crit_matched,
            "accuracy": (crit_matched / crit_total) if crit_total else None,
        },
        "table": table_agg,
    }


def evaluate_pages(
    pages,
    hypotheses,
    *,
    drug_lexicon: Iterable[str] | None = None,
    include_bootstrap: bool = False,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """تقييم صفحات مقابل فرضيات محرك واحد.

    ``pages``: قائمة قواميس ``{sample_id, stratum, reference,
    ref_cells?}`` (أو ثلاثيات ``(sample_id, stratum, reference)``،
    أو قاموس ``sample_id → reference``). الطبقة إن وُجدت يجب أن
    تكون من ``STRATA`` الثماني؛ غيابها يجعلها ``unspecified``.
    ``hypotheses``: قاموس ``sample_id → text`` أو قائمة محاذية
    للصفحات (نصوص أو قواميس ``{sample_id, text, hyp_cells?}``).
    الناتج قابل لتسلسل JSON مباشرة، وفيه أرقام لكل صفحة ولكل
    طبقة وإجمالي مجهري، ووسم ``l2_search_only=True``.
    """
    if isinstance(pages, Mapping):
        pages = [
            {"sample_id": sid, "reference": value}
            if not isinstance(value, Mapping)
            else {"sample_id": sid, **value}
            for sid, value in pages.items()
        ]
    pages = list(pages)
    if not pages:
        raise ValueError("evaluate_pages needs at least one page")
    meta = [_page_parts(page, i) for i, page in enumerate(pages)]
    ids = [sample_id for sample_id, _, _, _ in meta]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sample_id values in pages")
    for sample_id, stratum, _, _ in meta:
        if stratum != "unspecified" and stratum not in STRATA:
            raise ValueError(
                f"page {sample_id!r}: stratum must be one of {STRATA}, got {stratum!r}"
            )
    hyp_map = _hypothesis_map(meta, hypotheses)
    missing = [sid for sid in ids if sid not in hyp_map]
    if missing:
        raise ValueError(f"missing hypotheses for sample_ids: {missing}")
    unknown = sorted(set(hyp_map) - set(ids))
    if unknown:
        raise ValueError(f"hypotheses for unknown sample_ids: {unknown}")

    page_results = []
    for sample_id, stratum, reference, ref_cells in meta:
        hyp_text, hyp_cells = hyp_map[sample_id]
        levels = score_all_levels(reference, hyp_text, drug_lexicon)
        table = None
        if ref_cells is not None or hyp_cells is not None:
            table = evaluate_table_cells(ref_cells or [], hyp_cells or [])
        page_results.append(
            {
                "sample_id": sample_id,
                "stratum": stratum,
                "levels": levels,
                "hamza": levels["L1"]["hamza"],
                "digits": levels["L1"]["digits"],
                "critical_spans": levels["L1"]["critical_spans"],
                "table": table,
            }
        )

    by_stratum: dict[str, dict] = {}
    for stratum in sorted({p["stratum"] for p in page_results}):
        by_stratum[stratum] = _aggregate(
            [p for p in page_results if p["stratum"] == stratum]
        )

    result = {
        "schema_version": 1,
        "levels": list(LEVELS),
        "reference_level": "L1",
        "l2_search_only": True,
        "page_count": len(page_results),
        "pages": page_results,
        "by_stratum": by_stratum,
        "total": _aggregate(page_results),
    }
    if include_bootstrap:
        result["total"]["wer_l1_bootstrap_ci"] = bootstrap_wer_ci(
            page_wer_counts(result, "L1"), n_resamples=n_resamples, seed=seed
        )
    return result
