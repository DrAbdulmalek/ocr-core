"""Word-by-word dictionary post-correction with an audit trail for HITL.

Raw text is never rewritten in place: ``correct_text`` returns a new string
plus one record per change (original, replacement, its offsets in the original
text, the string similarity and the evidence that justified it). ``apply``
keeps ``OCRResult.text`` verbatim and stores everything under ``meta`` — the
policy of ``ocr_core.pipeline`` — and never touches ``confidence``
(``engines/base.py``: 0.0 = unknown, nothing is invented).

Two guards make a correction defensible (both measured on real text, see
``ocr_core.dictionaries``):

- A **general vocabulary** is required: a word any reader would accept as a
  word of the language stays as read. Without it, even a one-letter change
  rewrites common words («تعرف» → «تعرق»).
- The default evidence is **one visually confusable letter**: the word must
  become exactly one known term when exactly one confusable letter is changed.
  On 191k words of a real reference this produced 26 suggestions (0.14 per
  1000) — 6 right and 20 wrong — so the result goes to a reviewer, never to
  ``OCRResult.text``. ``MedicalDictionary(strip_article=True)`` also searches
  under the article ``ال``: 143 suggestions there (0.75 per 1000) — 53 right
  and 90 wrong — an opt-in for callers whose vocabulary covers the domain.
  Nearest-term similarity is available only as an
  explicit opt-in (``similarity=``) for review tooling: it rewrote 44.6 words
  per 1000 at 0.85 on the same text, 13.7 of them even with the vocabulary.

Only complete letter tokens are candidates. Contiguous alphanumeric identifiers
and tokens containing underscores are protected as a whole; the corrector never
extracts a letter-only fragment from a code such as ``5fractvre`` or ``B12``.
A hyphen-joined run is protected whole too when any part contains a digit or
underscore (``fractvre-5``, ``B12-fractvre``); digit-free hyphenations such as
``fractvre-related`` still correct part by part. Punctuation remains a
separator. The similarity is a string distance, not an OCR confidence — it is
recorded for the reviewer, never as a score.
"""
from __future__ import annotations

import re
from dataclasses import replace

from ocr_core.dictionaries import Match, MedicalDictionary
from ocr_core.engines.base import OCRResult

# Tokenize contiguous alphanumeric identifiers as a whole. A token containing
# any digit or underscore is protected rather than split into correctable parts.
# The hyphen stays a separator inside WORD_RE (prose hyphenations correct part
# by part), but HYSPAN_RE marks hyphen-joined runs with a digit or underscore
# anywhere as one protected mixed identifier — see correct_text.
_MARK = r"[\u0300-\u036F\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
WORD_RE = re.compile(r"\w(?:\w|" + _MARK + r")*")
HYSPAN_RE = re.compile(r"\w(?:\w|" + _MARK + r")*(?:-(?:\w(?:\w|" + _MARK + r")*))+")


class DictionaryCorrector:
    """Correct words of OCR text against a :class:`MedicalDictionary`.

    ``vocabulary`` is a second :class:`MedicalDictionary` of general words of
    the language (a frequency list) that must stay as read. With
    ``similarity=<float>`` the corrector switches to nearest-term matching at
    that threshold — an unsafe mode for automatic use, kept for review tools.
    The dictionary's own opt-in ``strip_article=True`` widens the visual
    search under the article ``ال`` (see ``ocr_core.dictionaries``).
    """

    def __init__(self, dictionary: MedicalDictionary,
                 vocabulary: MedicalDictionary | None = None, *,
                 similarity: float | None = None) -> None:
        if not isinstance(dictionary, MedicalDictionary) or len(dictionary) == 0:
            raise ValueError("dictionary يجب أن يكون MedicalDictionary غير فارغ")
        self.dictionary = dictionary
        self.vocabulary = vocabulary
        self.similarity = similarity
        if similarity is None and not isinstance(vocabulary, MedicalDictionary):
            raise ValueError(
                "التصحيح المعجمي يحتاج مفردات عامة (vocabulary): بلاها يتغيّر حرف "
                "واحد متشابه كلمات سليمة شائعة مثل «تعرف → تَعَرُّق». مرّر "
                "MedicalDictionary.from_path(قائمة_تكرر) أو اختر similarity= صراحةً")
        if vocabulary is not None and (
                not isinstance(vocabulary, MedicalDictionary) or len(vocabulary) == 0):
            raise ValueError("vocabulary يجب أن يكون MedicalDictionary غير فارغ")

    @property
    def mode(self) -> str:
        """``visual`` (one confusable letter) or ``similarity`` (opt-in)."""
        return "similarity" if self.similarity is not None else "visual"

    def match(self, word: str) -> Match | None:
        """The replacement for one word, or ``None`` when it must stay as read."""
        if self.vocabulary is not None and self.vocabulary.known(word):
            return None  # كلمة سليمة في اللغة — لا تُمسّ
        if self.similarity is not None:
            hit = self.dictionary.lookup(word, self.similarity)
            return Match(hit.term, hit.similarity, f"similarity≥{self.similarity}") if hit else None
        return self.dictionary.visual_match(word)

    def correct_text(self, text: str) -> tuple[str, list[dict]]:
        """Return ``(corrected_text, corrections)``; ``text`` itself is not modified."""
        out: list[str] = []
        corrections: list[dict] = []
        last = 0
        # رموز مختلطة موصولة بالشرطة: محمية كاملة (لا تقسيم ولا تصحيح أي جزء منها)
        protected = [m.span() for m in HYSPAN_RE.finditer(text)
                     if any(ch.isdigit() for ch in m.group()) or "_" in m.group()]
        for match in WORD_RE.finditer(text):
            start, end = match.span()
            if any(ps < end and start < pe for ps, pe in protected):
                continue  # جزء من شريحة موصولة بالشرطة تحتوي رقماً: تُحفظ كلها
            word = match.group()
            if any(ch.isdigit() for ch in word) or "_" in word:
                continue  # mixed alphanumeric/identifier token: preserve it whole
            hit = self.match(word)
            if hit is None:
                continue
            out.append(text[last:start])
            out.append(hit.term)
            last = end
            corrections.append({
                "from": word, "to": hit.term,
                "start": start, "end": end,  # offsets in the ORIGINAL text
                "similarity": hit.similarity,
                "evidence": hit.evidence,
            })
        out.append(text[last:])
        corrected = "".join(out)
        return corrected, corrections

    def apply(self, result: OCRResult) -> OCRResult:
        """Return a corrected copy of ``result`` for human review.

        ``text`` stays verbatim; the corrected text, the audit trail and the
        digits guardrail go under ``meta``. ``confidence`` is never touched.
        """
        corrected, corrections = self.correct_text(result.text)
        meta = dict(result.meta)
        meta.update(
            corrected_text=corrected,
            dict_corrections=corrections,
            dict_correction_count=len(corrections),
            dict_correction_mode=self.mode,
            digits_preserved=_digits(result.text) == _digits(corrected),
        )
        return replace(result, meta=meta)


_DIGITS_RE = re.compile(r"\d+")


def _digits(text: str) -> list[str]:
    return _DIGITS_RE.findall(text)
