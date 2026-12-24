"""Medical term dictionary for OCR post-correction.

Nothing is bundled with the package: the lexicon is chosen by the caller (an
explicit path or ``OMNI_DICT_PATH``), so the data licence stays with its
repository — e.g. omni-medical-dictionaries or arabic-medical-glossary.
Supported containers:

- ``.txt`` / ``.lst`` / ``.dic`` — one term per line (``#`` comments and blank
  lines ignored; an optional second column is a count — see ``min_count``).
- ``.csv`` / ``.tsv`` with a recognised header — the term columns are the ones
  named ``english`` / ``arabic`` / ``en`` / ``ar`` / ``term`` / ``word`` /
  ``headword`` (``columns=`` overrides the choice).
- ``.csv`` / ``.tsv`` without a recognised header — the first column is the term.
- A header with no recognised term column (``Type`` / ``Section`` / ``Content`` …)
  is skipped with a warning naming the columns: read as data, its labels would
  become "terms" that real words get corrected to.

OCR page dumps (``page`` / ``text`` / ``source`` columns — the TSV files of
omni-medical-dictionaries) and Git-LFS pointer files are **not** term lists and
are skipped with a warning. Only single-word terms (letters and combining marks
only) take part in word matching; a cell with punctuation, digits or several
words is kept in ``terms`` but never suggested as a replacement.

Matching policy (mirrors ``engines/base.py`` — nothing is invented):

- Words shorter than ``min_word_len``, known medical abbreviations, words with
  digits and words mixing Arabic and Latin letters are returned untouched.
- A word whose normalised form is a known term is returned untouched — a valid
  hamza / teh-marbuta variant is never restyled.
- A word that is an Arabic clitic (``ال`` / ``وال`` / ``بال`` … or a pronoun
  suffix ``ه`` / ``ها`` / ``هم`` …) attached to a known term is left as read:
  otherwise «الكسور» would be "corrected" to «كسور» by dropping the article.
- ``visual_match`` is the only evidence the dictionary can give: the word
  turns into exactly one known term when exactly one visually confusable letter
  (a dot or a shape: ``ب/ت/ث``، ``ج/ح/خ``، ``ة/ه``، ``rn/m`` …) is changed — on
  the word itself or on its stem once a clitic (``و`` / ``ب`` / ``ل`` / ``ك`` /
  ``ف``, a pronoun suffix) is set aside. It is a suggestion for a reviewer, not
  proof: on 191k words of the Syrian drug reference it suggested 26 changes
  (0.14 per 1000) with a general vocabulary protecting known words — 6 right
  («البرموت → البزموت») and 20 wrong, valid words one dot from a glossary term
  («التشمع → التسمع»). ``strip_article=True`` also sets the article ``ال`` aside:
  143 suggestions there (0.75 per 1000) — 53 right («الجراتيم → الجراثيم») and
  90 wrong, 66 of them one valid word the vocabulary lacks («التيوفيلين» →
  «البيوفيلين»). More true fixes and more false ones: hence an opt-in.
- A similarity score is **not** evidence of an OCR error: on the same text,
  nearest-term matching without a vocabulary rewrote 155.6 words per 1000 at
  0.80, 44.6 at 0.85 («الدم → القدم» ×707) and still 10.5 at 0.90.
- ``lookup`` is the raw nearest-term search (rapidfuzz when installed, difflib
  otherwise — the same 2·common/len formula) for review tooling; its similarity
  is a string distance, never an OCR confidence.
"""
from __future__ import annotations

import csv
import difflib
import io
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple, Optional, Sequence

logger = logging.getLogger(__name__)

# عتبة البحث بالتشابه (lookup) — أقل ضرر قيس عملياً: 10.45 تغييراً لكل ألف كلمة
# على نص حقيقي عند 0.90 مقابل 44.55 عند 0.85 و155.64 عند 0.80. ليست دليلاً على خطأ.
DEFAULT_CUTOFF = 0.90
DEFAULT_ABBREVIATIONS = frozenset({
    "BP", "ORIF", "DHS", "MRI", "CT", "ECG", "ICU", "IV", "IM", "PO", "PRN",
    "BID", "TID", "QID", "WBC", "RBC", "Hb", "CRP", "ESR", "ROM", "ACL", "PCL",
    "THR", "TKR",
})
# الحروف المتشابهة بصرياً في الطباعة: نقطة (ب ت ث …) أو شكل (ة ه، ى ي، رن/م).
# مجموعات الخط اليدوي الأوسع (ب/ن، ك/ل، ا/ل) رُفضت: على النص الحقيقي ضاعفت
# الاقتراحات الظالمة 5 مرات (20 → 100) وما زادت الصحيحة إلا من 6 إلى 9.
DEFAULT_CONFUSIONS = ("بتث", "جحخ", "درز", "سش", "صض", "طظ", "عغ", "فق", "ةه", "ىيئ", "وؤ",
                      "il", "ce", "ao", "uv", "gq", "hb", "tf", "yv")
_LATIN_MULTI = ("m", "rn")  # حرفان مقابل حرف واحد في الخطوط المصفوفة

# أدوات التعريف والربط وضمائر المتصل — بالصيغة المطبَّعة (أ → ا).
_PREFIX_CLITICS = ("بال", "كال", "فال", "وال", "لل", "ال", "و", "ب", "ل", "ك", "ف")
_SUFFIX_CLITICS = ("هما", "هم", "هن", "ها", "كم", "كن", "نا", "ه", "ك")
# ما يُنزع للبحث عن خطأ في الجذر: حروف العطف والجر والضمائر.
_DETACHABLE_PREFIXES = ("و", "ب", "ل", "ك", "ف")
# أداة التعريف لا تُنزع إلا بخيار صريح (strip_article=True) — انظر docstring صنف
# MedicalDictionary: على النص الحقيقي رفعت الاقتراحات من 26 إلى 143، الصحيحة من 6
# إلى 53 والظالمة من 20 إلى 90 (66 منها كلمة «التيوفيلين» السليمة غائبةً عن المفردات).
_ARTICLE_PREFIXES = ("بال", "كال", "فال", "وال", "لل", "ال")

LIST_SUFFIXES = (".txt", ".lst", ".dic")
TABLE_SUFFIXES = (".csv", ".tsv")
TERM_COLUMNS = frozenset({
    "english", "arabic", "en", "ar", "term", "word", "headword",
    "term_ar", "term_en", "ar_term", "en_term",
})
PAGE_DUMP_COLUMNS = frozenset({"page", "text"})
# أسماء أعمدة لا تكون مصطلحاً قطّ: وجود أحدها في أول سطر يكشف رأساً مجهولاً
HEADER_HINTS = frozenset({
    "definition", "definition_raw", "source", "section", "subsection", "type",
    "content", "description", "id", "index", "notes", "note", "url", "lemma",
    "translation", "translations", "transliteration", "pronunciation", "pos",
    "part_of_speech", "example", "examples", "category", "page", "text", "code",
})
MAX_TERM_LEN = 64
LFS_POINTER = "version https://git-lfs.github.com/spec/v1"  # ملف لم يُنزّل بعد git lfs pull

# تطبيع للمطابقة فقط — الصيغة الأصلية للمصطلح هي ما يُعاد للمستخدم.
# ة/ه وى/ي لا يوحَّدان: اختلاف معنوي في الطبي (انظر تحذير METRIC BIAS في
# postprocess/normalization.py) ويُترك لقاعدة الدليل البصري أن تحكم عليه.
_DIACRITICS_RE = re.compile("[\u0617-\u061A\u064B-\u0652\u0670]")
_TATWEEL_RE = re.compile("\u0640+")
_ALEF_RE = re.compile("[إأٱآ]")
# NFC لا يركّب الهمزة مع الألف (استثناء تركيب)، فتأتي مفكّكة من بعض المحركات.
_HAMZA_RE = re.compile("و\u0654|ي\u0654|[إأٱآا][\u0654\u0655]|[\u0654\u0655]")
_HAMZA_MAP = {"و\u0654": "ؤ", "ي\u0654": "ئ", "\u0654": "", "\u0655": ""}
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_STRIP_CHARS = " \t\r\n\"'«»“”‘’()[]{}"
_WHITESPACE_RE = re.compile(r"\s+")
_LIST_COLUMNS_RE = re.compile(r"[\t ]+")


def normalize_word(word: str) -> str:
    """Normalise a word for matching: NFC, no tashkeel/tatweel, one alef, lower-case."""
    word = unicodedata.normalize("NFC", word)
    word = _DIACRITICS_RE.sub("", word)
    word = _TATWEEL_RE.sub("", word)
    word = _HAMZA_RE.sub(lambda m: _HAMZA_MAP.get(m.group(), "ا"), word)
    word = _ALEF_RE.sub("ا", word)
    return word.strip().lower()


def _is_letter_or_mark(ch: str) -> bool:
    return ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc")


def _is_clitic_variant(key: str, term_key: str) -> bool:
    """True when one form is the other with an Arabic clitic attached (Arabic only)."""
    if len(key) == len(term_key) or not (_ARABIC_RE.search(key) or _ARABIC_RE.search(term_key)):
        return False
    longer, shorter = (key, term_key) if len(key) > len(term_key) else (term_key, key)
    return (any(longer.startswith(p) and longer[len(p):] == shorter for p in _PREFIX_CLITICS)
            or any(longer.endswith(s) and longer[:-len(s)] == shorter for s in _SUFFIX_CLITICS))


def _clitic_pairs(key: str, prefixes: Sequence[str]) -> Iterator[tuple[str, str, str]]:
    """``(prefix, suffix, stem)`` for every clitic split of ``key``, bare stem first."""
    prefixes = [p for p in prefixes if key.startswith(p)]
    suffixes = [s for s in _SUFFIX_CLITICS if key.endswith(s)]
    for p in [""] + prefixes:
        for s in [""] + suffixes:
            stem = key[len(p):len(key) - len(s)]
            if stem:
                yield p, s, stem


def _prefix_end(word: str, clitic: str) -> int:
    """Where the stem starts in ``word`` as typed (diacritics and tatweel shift it)."""
    for i in range(1, len(word)):
        if normalize_word(word[:i]) == clitic:
            return i
    return 0


def _suffix_start(word: str, clitic: str) -> int:
    for i in range(len(word) - 1, 0, -1):
        if normalize_word(word[i:]) == clitic:
            return i
    return 0


def _stem_splits(word: str, prefixes: Sequence[str]) -> list[tuple[int, int, str, str]]:
    """``(start, end, prefix, suffix)``: character boundaries of each stem of ``word``."""
    key = normalize_word(word)
    splits = []
    for p, s, stem in _clitic_pairs(key, prefixes):
        start = _prefix_end(word, p) if p else 0
        end = _suffix_start(word, s) if s else len(word)
        if start < end and normalize_word(word[start:end]) == stem:
            splits.append((start, end, p, s))
    return splits


def _confusable_map(groups: Sequence[str]) -> dict[str, str]:
    """letter → the other letters of its group(s), Arabic and Latin side by side.

    A letter may sit in two groups (``v`` is in ``uv`` and ``yv``): the partners
    are merged — the last group must not overwrite the others.
    """
    partners: dict[str, list[str]] = {}
    for group in groups:
        for ch in group:
            others = partners.setdefault(ch, [])
            others += [c for c in group if c != ch and c not in others]
    return {ch: "".join(others) for ch, others in partners.items()}


class Match(NamedTuple):
    """A replacement candidate: the term, the string similarity and what justified it."""

    term: str
    similarity: float
    evidence: str = ""


def _clean_term(raw: str) -> str:
    term = _WHITESPACE_RE.sub(" ", raw).strip(_STRIP_CHARS)
    return term if len(term) <= MAX_TERM_LEN else ""


def _is_plain_word(term: str) -> bool:
    """Letters and combining marks only — a replacement can never inject punctuation."""
    return bool(term) and all(_is_letter_or_mark(ch) for ch in term)


# UTF-8 أولاً ثم Windows-1256 (ترميز الملفات العربية القديم في المنظومة)؛
# UTF-16 فقط مع BOM وإلا فكّك أي عدد زوجي من البايتات كأنه نص.
_ENCODINGS = ("utf-8-sig", "cp1256")


def _decode(data: bytes, path: Path) -> str:
    """Strict decoding: a mis-decoded lexicon would look like a working one."""
    encodings = ("utf-16",) if data[:2] in (b"\xff\xfe", b"\xfe\xff") else _ENCODINGS
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text
    raise UnicodeError(f"تعذّر فك ترميز {path.name} (ليس UTF-8 ولا Windows-1256)")


def _surface_order(term: str) -> tuple:
    # عند تعدد صيغ المصطلح (fracture/Fracture): الأحجام الصغيرة أولاً ثم أبجدياً —
    # فيكون الاختيار حتمياً مهما كان ترتيب الإدخال.
    return (not term.islower(), term)


class MedicalDictionary:
    """A set of words plus the two matching rules that can reuse them.

    The same class holds a medical term list and a general vocabulary (a
    frequency list): ``known`` treats both as "words that must stay as read".

    ``strip_article=True`` lets ``visual_match`` look for the error under the
    article ``ال`` as well. It is an opt-in because of what the real text
    showed: 143 suggestions instead of 26 per 191k words — 53 true fixes
    («الجراتيم → الجراثيم») instead of 6, and 90 wrong ones instead of 20,
    66 of them a single valid word a 50k general vocabulary lacked
    («التيوفيلين»). With a vocabulary that covers the domain the trade is
    worth it; without one the default is the quieter choice.
    """

    CACHE_SIZE = 4096

    def __init__(self, terms: Iterable[str] = (), *, min_word_len: int = 4,
                 abbreviations: Optional[Iterable[str]] = None,
                 confusions: Optional[Sequence[str]] = None,
                 strip_article: bool = False) -> None:
        if isinstance(min_word_len, bool) or not isinstance(min_word_len, int) or min_word_len < 1:
            raise ValueError("min_word_len يجب أن يكون عدداً صحيحاً موجباً")
        if not isinstance(strip_article, bool):
            raise ValueError("strip_article يجب أن يكون True أو False")
        self._terms: dict[str, None] = {}
        self._min_word_len = min_word_len
        self._abbreviations = frozenset(a.upper() for a in (
            DEFAULT_ABBREVIATIONS if abbreviations is None else abbreviations))
        self._confusable = _confusable_map(DEFAULT_CONFUSIONS if confusions is None else confusions)
        self._strip_article = strip_article
        self._detachable = (_DETACHABLE_PREFIXES + _ARTICLE_PREFIXES if strip_article
                            else _DETACHABLE_PREFIXES)
        self._index: dict[str, list[str]] = {}
        self._phrases: set[str] = set()  # مصطلحات متعددة الكلمات: معروفة ولا تُقترح
        self._keys: list[str] = []
        self._cache: dict[tuple[str, float], Optional[tuple[str, float]]] = {}
        self._dirty = False
        self.source: Optional[Path] = None
        self.load_report: list[dict] = []
        self.update(terms)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_path(cls, path=None, *, columns: Optional[Sequence[str]] = None,
                  min_word_len: int = 4, abbreviations: Optional[Iterable[str]] = None,
                  min_count: int = 1, strip_article: bool = False) -> "MedicalDictionary":
        """Load every term list under ``path`` (a file or a directory).

        ``path`` defaults to ``OMNI_DICT_PATH``. ``min_count`` applies to list
        files with a second count column (frequency lists): words below it are
        dropped. ``strip_article=True`` lets ``visual_match`` look for the error
        under the article ``ال`` as well (see the class docstring). Raises
        ``FileNotFoundError`` when neither is usable and ``ValueError`` when
        nothing could be loaded — an empty lexicon would silently "correct"
        nothing and look like success.
        """
        if path is None:
            path = os.environ.get("OMNI_DICT_PATH", "")
        if not path:
            raise FileNotFoundError("لم يُحدَّد مسار المعجم: مرّر path أو اضبط OMNI_DICT_PATH")
        root = Path(path)
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = sorted(p for p in root.rglob("*")
                           if p.is_file() and p.suffix.lower() in LIST_SUFFIXES + TABLE_SUFFIXES)
        else:
            raise FileNotFoundError(f"مسار المعجم غير موجود: {root}")
        terms: dict[str, None] = {}
        report: list[dict] = []
        for f in files:
            loaded, status = _load_file(f, columns, min_count)
            report.append({"file": f.name, "status": status, "terms": len(loaded)})
            if status == "ok":
                terms.update(dict.fromkeys(loaded))
            else:
                logger.warning("MedicalDictionary: تخطّي %s — %s", f, status)
        dictionary = cls(terms, min_word_len=min_word_len, abbreviations=abbreviations,
                         strip_article=strip_article)
        dictionary.source = root
        dictionary.load_report = report
        if not dictionary:
            raise ValueError(
                f"لم يُحمَّل أي مصطلح من {root} "
                f"({'; '.join(sorted({r['status'] for r in report})) or 'لا ملفات مدعومة'})")
        logger.info("MedicalDictionary: %d مصطلحاً من %s", len(dictionary), root)
        return dictionary

    # -- container surface -------------------------------------------------
    @property
    def terms(self) -> frozenset[str]:
        return frozenset(self._terms)

    @property
    def min_word_len(self) -> int:
        return self._min_word_len

    @property
    def abbreviations(self) -> frozenset[str]:
        return self._abbreviations

    @property
    def strip_article(self) -> bool:
        """True when ``visual_match`` also looks for the error under the article ``ال``."""
        return self._strip_article

    def __len__(self) -> int:
        return len(self._terms)

    def __repr__(self) -> str:
        return f"MedicalDictionary({len(self)} terms)"

    def add(self, term: str) -> None:
        clean = _clean_term(term)
        if clean:
            self._terms[clean] = None
            self._dirty = True
            self._cache.clear()

    def update(self, terms: Iterable[str]) -> None:
        for term in terms:
            self.add(term)

    # -- is this a word we know? -------------------------------------------
    def known(self, word: str) -> bool:
        """True when ``word`` is a known term, alone or with an Arabic clitic attached."""
        self._ensure_index()
        key = normalize_word(word)
        if key in self._index or key in self._phrases:
            return True
        return any(stem in self._index for p, s, stem in _clitic_pairs(key, _PREFIX_CLITICS) if p or s)

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and self.known(word)

    # -- matching ----------------------------------------------------------
    def visual_match(self, word: str) -> Optional[Match]:
        """The term ``word`` turns into when exactly one confusable letter is changed.

        The letter is looked for on the stem, so an error may sit in a word
        that carries a clitic («والثهاب» → «والتهاب»); the clitic stays attached
        and the replacement must be unique. With ``strip_article=True`` the
        article «ال» is set aside the same way («الجراتيم» → «الجراثيم»).
        A stripped stem must be one letter
        longer than a bare word: a false split («ف» + «موية») would otherwise
        read as evidence. ``None`` when the word must stay as read: protected
        (short, abbreviation, digits, mixed scripts), already known, or no term
        — or more than one — one confusion away (ambiguity is left to the reviewer).
        """
        if not self._correctable(word) or self.known(word):
            return None
        key = normalize_word(word)
        found: dict[str, tuple[str, float, str]] = {}  # replacement key → (surface, similarity, evidence)
        for start, end, p, s in _stem_splits(word, self._detachable):
            stem = key[len(p):len(key) - len(s)]
            if len(stem) < self._min_word_len + bool(p or s):
                continue
            for variant in self._confusion_variants(stem):
                if variant in self._index and not _is_clitic_variant(stem, variant):
                    full = p + variant + s
                    if full not in found:
                        surface = (word[:start]
                                   + _match_style(self._index[variant][0], word[start:end])
                                   + word[end:])
                        found[full] = (surface, round(_ratio(key, full), 3),
                                       _edit_description(key, full))
        if len(found) != 1:
            return None
        surface, similarity, evidence = next(iter(found.values()))
        return Match(surface, similarity, evidence)

    def lookup(self, word: str, cutoff: float = DEFAULT_CUTOFF) -> Optional[Match]:
        """Nearest single-word term for ``word`` with similarity >= ``cutoff``.

        A similarity score is not evidence of an OCR error (see the module
        docstring): this is the raw search for review tooling and for a caller
        who guards it with a general vocabulary. Returns ``None`` when the word
        is protected, already known, a clitic-attached term, or has no close term.
        """
        if not self._correctable(word) or self.known(word):
            return None
        key = normalize_word(word)
        self._ensure_index()
        cache_key = (key, cutoff)
        if cache_key in self._cache:
            hit = self._cache[cache_key]
        else:
            hit = self._closest(key, cutoff)
            if len(self._cache) < self.CACHE_SIZE:
                self._cache[cache_key] = hit
        if hit is None:
            return None
        best_key, similarity = hit
        return Match(_match_style(self._index[best_key][0], word), round(similarity, 3))

    def correct(self, word: str) -> str:
        """Return the one-confusable-letter term when there is one, else ``word`` as read."""
        hit = self.visual_match(word)
        return hit.term if hit else word

    # -- internals ---------------------------------------------------------
    def _closest(self, key: str, cutoff: float) -> Optional[tuple[str, float]]:
        hits = _candidates(key, self._keys, cutoff)
        if not hits or any(_is_clitic_variant(key, hit[0]) for hit in hits):
            return None
        return hits[0]

    def _correctable(self, word: str) -> bool:
        if not word or any(ch.isdigit() for ch in word):
            return False
        if word.upper() in self._abbreviations:
            return False
        if _ARABIC_RE.search(word) and _LATIN_RE.search(word):
            return False
        return len(normalize_word(word)) >= self._min_word_len

    def _confusion_variants(self, key: str) -> Iterator[str]:
        for i, ch in enumerate(key):
            for other in self._confusable.get(ch, ""):
                yield key[:i] + other + key[i + 1:]
        if not _ARABIC_RE.search(key):  # m ↔ rn فقط للكلمات اللاتينية
            for i in range(len(key) - 1):
                if key.startswith(_LATIN_MULTI[1], i):
                    yield key[:i] + _LATIN_MULTI[0] + key[i + 2:]
                if key.startswith(_LATIN_MULTI[0], i):
                    yield key[:i] + _LATIN_MULTI[1] + key[i + 1:]

    def _ensure_index(self) -> None:
        if self._dirty:
            index: dict[str, list[str]] = {}
            phrases: set[str] = set()
            for term in self._terms:
                if _is_plain_word(term):  # word-level lookup: single words only
                    index.setdefault(normalize_word(term), []).append(term)
                else:
                    phrases.add(normalize_word(term))
            self._index = {key: sorted(forms, key=_surface_order) for key, forms in index.items()}
            self._phrases = phrases
            self._keys = sorted(index)
            self._cache.clear()
            self._dirty = False


def _match_style(term: str, word: str) -> str:
    """Keep the token's case pattern and, for Arabic, its diacritics or lack of them."""
    if word.isupper() and not term.isupper():
        term = term.upper()
    elif word[:1].isupper() and term[:1].islower():
        term = term[:1].upper() + term[1:]
    if not _DIACRITICS_RE.search(word):
        term = _DIACRITICS_RE.sub("", term)
    return term


def _ratio(a: str, b: str) -> float:
    """2·common/len — the same formula rapidfuzz and difflib report."""
    return difflib.SequenceMatcher(None, a, b).ratio()


def _edit_description(before: str, after: str) -> str:
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before, after).get_opcodes():
        if tag != "equal":
            return f"{before[i1:i2]}→{after[j1:j2]}"
    return ""


def _sorted_hits(hits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    # score desc, then key — ties resolve the same way under either backend
    return sorted(hits, key=lambda h: (-h[1], h[0]))


def _rapidfuzz_candidates(key: str, choices: list[str],
                          cutoff: float) -> list[tuple[str, float]]:
    from rapidfuzz import fuzz, process  # lazy: optional extra

    hits = process.extract(key, choices, scorer=fuzz.ratio, processor=None,
                           limit=2, score_cutoff=cutoff * 100)
    return _sorted_hits([(choice, score / 100) for choice, score, _ in hits])


def _difflib_candidates(key: str, choices: list[str], cutoff: float) -> list[tuple[str, float]]:
    # seq2 = المفتاح مرة واحدة (يُحتفظ به مخزَّناً)، وseq1 يُبدَّل لكل مرشح
    matcher = difflib.SequenceMatcher(None, "", key)
    scored = []
    for hit in difflib.get_close_matches(key, choices, n=2, cutoff=cutoff):
        matcher.set_seq1(hit)
        scored.append((hit, matcher.ratio()))
    return _sorted_hits(scored)


def _candidates(key: str, choices: list[str], cutoff: float) -> list[tuple[str, float]]:
    """Up to two nearest terms at ``cutoff`` or more (best first)."""
    try:
        return _rapidfuzz_candidates(key, choices, cutoff)
    except ImportError:
        return _difflib_candidates(key, choices, cutoff)


def _term_columns(first_row: list[str], columns: Optional[Sequence[str]],
                  path: Path) -> tuple[Optional[list[int]], Optional[str]]:
    """``(term column indexes, skip reason)``; indexes ``None`` = headerless file."""
    names = [cell.strip().lower() for cell in first_row]
    if columns:
        missing = [c for c in columns if c.lower() not in names]
        if missing:
            raise ValueError(f"أعمدة غير موجودة في {path.name}: {missing} (الرأس: {names})")
        return [names.index(c.lower()) for c in columns], None
    if PAGE_DUMP_COLUMNS <= set(names):
        return [], "OCR page dump (page/text/source) — ليس قائمة مصطلحات"
    known = [i for i, name in enumerate(names) if name in TERM_COLUMNS]
    if known:
        return known, None
    # رأس معروف أنه رأس (Type/Section/Content… أو product,section_en,…) بلا عمود
    # مصطلح: لو قُرئ كبيانات لصارت كلمات الرأس وقيمُه «مصطلحات» تُصحَّح نحوها الكلمات.
    if _looks_like_header(names):
        shown = ", ".join(cell.strip() for cell in first_row if cell.strip())
        return [], f"رأس بلا عمود مصطلحات ({shown}) — مرّر columns= باسم عمود المصطلح"
    return None, None


_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")


def _looks_like_header(names: list[str]) -> bool:
    """صيغة أسماء أعمدة (identifier-like) أو اسم عمود معروف — لا صفاً من بيانات.

    صف بيانات ثنائي اللغة فيه حروف عربية أو مسافات، فلا يقع في القاعدة.
    """
    cells = [name for name in names if name]
    return bool(set(cells) & HEADER_HINTS) or (
        len(cells) >= 2 and all(_IDENTIFIER_RE.fullmatch(name) for name in cells))


def _load_file(path: Path, columns: Optional[Sequence[str]],
               min_count: int) -> tuple[list[str], str]:
    """Terms of one file and a status: ``ok`` or the reason it was skipped."""
    suffix = path.suffix.lower()
    if suffix not in LIST_SUFFIXES + TABLE_SUFFIXES:
        return [], "unsupported suffix"
    try:
        text = _decode(path.read_bytes(), path)
    except (OSError, UnicodeError) as exc:
        return [], f"error: {exc}"
    if text.startswith(LFS_POINTER):
        return [], "Git LFS مؤشر لا بيانات — نزّل الملف بـ git lfs pull"
    try:
        if suffix in LIST_SUFFIXES:
            return _read_list(text, min_count), "ok"
        return _read_table(text, suffix, columns, path)
    except (OSError, csv.Error) as exc:
        return [], f"error: {exc}"


def _read_list(text: str, min_count: int) -> list[str]:
    """One term per line; ``word<TAB or space>count`` rows honour ``min_count``."""
    terms = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cells = _LIST_COLUMNS_RE.split(line, maxsplit=1)
        clean = _clean_term(cells[0])
        if not clean:
            continue
        if len(cells) == 2 and cells[1].replace(".", "", 1).isdigit() and float(cells[1]) < min_count:
            continue
        terms.append(clean)
    return terms


def _read_table(text: str, suffix: str, columns: Optional[Sequence[str]],
                path: Path) -> tuple[list[str], str]:
    """Read a CSV/TSV file: (terms, status) with status ``ok`` or a skip reason."""
    reader = csv.reader(io.StringIO(text, newline=None), delimiter="\t" if suffix == ".tsv" else ",")
    try:
        first = next(reader)
    except StopIteration:
        return [], "empty file"
    indexes, reason = _term_columns(first, columns, path)
    if reason:
        return [], reason
    headerless = indexes is None
    if headerless:
        indexes = [0]
    rows = _chain_first(first, reader) if headerless else reader
    terms = [t for row in rows for t in (
        _clean_term(row[i]) for i in indexes if i < len(row)) if t]
    return terms, "ok"


def _chain_first(first: list[str], reader):
    yield first
    yield from reader
