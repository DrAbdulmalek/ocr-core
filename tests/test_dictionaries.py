"""قاموس المصطلحات الطبية — قاعدتا المطابقة والتحميل من الملفات (المرحلة 1 من النواة).

قاعدة الدليل البصري (visual_match) هي التصحيح الذي يضمنه القاموس؛ البحث
بالتشابه (lookup) أداة مراجعة يُختبر عبر محرّكَيه (rapidfuzz و difflib). لا شيء
يُختلق: ما لا يُثبَت أنه خطأ يُترك كما قُرئ.
"""
import logging

import pytest

from ocr_core.dictionaries import (
    DEFAULT_ABBREVIATIONS, DEFAULT_CONFUSIONS, DEFAULT_CUTOFF, Match, MedicalDictionary,
    normalize_word,
)
from ocr_core.dictionaries import client


def _no_rapidfuzz(*_args, **_kwargs):
    raise ImportError("rapidfuzz is disabled by the test")


@pytest.fixture(params=["rapidfuzz", "difflib"])
def backend(request, monkeypatch):
    """يجبر محرّك بحث التشابه المطلوب؛ حالة rapidfuzz تُتخطّى إن لم تُثبَّت الحزمة."""
    if request.param == "difflib":
        monkeypatch.setattr(client, "_rapidfuzz_candidates", _no_rapidfuzz)
    else:
        pytest.importorskip("rapidfuzz")
    return request.param


# -- التطبيع (للمطابقة فقط؛ الصيغة الأصلية هي ما يُعاد) ------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Fracture", "fracture"),
    ("  FRACTURE ", "fracture"),
    ("اَلــتِهاب", "التهاب"),  # فتحة وكسرة وتطويل
    ("مَرَضٌ", "مرض"),
    ("السُّكَّري", "السكري"),
    ("أإآٱا", "ااااا"),
    ("ا" + "\u0654" + "لتهاب", "التهاب"),  # همزة مفكّكة فوق الألف (NFC لا يركّبها)
    ("ا" + "\u0655" + "لتهاب", "التهاب"),  # همزة مفكّكة تحت الألف
    ("ب" + "ي" + "\u0654" + "ر", "بئر"),
    ("س" + "و" + "\u0654" + "ال", "سؤال"),
    ("كسورٌ", "كسور"),
    # ة/ه وى/ي لا يوحَّدان: اختلاف معنوي وليس شكلياً
    ("غدة", "غدة"),
    ("غده", "غده"),
    ("على", "على"),
    ("علي", "علي"),
])
def test_normalize_word(raw, expected):
    assert normalize_word(raw) == expected


# -- الدليل البصري: حرف واحد متشابه ---------------------------------------------

@pytest.mark.parametrize("term, word, evidence", [
    ("التهاب", "الثهاب", "ث→ت"),    # نقطة: ث/ت
    ("كسور", "كشور", "ش→س"),        # نقطة: س/ش
    ("عظام", "غظام", "غ→ع"),        # نقطة: غ/ع
    ("الفخاخ", "الفحاخ", "ح→خ"),    # نقطة: ج/ح/خ
    ("بطانة", "بطانه", "ه→ة"),      # شكل النهاية
])
def test_one_confusable_letter_is_corrected(term, word, evidence):
    hit = MedicalDictionary({term}).visual_match(word)
    assert hit == Match(term, pytest.approx((len(word) - 1) / len(word), abs=0.001), evidence)
    assert MedicalDictionary({term}).correct(word) == term


def test_diacritics_follow_the_word():
    dictionary = MedicalDictionary({"التِهاب"})
    assert dictionary.visual_match("الثِّهاب").term == "التِهاب"  # الكلمة مشكَّلة فتبقى همزتها
    assert dictionary.visual_match("الثهاب").term == "التهاب"     # بلا تشكيل فبلا تشكيل


def test_case_pattern_is_kept():
    dictionary = MedicalDictionary({"fracture"})
    assert dictionary.correct("fractvre") == "fracture"  # v/u
    assert dictionary.correct("Fractvre") == "Fracture"
    assert dictionary.correct("FRACTVRE") == "FRACTURE"


def test_rn_and_m_are_confusable_in_latin():
    # في الخطوط المصفوفة قد تُقرأ m حرفين (rn) والعكس — حرفان مقابل حرف واحد
    assert MedicalDictionary({"pneumonia"}).correct("pneurnonia") == "pneumonia"
    assert MedicalDictionary({"external"}).correct("extemal") == "external"


def test_a_letter_in_two_groups_keeps_both_partners():
    # v في مجموعتين (uv و yv): المجموعة الثانية لا تطغى على الأولى
    assert client._confusable_map(["uv", "yv"]) == {"u": "v", "v": "uy", "y": "v"}
    assert MedicalDictionary({"very"}).correct("uery") == "very"
    assert MedicalDictionary({"curry"}).correct("cvrry") == "curry"


def test_ambiguity_is_left_to_the_reviewer():
    # «الثهاب»: ث→ت تعطي «التهاب»، وث→ب تعطي «البهاب» — لا تُختار صيغة عن أخرى
    assert MedicalDictionary({"التهاب", "البهاب"}).visual_match("الثهاب") is None
    assert MedicalDictionary({"البهاب"}).correct("الثهاب") == "البهاب"


def test_custom_confusion_groups():
    assert MedicalDictionary({"كسور"}, confusions=["سق"]).correct("كقور") == "كسور"
    assert MedicalDictionary({"كسور"}).correct("كقور") == "كقور"


def test_default_groups_cover_dots_and_endings():
    assert set(DEFAULT_CONFUSIONS) >= {"بتث", "جحخ", "ةه", "ىيئ", "il", "uv"}


# -- ما يُترك كما قُرئ ----------------------------------------------------------

def test_non_confusable_difference_is_untouched():
    # «التهاد»: د ليست من عائلة ب/ت/ث — ليست خطأ نقطة، فلعلها كلمة سليمة
    assert MedicalDictionary({"التهاب"}).correct("التهاد") == "التهاد"


def test_dropped_letter_is_not_corrected_by_the_visual_rule():
    # حرف ساقط: دليل غير كافٍ — يُترك للمراجع (وضع التشابه الصريح يلتقطه)
    assert MedicalDictionary({"fracture"}).correct("fractur") == "fractur"


def test_short_word_is_untouched():
    assert MedicalDictionary({"abcd"}).correct("abc") == "abc"
    assert MedicalDictionary({"كسور"}).correct("كشور") == "كسور"  # 4 أحرف: مقبولة


def test_abbreviation_is_untouched():
    assert MedicalDictionary({"orifx"}).correct("ORIF") == "ORIF"
    assert MedicalDictionary({"xyzw"}, abbreviations=["XYZ"]).correct("xyz") == "xyz"
    assert {"ORIF", "MRI", "CT"} <= DEFAULT_ABBREVIATIONS


@pytest.mark.parametrize("word", ["B12x", "5fracture", "fracture5"])
def test_words_with_digits_are_untouched(word):
    assert MedicalDictionary({"fracture"}).correct(word) == word


def test_mixed_script_word_is_untouched():
    assert MedicalDictionary({"fracture", "كسور"}).correct("كسورABC") == "كسورABC"


@pytest.mark.parametrize("word", ["fracture", "ألتهاب", "مَرَضٌ", "كســور"])
def test_known_word_with_any_valid_spelling_is_untouched(word):
    assert MedicalDictionary({"fracture", "التهاب", "مرض", "كسور"}).correct(word) == word


@pytest.mark.parametrize("word", ["الكسور", "كسوره", "وبطانته"])
def test_clitic_attached_term_is_untouched(word):
    assert MedicalDictionary({"كسور", "بطانة"}).correct(word) == word


def test_an_error_under_a_clitic_is_corrected_with_the_clitic_kept():
    # كثير من كلمات العربية تحمل حرف عطف أو جر أو ضميراً: يُبحث عن الخطأ في الجذر
    # (بصيغته في المعجم) والأداة تبقى مثبتة
    dictionary = MedicalDictionary({"كسور", "بطانة", "التهاب"})
    assert dictionary.correct("وبطانه") == "وبطانة"
    assert dictionary.visual_match("والثهاب") == Match("والتهاب", pytest.approx(0.857, abs=0.001), "ث→ت")
    assert dictionary.visual_match("الثهابه") == Match("التهابه", pytest.approx(0.857, abs=0.001), "ث→ت")
    assert dictionary.visual_match("وثهاب") is None  # الجذر «ثهاب» قصير: لا دليل كافٍ ولا تُختلق أداة
    # مهما كان موضع القطع فالاستبدال يجب أن يكون وحيداً — التعدّد يُترك للمراجع
    assert MedicalDictionary({"القور"}).visual_match("والقوز").term == "والقور"
    assert MedicalDictionary({"القور", "والقود"}).visual_match("والقوز") is None
    assert MedicalDictionary({"كسور"}).correct("بلكسوز") == "بلكسوز"  # «بل» ليست أداة معروفة


def test_the_article_is_never_stripped_by_default_and_a_short_stem_is_not_evidence():
    # «التيوفيلين» اسم دواء و«البيوفيلين» اسم تجاري في المعجم: نقطة بينهما — نزع
    # «ال» يقرأهما خطأً؛ والاسم المعرَّف يُصحَّح إذا كان هو نفسه مصطلحاً
    assert MedicalDictionary({"بيوفيلين"}).correct("التيوفيلين") == "التيوفيلين"
    assert MedicalDictionary({"البيوفيلين"}).correct("التيوفيلين") == "البيوفيلين"
    assert MedicalDictionary({"كسور"}).correct("والكسوز") == "والكسوز"  # المعجم يخزّن «كسور» نكرة
    assert MedicalDictionary({"الكسور"}).correct("والكسوز") == "والكسور"
    # «فموية» فم + وية وليست «ف» + «موية»: جذر منزوع قصير ليس دليلاً
    assert MedicalDictionary({"مويه"}).correct("فموية") == "فموية"
    assert MedicalDictionary({"مويه"}).correct("موية") == "مويه"  # الكلمة وحدها (4 أحرف) مقبولة


def test_the_article_is_set_aside_only_on_request():
    # الخطأ نفسه يقع في الاسم المعرَّف كما في النكرة: «الجراتيم» (ت/ث) هو أشهر خطأ حقيقي
    # في المرجع الدوائي، والمعجم يخزّن «جراثيم» نكرة. الخيار يرفع الصحيحة من 6 إلى 53
    # والظالمة من 20 إلى 90 على 191 ألف كلمة — لهذا هو opt-in صريح لا افتراضي.
    default = MedicalDictionary({"جراثيم"})
    assert default.strip_article is False
    assert default.visual_match("الجراتيم") is None
    assert default.visual_match("والجراتيم") is None
    opt_in = MedicalDictionary({"جراثيم"}, strip_article=True)
    assert opt_in.strip_article is True
    assert opt_in.visual_match("الجراتيم") == Match("الجراثيم", pytest.approx(0.875, abs=0.001), "ت→ث")
    # عطف + تعريف + ضمير متصل: الأدوات كلها تبقى والبحث في الجذر وحده
    assert opt_in.visual_match("والجراتيم") == Match("والجراثيم", pytest.approx(0.889, abs=0.001), "ت→ث")
    assert opt_in.visual_match("والجراتيمهم") == Match(
        "والجراثيمهم", pytest.approx(0.909, abs=0.001), "ت→ث")
    # الخيار يخصّ البحث عن الخطأ فقط: known والكلمة المعروفة كما هما
    assert opt_in.known("جراثيم") and opt_in.known("الجراثيم")
    assert opt_in.visual_match("الجراثيم") is None
    # جذر منزوع قصير ليس دليلاً ولو كانت الأداة «ال» («ال» + «موية»)، وأكثر من مرشح = لا اقتراح
    assert MedicalDictionary({"مويه"}, strip_article=True).visual_match("الموية") is None
    assert MedicalDictionary({"جراثيم", "جرابيم"}, strip_article=True).visual_match("الجراتيم") is None


def test_strip_article_must_be_a_bool():
    with pytest.raises(ValueError, match="strip_article"):
        MedicalDictionary([], strip_article="yes")  # سلسلة غير فارغة: «الحقيقة» ليست خياراً


def test_from_path_passes_strip_article(tmp_path):
    source = tmp_path / "terms.txt"
    source.write_text("جراثيم\n", encoding="utf-8")
    assert MedicalDictionary.from_path(source).visual_match("الجراتيم") is None
    assert MedicalDictionary.from_path(source, strip_article=True).visual_match("الجراتيم").term == "الجراثيم"


def test_clitic_forms_on_both_sides_are_known_words():
    dictionary = MedicalDictionary({"كسور", "بطانة"})
    assert dictionary.known("وكسوره") and dictionary.known("فكسورنا")  # أداة قبل الضمير المتصل
    assert dictionary.known("للكسور") and dictionary.known("وبطانة")
    # صيغ ضمير غير مدرجة (بطانة + ت + هم): ليست معروفة — تُترك كما قُرئ
    assert not dictionary.known("وبطانتهم") and not dictionary.known("وبكسورهم")


# -- هل هذه كلمة نعرفها؟ ---------------------------------------------------------

def test_known_accepts_the_term_and_its_clitic_forms():
    dictionary = MedicalDictionary({"fracture", "كسور"})
    assert dictionary.known("Fracture") and dictionary.known("كسور")
    assert dictionary.known("اَلــكْسور") and dictionary.known("كسوره")
    assert not dictionary.known("كسر") and 5 not in dictionary
    assert not MedicalDictionary({"كسر"}).known("الكسور")  # حذف أداة التعريف لا يجعلها معروفة


# -- البحث بالتشابه (أداة مراجعة، ليس دليلاً) -------------------------------------

def test_lookup_is_the_raw_nearest_term_search(backend):
    hit = MedicalDictionary({"fracture", "femur"}).lookup("fractur", cutoff=0.8)
    assert hit == Match("fracture", pytest.approx(0.933, abs=0.001), "")
    assert MedicalDictionary({"femur"}).lookup("femr", cutoff=0.8) == Match(
        "femur", pytest.approx(0.889, abs=0.001), "")
    assert DEFAULT_CUTOFF == 0.90  # أقل ضرر قيس عملياً: 10.5 تغييرات لكل ألف كلمة (44.55 عند 0.85)


def test_lookup_default_cutoff(backend):
    assert MedicalDictionary({"fracture"}).lookup("fractur") is not None  # 0.933 ≥ 0.90
    assert MedicalDictionary({"femur"}).lookup("femr") is None  # 0.889 < 0.90


def test_lookup_below_cutoff_is_untouched(backend):
    assert MedicalDictionary({"fracture"}).lookup("fraxxxxx", cutoff=0.8) is None


def test_lookup_tie_break_is_deterministic_whatever_the_insertion_order(backend):
    # 0.8 لكلتيهما؛ الأبجدي يحسم (v قبل w) مهما كان ترتيب الإدخال
    assert MedicalDictionary(["elbow", "elbov"]).lookup("elboz", cutoff=0.6).term == "elbov"
    assert MedicalDictionary(["elbov", "elbow"]).lookup("elboz", cutoff=0.6).term == "elbov"


def test_lookup_never_adds_or_drops_a_clitic(backend):
    assert MedicalDictionary({"كسور"}).lookup("الكسور", cutoff=0.6) is None
    assert MedicalDictionary({"التهاب"}).lookup("تهاب", cutoff=0.6) is None
    assert MedicalDictionary({"كسور"}).lookup("كسوره", cutoff=0.6) is None


def test_lookup_keeps_the_case_pattern(backend):
    assert MedicalDictionary({"fracture"}).lookup("Fractur", cutoff=0.8).term == "Fracture"


def test_both_backends_agree_on_medical_near_misses():
    pytest.importorskip("rapidfuzz")
    terms = sorted({"fracture", "femur", "patella", "meniscus", "التهاب", "كسور", "بطانة"})
    for key in ["fractur", "femur", "patela", "meniscu", "التهاد", "كسورر", "بطانه", "zzzzzzzz"]:
        assert ([(term, round(score, 6)) for term, score in client._difflib_candidates(key, terms, 0.6)]
                == [(term, round(score, 6)) for term, score
                    in client._rapidfuzz_candidates(key, terms, 0.6)]), key


def test_difflib_fallback_scores_the_real_similarity():
    assert client._difflib_candidates("fractur", ["fracture", "femur"], 0.6)[0] == (
        "fracture", pytest.approx(0.933, abs=0.001))


def test_multiword_and_punctuated_terms_are_never_replacements():
    dictionary = MedicalDictionary({"open fracture", "Alzheimer's", "(note)"})
    assert "open fracture" in dictionary and len(dictionary) == 3
    assert dictionary.visual_match("fractur") is None
    assert dictionary.lookup("Alzheimer", cutoff=0.8) is None


# -- الحاوية ----------------------------------------------------------------------

def test_empty_dictionary_accepts_terms_and_reindexes():
    dictionary = MedicalDictionary()
    assert len(dictionary) == 0 and "fracture" not in dictionary
    dictionary.add("fracture")
    assert len(dictionary) == 1 and "fracture" in dictionary and "Fracture" in dictionary
    assert dictionary.correct("fractvre") == "fracture"
    dictionary.update(["كسور"])
    assert dictionary.terms == {"fracture", "كسور"} and repr(dictionary) == "MedicalDictionary(2 terms)"


def test_terms_is_a_read_only_snapshot():
    dictionary = MedicalDictionary({"fracture"})
    assert isinstance(dictionary.terms, frozenset) and dictionary.terms == {"fracture"}
    with pytest.raises(AttributeError):
        dictionary.terms.add("femur")


def test_contains_accepts_normalised_variants():
    assert "اَلــتِهاب" in MedicalDictionary({"التهاب"})


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "4"])
def test_invalid_min_word_len_raises(bad):
    with pytest.raises(ValueError, match="min_word_len"):
        MedicalDictionary({"fracture"}, min_word_len=bad)


def test_min_word_len_gates_short_words():
    # كلمة من 3 أحرف بخطأ واحد = 0.667: بلا بوابة الطول كانت ستُلمس عند أي عتبة
    assert MedicalDictionary({"غدة"}, min_word_len=3).lookup("غده", cutoff=0.6).term == "غدة"
    assert MedicalDictionary({"غدة"}).lookup("غده", cutoff=0.6) is None


# -- التحميل من الملفات --------------------------------------------------------------

def test_from_path_reads_a_plain_list(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text("# تعليق\n\nfracture\nكسور\tكسر\nfracture\n", encoding="utf-8")
    dictionary = MedicalDictionary.from_path(path)
    assert dictionary.terms == {"fracture", "كسور"}
    assert dictionary.source == path
    assert dictionary.load_report == [{"file": "terms.txt", "status": "ok", "terms": 3}]


def test_from_path_reads_a_frequency_list_with_min_count(tmp_path):
    # قائمة تكرر: كلمة ثم عددها (مسافة أو جدولة) — min_count يقطع الذيل
    path = tmp_path / "freq.txt"
    path.write_text("# word count\nالدم 900\nكسور\t40\nمرض 3\nfemur 0\n", encoding="utf-8")
    default = MedicalDictionary.from_path(path)
    assert default.terms == {"الدم", "كسور", "مرض"}  # العدد 0 أقل من min_count الافتراضي (1)
    kept = MedicalDictionary.from_path(path, min_count=10)
    assert kept.terms == {"الدم", "كسور"}
    assert kept.load_report == [{"file": "freq.txt", "status": "ok", "terms": 2}]
    assert MedicalDictionary.from_path(path, min_count=0).terms == {"الدم", "كسور", "مرض", "femur"}


def test_from_path_directory_loads_supported_files_only(tmp_path):
    (tmp_path / "a.lst").write_text("femur\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.dic").write_text("  gypsum \n", encoding="utf-8")
    (tmp_path / "README.md").write_text("not a term list", encoding="utf-8")
    (tmp_path / "book.pdf").write_bytes(b"%PDF-1.4")
    dictionary = MedicalDictionary.from_path(tmp_path)
    assert dictionary.terms == {"femur", "gypsum"}
    assert dictionary.source == tmp_path


def test_from_path_csv_with_the_dictionaries_header(tmp_path):
    path = tmp_path / "eng_ara.csv"
    path.write_bytes("\ufeffenglish,arabic,definition_raw,source\n"
                     "fracture,كسر,\"<P>break\nof bone</P>\",Medicine\n"
                     "femur,femur,,Biology\n".encode("utf-8"))
    dictionary = MedicalDictionary.from_path(path)
    assert dictionary.terms == {"fracture", "كسر", "femur"}  # definition_raw ليس مصطلحاً
    assert dictionary.load_report == [{"file": "eng_ara.csv", "status": "ok", "terms": 4}]


def test_from_path_csv_with_the_dictionaries_bare_header(tmp_path):
    path = tmp_path / "combined.csv"
    path.write_text("english,arabic,source\nfracture,كسر,x\nfemur,عظم,x\n", encoding="utf-8")
    assert MedicalDictionary.from_path(path).terms == {"fracture", "كسر", "femur", "عظم"}


def test_from_path_tsv_with_the_glossary_header(tmp_path):
    path = tmp_path / "glossary.tsv"
    path.write_text("en\tar\tsection\ttype\tsource\n"
                    "INDICATIONS\tالاستطبابات\tHEADER\tterm\tabestudio\n", encoding="utf-8")
    assert MedicalDictionary.from_path(path).terms == {"INDICATIONS", "الاستطبابات"}


@pytest.mark.parametrize("name, text, expected", [
    ("words.tsv", "كسر\tfracture\nعظم\tbone\n", {"كسر", "عظم"}),  # بلا رأس: العمود الأول
    ("words.csv", "fracture,كسر\nfemur,عظم\n", {"fracture", "femur"}),
])
def test_from_path_headerless_table_takes_the_first_column(tmp_path, name, text, expected):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    assert MedicalDictionary.from_path(path).terms == expected


def test_from_path_columns_override(tmp_path):
    path = tmp_path / "lemmas.csv"
    path.write_text("lemma,ar,definition\nbreak,كسر,verb\n", encoding="utf-8")
    assert MedicalDictionary.from_path(path, columns=("ar",)).terms == {"كسر"}
    with pytest.raises(ValueError, match="أعمدة غير موجودة"):
        MedicalDictionary.from_path(path, columns=("nope",))


def test_from_path_skips_ocr_page_dumps(tmp_path, caplog):
    # ملفات omni-medical-dictionaries: page/text/source — عمودها الأول رقم صفحة
    (tmp_path / "al-mawrid.tsv").write_text('page\ttext\tsource\n1\t"كلمة"\tbook\n', encoding="utf-8")
    (tmp_path / "terms.txt").write_text("كسور\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        dictionary = MedicalDictionary.from_path(tmp_path)
    assert dictionary.terms == {"كسور"}
    assert dictionary.load_report == [
        {"file": "al-mawrid.tsv", "status": "OCR page dump (page/text/source) — ليس قائمة مصطلحات", "terms": 0},
        {"file": "terms.txt", "status": "ok", "terms": 1},
    ]
    assert "al-mawrid.tsv" in caplog.text and "page dump" in caplog.text


def test_from_path_skips_a_header_without_a_term_column(tmp_path, caplog):
    # المرجع الدوائي السوري بترميزه الحقيقي: BOM + Type/Section/Subsection/Content
    (tmp_path / "المرجع_الدوائي_السوري_v4.tsv").write_bytes(
        "\ufeffType\tSection\tSubsection\tContent\r\nDRUG\tالقلب\t\tنصّة\r\n".encode("utf-8"))
    # وملف hama_pharma الحقيقي: أسماء أعمدة بلا اسم عمود مصطلح معروف
    (tmp_path / "products.csv").write_bytes(
        "\ufeffproduct,section_en,section_ar,content_en,content_ar\r\nAugmentin,الجرعة,ب,Take 1,T\n".encode("utf-8"))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match="رأس بلا عمود مصطلحات"):
            MedicalDictionary.from_path(tmp_path)
    assert "رأس بلا عمود مصطلحات (Type, Section, Subsection, Content)" in caplog.text
    assert "رأس بلا عمود مصطلحات (product, section_en, section_ar, content_en, content_ar)" in caplog.text
    # اختيار صريح: عمود المحتوى يُحمَّل كما هو
    dictionary = MedicalDictionary.from_path(tmp_path / "المرجع_الدوائي_السوري_v4.tsv",
                                             columns=("Content",))
    assert dictionary.terms == {"نصّة"}  # DRUG وقيم Type لم تدخل


def test_from_path_skips_git_lfs_pointers(tmp_path):
    # ما يوجد في مستودع لم يُنفَّذ فيه git lfs pull: مؤشر لا بيانات
    (tmp_path / "all_pairs.csv").write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:4b8a1c0d9e2f7a6b5c3d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b\n"
        "size 912579\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Git LFS"):
        MedicalDictionary.from_path(tmp_path / "all_pairs.csv")


def test_from_path_decodes_cp1256_and_utf16_and_rejects_binary(tmp_path):
    (tmp_path / "cp1256.txt").write_bytes("كسر\nفخذ\n".encode("cp1256"))
    (tmp_path / "utf16.csv").write_bytes("كسر,fracture\nعظم,bone\n".encode("utf-16"))
    (tmp_path / "binary.csv").write_bytes(b"\x00\x01\x02\x03\x04")
    dictionary = MedicalDictionary.from_path(tmp_path)
    assert dictionary.terms == {"كسر", "فخذ", "عظم"}  # العمود الأول من الجدول بلا رأس
    status = {row["file"]: row["status"] for row in dictionary.load_report}
    assert status["cp1256.txt"] == "ok" and status["utf16.csv"] == "ok"
    assert status["binary.csv"].startswith("error:")


def test_from_path_fails_loud_when_nothing_loads(tmp_path):
    with pytest.raises(ValueError, match="لا ملفات مدعومة"):
        MedicalDictionary.from_path(tmp_path)  # مجلد بلا ملفات مدعومة
    (tmp_path / "dump.tsv").write_text("page\ttext\tsource\n1\tكلمة\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OCR page dump"):
        MedicalDictionary.from_path(tmp_path)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty file"):
        MedicalDictionary.from_path(empty)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF")
    with pytest.raises(ValueError, match="unsupported suffix"):
        MedicalDictionary.from_path(pdf)


def test_from_path_defaults_to_the_environment_variable(tmp_path, monkeypatch):
    path = tmp_path / "terms.txt"
    path.write_text("كسور\n", encoding="utf-8")
    monkeypatch.setenv("OMNI_DICT_PATH", str(path))
    assert MedicalDictionary.from_path().terms == {"كسور"}
    monkeypatch.setenv("OMNI_DICT_PATH", str(tmp_path / "missing.txt"))
    with pytest.raises(FileNotFoundError, match="غير موجود"):
        MedicalDictionary.from_path()
    monkeypatch.delenv("OMNI_DICT_PATH")
    with pytest.raises(FileNotFoundError, match="OMNI_DICT_PATH"):
        MedicalDictionary.from_path()
