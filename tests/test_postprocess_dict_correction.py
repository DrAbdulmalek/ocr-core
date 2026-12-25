"""التصحيح المعجمي بعد OCR — النص الخام محفوظ ومسار تدقيق لكل تغيير (المرحلة 1).

سياسة ``ocr_core.pipeline``: النص كما قُرئ لا يُعاد كتابته، والاقتراحات تحت
``meta`` لمراجعها الإنسان. الأرقام لا تتحرك أبداً (قاعدة ``postprocess.guardrails``)
و``confidence`` لا تُلمس (``engines/base.py``: 0.0 = مجهول، لا يُختلق).

الوضع الافتراضي = قاعدة الدليل البصري (حرف واحد متشابه) مع مفردات عامة تحمي
الكلمات السليمة؛ وضع التشابه يُختار صراحةً ولا يصلح للاستعمال الآلي.
"""
import pytest

from ocr_core.dictionaries import Match, MedicalDictionary
from ocr_core.engines.base import OCRResult
from ocr_core.postprocess import DictionaryCorrector
from ocr_core.postprocess.dict_correction import WORD_RE

TERMS = {"التهاب", "كسور", "بطانة", "fracture", "femur", "pneumonia"}
# كلمات سليمة لا تُمسّ: مفردات عامة (قائمة تكرر) وليست مصطلحات
VOCABULARY = {"the", "تعرف", "البهاب"}


@pytest.fixture
def corrector():
    return DictionaryCorrector(MedicalDictionary(TERMS), MedicalDictionary(VOCABULARY))


def test_general_vocabulary_is_required():
    dictionary = MedicalDictionary({"fracture"})
    with pytest.raises(ValueError, match="vocabulary"):
        DictionaryCorrector(dictionary)  # بلا مفردات: يُغيّر كلمات سليمة شائعة
    with pytest.raises(ValueError, match="vocabulary"):
        DictionaryCorrector(dictionary, MedicalDictionary())  # مفردات فارغة


def test_invalid_dictionary_raises():
    with pytest.raises(ValueError, match="dictionary"):
        DictionaryCorrector(MedicalDictionary(), MedicalDictionary(VOCABULARY))
    with pytest.raises(ValueError, match="dictionary"):
        DictionaryCorrector({"fracture"}, MedicalDictionary(VOCABULARY))


def test_mode_is_visual_by_default_and_similarity_only_when_asked():
    dictionary, vocabulary = MedicalDictionary(TERMS), MedicalDictionary(VOCABULARY)
    assert DictionaryCorrector(dictionary, vocabulary).mode == "visual"
    assert DictionaryCorrector(dictionary, vocabulary, similarity=0.85).mode == "similarity"
    assert DictionaryCorrector(dictionary, similarity=0.85).mode == "similarity"  # opts in بلا مفردات


def test_match_returns_the_evidence_or_none(corrector):
    assert corrector.match("الثهاب") == Match("التهاب", pytest.approx(0.833, abs=0.001), "ث→ت")
    assert corrector.match("fractvre") == Match("fracture", pytest.approx(0.875, abs=0.001), "v→u")
    assert corrector.match("بطانه") == Match("بطانة", pytest.approx(0.8, abs=0.001), "ه→ة")
    assert corrector.match("كسور") is None  # مصطلح معروف
    assert corrector.match("تعرف") is None  # كلمة سليمة في المفردات
    assert corrector.match("ORIF") is None and corrector.match("B12") is None
    assert corrector.match("fractur") is None  # حرف ساقط: دليل غير كافٍ


def test_audit_trail_points_into_the_original_text(corrector):
    original = "المريض لديه fractvre وبطانه والثهاب — B12"
    corrected, corrections = corrector.correct_text(original)
    assert corrected == "المريض لديه fracture وبطانة والتهاب — B12"
    assert [(c["from"], c["to"], c["evidence"]) for c in corrections] == [
        ("fractvre", "fracture", "v→u"), ("وبطانه", "وبطانة", "ه→ة"), ("والثهاب", "والتهاب", "ث→ت")]
    assert [(c["start"], c["end"]) for c in corrections] == [(12, 20), (21, 27), (28, 35)]
    assert all(original[c["start"]:c["end"]] == c["from"] for c in corrections)
    # التشابه يُحسب على الكلمة كاملة (بأداتها)
    assert [c["similarity"] for c in corrections] == [pytest.approx(0.875, abs=0.001),
                                                     pytest.approx(0.833, abs=0.001),
                                                     pytest.approx(0.857, abs=0.001)]


def test_vocabulary_protects_valid_words_and_their_clitic_forms():
    # «تعرف» نقطة عن «تعرق» و«الشعاع» نقطة عن «السعاع»: القاعدة البصرية ترى الدليل
    # حتى تحت الأدوات — المفردات العامة وحدها هي ما يحمي الكلمات السليمة
    dictionary = MedicalDictionary({"تعرق", "السعاع", "التهاب"})
    vocabulary = MedicalDictionary({"تعرف", "البهاب", "شعاع"})
    corrector = DictionaryCorrector(dictionary, vocabulary)
    assert dictionary.visual_match("تعرف").term == "تعرق"
    assert dictionary.visual_match("والشعاع").term == "والسعاع"
    assert corrector.correct_text("تعرف والشعاع") == ("تعرف والشعاع", [])
    assert corrector.correct_text("والبهاب") == ("والبهاب", [])  # أداة + كلمة سليمة


def test_similarity_is_an_explicit_opt_in(corrector):
    # حرف ساقط: القاعدة البصرية تتركه، ووضع التشابه (0.80) يلتقطه للمُراجع
    assert corrector.correct_text("fractur femr") == ("fractur femr", [])
    reviewer = DictionaryCorrector(corrector.dictionary, corrector.vocabulary, similarity=0.8)
    corrected, corrections = reviewer.correct_text("fractur femr")
    assert corrected == "fracture femur"
    assert [(c["from"], c["to"], c["evidence"]) for c in corrections] == [
        ("fractur", "fracture", "similarity≥0.8"), ("femr", "femur", "similarity≥0.8")]
    assert [c["similarity"] for c in corrections] == [pytest.approx(0.933, abs=0.001),
                                                     pytest.approx(0.889, abs=0.001)]


def test_similarity_mode_still_honours_the_vocabulary():
    reviewer = DictionaryCorrector(MedicalDictionary(TERMS), MedicalDictionary({"femr"}),
                                   similarity=0.8)
    assert reviewer.correct_text("fractur femr") == ("fracture femr", [
        {"from": "fractur", "to": "fracture", "start": 0, "end": 7,
         "similarity": pytest.approx(0.933, abs=0.001), "evidence": "similarity≥0.8"}])


def test_digits_and_mixed_tokens_never_change(corrector):
    text = "500 mg ٥٠٠ ملغ B12 fracture-5 5fractvre fractvre5 fracture_5 fractvre ORIF"
    corrected, corrections = corrector.correct_text(text)
    # لا يُقتطع الجزء الحرفي من أي معرّف رقمي/مركّب؛ الكلمة المستقلة فقط تُصحّح.
    assert corrected == "500 mg ٥٠٠ ملغ B12 fracture-5 5fractvre fractvre5 fracture_5 fracture ORIF"
    assert [(c["from"], c["to"]) for c in corrections] == [("fractvre", "fracture")]
    assert [text[c["start"]:c["end"]] for c in corrections] == ["fractvre"]


def test_word_regex_keeps_vocalised_words_whole_and_splits_punctuation():
    text = "مَرَضٌ السُّكَّري، ٥٠٠ ملغ B12 al-Mabrid don't (كسورٌ)"
    assert WORD_RE.findall(text) == ["مَرَضٌ", "السُّكَّري", "٥٠٠", "ملغ", "B12", "al", "Mabrid",
                                     "don", "t", "كسورٌ"]


def test_vocalised_and_justified_error_is_replaced_as_a_whole_word():
    # القاعدة البصرية على الصيغة المطبَّعة (التطويل والتشكيل لا يحجبان الدليل)
    corrector = DictionaryCorrector(MedicalDictionary({"التِهاب"}), MedicalDictionary(VOCABULARY))
    token = "الــثِّهاب"
    assert corrector.correct_text(token) == ("التِهاب", [
        {"from": token, "to": "التِهاب", "start": 0, "end": len(token),
         "similarity": pytest.approx(0.833, abs=0.001), "evidence": "ث→ت"}])
    # الكلمة غير مشكَّلة فالمصطلح يُعاد بلا تشكيل
    assert corrector.correct_text("الــثهاب")[0] == "التهاب"


def test_case_pattern_is_kept_in_text():
    corrector = DictionaryCorrector(MedicalDictionary({"fracture"}), MedicalDictionary(VOCABULARY))
    corrected, corrections = corrector.correct_text("Fractvre و FRACTVRE")
    assert corrected == "Fracture و FRACTURE"
    assert [(c["from"], c["to"], c["start"], c["end"]) for c in corrections] == [
        ("Fractvre", "Fracture", 0, 8), ("FRACTVRE", "FRACTURE", 11, 19)]


def test_punctuation_around_a_corrected_word_is_kept(corrector):
    assert corrector.correct_text("fractvre-related, (fractvre) 'fractvre'")[0] == (
        "fracture-related, (fracture) 'fracture'")


def test_hyphen_joined_mixed_token_is_protected_whole(corrector):
    # متابعة مراجعة #103: الشريحة الموصولة بالشرطة وتحوي رقماً تُحفظ كلها —
    # لا تقسيم ولا تصحيح الجزء الحرفي (الشرطة المجاورة لرقم = رمز مختلط).
    for text in ("fractvre-5", "5-fractvre", "B12-fractvre", "جرعة 10mg-5 فقط"):
        assert corrector.correct_text(text) == (text, [])


def test_hyphenated_prose_without_digits_still_corrects_part_by_part(corrector):
    # بلا أرقام تبقى الشرطة فاصلاً عادياً بين كلمتين
    corrected, corrections = corrector.correct_text("الملاحظة fractvre-femur مسجلة")
    assert corrected == "الملاحظة fracture-femur مسجلة"
    assert [c["from"] for c in corrections] == ["fractvre"]  # femur مصطلح معروف لا يُمس


def test_known_terms_and_clitics_are_left_as_read(corrector):
    text = "الكسور والتهاب كسوره ألتهاب كسورٌ fracture Pneumonia"
    assert corrector.correct_text(text) == (text, [])


def test_text_without_candidates_is_returned_unchanged(corrector):
    assert corrector.correct_text("") == ("", [])
    assert corrector.correct_text("... 123 ٤٥٦ !!!") == ("... 123 ٤٥٦ !!!", [])


def test_apply_keeps_raw_text_confidence_and_previous_meta(corrector):
    raw = OCRResult(text="fractvre الثهاب 500", engine="tesseract", confidence=0.0,
                    meta={"pages": 2, "source": "scan.pdf"})
    before = dict(raw.meta)
    reviewed = corrector.apply(raw)
    assert reviewed is not raw
    assert reviewed.text == "fractvre الثهاب 500" and reviewed.confidence == 0.0  # الخام كما قُرئ
    assert reviewed.engine == "tesseract" and reviewed.pages == 1
    assert raw.meta == before and raw.text == "fractvre الثهاب 500"  # الأصل لم يُمسّ
    assert reviewed.meta["pages"] == 2 and reviewed.meta["source"] == "scan.pdf"  # meta السابق محفوظ
    assert reviewed.meta["corrected_text"] == "fracture التهاب 500"
    assert reviewed.meta["dict_correction_count"] == 2
    assert reviewed.meta["dict_correction_mode"] == "visual"
    assert reviewed.meta["digits_preserved"] is True
    assert [(c["from"], c["to"], c["evidence"]) for c in reviewed.meta["dict_corrections"]] == [
        ("fractvre", "fracture", "v→u"), ("الثهاب", "التهاب", "ث→ت")]


def test_apply_never_touches_confidence_or_error():
    corrector = DictionaryCorrector(MedicalDictionary({"fracture"}), MedicalDictionary(VOCABULARY))
    raw = OCRResult(text="fractvre", engine="e", confidence=0.7, error="engine hiccup",
                    processing_time=1.5, pages=3)
    reviewed = corrector.apply(raw)
    assert (reviewed.confidence, reviewed.error, reviewed.processing_time, reviewed.pages) == (
        0.7, "engine hiccup", 1.5, 3)
    assert reviewed.meta["dict_correction_count"] == 1


def test_the_dictionary_opt_in_reaches_the_corrector():
    # خيار القاموس strip_article=True يمرّ عبر المصحِّح كما هو: الدليل يبقى «حرفاً واحداً»
    vocabulary = MedicalDictionary(VOCABULARY)
    plain = DictionaryCorrector(MedicalDictionary({"جراثيم"}), vocabulary)
    assert plain.match("الجراتيم") is None and plain.mode == "visual"
    opt_in = DictionaryCorrector(MedicalDictionary({"جراثيم"}, strip_article=True), vocabulary)
    assert opt_in.mode == "visual"
    assert opt_in.match("الجراتيم") == Match("الجراثيم", pytest.approx(0.875, abs=0.001), "ت→ث")
    # المفردات تحمي هنا كذلك: كلمة سليمة في المفردات لا تُمسّ ولو كان جذرها نقطة عن مصطلح
    protected = DictionaryCorrector(MedicalDictionary({"بيوفيلين"}, strip_article=True),
                                     MedicalDictionary(VOCABULARY | {"تيوفيلين"}))
    assert protected.match("التيوفيلين") is None


def test_alphanumeric_and_identifier_tokens_are_not_partially_corrected():
    corrector = DictionaryCorrector(MedicalDictionary({"fracture"}), MedicalDictionary(VOCABULARY))
    text = "5fractvre fractvre5 fracture_5 fracture-5"
    assert corrector.correct_text(text) == ("5fractvre fractvre5 fracture_5 fracture-5", [])
