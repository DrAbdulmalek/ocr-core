from ocr_core.dictionaries import MedicalDictionary
from ocr_core.postprocess import DictionaryCorrector
from ocr_core.io import DocumentLoader


def test_corrects_one_confusable_letter():
    d = MedicalDictionary({"fracture", "femur"})
    assert d.correct("fractvre") == "fracture"  # v/u
    assert d.correct("fractur") == "fractur"  # حرف ساقط: ليس دليلاً كافياً


def test_abbreviation_untouched():
    d = MedicalDictionary({"orifx"})
    assert d.correct("ORIF") == "ORIF"


def test_short_word_untouched():
    assert MedicalDictionary({"abcd"}).correct("abc") == "abc"


def test_corrector_audit():
    corrected, corr = DictionaryCorrector(MedicalDictionary({"fracture"}),
                                         MedicalDictionary({"here"})).correct_text("a fractvre here")
    assert "fracture" in corrected
    # مسار التدقيق: المصدر والبديلة وإزاحتاهما في النص الأصلي والدليل
    assert [(c["from"], c["to"], c["evidence"]) for c in corr] == [("fractvre", "fracture", "v→u")]
    assert corr[0]["start"] == 2 and corr[0]["end"] == 10 and corr[0]["similarity"] == 0.875


def test_corrector_needs_a_vocabulary():
    import pytest
    with pytest.raises(ValueError, match="vocabulary"):
        DictionaryCorrector(MedicalDictionary({"fracture"}))


def test_loader_image(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"")
    pages = DocumentLoader().load(p)
    assert len(pages) == 1 and pages[0].image_path == p
