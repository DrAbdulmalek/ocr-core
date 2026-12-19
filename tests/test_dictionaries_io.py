from ocr_core.dictionaries import MedicalDictionary
from ocr_core.postprocess import DictionaryCorrector
from ocr_core.io import DocumentLoader

def test_corrects_near_miss():
    d = MedicalDictionary({"fracture", "femur"})
    assert d.correct("fractur") == "fracture"
def test_abbreviation_untouched():
    d = MedicalDictionary({"orifx"})
    assert d.correct("ORIF") == "ORIF"
def test_short_word_untouched():
    assert MedicalDictionary({"abcd"}).correct("abc") == "abc"
def test_corrector_audit():
    text, corr = DictionaryCorrector(MedicalDictionary({"fracture"})).correct_text("a fractur here")
    assert "fracture" in text and corr == [{"from": "fractur", "to": "fracture"}]
def test_loader_image(tmp_path):
    p = tmp_path / "x.png"; p.write_bytes(b"")
    pages = DocumentLoader().load(p)
    assert len(pages) == 1 and pages[0].image_path == p
