"""تحميل الوثائق الموحّد — الصور تمر كما هي وصفحات PDF تُصيَّر إلى PNG (المرحلة 1).

ملف PDF الاختباري مكتوب باليد (بلا حزمة خارجية): صفحات 200×100 نقطة، فيكون حجم
الصورة المتوقع قابلاً للحساب من DPI: 72 → 200×100 و144 → 400×200.
"""
import gc
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

from ocr_core.io import DocumentLoader, LoadedPage, OptionalDependencyError


def _write_pdf(path, pages=2, size=(200, 100)):
    """Minimal valid PDF: catalog, one pages node, blank pages, xref table."""
    kids = " ".join(f"{number} 0 R" for number in range(3, 3 + pages))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>"]
    objects += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size[0]} {size[1]}] >>"] * pages
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    path.write_bytes(bytes(out))
    return path


def _pymupdf_available():
    return (importlib.util.find_spec("pymupdf") is not None
            or importlib.util.find_spec("fitz") is not None)


needs_pymupdf = pytest.mark.skipif(
    not _pymupdf_available(), reason="PyMuPDF optional: pip install marathon-ocr-core[pdf]")


# -- الصور ------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["x.png", "X.JPG", "scan.jpeg", "p.tiff", "a.tif",
                                  "b.bmp", "c.gif", "d.webp"])
def test_images_pass_through_untouched(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"")
    pages = DocumentLoader().load(path)
    assert pages == [LoadedPage(0, path, path, None)]
    assert list(tmp_path.iterdir()) == [path]  # لا شيء يُكتب بجانب الصورة


# -- التحقق قبل أي عمل ---------------------------------------------------------------

def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="الملف غير موجود"):
        DocumentLoader().load(tmp_path / "nope.png")


def test_unsupported_suffix_raises(tmp_path):
    path = tmp_path / "report.docx"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="نوع ملف غير مدعوم"):
        DocumentLoader().load(path)


@pytest.mark.parametrize("bad", [0, -5, True, "300", 2.5])
def test_invalid_dpi_raises(bad):
    with pytest.raises(ValueError, match="dpi"):
        DocumentLoader(dpi=bad)


def test_default_dpi_is_300():
    assert DocumentLoader().dpi == 300


@pytest.mark.parametrize("bad", [601, 100000])
def test_dpi_above_cap_rejected(bad):
    with pytest.raises(ValueError, match="الحد الأعلى"):
        DocumentLoader(dpi=bad)


def test_dpi_at_cap_accepted():
    assert DocumentLoader(dpi=600).dpi == 600


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
def test_invalid_max_pages_raises_before_reading_any_file(tmp_path, bad):
    with pytest.raises(ValueError, match="max_pages"):
        DocumentLoader().load(tmp_path / "nope.pdf", max_pages=bad)


# -- PDF ------------------------------------------------------------------------------

def test_pdf_without_pymupdf_fails_with_the_extra_name(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)
    path = _write_pdf(tmp_path / "doc.pdf")
    assert issubclass(OptionalDependencyError, RuntimeError)
    with pytest.raises(OptionalDependencyError, match=r"marathon-ocr-core\[pdf\]"):
        DocumentLoader().load(path)
    assert list(tmp_path.iterdir()) == [path]  # لا مجلد مؤقت يُترك خلف الفشل


@needs_pymupdf
def test_pdf_renders_every_page_in_reading_order(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=3)
    out = tmp_path / "out"
    pages = DocumentLoader(dpi=72).load(pdf, out_dir=out)
    assert [(page.index, page.source, page.dpi) for page in pages] == [(i, pdf, 72) for i in range(3)]
    assert [page.image_path.name for page in pages] == ["doc_p0001.png", "doc_p0002.png", "doc_p0003.png"]
    assert sorted(q.name for q in out.iterdir()) == ["doc_p0001.png", "doc_p0002.png", "doc_p0003.png"]
    with Image.open(pages[0].image_path) as image:
        assert image.size == (200, 100)


@needs_pymupdf
def test_pdf_max_pages_limits_rendering(tmp_path):
    out = tmp_path / "out"
    pages = DocumentLoader(dpi=72).load(_write_pdf(tmp_path / "doc.pdf", pages=3),
                                       out_dir=out, max_pages=2)
    assert [page.index for page in pages] == [0, 1]
    assert sorted(q.name for q in out.iterdir()) == ["doc_p0001.png", "doc_p0002.png"]


@needs_pymupdf
def test_pdf_dpi_scales_the_rendered_image(tmp_path):
    pages = DocumentLoader(dpi=144).load(_write_pdf(tmp_path / "doc.pdf", pages=1),
                                         out_dir=tmp_path / "out")
    assert pages[0].dpi == 144
    with Image.open(pages[0].image_path) as image:
        assert image.size == (400, 200)


@needs_pymupdf
def test_pdf_without_out_dir_never_writes_next_to_the_document(tmp_path):
    pdf = _write_pdf(tmp_path / "scan.pdf", pages=1)
    pages = DocumentLoader(dpi=72).load(pdf)
    out = pages[0].image_path.parent
    assert pages[0].image_path.is_file()
    assert out != tmp_path and out.name.startswith("ocr_core_")
    assert [q.name for q in tmp_path.iterdir()] == ["scan.pdf"]
    del pages
    gc.collect()
    assert not out.exists()


@needs_pymupdf
def test_broken_pdf_fails_visibly(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"not a pdf at all")
    with pytest.raises(RuntimeError):
        DocumentLoader().load(path)


@needs_pymupdf
def test_existing_target_is_never_overwritten(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=2)
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "doc_p0002.png"
    sentinel.write_bytes(b"KEEP-ME")
    with pytest.raises(FileExistsError, match="رفض الكتابة فوق"):
        DocumentLoader(dpi=72).load(pdf, out_dir=out)
    assert sentinel.read_bytes() == b"KEEP-ME"
    assert sorted(p.name for p in out.iterdir()) == ["doc_p0002.png"]
    assert not (out / "doc_p0001.png").exists()


@needs_pymupdf
def test_out_dir_file_is_rejected_without_touching_it(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=1)
    out = tmp_path / "not-a-directory"
    out.write_bytes(b"KEEP-ME")
    with pytest.raises(NotADirectoryError):
        DocumentLoader().load(pdf, out_dir=out)
    assert out.read_bytes() == b"KEEP-ME"


@needs_pymupdf
def test_temporary_output_lives_as_long_as_returned_pages(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=1)
    pages = DocumentLoader(dpi=72).load(pdf)
    generated_dir = pages[0].image_path.parent
    assert pages[0].image_path.is_file()
    assert generated_dir.is_dir()
    del pages
    gc.collect()
    assert not generated_dir.exists()


def test_partial_render_failure_removes_only_files_created_by_this_call(tmp_path, monkeypatch):
    from ocr_core.io import loaders

    pdf = _write_pdf(tmp_path / "doc.pdf", pages=2)
    out = tmp_path / "out"
    out.mkdir()

    class FakePixmap:
        def __init__(self, index):
            self.index = index

        def save(self, destination):
            if self.index == 1:
                raise RuntimeError("synthetic render failure")
            Path(destination).write_bytes(b"synthetic-png")

    class FakePage:
        def __init__(self, index):
            self.index = index

        def get_pixmap(self, dpi):
            return FakePixmap(self.index)

    class FakeDocument:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return FakePage(index)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakePDF:
        @staticmethod
        def open(path):
            return FakeDocument()

    monkeypatch.setattr(loaders, "_import_pymupdf", lambda: FakePDF)
    with pytest.raises(RuntimeError, match="synthetic render failure"):
        DocumentLoader(dpi=72).load(pdf, out_dir=out)
    assert list(out.iterdir()) == []


# -- خيار overwrite صريح (متابعة مراجعة #103) ------------------------------------------

def test_overwrite_default_refuses_existing_targets(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=1)
    out = tmp_path / "out"
    out.mkdir()
    (out / "doc_p0001.png").write_bytes(b"previous-run")
    with pytest.raises(FileExistsError, match="رفض الكتابة فوق"):
        DocumentLoader(dpi=72).load(pdf, out_dir=out)
    assert (out / "doc_p0001.png").read_bytes() == b"previous-run"


def test_overwrite_true_replaces_only_its_own_page_names(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=1)
    out = tmp_path / "out"
    out.mkdir()
    (out / "doc_p0001.png").write_bytes(b"previous-run")
    (out / "unrelated.txt").write_bytes(b"keep-me")
    source_before = pdf.read_bytes()
    pages = DocumentLoader(dpi=72).load(pdf, out_dir=out, overwrite=True)
    assert len(pages) == 1
    assert (out / "doc_p0001.png").read_bytes() != b"previous-run"  # استُبدلت
    assert (out / "unrelated.txt").read_bytes() == b"keep-me"  # غير المولّد لا يُمس
    assert pdf.read_bytes() == source_before  # المصدر غير ملموس


def test_overwrite_true_rolls_back_to_previous_content_on_failure(tmp_path, monkeypatch):
    from ocr_core.io import loaders

    pdf = _write_pdf(tmp_path / "doc.pdf", pages=2)
    out = tmp_path / "out"
    out.mkdir()
    (out / "doc_p0001.png").write_bytes(b"old-page-1")
    (out / "doc_p0002.png").write_bytes(b"old-page-2")

    class FakePixmap:
        def __init__(self, index):
            self.index = index

        def save(self, destination):
            if self.index == 1:
                raise RuntimeError("synthetic render failure")
            Path(destination).write_bytes(b"new-page")

    class FakePage:
        def __init__(self, index):
            self.index = index

        def get_pixmap(self, dpi):
            return FakePixmap(self.index)

    class FakeDocument:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return FakePage(index)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakePDF:
        @staticmethod
        def open(path):
            return FakeDocument()

    monkeypatch.setattr(loaders, "_import_pymupdf", lambda: FakePDF)
    with pytest.raises(RuntimeError, match="synthetic render failure"):
        DocumentLoader(dpi=72).load(pdf, out_dir=out, overwrite=True)
    # الكل-أو-لاشيء: استُعيد المحتوى السابق للصفحتين معاً ولم يبقَ ملف جزئي
    assert (out / "doc_p0001.png").read_bytes() == b"old-page-1"
    assert (out / "doc_p0002.png").read_bytes() == b"old-page-2"
    assert sorted(p.name for p in out.iterdir()) == ["doc_p0001.png", "doc_p0002.png"]


def test_overwrite_must_be_a_bool(tmp_path):
    pdf = _write_pdf(tmp_path / "doc.pdf", pages=1)
    with pytest.raises(ValueError, match="overwrite"):
        DocumentLoader(dpi=72).load(pdf, out_dir=None, overwrite=1)
