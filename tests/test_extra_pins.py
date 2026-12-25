# -*- coding: utf-8 -*-
"""اختبار تثبيت قيود الحزم في extras — يمنع ضياع السقوف بصمت (متابعة مراجعة PR #103).

قيد ``paddleocr>=2.7,<3`` جاء بلا سقف في PR #94 ثم أُصلح هنا؛ هذا الاختبار
يثبّت السقف في extra ‏«paddle» و«all» معاً حتى لا يضيع في تعديل لاحق دون انتباه.
"""
from pathlib import Path

_PYPROJECT = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
    encoding="utf-8")


def _extra_line(name: str) -> str:
    prefix = name + " = ["
    for line in _PYPROJECT.splitlines():
        if line.strip().startswith(prefix):
            return line
    raise AssertionError(f"extra «{name}» غير موجودة في pyproject.toml")


def test_paddleocr_capped_below_3_in_paddle_extra():
    assert "paddleocr>=2.7,<3" in _extra_line("paddle")


def test_paddleocr_capped_below_3_in_all_extra():
    assert "paddleocr>=2.7,<3" in _extra_line("all")
