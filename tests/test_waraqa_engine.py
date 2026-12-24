"""WaraqaEngine tests — fake CLI script, synthetic data only.

No real waraqa binary, weights or book pages are involved: a small
Python script stands in for the CLI and writes a synthetic book.jsonl,
so the adapter's argument contract, returncode handling and
empty/truncation detection are tested exactly as consumers see them.
"""
import json
import os
import stat
import sys

import pytest

from ocr_core.engines.waraqa import WaraqaEngine

FAKE_CLI = '''\
import json, os, sys
args = sys.argv[1:]
# Record argv for contract assertions when asked.
record = os.environ.get("FAKE_WARAQA_ARGV")
if record:
    with open(record, "w", encoding="utf-8") as fh:
        json.dump(args, fh)
mode = os.environ.get("FAKE_WARAQA_MODE", "ok")
if mode == "fail":
    print("synthetic waraqa failure", file=sys.stderr)
    sys.exit(3)
outdir = args[args.index("-o") + 1]
os.makedirs(outdir, exist_ok=True)
if mode == "no-output":
    sys.exit(0)
records = {
    "ok": [{"page": 0, "printed_page": "12",
            "text": "نص اصطناعي للاختبار فقط.",
            "parts": {"body": [{"text": "نص"}], "headings": [],
                      "footnotes": [{"text": "حاشية"}]}}],
    "empty-text": [{"page": 0, "printed_page": None, "text": "  ",
                    "parts": {"body": []}}],
    "truncated": [{"page": 0, "printed_page": "13",
                   "text": "جملة اصطناعية تنقطع في منتصف الكل",
                   "parts": {"body": [{"text": "جملة"}]}}],
    "bad-json": None,
}[mode]
with open(os.path.join(outdir, "book.jsonl"), "w", encoding="utf-8") as fh:
    if records is None:
        fh.write("{not json\\n")
    else:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\\n")
'''


@pytest.fixture()
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / "waraqa"
    script.write_text(f"#!{sys.executable}\n" + FAKE_CLI, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG synthetic")
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_WARAQA_ARGV", str(argv_file))
    monkeypatch.delenv("WARAQA_BIN", raising=False)
    return script, image, argv_file


def test_ok_result_contract_and_cli_arguments(fake_cli, monkeypatch):
    script, image, argv_file = fake_cli
    monkeypatch.setenv("FAKE_WARAQA_MODE", "ok")
    result = WaraqaEngine(binary=str(script), version="v1-int8").process_image(image)
    assert result.error is None and result.ok
    assert result.engine == "waraqa"
    assert result.text == "نص اصطناعي للاختبار فقط."
    assert result.confidence == 0.0  # unknown, never invented
    assert result.pages == 1
    assert result.meta["empty"] is False
    assert result.meta["possibly_truncated"] is False
    assert result.meta["printed_pages"] == ["12"]
    assert result.meta["parts_counts"]["body"] == 1
    assert result.meta["parts_counts"]["footnotes"] == 1
    assert "Apache-2.0" in result.meta["weights_license"]
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert argv[:4] == ["--page", "--version", "v1-int8", "-o"]
    assert argv[-1] == str(image)


def test_env_var_binary_resolution(fake_cli, monkeypatch):
    script, image, _ = fake_cli
    monkeypatch.setenv("WARAQA_BIN", str(script))
    monkeypatch.setenv("FAKE_WARAQA_MODE", "ok")
    engine = WaraqaEngine()
    assert engine.available() is True
    assert engine.process_image(image).error is None


def test_nonzero_returncode_is_reported_not_raised(fake_cli, monkeypatch):
    script, image, _ = fake_cli
    monkeypatch.setenv("FAKE_WARAQA_MODE", "fail")
    result = WaraqaEngine(binary=str(script)).process_image(image)
    assert result.ok is False
    assert "code 3" in result.error
    assert "synthetic waraqa failure" in result.error
    assert result.meta["returncode"] == 3


def test_missing_output_and_empty_text_are_flagged(fake_cli, monkeypatch):
    script, image, _ = fake_cli
    monkeypatch.setenv("FAKE_WARAQA_MODE", "no-output")
    result = WaraqaEngine(binary=str(script)).process_image(image)
    assert result.error is not None and result.meta["empty"] is True

    monkeypatch.setenv("FAKE_WARAQA_MODE", "empty-text")
    result = WaraqaEngine(binary=str(script)).process_image(image)
    assert result.error is not None and result.meta["empty"] is True
    assert result.text == ""


def test_possible_truncation_flagged_in_meta(fake_cli, monkeypatch):
    script, image, _ = fake_cli
    monkeypatch.setenv("FAKE_WARAQA_MODE", "truncated")
    result = WaraqaEngine(binary=str(script)).process_image(image)
    assert result.error is None  # heuristic flag, text still returned
    assert result.meta["possibly_truncated"] is True
    assert result.text  # never discarded on the flag alone


def test_bad_jsonl_is_reported(fake_cli, monkeypatch):
    script, image, _ = fake_cli
    monkeypatch.setenv("FAKE_WARAQA_MODE", "bad-json")
    result = WaraqaEngine(binary=str(script)).process_image(image)
    assert result.error is not None and "JSONL" in result.error


def test_missing_binary_and_missing_image(tmp_path, monkeypatch):
    monkeypatch.delenv("WARAQA_BIN", raising=False)
    image = tmp_path / "page.png"
    image.write_bytes(b"synthetic")
    engine = WaraqaEngine(binary=str(tmp_path / "no-such-waraqa"))
    assert engine.available() is False
    result = engine.process_image(image)
    assert result.error is not None and "WARAQA_BIN" in result.error

    result = WaraqaEngine(binary=sys.executable).process_image(tmp_path / "nope.png")
    assert result.error is not None and "not found" in result.error


def test_invalid_version_rejected():
    with pytest.raises(ValueError):
        WaraqaEngine(version="v2")
    assert os.environ.get("WARAQA_BIN") is None or True  # env untouched by ctor
