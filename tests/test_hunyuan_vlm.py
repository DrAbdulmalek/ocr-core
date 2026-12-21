from __future__ import annotations

import base64

import pytest

from ocr_core.engines.hunyuan_vlm import HunyuanVLMEngine


def test_endpoint_is_loopback_by_default():
    with pytest.raises(ValueError, match="Non-loopback"):
        HunyuanVLMEngine(base_url="https://example.com/v1")


def test_remote_endpoint_requires_explicit_opt_in():
    engine = HunyuanVLMEngine(
        base_url="https://example.com/v1",
        allow_remote=True,
    )
    assert engine.base_url == "https://example.com/v1"


def test_available_uses_models_endpoint(monkeypatch):
    engine = HunyuanVLMEngine()
    calls = []

    def fake_request(url, payload=None, timeout=None):
        calls.append((url, payload))
        return {"data": [{"id": "HYVL"}]}

    monkeypatch.setattr(engine, "_request_json", fake_request)
    assert engine.available() is True
    assert calls == [("http://127.0.0.1:8080/v1/models", None)]


def test_available_probes_with_short_timeout(monkeypatch):
    """available() must never wait the full inference timeout on a dead
    server — routers poll it per document, so a hung probe blocks routing."""
    engine = HunyuanVLMEngine(timeout=180.0, probe_timeout=5.0)
    seen = {}

    def fake_request(url, payload=None, timeout=None):
        seen["timeout"] = timeout
        return {"data": [{"id": "HYVL"}]}

    monkeypatch.setattr(engine, "_request_json", fake_request)
    assert engine.available() is True
    assert seen["timeout"] == 5.0
    assert seen["timeout"] != engine.timeout


def test_process_image_posts_data_url_and_preserves_unknown_confidence(tmp_path, monkeypatch):
    image = tmp_path / "sample.png"
    image.write_bytes(b"fake-png-bytes")
    engine = HunyuanVLMEngine()
    captured = {}

    def fake_request(url, payload=None):
        captured["url"] = url
        captured["payload"] = payload
        return {
            "id": "response-1",
            "choices": [{"message": {"content": "| Drug | Dose |\n|---|---|"}}],
        }

    monkeypatch.setattr(engine, "_request_json", fake_request)
    result = engine.process_image(image)

    assert result.ok
    assert result.text == "| Drug | Dose |\n|---|---|"
    assert result.confidence == 0.0
    assert result.meta["confidence_status"] == "unknown"
    assert captured["url"].endswith("/chat/completions")
    image_url = captured["payload"]["messages"][0]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")
    encoded = image_url.split(",", 1)[1]
    assert base64.b64decode(encoded) == b"fake-png-bytes"


def test_missing_image_returns_error_without_request(monkeypatch, tmp_path):
    engine = HunyuanVLMEngine()
    monkeypatch.setattr(
        engine,
        "_request_json",
        lambda *args, **kwargs: pytest.fail("request must not be sent"),
    )
    result = engine.process_image(tmp_path / "missing.png")
    assert not result.ok
    assert "not found" in result.error


def test_content_blocks_are_joined_as_text():
    response = {
        "choices": [{
            "message": {
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "image", "image_url": {}},
                    {"type": "output_text", "text": "second"},
                ]
            }
        }]
    }
    assert HunyuanVLMEngine._extract_content(response) == "first\nsecond"


def test_pdf_is_explicitly_unsupported():
    result = HunyuanVLMEngine().process_pdf("document.pdf")
    assert not result.ok
    assert "render pages to images" in result.error
