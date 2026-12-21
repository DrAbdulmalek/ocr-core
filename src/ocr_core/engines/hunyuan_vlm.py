"""HunyuanOCR adapter for a local OpenAI-compatible llama.cpp server.

The model is not downloaded or loaded by this package. Start the official
HunyuanOCR GGUF checkpoint with llama-server separately, then point this
adapter at its local /v1 endpoint.

Privacy: loopback endpoints are allowed by default. A non-loopback endpoint
requires the caller to opt in with allow_remote=True.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ocr_core.engines.base import OCREngine, OCRResult

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "HYVL"
DEFAULT_PROMPT = (
    "Extract all readable content from this document image in Markdown. "
    "Preserve reading order, tables, and mathematical expressions. "
    "Do not guess illegible text; mark uncertain spans as [unclear]."
)


class HunyuanVLMEngine(OCREngine):
    """Call HunyuanOCR through a local OpenAI-compatible HTTP endpoint.

    This adapter deliberately uses the Python standard library only. It does
    not download weights, start a server, or silently send images to a remote
    provider. Confidence remains 0.0 because the endpoint does not provide a
    calibrated OCR confidence score.
    """

    name = "hunyuan-vlm"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        prompt: str = DEFAULT_PROMPT,
        timeout: float = 180.0,
        probe_timeout: float = 5.0,
        max_tokens: int = 8192,
        allow_remote: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.prompt = prompt
        self.timeout = float(timeout)
        self.probe_timeout = float(probe_timeout)
        self.max_tokens = int(max_tokens)
        self.allow_remote = allow_remote
        self._validate_endpoint()

    def _validate_endpoint(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an absolute http(s) URL")
        host = parsed.hostname.lower()
        is_loopback = host == "localhost" or host == "::1" or host.startswith("127.")
        if not is_loopback and not self.allow_remote:
            raise ValueError(
                "Non-loopback endpoint blocked; set allow_remote=True only "
                "after reviewing the privacy and data-transfer implications."
            )
        if self.timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if self.probe_timeout <= 0:
            raise ValueError("probe_timeout must be greater than zero")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")

    def _url(self, suffix: str) -> str:
        return f"{self.base_url}/{suffix.lstrip('/')}"

    def _request_json(self, url: str, payload: dict | None = None,
                      timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, headers=headers)
        with urlopen(request, timeout=self.timeout if timeout is None else timeout) as response:
            raw = response.read()
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Server returned a non-object JSON response")
        return parsed

    def available(self) -> bool:
        """Return True only when the configured server responds to /models.

        Uses the short ``probe_timeout`` so routers that poll ``available()``
        never wait the full inference timeout on a dead server.
        """
        try:
            result = self._request_json(self._url("models"), timeout=self.probe_timeout)
            return isinstance(result.get("data"), list)
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            return False

    @staticmethod
    def _extract_content(response: dict) -> str:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Server response has no valid choices")
        message = choices[0].get("message", {})
        if not isinstance(message, dict):
            raise ValueError("Server response has no valid message")
        content = message.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            # OpenAI-compatible servers may return text as content blocks.
            chunks = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
            ]
            return "\n".join(chunks).strip()
        raise ValueError("Server response contains an unsupported message content type")

    def process_image(self, image_path) -> OCRResult:
        started = time.perf_counter()
        path = Path(image_path)
        if not path.is_file():
            return OCRResult(
                text="",
                engine=self.name,
                confidence=0.0,
                error=f"image file not found: {path}",
                processing_time=time.perf_counter() - started,
            )

        try:
            mime_type = mimetypes.guess_type(path.name)[0] or ""
            if not mime_type.startswith("image/"):
                raise ValueError(f"unsupported image type for file: {path.name}")
            image_bytes = path.read_bytes()
            image_data = base64.b64encode(image_bytes).decode("ascii")
            data_url = f"data:{mime_type};base64,{image_data}"
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": self.max_tokens,
            }
            response = self._request_json(self._url("chat/completions"), payload)
            text = self._extract_content(response)
            return OCRResult(
                text=text,
                engine=self.name,
                confidence=0.0,
                processing_time=time.perf_counter() - started,
                meta={
                    "provider": "Tencent HunyuanOCR",
                    "model": self.model,
                    "endpoint": self.base_url,
                    "output_format": "markdown_or_text",
                    "response_id": response.get("id"),
                    "confidence_status": "unknown",
                },
            )
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, TypeError, IndexError, KeyError) as exc:
            return OCRResult(
                text="",
                engine=self.name,
                confidence=0.0,
                error=f"HunyuanOCR request failed: {exc}",
                processing_time=time.perf_counter() - started,
            )

    def process_pdf(self, pdf_path, max_pages=None) -> OCRResult:
        return OCRResult(
            text="",
            engine=self.name,
            confidence=0.0,
            error=(
                "PDF input is not supported by this adapter; render pages to "
                "images with the existing PDF pipeline first."
            ),
        )
