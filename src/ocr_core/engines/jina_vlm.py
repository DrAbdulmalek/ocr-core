"""محرك jina-ocr-v1 — VLM end-to-end للمستندات الكاملة.

⚠️ ترخيص الأوزان: CC BY-NC 4.0 (غير تجاري).
    الكود في ocr-core MIT؛ الأوزان تُحمّل عند التشغيل من HuggingFace.

الاختلاف عن Tesseract/Paddle:
    - لا يعيد bounding boxes
    - يعيد Markdown كامل (نص + جداول + LaTeX)
    - يحتاج GPU (~7GB VRAM بـ FP16)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ocr_core.model_policy import (
    ModelAccessPolicy,
    ModelArtifactMissingError,
    artifact_missing_message,
)
from ocr_core.remote_code import RemoteCodePolicy, verify_snapshot

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "jinaai/jina-ocr-v1"
DEFAULT_PROMPT = (
    "Transcribe the provided document image into a clean "
    "Markdown format, preserving the natural reading order."
)

# Prompt أكاديمي أكثر دقة (يجبر LaTeX + HTML tables)
STRICT_OCR_PROMPT = (
    "Just return the plain text representation of this document "
    "as if you were reading it naturally. Turn equations and math "
    "symbols into a LaTeX representation. Convert tables into HTML "
    "format. Remove the headers and footers, but keep references "
    "and footnotes. Read any natural handwriting."
)


@dataclass
class VLMResult:
    """نتيجة استخراج VLM."""
    markdown: str
    model_id: str
    duration_ms: float = 0.0
    prompt_used: str = ""

    def to_dict(self) -> dict:
        return {
            "markdown": self.markdown,
            "model_id": self.model_id,
            "duration_ms": round(self.duration_ms, 2),
            "prompt_used": self.prompt_used,
        }


class JinaVLMEngine:
    """محرك jina-ocr-v1 — مستقل، lazy-loading."""

    name = "jina-vlm"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        prompt: str = DEFAULT_PROMPT,
        max_new_tokens: int = 4096,
        cache_dir: Optional[Path] = None,
        policy: Optional[str] = None,
        remote_authorized: Optional[bool] = None,
        trust_remote_code: Optional[bool] = None,
        remote_code_revision: Optional[str] = None,
        expected_code_sha256: Optional[dict] = None,
    ):
        self.model_id = model_id
        self.device = device
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.cache_dir = cache_dir
        self.policy = ModelAccessPolicy.resolve(policy, remote_authorized)
        # Remote-code gate (#107): stored raw, resolved at load time so
        # environment opt-ins are read when execution is actually asked
        # for. Defaults refuse: no opt-in, no pin, no hashes -> no load.
        self._trust_remote_code = trust_remote_code
        self._remote_code_revision = remote_code_revision
        self._expected_code_sha256 = expected_code_sha256

        self._model = None
        self._processor = None
        self._device = None

    def _ensure_loaded(self):
        """تحميل كسول — لا يُحمّل حتى أول استخراج."""
        if self._model is not None:
            return

        # Gate 0 (#107): explicit opt-in + pinned revision + recorded
        # hashes, checked before importing transformers or touching the
        # cache, so a refusal downloads and executes nothing.
        remote_code = RemoteCodePolicy.resolve(
            self._trust_remote_code,
            self._remote_code_revision,
            self._expected_code_sha256,
        )
        remote_code.require_authorized(self.model_id)

        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError:
            raise ImportError(
                "jina-ocr-v1 يتطلب تبعيات ثقيلة. ثبّت:\n"
                "    pip install 'marathon-ocr-core[jina]'"
            )

        # تحديد الجهاز
        if self.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device

        logger.info("تحميل %s على %s...", self.model_id, self._device)

        local_only = not self.policy.allows_remote()

        # Phase 1 -- resolve/download ONLY (executes no model code).
        # LOCAL_ONLY keeps this offline: the pinned snapshot must already
        # be in the cache. EXPLICIT_REMOTE downloads exactly the pinned
        # revision, never a moving branch.
        try:
            snapshot_dir = snapshot_download(
                repo_id=self.model_id,
                revision=remote_code.revision,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
                local_files_only=local_only,
            )
        except OSError as load_error:
            if local_only:
                raise ModelArtifactMissingError(
                    artifact_missing_message(
                        self.model_id,
                        self.cache_dir or Path.home() / ".cache" / "huggingface" / "hub",
                    )
                ) from load_error
            raise

        # Phase 2 -- verify every executable file in the snapshot
        # against the recorded hashes. A poisoned/updated cache fails
        # here, before any of its code is imported.
        verify_snapshot(snapshot_dir, remote_code.expected_sha256)

        # Phase 3 -- execute, from the verified local snapshot only.
        # local_files_only=True unconditionally: the execution phase
        # never reaches the network, even in EXPLICIT_REMOTE mode.
        common_kwargs = {
            "trust_remote_code": True,
            "local_files_only": True,
        }
        self._processor = AutoProcessor.from_pretrained(
            snapshot_dir,
            **common_kwargs,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            **common_kwargs,
        ).to(self._device)

        self._model.eval()
        logger.info("✅ %s جاهز", self.model_id)

    def extract(
        self,
        image_path: str,
        prompt: Optional[str] = None,
    ) -> VLMResult:
        """استخراج Markdown من صورة مستند."""
        import time

        # تحقق مبكر من وجود الملف — قبل تحميل النموذج (7GB).
        # (إصلاح تدقيق: كان المستخدم ينتظر التحميل الكامل ثم يفشل
        #  بـ FileNotFoundError من PIL — راجع ملاحظة الاختبارات.)
        if not Path(image_path).exists():
            raise FileNotFoundError(f"الصورة غير موجودة: {image_path}")

        self._ensure_loaded()

        import torch
        from PIL import Image

        start = time.perf_counter()

        img = Image.open(image_path).convert("RGB")
        used_prompt = prompt or self.prompt

        # تجهيز المدخلات
        inputs = self._processor.prepare_ocr_inputs(
            img,
            prompt=used_prompt,
            device=self._device,
        )

        # التوليد
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        # فك التشفير
        markdown = self._processor.decode_ocr(
            output, inputs["input_ids"]
        )
        duration = (time.perf_counter() - start) * 1000

        return VLMResult(
            markdown=markdown.strip(),
            model_id=self.model_id,
            duration_ms=duration,
            prompt_used=used_prompt,
        )

    def extract_with_confidence(self, image_path: str) -> dict:
        """jina-ocr-v1 لا يعيد confidences؛ نعيد 0.0 للدلالة على أنها غير معروفة."""
        result = self.extract(image_path)
        return {
            "text": result.markdown,
            "confidence": 0.0,        # غير معروفة؛ لا تتوفر درجة حقيقية
            "engine": self.name,
            "note": "VLM engine — no per-word confidence available",
        }


def is_available() -> bool:
    """هل يمكن استخدام jina-ocr-v1 في هذه البيئة؟"""
    try:
        import torch  # noqa
        import transformers  # noqa
        return True
    except ImportError:
        return False
