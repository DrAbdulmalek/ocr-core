# jina-ocr-v1 — محرك VLM للمستندات

## ⚠️ تنبيه ترخيصي

- **الكود في ocr-core**: MIT (آمن تجاريًا)
- **الأوزان على HuggingFace**: **CC BY-NC 4.0** (غير تجاري)

لاستخدام تجاري: تحتاج ترخيصًا من Jina/Elastic.

## التثبيت

```bash
pip install "marathon-ocr-core[jina]"
```

يحمّل: `torch` + `transformers` + `torchvision` + `accelerate` + النموذج (~7GB).

## المواصفات

| الميزة | القيمة |
|--------|--------|
| المعمارية | MoE (DeepSeek-OCR backbone) |
| المعاملات الكلية | 3.4B |
| النشطة | 574M/token |
| VRAM | ~7.4 GB (FP16) |
| OmniDocBench v1.6 | 91.14 |
| olmOCR-Bench | 83.4 |
| Throughput | 2.57 ص/ث (A100 c=32) |
| اللغات | 100+ |

## المُخرج

- **Markdown** للنص العادي
- **HTML** للجداول
- **LaTeX** للمعادلات
- **لا bounding boxes** — استخدم محركًا آخر للكلمات الفردية

## الاستخدام

### Python مباشر

```python
from ocr_core.engines.jina_vlm import JinaVLMEngine, STRICT_OCR_PROMPT

engine = JinaVLMEngine()
result = engine.extract("document.png", prompt=STRICT_OCR_PROMPT)
print(result.markdown)
```

### عبر نظام الأوامر

```python
from ocr_core.commands.core import Executor, ExecutionContext
from ocr_core.commands.builtins import vlm_ocr  # noqa

ctx = ExecutionContext()
Executor().execute("vlm.extract", {
    "image_path": "doc.png",
    "strict": True,
}, ctx)
print(ctx.get("vlm_markdown"))
```

### PDF كامل → Markdown

```python
Executor().execute("vlm.pdf_to_markdown", {
    "pdf_path": "book.pdf",
    "output_path": "book.md",
    "dpi": 200,
}, ctx)
```

### CLI

```bash
ocr-core run vlm.extract --params '{"image_path": "doc.png"}'
ocr-core pipeline pipelines/pdf_to_md.json
```

## قيود الاستخدام

### ❌ لا يصلح لـ

- **قصاصات الخط اليدوي**: لا يعطي bbox
- **الاستخدام التجاري**: CC BY-NC 4.0
- **CPU فقط**: بطيء جدًا (< 1 صفحة/دقيقة)
- **تدريب TrOCR**: يحتاج بيانات مجزأة

### ✅ مثالي لـ

- **PDF أكاديمي** → Markdown منسّق
- **تقارير طبية** بجداول
- **مستندات بمعدلات**
- **استخراج نص كامل** بسرعة (2.57 ص/ث على GPU)

## الاختبارات

```bash
# اختبارات الوحدة (سريعة، بلا GPU)
pytest tests/engines/test_jina_vlm.py -v

# اختبارات الأوامر
pytest tests/commands/test_vlm_commands.py -v

# اختبارات التكامل
pytest tests/integration/test_vlm_integration.py -v

# اختبار حقيقي (GPU + نموذج)
RUN_VLM_TESTS=1 pytest tests/engines/test_jina_vlm.py::TestRealInference -v

# سكربت حيوي
python scripts/test_vlm_quick.py --arabic --strict
```

## الموارد

- [Model card](https://huggingface.co/jinaai/jina-ocr-v1)
- [Paper](https://arxiv.org/abs/2609.03181)
- [Jina Blog](https://jina.ai/news/jina-ocr-v1-faster-document-parsing-on-low-budget-gpus/)
- [Elastic Blog](https://www.elastic.co/search-labs/blog/ocr-model-jina-ocr-v1-document-parsing)

## 🔒 تدقيق `trust_remote_code` (#107)

النموذج يشحن كود Python خاصًا به (`auto_map`: ملفات modeling/processing
مثل `modeling_deepseekocr.py` و`processing_deepseek_ocr.py`) ولا يعمل
بدونه؛ لا توجد حزمة منفصلة. `LOCAL_ONLY` يمنع **التنزيل** فقط، ولا
يجعل كودًا موجودًا في كاش HuggingFace آمنًا: كاش مسموم أو محدّث بصمت
كان سيُنفَّذ بصلاحيات المستخدم.

لذلك التحميل الآن مغلق افتراضيًا (fail-closed) ويتطلب ثلاثة قرارات
صريحة مستقلة قبل تنفيذ أي كود من مستودع النموذج:

1. **Opt-in صريح**: `trust_remote_code=True` أو
   `OCR_CORE_TRUST_REMOTE_CODE=1`.
2. **تثبيت revision**: commit كامل 40-hex
   (`OCR_CORE_REMOTE_CODE_REVISION`) — أسماء الفروع مثل `main` مرفوضة
   لأنها تتحرك.
3. **تحقق SHA-256**: بصمات كل ملف تنفيذي في الـsnapshot
   (`OCR_CORE_REMOTE_CODE_SHA256_JSON`، خريطة JSON من مسار نسبي إلى
   بصمة) تُفحص **قبل** أي `from_pretrained`. ملف تنفيذي غير مسجل،
   أو مفقود، أو بصمته مختلفة = رفض.

التنزيل منفصل عن التنفيذ: أولًا `snapshot_download` للـrevision
المثبّت (محلي فقط في `LOCAL_ONLY`)، ثم التحقق من البصمات، ثم التحميل
من المسار المحلي المتحقق منه مع `local_files_only=True` دائمًا —
مرحلة التنفيذ لا تصل إلى الشبكة حتى في `EXPLICIT_REMOTE`.

### إجراء التسجيل لمرة واحدة (بعد مراجعة الكود)

```bash
# 1) تنزيل صريح للـrevision المراجَع (لا ينفّذ كود النموذج)
huggingface-cli download jinaai/jina-ocr-v1 --revision <40-hex-commit>
# 2) اقرأ ملفات .py في الـsnapshot بنفسك
# 3) سجّل بصماتها
python - <<'PY'
import json
from ocr_core.remote_code import compute_code_hashes
print(json.dumps(compute_code_hashes("<snapshot-dir>"), indent=2))
PY
```

ثم مرّر الناتج عبر `expected_code_sha256=` أو متغير البيئة أعلاه.
يمكن إضافة بصمات الأوزان/`config.json` إلى الخريطة نفسها لتثبيتها
أيضًا (التحقق من أوزان ~7GB عند كل تحميل مكلف — قرار المالك).

### مخاطر متبقية

- التحقق والاستيراد غير ذرّيين (TOCTOU إن كتبت عملية أخرى في الكاش).
- `transformers` ينسخ الكود المخصص إلى كاش modules الخاص به.
- البصمة تثبت أن الكود هو **الكود المراجَع**، لا أنه حميد.
- ملفات config الموجِّهة للتحميل (`config.json` الحامل لـ`auto_map`،
  و`processor_config.json`، و`tokenizer_config.json`، و`generation_config.json`،
  و`model.safetensors.index.json`، و`chat_template.jinja` وغيرها) يجب أن
  تكون مسجلة البصمة إن وُجدت في الـsnapshot، وإلا رُفض التحميل.
  الأوزان (safetensors) لا تُفحص إلا إن أضافها المالك.
- الملفات التنفيذية تشمل `.pyc`/`.pyw`/`.pyd`، والفحص يتبع المجلدات
  المرتبطة رمزيًا حتى لا يختبئ كود خلف symlink.
- **البصمات مثبّتة في المستودع** (`PINNED_REVISION` و`PINNED_CODE_SHA256`
  في `jina_vlm.py`): revision ‏`904f815deed0fbeab02d82d4648b70106272ffe3`
  سُجّل في 2026-12-27 بعد قراءة الكود. يبقى الـopt-in الصريح شرطًا،
  والتثبيت يخص النموذج الافتراضي فقط. ملاحظة مراجعة: `deepencoder.py`
  فيه `torch.load(checkpoint)` لكنه لا يُستدعى إلا بتمرير checkpoint
  صراحة، وبناء النموذج يستدعيه بدونه.
