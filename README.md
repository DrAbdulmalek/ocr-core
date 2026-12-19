# ocr-core

مستودع OCR المشترك — محرك قواعد "ميثاق الأدلة البصرية" (18 قاعدة) + تصحيحات طبية عربية + محركات OCR + معالجة مسبقة/لاحقة + معايير قياس.

**النواة الرسمية لمنظومة OCR الطبية العربية:** المستودعات الأخرى في المنظومة تستهلك عقد `OCRResult` (schema 1.0) ووحدات النواة ولا تنسخ محركاتها — [خريطة المنظومة](#منظومة-المستودعات-العامة) أدناه.

## الحالة
- [x] هيكل المستودع (stage 2)
- [x] نقل محرك القواعد (stage 3)
- [x] التصحيحات العربية (stage 4)
- [x] محرك Tesseract (stage 5)
- [x] **النواة الموحّدة v1.1.0 (PR #94): `ocr_core.dictionaries` (قاموس طبي + قاعدة الدليل البصري) + `ocr_core.io` + `ocr_core.postprocess.dict_correction`** — 139 اختباراً وقياس سلامة على 191 ألف كلمة حقيقية (CHANGELOG)
- [x] محرك PaddleOCR منقول من omni-medical-suite — extra: `pip install .[paddle]`
- [x] محرك EasyOCR منقول من omni-medical-suite — extra: `pip install .[easyocr]`
- [x] EnsembleEngine + EngineRouter + telemetry (PR #6)
- [x] Preprocess (scanner_fixer) (PR #6) — extra: `pip install .[preprocess]`
- [x] Postprocess طبي: normalization / field_extractor / deduplication (PR #6)
- [x] Benchmarks: suite كاملة + ci_suite (بوابات CER/WER، A/B) (PR #6)
- [x] التكامل مع marathon_ted_pipeline (PR #14 مدموج — shim + pin)
- [ ] التكامل الكامل مع omni-medical-suite (استهلاك ocr-core بدل المكررات)
- [x] خط الأنابيب الموحد ست المراحل + إعادة التعرف الانتقائي (clean-room — docs/research/abbyy_features.md)
- [ ] Medical Region Editor UI (PR in progress) — optional PySide6 extra: `pip install -e ".[ui]"`
- [x] نظام الأوامر الموحد (Command Pattern — 34 أمرًا في 8 فئات + CLI) — docs/commands.md
- [x] كشف كلمات الخط اليدوي: word_detector (ONNX/projection/heuristic) + line_grouper (RTL) — extra: `pip install .[word-detect]` — docs/word_detection.md
- [x] محرك jina-ocr-v1 (VLM للمستندات الكاملة) — extra: `pip install .[jina]` — ⚠️ الأوزان CC BY-NC 4.0 — docs/jina_ocr_v1.md
- [ ] PaddleOCR-VL-1.8 (تحليل مستندات 0.9B — تقييم قبل التبني): 97.44 على OmniDocBench v1.6، 4.34 صفحة/ث على A100 — docs/paddleocr_vl_1_8.md


## الوحدات

| المسار | الوظيفة |
|---|---|
| `ocr_core.rules` | محرك قواعد الميثاق — الافتراضي المدمج: `ocr_core/config/marathon_ocr_rules.yaml` (ميثاق v2) مع pre-pass شقيق `text_normalization_rules.yaml` (18 قاعدة) |
| `ocr_core.engines` | base (OCREngine/OCRResult) + tesseract + paddle + easyocr + ensemble + router |
| `ocr_core.preprocess` | crop/deskew/rotate/enhance/normalize/dedup/text_dedup/pipeline |
| `ocr_core.postprocess` | corrections_ar (311 زوجًا) + normalization + field_extractor + deduplication + medical_terms.json |
| `ocr_core.benchmarks` | suite القياس الكاملة + ci_suite (threshold_checker + ab_testing) |
| `ocr_core.pipeline` | خط الأنابيب الموحد: Preprocess → Layout → Recognition → Page Synthesis → Document Synthesis → Export — أوضاع التخطيط simple/complex/tables/auto |
| `ocr_core.regional` | إعادة التعرف الانتقائي على منطقة محددة (bbox بصيغتي xywh وxyxy) |
| `ocr_core.postprocess.arabic_rtl` | نقطة ربط RTL/العربية لخط الأنابيب (تفويض حرفي لـ rtl_utils) |
| `ocr_core.rtl_utils` | معالجة العربية RTL (خرائط مبنية وقت الاستيراد) |
| `ocr_core.telemetry` | سجل قرارات مهيكل (بديل decision_log) |
| `ocr_core.commands` | نظام الأوامر الموحد: Command/Registry/Executor/Pipeline/ExecutionContext — 34 أمرًا (io, preprocess, ocr, postprocess, export, benchmark, detect, vlm) + محوّل CLI (`ocr-core list/describe/run/pipeline`) |
| `ocr_core.preprocess.word_detector` | كشف كلمات الخط اليدوي: OnnxWordDetector (xournalpp-htr) / ProjectionDetector / HeuristicDetector + مصنع `create_detector` |
| `ocr_core.preprocess.line_grouper` | تجميع الكلمات في سطور بترتيب القراءة (RTL/LTR) |
| `ocr_core.engines.jina_vlm` | محرك jina-ocr-v1 (VLM end-to-end → Markdown/LaTeX/HTML — بلا bounding boxes). تحميل كسول؛ الأوزان CC BY-NC 4.0 |
| `ocr_core.dictionaries` | قاموس المصطلحات الطبية `MedicalDictionary`: تحميل قوائم/CSV/TSV (بلا بيانات مُشحنة — `OMNI_DICT_PATH`) + `visual_match` (دليل: حرف واحد متشابه) + `lookup` (أقرب مصطلح للمراجعة) |
| `ocr_core.postprocess.dict_correction` | `DictionaryCorrector`: تصحيح معجمي مع مسار تدقيق — النص الخام كما قُرئ والاقتراحات في `meta`؛ مفردات عامة إلزامية |
| `ocr_core.io` | `DocumentLoader`: صور + PDF → صفحات PNG بترتيب القراءة (extra: `[pdf]`) |

**سياسة الثقة:** الثقة `0.0` = مجهولة — لا تُختلق أبدًا (`engines/base.py`). المحركات تبلّغ الأخطاء عبر `OCRResult.error` ولا ترفع استثناءات.

**سياسة التصحيح المعجمي:** التشابه النصي ليس دليلاً على خطأ OCR. على 191,135 كلمة حقيقية (المرجع الدوائي السوري + جمل المعجم) أعاد «أقرب مصطلح» بلا حارس كتابة 44.55 كلمة لكل ألف عند 0.85 («الدم → القدم» ×707). الوضع الافتراضي (حرف واحد متشابه + مفردات عامة) اقترح 26 (0.14 لكل ألف): 6 صحيحة و20 ظالمة؛ ونزع أداة التعريف أيضاً (`strip_article=True`) 143 (0.75 لكل ألف): 53 صحيحة و90 ظالمة — لهذا `apply` لا يمسّ `OCRResult.text` والمراجع يقرر.

## التثبيت
```bash
pip install -e ".[dev,preprocess,benchmarks,golden,pdf]"   # لتشغيل مجموعة الاختبارات كاملة (كما في CI)
# optional engines / modules
pip install -e ".[tesseract]"   # pytesseract
pip install -e ".[paddle]"      # PaddleOCR
pip install -e ".[easyocr]"     # EasyOCR
pip install -e ".[preprocess]"  # opencv-headless + imagehash + rapidfuzz
pip install -e ".[benchmarks]"  # rapidfuzz + click + rich
pip install -e ".[dictionaries]"  # rapidfuzz (يُسرّع lookup؛ وبدونها difflib)
pip install -e ".[pdf]"         # pymupdf — لتحميل PDF في ocr_core.io
pip install -e ".[all]"         # الكل
```

## الاستخدام
```python
from ocr_core.rules.engine import OCRProcessor
p = OCRProcessor()  # الافتراضي: ocr_core/config/marathon_ocr_rules.yaml (ميثاق v2)
# التجاوز: OCRProcessor(rules_file=...) أو المتغير البيئي MARATHON_OCR_RULES

from ocr_core.engines.paddle import PaddleEngine
r = PaddleEngine().process_image("scan.png")  # r.error عند غياب paddleocr

from ocr_core.engines.tesseract import TesseractEngine
from ocr_core.engines.ensemble import EnsembleEngine
ens = EnsembleEngine({"tesseract": TesseractEngine(), "paddle": PaddleEngine()})
best = ens.process_image("scan.png")  # أفضل نتيجة: ثقة×طول×صلاحية

from ocr_core.preprocess import fix_scan
fixed = fix_scan("scan.png")  # crop → deskew → rotate → denoise → enhance

from ocr_core.postprocess.field_extractor import ArabicMedicalFieldExtractor
fields = ArabicMedicalFieldExtractor().extract_fields(fixed_text)
```

### تحميل المستندات والتصحيح المعجمي (النواة الموحّدة)
```python
from ocr_core.io import DocumentLoader
pages = DocumentLoader(dpi=300).load("scan.pdf")   # [LoadedPage(index, image_path, …)] بترتيب القراءة
# غياب PyMuPDF → OptionalDependencyError تذكر: pip install "marathon-ocr-core[pdf]"

from ocr_core.dictionaries import MedicalDictionary
from ocr_core.postprocess import DictionaryCorrector

# لا تُشحن بيانات مع الحزمة: المعجم من مستودعه (arabic-medical-glossary مثلاً) والترخيص يبقى هناك
terms = MedicalDictionary.from_path("/path/to/glossary.csv")        # أو المتغير البيئي OMNI_DICT_PATH
vocab = MedicalDictionary.from_path("/path/to/frequency_list.txt")   # مفردات عامة إلزامية: تحمي الكلمات السليمة
corrector = DictionaryCorrector(terms, vocab)                       # الدليل الافتراضي: حرف واحد متشابه

reviewed = corrector.apply(result)          # result: OCRResult — النص الخام محفوظ حرفياً
reviewed.meta["corrected_text"]             # النص بعد الاقتراحات
reviewed.meta["dict_corrections"]           # [{"from","to","start","end","similarity","evidence"}, …]
reviewed.meta["dict_correction_mode"]       # "visual"

# وضع التشابه (opt-in صريح) للمراجعة فقط: استرجاع أعلى وضرر أكبر (13.71 لكل ألف كلمة مع المفردات)
reviewer = DictionaryCorrector(terms, vocab, similarity=0.85)

# (opt-in) البحث عن الخطأ تحت أداة التعريف أيضاً: 0.75 لكل ألف كلمة — 53 صحيحة و90 ظالمة
# مقابل 0.14 — 6 و20 في الوضع الافتراضي؛ يستحق مع مفردات تغطي المجال
under_article = DictionaryCorrector(
    MedicalDictionary.from_path("/path/to/glossary.csv", strip_article=True), vocab)
```
القاموس يخزّن شكل المصطلح كما ورد: الخطأ يُصحَّح في الكلمة أو في جذرها بعد نزع حرف عطف/جر أو ضمير متصل («وبطانه» → «وبطانة»)؛ أداة التعريف لا تُنزع إلا بخيار `strip_article=True`. تُتخطّى بتحذير ملفات تفريغ صفحات OCR والرؤوس بلا عمود مصطلح ومؤشرات Git LFS، ويُرفض معجم فارغ. قبل توزيع أي قائمة تكرر مع منتجك تحقق من ترخيصها.

## منظومة المستودعات (العامة)

النواة تستهلك البيانات من مستودعاتها ولا تستنسخها، والتطبيقات تستهلك النواة. «الحالة» موثّقة فقط مما هو مذكور في وصف المستودع أو في README النواة أو سجلها؛ ما ليس كذلك فلا رابط كود مباشر حتى الآن.

| المستودع | الدور (من وصفه) | الحالة مع ocr-core |
|---|---|---|
| [ocr-core](https://github.com/DrAbdulmalek/ocr-core) | محرك القواعد + التصحيحات العربية + المحركات + المعالجة + القياس + القاموس | النواة |
| [marathon-suite](https://github.com/DrAbdulmalek/marathon-suite) | منسّق رفيع — يثبّت ocr-core وtranslation-core ويملك عقد الجسر | مستهلك مباشر (pin) |
| [translation-core](https://github.com/DrAbdulmalek/translation-core) | محرك الترجمة المشترك | نواة شقيقة عبر marathon-suite |
| [arabic-medical-glossary](https://github.com/DrAbdulmalek/arabic-medical-glossary) | معاجم طبية عربي-إنجليزي من النشرات الدوائية والمراجع | مصدر بيانات `ocr_core.dictionaries` |
| [omni-medical-dictionaries](https://github.com/DrAbdulmalek/omni-medical-dictionaries) | مجموعات معاجم عربي-إنجليزي + Scanner Fixer v2.1 | مصدر بيانات (ملفات تفريغ الصفحات فيها يُتخطّاها المُحمِّل) |
| [medical-ocr-ground-truth](https://github.com/DrAbdulmalek/medical-ocr-ground-truth) | بيانات مرجعية متحققة + توليد قواميس تلقائي | بيانات وتقييم |
| [medical-ocr-benchmarks](https://github.com/DrAbdulmalek/medical-ocr-benchmarks) | بوابة جودة CER/WER | تقييم |
| [medical-ocr-trainer](https://github.com/DrAbdulmalek/medical-ocr-trainer) · [medical-ocr-trainer-hf](https://github.com/DrAbdulmalek/medical-ocr-trainer-hf) · [medical-ocr-training-hub](https://github.com/DrAbdulmalek/medical-ocr-training-hub) | جمع بيانات HITL ونشرها وحلقة تحسين مستمرة | بيانات |
| [scanner-fixer](https://github.com/DrAbdulmalek/scanner-fixer) | تطبيع الصور قبل OCR | وظيفته داخل `ocr_core.preprocess` (PR #6) |
| [marathon_ted_pipeline](https://github.com/DrAbdulmalek/marathon_ted_pipeline) | منصة استخراج وترجمة ونشر (TED/PDF/EPUB) | مدمج (PR #14: shim + pin) |
| [medical-rag-ar](https://github.com/DrAbdulmalek/medical-rag-ar) | RAG طبي عربي | مبني على ocr-core + المعجم |
| [arabic-medical-handwriting](https://github.com/DrAbdulmalek/arabic-medical-handwriting) · [arabic-handwriting-ocr-toolkit](https://github.com/DrAbdulmalek/arabic-handwriting-ocr-toolkit) | OCR الخط اليدوي الطبي | مستهلكان لعقد OCRResult |
| [omni-medical-suite](https://github.com/DrAbdulmalek/omni-medical-suite) | المنصة الموحدة (Next.js + FastAPI + Gradio) | استبدال المكرّرات باستهلاك ocr-core — غير مكتمل |
| [glossary-api](https://github.com/DrAbdulmalek/glossary-api) | REST API لإدارة المعجم الطبي | واجهة بيانات |
| [medical-ocr-demo](https://github.com/DrAbdulmalek/medical-ocr-demo) · [medical-handwriting-ocr](https://github.com/DrAbdulmalek/medical-handwriting-ocr) | عروض توضيحية (HF Space) | — |
| [OmniFile_Processor](https://github.com/DrAbdulmalek/OmniFile_Processor) | مجموعة OCR وتجهيز مستندات للعربية | — |
| [arabic-medical-ocr-baseline](https://github.com/DrAbdulmalek/arabic-medical-ocr-baseline) | بطاقة نموذج لمعمارية ensemble | مرجع معماري |
| [ortho-align](https://github.com/DrAbdulmalek/ortho-align) · [orthopaedic-knowledge-system](https://github.com/DrAbdulmalek/orthopaedic-knowledge-system) · [orthopaedic-translation-system](https://github.com/DrAbdulmalek/orthopaedic-translation-system) | محاذاة جمل EN-AR ومعرفة وترجمة عظمية | — |
| [telegram-tools](https://github.com/DrAbdulmalek/telegram-tools) | أدوات تيليجرام لمعاجم ثنائية اللغة | بيانات |
| [finereader-ocr-apk-analysis](https://github.com/DrAbdulmalek/finereader-ocr-apk-analysis) | تحليل هندسي عكسي ساكن لمحرك FineReader (توثيق) | بحث (clean-room) |
| [radiology-ai-platform](https://github.com/DrAbdulmalek/radiology-ai-platform) | تقارير إشعاعية عربية من DICOM (تخطيط) | مجال مجاور |

## المصدر والترخيص
معظم الوحدات منقولة من [omni-medical-suite](https://github.com/DrAbdulmalek/omni-medical-suite) (MIT) مع انحرافات موثقة داخل docstrings كل وحدة — التفاصيل في PR #6.

## 📚 موارد تعليمية وبدائل مفتوحة المصدر لدراسة خوارزميات OCR

إذا كان هدفك هو فهم كيفية عمل خوارزميات OCR العربية والإنجليزية لأغراض تعليمية أو بحثية، فإن المجتمع مفتوح المصدر يوفر أدوات ممتازة يمكنك دراستها، تفكيكها، وتعديل كودها المصدري بشكل قانوني تماماً:

### 1. Tesseract OCR
- المحرك الأكثر شهرة ومفتوح المصدر (ترخيص Apache 2.0).
- يمكنك دراسة الكود المصدري لكيفية معالجة الصور، وتقسيم الصفحات، وخوارزميات التعرف (LSTM).
- يدعم اللغة العربية بشكل جيد، ويمكنك فحص ملفات تدريب اللغة العربية (`.traineddata`) وفهم هيكلتها.

### 2. PaddleOCR
- مشروع مفتوح المصدر قوي جداً من Baidu (ترخيص Apache 2.0).
- يوفر بنية معمارية حديثة تعتمد على الشبكات العصبية (مثل DBNet للكشف عن النصوص، و CRNN/SVTR للتعرف عليها).
- الكود مفتوح بالكامل، ويحتوي على نماذج مدربة مسبقاً للغة العربية يمكنك دراستها وتحليل أدائها.

### 3. الأوراق البحثية (Academic Papers)
- بدلاً من محاولة استخراج خوارزميات مغلقة، يمكنك البحث في منصات مثل arXiv عن أوراق بحثية حول "Arabic OCR Deep Learning" أو "Scene Text Recognition". هذه الأوراق تشرح الخوارزميات الرياضية والمعمارية بدقة وتفصيل علمي.
