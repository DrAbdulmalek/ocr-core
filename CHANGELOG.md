# سجل التغييرات — marathon-ocr-core

> ملاحظة اسم الحزمة: الاسم الحقيقي للتوزيع هو **`marathon-ocr-core`**.
> من يثبّت من git عليه استخدام هذا الاسم (وليس `ocr-core`) وإلا فشل حلّ pip:
>
> ```
> marathon-ocr-core[tesseract] @ git+https://github.com/DrAbdulmalek/ocr-core.git@v0.5.0
> ```

## غير مُصدر (فرع feat/unified-core-2026-12 — PR #94: النواة الموحّدة)

### أُضيف
- **`ocr_core.dictionaries` — قاموس المصطلحات الطبية `MedicalDictionary`**. لا تُشحن أي بيانات مع الحزمة: المعجم يختاره المستدعي بمسار صريح أو `OMNI_DICT_PATH`، فيبقى الترخيص في مستودعه. الحاويات المدعومة: قوائم `.txt/.lst/.dic` (عمود ثانٍ = عدد تكرار مع `min_count`)، وCSV/TSV برأس معروف (`english/arabic/en/ar/term/…` أو `columns=`)، وبلا رأس معروف فالعمود الأول. ما يُتخطّاه بتحذير مكتوب في `load_report`: ملفات تفريغ صفحات OCR (`page/text/source`)، والرؤوس بلا عمود مصطلح (`Type/Section/Subsection/Content` كما في المرجع الدوائي السوري، و`product,section_en,…` كما في ملفات hama pharma)، ومؤشرات Git LFS. الترميزات: UTF-8 وWindows-1256 وUTF-16 مع BOM؛ الملف الثنائي مرفوض. يفشل بصوت عالٍ (`ValueError`) حين لا يُحمَّل أي مصطلح — معجم فارغ «يصحّح لا شيء» ويبدو نجاحاً.
- **قاعدتا المطابقة**: `visual_match` — الدليل الوحيد الذي يقدّمه القاموس: الكلمة تصير مصطلحاً معروفاً واحداً بتغيير حرف واحد متشابه بصرياً (نقطة: `ب/ت/ث`، `ج/ح/خ`… أو شكل: `ة/ه`، `rn/m`) في الكلمة نفسها أو في جذرها بعد نزع حرف عطف/جر أو ضمير متصل؛ أداة التعريف لا تُنزع إلا بخيار صريح `strip_article=True`. غموض (أكثر من مصطلح) = لا اقتراح. و`lookup` — البحث الخام بأقرب مصطلح (rapidfuzz أو difflib بالصيغة نفسها `2·مشترك/طول`) أداةً للمراجعة؛ تشابهه مسافة نصية وليس ثقة OCR.
- **`ocr_core.postprocess.dict_correction.DictionaryCorrector`**: تصحيح كلمة بكلمة مع مسار تدقيق لكل تغيير (الأصل، البديل، الإزاحتان في النص الأصلي، التشابه، الدليل). حارسان: **مفردات عامة إلزامية** (`vocabulary=` — قائمة تكرر تحمي الكلمات السليمة)، والدليل الافتراضي **حرف واحد متشابه**؛ وضع التشابه opt-in صريح (`similarity=`). `apply` يُبقي `OCRResult.text` كما قُرئ ويضع النص المصحَّح والسجل تحت `meta` (`corrected_text`، `dict_corrections`، `dict_correction_count`، `dict_correction_mode`، `digits_preserved`) — و`confidence` لا تُلمس.
- **`ocr_core.io` — `DocumentLoader`**: تحميل المستندات (الصور مباشرة + PDF → صفحات PNG بترتيب القراءة، `dpi=300` افتراضياً، `max_pages`)، و`OptionalDependencyError` عند غياب PyMuPDF برسالة تذكر `marathon-ocr-core[pdf]`، ولا يترك مجلداً مؤقتاً فارغاً عند الفشل.
- extras جديدة: `dictionaries` (rapidfuzz لبحث التشابه)؛ وCI يثبّت `pdf` لتُشغَّل اختبارات المُحمِّل فعلياً.
- **README**: خريطة منظومة المستودعات العامة وعلاقة كل منها بـocr-core، وحالة النواة.
- اختبارات جديدة: `test_dictionaries.py` (88) + `test_postprocess_dict_correction.py` (18) + `test_io_loaders.py` (27) + `test_dictionaries_io.py` (6) = 139.

### مُرقّى
- **إصدار الحزمة `1.0.0` → `1.1.0`**: إضافات فقط — وحدات جديدة، و`OCRResult` (schema 1.0) لم يُمسّ فبوابة العقد تبقى خضراء.

### التحقق
- `pytest`: **662 passed, 13 skipped** (محلياً: تثبيت extras الـCI نفسها مع `pdf`، وزيادة `pytesseract` ليُشغَّل اختبار التكامل الحقيقي مع tesseract المتوفر في بيئة القياس)؛ المتروكة تحتاج PySide6 أو torch أو jsonschema أو VLM الثقيلة أو بيانات tesseract العربية.
- **قياس على نص حقيقي** (المرجع الدوائي السوري + جمل المعجم = 20,285 نصاً و191,135 كلمة؛ المعجم 19,373 مصطلحاً منها 5,817 كلمة واحدة؛ المفردات العامة 99,758 كلمة) — البيانات محلية ولم تُضمَّن:
  - الوضع الافتراضي (دليل بصري + مفردات): **26 اقتراحاً = 0.14 لكل ألف كلمة**، 6 صحيحة («البرموت → البزموت»، «وجراتيم → وجراثيم») و20 ظالمة: كلمات سليمة تبعد نقطة عن مصطلح غائبة عن المفردات («التشمع → التسمع») — لهذا تذهب الاقتراحات إلى المراجع لا إلى النص.
  - الدليل البصري بلا مفردات: 1.49 لكل ألف كلمة على عينة («تعرف → تعرق») — سبب إلزام المفردات.
  - نزع أداة التعريف أيضاً (`strip_article=True`، خيار صريح): **143 اقتراحاً = 0.75 لكل ألف** — 53 صحيحة («الجراتيم → الجراثيم»، «الكلاريترومايسين → الكلاريثرومايسين» ×13) و90 ظالمة، 66 منها كلمة سليمة واحدة غائبة عن المفردات («التيوفيلين» اسم دواء → «البيوفيلين» اسم تجاري). صحيحة أكثر (×8.8) وظالمة أكثر (×4.5): يُترك لمن تغطي مفرداته المجال، لا افتراضياً.
  - مجموعات الخط اليدوي الأوسع (ب/ن، ك/ل، ا/ل) رُفضت: 109 اقتراحات، الظالمة ×5 (20 → 100) والصحيحة من 6 إلى 9 فقط.
  - وضع التشابه بلا مفردات: 155.64 (0.80) و44.55 (0.85: «الدم → القدم» ×707) و10.45 (0.90) لكل ألف كلمة؛ ومع المفردات 43.27 و13.71 و2.36.
  - استرجاع أخطاء محقونة (استبدال حرف واحد): عربية 83.7% (618/738) ولاتينية 93.4% (674/722)؛ الحرف الساقط لا يُصحَّح بالدليل البصري.

## غير مُصدر (main — توثيق)

### أُضيف
- **`docs/paddleocr_vl_1_8.md`**: مرجع تقييم نموذج PaddleOCR-VL-1.8 (Baidu، ضمن PaddleOCR 3.8.0، 3 ديسمبر 2026) — أرقام مُحقّقة من المصادر الرسمية (97.44 OmniDocBench v1.6، 94.67 Real5، 91.02 MDPBench، 4.34 صفحة/ث على A100)، مع تنبيهات الموثوقية (نسبة 98.91% لمجموعة داخلية + هلوسة 63.32% على CHAOS-Bench) وخارطة تقييم قبل التبني (محرك يحترم عقد OCRResult v1.0 + مقارنة A/B عبر benchmarks). إدخال حالة غير مكتملة في README.

## غير مُصدر (فرع feat/contract-gate-73)

### أُضيف
- **بوابة العقد (issue #73)**: بصمات ذهبية للعقد — `tests/test_contract.py` + `tests/golden_contract_signature.json` (ملف ذاتي التحقق بـsha256) تقفل: حقول `OCRResult` dataclass (الاسم/النمط/الافتراضي)، `schema_version` والحقول المطلوبة للمخطط (أعلى المستوى + الكلمة)، المثال النموذجي (= `VALID_RESULT` حرفيًا — لا مصدرين للحقيقة)، دلالات الثقة 0-1 وbbox xywh، وترخيص MIT. أي انحراف = فشل الاختبار ويوجب تحديث البصمة في نفس الـPR.
- **حارس CI**: `.github/workflows/contract-guard.yml` + `scripts/ci/contract_guard.py` (stdlib فقط) — أي PR يمس سطح العقد (المخطط، base.py، CONTRACT.md، ملفات البصمة) يفشل ما لم يرفع الإصدار الرئيسي في `pyproject.toml`؛ والكسر إضافيًا يوجب رفع `schema_version` الرئيسي وإشعارًا مسبقًا للمستهلكين الثلاثة.
- `docs/CONTRACT.md`: قسم «سياسة التغيير» (القواعد الأربع للبوابة)، قسم «المثال النموذجي» (مستند schema-1.0 كامل)، وجدول المستهلكين (toolkit/AMH/MRA + التزام common-core المستقبلي بالاستهلاك لا النسخ).

### مُرقّى
- **إصدار الحزمة `0.7.0` → `1.0.0`**: البوابة تُطبَّق على نفسها — أول PR يمس سطح العقد رفع الإصدار الرئيسي وفق قاعدتها الجديدة، ومها إشارة أن العقد صار رسميًا ومستقرًا (v1.0.0 = عقد مثبت ببصمات ذهبية وحارس CI).

## غير مُصدر (فرع roadmap/ocr-result-schema)

### أُضيف
- **عقد `OCRResult` الموحّد صار مخطط JSON صريحًا ومُسوّى (draft-07، `schema_version` ثابت "1.0")** — `src/ocr_core/schemas/ocr_result.schema.json` مع محمّل `ocr_core.schemas.load_schema()` (importlib.resources + مسار احتياطي)، وثيقة العقد `docs/CONTRACT.md` (الحقول المطلوبة، سياسة الثقة 0-1 وصفر = مجهولة، هندسة bbox بصيغة xywh، جسر GPL/AGPL عبر تبادل ملفات فقط)، واختبارات `tests/test_ocr_result_schema.py` (15 اختبارًا) — الأولوية 8 من خارطة الطريق المدمجة: المحركات ومصوّت الـensemble ومشاهد الاختلاف manyhands والفهرس يقرأون بنية واحدة بلا محوّلات.

## غير مُصدر (فرع fix/import-shadow-arabic-render)

### أُصلح
- **حزمة الظل القديمة `ocr_core/` (v0.4.0) في جذر المستودع حُذفت نهائياً** —
  كانت تعترض الاستيراد وتعيد أي مستهلك يستورد من الجذر إلى مسار الـpre-bidi
  القديم (الذي وثّق العيّنة الذهبية أنه ينتج ترتيباً معكوساً ≈0.79 CER)،
  وَجَعلت اختبارات مثل `test_rtl_utils.py` تنهار عند تشغيلها منفردة
  (كانت تعمل فقط بحظّ ترتيب التحصيل حين يسبقها ملف يحقن `src` في `sys.path`).
  مرجع الميثاق `charter_v2.yaml` نُقل إلى `docs/` (الميثاق الحقيقي المربوط
  بـsha يبقى في `src/ocr_core/config/` — لا تغيير).
- **إصلاح عزم الاستيراد**: `[tool.pytest.ini_options] pythonpath = ["src"]`
  في `pyproject.toml` — كل الاختبارات تُحلّ الحزمة الحقيقية v0.7.0 حتماً،
  بلا اعتماد على حيل `sys.path.insert` الفردية (بقيت لكنها أصبحت احتياطية).
- **Pillow 13**: إسقاط `mode="L"` من `Image.fromarray` في
  `benchmarks/golden/render.py` و`runner.py` (الوسيط أُلغي في Pillow 13 —
  الاستدلال من dtype يعطي "L" نفسها).

### التحقق
- `pytest`: **504 passed, 7 skipped** (سوت كامل أخضر بعد الإصلاح).
- اختبارات كانت منهارة منفردة (`test_rtl_utils.py`,
  `test_postprocess_arabic_rtl.py`) تعمل الآن وحدها.
- فحص بصري لمسار raqm: رسم «مرحبا بالعالم الطبي» بحروف متصلة وترتيب RTL
  صحيح من الخط المرفق Noto Naskh.

## غير مُصدر (فرع feat/abbyy-cleanroom-pipeline)

### أُضيف
- **`ocr_core.pipeline` — خط الأنابيب الموحد ست المراحل** (تصميم نظيف Clean-Room من
  التوثيق العام فقط — انظر `docs/research/abbyy_features.md` والقرار D-004):
  Preprocess → Layout Analysis → Recognition → Page Synthesis → Document
  Synthesis → Export، مع أوضاع تحليل التخطيط `simple/complex/tables/auto`،
  خطاف `layout_provider` للمحللات المستقبلية، سياسة النص الخام الحرفي
  (التصحيحات في مفاتيح منفصلة)، وثقة 0.0 = مجهولة بلا اختلاق.
- **`ocr_core.regional` — إعادة التعرف الانتقائي**: `extract_region` /
  `rerun_region` / `rerun_regions` بصيغتي bbox ‏(xywh / xyxy)، فشل الـ bbox
  والمحرك يُبلَّغ عبر `OCRResult.error` بلا استثناءات.
- **`ocr_core.postprocess.arabic_rtl` — `ArabicRTLPostProcessor`**: نقطة ربط
  RTL لخط الأنابيب، تفويض حرفي لـ `rtl_utils` (بلا قواعد جديدة).
- **`scripts/benchmark_ocr.sh`**: غلاف أمر واحد لمجموعة القياس الذهبية.
- **`docs/research/abbyy_features.md`**: توثيق الاستخلاص النظيف + القرار D-004
  (أفكار من التوثيق العام فقط — لا كود ولا نماذج ولا قواميس).
- اختبارات: `tests/test_pipeline.py` (20) + `tests/test_regional.py` (15) +
  `tests/test_postprocess_arabic_rtl.py` (5) = 39 اختبارًا جديدًا (المجموع 420).

## غير مُصدر (فرع feat/auto-ink-contrast)

### أُضيف
- **`ink_contrast` + توجيه التباين المنخفض في `binarize_auto`**: المقياس
  الجديد يقيس انفصال متوسطَي فئتَي Otsu (حبر/ورق) مستقلاً عن تذبذب
  الإضاءة. الموجّه يحوّل إلى Sauvola إن كان `illumination_uniformity`
  مرتفعاً **أو** `ink_contrast` دون 0.55 — يُغلق الفجوة المقاسة في العينة
  الذهبية (CER 6× على صفحات الحبر الباهت، docs/GOLDEN-SAMPLE.md §6.3)
  دون المساس بتوجيه المسح النظيف إلى Otsu والظل إلى Sauvola.

## غير مُصدر (فرع feat/golden-sample-cer)

### أُضيف
- **العينة الذهبية الموحدة** (`benchmarks/golden/`) — تنفيذ البند الأول من
  خارطة docs/09 §6: 32 زوجاً عربي/إنجليزي أصلياً حتمي التوليد (بلا صور
  مخزنة) × 4 متغيرات ثنائية (raw/otsu/sauvola/auto) × المحركات المتاحة
  بنفس التطبيع (`arabic_strong_normalize` على الطرفين) — أول جدول CER
  مقارن مملوك لنا (`docs/GOLDEN-SAMPLE.md` + `docs/golden-sample-2026-10-05/`).
  نتائج الجولة الأولى (Tesseract 5.5.0، نماذج tessdata_fast الموثقة):
  Sauvola الأفضل شمولاً (CER 0.198 مقابل 0.307 خام)؛ انهيار Otsu على
  الظل أُعيد إنتاجه قياسياً (0.553 أسوأ من الخام 0.535) وSauvola/auto
  يخفضانه 54%؛ الموجّه auto وجّه الظل صحيحاً وفوّت التباين المنخفض
  (فجوة موثقة بمقاييس).
- رندر عربي عبر **libraqm/HarfBuzz** (نص منطقي خام، RTL طبيعي) — يصل
  CER إلى 0.0000 على الصفحات النظيفة، مقابل ~0.80 معكوس الترتيب مع مسار
  reshaper+bidi الكلاسيكي (موثق في `docs/GOLDEN-SAMPLE.md` §3).
- خط Noto Naskh Arabic مرفق داخل الحزمة (رخصة SIL OFL 1.1 —
  `benchmarks/golden/fonts/`) لضمان حتمية الرندر عبر البيئات.
- إضافة `golden` إلى `optional-dependencies` (arabic-reshaper +
  python-bidi) وتثبيتها في CI.

## غير مُصدر (فرع feat/algos-docs09)

### أُضيف
- **حزمة ثنائية مرجعية** (`preprocess/binarize.py`) من التعريفات المنشورة حصرًا:
  - `otsu_threshold` / `binarize_otsu` — العتبة العالمية المُعظِّمة للتباين
    بين الفئتين (Otsu 1979)، متجهة عبر cumsum لكل 256 عتبة، مع سقوط آمن
    للصور الفارغة.
  - `sauvola_thresholds` / `binarize_sauvola` — العتبة المحلية التكيفية
    (Sauvola & Pietikäinen 2000) عبر **صور التكامل** بكلفة O(h·w) مستقلة
    عن حجم النافذة — تتعامل مع الظلال والإضاءة غير المتجانسة التي تُسقط Otsu.
  - `illumination_uniformity` + `binarize_auto` — موجّه تلقائي يقيس تذبذب
    الإضاءة منخفض التردد (معامل تباين متوسطات كتل الصفحة) ويحوّل الصفحة:
    مسح نظيف → Otsu، كاميرا بظلال → Sauvola (قاعدة docs/09 §2.2).
  - كل الرياضيات numpy صرف؛ cv2 اختياري للتحويل الرمادي فقط.
- **حزمة فك تسلسل CTC** (`decoding/ctc.py`) من التعريف المنشور حصرًا
  (Graves et al., ICML 2006):
  - `ctc_greedy_decode` — فك جشع O(T) (argmax → دمج التكرارات → حذف الفراغ).
  - `ctc_greedy_decode_confident` — **ثقة لكل حرف** (متوسط posterior على
    إطارات الحرف + نطاق الإطارات) لتلبية شرط §5.2-3 (علامات تحقق كهرمانية
    في محرر المراجعة).
  - `ctc_beam_search_decode` — بحث بادئات كلاسيكي (p_b/p_nb لكل بادئة،
    إعادة تطبيع كل إطار، تقليم أعلى N فئة لكل إطار) — يتفوق على الجشع
    عند التوزيعات الملتبسة.
  - يقبل احتمالات مُطبّعة أو logits (softmax تلقائي مستقر عدديًا).
- ربط في `enhance_for_ocr`/`fix_scan`: معامل `binarize_method`
  ("adaptive" الافتراضي يحفظ سلوك الاستدعاءات القائمة | "otsu" | "sauvola" | "auto")
  عبر `apply_binarization`.
- اختبارات: `tests/test_binarize.py` (12 حالة) و`tests/test_ctc.py` (14 حالة).

## v0.5.0 (قادم — إصدار عقد الاستهلاك المركزي)

هذا الإصدار هو المرجع الذي تعقد عليه المستودعات المستهلكة (intelli-file-manager وغيرها)
بصيغة "v0.5.0+ مع الواجهة العامة" في مستندات harness.

### أُضيف
- شيم مستودعي `ocr_core/` في الجذر (نسخة + ميثاق v2 + اختبار سلامة) للاستيراد من
  جذر المستودع دون تثبيت؛ الكود الفعلي يبقى في الحزمة المثبتة `src/ocr_core`.
- اختبارات: `test_charter_integrity.py` (سلامة شيم الجذر) و`test_charter_sync.py`
  (تثبيت ميثاق v2 المدمج وقواعد الـ pre-pass ضد الانجراف).

### تغيّر
- **مصدر واحد للميثاق**: حذف `src/ocr_core/rules/data/charter_v2.yaml` اليتيم
  (تعارض مع النسخة المدمجة)؛ الافتراضي المدمج الموثق:
  `ocr_core/config/marathon_ocr_rules.yaml` (ميثاق v2 — 18 قاعدة) مع متغير
  البيئة `MARATHON_OCR_RULES` للتحايل.
- **بيانات إصدار حقيقية**: `ocr_core.__version__` يُقرأ من `importlib.metadata`
  (توزيع `marathon-ocr-core`) بدل ثابت `0.1.0` القديم؛ و`0.0.0.dev0` عند
  checkout المصدر دون تثبيت.
- إصدار الحزمة: `0.4.0` → `0.5.0` (بعد 0.4.1 الوسيطي على فرع PR#7).

### المحتوى الحي (مستقر من v0.4.0)
- `ocr_core.rules` — محرك قواعد الميثاق.
- `ocr_core.engines` — base + tesseract + paddle + easyocr + ensemble + router.
- `ocr_core.preprocess` — crop/deskew/rotate/enhance/normalize/dedup.
- `ocr_core.postprocess` — تصحيحات عربية طبية (311 زوجًا) + normalization +
  field_extractor + deduplication.
- `ocr_core.benchmarks` — suite كاملة + ci_suite (بوابات CER/WER، A/B).
- `ocr_core.rtl_utils` + `ocr_core.telemetry`.
- extras: `tesseract` / `paddle` / `easyocr` / `surya` / `preprocess` / `benchmarks` / `all` / `dev`.

### مؤجل لهذا الإصدار
- PR #11 (محرك Surya — draft) وPR #12 (نماذج tessdata_fast ara+eng — draft):
  لم تُدمج بعد؛ ستأتي في إصدار لاحق (v0.6.0) وفق قرار المالك.

## v0.4.0
- إصدار مرحلي: ensemble + router + telemetry + preprocess (scanner_fixer) +
  postprocess طبي + benchmarks كاملة (PR #6)، ونقل محرك القواعد والتصحيحات
  العربية من omni-medical-suite.
