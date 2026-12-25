# حزمة قياس OCR على مانجارو — 2026-12-25

الهدف: قياس ما لا يصح إلا على عتادك (i7-7500U، ذاكرة 16GB، بلا NVIDIA):
paddle-أولاً وG5 في intelli، وG5 في clipboard، وPaddleOCR-VL 1.8 على CPU.
لا حذف G8 ولا دمج #91/#93 قبل نتائج هذا القياس وقرارك.

## تحذيرات قبل البدء

- تنزيل أوزان PaddleOCR-VL نحو **1.8GB** قبل نموذج التخطيط والحزمة؛ تأكد من مساحة حرة ≥ 8GB وذاكرة حرة ≥ 10GB، وأغلق التطبيقات الثقيلة.
- سياسة LOCAL_ONLY: النماذج محلية صريحة المسار فقط، لا تنزيل ضمني وقت الاستدلال. التنزيل خطوة منفصلة واعية في القسم 3.
- نصوص النواة الذهبية الخاصة تبقى محلياً؛ لا ترفعها ولا مخرجاتها الخام إلى مستودع عام. أعد إلينا الأرقام التجميعية فقط.
- كل محرك في بيئة افتراضية منفصلة: PaddleOCR 2.x و3.8.x لا يجتمعان.

## 0) فحص الجهاز

```bash
uname -a; lscpu | grep -E 'Model name|^CPU\(s\)'; free -h; df -h ~; python3 --version; tesseract --version | head -1; tesseract --list-langs | grep -E 'ara|eng'
```

## 1) intelli: paddle-أولاً وG5

```bash
cd ~/intelli-file-manager 2>/dev/null || git clone https://github.com/DrAbdulmalek/intelli-file-manager.git ~/intelli-file-manager && cd ~/intelli-file-manager
git pull --ff-only && git log --oneline -1
python3 -m venv .venv-measure && source .venv-measure/bin/activate
pip install -U pip && pip install -e . "paddleocr>=2.7,<3" paddlepaddle
python3 - <<'PY'
import time, resource
# عينة اصطناعية واحدة: استبدل المسار بصورة عربية عندك إن أردت
from pathlib import Path
print("peak RSS MB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
PY
/usr/bin/time -v python3 -m pytest tests/ -k ocr -q 2>&1 | tail -30
```

سجّل: زمن أول تشغيل (تحميل النموذج) منفصلاً عن زمن الصفحة، وذروة RSS، وهل اختار paddle فعلاً قبل tesseract، وسلوك التراجع عند كسر محرك النواة.

## 2) clipboard: G5

```bash
cd ~/omni-clipboard 2>/dev/null || git clone https://github.com/DrAbdulmalek/omni-clipboard.git ~/omni-clipboard && cd ~/omni-clipboard
git pull --ff-only && git log --oneline -1
python3 -m venv .venv-measure && source .venv-measure/bin/activate
pip install -U pip && pip install -e .
/usr/bin/time -v python3 -m pytest -q 2>&1 | tail -30
```

سجّل زمن الاستجابة للقطة عربية وأخرى مختلطة، وذروة RSS، وسلامة RTL والرموز. قارن بقياسنا: CER النواة 0.0996 مقابل CLI ‏0.1630.

## 3) PaddleOCR-VL 1.8: صفحة واحدة أولاً

تنزيل واعٍ منفصل (مرة واحدة)، ثم استدلال محلي فقط:

```bash
mkdir -p ~/models/paddle-vl && df -h ~/models
python3 -m venv ~/venv-paddle-vl && source ~/venv-paddle-vl/bin/activate
pip install -U pip && pip install "paddleocr[doc-parser]>=3.8,<3.9"
# نزّل نموذجي التخطيط وVL إلى ~/models/paddle-vl/layout و~/models/paddle-vl/vl
# من مصدرهما الرسمي، وتحقق من الحجم قبل المتابعة:
du -sh ~/models/paddle-vl/*
```

اختبار صفحة واحدة، batch=1، بلا توازٍ، مع حارس ذاكرة ومهلة:

```bash
export OCR_LOCAL_ONLY=1
PAGE="$HOME/golden/page1.png"   # عدّل المسار لصفحة موثوقة واحدة عندك
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
  timeout 1800 /usr/bin/time -v python3 - <<'PY' 2>&1 | tee ~/paddle-vl-page1.log
import os, time
from paddleocr import PaddleOCRVL
t0=time.time()
pipe=PaddleOCRVL(pipeline_version="v1.8", device="cpu",
    layout_detection_model_dir=os.path.expanduser("~/models/paddle-vl/layout"),
    vl_rec_model_dir=os.path.expanduser("~/models/paddle-vl/vl"))
print("init_s", round(time.time()-t0,1))
t0=time.time()
out=list(pipe.predict(os.environ.get("PAGE", os.path.expanduser("~/golden/page1.png")), batch_size=1))
print("page_s", round(time.time()-t0,1), "blocks", len(out))
print(out[0].markdown if out else "EMPTY")
PY
grep -E 'Maximum resident|Elapsed' ~/paddle-vl-page1.log
```

بوابة الاستمرار: إن تجاوزت الصفحة 10 دقائق أو ذروة RSS ‏12GB أو حدث OOM، توقف وسجّل ذلك؛ هذا بحد ذاته جواب الجدوى على عتادك.

## 4) الصفحات العشر الموثوقة: مقارنة مقترنة

إن نجحت الصفحة الواحدة، شغّل حزام #93 على الصفحات العشر نفسها مقابل Waraqa
(خط الأساس: إجمالي WER ‏0.632، النثر 0.088، العمودان 0.900، النماذج 0.978):

```bash
cd ~/ocr-core && git fetch origin bench/paddle-vl-arabic-safe-harness
git worktree add ~/ocr-core-bench origin/bench/paddle-vl-arabic-safe-harness
cd ~/ocr-core-bench && source ~/venv-paddle-vl/bin/activate
python3 scripts/benchmark_paddle_vl.py --help   # راجع الوسائط قبل التشغيل
# شغّل بمانيفست محلي خاص بالصفحات العشر، محركات paddle-vl وtesseract،
# و--layout-model-dir و--vl-rec-model-dir صريحين. المخرجات تجميعية فقط.
```

افحص يدوياً في كل صفحة: أسماء الأدوية والجرعات والأرقام (مقاطع حرجة)،
ترتيب قراءة العمودين، خلايا الجداول، وأي نص مختلق غير موجود في الصورة
(الهلوسة لا يقيسها الحزام تلقائياً). سجّل عدد المقاطع الحرجة الصحيحة/الكلية
وعدد الهلوسات لكل محرك.

## 5) إعادة النتائج

أعد إلينا: مخرجات القسم 0، وأزمنة وذروات RSS للأقسام 1–3، وجدول القسم 4
التجميعي، وملاحظات المقاطع الحرجة والهلوسة. لا ترفع صوراً ولا نصوصاً ذهبية.
بناءً عليها نقرر: اعتماد PaddleOCR-VL محلياً أم اختيارياً لأجهزة أقوى،
وأي حذف G8.

## تدقيق #91 و#93 (حي، 2026-12-25)

- **#91** مسودة، رأس `7722a8e` على قاعدة main قديمة `d187f4b`، وحالته
  `unknown`/غير نظيفة أمام main الحالي `69a61ac`؛ يحتاج إعادة تأسيس ومراجعة
  قبل أي دمج. العزل سليم: extra ‏`paddle-vl` مثبّت `paddleocr[doc-parser]>=3.8,<3.9`
  منفصلاً، و`paddle`/`all` مقيدان `<3`. مسارات نماذج محلية صريحة غير symlink
  تفشل مغلقة، والثقة 0.0 بلا اختلاق. حدود: لا صندوق شبكة على مستوى العملية،
  و`paddlepaddle` نفسه غير مثبّت صراحة في extra، ولا قياس عربي طبي بعد.
- **#93** مسودة نظيفة مقابل فرع #91 لكنها مكدّسة على رأس أقدم `960c1e0`
  لا رأس #91 الحالي، فتعاد معايرتها بعد تثبيت #91. الحزام آمن: 33 حالة كحد
  أقصى، مسارات داخل مجلد المانيفست، مخرجات تجميعية لا تكتب فوق موجود،
  مقاطع حرجة بمطابقة كلمات كاملة. حدود: تشابه خلايا الجدول تسلسلي لا هندسي،
  والهلوسة غير مقاسة تلقائياً، ولا ادعاء عزل شبكة.
- الحكم: تبقيان مسودتين حتى قياس CPU المقترن أعلاه؛ إصلاحات مسودة فقط
  (إعادة تأسيس، تثبيت paddlepaddle، معايرة #93) دون دمج.
