# PaddleOCR-VL Arabic benchmark harness

This repository contains a **local-only harness**, not benchmark results and not a
claim of model accuracy. It is designed to be run by a maintainer on a machine
where PaddleOCR-VL 1.8 has already been installed and its model assets are staged
in explicit local directories. The runner requires both the layout model and
VLM recognition model paths; it does not rely on an implicit model cache lookup.

## Run

Install the isolated optional dependency and development dependencies in a
dedicated environment (do not combine with the legacy `[paddle]` extra):

```bash
pip install -e ".[paddle-vl,dev]"
python scripts/benchmark_paddle_vl.py --engine paddle-vl \
  --layout-model-dir /models/PP-DocLayoutV4 \
  --vl-rec-model-dir /models/PaddleOCR-VL-1.8-0.9B \
  --manifest /private/local-corpus/manifest.jsonl \
  --output /private/local-corpus/aggregate-results.json
```

The runner reads image/PDF paths relative to the manifest. Each run is capped at 33 cases (the default and maximum); use separate, independently reviewed batches for larger corpora. Only allowlisted stratum labels are accepted, and only image/PDF extensions are permitted. The optional device selector is constrained to known Paddle targets. The output file is created exclusively and an existing report is never overwritten. The runner emits only aggregate JSON. It never writes OCR text, images, case
identifiers, source paths, or exception messages to logs/results. Keep both the
manifest and aggregate output outside the repository unless the data owner has
explicitly approved publishing the aggregate. Do not commit patient data,
prescription images, private manifests, or per-case outputs.

## Engine comparisons

The same manifest can be replayed against the OCR-Core engines:

- `paddle-vl`: PaddleOCR-VL 1.8; install the isolated `[paddle-vl]` extra.
- `paddle-legacy`: existing PaddleOCR 2.x adapter; install `[paddle]` (pinned below 3.x) plus a matching CPU/GPU `paddlepaddle` runtime for the host.
- `easyocr`: existing EasyOCR adapter; install `[easyocr]`.
- `tesseract`: existing Tesseract adapter; install `[tesseract]`, the system Tesseract binary, and Arabic/English traineddata.

Select with `--engine`; the default is `paddle-vl`. The harness does not install
these optional engines or download weights itself. PDF comparisons also need the
`[pdf]` extra (PyMuPDF). EasyOCR and PaddleOCR model assets must be staged before
an offline run; Tesseract language data must be installed locally. Tesseract is CPU-only here; Paddle legacy and EasyOCR
accept CPU/GPU selection. Structure-specific layout metrics may be unavailable
for text-only baseline engines and are not evidence of a zero-quality result.

For a defensible comparison, replay the exact same files and references, keep
language settings and PDF rasterization/DPI aligned where possible, record each
engine's actual runtime/model versions, and report per-stratum results separately.
Different preprocessing defaults and model training data remain confounders;
this harness does not claim a perfectly controlled cross-engine experiment.

## JSONL manifest

One JSON object per line:

```json
{"path":"synthetic/page-001.png","stratum":"arabic_printed","reference_text":"نص اصطناعي","expected_block_labels":["title","text"],"expected_reading_order":["title","text"],"medication_names":["دواء افتراضي"],"dose_units":["5 mg"],"expected_table_cells":[]}
```

Allowed `stratum` values: `arabic_printed`, `arabic_english_mixed`,
`tables_medication_schedules`, `rotated_skewed_photographed`,
`arabic_handwriting_exploratory`, `synthetic_other`, and
`licensed_public_other`. Optional fields: `expected_block_labels`,
`expected_reading_order`, `medication_names`, `dose_units`, and
`expected_table_cells`. References
and annotations remain local and are held in memory only. Do not include
identifiers or patient metadata in the manifest. The loader rejects unknown fields, absolute paths, and incorrectly typed annotation lists.

## Metrics and limitations

- CER/WER use NFKC, remove Arabic harakat and tatweel, normalize common alef
  variants and alef-maqsura, and collapse whitespace. CER ignores spaces. Global
  and per-stratum CER/WER are reported separately.
- Block-label precision/recall are micro-averaged over unique labels per case.
- Reading-order accuracy requires exact sequence agreement, including no extra or missing predicted blocks, between supplied labels and predicted block labels sorted by upstream `block_order`.
- Table-cell sequence similarity compares expected cells with cells parsed from
  Markdown. It does **not** establish geometric row/column alignment.
- Medication-name and dose/unit exact matches are separate critical metrics,
  reported globally and per stratum. They use normalized whole-token phrase
  matching, but remain text-presence checks only—not medication-context,
  strength, route, frequency, or clinical safety validation.
- Hallucination rate is deliberately not fabricated. CER/WER cannot identify
  semantically unsupported text; add independently annotated span-level
  evidence before reporting that metric.
- Latency is measured per case. Peak RSS is process high-water mark and is
  platform-unit dependent (Linux KiB, macOS bytes). Run in a fresh process for
  comparable peak-RAM measurements.
- Failed cases are counted; failure details are suppressed to avoid leaking
  paths or document-derived content.

## Required reporting protocol

For every published run, separately record: git commit, Python version,
PaddleOCR/PaddleX/PaddlePaddle versions, model identifiers and cache revisions,
device/runtime, OS/CPU/RAM or accelerator, preprocessing flags, corpus version,
stratum counts, and whether the run was offline. The harness does not infer or
verify these environment facts.

Required strata from Issue #92: Arabic printed medical text; Arabic/English
mixed reports; tables and medication schedules; rotated/skewed/photographed
pages; and handwritten Arabic notes (exploratory only). Keep handwriting
results separate from printed-document results.

Start with synthetic or appropriately licensed public material. Real-world
clinical corpora require owner approval, de-identification, local access
controls, and must never be uploaded to GitHub. No clinical use is supported
without independent review and human verification.
