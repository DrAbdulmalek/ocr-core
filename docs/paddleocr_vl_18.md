# PaddleOCR-VL-1.8 integration

## Purpose

This is an optional document-parsing engine, not a replacement for the existing
PaddleOCR 2.x-compatible text engine. It targets printed document structure:
reading order, headings, paragraphs, tables, formulas, and page-level Markdown.
It is **not** certified for Arabic medical handwriting or medication/dose
recognition.

## Installation isolation

The optional extra is:

```bash
pip install "marathon-ocr-core[paddle-vl]"
```

It installs PaddleOCR 3.8.x with the document-parser extra. Keep it in a
dedicated virtual environment while the existing `[paddle]` extra and
`PaddleEngine` are still on the legacy API path. Do not install `[paddle]`
and `[paddle-vl]` together until a separate PaddleOCR 3.x compatibility audit
has verified the legacy engine.

Python 3.10+ is required by this repository. Upstream PaddleOCR 3.8 requires
Python 3.9+ and PaddleX 3.8.x.

## Usage

```python
from ocr_core.engines.paddle_vl import PaddleOCRVL18Engine

engine = PaddleOCRVL18Engine(
    use_layout_deform=True,
    use_doc_orientation_classify=True,
    use_doc_unwarping=True,
)  # pipeline/model loading is lazy
result = engine.process_image("document.png")

if result.ok:
    print(result.text)  # Markdown
    print(result.meta["page_results"])
```

For multi-page PDFs, cross-page table/title restructuring is opt-in because
the upstream post-processing bundle may be downloaded on first use:

```python
engine = PaddleOCRVL18Engine(restructure_pages=True)
result = engine.process_pdf("document.pdf")
```

The current adapter rejects `max_pages` rather than silently processing more
pages than requested. Split or render a PDF explicitly if a page cap is needed.

## Runtime and network behavior

- Importing this adapter does not import PaddleOCR or download model weights.
- The first inference initializes the upstream pipeline and may download model
  assets from upstream model hosting. Pre-stage and configure the model cache
  for offline operation.
- No document is sent to a remote OCR API by this adapter. Inference is through
  the local PaddleOCR runtime configured by the user.
- Upstream documents x64 CPU inference as supported through the manual
  PaddlePaddle or Transformers paths. The high-performance serving (HPS)
  deployment is a separate NVIDIA-GPU-only option; do not confuse that serving
  architecture with the local CPU inference path.
- CPU support does not guarantee acceptable speed or memory use on every
  processor. Benchmark the full pipeline on the target machine before use.
- Page correction is enabled by default in this adapter: layout deformation,
  document orientation classification, and document unwarping. These options
  can be disabled through the constructor for controlled comparisons.

## Output contract

- `OCRResult.text` contains Markdown.
- `OCRResult.meta.page_results` preserves page indices and selected layout
  block fields: bounding box, label, content, block ID, and reading order.
- `OCRResult.confidence` remains `0.0` and
  `confidence_status="unknown"`; no calibrated confidence is fabricated.
- No output files are written automatically.

## Medical validation gate

Before clinical or production use, evaluate against a curated, de-identified
or synthetic corpus. Keep these strata separate:

1. Arabic printed medical books and articles.
2. Arabic/English mixed reports.
3. Tables, medication charts, and dosage schedules.
4. Scanned/photographed pages with skew, rotation, and perspective distortion.
5. Arabic handwritten notes and prescriptions (exploratory only).

Measure CER/WER, reading-order accuracy, table structure fidelity, heading
hierarchy, exact medication-name accuracy, and exact dose/unit accuracy.
Any medication or dose output must remain human-verified. A high document
benchmark score is not evidence of clinical safety.

## Upstream references

- PaddleOCR 3.8.0 and PaddleOCR-VL-1.8 release:
  https://github.com/PaddlePaddle/PaddleOCR/releases
- PaddleOCR-VL-1.8 documentation:
  https://www.paddleocr.ai/latest/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.html
- PaddleOCR-VL pipeline usage and structured result schema:
  https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md

Upstream benchmark figures are vendor-reported and are not reproduced here as
independent test results.
