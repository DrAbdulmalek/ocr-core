# PaddleOCR-VL-1.8 integration

## Purpose

This is an optional document-parsing engine, not a replacement for the existing
PaddleOCR 2.x-compatible text engine. It targets printed document structure:
reading order, headings, paragraphs, tables, formulas, and page-level Markdown.
It is **not** certified for Arabic medical handwriting or medication/dose
recognition.

## Installation isolation

Install in a dedicated virtual environment:

    pip install "marathon-ocr-core[paddle-vl]"

The extra installs PaddleOCR 3.8.x with the document-parser extra. Keep it
separate from the legacy [paddle] extra until a compatibility audit verifies
the PaddleOCR 3.x API against the existing PaddleEngine. The legacy [all]
extra is pinned to PaddleOCR 2.x and does not include this VLM extra.

Python 3.10+ is required by this repository. Upstream PaddleOCR 3.8 requires
Python 3.9+ and PaddleX 3.8.x.

## Local model assets are mandatory

The adapter deliberately does not allow PaddleOCR's implicit model-download
fallback. Before inference, stage these model directories locally and pass
their paths explicitly:

- Layout model directory (PP-DocLayoutV4).
- Multimodal recognition model directory (PaddleOCR-VL-1.8-0.9B).

Example:

    from ocr_core.engines.paddle_vl import PaddleOCRVL18Engine

    engine = PaddleOCRVL18Engine(
        layout_detection_model_dir="/models/PP-DocLayoutV4",
        vl_rec_model_dir="/models/PaddleOCR-VL-1.8-0.9B",
    )
    result = engine.process_image("document.png")

Missing, empty, or symlinked model directories fail closed before the PaddleOCR
pipeline is initialized. The adapter passes the explicit paths through the
documented PaddleOCR 3.8 API. It does not download weights or install models.

Document orientation classification and document unwarping are disabled by
default, matching the upstream defaults. To enable either, stage its model
directory too and pass both the path and the corresponding use_* flag:

    engine = PaddleOCRVL18Engine(
        layout_detection_model_dir="/models/PP-DocLayoutV4",
        vl_rec_model_dir="/models/PaddleOCR-VL-1.8-0.9B",
        doc_orientation_classify_model_dir="/models/DocOrientation",
        doc_unwarping_model_dir="/models/DocUnwarping",
        use_doc_orientation_classify=True,
        use_doc_unwarping=True,
    )

Layout deformation correction is also opt-in through use_layout_deform=True.

## Multi-page restructuring

Cross-page table/title restructuring is opt-in. The upstream documentation
states that its post-processing bundle may otherwise be downloaded on first
use. To keep this adapter fail-closed, pre-stage the bundle and set
PADDLEX_DOC_POSTPROCESS_MODELS to the local directory containing a regular
bundle.json file before using restructure_pages=True.

The adapter rejects max_pages rather than silently processing more pages than
requested. Split or render a PDF explicitly if a page cap is needed.

## Runtime and network boundaries

- Importing this adapter does not import PaddleOCR or download model weights.
- Inference requires explicit local model directories; missing model paths do
  not fall back to upstream downloads.
- No remote OCR API or inference service is configured by this adapter.
- This is not a process-wide network sandbox. Validate network behavior
  separately in the target environment if strict offline assurance is needed.
- Upstream documents x64 CPU inference as supported through manual PaddlePaddle
  or Transformers paths. High-performance serving (HPS) is a separate
  NVIDIA-GPU-only option; do not confuse that serving architecture with local
  CPU inference.
- CPU support does not guarantee acceptable speed or memory use on every
  processor. Benchmark the full pipeline on the target machine before use.

## Output contract

- OCRResult.text contains Markdown.
- OCRResult.meta.page_results preserves page indices and selected layout block
  fields: bounding box, label, content, block ID, and reading order.
- OCRResult.confidence remains 0.0 and confidence_status="unknown"; no
  calibrated confidence is fabricated.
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
