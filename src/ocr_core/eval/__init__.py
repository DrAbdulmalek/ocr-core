"""ocr_core.eval — تقييم دقة OCR: تطبيع مُعلن الإصدار + مقاييس CER/WER.

النقطة القانونية الوحيدة للقياس في النواة (F-13/F-16):
    from ocr_core.eval import calculate_cer, calculate_wer, normalize_v1

Phase 0 measurement harness (``ocr_core.eval.harness``) — L0/L1/L2
normalization levels, WER/CER with S/D/I breakdown, critical-span and
table-cell scoring, per-stratum aggregation and bootstrap CIs. The
harness is stdlib-only and is the measurement contract for golden-core
comparisons (``docs/phase0-measurement-harness.md``); ``normalize_v1``
above stays for compatibility with earlier published numbers. Do not
mix the two normalization systems in one reported figure.
"""
from ocr_core.eval import harness
from ocr_core.eval.harness import (
    LEVELS,
    STRATA,
    GoldenSample,
    cer,
    critical_span_accuracy,
    evaluate_pages,
    evaluate_table_cells,
    normalize_l0,
    normalize_l1,
    normalize_l2,
    score_all_levels,
    validate_golden_manifest,
    wer,
)
from ocr_core.eval.metrics import calculate_cer, calculate_wer
from ocr_core.eval.order_metrics import (
    bow_f1,
    critical_span_exact,
    insertion_hallucination,
)
from ocr_core.eval.normalize import (
    NORMALIZE_V1_STEPS,
    NORMALIZE_V1_VERSION,
    OPTIONAL_STEPS,
    normalize_v1,
)

__all__ = [
    "LEVELS",
    "NORMALIZE_V1_STEPS",
    "NORMALIZE_V1_VERSION",
    "OPTIONAL_STEPS",
    "STRATA",
    "GoldenSample",
    "bow_f1",
    "calculate_cer",
    "calculate_wer",
    "cer",
    "critical_span_accuracy",
    "critical_span_exact",
    "evaluate_pages",
    "evaluate_table_cells",
    "harness",
    "insertion_hallucination",
    "normalize_l0",
    "normalize_l1",
    "normalize_l2",
    "normalize_v1",
    "score_all_levels",
    "validate_golden_manifest",
    "wer",
]
