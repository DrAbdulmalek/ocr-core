#!/usr/bin/env python3
"""Privacy-safe local multi-engine OCR-Core benchmark runner.

Manifest JSONL fields: path, reference_text, optional stratum, expected_block_labels,
expected_reading_order, medication_names, dose_units, expected_table_cells.
Only aggregate metrics are emitted. Document text, images, paths, and case IDs are
never written to stdout or the result file.
"""
from __future__ import annotations

import argparse
import json
import re
try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

# Import after CLI parsing so --help works without optional PaddleOCR dependencies.
def normalize_arabic(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", value)
    value = value.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ؤ": "و", "ئ": "ي",
    }))
    return re.sub(r"\s+", " ", value).strip()


def _distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def error_rate(reference: str, hypothesis: str, *, words: bool = False) -> float:
    ref = normalize_arabic(reference)
    hyp = normalize_arabic(hypothesis)
    a = ref.split() if words else list(ref.replace(" ", ""))
    b = hyp.split() if words else list(hyp.replace(" ", ""))
    if not a:
        return 0.0 if not b else 1.0
    return _distance(a, b) / len(a)


def _precision_recall(expected: list[str], actual: list[str]) -> tuple[float, float]:
    exp, act = set(expected), set(actual)
    if not act:
        precision = 1.0 if not exp else 0.0
    else:
        precision = len(exp & act) / len(act)
    recall = 1.0 if not exp else len(exp & act) / len(exp)
    return precision, recall


def _markdown_table_cells(text: str) -> list[str]:
    cells: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if "|" not in stripped:
            continue
        row = [part.strip() for part in stripped.strip("|").split("|")]
        if row and all(re.fullmatch(r":?-{3,}:?", cell or " ") for cell in row):
            continue
        cells.extend(normalize_arabic(cell) for cell in row if cell)
    return cells


def _reading_order_matches(expected: list[str], actual: list[str]) -> bool:
    return actual == expected


def _exact_phrase_rate(expected: list[str], text: str) -> tuple[int, int]:
    """Count whole-token phrase matches; avoid 5 mg matching 15 mg or 50 mg."""
    normalized_text = normalize_arabic(text)
    hits = 0
    for item in expected:
        phrase = normalize_arabic(item)
        if not phrase:
            continue
        pattern = rf"(?<![\w/]){re.escape(phrase)}(?![\w/])"
        hits += int(re.search(pattern, normalized_text, flags=re.IGNORECASE) is not None)
    return hits, len(expected)


ALLOWED_STRATA = {
    "arabic_printed", "arabic_english_mixed", "tables_medication_schedules",
    "rotated_skewed_photographed", "arabic_handwriting_exploratory",
    "synthetic_other", "licensed_public_other",
}
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".pdf"}


def _load_manifest(path: Path, *, max_cases: int = 33) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_no}") from exc
            allowed_keys = {
                "path", "reference_text", "stratum", "expected_block_labels",
                "expected_reading_order", "medication_names", "dose_units",
                "expected_table_cells",
            }
            if not isinstance(item, dict) or set(item) - allowed_keys:
                raise ValueError(f"manifest line {line_no}: unsupported manifest fields")
            if not isinstance(item.get("path"), str) or not item["path"].strip():
                raise ValueError(f"manifest line {line_no} must contain a non-empty string path")
            if Path(item["path"]).is_absolute():
                raise ValueError(f"manifest line {line_no}: paths must be relative")
            if not isinstance(item.get("reference_text", ""), str):
                raise ValueError(f"manifest line {line_no}: reference_text must be a string")
            for field in ("expected_block_labels", "expected_reading_order",
                          "medication_names", "dose_units", "expected_table_cells"):
                value = item.get(field, [])
                if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                    raise ValueError(f"manifest line {line_no}: {field} must be a list of strings")
            stratum = item.get("stratum", "synthetic_other")
            if not isinstance(stratum, str):
                raise ValueError(f"manifest line {line_no}: invalid stratum category")
            if stratum not in ALLOWED_STRATA:
                raise ValueError(f"manifest line {line_no}: unsupported stratum category")
            suffix = Path(item["path"]).suffix.lower()
            if suffix not in ALLOWED_SUFFIXES:
                raise ValueError(f"manifest line {line_no}: unsupported file extension")
            rows.append(item)
            if len(rows) > max_cases:
                raise ValueError(f"manifest exceeds the per-run limit of {max_cases} cases")
    if not rows:
        raise ValueError("manifest contains no cases")
    return rows


def _resolve_case_path(manifest: Path, relative_path: str) -> Path:
    root = manifest.parent.resolve()
    source = (root / relative_path).resolve()
    try:
        source.relative_to(root)
    except ValueError as exc:
        raise ValueError("case path escapes the manifest directory") from exc
    return source


def _make_engine(
    engine_name: str,
    device: str | None,
    layout_model_dir: Path | None = None,
    vl_rec_model_dir: Path | None = None,
):
    """Instantiate one existing OCR-Core engine without implicit model downloads."""
    if engine_name == "paddle-vl":
        if layout_model_dir is None or vl_rec_model_dir is None:
            raise ValueError(
                "paddle-vl requires --layout-model-dir and --vl-rec-model-dir "
                "pointing to pre-staged local model directories"
            )
        from ocr_core.engines.paddle_vl import PaddleOCRVL18Engine
        return PaddleOCRVL18Engine(
            device=device,
            layout_detection_model_dir=layout_model_dir,
            vl_rec_model_dir=vl_rec_model_dir,
        )
    if engine_name == "paddle-legacy":
        if device in {"xpu", "npu"}:
            raise ValueError("legacy Paddle adapter supports CPU/GPU selection only")
        from ocr_core.engines.paddle import PaddleEngine
        return PaddleEngine(use_gpu=bool(device and device.startswith("gpu")))
    if engine_name == "easyocr":
        if device in {"xpu", "npu"}:
            raise ValueError("EasyOCR adapter supports CPU/GPU selection only")
        from ocr_core.engines.easyocr import EasyOCREngine
        return EasyOCREngine(gpu=bool(device and device.startswith("gpu")))
    if engine_name == "tesseract":
        if device not in {None, "cpu"}:
            raise ValueError("Tesseract is CPU-only in this benchmark harness")
        from ocr_core.engines.tesseract import TesseractEngine
        return TesseractEngine()
    raise ValueError("unsupported OCR engine")


def run(
    manifest: Path,
    output: Path | None,
    device: str | None,
    max_cases: int = 33,
    engine_name: str = "paddle-vl",
    layout_model_dir: Path | None = None,
    vl_rec_model_dir: Path | None = None,
) -> dict[str, Any]:
    cases = _load_manifest(manifest, max_cases=max_cases)
    engine = _make_engine(engine_name, device, layout_model_dir, vl_rec_model_dir)
    cer_values: list[float] = []
    wer_values: list[float] = []
    latencies: list[float] = []
    label_tp = label_fp = label_fn = 0
    order_correct = order_total = 0
    table_case_scores: list[float] = []
    medication_hits = medication_total = 0
    dose_hits = dose_total = 0
    failed = 0
    strata: dict[str, int] = {}
    stratum_metrics: dict[str, dict[str, Any]] = {}

    for case in cases:
        stratum = case.get("stratum", "synthetic_other")
        stats = stratum_metrics.setdefault(stratum, {
            "cases_total": 0, "cases_succeeded": 0, "cases_failed": 0,
            "cer": [], "wer": [], "medication_hits": 0,
            "medication_items": 0, "dose_hits": 0, "dose_items": 0,
        })
        stats["cases_total"] += 1
        source = _resolve_case_path(manifest, case["path"])
        started = time.perf_counter()
        result = engine.process_pdf(source) if source.suffix.lower() == ".pdf" else engine.process_image(source)
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        if not result.ok:
            failed += 1
            stats["cases_failed"] += 1
            continue

        stats["cases_succeeded"] += 1
        strata[stratum] = strata.get(stratum, 0) + 1
        hypothesis = result.text or ""
        reference = case.get("reference_text", "")
        cer = error_rate(reference, hypothesis)
        wer = error_rate(reference, hypothesis, words=True)
        cer_values.append(cer)
        wer_values.append(wer)
        stats["cer"].append(cer)
        stats["wer"].append(wer)

        result_meta = result.meta if isinstance(result.meta, dict) else {}
        page_results = result_meta.get("page_results", [])
        if not isinstance(page_results, list):
            page_results = []
        predicted_blocks = [
            block
            for page in page_results if isinstance(page, dict)
            for block in (page.get("layout_blocks", []) if isinstance(page.get("layout_blocks", []), list) else [])
            if isinstance(block, dict)
        ]
        predicted_labels = [str(b.get("block_label", "")) for b in predicted_blocks
                            if b.get("block_label") is not None]
        expected_labels = [str(x) for x in case.get("expected_block_labels", [])]
        # Accumulate micro counts so empty expected/predicted sets are well-defined.
        exp_set, pred_set = set(expected_labels), set(predicted_labels)
        label_tp += len(exp_set & pred_set)
        label_fp += len(pred_set - exp_set)
        label_fn += len(exp_set - pred_set)

        expected_order = [str(x) for x in case.get("expected_reading_order", [])]
        if expected_order and predicted_blocks:
            actual_order = [str(b.get("block_label", "")) for b in
                            sorted(predicted_blocks, key=lambda x: x.get("block_order", 10**9))]
            order_correct += int(_reading_order_matches(expected_order, actual_order))
            order_total += 1

        expected_cells = [normalize_arabic(str(x)) for x in case.get("expected_table_cells", [])]
        if expected_cells:
            actual_cells = _markdown_table_cells(hypothesis)
            table_case_scores.append(
                1.0 if actual_cells == expected_cells else
                (sum(a == b for a, b in zip(actual_cells, expected_cells)) /
                 max(len(expected_cells), len(actual_cells), 1))
            )

        hits, total = _exact_phrase_rate([str(x) for x in case.get("medication_names", [])], hypothesis)
        medication_hits += hits
        medication_total += total
        stats["medication_hits"] += hits
        stats["medication_items"] += total
        hits, total = _exact_phrase_rate([str(x) for x in case.get("dose_units", [])], hypothesis)
        dose_hits += hits
        dose_total += total
        stats["dose_hits"] += hits
        stats["dose_items"] += total

    def mean(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    precision = label_tp / (label_tp + label_fp) if label_tp + label_fp else None
    recall = label_tp / (label_tp + label_fn) if label_tp + label_fn else None
    per_stratum = {
        name: {
            "cases_total": values["cases_total"],
            "cases_succeeded": values["cases_succeeded"],
            "cases_failed": values["cases_failed"],
            "cer_mean": mean(values["cer"]),
            "wer_mean": mean(values["wer"]),
            "medication_name_exact_accuracy": (
                values["medication_hits"] / values["medication_items"]
                if values["medication_items"] else None
            ),
            "medication_name_items": values["medication_items"],
            "dose_unit_exact_accuracy": (
                values["dose_hits"] / values["dose_items"]
                if values["dose_items"] else None
            ),
            "dose_unit_items": values["dose_items"],
        }
        for name, values in sorted(stratum_metrics.items())
    }
    report = {
        "schema_version": 1,
        "engine": engine.name,
        "engine_selection": engine_name,
        "cases_total": len(cases),
        "cases_succeeded": len(cases) - failed,
        "cases_failed": failed,
        "strata_succeeded": strata,
        "per_stratum": per_stratum,
        "cer_mean": mean(cer_values),
        "wer_mean": mean(wer_values),
        "block_label_precision_micro": precision,
        "block_label_recall_micro": recall,
        "reading_order_case_accuracy": order_correct / order_total if order_total else None,
        "reading_order_cases": order_total,
        "table_cell_sequence_similarity_mean": mean(table_case_scores),
        "table_cases": len(table_case_scores),
        "medication_name_exact_accuracy": medication_hits / medication_total if medication_total else None,
        "medication_name_items": medication_total,
        "dose_unit_exact_accuracy": dose_hits / dose_total if dose_total else None,
        "dose_unit_items": dose_total,
        "latency_seconds_mean": mean(latencies),
        "latency_seconds_median": statistics.median(latencies) if latencies else None,
        "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None,
        "peak_rss_unit_note": "bytes on macOS; KiB on Linux; unavailable on this platform" if resource else "unavailable",
        "device_requested": device or "runtime default",
        "max_cases_per_run": max_cases,
        "normalization": "NFKC; remove Arabic harakat/tatweel; normalize alef variants, alef-maqsura, hamza carriers; collapse whitespace; CER ignores spaces",
        "limitations": [
            "No raw text, image bytes, paths, or case identifiers are emitted.",
            "Medication/dose metrics are exact normalized substring checks, not clinical validation.",
            "Table metric compares Markdown cell sequence only; it does not prove geometric row/column alignment.",
            "Hallucination/unsupported-text rate requires independently annotated spans and is not inferred from CER/WER.",
            "Failed cases are counted but their error messages are intentionally suppressed.",
            "Runtime/model versions and preprocessing flags must be recorded separately in the benchmark run notes."
        ]
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents accidental replacement of prior reports.
        with output.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    print(serialized, end="")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="aggregate JSON output; must not be inside a public dataset folder")
    parser.add_argument("--engine", choices=("paddle-vl", "paddle-legacy", "easyocr", "tesseract"),
                        default="paddle-vl", help="OCR-Core engine to benchmark")
    parser.add_argument("--device", choices=("cpu", "gpu", "gpu:0", "gpu:1", "xpu", "npu"),
                        help="device selection where supported; omitted means engine default")
    parser.add_argument("--layout-model-dir", type=Path,
                        help="pre-staged local PP-DocLayout model directory (required for paddle-vl)")
    parser.add_argument("--vl-rec-model-dir", type=Path,
                        help="pre-staged local PaddleOCR-VL recognition model directory (required for paddle-vl)")
    parser.add_argument("--max-cases", type=int, default=33, choices=range(1, 34),
                        help="maximum cases in this run (default: 33)")
    args = parser.parse_args()
    try:
        run(
            args.manifest, args.output, args.device, args.max_cases, args.engine,
            args.layout_model_dir, args.vl_rec_model_dir,
        )
    except Exception as exc:
        # Never echo exception text: it may contain local paths or document-derived content.
        print(f"benchmark failed ({type(exc).__name__}); details suppressed for privacy", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
