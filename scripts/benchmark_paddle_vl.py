#!/usr/bin/env python3
"""Privacy-safe local benchmark runner for PaddleOCR-VL-1.8.

Manifest JSONL fields: path, reference_text, optional stratum, expected_block_labels,
expected_reading_order, medication_names, dose_units, expected_table_cells.
Only aggregate metrics are emitted. Document text, images, paths, and case IDs are
never written to stdout or the result file.
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable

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


def _exact_phrase_rate(expected: list[str], text: str) -> tuple[int, int]:
    normalized_text = normalize_arabic(text)
    hits = sum(bool(normalize_arabic(item)) and
               normalize_arabic(item) in normalized_text for item in expected)
    return hits, len(expected)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_no}") from exc
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError(f"manifest line {line_no} must contain a string path")
            if not isinstance(item.get("reference_text", ""), str):
                raise ValueError(f"manifest line {line_no}: reference_text must be a string")
            rows.append(item)
    if not rows:
        raise ValueError("manifest contains no cases")
    return rows


def run(manifest: Path, output: Path | None, device: str | None) -> dict[str, Any]:
    # The optional runtime is loaded only when an actual benchmark is requested.
    from ocr_core.engines.paddle_vl import PaddleOCRVL18Engine

    cases = _load_manifest(manifest)
    engine = PaddleOCRVL18Engine(device=device)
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

    for case in cases:
        source = (manifest.parent / case["path"]).resolve()
        started = time.perf_counter()
        result = engine.process_pdf(source) if source.suffix.lower() == ".pdf" else engine.process_image(source)
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        if not result.ok:
            failed += 1
            continue

        hypothesis = result.text or ""
        reference = case.get("reference_text", "")
        cer_values.append(error_rate(reference, hypothesis))
        wer_values.append(error_rate(reference, hypothesis, words=True))
        stratum = str(case.get("stratum", "unspecified"))
        strata[stratum] = strata.get(stratum, 0) + 1

        predicted_blocks = [
            block for page in result.meta.get("page_results", [])
            for block in page.get("layout_blocks", [])
        ]
        predicted_labels = [str(b.get("block_label", "")) for b in predicted_blocks
                            if b.get("block_label") is not None]
        expected_labels = [str(x) for x in case.get("expected_block_labels", [])]
        p, r = _precision_recall(expected_labels, predicted_labels)
        # Accumulate micro counts so empty expected/predicted sets are well-defined.
        exp_set, pred_set = set(expected_labels), set(predicted_labels)
        label_tp += len(exp_set & pred_set)
        label_fp += len(pred_set - exp_set)
        label_fn += len(exp_set - pred_set)

        expected_order = [str(x) for x in case.get("expected_reading_order", [])]
        if expected_order:
            actual_order = [str(b.get("block_label", "")) for b in
                            sorted(predicted_blocks, key=lambda x: x.get("block_order", 10**9))]
            order_correct += int(actual_order[:len(expected_order)] == expected_order)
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
        hits, total = _exact_phrase_rate([str(x) for x in case.get("dose_units", [])], hypothesis)
        dose_hits += hits
        dose_total += total

    def mean(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    precision = label_tp / (label_tp + label_fp) if label_tp + label_fp else None
    recall = label_tp / (label_tp + label_fn) if label_tp + label_fn else None
    # A conservative unsupported-token proxy, not a semantic hallucination detector.
    unsupported_proxy = mean([1.0 - min(1.0, error_rate(c.get("reference_text", ""),
                                "") if False else 0.0) for c in []])
    report = {
        "schema_version": 1,
        "engine": "paddleocr-vl-1.8",
        "cases_total": len(cases),
        "cases_succeeded": len(cases) - failed,
        "cases_failed": failed,
        "strata_succeeded": strata,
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
        "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_unit_note": "bytes on macOS; KiB on Linux",
        "device_requested": device or "runtime default",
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
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="aggregate JSON output; must not be inside a public dataset folder")
    parser.add_argument("--device", help="Paddle device selector; omitted means runtime default")
    args = parser.parse_args()
    try:
        run(args.manifest, args.output, args.device)
    except Exception as exc:
        # Never echo exception text: it may contain local paths or document-derived content.
        print(f"benchmark failed ({type(exc).__name__}); details suppressed for privacy", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
