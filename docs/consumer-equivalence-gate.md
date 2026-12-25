# Consumer OCR Equivalence Gate

Integration (adapter merged) is not equivalence. No consumer deletes its
local engine/wrapper until this gate passes on that consumer's own
samples. Private samples and references stay in the consumer's private
repository; only aggregate numbers may be reported here.

## Gates (per consumer, in order)

| Gate | Requirement |
|---|---|
| G0 | Record current local engine/wrapper version and behaviour |
| G1 | Pin the exact ocr-core commit under test |
| G2 | Run old and new paths on the identical sample set |
| G3 | Score CER/WER (L1) plus consumer metrics (critical spans: drug names, doses, numbers; reading order; table cells) |
| G4 | Compare critical errors case by case; no silent loss |
| G5 | Compare latency and peak memory on the owner's hardware |
| G6 | Prove fallback when core/engine/dependencies are absent |
| G7 | Write the aggregate report in the consumer repo |
| G8 | Owner decision to remove the duplicate — never automatic |

## Acceptance rules

- No material regression in overall accuracy; thresholds are set from
  each consumer's measured baseline, not a universal number.
- No regression on drug names, doses or numbers (critical spans).
- No reading-order loss; unknown confidence stays `0.0`, never invented.
- No increase in failure rate; fallback must work.
- No data sent to any external service without explicit owner approval.

## Consumer order

1. omni-clipboard (screenshots/clipboard samples, RTL, fallback to CLI)
2. intelli-file-manager (PDF/image/bilingual files, provenance per doc)
3. omni-medical-dictionaries (book pages; local `OCREngine` stays until G8)
4. arabic-handwriting-ocr-toolkit (`predict_image` vs
   `HandwritingEngine.process_image`; TrOCR itself is not replaced)

Unit tests alone never satisfy G2–G7.
