# Central OCR architecture — ocr-core as the single OCR core

Status: phase 1 merged to main (`a2a3082`: this document + engine
registry + Waraqa/Jina adapters + Phase 0 measurement harness); phase 2
consumer adapters merged 2026-12-25 (clipboard #2, intelli-file-manager
#126, dictionaries #24, handwriting #15); core follow-ups #100
(LOCAL_ONLY), #101 (this table) and #103 (dictionaries + safe document
IO, superseding #94) merged, main `1911c88`. Integration is done;
functional equivalence per consumer is not yet proven — see
`docs/consumer-equivalence-gate.md` (checked 2026-12-25).
Owner-approved consolidation; nothing merges itself — owner review
decides, as with the other open PRs.

## Why centralize

The portfolio inventory behind this consolidation counts **113
repositories, 52 of them OCR-related**. OCR logic (engine wrappers,
Arabic correction, evaluation, document IO) was being copied between
consumers, so a fix in one copy silently diverged from the others.
`ocr-core` (public, MIT) is the one place that logic lives; every other
project becomes a *consumer* that pins a version and calls the contract
below. Nothing private moves here to make that happen (see
"Public/private boundary").

## The contract every consumer codes against

```python
from ocr_core import OCREngine, OCRResult, __version__
from ocr_core.engines.registry import get_engine, list_engines

engine = get_engine("waraqa")            # imports only that engine
result = engine.process_image("page.png")  # -> OCRResult, never raises
assert result.confidence == 0.0          # 0.0 = unknown, never invented
```

- `OCRResult` (`engines/base.py`, schema 1.0 in `docs/CONTRACT.md`) is
  the single result type: `text`, `engine`, `confidence`,
  `processing_time`, `error`, `pages`, `meta`. Failures are reported in
  `error`, not raised. The dataclass surface is pinned by the contract
  gate (`tests/test_contract.py` + golden signature); changing it needs
  a golden update and a major-version bump in the same PR.
- **Confidence policy:** `0.0` means *unknown*. Engines without a real
  score (Tesseract, Waraqa, Jina) must leave it at `0.0`; consumers must
  not treat unknown as low confidence, and ranking code (ensemble)
  keeps unknown-confidence engines in a separate tier.
- **Registry** (`engines/registry.py`): lazy registration of
  `tesseract`, `paddle`, `easyocr`, `ensemble`, `waraqa`, `jina`
  (aliases `paddleocr`, `easy-ocr`, `jina-vlm`). `list_engines()`
  returns JSON-friendly metadata and imports nothing;
  `list_engines(probe=True)` instantiates each engine and reports real
  availability; `get_engine(name, **kwargs)` imports only that engine's
  module. `get_engine("ensemble")` wires the concrete engines as
  members unless `engines={...}` overrides membership.
- Optional dependencies stay optional: each engine declares its pip
  extra (`tesseract`, `paddle`, `easyocr`, `jina`, …) in the registry
  metadata, and heavy imports happen inside engine methods, never at
  package import. `import ocr_core` pulls in no engine at all.

## Routing by page type

Routing is evidence-based, from the Phase 0 golden-core baseline
(`docs/phase0-baseline-waraqa-v1.md`, 20 pages / 8 strata / 8,148
reference words; reviewed subset is the trustworthy figure). Waraqa v1
is strong on Arabic prose (reviewed L1 WER 0.088) and collapses outside
it (table 0.467 reviewed; form, figure labels, two-column small print
and diacritized strata are far worse on provisional references). No
single engine covers every stratum, so the core routes by page type
instead of crowning one engine:

| Page type (stratum) | Primary | Fallback / complement | Notes |
|---|---|---|---|
| Arabic prose (`prose`) | `waraqa` | `ensemble` | Best measured engine; keep `meta.possibly_truncated` under review |
| Two-column small print (`two_column_small`) | layout split → `waraqa`/`paddle` per column | `tesseract` | Reading order is the failure mode, not glyphs; split before OCR |
| Diacritized text (`diacritized`) | `waraqa` | — | Measure at L0/L1 only; diacritics are content, not noise |
| Table (`table`) | structure-aware path (cells first, OCR per cell) | `jina` (HTML tables, GPU) | Never flatten a table to prose before scoring; `evaluate_table_cells` |
| Form (`form`) | field/cell segmentation → per-field engine | `paddle` | Field extraction lives in `postprocess.field_extractor` |
| Caption (`caption`) | `waraqa` or `paddle` | `ensemble` | Small type: upscale in preprocess first |
| Figure label (`figure_label`) | `paddle`/`easyocr` (detection + boxes) | `tesseract` psm 11 | Scattered labels need bounding boxes; page-level VLMs lose them |
| English / codes / doses (`english_codes_doses`) | `tesseract` (eng) or `paddle` | `ensemble` | Critical spans: `O2` ≠ `02`; score with `critical_span_accuracy`, L1 only |

`engines/router.py` (profile-based recommendation) and
`engines/ensemble.py` (run several, rank by confidence × length ×
validity, unknown tier separate) are the existing mechanisms; phase 2
wires the stratum table above into the router once the golden core is
fully human-reviewed, so routing thresholds are measured, not guessed.

## Lexicon and correction

- Correction assets already in the core: `postprocess.corrections_ar`
  (311 pairs), `postprocess` normalization / field extraction /
  deduplication, `rules` (Visual Evidence Charter, 18 rules) and
  `rtl_utils`. Consumers must not keep private forks of these.
- Correction policy: one visually-confusable letter substitution plus
  general-vocabulary protection; similarity-threshold-only correction
  was measured unsafe and is not used. Article stripping (`ال`) is
  opt-in only, never a default.
- Dictionary-derived lexicons are a *local correction reference only*:
  restricted dictionary data never enters this public repo or any PR
  against it (see boundary below). The unified lexicon/IO work in
  PR #94 is unmerged and is not part of phase 1.

## Document IO

- Input: page images via `process_image`; PDFs via per-engine
  `process_pdf` where supported (ensemble deliberately refuses PDFs —
  route them to a concrete engine). The unified pipeline
  (`ocr_core.pipeline`: preprocess → layout → recognition → synthesis →
  export) and the command system (`ocr_core.commands`, `ocr-core` CLI)
  are the batch/document paths.
- Output: `OCRResult` in-process; schema-1.0 JSON documents
  (`ocr_core.schemas.load_schema()`) for file exchange — including the
  licence firewall: GPL/AGPL or otherwise non-permissive engines
  participate only by emitting schema-1.0 JSON, never by being imported
  (`docs/CONTRACT.md`).
- Geometry: word boxes are `[x, y, w, h]` integer pixels, top-left
  origin; polygon/xyxy producers convert before emitting.

## Evaluation and the golden core

- `ocr_core.eval.harness` (Phase 0, stdlib-only) is the measurement
  contract: L0/L1/L2 normalization levels (L2 is search-only and is
  rejected for drug/dose and table scoring), WER/CER with S/D/I
  breakdown, critical-span accuracy, table-cell scoring, digit/hamza
  error classes, per-stratum micro-aggregation and bootstrap CIs.
  Exported from `ocr_core.eval` alongside the legacy
  `calculate_cer/calculate_wer/normalize_v1`, which stay for
  compatibility with earlier numbers — never mix the two normalization
  systems in one reported figure.
- The golden core is 20 pages across the 8 strata above. This repo
  carries **hashes only** (`docs/golden-core-20-manifest.json`); images
  and references live in a private repository. Only 6 of 20 references
  are human-reviewed/digital-text so far, so stratum figures outside
  the reviewed subset are divergence from provisional references, not
  absolute accuracy. Engine comparisons become decisive only after the
  remaining references are reviewed and locked.
- A green job is not evidence: verify produced artefacts and counts
  (a collector can succeed while emitting zero rows).

## Handwriting

- In the core today: `preprocess.word_detector` (ONNX / projection /
  heuristic detectors) and `preprocess.line_grouper` (RTL reading
  order), extra `word-detect`.
- Personal handwriting samples, correction patterns and clips are
  private data: they stay in their private repository; only synthetic
  fixtures may appear here. The handwriting consumer keeps its
  review/lock workflow and consumes detection/grouping from the core
  instead of forking it.

## Tables, forms, labels

These strata are where page-level engines fail first, so they get
structure-first paths rather than bigger models: detect cells/fields/
label boxes, OCR each region with the routed engine, reassemble with
geometry preserved, and score with the harness's table-cell and
critical-span metrics. `layout_analysis`, `regional` (selective
re-recognition by bbox) and `postprocess.field_extractor` are the
existing building blocks; Jina's HTML-table output is an optional
GPU path, not the default, and its weights licence (below) applies.

## Adapters — status

| Engine | Module | Status | Confidence | Licence boundary |
|---|---|---|---|---|
| Tesseract | `engines/tesseract.py` | in main | unknown (0.0) | Apache-2.0 binary |
| PaddleOCR | `engines/paddle.py` | in main | real | Apache-2.0, extra `paddle` (pinned `<3`) |
| EasyOCR | `engines/easyocr.py` | in main | real | Apache-2.0, extra `easyocr` |
| Ensemble | `engines/ensemble.py` | in main | winner's, never upgraded | MIT (this package) |
| Router | `engines/router.py` | in main | — | MIT; profile recommendations |
| Waraqa | `engines/waraqa.py` | **phase 1 (new)** | unknown (0.0) | Apache-2.0 external CLI (`WARAQA_BIN`/PATH); no weights bundled; empty/truncation flagged in `meta` |
| Jina (jina-ocr-v1) | `engines/jina_adapter.py` wrapping `engines/jina_vlm.py` | **phase 1 adapter (new)** | unknown (0.0) | Code MIT; **weights CC BY-NC 4.0** (non-commercial), GPU ~7 GB VRAM, Markdown out, no boxes |
| PaddleOCR-VL-1.8 | — | draft PRs #91/#93, unmerged | — | Not in phase 1; Arabic medical accuracy/CPU cost unproven |

## Public/private boundary

This repository is public and MIT. Therefore:

- No private data, ever, on any branch or draft PR (a draft PR in a
  public repo is public): no golden images/references (hashes only),
  no correction pairs from private books, no personal handwriting, no
  restricted dictionary content, no tokens or local paths.
- No model weights are bundled. External engines are reached across a
  process/file boundary (Waraqa CLI, schema-1.0 JSON) or downloaded by
  the user under their own licence (Jina CC BY-NC, Paddle/EasyOCR
  Apache-2.0). The registry metadata states each licence so consumers
  cannot miss it.
- Tests here use synthetic fixtures only (fake CLI script, stub VLM).

## Consumer migration

Phase 2 status, checked live 2026-12-25. Every consumer change below is
a draft/unmerged PR in that consumer's own repository; no consumer has
switched defaults yet, and no private data moved in any of them.
Private consumers are described generically here on purpose.

| Consumer | Phase 2 status (2026-12-25) | Next step |
|---|---|---|
| Clipboard / screenshot OCR tools | Critical privacy fixes merged (main `619037e`), then ocr-core integration **PR #2 merged** (main `b9cbb45`, 2026-12-25): consumes ocr-core pinned at `a2a3082` via `get_engine(...)`; suite 100 passed, 1 skipped locally | Prove equivalence on clipboard samples before deleting local wrappers; unknown confidence stays 0.0 in the UI |
| intelli-file-manager | Already consumes ocr-core in its OCR service with a graceful non-ocr-core fallback; **PR #126 merged (2026-12-25)**: unifies three conflicting pins on `a2a3082` (`requirements-ocr-core.txt`, `requirements-ocr.txt`, `setup.py`) plus registry wiring | Prove equivalence on intelli samples (gate doc); record engine + version in provenance per document; restricted sources stay private-indexed |
| omni-medical-suite | **Frozen** until RC Gate + CI Matrix are green; its own Waraqa adapter PR is open and unmerged there, and the core `waraqa` engine now supersedes it contractually | No migration while frozen; after the freeze lifts, close/replace that PR with a thin shim over `get_engine("waraqa")`, then delete duplicated paddle/easyocr/ensemble/router originals |
| Dictionary pipelines | Adapter PR #24 merged in the dictionary repository (2026-12-25): guarded ocr-core import, `run_ocr()` preferring the registry (default `ensemble`) with the existing local multi-engine as unchanged fallback, opt-in pinned requirements file; local engine and its `OCREngine` name untouched, no dictionary data touched | Prove equivalence on dictionary page samples (gate doc); then route book-page OCR through the adapter (`waraqa` via registry), score with `eval.harness` at L1; rename the local `OCREngine` with a compatibility alias in a later step |
| Handwriting (`arabic-handwriting-ocr-toolkit`) | PR #15 merged there (2026-12-25): `HandwritingEngine` (`handwriting-trocr`) implementing this contract around its existing TrOCR prediction, guarded import, `confidence=0.0`, explicit local `register()` only. **The core registry still has 6 engines and no handwriting/TrOCR engine** | Prove equivalence on handwriting clips (gate doc); consumers call the adapter (draft output for review/lock). A central handwriting engine enters the core only by separate owner decision, as generic code + synthetic tests, measured on the golden core; clips/patterns/weights never move |

Migration rule for every consumer: pin an ocr-core version, import the
contract surface above, delete the local copy in the same change, and
prove equivalence with the harness on that consumer's own (private)
samples before switching defaults. Until a consumer's adapter PR is
merged by the owner, the local path remains the default.

## Phase plan

1. **Phase 1 (this PR):** Phase 0 harness + docs, registry, Waraqa and
   Jina adapters, top-level contract exports, this architecture.
   `scripts/local_ci.sh` from the Phase 0 set is deliberately excluded
   (add/add conflict with PR #98).
2. Phase 2 (in progress): consumer adapters one at a time, as draft
   PRs in each consumer (status table above); stratum-aware routing in
   `router.py` once golden references are fully reviewed.
3. Later, each on measured evidence and owner review: unified
   lexicon/IO (PR #94), PaddleOCR-VL evaluation (PRs #91/#93), and
   retiring duplicated engines in consumers.
