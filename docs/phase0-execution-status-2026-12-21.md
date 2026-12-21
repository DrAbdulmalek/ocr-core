# Phase 0 execution review — 2026-12-21

This record reviews the owner-supplied staged plan against the live `ocr-core`
repository and open pull requests. It is an execution ledger, not a claim that
unavailable datasets or hardware benchmarks have been run.

## Decisions and evidence

| Plan item | Finding | Action in this PR | Evidence status |
|---|---|---|---|
| Unified measurement belt (L0/L1/L2, CER/WER, medication/dose, table cells) | The repository already has versioned normalization and CER/WER tooling (`scripts/golden_harness.py`, `src/ocr_core/eval`). PR #93 adds a broader local multi-engine harness with Arabic-normalized CER/WER, medication/dose phrase metrics, table-cell sequence similarity, layout metrics and resource reporting. | Do not duplicate it. Keep #93 stacked on #91 and require validation against the exact integrated head before use. | Partially Proven: source and PR metadata reviewed; current #93 head is not validated here. |
| Private exploratory 20-page golden set; hashes only in the public repository | No approved private 20-page source set was supplied in this task. The existing public synthetic golden suite is not a substitute for a human-reviewed real-page set. | Do not create, upload, or fabricate the private set. Keep images and references outside public GitHub; later publish only non-reversible aggregate evidence and hashes where appropriate. | BLOCKED: source pages and human-reviewed labels unavailable. |
| Local CI replacement while Actions are unavailable | Existing tests, contract guard and redacted secret scanner can be run locally. | Add `scripts/local_ci.sh`; it performs compile, secret, contract, pytest and Ruff gates. Dependency installation is opt-in. | Implemented in this PR; execution on the owner's Manjaro checkout remains pending. |
| Blank/truncated-page detection on the 109 rescue pages | No page images, page-level extracted text, or paired annotations for those 109 pages were present in the public main tree reviewed for this PR. A generic ink/text threshold without calibration could reject legitimate covers, separators, sparse forms or intentionally blank pages. | Do not add an uncalibrated production gate. Preserve this as a separately measured task requiring the private page set and explicit false-positive/false-negative criteria. | BLOCKED: required paired page evidence unavailable. |
| Hitti timing, Waraqa weights provenance, and feedback report corrections | `docs/ocr-feedback-hitti-2026-12-20.md` already records the 696/696 completion claim, shard-level timing summaries, output counts, and remaining blank/short pages. The raw per-page logs and Waraqa weight provenance were not independently available in this review. | Do not rewrite numerical claims without the raw logs and a verified source/license record for the weights. | Partially Proven: report exists; underlying evidence/provenance not independently verified. |

## Important live-state findings

- PR #91 (PaddleOCR-VL 1.8 adapter) is open and Draft. Its implementation is opt-in, requires local model directories, and does not establish real Arabic medical accuracy or offline isolation.
- PR #93 (multi-engine benchmark) is open and Draft, stacked on #91. Its previous CI evidence applies to an earlier head; the current head recorded in GitHub metadata has no current Actions result in the reviewed state. Do not treat the current head as CI-verified.
- PR #90 (Orthobullets dataset) is closed and unmerged according to its current PR metadata. Its description says the repository is public and the branch content was publicly reachable. Closing the PR does not establish rights to redistribute the source book, translation, images, crops or derived annotations. No dataset was copied or re-published by this PR.
- The current `main` dependency declaration for the legacy `paddle` and `all` extras uses `paddleocr>=2.7` without an upper bound. PR #91 proposes separate legacy 2.x and PaddleOCR-VL 3.8.x extras. This PR deliberately does not install or alter PaddleOCR dependencies; dependency pin changes require a separate compatibility review.
- The plan's stated GitHub Actions account limitation is treated as an owner-reported operational constraint, not independently verified from this repository snapshot.

## Local validation instructions

From a clean checkout, fetch the base branch and run:

```bash
git fetch origin main
scripts/local_ci.sh --base origin/main
```

If the required development dependencies are not installed, the explicit opt-in is:

```bash
scripts/local_ci.sh --base origin/main --install-deps
```

The optional install does not install PaddleOCR or download model weights. The gate
does not process clinical documents. A successful local run must be recorded with
the exact HEAD SHA, command, environment, and complete exit status in the PR before
it can substitute for unavailable Actions. A run on a different commit is not
evidence for the current PR head.

## Deferred stages and owner decisions

1. Do not run the 8 Hitti factor-isolation experiments, real-engine comparison,
   or the three-page PaddleOCR-VL smoke test until the page sample, hardware budget,
   exact engine/model versions, and numeric stop thresholds are recorded.
2. Do not promote dictionary repair automation. Keep suggestions auditable and
   require evidence/calibration; the reported ~23% precision is below the plan's
   proposed 70% automation gate.
3. Do not change handwriting dataset targets or run Gemini calibration against
   private pages without an explicit privacy-approved data path and owner review.
4. Do not close/archive HunyuanOCR #88, Chandra #66, Indra #65, Readiris #198,
   Xberg/OLMoCR #135, or alter JinaVLMEngine scope without the owner's explicit
   decision.
5. Do not merge WaraqaEngine, PR #91, PR #93, or any other PR as part of this
   execution. Waraqa model source/license provenance and exact-head validation
   remain prerequisites.
6. Treat the full 40–50-page golden expansion as a later owner-approved effort
   after the 20-page exploratory set and measurement protocol are proven.

## Safety and scope

- No changes to `main`; no merge, force-push, amend, reset or branch deletion.
- No medical pages, patient data, private corpus, model weights, credentials or
  personal paths are committed.
- No engine is selected or weighted automatically based on unvalidated scores.
- `confidence=0.0` remains unknown, not a fabricated confidence estimate.
