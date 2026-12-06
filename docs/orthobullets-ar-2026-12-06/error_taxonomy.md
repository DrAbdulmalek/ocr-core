# error_taxonomy.md — Orthobullets Arabic OCR error taxonomy (Phase 3)

Error types found in the book's text layer, with their cause and fix.
Counts are occurrences in the full 2,848-page run unless noted.

## 1. Lam-alef ligature transposition («لا» ↔ «ال») — DOMINANT
- The PDF extractor swaps «لا» (lam-alef) to «ال» (alef-lam) in ~62% of
  cases across 15 common words (4,932 wrong vs 3,028 correct).
  Example: خلال → خالل (70% wrong), العلاج → العالج, متلازمة → متلازمه.
- Frequency correction CANNOT fix it (the wrong form is more frequent).
- Fix: dictionary-based swap (Rule 7) — swap accepted only when the
  swapped form («لا») is in the merged dictionary (337,387 words) AND
  the original («ال») is NOT in the base dictionary (243,584).
  772 pairs accepted, 10,777 swaps applied in the full run.
- False negatives (original IS in the base dict — the frequency lists
  contain misspellings): 20 words fixed as v2.3b word fixes (~1,392 occ:
  عالج→علاج, عالمة→علامة, العالقة→العلاقة, خاليا→خلايا, بدال→بدلا...).
- Blocklist (correct words that look like swaps — do NOT fix):
  خالت, لعال, الخالل, تاال, بصالت, قالعي, بالدك, بالش, اال, واال.

## 2. «الم» ↔ «امل» transposition
- «الم» extracted as «امل» in 94% of cases (28,910 vs 1,941 correct).
- Fix: Rule 4 «امل»→«الم» (measured ≈95% precision on 100 samples).
  The correct «أمل» (hope) has a hamza and is unaffected.

## 3. Collapsed-glyph substitute characters (context-dependent)
Single Unicode code points that stand in for 1–2 Arabic letters, with
the mapping depending on the word. NO global 1:1 rule is possible.
- ؄ (U+0604, 1,574 occ): {ب, ث, ت, إض, ض, ر, ش} by word.
  Fixed: أكثر (؄=ث), الكعبرة/الكعبري (؄=ب), البراغي/البرغي (؄=ب, ڦʏ=غي),
  يعتبر/تعتبر (؄=ب), الكبرى/الأكبر (؄=ب), البروتين/البروتوكول (؄=ب),
  البزل (؄=ب, ق=ز), التنكسي (؄=ت, CONTEXT-INFERRED).
  Residual: 300 occ (mostly fragments + المخ؄فية ambiguous).
- ؽ (U+063D, ~435 occ): {ش, ط, ح, ئق} by word; ؽي = شك (الشكل/بشكل).
  Fixed: بشكل, عظم, تشوه, الرباط, الشباك, التشريح, الضغط, فشل, الشعاع,
  تشمل, الشكل + Figure A/B/C/63/49 labels, هشاشة, ضغط, فشل, الرباطات.
  Residual: 289 occ (mostly fragments).
  NOTE: U+063D is NOT the mapped U+074D (ݍ→ل). They look identical.
- ؾ (U+063E, ~655 occ): {ش, وب} by word. Fixed: الاستخدام, صعوبات,
  الرسم/الرسوم, سم, الاستقامة, سلك, مقطعي, بالاستخدام.
  Residual: 528 occ (mostly fragments/table cells).
- ؿ (U+063F, ~945 occ): {س, ن} by word. Fixed: بالنسبة, الكسور, مستقر,
  السلك, الساق, كسر, جسم, بسبب, قطني, والسلك, كسراً.
  Residual: 945 occ (mostly fragments/table cells).
- ݍ (U+074D, 8,779): → ل (global map, Rule 2). DONE.
- ؈ (U+0608, 5,951): → ي, with ؈ف→ير (except YF_WORDS: كيف/ضعيف/...).
- ɲ (U+0272, 2,260): → ن. Ȗ (U+0216, 2,089): → ت. ɠ (U+0260, 1,940): → ك.
- ݝ (U+075D, 1,150): ligature «لم» (not 1:1).
- Plus ~25 more mapped in Rule 2 (see SUBSTITUTE_MAP in normalize.py).

## 4. Presentation forms + tatweel (Unicode normalisation only)
- 560,038 presentation-form chars → NFKC. Tatweel 3,127 → removed.
- Extra spaces inside words ~2,900 (space before ة 689, before ا 2,232).

## 5. Split / joined words
- Words split across lines or with spurious spaces (e.g. «الأ ك؄ف» =
  الأكثر, «لعال ج» = لعلاج, «األ فال» = الأطفال).
- Fix: Rule 5 join rules + multi-word fixes (which must precede the
  single-token fixes in the list).
- Join-order caveat: a fix targeting a form created by the join (e.g.
  «هؽازت») never fires in Rule 0 (it runs before the join). Residual.

## 6. Word-fix boundary failures (v2.3c lesson)
- A Rule 0 fix must match the INPUT token exactly, including trailing
  substitute chars (ʏ/ʇ/Ȗ/ڦ are \w and block the boundary). Fixes
  targeting output forms created by Rule 2 (ال؄فاةي, يعت؄ف) never fire.
- Fixed by using input forms (ال؄فاڦʏ, ʇعت؄ف, Ȗعت؄ف).

## 7. Figure / table labels inside images (NOT in the text layer)
- Labels inside figures (e.g. «الشكل A», anatomical labels) are not in
  the text layer. The «الشكل A/B/C» labels were recovered where the
  extraction preserved them as «الؽيلA/B/C» (fixed to الشكلA/B/C).
- Remaining figure labels: preserved visually in the page renders; they
  will be embedded as images in the DOCX (Phase 4). Recorded as
  missing-from-text where they could not be OCR'd.
- Low-text pages (109, definition C): mostly screenshots from the
  English Orthobullets site — OCR'd with tesseract ara+eng psm 6 and
  appended under [OCR] for search; included as images in the DOCX.

## 8. Diacritic-boundary corruption (known caveat)
- «عالجة» is NOT fixed: it matches inside «المُعالجة» because the damma
  (ُ) is not \w, so the \w-boundary regex fires inside the word and
  would corrupt it to «المعلاجة». The dict stage does not have this
  problem («عالجة» is not in the accepted dict).

## 9. Unresolved / deferred (need the page image)
- المخ؄فية (المخفية vs المختفية), الؽذف/الؽذ/الؽذفي, الخماؽ, ًغجبؽ,
  مؿخلص, «اال», لغأؽ/الغأؽ, وخؽ, ال٣ىؽ, اللؽشة, همؽ, bare غجبؽ,
  والؽشٍي, هؽازت (join-order), ال؄فوت (truncated البروتين).
- Fragments: single-char tokens (ؾ, الؿ, ؿغ) and table-cell splinters
  (~2,040 corrupted-token occurrences total, 0.29% of words).

## Residual error (measured)
- Phase 2 visual check (10 pages): 345 errors / 3,195 words ≈ 10%
  (range 6–14%). The 0.70% automatic counter is a misleading lower
  bound — do NOT use it.
- Phase 3 visual verification (285-page sample, seed 20261206, v2.3
  text; errors capped at word count):
  - Overall: **21.8%** (19,109 / 87,589).
  - Non-catastrophic pages (263 pp, rate ≤50%): **15.5%** (12,315 / 79,535).
  - Catastrophic pages (22 pp, rate >50%): **84.4%** (6,794 / 8,054) —
    9.2% of the sampled words. Mostly table/MCQ-dense pages where the
    text layer is severely garbled, plus the doubled-letter garbling
    pages (2162/2188/2191). These need re-OCR or manual review
    (they are NOT fixed by rule correction).
  - Zero-error pages: 8 (5, 359, 1381, 1469, 1894, 1910, 2103, 2494).
  - Doubtful pages: 6 (318, 397, 409, 1469, 1861, 2827).
  - The Phase 2 10% figure was a small-sample (10 pp) estimate and is
    superseded by this 285-page measurement. The verifiers counted
    missing spaces, word splits, and the «لا»→«ال» negation drop as word
    errors (they change the word), which the Phase 2 count partly missed.
- v2.4 feedback iteration (negation 473 + التي 500 + اًل 195 = ~1,168
  word errors removed, by pattern count): estimated overall rate
  **~20.5%** and non-catastrophic **~14.0%** on the same sample.
  This is an ESTIMATE from pattern counts, not a visual re-measurement
  (only pages 2435 and 7 were spot-checked after v2.4).
- OCR rescue of the 22 catastrophic pages (2026-12-06, visual verification
  of all 22, same counting method): overall after **16.3%** (1,043 /
  6,415 recount words) vs **84.4%** before (capped, 6,794 / 8,054).
  No page is still catastrophic (worst p251 38.0%); 12/22 pages are
  below 15%, 10/22 above. Excluding the 162 spurious bullet-noise
  tokens (extras), the rate is **13.7%** (881 / 6,415). Denominator
  caveat: the verifiers' recount (6,415) is lower than Phase 3's
  (8,054) because they excluded some illegible figure-label and
  English-screenshot content; per-page rates are internally
  consistent. See §11.

## 10. NEW patterns found by the Phase 3 verification (not covered)
- **Lam-alef as «اًل»** (slice 6, dominant on normal pages): the ligature
  is extracted as alef+tanwin+lam («اًلالتحام», «اًلنزلاق») instead of
  «ال»/«لا». The dictionary-swap rule does not cover this surface form.
  Needs a new rule (اًل → ال/لا by dictionary, same as Rule 7).
- **«لا» → «ال» (negation dropped)** (all slices, pervasive): «لا يوجد»
  becomes «ال يوجد», «لا يمكن» → «ال يمكن». This is the ligature error
  in reverse (the ل of لا is dropped, leaving ال). Changes negation to
  the definite article — a meaning-changing error. The dict rule covers
  «ال»→«لا» swaps but NOT this «لا»→«ال» loss (the original «لا» is a
  correct word, so the asymmetric rule never fires on it). Needs a
  context rule (ال + verb at sentence start → لا + verb, verified
  against the image).
- **Missing spaces / word merges** (all slices, most common): words
  merged with numbers («الحرارة35.5», «العمر34», «الإجابة1:») and with
  each other. A join/space rule is needed (number–word boundary).
- **Word splits** (all slices): words split at a single letter or into
  fragments («المغناطيس ي», «البراغي الحا صر ة», «الظن ب ابي»,
  «علاجين م ئ كاف ت ين»). The join rules (Rule 5) cover some; the
  single-letter splits need a broader join.
- **Word-final ي/ة detached** («الأخمص ي», «الظنبوبي ة», «المقطع ي»,
  «التنكس ي»): the final letter is split off as a separate token.
- **Percent-sign displacement** (slice 2): % detaches from its number
  and attaches to a neighbouring word or drops («في85 من الحالات%»,
  «محلول0.45.» for «محلول 0.45%»). Worst on percentage-dense pages.
- **«التي» as «ال + fragment»** («ال ۘي», «ال ۚي», «ال ۘܣ»): the ي of
  التي is replaced by a substitute fragment. The word is split.
- **Non-Arabic substitute letters beyond the 5 known** (slice 4/5):
  כ (Hebrew kaf) for أ/ا, ܣ for ي, Ȏ for ب, ʋ, ȁ, ۜ fragments,
  private-use chars, replacement char �, ۚ for ن, ې, ୒, ݀, ؅, ܿ/ܷ/ࢮ.
  These need new 1:1 mappings (measured on word evidence, as in Rule 2).
- **«النهائي» → «البدائي»** (ن/ب confusion, slice 1): a letter
  confusion not covered by existing rules.
- **Doubled/tripled-letter garbling mode** (slice 5b, pp. 2162/2188/
  2191 and others): every word is mangled with repeated letters and
  wrong letters («المرضى»->«المرضههه», «المصابين»->«المصهههابغن»,
  «تبلغ»->«تباغ», «العمر»->«المللم», «عاماً»->«عاماج»,
  «استئصال»->«الاهههتئصهههال»). These pages are catastrophic (rate
  >50%) — the corruption is too random for a rule fix. They need
  re-OCR or manual review. Slice 5b found 5 catastrophic pages
  (2162, 2188, 2191, 2193, 2198); 22 catastrophic pages in total
  across the 285-page sample.

## 11. Catastrophic text-layer destruction → OCR rescue (2026-12-06)

The 22 catastrophic pages had a destroyed PDF text layer (doubled/
tripled letters, §10) that no rule could fix. They were rescued by
OCR from the 300 dpi page images and the rescued text replaced
`final_text/page_NNNN.txt`; the destroyed originals are preserved in
`final_text_destroyed/` (SHA-256 in `replacement_manifest.json`).

- **Setting (calibrated on 3 pages: 2162, 403, 251):**
  `tesseract -l ara+eng --psm 3 --dpi 300` + normalize.py v2.4.
  Calibration evidence in `ocr_calib_rescue/calibration_manifest.json`
  (decision record included).
  - psm 3 captures far more than psm 6 on p2162 (522–526 vs 459–462
    words of 576; psm 6 drops whole blocks: the الفحص السريري sentence,
    the الإجابات header). psm 4 output is IDENTICAL to psm 3 on all 3
    pages — redundant, dropped.
  - ara+eng is the only setting capturing ALL anchors on p2162 except
    الجواب 4 (Blizzard, Sung, Yoon, الإجابات, الفحص السريري, QID, CSM);
    ara alone garbles Latin tokens (CSM→"(/51©)", QID garbled,
    "mm Hg" garbled). Cost: ara+eng garbles a few Arabic words as
    Latin (GY for لأنه, Slee for مجال).
  - p403: ara+eng psm 3 reads the Arabic list perfectly AND the
    English title (Scapulothoracic Dissociation - Everything You Need
    To Know - Dr. Nabil Ebraheim) + folio 403.
  - p251: ara+eng psm 3 reads "mm Hg" correctly (units ~6–8×).
  - normalize v2.4 after OCR: only punctuation-attachment cleanup;
    dict_swaps=0 on all calibration OCR (no dictionary swap triggered).
  - `--dpi 300` is essential: the JPEGs carry (96,96) DPI metadata,
    not 300; without it tesseract assumes 96 DPI and degrades.
- **Environment lesson:** a VM/rootfs rebuild (~2026-12-06 07:43)
  wiped /usr including the tesseract install. Reinstalled from the
  apt cache (`dpkg -i` the 7 cached 5.3.4 debs: libtesseract5,
  tesseract-ocr, tesseract-ocr-ara/-eng/-osd, liblept5, libgif7).
  Tesseract is NOT in the system's recorded intent baseline, so a
  future rebuild will wipe it again — reinstall from the cache and
  check `which tesseract` before running OCR.
- **Results (visual verification of all 22 pages, same Phase 3
  counting method; per-page rates in `page_metrics.csv`, raw data in
  `verification_rescue_batch_{A,B,C,D}.json`):**
  - Overall after: **16.3%** (1,043 / 6,415); before 84.4% (capped).
    12/22 pages below 15%; 10/22 above (worst p251 38.0%, p409 36.2%,
    p581 32.5%). **No page is still catastrophic (>50%).**
  - Per-page after-rates: p242 13.5, p251 38.0, p403 15.1, p409 36.2,
    p556 14.8, p581 32.5, p849 17.7, p855 27.3, p861 13.6, p942 27.0,
    p945 12.5, p1005 10.8, p2162 5.8, p2188 11.5, p2191 10.0,
    p2193 13.4, p2198 23.8, p2529 17.8, p2536 11.2, p2607 22.7,
    p2612 14.2, p2620 13.6.
  - Error breakdown (1,043 total): wrong 399, missing 250, merged
    214, split 18, extra (spurious) 162.
- **Dominant residual failure modes after rescue:**
  - **Dropped lines/captions** (OCR segmentation): p942 lost 67 words
    (entire first line 23, Figure-A caption 15, question tail 23);
    p849 lost two whole lines (41 words); p855 lost the Figure-A
    caption tail (22 words).
  - **Figure labels (tiny/rotated text in diagrams):** p251 18/33
    figure-label words missing; p409 12/16; p2607 8/8; p581 caption
    strip 10/23 garbled. These live in the figure image, which the
    DOCX includes — the text loss is partly mitigated there.
  - **Bullet-glyph noise (extras, 162 total):** "•" OCR'd as ©/»/«/@/
    0/"/# — 28 on p2198, 29 on p581, 36 on p251, 17 on p409, 9 on
    p403. Removing these would bring the overall rate to 13.7% and
    push p403 (15.1%→~2.7%) and p2198 (23.8%→~11.7%) below 15%.
    NOT removed in this step (would invalidate the verification);
    recommended as a Phase 4 prep cleanup.
  - **Merged tokens (214):** tanween-ending words glue to the next
    word (مريضًا+عولجوا، سابقًا+لعملية) and option numbers glue to
    neighbours; parenthesised numbers glue (مريضا)5.5%(أظهرت).
  - **Percentage mangling:** ranges reversed (1-15% → "15-1/") and
    % read as digits (60%→9060, 75%→9675, 50%→9650) — worst on p855
    and p2536.
  - **Latin garbles persist:** author names (Giannoudis→"05",
    Pascarella→"|25"), nerve codes (5L→"SL", 4L→"AL", 1S→"15",
    S2→"52"), "mm Hg" units garbled as digit strings on p242
    (30700118/3070118/307770118/18), Arabic-Indic digits garbled
    (٦→1, ٥-٢١→11-0) on p2612, C7-T1→67-11/07-11 on p2620.
  - **"أفضل إجابة" green labels missing** on p855, p861, p942, p1005
    (and the green label on p1005 is the page's only 3 missing words).
- **Training pairs:** 204 `ocr_rescue` + 98 `ocr_rescue_missing`
  pairs appended to `ocr_training_pairs.jsonl` (total 1,062).
