# correction_log.md — Phase 3 correction log (Orthobullets Arabic OCR)

Every rule/fix applied to the text, with its evidence. New entries are
appended at the end with a date. Corrections that were REVERTED are kept
here with the reason (do not re-apply them).

## v2.3 — collapsed-glyph word fixes (2026-12-06)

Source: residual scan of the full run + context verification.
Self-test: 297/297 (v2.3 total; 173 v2.2 + 48 v2.3 + 18 v2.3b + 40 v2.3c
minus 1 removed + 2 updated).

### ؾ family (ؾ = U+063E, NOT U+06FE)
- اؾخسضام→الاستخدام (68), صعاؾت→صعوبات (14), الغؾم→الرسم (10),
  الغؾىم→الرسوم (5), ؾم→سم (32), اؾخلامت→الاستقامة (4), ؾيش→سلك (14),
  مدىؾب→مقطعي (12). Plus prefix form باؾخسضام→بالاستخدام (38, v2.3c).

### ؽ family (ؽ = U+063D, NOT U+060D — a separate glyph from mapped U+074D)
- بؽيل→بشكل (28), عأؽ→عظم (16), حؽىه→تشوه (11), الدؽىه→التشوه (5),
  الؽش→الرباط (11), الشباؽ→الشباك (10), الدؽش→التشريح (7),
  الظغؽ/الظوؽ→الضغط (9/3), فؽل→فشل (7), الؽعاع→الشعاع (4),
  حؽمل→تشمل (7). طوؽ→ضغط (9, NOT طول — vital-signs context).
- ؽي = شك bigram (figure labels): الؽيل→الشكل, الؽيلA/B/C→الشكلA/B/C,
  الؽيل63/49, وبؽيل→وبشكل (v2.3c, 22 occ total).
- هؽازت→هشاشة (11, v2.3c — the brief claimed 0 occ; it is attested).
- طغؽ→ضغط (3, v2.3c — transposed in extraction; "انخفاض ضغط الدم").
- فلؽ→فشل (4, v2.3c — CONTEXT-INFERRED, transposed; "57% فشل").
- الؽشاثذ→الرباطات (3, v2.3c — the ligaments).

### ؿ family (ؿ = U+063F, NOT U+06BF)
- باليؿبت→بالنسبة (18), الىؿىع→الكسور (28), مؿخلغ→مستقر (9),
  الؿيش→السلك (75), الؿاق→الساق (7), هؿغ→كسر (29), حؿم→جسم (25),
  بؿبب→بسبب (15), ؿني→قطني (16). Plus والؿيش→والسلك (3, v2.3c),
  هؿغاً→كسراً (2, v2.3c, tanwin suffix).

### غجبؽ family (collapsed «رتبط»)
- مغجبؽ→مرتبط (4), جغجبؽ→ترتبط (4), المغجبؽ→المرتبط (3, v2.3c —
  the brief claimed 0 occ; it is attested).

### ع؄ف family (؄ = U+0604; «عبر» confirmed by p282 line crop)
- الكع؄فية→الكعبرية (31), يع؄ف→يعبر (1), مع؄ف→معبر (2), ع؄ف→عبر (~472).
- v2.3c (input forms — see KEY LESSON below):
  ال؄فاڦʏ→البراغي (118), ال؄فڦʏ→البرغي (110), ʇعت؄ف→يعتبر (62),
  الك؄فى→الكبرى (50), Ȗعت؄ف→تعتبر (38), ʇُعت؄ف→يُعتبر (27),
  ب؄فڦʏ→ببرغي (27), الأك؄ف→الأكبر (24), لل؄فاڦʏ→للبراغي (14),
  لل؄فڦʏ→للبرغي (14), بال؄فڦʏ→بالبرغي (13), بال؄فاڦʏ→بالبراغي (12),
  ال؄فوتين→البروتين (10), ال؄فوتوكول→البروتوكول (9),
  الم؄فمج→المبرمج (9), ؄فاڦʏ→براغي (9), ال؄قل→البزل (7, joint
  aspiration), ال؄فزڎي→التنكسي (7, CONTEXT-INFERRED — degenerative),
  Ȗُعت؄ف→تُعتبر (6), ب؄فاڦʏ→ببراغي (6), ؄فڦʏ→برغي (5),
  الأ ك؄ف→الأكثر, أ ك؄ف→أكثر, ك؄ف السن→كبر السن, ال؄فا→البراغي (22).

### KEY LESSON (v2.3c) — match the INPUT token, not the output form
Rule 0 word fixes run BEFORE the substitute map (Rule 2). The map
creates output forms (ال؄فاةي, يعت؄ف) from input tokens (ال؄فاڦʏ,
ʇعت؄ف) AFTER Rule 0 has run — so fixes targeting the output forms
NEVER fire. The input tokens carry trailing substitute chars (ʏ/ʇ/Ȗ/ڦ)
that are \w and block the word boundary. Fixes must use the exact
input token (verified by code points against the cache).

### CORRECTION — «الإضافة» was WRONG (v2.3c)
The calibration fixes («ال؄فاڦ»→«الإضافة», 118 occ) and
(«ال؄فڦ»→«الإضافة», 110 occ) were REMOVED. The exact tokens occur
0 times in the cache. The real tokens are «ال؄فاڦʏ» (118) = البراغي
(the screws) and «ال؄فڦʏ» (110) = البرغي (the screw) — every sampled
context is screw/fixation related (plates, intramedullary, Kirschner
wire, headless screws). «الإضافة» fits none of them. The counts 118/110
in the old comments were the ʏ-form counts (the ʏ was stripped in
counting). Two self-tests updated accordingly (one removed, one now
expects the map-only result «ال؄فاة»).

### لعال / الخالل / فال
- لعال→لعلاج (6), «لعال ج»→«لعلاج», الخالل→خلال (10),
  الخاللي→الخلالي (10), الخاللية→الخلالية (8),
  «ان قالعي»→«انقلاعي», «ان قالعية»→«انقلاعية»,
  «بالع الج/بالع لاج/بالعًلج»→«بالعلاج», فال→فلا (11).
- Multi-word fixes («األ فال»→«الأطفال», «لعال ج»→«لعلاج») precede the
  single tokens («فال», «لعال») in the list.

### v2.3b — dictionary false negatives (20 fixes, ~1,392 occ)
The asymmetric dict rule rejects a swap when the ORIGINAL is in the
BASE dictionary — but these corrupted forms ARE in the base dict (the
frequency lists contain misspellings). Context-verified, added as
word fixes: عالج→علاج (588), عالجها→علاجها (109), عالجه→علاجه (100),
علاجي→علاجي (42), وعالج→وعلاج (37), أسالك→أسلاك (40),
اسالك→أسلاك (3, hamza dropped in extraction — target has hamza, a
deliberate normalisation: the dictionary variant is «اسلاك» without
hamza, but the book uses «أسلاك» throughout), سالمة→سلامة (71),
السالمة→السلامة (11), عالمة→علامة (146), العالمة→العلامة (11),
العلامات→العلامات (20, escapes), العالقة→العلاقة (46), عالقة→علاقة (37),
خاليا→خلايا (46, escapes), بدال→بدلا (76, escapes), الخالصة→الخلاصة (2),
خالصة→خلاصة (2), وعالمة→وعلامة (3), كعالمة→كعلامة (2).
- NOT fixed: «عالجة» — it matches inside «المُعالجة» (the damma ُ is not
  \w, so the boundary regex fires inside the word and would corrupt it
  to «المعلاجة»). The dict stage does not have this problem for «عالجة»
  (it is not in the accepted dict).

### Dictionary correction stage (Rule 7, v2.3)
- Loads dict_swap_v23.json `accepted` (772 pairs), minus the blocklist
  (10 entries incl. واال→والا). Applies 762 swaps as one token-based
  pass after the join rules (Rule 5) and before whitespace (Rule 6).
- Full-run result: 10,777 dict swaps applied across 2,848 pages.
- Reconciliation: 11,220 accepted occ − 356 blocklisted − 109 consumed
  by v2.3 word fixes = 10,755 expected; actual 10,777 (+22, contextual
  interactions — multi-word fixes and joins creating/destroying tokens;
  0.2%, not a bug).

### REVERTED / NOT APPLIED (do not re-add)
- «ؿىع»→«نوع» and «الىؿىع»→«النوع» (v2.3c, briefly added then
  REMOVED): «الىؿىع» is «الكسور» (fractures) per the verified v2.3 fix
  — the contexts fit الكسور/المفتوحة/المشتبه بها, and the self-test
  proved the conflict (الىؿىع normalises to الكسور). Bare «ؿىع» is
  ambiguous (نوع vs كسور) — left as a residual for visual check.
- البراغي/الترقوة/تتراوح/سترة/التروية/اختراق/المعترض/استرجاعية/فترة/
  الطويل/معترف — already correct in v2.2, not added.
- «عائق» is «عظم», «الشباب» is «الشباك», «حجم» is «جسم» — not added.
- الؽذف/الؽذ/الؽذفي, الخماؽ, ًغجبؽ, مؿخلص, «اال» — deferred (ambiguous).
- «المخ؄فية» (المخفية vs المختفية), «الؽذف» (الحذف?), «لغأؽ/الغأؽ»,
  «وخؽ», «ال٣ىؽ», «اللؽشة», «همؽ», bare «غجبؽ», «والؽشٍي»,
  «هؽازت» join-order issue — deferred, need the page image.
- «ال؄فا»→«البراغي» is applied (22 occ, truncated البراغي in screw
  contexts: الحاصرة/المقفلة/المقناة). «ال؄فوتين»→«البروتين» is a
  safety-net fix (input has only truncated «ال؄فوت» / «ال؄فوتوɠول»).

## Full-run results (v2.3 final)
- 2,848 pages, 4,762,970 chars, 10,777 dict swaps, 297/297 self-tests.
- Residual substitute chars: ؄ (U+0604) 300, ؽ (U+063D) 289,
  ؾ (U+063E) 528, ؿ (U+063F) 945 — total 2,040 corrupted-token
  occurrences (919 distinct), mostly table-cell fragments.
- NOTE: ؾ=U+063E, ؿ=U+063F, ؽ=U+063D in this text (NOT U+06FE/U+06BF/
  U+060D as labelled in early notes). The mapped ݍ is U+074D (→ل).
  The similar-looking glyphs are distinct code points — verify by
  code points, never by appearance.

## Selective OCR (109 low-text pages) — COMPLETE
- tesseract -l ara+eng --psm 6 (Phase 2 calibration choice).
- Raw OCR to ocr_low_text/page_NNNN.txt; appended to final_text under
  an [OCR] marker (searchable text only, with the CER caveat) when the
  page has <50 Arabic chars.
- **Result: 109/109 pages, 76,928 OCR chars, 109 appended** (verified:
  109 files in final_text contain the OCR section). Background process
  proc_c4a441e48e8e, completed 2026-12-06 ~07:10 UTC, exit 0.
- The low-text pages are mostly screenshots from the English
  Orthobullets site — the OCR is therefore mostly English (lecture
  titles, speaker names). Arabic figure-label mentions in OCR: 1 page.

## Visual verification (285-page sample, seed 20261206) — COMPLETE (v2.3)
- 6 slices, 285 pages (47+48+47+48+47+48). Slice 5 was split: the first
  attempt ended with no report; the retry covered 15 pages; the
  remaining 32 were completed as verification_slice_5b.json.
- **Overall (errors capped at word count): 20.7%** on 253 pages measured
  so far (15,751 / 76,122). Non-catastrophic pages (236, rate ≤50%):
  **15.3%** (10,754 / 70,409). Catastrophic pages (17, rate >50%):
  **87.5%** (4,997 / 5,713) — 7.5% of sampled words, mostly table/MCQ
  pages where the text layer is severely garbled.
- Zero-error pages: 8 (5, 359, 1381, 1469, 1894, 1910, 2103, 2494).
- The Phase 2 10% figure (10-page sample) is superseded by this
  253-page measurement. Verifiers counted missing spaces, word splits,
  and the «لا»→«ال» negation drop as word errors.
- Per-slice rates (raw): slice 1 32.6% (47 pp), slice 2 24.4% (48),
  slice 3 16.9% (47), slice 4 12.0% (48), slice 5 25.4% (47, merged
  15+32), slice 6 23.8% (48). Slice 1's raw rate includes 4 pages at
  139–153% (errors counted beyond word count — capped at 100% in the
  synthesis).
- **Final 285-page totals (v2.3 text, errors capped at word count):**
  overall **21.8%** (19,109 / 87,589); non-catastrophic 263 pp **15.5%**
  (12,315 / 79,535); catastrophic 22 pp **84.4%** (6,794 / 8,054).
  Zero-error pages: 8 (5, 359, 1381, 1469, 1894, 1910, 2103, 2494).
  Doubtful pages: 6 (318, 397, 409, 1469, 1861, 2827). Page 1469 is
  both zero-error by count and flagged doubtful (verifier unsure about
  a word). Catastrophic pages (22): slice 1: 242, 251, 403, 409;
  slice 2: 556, 581, 849, 855, 861, 942, 945; slice 3: 1005;
  slice 5: 2162, 2188, 2191, 2193, 2198; slice 6: 2529, 2536, 2607,
  2612, 2620. (Slice 4 had none >50%.)

## v2.4 feedback iteration (ONE iteration, from the verification)
- Three systematic, safely fixable patterns (all context-verified):
  1. **Negation-drop «ال»/«وال» + verb -> «لا»/«ولا» + verb** (473 occ):
     «ال» + a verb is never correct Arabic, so every occurrence is a
     dropped ل of «لا». 13 verbs (يوجد، توجد، يؤدي، يستطيع، يمكن،
     يكون، يزيد، يعاني، يحدث، يحسن، توفر، يحدد، يؤثر), standalone
     «ال» (431) + «وال» (42). «فال»+verb (1) already handled by v2.3
     «فال»->«فلا».
  2. **«التي» split «ال»/«وال» + ۘي/ۘܣ -> «التي»/«والتي»** (500 occ):
     «ال ۘي» 370, «وال ۘي» 76, «ال ۘܣ» 41, «وال ۘܣ» 13. Contexts
     confirm «التي» in all samples.
  3. **«اًل» prefix -> «الا» (Rule 0c)** (195 occ): the lam-alef
     ligature extracted as alef+tanwin+lam at token start; correct
     form is «الا» (article ال + word-initial ا). All sampled
     contexts are ال, never لا. NOTE: the replacement is «الا», NOT
     «ال» — «اًللتحام» -> «الالتحام» (the second ا is restored).
- **Boundary fix (critical):** multi-word fixes now require a LEFT
  boundary (?<!\w). Without it, «ال يوجد» matched inside «زال يعاني»
  (8 occ) and would corrupt «زال» to «زلا». The left boundary means
  prefixed forms (وال/بال/فال) need their own entries. Self-test
  includes the negative «زال يعاني» / «ما زال يعاني» (must stay).
- Self-test after v2.4: **315/315 passed** (297 v2.3 + 18 new).
- NOT fixed in this iteration (recorded as residuals): general «ال»+word
  join (6,107 occ — too broad, includes fragments and correct splits),
  detached final ي/ة (7,629 rough — over-counts legitimate ي), word+digit
  joins (20,613 rough — includes QID/OBQ codes), % displacement,
  non-Arabic substitute letters beyond the 5 known (כ/ܣ/Ȏ/...), 
  «النهائي»->«البدائي» (ن/ب confusion), word splits at ال/ب/ل prefixes.
- **Full-run v2.4 results:** 2,848 pages, 4,762,560 chars, 10,779 dict
  swaps, 319/319 self-tests, 40 s. Pattern counts confirm the fixes
  fired: «ال»+verb 431->0, «وال»+verb 41->0, «ال ۘي/ۘܣ» 500->0,
  «اًل» 195->0 (all forms incl. prefixed/mid-word); «لا»+verb 159->590,
  «التي» 1,151->1,562 (+89 «والتي» = 500); «زال يعاني» 8->8 (unchanged
  — the left boundary works). OCR re-appended after the re-run:
  109/109 pages, 76,928 chars. A backup of the v2.3 final_text is at
  /tmp/final_text_v23_backup (2,848 files); the v2.3 run summary is
  phase3_run_summary_v23.json.
- **Re-verification of affected pages:** page 2435 (most v2.4 fixes,
  18) checked visually against its image — «والالتحام الفقري»,
  «الالتحام بين الفقرات» and «الانزلاق الفقاري التنكسي» all confirmed
  correct in the image. Page 7 spot-checked (التي fixes). Remaining
  errors on those pages are the known residuals (word splits,
  diacritic fragments like «الانزًلق», «التنكس ي»).
- **Estimated v2.4 effect on the verification sample (pattern counts,
  NOT a visual re-measurement):** the three fix families remove
  ~1,168 word errors from the 19,109 counted on the 285-page sample
  (negation 473 + التي 500 + اًل 195), which would bring the overall
  rate from 21.8% to ~20.5% and the non-catastrophic rate from 15.5%
  to ~14.0%. This is an estimate — a full visual re-verification of
  the 285 pages was NOT done after v2.4 (only the 2 spot-checks above).

## Rescue — OCR of the 22 catastrophic pages (2026-12-06)

Owner decision 2026-12-06 10:34 («أنقذ الكارثية بـOCR أولاً ثم DOCX»).
The 22 pages had a destroyed PDF text layer (doubled/tripled letters,
§10 of error_taxonomy.md) that no rule could fix. Rescued by OCR
from the 300 dpi page images; `final_text/` replaced, originals
preserved in `final_text_destroyed/` (SHA-256 per page in
`replacement_manifest.json`). No DOCX built in this step.

- **Setting:** `tesseract -l ara+eng --psm 3 --dpi 300` + normalize.py
  v2.4. Calibrated on 3 pages (2162, 403, 251); psm 3 beats psm 6
  (completeness: 522–526 vs 459–462 words on p2162); ara+eng beats ara
  (Latin tokens: CSM, QID, "mm Hg", author names); psm 4 identical to
  psm 3 (dropped). Full calibration numbers + decision in
  `ocr_calib_rescue/calibration_manifest.json`. Run: 22/22 pages,
  378 s, `rescue_manifest.json`; raw OCR in `ocr_rescue_raw/`,
  normalized rescued text in `rescued_text/`. dict_swaps=0 on every
  page (OCR text does not trigger the dictionary swap).
- **Environment:** tesseract had vanished after a VM/rootfs rebuild
  (~07:43 wiped /usr); reinstalled from the apt cache (`dpkg -i`
  the 7 cached 5.3.4 debs) and re-verified before the run. Not in the
  system intent baseline — a future rebuild will wipe it again.
- **Verification (all 22 pages, visual, same Phase 3 counting
  method; raw data in `verification_rescue_batch_{A,B,C,D}.json`):**
  overall after **16.3%** (1,043 / 6,415) vs before **84.4%**
  (capped). No page still catastrophic. 12/22 below 15%.
  Per page (before → after): 242 100.0→13.5, 251 100.0→38.0,
  403 100.0→15.1, 409 100.0→36.2, 556 87.3→14.8, 581 84.7→32.5,
  849 89.9→17.7, 855 92.5→27.3, 861 86.5→13.6, 942 90.4→27.0,
  945 75.8→12.5, 1005 59.2→10.8, 2162 75.7→5.8, 2188 82.8→11.5,
  2191 78.7→10.0, 2193 73.3→13.4, 2198 72.9→23.8, 2529 81.3→17.8,
  2536 87.5→11.2, 2607 86.6→22.7, 2612 84.2→14.2, 2620 84.0→13.6.
  (Before rates are Phase 3 capped rates; after rates use the
  verifiers' recount denominators — see error_taxonomy.md §11 for
  the denominator caveat.)
- **Residual drivers:** dropped lines/captions (p942 67 missing,
  p849 41, p855 22); figure labels (p251 18/33, p409 12/16,
  p2607 8/8 missing); bullet-glyph noise (162 extras — removing them
  would give 13.7% overall); merged tokens (214, tanween gluing);
  percentage mangling (reversed ranges, % as digits); Latin garbles
  (author names, nerve codes, mm Hg, Arabic-Indic digits).
- **Files updated:** `page_metrics.csv` +22 rows (327 total);
  `ocr_training_pairs.jsonl` +204 `ocr_rescue` +98
  `ocr_rescue_missing` pairs (1,062 total); `error_taxonomy.md` §11.
- **Channel:** start message 99755; summary message **99756** (verified as
  latest in channel, 2026-12-06 08:08:39 UTC).
