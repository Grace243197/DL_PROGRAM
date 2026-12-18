<!-- ppt-master-schema: design-spec/v1 -->
# 2026 SET4750G Project Showcase - Design Spec

## I. Project Information

| Item | Value |
| --- | --- |
| Project Name | 2026 SET4750G Project Showcase |
| Canvas Format | PPT 16:9 (1280×720) |
| Page Count | 23 |
| Primary Language | en-US |
| Target Audience | SET4750G instructors and classmates: technically literate, familiar with basic deep learning, but new to our experiment and its evaluation argument. |
| Communication Intent | Report and account for a full course project: explain the research question and design, present the evidence honestly including negative results, and persuade the audience that evaluation protocol is the decisive design choice. Priority: core finding first, then mechanism and boundary evidence. |
| Desired Audience Outcome | The audience remembers one headline (0.998 familiar vs 0.268 unseen), understands why the split dominates model design, and can state what the study does and does not establish. |
| Core Message / Ask / Action | A fatigue classifier that looks near-perfect on familiar people collapses on unseen people; the protocol gap is the finding, and honest reporting of per-class recall, calibration and uncertainty matters more than another fusion trick. |
| Delivery Context | Live 20-minute course presentation with a presenter; slides projected, Q&A after. Speaker notes carry the spoken detail. |
| Artifact Afterlife | Archived course deliverable and reference for the final report; may be skimmed later without the presenter. |
| Reading Mode | balanced |
| Content Strategy | Balanced: reorganize the final report into a narrative arc, keep all quantitative claims exact, and cut repeated administrative detail. |
| Design Style | Narrative mode with an editorial data-investigation visual style: warm paper field, serif display titles, sans body, hairline rules, restrained vermilion accent, one dominant evidence object per page. |
| AI Image Acquisition Path | not applicable |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — proactive default; presenter-led 20-minute talk requires spoken detail |
| Custom Animations | disabled — workflow default |
| Narration Audio | disabled — workflow default |
| Created Date | 2026-12-18 |

## II. Canvas Specification

| Property | Value |
| --- | --- |
| Format | PPT 16:9 |
| Dimensions | 1280 × 720 |
| viewBox | `0 0 1280 720` |
| Margins | 64 px left/right, 52 px top, 46 px bottom |
| Content Area | 1152 × 622 px within the safe frame |

## III. Visual Theme

### Theme Style

- **Mode**: narrative
- **Visual style**: editorial
- **Theme**: An evidence-led magazine investigation: warm paper field, ink navy text, thin rules and column structure, serif titles against a clean sans body, one vermilion accent reserved for the decisive number or contradiction. A recurring motif of a thin vertical rule and small uppercase kicker marks each beat.
- **Tone**: Calm, precise, candid; tension comes from the data, not decorative drama.

### Color Scheme

| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #F7F5F0 | Warm paper field across content pages |
| Secondary background | #EFEBE2 | Quiet panels, table headers, tint bands |
| Primary | #12263A | Deep ink navy for titles, rules, primary geometry |
| Accent | #C8452C | Vermilion for the decisive number, critical contrast, key emphasis |
| Secondary accent | #1F7A7A | Teal for supporting data, positive effect, secondary marks |
| Body text | #1F2933 | Body copy on paper |
| Secondary text | #6B7280 | Captions, labels, secondary metadata |
| Divider | #D8D3C8 | Hairlines, column rules, grid lines |

### Theme motif

- A full-height hairline rule at the left margin of content pages, with an uppercase kicker above each title; vermilion appears no more than twice per page.

## IV. Typography System

### Font Plan

| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | Editorial serif, strong contrast | Georgia | Georgia | serif |
| Body | Neutral grotesque sans, light and regular | Segoe UI | Segoe UI | sans-serif |

- **Title stack**: Georgia, serif
- **Body stack**: Segoe UI, sans-serif
- **Data stack**: Consolas, monospace

### Font Size Hierarchy

| Purpose | Anchor Size (px) |
| --- | ---: |
| Body | 24 |
| Title | 42 |
| Subtitle | 30 |
| Lead | 28 |
| Kicker | 16 |
| Annotation | 18 |
| Footnote | 14 |
| Data | 56 |
| Display | 120 |
| Cover title | 96 |

## V. Layout Principles

### Deck-wide Direction

- **Hierarchy direction**: kicker → serif page title → one governing claim or evidence object → quiet source line. Eye lands first on the largest number or the strongest chart, then the title.
- **Composition tendency**: asymmetric editorial grids with a dominant evidence region and a narrower interpretation column; hairline rules divide zones instead of cards; full-width quiet pages at act openings and closings.
- **Cross-page continuity**: the left hairline rule, uppercase kicker, serif title baseline, page number at bottom right and consistent source footnote at bottom left recur; image pages share a thin caption rule.
- **Spacing posture**: structured but generous: 64 px outer margins, 28 px column gutters, 18–22 px block gaps, 1.45 body leading.
- **Spacing anchors**: page margin 64, block gap 20, column gutter 28, corner radius 0, body leading 1.45.

## VI. Icon Usage Specification

- **Primary bundled library**: none

| Icon Path | Suitable Scenarios |
| --- | --- |

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fig_architecture.png | 3789×2067 | 1.83 | System architecture: visual branch, prior branch, FiLM fusion and RF baseline | Diagram | Single dominant figure across the top content field, with the 2×2 grid as a compact legend below or beside | no-crop | user | Existing | Our own Figure 1 architecture diagram | none | P07 |
| fig_main_f1.png | 1892×1012 | 1.87 | Subject-disjoint Macro-F1 ranking of RF-Prior and four CNN cells | Chart | Wide evidence chart occupying the left 60% of the page, with two takeaway numbers in the right column | no-crop | user | Existing | Re-plotted from our main result table | none | P10 |
| fig_confusion.png | 4322×1889 | 2.29 | Confusion matrices for RF-Prior and CNN-GRU-Fusion | Chart | Wide two-panel figure on the left; three per-class recall values as text callouts on the right | no-crop | user | Existing | Our own Figure 2 confusion matrices | none | P11 |
| fig_protocol_gap.png | 3779×2007 | 1.88 | Paired subject-disjoint vs within-subject Macro-F1 bars | Chart | Large paired-bar figure left 62%; the +0.73 gap as an oversized accent numeral on the right | no-crop | user | Existing | Our own protocol-gap figure | none | P12 |
| fig_factor_effects.png | 1892×748 | 2.53 | Three paired 2×2 effects with seed SD | Chart | Wide dot-and-whisker strip centred across the page, three short reading notes beneath | no-crop | user | Existing | Re-plotted from paired seed-level effects table | none | P13 |
| fig_prior_groups.png | 1567×836 | 1.87 | Leave-one-group-out prior ablation losses | Chart | Left 58% chart; right column states ranking and the overlap caveat | no-crop | user | Existing | Our own Figure W15_1 prior groups | none | P14 |
| fig_corruption.png | 2580×1680 | 1.54 | Macro-F1 change under four visual corruptions for four cells | Chart | Centre-left chart; right column carries the mouth-mask prediction shift as a callout | no-crop | user | Existing | Our own W14 corruption delta chart | none | P15 |
| fig_fusion.png | 2085×898 | 2.32 | FiLM minus concat across five visual conditions | Chart | Wide chart across the middle; a blocking note on the clean-vs-blur reversal above | no-crop | user | Existing | Our own Figure W15_2 fusion chart | none | P16 |
| fig_calibration.png | 1782×830 | 2.15 | Reliability/calibration comparison and ECE before and after temperature scaling | Chart | Wide chart occupying the upper-left two-thirds; ECE range and error-cluster facts in the right column | no-crop | user | Existing | Our own Figure W15_3 calibration chart | none | P17 |
| fig_cam_grid.png | 1459×648 | 2.25 | Grad-CAM mean maps by label and frame block | Chart | Top half of the page, full width, with a caption rule and the 15/27 agreement note | no-crop | user | Existing | Our own W16_cam_grid figure | none | P18 |
| fig_mask_controls.png | 1614×497 | 3.25 | Excess confidence drop of eye/mouth masks over equal-area controls | Chart | Bottom half of the page, full width, with the two excess values annotated in the right margin | no-crop | user | Existing | Our own W16_mask_controls figure | none | P18 |
| fig_external.png | 2087×774 | 2.70 | NTHU-DDD frame probe and UTA controls | Chart | Left half of a two-chart page; caption above it names the 4-person binary frame setting | no-crop | user | Existing | Our own Figure W16_5 external probe chart | none | P19 |
| fig_loso.png | 2096×774 | 2.71 | UTA 60-fold LOSO distribution for RF and visual linear probe | Chart | Right half of a two-chart page | no-crop | user | Existing | Our own Figure W16_6 UTA LOSO chart | none | P19 |
| fig_efficiency.png | 1827×711 | 2.57 | Latency per inference path for four trained models | Chart | Upper-left wide chart; the 5-second window floor as a large callout in the right column | no-crop | user | Existing | Our own W16_inference_time chart | none | P20 |
| fig_demo_frame.png | 640×480 | 1.33 | One frame of the recorded 30-second demo clip | Photograph | Small framed inset at the lower right, below the latency takeaway | no-crop | user | Existing | Our own demo_overlay recording | none | P20 |

## IX. Content Outline

#### Slide 01 - The 99% illusion

- **Audience move**: From expecting another fatigue-detection model talk → curious about a hidden measurement problem.
- **Relationships**: Two scores from the same four models under two protocols: 0.998 familiar vs 0.268 unseen; contrast.
- **Composition**: Dark ink field; oversized serif title left; thin vermilion rule; two hero numerals echo the protocol contrast.
- **Title**: The 99% Illusion
- **Core message**: Four small fatigue models score 0.998 when they know the driver — and 0.268 when they do not.
- **Content**: Kicker: SET4750G · Undergraduate Deep Learning · Project Showcase. Title: The 99% Illusion. Subtitle: What vision-based fatigue detection really learns about a new driver. Authors: Yutong Mao · Yiqi Cai · 18 December 2026. Hook numerals: 0.998 familiar people / 0.268 unseen people.

#### Slide 02 - Five acts, one question

- **Audience move**: From the cover hook → knowing the route and time budget of the next 20 minutes.
- **Relationships**: Five acts in order, each pointing to its page range and a time budget; the budgets sum to 20 minutes.
- **Composition**: Vertical numbered roadmap on the left, tinted pacing panel on the right; hairlines separate the five acts.
- **Title**: Five acts, one question
- **Core message**: The talk moves from the 99% hook through a fair test and its verdict to deeper probes, then closes with an evidence ledger.
- **Content**: 01 The Hook: why a 99% score can be an illusion, pages 03–05, 3 min. 02 The Fair Test: dataset, 2×2 design, two splits, metrics, pages 06–09, 5 min. 03 The Verdict: unseen people, alert collapse, the 0.73 gap, pages 10–13, 5 min. 04 The Probes: ablations, robustness, calibration, attribution, external, pages 14–20, 5 min. 05 The Takeaway: evidence ledger, limits, three habits, pages 21–23, 2 min.

#### Slide 03 - What does a near-perfect score measure?

- **Audience move**: From trusting headline accuracy → recognizing that same-person and adjacent-frame leakage inflate scores.
- **Relationships**: Reported literature claim (99%+) contrasted with two hidden evaluation shortcuts; leads to the missing new-driver test.
- **Composition**: Editorial two-column spread: oversized "99%" pull numeral on the left, two short evidence columns on the right, takeaway line across the bottom.
- **Title**: What does a near-perfect score measure?
- **Core message**: Headline fatigue accuracies are usually measured on the same people and adjacent frames the model trained on.
- **Content**: Literature reports above 99% on NTHU-DDD and YawDD. Shortcut 1: subject-dependent splits put the same driver in train and test. Shortcut 2: frame-level evaluation places near-duplicate frames on both sides. The missing test is a person the model has never seen.

#### Slide 04 - Four lines of work, one missing test

- **Audience move**: From the general leakage worry → knowing where this study sits against four lines of research.
- **Relationships**: Four research lines in parallel — classical indicators, single-frame CNN, temporal/lightweight models, and our evaluation-audit position; a closing positioning statement contrasts state-of-the-art chasing with the missing new-driver test.
- **Composition**: 2×2 editorial matrix with hairlines under each research line; a tinted positioning bar spans the bottom.
- **Title**: Four lines of work, one missing test
- **Core message**: Prior lines optimize indicators, single-frame accuracy or temporal models; our contribution is a controlled evaluation audit on unseen drivers.
- **Content**: Classical facial indicators: EAR, MAR, PERCLOS; interpretable geometry and thresholds, sensitive to light, angle and hand-set cutoffs. Single-frame CNN/attention: 99%+ reported accuracy, often subject-dependent and frame-level with the same driver leaking across splits. Temporal and lightweight models: GRU, graph, Transformer; model dynamics but larger or slower and often validated within one dataset and one protocol. This study: same frozen features, controlled 2×2 head design, two splits, tested on unseen people, plus recall, calibration and attribution. Survey context: Ajayi et al. 2025 report 19.2% explainability and 12.8% personalization; Hassan et al. 2026 report lower subject-independent scores. Positioning: not a new state-of-the-art detector, an audit of what survives on new drivers.

#### Slide 05 - The question we asked

- **Audience move**: From vague unease → a clear research question and three pre-registered hypotheses.
- **Relationships**: One governing question branches into H1 temporal effect, H2 prior effect and mechanism, H3 protocol gap.
- **Composition**: Large question spanning the top; three hypothesis columns below separated by hairline rules, each with an H-label.
- **Title**: Can a lightweight model recognize fatigue in a person it has never seen?
- **Core message**: We fixed three hypotheses before looking at the main comparison.
- **Content**: H1: a causal GRU beats frame pooling on unseen people, by less than within-subject studies suggest. H2: facial priors improve robustness, and the gate should rely more on priors when vision degrades. H3: every variant scores far higher within-subject; that gap is a result, not a footnote.

### Part 2: The Fair Test

#### Slide 06 - A 5-second question from UTA-RLDD

- **Audience move**: From abstract task → understanding the unit of prediction, its inputs and its inventory.
- **Relationships**: Video → 5-s windows → 16 aligned face crops + 34 window priors → three-class label; dataset totals sit above.
- **Composition**: Horizontal four-step pipeline strip in the middle; a dataset fact rail across the bottom in four equal cells.
- **Title**: A 5-second question from UTA-RLDD
- **Core message**: Each prediction is a 5-second window represented by 16 face crops and 34 interpretable facial priors.
- **Content**: UTA-RLDD: 60 drivers, 182 real driving videos, labels alert / low-vigilant / drowsy. Cut into non-overlapping 5-s windows; 16 frames sampled; MediaPipe Face Mesh crop and align to 160×160. Keep a window if at least 12 of 16 frames detect a face: 22,553 accepted, 76 excluded. 34 priors: EAR, MAR, ECR, blink/yawn counts, head pose pitch/yaw/roll, detection failure rate. Class counts: 7,459 / 7,525 / 7,569.

#### Slide 07 - Two branches, four cells, one honest baseline

- **Audience move**: From black box → seeing exactly what is frozen, what varies, and what the simplest baseline is.
- **Relationships**: Frozen visual branch and prior branch feed a 2×2 grid of temporal × prior-injection cells; RF-Prior runs in parallel on priors only.
- **Composition**: Architecture figure dominant upper-left; compact 2×2 matrix and RF card stacked in the right column; one-line parameter note below.
- **Title**: Two branches, four cells, one honest baseline
- **Core message**: We froze the encoder, cached features once, and varied only temporal modeling and prior injection.
- **Content**: Frozen ImageNet MobileNetV3-Small: 16 × 576-d frame features per window, cached once (about 415 MB). Temporal branch: masked frame mean vs single-layer causal GRU (hidden 128). Prior branch: 34-d vector → MLP → sigmoid gate; modulated h' = gate ⊙ h; classifier reads [h; p; h']. 2×2 cells: CNN-Frame, CNN-Frame-Prior, CNN-GRU, CNN-GRU-Fusion. RF-Prior baseline: 300-tree random forest on the same 34 priors. Total parameters 1.00M–1.25M; shared frozen encoder 927,008.
- **Images**: fig_architecture.png — architecture figure as the dominant evidence object.

#### Slide 08 - Two exams: same people or new people?

- **Audience move**: From one train/test split → understanding why the split is the treatment variable.
- **Relationships**: Same windows and features under two protocols: subject-disjoint 42/9/9 vs within-subject 70/15/15 per subject-label group; only sharing changes.
- **Composition**: Symmetric two-panel comparison with a central dividing rule; top panel labels the exam, bottom line carries the single changed factor.
- **Title**: Two exams: same people or new people?
- **Core message**: Changing who appears in the test set is the one intervention that separates the two protocols.
- **Content**: Primary subject-disjoint split: 42 train / 9 validation / 9 test subjects, seed 20261105; no person crosses a boundary; test 3,323 windows from 9 unseen people. Within-subject contrast: per (subject, label) shuffle windows 70/15/15; all 60 people in every split; test 3,378 windows. Same encoder, cached features and recipe; only subject overlap changes. Model selection uses 5-fold subject-level CV on the 42 training subjects; the 9-person validation is too small to select.

#### Slide 09 - How we keep ourselves honest

- **Audience move**: From trusting one number → knowing the metric stack, uncertainty method and pre-registration rules.
- **Relationships**: Primary metric leads; per-class and ordinal metrics support it; bootstrap uncertainty and calibration qualify it.
- **Composition**: Three-column metric ledger with hairline dividers; a bottom caveat band carries the exploratory-split disclosure.
- **Title**: How we keep ourselves honest
- **Core message**: We report balanced class performance, ordinal error, subject-level uncertainty and calibration rather than accuracy alone.
- **Content**: Primary metric: window-level Macro-F1, three class F1s averaged equally. Supporting: per-class recall, balanced accuracy, quadratic weighted kappa (QWK). Video-level aggregation: mean probability and majority vote. Subject-level bootstrap 95% CI: 1,000 resamples of whole people. Calibration: 10-bin ECE, Brier, NLL; temperature scaling fitted on validation. Fixed recipe before test; subject-disjoint test has been evaluated repeatedly, so results are labelled exploratory.

### Part 3: The Verdict

#### Slide 10 - On unseen people, the simplest model wins

- **Audience move**: From expecting the deep model to win → seeing the prior-only forest beat all four CNN cells.
- **Relationships**: Ranked five-model comparison on the subject-disjoint test: RF highest, four CNNs clustered low, majority-class floor below.
- **Composition**: Wide evidence chart on the left; right column holds the two key values (0.453 vs 0.268) and the QWK note.
- **Title**: On unseen people, the simplest model wins
- **Core message**: RF-Prior scores 0.453 Macro-F1; the best frozen CNN reaches 0.268, and all CNN QWK values are negative.
- **Content**: RF-Prior 0.453 ± 0.003 (subject bootstrap 95% CI 0.365–0.541). CNN-GRU-Fusion 0.268 ± 0.021; CNN-GRU 0.253; CNN-Frame-Prior 0.253; CNN-Frame 0.232 ± 0.015. Majority-class floor 0.167. Video-level aggregation does not close the gap: 0.224–0.277 for CNNs vs 0.526 for RF. Every CNN has negative QWK.
- **Images**: fig_main_f1.png — ranked subject-disjoint Macro-F1 bar chart.

#### Slide 11 - When wrong, the CNNs mostly miss “alert”

- **Audience move**: From aggregate score → seeing the specific collapse of alert recall and where those windows go.
- **Relationships**: True class to predicted class in two confusion matrices; three per-class recall numbers contrast RF vs CNNs.
- **Composition**: Confusion-matrix figure left 60%; three large recall callouts stacked right with labels Alert / Low-vigilant / Drowsy.
- **Title**: When wrong, the CNNs mostly miss “alert”
- **Core message**: The CNNs recall only 0.079–0.210 of alert windows, folding them into low-vigilant and drowsy predictions.
- **Content**: Alert recall: RF 0.452 vs CNN 0.079–0.210. Drowsy recall: RF 0.567 vs CNN 0.213–0.371. Low-vigilant recall: the two GRU cells bracket RF. Confusion matrices for RF-Prior and the best CNN cell (CNN-GRU-Fusion), 3-seed means, row-normalized.
- **Images**: fig_confusion.png — two-panel confusion matrices.

#### Slide 12 - The same models, the same windows, a 0.73 gap

- **Audience move**: From “the models are weak” → “the protocol creates the score” — the central turn of the talk.
- **Relationships**: Paired subject-disjoint vs within-subject scores for each model; the gap is the contrast.
- **Composition**: Large paired-bar figure left 62%; oversized accent “+0.73” numeral on the right with two reading lines under it.
- **Title**: The same models, the same windows, a 0.73 gap
- **Core message**: Sharing people across splits lifts the four CNNs from 0.232–0.268 to 0.997–0.998; the protocol gap is the headline.
- **Content**: RF-Prior 0.453 → 0.816 (+0.363). CNN-Frame 0.232 → 0.9973 (+0.765); CNN-Frame-Prior 0.253 → 0.9972 (+0.744); CNN-GRU 0.253 → 0.9982 (+0.745); CNN-GRU-Fusion 0.268 → 0.9981 (+0.730). Same window inventory and cached features; test sets differ slightly (3,323 vs 3,378 windows). A 99% score on familiar people is not a new-driver result.
- **Images**: fig_protocol_gap.png — paired protocol bars.

#### Slide 13 - The two design choices move scores by hundredths

- **Audience move**: From expecting clever fusion to matter → realizing split and representation dominate head design.
- **Relationships**: Three paired seed-level effects with variability; temporal positive for all seeds; prior mixed; interaction unclear; contrast with the tenths-scale protocol gap.
- **Composition**: Wide dot-and-whisker strip across the middle; three short reading notes below aligned to each effect; contrast band at the bottom.
- **Title**: The two design choices move scores by hundredths
- **Core message**: Temporal modeling adds +0.018 and prior injection is indistinguishable from seed noise; neither approaches the protocol gap.
- **Content**: Temporal (GRU − Frame): +0.0180 ± 0.0111, all three seeds positive — weak support for H1. Prior (Prior − None): +0.0180 ± 0.0250, seed 42 negative — H2 not established. Interaction: −0.0049 ± 0.0225. Within-subject effects are near zero because the cells saturate. Honest reading: choices inside the head move Macro-F1 by hundredths; removing subject overlap moves it by tenths.
- **Images**: fig_factor_effects.png — paired 2×2 effects with seed SD.

### Part 4: What the Probes Reveal

#### Slide 14 - Head pose and mouth carry the prior signal

- **Audience move**: From “priors help” → knowing which prior groups matter and why that is not physiological proof.
- **Relationships**: Leave-one-group-out Macro-F1 loss ranked: head pose > mouth > eye; event features add little; groups overlap.
- **Composition**: Left 58% chart; right column ranks the three losses as serif figures and ends with the feature-overlap caveat.
- **Title**: Head pose and mouth carry the prior signal
- **Core message**: Removing head pose or mouth geometry hurts RF most, but the groups overlap and pose is 18 of 34 features.
- **Content**: Head pose removal −0.0425 Macro-F1; mouth geometry −0.0286; eye measurements −0.0081. Event features alone reach 0.4132 and removing them costs only 0.0047. Head pose holds 18 of 34 features, so the ablation cannot establish physiological importance per feature.
- **Images**: fig_prior_groups.png — leave-one-group-out prior ablation.

#### Slide 15 - Corruption shifts predictions more than accuracy

- **Audience move**: From expecting a robustness story → seeing counter-intuitive score changes and no consistent augmentation gain.
- **Relationships**: Four corruption conditions compared with each cell’s clean score; matched augmentation and prior-ablation results qualify the reading.
- **Composition**: Chart centre-left; right column carries the mouth-mask prediction-share callout; a bottom takeaway line separates accuracy from class mix.
- **Title**: Corruption shifts predictions more than accuracy
- **Core message**: Low light and eye masks raised Macro-F1 by changing the predicted class mix, not by making the models robust.
- **Content**: Five deterministic conditions on aligned crops; priors kept clean; 12 clean-trained checkpoints × 5 = 60 evaluations. Low light raised mean Macro-F1 by 0.040–0.081 across the four CNNs; eye mask by +0.013 to +0.091. With a mouth mask, plain GRU assigned 83.0% of windows to low-vigilant (true share 33.5%); matched training lowered this to 26.0% but clean Macro-F1 fell 0.268 → 0.245 for the prior GRU. Prior-ablation sensitivity ranged −0.020 to +0.028: no consistent support for H2.
- **Images**: fig_corruption.png — corruption delta by cell and condition.

#### Slide 16 - Fusion is a trade-off, not a winner

- **Audience move**: From “FiLM is the better fusion” → seeing the ranking reverse under blur and most masks.
- **Relationships**: FiLM minus concatenation across five visual conditions for frame and GRU cells; sign reversal is the contrast.
- **Composition**: Wide chart across the middle; a short blocking statement above names the clean-vs-blur reversal; caveat footnote below.
- **Title**: Fusion is a trade-off, not a winner
- **Core message**: FiLM leads on clean and dark inputs, concatenation leads under Gaussian blur and most fixed masks.
- **Content**: Clean inputs: FiLM leads by +0.0185 (frame) and +0.0223 (GRU). Gaussian blur: GRU reverses to −0.059 (all three seeds favour concat). Fixed masks: concat leads in most conditions. FiLM adds parameters and a modulated feature vector, so the difference cannot be attributed to the gate alone.
- **Images**: fig_fusion.png — FiLM minus concat by condition.

#### Slide 17 - Confident, clustered errors — and a calibration fix

- **Audience move**: From accepting model probabilities → seeing severe overconfidence and subject-clustered failure, plus what temperature scaling can and cannot fix.
- **Relationships**: Confidence vs accuracy and ECE before/after scaling; error counts contrast RF vs GRU; shared errors cluster on alert windows.
- **Composition**: Calibration chart left 58%; right column carries ECE range before/after, the 1,839 vs 37 confident-error contrast, and the 482/1,099 shared alert-window fact.
- **Title**: Confident, clustered errors — and a calibration fix
- **Core message**: The CNNs average 0.84–0.92 confidence at 0.23–0.26 accuracy; temperature scaling cuts ECE fivefold without changing any prediction.
- **Content**: CNN mean confidence 0.84–0.92 vs accuracy 0.23–0.26; ECE 0.582–0.658 vs RF 0.098. Temperature scaling fitted on 9 validation subjects lowers ECE to 0.138–0.167; predicted labels and accuracy unchanged. GRU with priors made more errors than RF for 8 of 9 people (subject 54 exception: 278 vs 301 of 389); 1,839 GRU errors had confidence ≥0.90 vs 37 for RF. Five individual fits missed 1,007 windows in common, including 482 of 1,099 alert windows.
- **Images**: fig_calibration.png — calibration and temperature scaling.

#### Slide 18 - What is the model looking at? Not a stable face region

- **Audience move**: From expecting an interpretability answer → accepting that Grad-CAM and equal-area occlusion show no stable region.
- **Relationships**: Grad-CAM across three seeds on top; paired eye/mouth mask excess over equal-area translated controls below; both point to no consistent location.
- **Composition**: Two stacked full-width chart bands with a hairline between; each has a short caption and a key value in the right margin.
- **Title**: What is the model looking at? Not a stable face region
- **Core message**: Three seeds agree on only 15 of 27 windows, and after equal-area controls neither eyes nor mouth cause a consistent excess drop.
- **Content**: Grad-CAM: 27 windows × 3 seeds on the GRU with priors; predicted class agreed in 15/27; maps are 5×5 and descriptive. Paired mask test: 27 × 3 × 2 × 6 = 972 evaluations comparing target mask with five equal-area translations. Eye excess +3.19 pp (4/9 people positive); mouth excess −7.43 pp (2/9 positive). Both fixed masks reduced confidence on average, but no region consistently dominates.
- **Images**: fig_cam_grid.png — Grad-CAM grid; fig_mask_controls.png — equal-area mask controls.

#### Slide 19 - No external miracle: NTHU and 60-fold LOSO

- **Audience move**: From hoping another dataset fixes it → seeing the ranking hold and per-person variance is large.
- **Relationships**: External NTHU frame probe and UTA controls on the left; internal 60-fold LOSO on the right; both preserve RF-over-visual ranking.
- **Composition**: Two equal chart panels side by side with vertical hairline; a bottom caution line names what the NTHU probe is not.
- **Title**: No external miracle: NTHU and 60-fold LOSO
- **Core message**: A four-person NTHU frame probe scores 0.481, and 60-fold LOSO on UTA preserves RF 0.451 vs visual linear probe 0.326 with per-subject SD 0.15–0.17.
- **Content**: NTHU-DDD Kaggle frame mirror: 4 subjects, 18,000 frames, 17,826 analysed; binary alert vs drowsy; LOSO probe refitted within NTHU. Macro-F1 0.481 (95% CI 0.410–0.535); AUC 0.540; alert recall 0.835; drowsy recall 0.225. UTA frame controls: visual 0.468 / 0.438; RF 0.604 / 0.557. UTA 60-fold LOSO: RF-Prior 0.451 (0.414–0.485) vs visual linear probe 0.326 (0.281–0.369); per-subject SD 0.146–0.168. The NTHU probe is not zero-shot transfer of the temporal model.
- **Images**: fig_external.png — NTHU external probe; fig_loso.png — UTA LOSO check.

#### Slide 20 - Small, fast, and only a prototype

- **Audience move**: From “could this ship?” → seeing efficiency against the 5-s window latency floor and unmeasured camera path.
- **Relationships**: Model size and forward/replay latency per path; the 5-second window is the lower bound; demo frame is an illustration, not a latency measurement.
- **Composition**: Latency chart upper-left; right column carries the 5-second callout and unresolved camera-path note; framed demo still lower-right.
- **Title**: Small, fast, and only a prototype
- **Core message**: The models are small and fast on prepared windows, but a 5-second window and unmeasured capture path keep this a research prototype.
- **Content**: Parameters 1.00M–1.25M; shared frozen encoder 927,008. GPU forward 4.12–5.73 ms; CPU forward 18.65–20.55 ms; GPU replay from saved crops 14.93–18.19 ms (55–67 windows/s). Face/landmark/prior extraction on already-cropped CPU inputs 94.73 ms/window (P95 97.45 ms). Neither timing includes live capture, video decode, or waiting for a complete 5-s window. Demo: 30-s recorded fallback clip; real-time script reads camera or video.
- **Images**: fig_efficiency.png — latency chart; fig_demo_frame.png — recorded demo frame.

#### Slide 21 - Five questions, one evidence ledger

- **Audience move**: From a list of separate results → a compact verdict on each hypothesis and comparison.
- **Relationships**: Five questions mapped to their evidence and a verdict: H1 weak support, H2 not established, H3 strongly supported, RF wins on unseen, external validity weak/limited.
- **Composition**: Full-width three-column ledger with hairlines between rows; the verdict column carries teal or vermilion emphasis.
- **Title**: Five questions, one evidence ledger
- **Core message**: H3 is strongly supported; H1 is weak, H2 is not established, RF beats the CNNs on unseen people, and external validity remains limited.
- **Content**: H1 temporal effect: +0.0180 ± 0.0111, all three seeds positive → weak support. H2 prior effect: +0.0180 ± 0.0250, seed 42 reverses; prior ablation −0.020 to +0.028 → not established. H3 protocol gap: CNNs 0.232–0.268 → 0.997–0.998 (+0.73) → strongly supported. Prior-only baseline: RF-Prior 0.453 vs best frozen CNN 0.268 → RF wins on unseen people. External validity: NTHU 0.481; UTA LOSO 0.451 vs 0.326 → weak/limited. Descriptive verdicts, not a significance test.

#### Slide 22 - What this study cannot claim

- **Audience move**: From overgeneralizing → understanding the evidence boundary and ethics of the prototype.
- **Relationships**: Four boundary groups — evidence, model, deployment, ethics — contrasted with the claims that remain valid.
- **Composition**: 2×2 editorial grid of boundary themes separated by hairlines; a closing statement bar carries the research-prototype disclaimer.
- **Title**: What this study cannot claim
- **Core message**: The evidence covers one dataset, one frozen encoder, exploratory splits and a four-person frame probe; it is not a medical or driving-safety product.
- **Content**: Evidence: one UTA-RLDD dataset; subject-disjoint test evaluated repeatedly; nine-person test is one draw; LOSO shows large per-person spread. Model: frozen backbone; no fine-tuning pilot; NTHU probe frame-level, binary, four people, not official video release nor cross-dataset transfer. Deployment: deterministic corruptions; attribution sample 27 windows from 9 people; unmeasured live camera path. Ethics: face video is sensitive biometric data; consent and minimal storage; demographic and lighting bias unmeasured; false negatives and false alarms both harmful; research prototype only.

### Part 5: The Takeaway

#### Slide 23 - Testing on new people changes what we trust

- **Audience move**: From remembering one model → carrying three evaluation habits and the central number into their own work.
- **Relationships**: Three takeaways in order: the headline gap (0.73), the design-effect scale (hundredths), the three evaluation habits; closes to Q&A.
- **Composition**: Oversized accent “0.73” numeral on the left with a short caption; three numbered takeaways stacked right; Q&A line at the bottom.
- **Title**: Testing on new people changes what we trust
- **Core message**: The protocol gap is the headline: design choices move scores by hundredths, but testing on unseen people changes the conclusion.
- **Content**: On unseen people, RF-Prior 0.453 and the best CNN 0.268; on familiar people, CNNs 0.997–0.998. Design effects are hundredths; the split and representation are tenths. Three habits: test on unseen identities; report per-class recall with subject-level uncertainty; calibrate and audit attribution before claiming robustness. Q&A — Yutong Mao · Yiqi Cai · SET4750G · 18 December 2026.

## X. Speaker Notes Requirements

- **Generation**: enabled
- **Filename**: match each SVG filename under `notes/`
- **Content**: Chinese presenter notes for a 20-minute live talk: conversational narrative register per the narrative mode; each page grounds the visible claims, explains the evidence or trade-off, and bridges to the next beat; report exact values and qualifiers as shown.
- **Total duration**: 20 minutes
- **Notes style**: Conversational, presenter-led academic talk
- **Presentation purpose**: Report and account for the project, land the protocol-gap finding, and leave the audience with evidence-boundary awareness.
