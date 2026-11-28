# Ramanlab Auto Data Analysis

Automated recording and analysis of the **proboscis extension response (PER)** in tethered
*Drosophila*. Three Raspberry Pi rigs deliver odor and optogenetic light. They film each
trial and hand the videos to `fbpipe`, a GPU pipeline. `fbpipe` tracks the eye and proboscis
with YOLO and turns each trial into a normalised extension trace. A trained ordinal model
scores every trial, and the pipeline then builds the figures and statistics.

This README covers what the system does, how each stage works, which tools it uses, and
how the statistics guard against the usual traps (pseudo-replication, multiple
comparisons, leakage, stale outputs). Older operational notes, such as YOLO dataset
curation, pseudo-label export and the dir_val heatmap utility, are in
[docs/README_legacy.md](docs/README_legacy.md).

---

## Contents

1. [Experimental system](#1-experimental-system)
2. [Data flow at a glance](#2-data-flow-at-a-glance)
3. [Acquisition: the rigs](#3-acquisition-the-rigs)
4. [Pipeline stages](#4-pipeline-stages)
5. [Signal processing: from pixels to a PER trace](#5-signal-processing-from-pixels-to-a-per-trace)
6. [The PER scoring model](#6-the-per-scoring-model)
7. [Statistical methods and rigour](#7-statistical-methods-and-rigour)
8. [Data-integrity safeguards](#8-data-integrity-safeguards)
9. [Tools and software stack](#9-tools-and-software-stack)
10. [Running it](#10-running-it)
11. [Repository layout](#11-repository-layout)
12. [Known limitations](#12-known-limitations)

---

## 1. Experimental system

| | |
|---|---|
| **Animal** | Female *Gr5a-GAL4 > UAS-CsChrimson* flies, used in every cohort. Gr5a sugar-sensing neurons express a red-light-gated channel, so red light alone evokes PER and serves as the artificial "reward". |
| **Preparation** | Tethered and glued, imaged from the side, 1–5 flies per field of view. |
| **Stimuli** | Seven odor vials on an olfactometer, a paraffin-oil carrier and red LED light. |
| **Readout** | Eye→proboscis distance and angle, 40 fps, 1080 × 1080. |
| **Score** | An ordinal PER score from −1 to 5 per trial. A trial counts as a **response** when its score is ≥ 2. |

**Protocols.** The Pi-side configs define these protocols (section 3 has details).

- **Training vs control.** Odor is paired with light (training) or presented without light (control). Testing trials follow.
- **Sensitivity.** A naive pre-exposure odor panel is followed by 6 back-to-back odor+light trials and a post-exposure panel. The question is whether exposure raises PER to the *sensitized odor*.
- **Odor pair ("b2b").** Two 10 s odors are given 1 s apart. The question is whether odor 1 primes the response to odor 2. A paraffin "click" partner is the time-matched no-odor control.
- **RandomPanel.** A naive dose panel with testing trials only.
- **Light-only probe.** Light without odor at the end of a session. It is a positive control that the fly can still extend.

---

## 2. Data flow at a glance

```mermaid
flowchart LR
  subgraph Rig["Raspberry Pi rig (×3)"]
    CAM[HQ camera 40 fps] --> H264[.h264 → .mp4]
    GPIO[valves + LED via GPIO] --> LOGS[frame log / sensors log / session_metadata]
  end
  Rig -->|rsync push, md5-verified backup| RAW[Dataset / batch folders]
  RAW --> YOLO[YOLO-OBB eye + proboscis<br/>Kalman tracking, pairing gates]
  YOLO --> QC[QC: light delivered? light leak?<br/>timing stalls? eye drift?]
  YOLO --> SIG[reject outliers → per-fly min/max →<br/>% extension × angle weight]
  LOGS --> WIN[odor / light windows<br/>per trial]
  SIG --> WIDE[(wide table<br/>1 row per trial)]
  WIN --> WIDE
  WIDE --> SCORE[ordinal XGBoost scorer<br/>score −1…5]
  SCORE --> FIG[figures + statistics<br/>Results/…]
  FIG --> BK[secured storage + Box mirror]
```

---

## 3. Acquisition: the rigs

The rig code lives in `PiCode/`. It is a local-only repository and is **not** published
here, because it contains deployment details. This section describes what it does.

**Hardware.**
- Each rig is a Raspberry Pi 5 with an HQ camera (Picamera2). It records 1080 × 1080 at a locked 40 fps, with auto-exposure off and fixed shutter and gain.
- Video is H.264-encoded on the Pi, then remuxed to MP4 at the frame rate actually achieved, measured from sensor timestamps.
- An olfactometer has seven odor valves plus a master valve. The master valve is OFF while paraffin flows. An odor trial opens the branch valve and then the master, 50 ms apart.
- Since 2026-11-10 a paraffin trial only *clicks* the master valve (50 ms at onset and offset). The valve sound is the same as on an odor trial but no odor is delivered. Before that date, 110 trials shut paraffin off for 30 s; they are listed in `config/paraffin_off_protocol_trials.csv`.
- Red light for CsChrimson:
  - Rig 1: a TTL-gated LED driver, digital on/off only.
  - Rigs 2–3: a constant-current LED driver, PWM-dimmed at 500 Hz, with brightness pinned by tests.

**Per-trial record.** Every trial writes:

| File | Contents |
|---|---|
| `output_<batch>_<cycle>_<odor>_<ts>.mp4` | the video |
| `output_*.csv` | frame log: frame number, sensor timestamp (ns), active valve, frame interval |
| `sensors_output_*.csv` | valve and light event log on a monotonic clock, plus BME680 temperature, humidity and pressure at 1 Hz |
| `output_*.txt` | achieved fps, frame count, resolution |
| `session_metadata.txt` | per session: genotype, born date, starvation start and duration, retinal-food and odor-vial ages, rig host |

**Protocol definition.**
- Sessions are written as compact `format: v2` YAML and expanded into cycles and steps (`expand_config.py`).
- The phase number is encoded in each file name: 5 = pre-test, 6 = training, 7 = testing, 8 = light-only.
- Odor order is randomised per session. Pair sessions also record every camera-off second at 20 fps (`<batch>/continuous/`).

**Transfer.**
- Finished batches are pushed to the analysis workstation.
- A 10-minute systemd timer (`scripts/dev/pi_session_backup.py`) copies them to secured storage, verifies md5 on both ends, and only then deletes the copies on the Pi.
- It never uses an rsync delete flag and never touches a rig mid-session.

**Enclosure telemetry.**
- An ESP32 running ESPHome (`HomeAssistant/esphomeflynursery2.yaml`) controls the fly-rearing enclosure's light cycle, fan and heater. Two BME680 sensors record fly-chamber and room climate.
- Home Assistant stores the readings in InfluxDB.
- `backfill_fly_enclosure_csv.py` attaches each fly's mean rearing and starvation conditions to its record.

---

## 4. Pipeline stages

Driver: [scripts/pipeline/run_workflows.py](scripts/pipeline/run_workflows.py). Operative
config: `config/config_new.yaml`. Config files are git-ignored, so start from
`config/example.yaml`.

For each dataset, the driver runs the per-trial stages in a subprocess
(`fbpipe.pipeline.ORDERED_STEPS`). It then runs the global stages once over all datasets.

### Per-trial stages (per dataset)

| # | Stage | What it does |
|---|---|---|
| 1 | `yolo` | YOLO-OBB detection of **eye** and **proboscis** using a TensorRT engine (batch 8, conf 0.25), parallelised over 3 workers. It also handles tracking and eye↔proboscis pairing (§5.1). Outputs are a per-fly distance table and an annotated MP4. |
| 2 | `check_light_stimulus` | Reads the video's red-channel brightness to confirm the LED actually lit for ≥ 90 % of the commanded window. Report-only. |
| 3 | `eye_drift_qc` | Flags flies whose detected eye drifts > 5 px from its frozen anchor for ≥ 0.5 s. |
| 4 | `trial_timing_qc` | Flags camera stalls (> 0.5 s frame gap), clocks running backwards, and odor windows that disagree with the valve log by > 1 s. |
| 5 | `check_light_leak` | The mirror of stage 2: flags light where none was commanded. |
| 6 | `reject_bad_proboscis` | Blanks anatomically impossible proboscis points with a geometric gate and an 80 px frame-to-frame velocity gate. |
| 7 | `distance_stats` | Per-fly global min/max distance across all of that fly's trials (§5.2). |
| 8 | `distance_normalize` | Converts distance to % of the fly's own range. |
| 9 | `detect_dropped_frames` | Lists missing frames and NaN runs of ≥ 10 frames. |
| 10 | `rms_copy_filter`, `update_ofm_state` | Stage columns and label each frame before / during / after odor. |
| 11 | `calculate_acceleration` | Flags frame-to-frame jumps > 20 %/frame. |

The QC stages are **report-only**: they flag trials and send an alert, but never
silently drop data. Their reports go to
`Results/New-Opto-Fly-Figures/{Trial-Timing-QC,Eye-Tracking-QC}` and `logs/*_flags.csv`.

### Global stages (once per run)

1. **Combine.**
   - Builds the angle-weighted extension trace for every trial (§5.3).
   - Writes the **wide tables** `all_envelope_rows_wide_combined_base{,_training,_pretest}.parquet`. Each has one row per trial: metadata, per-fly scale statistics, odor and light timing, AUC features, a `frozen` flag, and the trace as `dir_val_0…N`.
2. **Score.** `predict_reactions` runs the ordinal scorer (§6) on testing and pre-test trials and writes `model_predictions.csv`. Training trials are scored separately.
3. **Figures and statistics.** These are driver-launched scripts:
   - per-fly raw traces annotated with scores;
   - reaction matrices;
   - trained vs control score summaries;
   - pre- vs post-exposure (paired, within fly);
   - alternate scoring windows (odor + 5 s, first 10 s of odor);
   - binarised and graded PER rasters;
   - the Sensitivity start-window report;
   - b2b odor-pair figures (day 09:40–16:20 and evening 16:40–21:20);
   - publication figures.
4. **Freeze commit.** Every dataset rebuilt on this run is recorded as frozen (§8).
5. **Secure cleanup and backup.**
   - Processed videos are copied to secured storage (written to a temp name, then atomically renamed).
   - A local video is deleted only after **its copy is confirmed** (same byte size) **and YOLO has fully processed the trial**.
   - Storage is then mirrored to a file server and Box.

Pipeline outputs go to `Results/New-Opto-Fly-Figures/`. Tables go to
`Data/CSVs-New-Opto-Flys/`.

---

## 5. Signal processing: from pixels to a PER trace

### 5.1 Detection, tracking and pairing

- **Model.**
  - Ultralytics YOLO with oriented bounding boxes (OBB) and two classes, `eye` and `proboscis`.
  - It is exported to a dynamic-batch FP16 TensorRT engine, and falls back to the `.pt` weights if no engine exists.
  - Labelling tools: X-AnyLabeling, plus optional curation of problem frames (`curate_yolo_dataset`) and top-confidence pseudo-label mining (`pseudolabel_export`).
- **Eyes are anchors.**
  - Eye positions are locked from the first frames of a trial. Eye boxes must not overlap (zero IoU), at most 5 flies are kept, and they are ordered top to bottom.
  - A **batch eye template** votes the set of fly slots across all trials of a batch, so a fly missed in one trial keeps its number and the others are not renumbered.
  - The frame-by-frame detected eye is stored separately for QC only.
- **Proboscis tracks.**
  - Each proboscis is tracked with a Kalman filter plus an EMA box smoother (α = 0.2, max age 4 frames).
  - Detections are matched by centre distance (≤ 80 px), with one track per fly slot.
- **Eye↔proboscis pairing** is a joint assignment, solved with the Hungarian algorithm.
  - The cost is the *gate depth*: 0 at the eye and 1 at the gate edge. A pairing outside the gate is not allowed.
  - A stickiness bonus discourages a proboscis from swapping between flies.
  - The gate is **anisotropic**: 160 px left, right and down, but 40 px upward, because a proboscis cannot extend above the eye.
  - Two config keys feed it: `proboscis_filter.max_eye_prob_distance_px` (every fly count) and `distance_limits.three_fly_max_eye_prob_distance_px` (≥ 3 flies).
- **Per-rig corrections.**
  - From 2026-07-26 on, rig 2's camera geometry is mirrored and it uses a wider 280 px gate. Both are keyed on the session's host and date (`utils/rig_anchor.py`, `utils/rig_gates.py`).

### 5.2 Per-fly normalisation

Flies differ in size, mounting angle and resting proboscis position. Each fly is
therefore expressed on **its own** scale:

- `global_min` / `global_max`: the fly's eye→proboscis distance over *all* its trials, keeping only frames with 10 px ≤ d ≤ gate.
- `distance_percentage = 100 · (d − min) / (max(global_max, 95 px) − min)`. The 95 px floor stops a fly that barely moves from being stretched into fake 100 % responses.
- **Light frames are left out of the minimum only.** Under the stimulus light, YOLO occasionally made junk detections that set a spurious 0 %. The light-evoked PER is a real extension, so light frames still set the 100 %.

### 5.3 Angle weighting and the trace the model sees

A proboscis that extends *toward* the odor tube shortens the eye→proboscis distance even
though it is a real extension. To correct for this:

- The angle between the eye→anchor and eye→proboscis vectors is centred on the fly's resting angle and scaled to ±100 %.
- The distance is multiplied by `1 + ln(1 + (θ%/100)(e − 1))` when θ > 0. The multiplier is 1.0 at rest and 2.0 at full angle.
- The weighted distance is normalised per fly again, with a 150 px floor. The result is **`combined_pct`**, the 0–100 % trace stored in the wide table's `dir_val_*` columns and scored by the model.
- A centred rolling RMS (0.25 s) and its Hilbert envelope are also written per trial, for visualisation.

### 5.4 Trial timing

The odor window is read from the frame log: the first frame with a valve open, until the
first off-run longer than 10 frames. Shorter off-runs are valve clicks.

- **Paraffin trials.** The window runs from the first master-valve click to the end of the last. A 50 ms click can fall between per-frame GPIO reads, so if the frame log shows a window under 1 s, the window comes from the sensors log instead.
- **Light windows.** These come from the sensors log.
- **Fallbacks, in order.** A per-dataset override, then a light-only label, then the config defaults (30–60 s).
- **Caching.** Results are cached per trial as `_trial_meta.json`. The cache is versioned, so a schema change invalidates it.
- **Odor latency.** A transit latency of 2.15 s is used for shading and for the reaction matrix. The scorer uses its own learned 1 s delay (§6).

### 5.5 Response threshold θ (AUC features, rasters, red lines)

`fbpipe/analysis/threshold.py` computes `θ = location + max(k·scale, min_delta)`.

| Term | Definition |
|---|---|
| `location` | median of the last 5 s before odor onset |
| `scale` | 25th percentile of a rolling upper-tail MAD × 1.4826 over 5 s blocks (robust to spontaneous bursts) |
| `k` | 3 |
| `min_delta` | 5 % |

Calibration against 629 blinded hand-scored trials gave a balanced accuracy of 0.806,
against 0.726 for the legacy rule. The bootstrap CI for the optimal `min_delta` is [4, 9].

---

## 6. The PER scoring model

Scoring is done by the `flybehavior-response` package. It is developed in a separate
repository (FlyBehaviorScoring) and installed from git (see `requirements.txt`). The
pipeline calls it as:

```bash
flybehavior-response predict-ordinal --data-csv <wide table> --model-path <model.json> \
    --output-csv model_predictions.csv --binary-threshold 2
```

### 6.1 Why a learned scorer

- **Volume.** The pipeline scores more than 10,000 trials, and every rebuild re-scores them. Hand scoring cannot keep up, and a human's scores drift over weeks.
- **Graded, not binary.** The science needs response *strength* (−1…5), not only yes/no. A single threshold rule reached 0.806 balanced accuracy on the binary call and gives no grade at all.
- **Blind and identical across groups.** The model sees only the trace and timing. It never sees cohort, odor identity, training arm or date, so it cannot bias one group relative to another.

### 6.2 What it is

A **multiclass XGBoost model over the 7 ordinal levels** {−1, 0, 1, 2, 3, 4, 5}.

| Score | Meaning |
|---|---|
| −1 | proboscis retracts / dips below its resting position during odor |
| 0 | no response |
| 1 | small or ambiguous movement (below the response threshold) |
| 2–5 | increasingly strong and sustained extension |

A **response** means a score ≥ 2 (`binary_threshold: 2`), so the binary boundary sits
between 1 and 2.

The deployed model (`config_new.yaml → reaction_prediction.model_path`) is
`model_ordinal_xgb_v2d1_both_20261110_guard60.json`. It is self-describing: the feature
recipe, the fill values for missing features, the AUC epsilon, the odor delay and the
guard rule are all stored *inside* the model file. The pipeline therefore passes nothing
but the model path.

### 6.3 Inputs: 24 features per trial

The features are computed from one wide-table row: the `combined_pct` trace (`dir_val_*`
at 40 fps), the trial's own odor on/off times and duration, and the fly's scale columns.
The odor window is shifted **1 s later** to allow for odor transit (recipe
`v2-auc-logratio-delay1s`).

**11 engineered features**

| Feature | What it captures |
|---|---|
| `AUC-During-Before-LogRatio`, `AUC-After-Before-LogRatio` | `log((AUC_x + ε)/(AUC_before + ε))`: how much more the proboscis was out during and after the odor than before. The log ratio stays defined when the baseline is flat, where a plain ratio would divide by zero. |
| `global_max`, `trimmed_global_min` | the fly's own scale (how far this fly can reach) |
| `local_min`, `local_max`, `local_min_before`, `local_max_before`, `local_min_during` | trace extremes overall, before odor and during odor |
| `local_max_over_global_min`, `local_max_during_over_global_min` | peak relative to the fly's floor |

**13 signal features**

| Feature | What it captures |
|---|---|
| `mean_shift_z`, `peak_z` | change in mean, and peak height, in units of baseline noise (does the peak stand out from the fly's jitter?) |
| `std_ratio`, `auc_ratio` | variability and area, during vs before |
| `total_power_ratio`, `power_ratio_{vlow,low,mid,high,vhigh}` | Welch PSD power ratios in bands 0–0.5, 0.5–1, 1–3, 3–5 and 5–10 Hz. Fast 3–10 Hz movement separates pumping and licking from slow drift. |
| `frac_above_baseline`, `persistence`, `time_to_peak_frac` | how much of the odor window is elevated, whether the response is sustained, and when it peaks |

NaN gaps in the trace are linearly interpolated. A feature that cannot be computed is
filled with the training-set value stored in the model, never with statistics from the
data being scored.

A feature-reduction study (in the scorer repo) found that four ideas carry almost all of
the signal:
1. the during-vs-before area log ratio;
2. peak height;
3. fast-movement power;
4. peak height above baseline noise (`peak_z`).

The area log ratio alone matches the human responder call on 91 % of trials; the full
model matches on 93 %. The remaining features help **grading** more than the yes/no
call.

### 6.4 Why it is built this way

- **Engineered features + gradient-boosted trees, not a deep network on video.**
  - There are about 1,700 labelled trials, far too few for an end-to-end video model.
  - Trees on interpretable features train in seconds and need no feature scaling.
  - Importance and failure cases can be traced back to a visible property of the trace.
- **An asymmetric cost-sensitive objective.**
  - About 49 % of labels are 0. Under a symmetric cost matrix the model never predicted class 1 (0 of 1,395 trials).
  - Training therefore minimises the expected cost under a (truth × prediction) cost matrix (`ordinal_cost.py`).
  - **Under-calling a responder** is expensive: true 2 → predicted 0 costs 8. Guessing 1 on a true 0 is cheap (0.5), which makes class 1 reachable.
  - Errors are cheap only between neighbours, which respects the ordinal structure.
- **The 2→1 guard.**
  - The response boundary sits at 2, so a borderline 2 matters most.
  - A predicted 2 is kept only if **≥ 60 % of a 20-member ensemble** also scores the trial ≥ 2. Otherwise it is demoted to 1.
  - This makes responder calls conservative exactly where the model is least certain.
- **Per-fly normalised input.** The model sees % of each fly's own range, plus that fly's scale, so a large fly and a small fly with the same behaviour look the same.

### 6.5 Ground truth and validation

**Labels.**
- Trials were scored blind with the GUI `scripts/label/blinded_video_scoring_config_new.py`. It shows the video and trace side by side in randomised order, with the odor label masked, and records a score from −1 to 5.
- There are review modes for re-checking disagreements and every 4 or 5.
- The deployed model was trained on 1,727 labelled trials: 1,022 from the current setup and 705 from older flies.

**Cross-validation is grouped by fly.** Trials of one fly are correlated, so a fly's
trials are never split between train and test (`StratifiedGroupKFold` on dataset|fly,
repeated over shuffles). Deployed recipe, mean ± SD over shuffles, from
`outputs/ordinal_scorer/retrain_both_20261110.log` in the scorer repo:

| Metric | Fly-grouped CV | Held-out test (n = 173, before the guard) |
|---|---|---|
| Exact score agreement | 0.618 ± 0.009 | 0.659 |
| Within ±1 | 0.928 ± 0.006 | 0.960 |
| Quadratic-weighted κ | 0.873 ± 0.003 | 0.916 |
| Responder call (≥ 2) agreement | 0.905 ± 0.004 | 0.913 |

**Promotion gate.** A new model or feature recipe is deployed only if, under fly-grouped
CV, it is within one SD of the current model on every metric (exact, QWK, within-1,
binary). Every retrain writes a *change report*: how many of the pipeline's trials change
score, and in which direction.

**Reading these numbers.**
- Exact agreement on all 7 levels is modest (about 0.62).
- The quantity the statistics actually use, response yes/no, agrees with the blinded human about 91 % of the time.
- Most disagreements are ±1 (within-1 agreement about 0.93).
- Inter-rater agreement between human scorers has not been measured, so there is no human ceiling to compare these numbers against.

---

## 7. Statistical methods and rigour

Two layers use the same statistics core:

- the **nightly pipeline** (figure scripts launched by `run_workflows.py`);
- **hand-run analyses**, including `run_all.py` + `src/per_analysis/`, the model of record, which writes `results/` (git-ignored).

The shared core is [src/fbpipe/analysis/fly_stats.py](src/fbpipe/analysis/fly_stats.py),
[scripts/analysis/b2b_stats.py](scripts/analysis/b2b_stats.py) and
[src/per_analysis/stats.py](src/per_analysis/stats.py). Most of it came out of a full
statistics audit on 2026-11-17.

### 7.1 Unit of analysis: the fly, not the trial

| Rule | How it is enforced |
|---|---|
| **The fly is the experimental unit.** A fly's repeated trials of a condition are averaged before any paired test, and intervals and permutations count flies. | `per_analysis.stats.per_fly` |
| **Never average an average.** A cohort rate or mean pools all N×M trials and divides by N×M; it is not a mean of per-fly means. Figures label n as *flies* or *trials* explicitly. | figure scripts and tests |
| **Pooled-bar CIs are fly-clustered.** A Wilson interval at a cluster-robust effective n (`fly_cluster_rate_ci`), or a pooled mean ± t(G−1)·cluster SE. The audit had found trial-counted CIs 16–48 % too narrow. | `fly_stats.py` |
| **The batch is a second unit.** A batch is one rig × one session × one vial set. Every per_analysis comparison reports `p_batch` (whole batches sign-flipped together) beside the fly-level `p`. A result whose two p values fall on opposite sides of 0.05 is labelled **FRAGILE**. | `batch_sign_flip_test` |
| **Batch is nested in cohort.** A batch belongs to one arm only, so batch cannot be adjusted for, only **permuted**. Between-cohort tests swap whole batches, enumerating every split exactly when C(k, kₓ) ≤ 200,000. | `controlled_change_test`, `cluster_permutation_test` |
| **Session-level properties are tested at session level.** Time of day and protocol are properties of a session, so those tests permute whole sessions. | `naive_sensitivity_vs_b2b.py`, `b2b_naive_day_vs_evening.py` |
| **Carry-over tests permute within a batch's odor panel.** Shuffling across batches gave 10 % false positives at α = 0.05 in simulation; within-panel shuffling gave 4.7–5.3 %. | `previous_odor_carryover.py` |

### 7.2 Tests in use

**Paired (pre vs post, within fly)**
- **Wilcoxon signed-rank with exact ties** (`fly_stats.wilcoxon_signed_rank_p`).
  - Zero differences are dropped and |d| are midranked.
  - The null is enumerated exactly over all 2ⁿ sign flips. This replaced SciPy's `method="exact"`, which ignores ties: one pinned case gave 0.047 there versus a true 0.0625.
  - The test needs ≥ 6 pairs, or no p is shown.
- **Exact McNemar** for binary response on discordant pairs. It returns *undefined* rather than 1.0 when there are no discordant pairs. Requesting unpaired Fisher for pre vs post raises an error.
- **Paired sign-flip (randomisation) test** on per-fly mean differences. It is exact by enumeration or on a rational grid, otherwise seeded Monte Carlo, and on 0/1 data it reduces to exact McNemar.
- **Cochran's Q / Friedman** omnibus across trials, followed by Holm-corrected pairwise tests.

**Unpaired**
- Mann–Whitney U, used after a Kruskal–Wallis omnibus. The omnibus is also re-run with whole batch folders permuted.
- Fisher exact, or Fisher–Freeman–Halton for more than 2 groups.
- A fly-label permutation test (20,000 permutations, (hits+1)/(n+1)).
- `corrected_stats.binary_test_battery` runs Fisher, χ², Yates, Barnard and Boschloo side by side and reports the minimum expected count.

**Models** (statsmodels; `requirements-per-analysis.txt` pins the exact versions)
- **GEE logistic** is the *model of record*: binomial with logit link, exchangeable working correlation, fly clusters and robust sandwich SE. The Experiment 1 model is `responded ~ post × cohort(ref = Paraffin) × odor` plus centred start time, position in block, concentration and time since exposure. Covariates aliased with model terms (R² > 0.999) are dropped automatically and logged.
- **Linear mixed model** on the ordinal score, with a fly or batch random intercept, fitted by REML.
- **Proportional-odds ordinal model** (`OrderedModel`), with SEs from a fly-cluster bootstrap.
- **Bayesian binomial GLMM** (variational). It is used as a *sensitivity check only*: it was shown to flip sign against GEE, with posterior SDs about 5× too narrow.

**Controlled contrasts (difference-in-differences)**
- Exposed (post − pre) minus control (post − pre), with the headline p from whole-batch permutation.
- The CI comes from a stratified BCa bootstrap over flies or from test inversion; the inverted CI excludes 0 exactly when p < α.
- b2b pairs use a within-fly, time-matched control: (X pair − X alone) − (click pair − click alone).

**Intervals and effect sizes**
- BCa bootstrap CIs use a leave-one-fly-out jackknife acceleration and 10,000 resamples of per-fly values.
- Reported effect sizes: risk difference in percentage points (Newcombe CI), mean score difference, log OR / OR, cumulative log OR, Cliff's δ and Hodges–Lehmann shift.

**Power**
- `stats.power_curve` simulates power by resampling observed per-fly values under a shift model and a binomial model.
- Current cohorts (≈ 50–84 flies) are powered only for large effects: about 31 pp minimum detectable difference at ~50 flies per cohort, and more than 150 flies per group for 80 % power at 15 pp.

### 7.3 Multiple comparisons

- Holm step-down and Benjamini–Hochberg are both implemented, NaN-safe (`fly_stats.py`).
- **Families are explicit.** Each analysis names its family (`family_col`) and reports `p`, `p_holm`, `q_bh` and `p_batch_holm`:
  - Experiment 1: Holm across the 3 primary contrasts (each exposed cohort on its own odor).
  - Experiment 3: Holm across the 7 odor primes.
  - b2b: Holm across every bar in a panel.
  - Carry-over: BH, with cells of fewer than 5 trials excluded.
- **Stars come from corrected p** in per_analysis and b2b. Every per-odor figure still prints the raw p on **every** odor, so readers can see the whole family, not only the winners.
- **Pre-specified primary endpoints** are stored as dated dicts in code and pinned verbatim by tests, so changing one requires a new, dated registration:
  - `sensitivity_window_results.PRIMARY_ENDPOINT`
  - `b2b_pair_figures.PRIMARY_ENDPOINT`
  - `naive_sensitivity_vs_b2b.PLAN`
- These are *internal* pre-specifications made on 2026-11-18, after exploratory analysis of the same data. They are **not** an external preregistration.

### 7.4 Robustness checks built in

- **QC-exclusion sensitivity.** `run_all.py` always re-runs every analysis with all QC exclusions switched on (never-responders, always-responders, incomplete flies), into `07_sensitivity_with_exclusions/`. The main analysis excludes nobody.
- **Window sensitivity.** The pipeline re-scores with alternate windows (odor + 5 s, first 10 s of odor) and plots them side by side (`Score-Window-Comparison`).
- **Fly vs batch p** are reported together, with fragile results flagged.
- **Reproducibility.**
  - Fixed seeds (`SEED = 0`), reset before each module.
  - Exact enumeration preferred to Monte Carlo wherever feasible.
  - Pinned package versions.
  - Fixed seeds plus pinned versions make every number re-derivable.
- **Tested statistics.** Over 200 tests check the statistics against brute force or SciPy/statsmodels. They pin the tie case, the CI-inversion equivalence and the registered endpoints (`tests/test_fly_stats.py`, `test_per_analysis_*.py`, `test_corrected_stats.py`, `test_b2b_stats.py`, …).

### 7.5 Known statistical gaps (stated, not hidden)

- **Some nightly figures are less rigorous than per_analysis.**
  - `score_summary` and `pubfig_score_train_vs_control` star *raw* Mann–Whitney p at fly level and ignore batch nesting.
  - `pubfig_naive_vs_trained` and `randompanel_conc_comparison` treat a fly's two naive presentations as independent trials.
  - `pretest_vs_test_comparison` stars raw p by default, although its CSV carries Holm columns.
  - Treat these figures as descriptive. Use `per_analysis` for inference.
- **Batch-level resolution.** With about 13–15 batches a side, permutation p values have a floor, and GEE with batch clusters uses an uncorrected sandwich SE.
- **CI and bootstrap defaults.** The default bootstrap CI of `controlled_change_test` runs narrow; prefer `ci="permutation"`. The ordinal model's bootstrap defaults to 200 replicates.
- **No equivalence testing.** Null results are interpreted with power curves, not TOST.
- **No frequentist GLMM** (lme4 is not used).
- **θ transfer is assumed.** The threshold was calibrated on testing trials and is assumed, not shown, to transfer to training trials.

---

## 8. Data-integrity safeguards

| Mechanism | Purpose |
|---|---|
| **Auto-freeze** (`fbpipe/autofreeze.py`) | A dataset is rebuilt only when its raw rig files change by content, a batch appears or disappears, or an unprocessed video exists. Otherwise its rows are spliced from a cache. A killed run leaves datasets "thawing", so they are rebuilt next time. `--freeze-status` previews the decision without changing anything. |
| **Folder retirement** (`utils/frozen_folders.py`) | Bad batches are retired by name, by glob, or by date-bounded rule. Dates come from the batch's own metadata, never its folder name. Retired rows **stay** in the wide table marked `frozen: true` and are dropped from every plot and from scoring, so the exclusion is auditable. |
| **Flagged flies** | `flagged-flys-truth.csv` removes flies with a recorded problem before scoring. |
| **Orphan trials** | Restarted sessions can leave duplicate trials. The per_analysis loader asserts no duplicate (fly, trial) and no duplicate trial index within a fly, and checks the score range. |
| **QC is report-only** | Light-delivery, light-leak, timing and eye-drift checks flag trials and send an alert; they never silently drop data. |
| **Figure cache** (`utils/figure_cache.py`) | A figure is redrawn when its rows, the code it imports, the config or the scorer model change, and not otherwise. This stops figures going stale silently. |
| **Run lock** | Only one pipeline run at a time. |
| **Safe deletion** | A video is deleted locally only after its secured copy is size-verified and YOLO has finished the trial. Pi-side deletes need md5 agreement. No rsync delete flags are used anywhere. |
| **Config/test pinning** | Gate values, light brightness, the score colour map and primary endpoints are pinned by tests. Analyses read gate values from the config at run time and never hardcode them. |

---

## 9. Tools and software stack

| Area | Tools |
|---|---|
| Rig control | Python on Raspberry Pi 5, Picamera2, lgpio (valves, LED), ffmpeg (remux), BME680, ESPHome / Home Assistant / InfluxDB (enclosure) |
| Detection | Ultralytics YOLO (OBB), PyTorch + CUDA, TensorRT engine export, X-AnyLabeling for labelling |
| Tracking / geometry | NumPy, SciPy (Hungarian assignment, Hilbert transform, Welch PSD), OpenCV |
| Tables | pandas, PyArrow (Parquet wide tables) |
| Scoring model | XGBoost, scikit-learn, Optuna (tuning), in the `flybehavior-response` package |
| Statistics | SciPy, statsmodels (GEE, MixedLM, OrderedModel, BinomialBayesMixedGLM), custom exact and permutation tests |
| Figures / video | Matplotlib, MoviePy 1.x, ffmpeg (NVENC with a libx264 fallback) |
| Orchestration | Python driver, Make, systemd user units (detached runs, 10-minute backup, weekly sync), cron (nightly run) |
| Storage | rsync, rclone (Box), SMB file server, md5 verification |
| Testing | pytest: about 360 test modules covering pipeline logic, statistics, rig config expansion and figure wiring |

**Environment.**
- Linux with an NVIDIA GPU; development used an RTX 3090.
- The conda env `yolo-env` (Python 3.12) is used.
- `requirements.txt` pins `numpy<2`, because the scorer artifacts were trained on NumPy 1.x, and `pandas<3`.
- `requirements-per-analysis.txt` pins the exact versions used for `per_analysis`.

---

## 10. Running it

```bash
# install
python -m pip install -r requirements.txt && python -m pip install -e .

# full pipeline (use the operative config — Makefile targets default to config.yaml)
python3 scripts/pipeline/run_workflows.py --config config/config_new.yaml

# long runs: a detached systemd user unit that survives the editor closing
scripts/dev/run_pipeline_detached.sh                # or: make run-detached ARGS="..."

# restyle figures from existing tables (cannot apply a changed freeze rule — do a full run)
python3 scripts/pipeline/run_workflows.py --config config/config_new.yaml --figures-only

# rebuild chosen datasets / preview freeze decisions
python3 scripts/pipeline/run_workflows.py --config config/config_new.yaml --thaw IAA-Sensitivity-24-1
python3 scripts/pipeline/run_workflows.py --config config/config_new.yaml --freeze-status

# statistical model of record (hand-run; writes results/)
python3 -m pip install -r requirements-per-analysis.txt
python3 run_all.py

# tests
python3 -m pytest tests/ -q
```

Other driver flags: `--folder NAME` (run one dataset), `--svg` (write an editable SVG
beside each PNG), `--thaw-all`, `--include-frozen` (score retired folders too, for a
complete prediction record).

To re-run YOLO on a trial, delete that trial's output folder. The YOLO step skips any
trial that already has one.

---

## 11. Repository layout

| Path | Contents |
|---|---|
| `src/fbpipe/steps/` | pipeline stages (`yolo_infer`, QC checks, `reject_bad_proboscis`, `distance_stats`, `distance_normalize`, `predict_reactions`, …) |
| `src/fbpipe/utils/` | tracking, pairing, rig gates and anchors, trial metadata, light frames, freeze, figure cache, tables, run lock, storage sync |
| `src/fbpipe/analysis/` | `traces` (wide-table reader), `threshold` (θ), `fly_stats` (shared statistics) |
| `src/fbpipe/geometry/` | abdomen-tracking geometry pipeline (separate 4-class model, `config_abdomen.yaml`) |
| `src/per_analysis/` + `run_all.py` | statistical model of record (GEE, mixed and ordinal models, day vs evening, pairs, power) |
| `scripts/pipeline/` | `run_workflows.py` driver, parallel YOLO |
| `scripts/analysis/` | about 130 figure and statistics scripts. Only those listed in §4 run nightly; the rest are hand-run, and their PNGs can drift. |
| `scripts/label/`, `scripts/curation/`, `scripts/convert/` | blinded scoring GUIs, YOLO dataset curation, TensorRT / X-AnyLabeling export |
| `scripts/dev/`, `scripts/cron/` | detached runs, nightly run, session backup, weekly sync, systemd units |
| `HomeAssistant/` | ESPHome configs (enclosure, airflow wand) |
| `config/` | git-ignored except `example.*`. **`config_new.yaml` is operative.** |
| `tests/` | pytest suite (plain pytest, no config) |
| `docs/` | topic guides (backup, GPU, caching, YOLO curation, pseudo-labels) and the legacy README |

---

## 12. Known limitations

- **Not portable as is.** Absolute paths for data roots and secured storage are written in configs and some scripts.
- **The rig code is not public.** `PiCode/` is kept in a local repository.
- **Hand-run figures are not rebuilt nightly**, so they can lag the current scores.
- **About 105 orphan trial rows** from aborted sessions are still in the pipeline tables. They are caught by the per_analysis loader but not yet removed upstream.
- **The design confounds are documented in `results/SUMMARY.md`:**
  - the paraffin control was not run concurrently with the IAA cohort;
  - concentration is collinear with cohort;
  - position in block is the same as time since exposure;
  - the evening contrast rests on few sessions;
  - a glue change around 2026-10-06 altered baseline proboscis posture.
- **Current headline results are null.** As of the 2026-11-18 `run_all.py` run, no controlled contrast (exposed vs paraffin, odor primes) survives Holm correction. Re-run `run_all.py` and read the fresh `results/SUMMARY.md` before quoting any number.
