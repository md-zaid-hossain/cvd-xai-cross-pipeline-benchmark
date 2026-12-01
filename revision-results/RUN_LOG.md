# Revision analysis run log

Per `docs/ANALYSIS_PROTOCOL.md` Section 6.

## 2026-11-24 — Section 3: retraining fidelity gate

- **Protocol commit:** `16108b4` (locking commit `4366b20`, pushed to `origin/main`).
- **Script:** `src/revision/section3_retraining_fidelity.py`.
- **Data file:** `Data/Heart_disease_clean.csv` (outside the repository; patient-level CSVs are not redistributed, per `data/README.md`). SHA-256 `8b1322989836cf85444ba7b693c28cd9a43188730b380cbe301da75d6569eb5f`, which matches the documented stage-1 hash in `data/README.md` exactly. Shape (68653, 11), target distribution 34,706 / 33,947, matching the stored notebook output.
- **Split identity check (Section 1.2):** PASS — regenerated `y_test` (10,281 records) equals `artifacts/predictions/y_test.npy` element-wise.
- **Environment:**
  - Python 3.12.10, Windows-11-10.0.26300-SP0.
  - numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2 (pinned to the original-environment versions in `environment/ORIGINAL_ENVIRONMENT.md`, per instruction, so the comparison tests the pipeline rather than a library upgrade).
  - xgboost 3.1.3 (no original-environment XGBoost version is recorded anywhere in the repository; this is the version pinned in `environment/requirements-corrections.txt` for the correction environment, used here for lack of a documented original pin — recorded as a deviation, not matched to "original").
  - GPU: NVIDIA GeForce GTX 1650 (driver 576.02, CUDA 12.9) — the same GPU model used for the original notebook runs (per `environment/ORIGINAL_ENVIRONMENT.md` and the manuscript).
- **Device policy (Section 6):** Random Forest and MLP on CPU (scikit-learn); XGBoost on GPU (`device='cuda'`), per "prefer, for each model, the device the original used for that model."
- **Result:** all three models PASS the Section 3 fidelity gate (|ΔAUC| ≤ 0.001 and correlation ≥ 0.999). Random Forest variant C passed on the first attempt; variant S was not fitted. XGBoost `best_iteration` = 185, matching the published value exactly. Full results in `revision-results/fidelity/retrain_fidelity_seed42.csv` and `revision-results/fidelity/rf_variant_check.csv`.
- **Rerun (same day, before push):** the first run wrote its two CSV outputs with Windows CRLF line endings (pandas `to_csv` default on Windows), which conflicts with `.gitattributes` (`*.csv eol=lf`) and made the checksums fail in a fresh LF clone. The script was changed to write CSVs with `lineterminator="\n"` (no other change) and rerun. All results are identical to the first run.
- **Finding from the rerun: Random Forest predictions vary in the last floating-point bit between runs.** The fitted RF is deterministic (`rf_seed42.joblib` is byte-identical across runs), but with the protocol's `n_jobs=-1` scikit-learn sums the 300 trees' probabilities across threads in a varying order. Between the two runs, 2,428 of 10,281 test probabilities differ, by at most 4.4×10⁻¹⁶; the AUC (0.7995334583278106) and the comparison with the deposited array (max |Δp| 4.4×10⁻¹⁶) are identical. Predicting the same model with `n_jobs=1` gives bit-identical arrays. This also explains the 4.4×10⁻¹⁶ residual against the deposited array. `n_jobs=-1` is kept because the protocol fixes it (Section 2.1); `proba_rf_retrained_seed42.npy` is therefore reproducible to floating-point precision, not bit-for-bit. All other outputs (MLP, XGBoost, the scaler and all model files) were byte-identical across runs.
- **Deviations:** none from the protocol. No amendment required.
- **Outputs:** listed with SHA-256 in `revision-results/MANIFEST_SHA256.txt` (9 files: 4 under `artifacts/models-revision/`, 5 under `revision-results/fidelity/`).

## 2026-11-24 — Section 3A(a): stacking correction impact (before vs after)

- **Protocol commit:** `16108b4`; Section 3 results committed in `e885309`.
- **Script:** `src/revision/section3A_a_stacking_before_after.py` (imports `MODELS` and `delong_test` from `src/run_validated_stats.py` unchanged; writes no `__pycache__`).
- **Inputs:** deposited arrays only (`artifacts/predictions/`). Identity check: `proba_stack_primary_original.npy` and `pred_stack_primary_original.npy` are byte-identical to their `_stack_original` counterparts (recorded in the output).
- **Provenance of "original":** `proba_stack_original.npy` reproduces the original `Stacking_Ensemble_CVD_GPU.ipynb` stored output (cells 27 and 41) on all five reported metrics (AUC 0.8005, accuracy 0.7335, F1 0.7171, precision 0.7546, recall 0.6831); that notebook saved it as `proba_stack.npy` (cell 43). The "0.8011" stacking AUC in `TabNet_CVD_Clean.ipynb` cell 41 is a hand-typed placeholder table ("Update these with your actual values…"), not the output of any run, and is not used.
- **Environment:** as Section 3, plus matplotlib 3.11.2 and scipy 1.18.1 (matplotlib is imported by `run_validated_stats.py` but not used by DeLong).
- **Bootstrap:** 2,000 paired resamples, `numpy.random.default_rng(42)`, sequential draws, one shared index vector per replicate (Section 3A(b)); 0 single-class replicates discarded.
- **Result:** corrected − original ΔAUC = −0.000110 (95% bootstrap CI −0.000820 to +0.000566; DeLong z = −0.308, p = 0.758). Both versions rank first among the 15 models; top-six membership unchanged. Full output: `revision-results/lowcompute/stacking_before_after.csv`.
- **Note:** the corrected stacking AUC bootstrap CI here (0.791751–0.808880, 2,000 resamples, seed 42) differs slightly from the published CI (0.791538–0.809095), which used a different resample count and seed; this is expected and is not a discrepancy.
- **Deviations / reruns:** none. Committed after author review (commit message "Section 3A(a): stacking before/after correction …").

## 2026-11-24 — Sections 3A(b)–3A(f)

- **Protocol commit:** `16108b4`; preceding results committed through `8f4bde9` (Section 3A(a)).
- **Scripts:** `src/revision/section3A_b_delong_effect_sizes.py`, `section3A_c_omnibus_roc.py`, `section3A_d_decision_curve.py`, `section3A_e_prevalence_transport.py`, `section3A_f_profile_collision.py`. Run in that order. `MODELS`, `delong_test`, `fast_delong` and `fdr_bh` are imported unchanged from `src/run_validated_stats.py`. All CSV/JSON outputs written with LF line endings; no `__pycache__` written.
- **Environment:** as Section 3A(a) (numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.18.1, matplotlib 3.11.2; Python 3.12.10, Windows). No GPU used.
- **3A(b):** 2,000 paired resamples, `default_rng(42)`, sequential draws, one shared index vector per replicate; 0 single-class replicates discarded. The Stacking Ensemble bootstrap CI (0.791751–0.808880) is identical to Section 3A(a), confirming both used the same replicates. DeLong p, BH q and ΔAUC reproduce the committed `results/tables/validated_delong_top6_bh.csv` and `validated_delong_vs_mlp_bh.csv` (max |Δp| 2.1×10⁻¹⁴, max |Δq| 4.4×10⁻¹⁵, ΔAUC exact). Pair order follows `run_validated_stats.py` (model A = higher primary AUC; vs-MLP family: model B = MLP).
- **3A(c):** one joint `fast_delong` call on all 15 models. Contrast row i = e_i − e_k against the last model in `MODELS` order (15-model test) and against the last of the six in `MODELS` order (top-six test). Both L S Lᵀ matrices full rank (14 and 5); **pseudo-inverse fallback not used**.
- **3A(d):** "exceeds both reference strategies" applied strictly (NB > treat-all and NB > 0) at each grid threshold; ranges are maximal runs of consecutive grid points. Below p_t ≈ 0.10 and above ≈ 0.85 the margins over the better reference strategy are ≤ 0.0005, so the fragmented edge ranges in `decision_curve_summary.csv` reflect near-ties, not meaningful benefit.
- **3A(e): AUC-unchanged check — 56 of 60 model × target cells pass (|Δ| < 1e-12); the 4 Naive Bayes cells do not (|Δ| = 1.542×10⁻⁵ at every target).** Cause, verified: the protocol's prescribed clip `np.clip(proba, 1e-6, 1 - 1e-6)` maps 344 Naive Bayes probabilities above 1 − 10⁻⁶ (320 distinct values) to a single value, creating ties; clipping alone changes the AUC by +1.542×10⁻⁵, while the logit shift without clipping leaves AUC exactly unchanged (Δ = 0). Decision Tree and k-NN also have values beyond the clip bounds, but they are exactly 0 or 1 (already tied), so clipping does not affect them. The method was not changed (the clip is prespecified); the failure is reported as found. PPV is undefined (NaN) where a model predicts no positives at threshold 0.5 after transport to low prevalence; this is expected behaviour, not an error.
- **3A(f):** cohort and test set built with the Section 3 functions (Sections 1.1–1.2); split identity check passed. Manuscript counts (3,333 shared profiles; 1,574 with both outcome labels) **reproduced exactly**. Grouping on the 10 recorded predictors gives the identical partition to the 13-feature grouping, as the protocol states.
- **Deviations / reruns:** none from the protocol. Committed after author review (commit message "Section 3A(b)-(f): …").

## 2026-11-24 — Section 3A(g): grouped haemodynamic permutation importance

- **Protocol commit:** `16108b4`; preceding results committed through `bd892aa` (Sections 3A(b)–(f)).
- **Script:** `src/revision/section3A_g_grouped_haemodynamic_permutation.py`.
- **Model:** `artifacts/models-revision/rf_seed42.joblib` (Section 3, variant C). **Data:** seed-42 `X_test_sc` (10,281 records) rebuilt with the Section 3 functions from `Data/Heart_disease_clean.csv` (same file and SHA-256 as Section 3); split identity check passed. Baseline AUC 0.7995334583, equal to the Section 3 retrained RF.
- **Environment:** as Section 3A(b)–(f); CPU (scikit-learn), per Section 6.
- **Loop order (protocol leaves the nesting open):** block — protocol code block exactly (`default_rng(42)`, 10 repeats). Single features — a fresh `default_rng(42)`, features in column order 0–12 as the outer loop and the 10 repeats as the inner loop, one `rng.permutation(n)` per feature per repeat (the nesting used by `sklearn.inspection.permutation_importance`). SD with ddof = 1.
- **Result:** block mean AUC drop 0.2129 (SD 0.0071); sum of the four single-feature drops (SBP 0.0538, MAP 0.0135, PP 0.0046, DBP 0.0025) = 0.0744, i.e. 34.9% of the block; block / sum = 2.86. Block ranks 1st among the block plus the nine non-haemodynamic features; Age 2nd; Cholesterol 3rd (also 3rd among the 13 single features).
- **Note:** RF predictions carry the ≤4.4×10⁻¹⁶ thread-order jitter recorded under Section 3 (`n_jobs=-1`); it does not affect the reported precision.
- **Deviations / reruns:** none from the protocol. Committed after author review, together with the Amendment 2 controls.

## 2026-11-24 — Section 3A(g), Amendment 2: independent and partly-redundant controls

- **Amendment:** Section 8, row 2, committed alone in `efb13a4` (committer time 2026-11-24T06:58:17Z) **before either control was run**.
- **Script:** `src/revision/section3A_g_controls.py`. Same Section 3 Random Forest, same seed-42 `X_test_sc`, 10 repeats. Each block permuted as one unit with the Section 3A(g) code, each with its own fresh `default_rng(42)`, so all three blocks receive the same ten row permutations. Single-feature importances recomputed with the Section 3A(g) nesting; they match `grouped_haemodynamic_permutation.csv` to 9.1×10⁻¹⁷. The haemodynamic block reproduces Section 3A(g) exactly (0.212913). Output file name `grouped_permutation_controls.csv` chosen here (the amendment names no file).
- **Redundancy (pairwise |Spearman ρ|, test set):** Control A max 0.170 (mean 0.077); Control B max 0.657 (mean 0.216); haemodynamic block max 0.921 (mean 0.700).
- **Result (block drop / sum of four singles / ratio):** Control A 0.0635 / 0.0610 / 1.04; Control B 0.0693 / 0.0614 / 1.13; haemodynamic block 0.2129 / 0.0744 / 2.86.
- **Deviations / reruns:** none. Committed after author review, together with Section 3A(g).

## 2026-11-24 — Section 4.1, Section 3A(h), Section 4.2 and Section 4.3

- **Protocol commit:** `16108b4` with amendments through `efb13a4`; preceding results committed through `a737c99`.
- **Environment (all of this entry):** the original Anaconda environment recorded in `environment/ORIGINAL_ENVIRONMENT.md`, used unchanged (nothing installed): Python 3.13.9, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, torch 2.6.0+cu124, SHAP 0.51.0, pytorch-tabnet 4.1.0, xgboost 3.2.0; NVIDIA GeForce GTX 1650 (CUDA). numpy/scikit-learn are imported before torch: importing torch first raises a duplicate-OpenMP-runtime error in this environment; the `KMP_DUPLICATE_LIB_OK` workaround was not used (the original notebooks did not use it either).
- **Section 4.1** (`section4_1_common_sample.py`): protocol code verbatim; drawn 2026-11-24T07:21:10Z, before any explainer or Section 3A(h) ran. `xai_common_sample_idx.npy` SHA-256 `1ac3a13250abb951e176b3283d073d009de41379958dab8d6ac0788ef9275924`; 1,000 unique sorted positions (13–10,277); 494 positive / 506 negative (0.494 vs 0.4944 in the test set). The script refuses to overwrite an existing sample. Every later script loads it through `src/revision/common_sample.py`, which checks the hash against the manifest.
- **Section 3A(h)** (`section3A_h_pp_map_removed.py`): identity checks passed (y_test vs deposited and vs 13-feature split; 11 shared test columns equal). 11-feature RF test AUC 0.799994 vs 13-feature 0.799533 (new value; no matching Table S7 row). **Cholesterol: rank 3 of the 11 shared features in the 13-feature model (iii) and rank 3 in the 11-feature model (i) — unchanged.** SBP's permutation importance rises from 0.056 to 0.173 when PP and MAP are removed.
- **Section 4.2** (`section4_2_pipelines.py`), run in the order requested by the author (1, 2, 3, 5, 4); output numbering follows the protocol. Loading check per model (full test set vs deposited `proba_*.npy`; recorded in `pipeline_run_records.json`): MLP max |Δp| 5.6×10⁻¹⁶; XGBoost 1.8×10⁻⁷ (float32 rounding; Section 3 model saved under xgboost 3.1.3, loaded under 3.2.0; best_iteration 185); TabNet 4.4×10⁻⁶ (GPU); SAINT exactly 0 (GPU, batch 256, fixed order); FT-Transformer 6.0×10⁻⁷ (GPU). All AUCs equal the deposited AUCs to ≤ 2×10⁻⁸.
  - XGBoost TreeSHAP explains the 186 best-iteration trees (additivity error 2.9×10⁻⁶; 0.17 against all 216 trees in the booster).
  - TabNet side check: the library formula applied to the **training** set reproduces the original notebook's stored TabNet importances on all 13 features to 4 decimals, confirming item 1 of `docs/CODE_MANUSCRIPT_DISCREPANCIES.md` (pytorch-tabnet 4.1.0 `fit()` computes `feature_importances_` from `X_train`).
  - SAINT: the corrected checkpoint's scaler was pickled under scikit-learn 1.8.0 and loads under 1.7.2 with an `InconsistentVersionWarning`; predictions reproduce the deposited array exactly, so it behaves identically.
  - Single-feature loop nesting for SAINT: features outer, repeats inner (as `SAINT_CVD_Complete.ipynb` cell 25), one `default_rng(42)`. SDs reported both ddof = 0 and ddof = 1.
  - FT-Transformer KernelSHAP: 25-record timing probe 0.268 s/record → projected 268 s for 1,000 (author's 6-hour stop rule not triggered); full run 271 s. The probe wrote no importance file; the full run reseeds NumPy at 42 before drawing the background, as the notebook does.
- **Section 4.3** (`section4_3_concordance.py`): **primary result.** Kendall's W (tie-corrected) = 0.836, χ²(12) = 50.14, p = 1.3×10⁻⁶; pairwise Spearman 0.610–0.945. Original unequal-sample ranks taken from the submitted Table 7; all 65 entries were verified against the notebooks' stored outputs, and recomputing from them reproduces the committed `results/tables/cross_pipeline_spearman_matrix.csv` exactly and W = 0.6571, χ² = 39.43. The committed file was read only (hash checked before and after). Heatmap text colours corrected after the first render (dark text on light cells); the rerun left all data outputs byte-identical.
- **Finding — original SAINT feature labels were misassigned.** In `SAINT_CVD_Complete.ipynb`, cell 25 (executed 16th) permutes columns of the canonical matrix built in cell 10 (`FEATURE_COLS`: …DBP, Cholesterol, Glucose, Smoking, Alcohol, Active, PP, MAP, RiskCount) but labels them with `feature_cols` from cell 4 (…DBP, PP, MAP, Cholesterol, Glucose, Smoking, Alcohol, Active, RiskCount). Positions 6–12 are therefore mislabelled in the original SAINT importance table and in the submitted Table 7 SAINT column (e.g. the value labelled "PP" is Cholesterol's; "cholesterol" is Smoking's; "alcohol" is PP's). The model and its predictions are unaffected. The prespecified Section 4.3 outputs use Table 7 as submitted, so `rank_comparison_original_vs_common.csv` SAINT "changes" include this labelling error. No analysis was changed; any corrected-label sensitivity analysis needs an amendment first.
- **Deviations / reruns:** Section 4.3 rerun once for the figure colour only. Committed after author review, together with the Amendment 3 decomposition.

## 2026-11-24 — Section 4.3, Amendment 3: decomposition of the concordance change

- **Amendment:** Section 8, row 3, committed alone and **pushed alone** in `4fd545d` (committer time 2026-11-24T08:04:12Z; GitHub CI run 45352991429 created 08:04:40Z, success) **before the analysis ran**. Outputs were written at 08:05:35Z.
- **Script:** `src/revision/section4_3_decomposition.py` (original Anaconda environment, as Section 4; SAINT check on GPU). Reads only; all existing `revision-results/xai/` outputs and `results/tables/cross_pipeline_spearman_matrix.csv` were hash-checked unchanged after the run.
- **Mislabelling verified four ways:** (a) the label printed at each position in `SAINT_CVD_Complete.ipynb` cell 25 equals `feature_cols[k]` from cell 4 (superseded order), while the matrix was built from `FEATURE_COLS` in cell 10; (b) the corrected vector, re-sorted, is exactly the originally reported set of values — only names move; (c) the submitted Table 7 SAINT column equals the ranks of the mislabelled vector; (d) the canonical-order model on the first 1,000 scaled test rows gives baseline AUC 0.81199 against the printed 0.8120. Positions 6–12 are mislabelled (mapping in `saint_label_correction.csv`).
- **Result (Kendall's W, tie-corrected):** (i) submitted 0.6571, χ²(12) = 39.43; (ii) original ranks with SAINT labels corrected 0.8382, χ²(12) = 50.29; (iii) common sample 0.8356, χ²(12) = 50.14. Sequential decomposition: label correction +0.1811 (101% of the change); common sample −0.0026 (−1%). SAINT Spearman with MLP / XGBoost / TabNet / FT-Transformer: (i) 0.319 / 0.330 / 0.187 / 0.214; (ii) 0.951 / 0.819 / 0.791 / 0.753; (iii) 0.945 / 0.824 / 0.714 / 0.786. Full matrices in `concordance_decomposition.json`.
- **Documentation:** item 4 added to `docs/CODE_MANUSCRIPT_DISCREPANCIES.md` (most severe of four); item 1's caveat replaced by the verification against pytorch-tabnet 4.1.0.
- **Deviations / reruns:** none. Committed after author review, together with Sections 4.1, 3A(h), 4.2 and 4.3.

## 2026-11-24 — Section 5: seed-42 anchor check

- **Protocol commit:** `16108b4` with amendments through `4fd545d`; preceding results committed through `ee64486` (CI run 45356482372, success).
- **Script:** `src/revision/section5_five_seed.py --anchor`. Original Anaconda environment (xgboost 3.2.0, lightgbm 4.6.0, catboost 1.2.10, torch 2.6.0+cu124, scikit-learn 1.7.2). **Device: GPU for every GPU-capable component** (XGBoost `cuda`, LightGBM `gpu`, CatBoost `GPU`; GTX 1650, driver 576.02), set explicitly with a GPU assertion before every fit; RF and meta-learner on CPU. Each component was confirmed to train on the GPU before the run.
- **Result: PROCEED.** Derived tree counts 186 / 103 / 217 (best iterations 185 / 102 / 216) — **identical to the published counts**; structural guard not breached. Seed-42 stacking AUC 0.800561 vs deposited 0.800367 (|ΔAUC| 0.000194), Pearson r 0.99926 — fidelity gate passed. Standalone XGBoost and CatBoost test AUCs equal the deposited arrays' AUCs (0.8002378, 0.8000920); standalone LightGBM 0.7995317. The deposited corrected stacking was produced with CPU base learners; this run uses GPU base learners, which explains the small stacking difference.
- **Wall time:** 57 s (XGBoost 0.8 s, LightGBM 2.9 s, CatBoost 14.6 s, stacking 38.8 s).
- **Held before seed 101:** the SAINT notebook's `model.state_dict().copy()` is a shallow copy, so the executed code restored the last-epoch weights (original run: best validation epoch 19, early stop at 29; the deposited checkpoint holds the epoch-29 weights). The Section 5 SAINT restore mode (`final` = as executed; `best` = as described) awaits the author's decision, to be logged as an amendment before any full seed runs.
- Committed with the full Section 5 outputs.
- CatBoost wrote a `catboost_info/` log folder into the repository root during the anchor (the notebook leaves file writing on); it was deleted, and the standalone CatBoost fit now sets `allow_writing_files=False` (logging only; no effect on the model).
- **⚑ MANUSCRIPT ACTION — one explanatory sentence needed:** §5's seed-42 stacking AUC (0.800561) differs from the deposited value reported in Table 4 (0.800367) because the deposited corrected stacking was computed with **CPU** base learners (`src/run_corrected_stacking.py`), whereas §5 runs **GPU throughout** under the protocol's device-consistency rule (Section 5.1). |ΔAUC| = 0.00019, Pearson r = 0.99926 (fidelity gate passed). The standalone XGBoost and CatBoost seed-42 AUCs equal the deposited values exactly, and the tree counts (186 / 103 / 217) are identical, so the difference arises in the stacking base learners' device, not in the pipeline.

## 2026-11-24 — Section 5: Amendment 4 and seed runs

- **Amendment 4** (Section 8, row 4): committed alone and **pushed alone** in `d5d795f` (committer time 2026-11-24T08:44:50Z; GitHub CI run 45358855898 created 08:45:08Z, success) **before any seed beyond the anchor ran**. (a) SAINT restore AS EXECUTED (`--saint-restore final`; the script refuses any other value). (b) Seed-42-only diagnostic retaining true best-epoch weights by deepcopy; reported alongside, feeds no Section 5 result.
- **Seed 101** started 2026-11-24T08:46:01Z, alone, on the GPU (all components), as Section 5.1's compute-budget rule requires.
- **Discrepancy record:** item 5 (SAINT final-epoch weight restoration; §3.7.5, Appendix Table S10) added to `docs/CODE_MANUSCRIPT_DISCREPANCIES.md`.
- **Seed 101 finished** 2026-11-24T08:55:09Z. **Total wall time 532 s (8.9 min)** — far below the 8-hour (28,800 s) compute-budget limit, so the seed reduction is **not** triggered; all five seeds run with all six models, in the order 42, 202, 303, 404. Per model: XGBoost 1.1 s, LightGBM (standalone) 3.2 s, CatBoost 21.1 s, stacking 55.6 s, RF 3.3 s, FT-Transformer 114.9 s, SAINT-inspired 331.6 s. Stacking tree counts at seed 101: 188 / 115 / 355. No `catboost_info/` written.
- **§5.1 compute-budget gate — evaluated.** Seed 101 ran alone, as required, and completed in **532.4 s (8.9 min)** against the **8-hour (28,800 s)** threshold. The three-seed fallback was **not** invoked; all five seeds proceed with all six models. Measured per-model wall time at seed 101: XGBoost 1.08 s; LightGBM (standalone) 3.19 s; CatBoost 21.09 s; stacking 55.63 s; Random Forest 3.32 s; FT-Transformer 114.95 s; SAINT-inspired 331.57 s; total 532.44 s (from the start of the first model fit to the end of the last test prediction, excluding setup and data loading). Recorded as `exceeds_eight_hours: false` in `five_seed_run_manifest.json`.
- **Seed 42** ran 08:55:32–09:02:15Z (388.9 s for RF, FT-Transformer and SAINT; the anchor's boosters and stacking were reused, 57.1 s). Ranks: Stacking 0.80056, XGBoost 0.80024, CatBoost 0.80009, FT-Transformer 0.79991, SAINT-inspired 0.79959, RF 0.79953 (spread 0.00103). Against the deposited arrays: XGBoost and SAINT-inspired reproduce **exactly** (max |Δp| 0), CatBoost to 1.8×10⁻⁹, RF to 4.4×10⁻¹⁶; FT-Transformer AUC 0.79991 vs 0.79977 (best epoch 29 vs the published 30; its training is not bit-reproducible on GPU); stacking 0.80056 vs 0.80037 (CPU vs GPU base learners, see the manuscript-action note above). SAINT retraining reproduced the original trajectory exactly: best validation epoch 19 (0.80267), early stop at 29, epoch-29 weights used.
- **Amendment 4(b) diagnostic (seed 42 only; feeds no Section 5 result):** SAINT test AUC with the **best-epoch (19)** weights **0.80014**, against **0.79959** with the final-epoch (29) weights actually used — the shallow-copy defect (discrepancy item 5) cost **0.00055** AUC at the primary split. With best-epoch weights SAINT would rank 4th rather than 5th at seed 42.
- **Seeds 202, 303, 404** ran 09:02:15–09:20:36Z (285 s, 388 s, 392 s), each exit 0, GPU throughout, no `catboost_info/`. Run order recorded in the manifest: anchor_seed42, seed101, seed42, seed202, seed303, seed404. Stacking tree counts by seed (XGBoost/LightGBM/CatBoost): 42: 186/103/217; 101: 188/115/355; 202: 96/89/197; 303: 114/90/256; 404: 188/131/181. SAINT stopped at epochs 29/28/15/28/27 with final-epoch weights used throughout (Amendment 4(a)).
- **Summary** (`src/revision/section5_summarise.py`): leader per seed — 42 Stacking, 101 CatBoost, 202 Stacking, 303 Stacking, 404 Stacking. **Prespecified rule (Section 5.2): Outcome A** (two distinct leaders). Stacking ranked first at 4 of 5 seeds (mean rank 1.2); its margin over the best other model was +0.00032, −0.00021, +0.00019, +0.00066, +0.00031. Kendall's W of the model rankings across seeds 0.781, χ²(5) = 19.51, p = 0.0015. Between-seed SD per model 0.00080–0.00172; within-seed spread among the six models 0.00103–0.00323. Figure legend moved below the axes after the first render; the rerun left every data output byte-identical.
- **⚑ AUTHOR DECISION NEEDED — the prespecified Outcome A wording does not fit the data.** Its second sentence states that "between-seed AUC standard deviations ([range]) exceeded the within-split spread among the leading models ([range])". Here the between-seed SDs (0.00080–0.00172) are **smaller** than the within-split spreads (0.00103–0.00323), so that sentence would be false if filled in. The rule's outcome (A) stands as prespecified; how to word it is an interpretation choice for the author, to be logged as an amendment before the manuscript text is written. Also relevant to the manuscript: the published split-sensitivity SDs (0.0038–0.0042, §4.5) are not reproduced here (0.0008–0.0017, different seeds and model set), so the "about five times the top-six spread" statement needs revisiting.
- Committed with the full Section 5 outputs, after author review.

## 2026-11-24 — Amendment 5 (POST HOC): replacement for the ill-posed Outcome A comparison

- **Audit before the amendment:** no Amendment 5 existed before this entry (the author's working notes called it "Amendment 6"; the author chose to number it 5 to keep the log sequential). Nothing on between-seed vs within-seed reporting was committed or pushed before the Section 5 summary ran (first run just after 09:20:36Z; legend-only rerun 09:24:36Z). **These quantities are post hoc and must not be described as prespecified.**
- **Amendment:** Section 8, row 5, committed and **pushed alone** in `dde58e609672f77f07479ae8f68bc311561c3614` (committer time 2026-11-24T11:07:05Z; GitHub CI run 45381229810 created 11:07:21Z, success). The commit changes exactly two files and exactly one checksum line (`docs/ANALYSIS_PROTOCOL.md`); its manifest contains no Section 5 output.
- **Script:** `src/revision/section5_posthoc_amendment5.py` → `five_seed_posthoc_amendment5.json`. Reads only the five-seed AUC matrix.
- **Results:** (i) between-seed SD mean 0.00127 (0.00080–0.00172); (ii) within-seed SD mean 0.00082 (0.00039–0.00144); (iii) ratio 1.548; (iv) mean ranges 0.00321 vs 0.00196, ratio 1.638; (v) seed-effect SD 0.00122, model-effect SD 0.00076 (ddof = 1), ratio 1.594; residual SD 0.00044 with divisor 29 (0.00043 with divisor 30; 0.00053 with the two-way ANOVA residual df 20); SS shares seed 63.750%, model 26.148%, residual 10.102%; (vi) mean ranks Stacking 1.2, XGBoost 2.6, CatBoost 2.6, FT-Transformer 4.0, SAINT-inspired 5.4, RF 5.2. Kendall's W across seeds 0.7806, χ²(5) = 19.514, p = 0.00154 (H0: the five seeds' rankings are mutually independent).
- **Comparison with the author's independent values:** agree to the fifth decimal on every quantity except two. (1) **Residual SD:** the author's 0.00044 matches only the divisor-29 definition; the amendment text does not fix the divisor, and the conventional two-way residual SD (df 20) is 0.00053. (2) **Seed SS share:** 63.7498% rounds to **63.7%**, not 63.8%. Note: the author's values were visible in the same message as the task, so this computation was not blind; it was done in code that takes no input from them.

## 2026-11-24 — Amendment 6 (POST HOC): retraining as a variance stabiliser (manuscript §5.6)

- **Anomaly:** the Section 5 between-seed AUC SDs (0.00080–0.00172) were about three times smaller than the per-seed bootstrap SE (~0.0044) implies for a single test set of 10,281. The published 0.0038–0.0042 (§4.5) has no computation behind it anywhere in the repository or the Q1 package; it first appears as hard-coded text (`apply_results_revisions.py`), so it is not used as a reference here.
- **Amendment:** Section 8, row 6, committed and **pushed alone** in `9a1b366ab02ada3534dc2fb5c5ae2ffe7904dd23` (committer time 2026-11-24T12:39:42Z; GitHub CI run 45395710825 created 12:40:00Z, success) **before quantities (i)–(iv) were written to the repository**. The commit changes exactly two files and exactly one checksum line (`docs/ANALYSIS_PROTOCOL.md`). **These quantities are post hoc and must not be described as prespecified.** The diagnostic below was first run from a scratch directory before the amendment, at the author's request ("diagnostic only, no retraining, commit nothing"); the repository script reproduces it.
- **Script:** `src/revision/section5_posthoc_amendment6.py --data-file <stage-1 CSV>` (original Anaconda environment; FT/SAINT inference on the GPU) → `five_seed/five_seed_posthoc_amendment6.json`. No retraining: it reads the saved Section 5 arrays, the saved seed-42 models and the stage-1 CSV. The 200 draws in (ii) use `train_test_split(idx, test_size=0.15, stratify=y, random_state=k)` for **k = 1000…1199**, recorded so the result reproduces.
- **Split check (first):** the five test sets are genuinely different — pairwise overlap 0.139–0.155 (≈ 0.15 expected for independent 15% draws); each saved split equals the split recomputed from its seed; each `y_test_seed{S}.npy` equals the labels at its indices; every Section 5 AUC reproduces on its own `y_test`.
- **(i) Reference — Hanley–McNeil SE** at AUC 0.80, n = 10,281 (5,083 positive / 5,198 negative; positive rate 0.49441): **0.00437**. Cross-check (labelled as such, not a replacement): DeLong SE from each seed-42 model's predictions 0.00434–0.00435. (The scratch run evaluated Hanley–McNeil at each fixed model's leaky AUC level, 0.810 / 0.815, giving 0.00427 / 0.00422; the amendment fixes AUC ≈ 0.80, hence 0.00437 here.)
- **(ii) Corroboration — fixed seed-42 model over 200 drawn test sets:** SD **0.00433** (XGBoost), **0.00428** (Random Forest). Leakage caveat: ~70% of each drawn test set was in that model's training data, so the AUC level (0.810 / 0.815) is inflated; only the SD is interpretable.
- **(iii) Contrast — between-seed SD, retrained at each split (Section 5):** Stacking 0.00139, XGBoost 0.00148, CatBoost 0.00172, FT-Transformer 0.00080, SAINT-inspired 0.00090, Random Forest 0.00132.
- **(iv) Ratio (iii)/(i):** Stacking 0.318, XGBoost 0.339, CatBoost 0.393, FT-Transformer 0.183, SAINT-inspired 0.205, Random Forest 0.301. Each (iii) rests on five values (relative uncertainty ≈ 1/√8 ≈ 35%), so the ratios are indicative, not precise.
- **Partial cross-evaluation (s = 42 row only):** **Section 5 did not save model objects** (only predictions, splits and labels), so the only models available are the seed-42 ones: XGBoost, Random Forest and SAINT-inspired (identical to Section 5's seed-42 models) and the deposited original FT-Transformer (not Section 5's retrain). CatBoost and stacking have no saved model. This is why the cross-evaluation covers seed 42 only. SD over the four other seeds' test sets: XGBoost 0.00197, Random Forest 0.00157, SAINT-inspired 0.00123, FT-Transformer 0.00154 (mean 0.00158, four values each). About 70% (0.698–0.704) of each of those test sets was seed-42 training data, so these cells leak and are not an independent estimate.
- **Capacity table (data only; no relationship fitted with five seeds):** per seed, the six-model mean AUC with XGBoost / LightGBM / CatBoost best iterations, stacking trees, and FT / SAINT best and run epochs — 42: 0.79999, 185/102/216, 186/103/217, FT 29/49, SAINT 19/29; 101: 0.80248, 187/114/354, 188/115/355, FT 24/44, SAINT 18/28; 202: 0.80090, 95/88/196, 96/89/197, FT 22/42, SAINT 5/15; 303: 0.80018, 113/89/255, 114/90/256, FT 15/35, SAINT 18/28; 404: 0.79927, 187/130/180, 188/131/181, FT 22/42, SAINT 17/27.
- **Conclusion (descriptive, as the amendment specifies):** the anomaly is not a split artefact — the splits are distinct and correctly used. A fixed model's AUC varies across test sets by about the analytic SE ((ii) ≈ (i)), whereas models retrained at each split vary by about 0.18–0.39 of it ((iii)/(i)). The reduction is attributed to retraining as a whole; no mechanism (in particular, not early stopping) is attributed, and no interval estimates are given (Amendment 5). How this enters manuscript §5.6 is the author's decision; no manuscript text was changed.
- **Deviations / reruns:** none beyond moving the scratch diagnostic into the repository. Outputs written with LF line endings.

## 2026-11-24 — Amendment 7 (prespecified): re-execution of two undeposited §4.5 analyses

- **Amendment:** Section 8, row 7, committed and **pushed alone** in `4136157bb55c8768a6f3cfed2ddbcdbfb7a061ea` (committer time 2026-11-24T12:58:52+06:00; GitHub CI run 45398767013 created 12:58:58Z, success) **before either analysis ran**. The commit changes exactly two files and exactly one checksum line (`docs/ANALYSIS_PROTOCOL.md`). Status: **prespecified** — written and pushed before execution, unlike Amendments 5 and 6.
- **Rationale:** Appendix Table S8 of the submitted manuscript records "Not retained; reported descriptively" for the Random Forest learning curve and the feature-profile overlap analysis. Both are cheap to re-execute, and depositing their outputs removes two undeposited claims from the paper.
- **Script:** `src/revision/section4_5_robustness_reexecution.py --data-file <stage-1 CSV>` (original Anaconda environment; XGBoost on GPU, asserted before fitting, no silent CPU fallback). Reuses Section 3's cohort/split/model functions. Outputs: `revision-results/lowcompute/rf_learning_curve.csv`, `revision-results/lowcompute/profile_disjoint_overlap.csv`, LF line endings.
- **(a) Random Forest learning curve.** Section 3 Random Forest config, primary seed-42 split, training fractions 10/25/50/75/100%, five stratified subsamples per fraction (`train_test_split(train_size=frac, stratify=y_train, random_state=k)`, k = 1..5), scored on the fixed primary test set. At 100% a stratified subsample of the full training set is the full training set itself for every draw, so a single fit is reported and SD = 0 by construction, not from five independent fits. **Result:** mean AUC 0.79250 (SD 0.00123) at 10%; 0.79519 (0.00082) at 25%; 0.79773 (0.00094) at 50%; 0.79863 (0.00026) at 75%; 0.79953 (SD 0, single fit) at 100%. Against the original values quoted for comparison only (0.7942 at 10%, 0.7995 at 100%), the new values differ by −0.0017 and −0.0000, within the fraction's own between-subsample SD at 10% (0.0012) and effectively unchanged at 100%. The new values stand; the originals are not reproducible and were not treated as a target.
- **(b) Feature-profile overlap.** "Profile" is the exact tuple of the 10 recorded predictors, the same definition used in §3A(f) (profile_collision_bound.csv), where the 10-predictor and 13-feature groupings give an identical partition. Profile groups (63,142 distinct, over the full 68,534-row cohort) were shuffled with `random_state=42` and assigned whole to the test partition, greedily, until the cumulative test fraction was as close as possible to 0.15 (the primary split's test fraction) without splitting a group: achieved test fraction 0.149999 (10,280 of 68,534 rows). The remaining pool was split 0.1765 stratified (`random_state=42`, the protocol's own §1.2 ratio) into train (47,972 rows) and validation (10,282 rows) for XGBoost's early stopping; this validation carve-out is not specified by the amendment text and reuses the established ratio for consistency. A fresh `StandardScaler` was fit on this split's training partition only. Positive rate: train 0.49475, validation 0.49475, test 0.49270 — all close to the cohort rate, unlike a group-held-out split by an unbalanced criterion. Profile-disjointness was checked programmatically (0 profiles in both partitions) before any model was fit. **Result:** Random Forest AUC 0.80304 (original 0.8100, Δ −0.00696); MLP AUC 0.80145 (original 0.8052, Δ −0.00375); XGBoost AUC 0.80344 (original 0.8116, Δ −0.00816; best_iteration 121, GPU). All three re-executed AUCs are lower than the originally reported profile-disjoint values and closer to the primary-split AUCs (~0.80), i.e. this re-execution does not reproduce the original analysis's elevated AUCs; the manuscript's own caveat on that finding ("the higher AUCs do not prove that overlap was harmless; the direction of this change may reflect differences in test-set composition") is not supported by this re-execution's partition. The new values stand; the originals are not reproducible and were not treated as a target. No stop condition was specified or triggered.
- **Deviations / reruns:** none. The exact profile-group assignment algorithm and the validation carve-out are design choices not fixed by the amendment text; both are stated above and in the script's docstring so the run is reproducible from the seeds given.

## 2026-11-24 — Amendment 8 (prespecified): bounded attempt to reproduce the withdrawn SDs

- **Amendment:** Section 8, row 8, committed and **pushed alone** in `5fc0f37671b2b1bc9f5d5493ba3fafba7e32b120` (committer time 2026-11-24T19:15:11+06:00; GitHub CI run 45401526035 created 13:15:18Z, success) **before either configuration ran**. The commit changes exactly two files and exactly one checksum line (`docs/ANALYSIS_PROTOCOL.md`). Status: **prespecified** — written and pushed before execution.
- **Script:** `src/revision/section5_amendment8_bounded_reproduction.py --data-file <stage-1 CSV>` (original Anaconda environment; XGBoost/LightGBM/CatBoost on GPU, asserted before every fit, no silent CPU fallback). Outputs: `revision-results/five_seed/amendment8_bounded_reproduction.json`, `revision-results/five_seed/amendment8_per_seed_auc.csv`, LF line endings.
- **Splits:** `section5_five_seed.split()` imported directly, so the splits are bit-identical to the deposited Section 5 splits. Checked programmatically against `y_test_seed{S}.npy` at all five seeds: PASS.
- **Configuration A (per-split refitting, matches §5).** XGBoost, LightGBM (standalone), CatBoost and Random Forest reuse the already-deposited `revision-results/five_seed/proba_*_seed{S}.npy` arrays, since §5 used this exact procedure, these exact seeds and this exact split function — refitting would reproduce the same arrays at the cost of GPU time. Only MLP (not part of §5's model set) was fit fresh, with `early_stopping=True` (published config), giving `n_iter_` 38/27/25/35/19 at seeds 42/101/202/303/404.
- **Configuration B (fixed capacity).** XGBoost 186, LightGBM 103, CatBoost 217 estimators/iterations at every seed, no eval_set, no early stopping (the published counts, already established in §5 as equal to the seed-42 derived counts). Random Forest has no capacity-selection step in either configuration (n_estimators fixed at 300 throughout the protocol), so its result is identical to Configuration A by construction and the same array is reused. MLP's iteration count was fixed at Configuration A's own seed-42 value (38), `early_stopping=False`, `n_iter_no_change=39` so training-loss convergence could not truncate it early; all five seeds ran the full 38 iterations (`n_iter_` 38/38/38/38/38 — no truncation).
- **Results (mean AUC, SD ddof=1, over the five seeds):**

  | Model | Config A mean (SD) | Config B mean (SD) |
  |---|---|---|
  | XGBoost | 0.80109 (0.00148) | 0.80122 (0.00156) |
  | LightGBM | 0.80060 (0.00168) | 0.80062 (0.00163) |
  | CatBoost | 0.80112 (0.00172) | 0.80168 (0.00155) |
  | Random Forest | 0.79984 (0.00132) | 0.79984 (0.00132) — identical by construction |
  | MLP | 0.79835 (0.00156) | 0.79891 (0.00143) |

  Configuration A: mean-AUC range [0.79835, 0.80112], SD range [0.00132, 0.00172]. Configuration B: mean-AUC range [0.79891, 0.80168], SD range [0.00132, 0.00163]. Submitted (quoted for comparison only, not a target): mean AUC [0.7958, 0.7988], SD [0.0038, 0.0042]. Analytic Hanley–McNeil SE (Amendment 6): 0.00437.
- **Binding conclusion (reported as instructed, with no adjustment toward 0.0038–0.0042): "not reproduced under either prespecified configuration."** Neither configuration's SD range overlaps the submitted 0.0038–0.0042; both configurations give SDs close to §5's observed range (0.0008–0.0017), not to the submitted figure or to the analytic SE (0.0044). The prespecified expectation — that Configuration B (fixed capacity) would approach the analytic SE while Configuration A stayed near §5's range — was **not met**: Configuration A and B give materially the same between-split SDs for every model (differences 0.00001–0.00017), including Random Forest, whose two "configurations" are identical by construction. No third configuration was attempted, per the amendment's binding rule.
- **Secondary use (Amendment 6 matched comparison):** mean SD across models, Configuration A 0.00155, Configuration B 0.00150 — materially equal. Because capacity selection (early stopping vs fixed trees/epochs) makes almost no difference here, while Amendment 6 found retrained §5 models varying far less than a single fixed model evaluated on 200 drawn test sets (ratio 0.18–0.39), the stabilising effect identified in Amendment 6 is better attributed to **retraining the model on each split's own training data** (which both Configuration A and B do) than to **per-split early stopping specifically** (the one axis on which A and B differ) — consistent with Amendment 6's own statement that the effect is attributed to retraining as a whole, not to early stopping.
- **Deviations / reruns:** the script was run twice; the first run's summary JSON omitted the MLP `n_iter_` and Random Forest provenance fields from the aggregated section (present in the underlying row data but not carried into the written summary). The script was corrected to retain them and rerun before any output was deposited; no numeric result changed between the two runs. No manuscript text was changed.

## 2026-11-25 — Correction to the Amendment 8 output; manuscript Figure 6 regenerated

- **Amendment 8 correction (reporting error, no analysis change):** in `five_seed/amendment8_bounded_reproduction.json` (committed in `e5e6841`), the fields `secondary_use_amendment6_matched_comparison.mean_sd_configuration_A` / `_B` were computed as the midpoint of each configuration's SD range (0.0015174 / 0.0014726), not the mean over the five models that their names state. They now hold the means over the five per-model between-split SDs (ddof = 1) already recorded in the same file: **0.0015505 (A) and 0.0014960 (B)**, with a `mean_sd_definition` field added. The values were recomputed from the stored per-model SDs; no model was refitted, and no other value in the file changed. `section5_amendment8_bounded_reproduction.py` now computes the means correctly. The Amendment 8 RUN_LOG entry above already reported the correct means (0.00155 / 0.00150), so neither it nor the binding conclusion changes.
- **Manuscript Figure 6 regenerated:** `src/revision/figure6_rank_heatmap.py` → `results/figures/main/Figure_6_Cross_Pipeline_Rank_Heatmap.png`, drawn from the committed Section 4.3 common-sample rank matrix (`revision-results/xai/rank_matrix_common_sample.csv`). It is a figure only, with no new analysis. It replaces the submitted Figure 6, which showed the mislabelled SAINT-inspired ranks (discrepancy item 4). No source code for the submitted figure exists, so its style was matched from the image: the colour map, cell borders, labels, colour bar and aspect ratio (1100 × 886), with the first title line inside the top band the manuscript crops (3.583%). The baked-in title now reads "Figure 6. Cross-Pipeline …", and the anomaly line was removed because both anomalies came from the labelling defect.

## 2026-11-25 — Amendment 9 (prespecified): correlation-aware attribution, XGBoost pipeline

- **Original analysis (reported before the amendment):** the submitted XGBoost TreeSHAP ranking used `shap.TreeExplainer(xgb_model)` followed by `explainer.shap_values(X_test)` (`Stacking_Ensemble_CVD_GPU.ipynb` cell 29; SHAP 0.51.0 per `Versions.ipynb`). The call passes no background data and no `feature_perturbation`, so SHAP's default `"auto"` resolves to **`tree_path_dependent`**. Section 4.2 used the same call.
- **Amendment:** Section 8, row 9, committed and **pushed alone** in `9c9f8b5d0eada3bf8cf055a2dce78d6107a8dd37` (committer time 2026-11-25T02:01:47+06:00; GitHub CI run 45476442991 created 2026-11-24T20:01:53Z, success) **before any run**. The commit changes exactly two files and one checksum line. Before pushing, the author approved adding a run specification (background, output scale, hierarchy construction, evaluation budget, ranking rule) and correcting the rationale sentence on deterministic predictors.
- **Script:** `src/revision/amendment9_correlation_aware_attribution.py --data-file <stage-1 CSV>` (original Anaconda environment; shap 0.51.0, xgboost CPU inference). Outputs: `xai/amendment9_attribution_by_feature.csv` and `xai/amendment9_correlation_aware_attribution.json`, LF line endings.
- **Inputs:** the seed-42 XGBoost model explained on the Section 4.1 common sample (n = 1,000), raw log-odds margin, with 200 training rows as background.
- **Checks:**
  - All three attributions add up to the same best-iteration margin: max error 1.9×10⁻⁶ (interventional), 2.9×10⁻⁶ (tree_path_dependent), 1.3×10⁻¹⁵ (Partition).
  - `tree_path_dependent` reproduces the deposited Section 4.2 XGBoost TreeSHAP importances (max |Δ| 4.5×10⁻⁹).
  - The Partition hierarchy was fully expanded: values for the first 50 records are identical at 2,000 and 4,000 evaluations. Partition run time was 156 s.
- **(a) TreeSHAP, interventional vs tree_path_dependent:** Spearman between the rankings **0.9835**.
  - Ranks change by at most one place. Cholesterol (3 vs 4), Smoking (10 vs 11) and PP (6 vs 7) rank higher under interventional; Active (7 vs 6), MAP (4 vs 3) and RiskCount (11 vs 10) rank lower. Every other feature keeps its rank.
  - Top five under interventional: SBP 0.649, Age 0.237, Cholesterol 0.233, MAP 0.214, BMI 0.113.
- **(b) Partition (Owen values):** Spearman with interventional **0.9945**, with tree_path_dependent **0.9725**.
  - Ranking: SBP, Age, Cholesterol, MAP, BMI, PP, Glucose, Active, DBP, Smoking, RiskCount, Alcohol, Gender.
  - Dendrogram (|ρ| at each merge): SBP+MAP 0.927; +DBP 0.830; Cholesterol+RiskCount 0.654; +PP 0.549 (completing the haemodynamic cluster); Glucose joins Cholesterol/RiskCount 0.479; Smoking+Alcohol 0.341; BMI joins the haemodynamic cluster 0.254; Gender joins Smoking/Alcohol 0.253; Age joins the BMI/haemodynamic cluster 0.175; Active joins Glucose/Cholesterol/RiskCount 0.162; the top two merges at 0.103 and 0.056.
- **(c) Haemodynamic set {SBP, DBP, PP, MAP}:** summed mean |attribution| (shares SBP / DBP / PP / MAP):

  | Method | Sum | Share of all 13 | SBP | DBP | PP | MAP |
  |---|---|---|---|---|---|---|
  | interventional | 0.9526 | 55.7% | 68.1% | 3.3% | 6.1% | 22.5% |
  | tree_path_dependent | 0.9496 | 55.1% | 69.5% | 2.8% | 4.9% | 22.8% |
  | Partition (Owen) | 0.9555 | 55.6% | 68.2% | 3.2% | 6.0% | 22.6% |
- **Against the prespecified expectation (reported as obtained, per the binding rule):**
  - *Total similar across methods:* **met** (0.9496–0.9555).
  - *Distribution among the four members differs:* **not met.** All three methods divide the set almost identically: SBP 68–70%, MAP about 23%, PP 5–6%, DBP 3%.
  - The correlation-aware variants therefore do not redistribute attribution within the haemodynamic set; DBP stays ninth of 13 under every method.
  - This is not a direct test of the grouped-permutation result (Section 3A(g)). There, single-feature permutation importances summed to 35% of the block's importance. SHAP values are additive by construction, so the members' attributions always sum to the set's, and no comparable shortfall can arise here.
  - Whether the manuscript's §5.4 wording on DBP needs revising in the light of (c) is for the author to decide.
- **Deviations / reruns:** none. No manuscript text was changed.

## 2026-11-25 — Amendment 11 (prespecified): gender-stratified performance

- **Amendment:** Section 8, row 11, committed and **pushed alone** in `3e2ef42e0c6fc055a80a29f1c4ba355eaacc234e` (committer time 2026-11-25T02:31:29+06:00; GitHub CI run 45481705391 created 2026-11-24T20:31:35Z, success) **before the run**. The commit changes exactly two files and one checksum line. The run specification (deposited probability arrays, threshold 0.5, Section 3A(b) bootstrap resampled within group) was appended to the author's text, as for Amendment 9. Row 10 is reserved for the NHANES amendment.
- **Background:** the existing per-gender output is notebook output, not a deposited file: cell 113 of `Heart_Disease_With_Optuna_GPU_Optimized.ipynb` (`group_metrics`) for "MLP (Optuna)" on that notebook's own 10,280-record test partition, outside the primary benchmark. The submitted manuscript instead states that no fairness analysis was performed (§5.6; Table S14).
- **Script:** `src/revision/amendment11_gender_stratified.py --data-file <stage-1 CSV>` → `lowcompute/gender_stratified_performance.csv` and `.json`, LF line endings. No model is refitted.
- **Checks:**
  - The split identity check passed.
  - The 0.5-threshold predictions equal the deposited `pred_*.npy` arrays for all six models.
  - The overall AUCs reproduce Table 4.
  - No bootstrap replicate was discarded.
- **Groups:** female (Gender = 0) n = 6,749, prevalence 0.4937; male (Gender = 1) n = 3,532, prevalence 0.4958.
- **Results** (AUC [95% CI], female vs male; male − female):

  | Model | Female AUC | Male AUC | Δ |
  |---|---|---|---|
  | Stacking Ensemble | 0.7971 [0.7867–0.8081] | 0.8064 [0.7921–0.8214] | +0.0093 |
  | XGBoost | 0.7971 [0.7868–0.8082] | 0.8062 [0.7920–0.8211] | +0.0091 |
  | CatBoost | 0.7973 [0.7870–0.8083] | 0.8052 [0.7913–0.8206] | +0.0078 |
  | FT-Transformer | 0.7961 [0.7855–0.8069] | 0.8071 [0.7929–0.8223] | +0.0110 |
  | SAINT-inspired | 0.7970 [0.7863–0.8078] | 0.8047 [0.7904–0.8198] | +0.0077 |
  | Random Forest | 0.7965 [0.7862–0.8073] | 0.8058 [0.7918–0.8210] | +0.0093 |

  Accuracy, precision, recall, false positive rate and positive prediction rate per group are in the CSV.
  - Across the six models, accuracy is 0.730–0.733 for women and 0.734–0.737 for men.
  - False positive rate is 0.207–0.249 for women and 0.198–0.237 for men.
  - Positive prediction rate is 0.433–0.478 for women and 0.433–0.469 for men.
- **Interpretation:** descriptive only, as the amendment specifies; no claim of fairness or its absence is made. The between-group difference is a point estimate. Each group's CI overlaps the other's for every model, but no test of the difference was prespecified and none is reported.
- **Deviations / reruns:** none. No manuscript text was changed.

## 2026-11-25 — Manuscript Figure 5 regenerated; correction to the Section 3A(d) note

- **Figure 5 regenerated:** `src/revision/figure5_learning_curve.py` → `results/figures/main/Figure_5_RF_Learning_Curve.png`, drawn from the committed Amendment 7 output (`lowcompute/rf_learning_curve.csv`; mean AUC 0.79250 / 0.79519 / 0.79773 / 0.79863 / 0.79953). Figure only, no new analysis. Style matched from the submitted image (2070 × 1466 px, 300 dpi, matplotlib defaults), whose source code does not exist. The title now reads "re-executed; one fit at full size", because the full-size point is a single fit (SD 0 by construction).
- **Correction (reporting error in this log, no analysis change):** the Section 3A(d) entry above states that "below p_t ≈ 0.10 and above ≈ 0.85 the margins over the better reference strategy are ≤ 0.0005". Recomputed from the deposited `decision_curve_net_benefit.csv`:
  - The best top-six margin is at most 0.00046 below 0.10 and at most 0.00049 from 0.89 upward.
  - At p_t 0.86–0.88 it reaches **0.0082**, so the statement is wrong there. The correct bounds are "below 0.10 and above 0.88".
  - All six leading models exceed both reference strategies throughout 0.10–0.84.
  - The largest between-model net-benefit difference is 0.0120 at 0.85 over the whole grid and 0.0108 at 0.77 within 0.10–0.84. The mean over the grid is 0.0037.
  - The original line is left in place, as for the other corrections in this log.

## 2026-11-25 — Amendment 10 (prespecified): external validation on NHANES

- **Amendment:** Section 8, row 10, committed and **pushed alone** in `8867e052118999347fa70edf0117ac469ff8e1c9` (committer time 2026-11-25T02:44:52+06:00; GitHub CI run 45484008400 created 2026-11-24T20:44:58Z, success) **before any model was scored on NHANES**. The commit changes exactly two files and one checksum line.
  - Before it, a feasibility count was made with no scoring: no model loaded, no metric computed.
  - The author approved a run specification before the push. It covers missing-data codes, the DBP = 0 rule, the 2017–20 alcohol mapping, weekly activity minutes, per-model inputs, the CatBoost and stacking refits with their fidelity gate, and the recalibration method.
- **Script:** `src/revision/amendment10_nhanes_external_validation.py --data-file <stage-1 CSV> --nhanes-dir <XPT dir>`. Outputs in `revision-results/nhanes/`:
  - `external_validation_metrics.csv`
  - `cohort_flow.csv`
  - `feature_marginals.csv`
  - `external_validation.json`, which records the SHA-256 of every NHANES XPT file used

  No patient-level NHANES data is deposited. The files are public at `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/`.
- **Fidelity gate (passed before any NHANES record was scored):**
  - **CatBoost** (refit as in the Section 5 anchor, GPU, best iteration 216): AUC 0.800092 vs deposited 0.800092; largest |Δp| 5.5×10⁻¹⁰.
  - **Stacking** (refit as in `src/run_corrected_stacking.py`, CPU): AUC 0.801042 vs deposited 0.800367; |ΔAUC| 0.00067, r 0.99947. Within the gate, but not identical: individual probabilities differ by up to 0.135. The CPU refit does not reproduce the deposited array bit for bit.
  - **Loading check:** XGBoost, FT-Transformer, SAINT-inspired, Random Forest and MLP reproduce their deposited test arrays, with the largest |Δp| ≤ 6×10⁻⁷.
- **Cohorts:**
  - Primary (2013–16, auscultatory BP): 20,146 participants; 5,072 aged 40–65; **4,066** analysed, **361 events (8.9%)**.
  - Secondary (2017–March 2020, oscillometric BP): 15,560 participants; 4,177 aged 40–65; **3,159** analysed, **337 events (10.7%)**.
  - Step-by-step counts are in `cohort_flow.csv`. The primary cohort's label prevalence is 49.4%.
- **Results, primary mapping** (AUC [95% CI]; AUC drop vs the primary-split AUC):

  | Model | NHANES primary | Drop | NHANES secondary | Drop |
  |---|---|---|---|---|
  | Stacking Ensemble | 0.5737 [0.5460–0.6030] | 0.2266 | 0.5807 [0.5516–0.6096] | 0.2197 |
  | XGBoost | 0.5725 [0.5463–0.6007] | 0.2278 | 0.5802 [0.5515–0.6093] | 0.2200 |
  | CatBoost | 0.5725 [0.5443–0.6011] | 0.2276 | 0.5831 [0.5543–0.6127] | 0.2170 |
  | FT-Transformer | 0.5735 [0.5453–0.6015] | 0.2262 | 0.5783 [0.5497–0.6063] | 0.2215 |
  | SAINT-inspired | 0.5576 [0.5308–0.5855] | 0.2420 | 0.5706 [0.5409–0.5982] | 0.2290 |
  | Random Forest | 0.5659 [0.5404–0.5940] | 0.2336 | 0.5825 [0.5544–0.6122] | 0.2170 |
  | MLP | 0.5798 [0.5524–0.6082] | 0.2182 | 0.5793 [0.5514–0.6090] | 0.2187 |

- **Calibration, as submitted:**
  - Primary cohort: intercept −2.35 to −2.32, slope 0.16–0.22, mean predicted probability 0.47–0.51 against an observed prevalence of 0.089.
  - Secondary cohort: intercept −2.17 to −2.14, slope 0.20–0.24.
  - Brier score before recalibration: 0.273–0.311 (primary), 0.288–0.318 (secondary).
- **After intercept-only recalibration** (in-sample, slope fixed at 1):
  - Brier score: 0.0857–0.0870 (primary), 0.1017–0.1032 (secondary).
  - The mean prediction now equals the observed prevalence by construction.
  - The "as submitted" calibration intercept stays at −1.90 to −1.71 (primary) and −1.62 to −1.53 (secondary), because that intercept is estimated jointly with a slope of about 0.2. The slope is unchanged by construction.
- **Sensitivity analyses (A)–(C), both cohorts, all models:**
  - **(A) Fasting glucose:** n 1,971 / 1,580. AUC 0.551–0.578 (primary) and 0.579–0.587 (secondary).
  - **(B) Ever-smoker:** AUC 0.559–0.582 and 0.569–0.583.
  - **(C) Cholesterol cut-offs 190/230:** AUC 0.548–0.570 and 0.562–0.576.
  - Under every scenario, AUC drops by 0.211–0.252 and the calibration slope is 0.13–0.25. Full table in the CSV.
- **Case mix** (feature marginals, NHANES primary vs primary cohort):
  - Alcohol = 1: 67.9% vs 5.3%. Smoking = 1: 21.6% vs 8.8%. Active = 1: 58.6% vs 80.3%.
  - Male: 47.8% vs 34.9%. Mean RiskCount: 2.18 vs 0.74. Mean DBP: 73.3 vs 81.3.
  - Cholesterol category 1: 53.3% vs 75.0%. Glucose category 1: 59.1% vs 85.0%.
  - Full table in `feature_marginals.csv`.
- **Binding rules:** reported as obtained, including the large AUC drop. No mapping was changed after any result was seen, and no sensitivity analysis beyond (A)–(C) was run. The outcome is self-reported diagnosed CVD history, a different construct from the primary label, whose provenance is undocumented. These results cannot distinguish model failure from label mismatch, or from the mapping differences visible in the marginals, and no attribution either way is made here.
- **Deviations / reruns:** none. No manuscript text was changed.

## 2026-11-25 — Correction to the Amendment 4(b) rank statement; search of manuscript drafts for the withdrawn SDs

- **Correction (reporting error in this log, no analysis change):** the Amendment 4(b) entry above says that with best-epoch weights SAINT "would rank 4th rather than 5th at seed 42". It would rank **3rd**. Its best-epoch test AUC (0.80014) is above CatBoost (0.80009; seed-42 retrain and deposited array identical) and the FT-Transformer (0.79991 seed-42 retrain; 0.79977 deposited), and below the Stacking Ensemble (0.80056 seed-42 retrain; 0.80037 deposited) and XGBoost (0.80024). The order is the same against the seed-42 retrained arrays (`five_seed/seed42_vs_deposited.csv`) and against the deposited arrays. The original line is left in place, as for the other corrections in this log.
- **Search of manuscript drafts for the withdrawn five-seed values (0.0038–0.0042 SD; 0.7958–0.7988 mean AUC):**
  - **Scope:** every .docx, .pdf, .py, .ipynb, .txt, .md, .csv and .json file in the authors' local project folder, including the members of every .zip archive. This is 187 files. It covers every manuscript draft from 28 July to 17 October 2026, the earlier section drafts (April–July), the Q1 reproducibility package and the executed notebooks. Excluded: this repository and the revision outputs. Search strings: `0.0038`, `0.0042`, `0.7958`, `0.7988`.
  - **Where the values appear:** they appear together, as prose, in every manuscript draft from 28 July onward:
    - `CVD_Benchmark_Manuscript_Q1_Results_Final.docx` (zip member dated 2026-07-28 20:36);
    - `CVD_Manuscript_4.08.26.docx`;
    - `CVD_Manuscript_26.08.26.docx`;
    - `CVD_Manuscript_27.08.26.docx` and its red-marked copy;
    - the submitted `CVD_Manuscript_17.10.26.docx`.
  - **No earlier draft contains them**, including `CVD_Benchmark_Manuscript_Final1.docx` and `CVD_Benchmark_Manuscript_Revised.docx`, both in `Writing/` with a 2026-07-28 file date, and their earlier versions in `Files/`.
  - **The only code file containing them** is `09_Audit_and_Metadata/apply_results_revisions.py` (SHA-256 `fb6d7bf3816a4633c0ef676b98c85521161a9510622048efa6e9934d9ecf58c9`). It has the same zip timestamp as the Q1 results draft. It computes nothing for these values: it writes the sentence into the manuscript as a fixed string (line 106) with python-docx. It is not part of this repository.
  - **No notebook, script output, CSV, log or figure contains them.** The other string matches are coincidental: data rows, an SVM confidence bound (0.7988), a SAINT importance SD (0.003806) and an Optuna parameter. The reviewers' report quotes the SD range from the submission.
  - **Conclusion:** the values enter the manuscript on 28 July 2026 as hard-coded text, with no recorded computation behind them. This supports the statement in manuscript Appendix A12.3. No analysis was run and no manuscript text was changed by this entry.

## 2026-11-25 — Discrepancy items 6 and 7: VIME-inspired shallow copy; LightGBM early-stopping metric

- **How found:** while compiling manuscript Appendix Table S16 (model configurations and early stopping) from the executed notebooks. Both are recorded in `docs/CODE_MANUSCRIPT_DISCREPANCIES.md` (items 6 and 7) and in manuscript Appendix A12.4. No model was refitted or retrained.
- **Item 6, VIME-inspired fine-tuning (`VIME_Pretraining_CVD_FIXED.ipynb` cell 26):**
  - The cell saves the "best" weights with `best_model_state = vime_model.state_dict().copy()` and restores them with `vime_model.load_state_dict(best_model_state)`. This is the same shallow-copy pattern as item 5 (SAINT-inspired), so the **final-epoch** weights were used.
  - From the stored output: early stopping at **epoch 63**; best validation AUC **0.8025**. With patience 15, the last improvement was at **epoch 48**. That epoch is inferred from the patience rule; it is not printed.
  - Validation AUC is printed only every tenth epoch (epoch 50: 0.8017; epoch 60: 0.8018). The **epoch-63 validation AUC was not logged**.
  - **Effect: not quantifiable from the deposited artefacts.** Quantifying it would require retraining, which was not done. The deposited VIME probabilities (test AUC 0.7990) are from the epoch-63 weights.
- **Item 7, LightGBM early stopping (`Stacking_Ensemble_CVD_GPU.ipynb` cell 16):**
  - `LGBMClassifier` was constructed with no `metric`, and `fit()` was called with `eval_set=[(X_val, y_val)]` and `lgb.early_stopping(30)` but no `eval_metric`. Early stopping therefore monitored LightGBM's default validation **binary log-loss**.
  - Library check, no benchmark refit: the same configuration and `fit()` call under lightgbm 4.6.0, the version printed in cell 3, on synthetic data records only `binary_logloss` in `evals_result_` and `best_score_`.
  - The reported best iteration (102) is therefore the log-loss-selected iteration. **Effect: not measured.**
  - **XGBoost** (cell 15: `eval_metric = 'auc'`, `early_stopping_rounds = 30`, `eval_set=[(X_val, y_val)]`) and **CatBoost** (cell 17: `eval_metric = 'AUC'`, `early_stopping_rounds = 30`, `eval_set=(X_val, y_val)`) did monitor validation AUC, as the manuscript states.
- **Manuscript changes (revision copy):**
  - §3.7.2 now states per booster what early stopping monitored.
  - §3.7.5 states that the VIME-inspired fine-tuning, like the SAINT-inspired model, retained the final-epoch weights.
  - The Appendix Table S16 rows and Appendix A12.4 (two new entries) are updated to match.
- **Deviations / reruns:** none. No analysis was run beyond the synthetic library check above.

## 2026-11-25 — Discrepancy item 8 (VIME KernelSHAP claim); evidence for the protocol-lock timing; decision-curve figures

- **Item 8, recorded in `docs/CODE_MANUSCRIPT_DISCREPANCIES.md`:**
  - The submitted manuscript described a supplementary KernelSHAP analysis of the VIME-inspired model (§3.8, §3.8.3, Table 2). **No code or output for it exists.**
  - Searched: every tracked file name; the text of every tracked CSV, JSON, Markdown and log file; every cell and stored output of the 11 notebooks in `notebooks/core/`; and the 10 executed PDFs. The only notebook hit was base64 image data. The authors' local project folder, including all zip members and the 26 August 2026 supplementary file, was searched too, with no hit.
  - The revised manuscript removes the claim and records it in Appendix A12.4.
- **Evidence for the protocol-lock timing**, now stated in manuscript Appendix A12.1:
  - Locking commit `4366b206485c34b29776e4d3ca58eddc53766d88`, committer timestamp 2026-11-23T21:34:22Z.
  - The commit is **unsigned**: the GitHub API reports `verification.verified: false, reason: unsigned`. Its timestamp is therefore author-supplied.
  - **The earliest independent, server-side record** is the GitHub Actions run created at **2026-11-23T21:37:11Z** on commit `7867143`, which was pushed together with the locking commit. That run failed on the pip-cache path fixed in `16108b4`; its creation time is what matters here.
  - GitHub's push-event log for the repository reaches back to 2026-11-24T05:12:47Z (`7867143..16108b4`). The first analysis results (`e885309`) were pushed at 2026-11-24T05:48:50Z.
- **Decision-curve figures** (from `lowcompute/decision_curve_summary.csv` and the 3A(d) correction above): the largest net-benefit difference among the six leading models is **0.0108 at p_t 0.77 within 0.10–0.84** and **0.0120 at p_t 0.85 over the whole grid**. The manuscript's single figure "0.011" is replaced by both, each with its range.
- **Withdrawn SDs (0.0038–0.0042):**
  - Apart from the protocol, RUN_LOG and the Amendment 8 script, they occur in one output file, `five_seed/amendment8_bounded_reproduction.json`. There they appear as `original_submitted_values`: the submitted figure quoted for comparison, not a computed result.
  - The other string match, in `five_seed/five_seed_posthoc_amendment6.json`, is coincidental (an SD of 0.004278).
- **Deviations / reruns:** none. No analysis was run.

## 2026-11-25 — Amendment 12 (prespecified): ablation refits; feature-set and gender-difference intervals; discrepancy item 9

- **Amendment:** Section 8, row 12, committed and **pushed alone** in `c5f2041e91798cf730008cd0e577d932ceaf646d` (committer time 2026-11-25T17:05:52+06:00; GitHub CI run 45601287513 created 2026-11-25T11:06:21Z, success) **before any refit, scoring or interval**. The commit changes exactly two files and one checksum line; the fresh-clone check passed before the push.
- **Before the amendment:** the feasibility check found no deposited models or predictions for the ablation sets, and no prediction array for the 11-feature model. It also found that `artifacts/predictions/proba_rf.npy` (Section 3 Random Forest, scaled inputs; AUC 0.7995334583) is not the 13-feature ablation model (table AUC 0.7995343667). The author therefore chose to refit all five ablation sets, including the 13-feature set, and set the match rule at six decimal places, the precision of manuscript Table S7.
- **Script:** `src/revision/amendment12_ablation_and_gender_ci.py --data-file <stage-1 CSV>`, original Anaconda environment (Python 3.13.9, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2), CPU. Outputs: `ablation/proba_ablation_{3,6,10,12,13}feat_seed42.npy`, `ablation/proba_rf_11feat_seed42.npy`, `ablation/feature_set_auc_ci.csv`, `ablation/amendment12_summary.json`, `lowcompute/gender_auc_difference_ci.csv`, LF line endings.
- **Identity checks:** the test labels of all five refits and of the rebuilt 11-feature test set equal `artifacts/predictions/y_test.npy`.
- **Match requirement (Step 2):** every set matched, so the bootstrap ran for all six.

  | Set | Refit / scored AUC | Recorded AUC | Difference (full precision) | Match at 6 dp |
  |---|---|---|---|---|
  | 3 features (refit) | 0.7928910671540387 | 0.7928910671540387 | 0 | Yes |
  | 6 features (refit) | 0.7944424780274985 | 0.7944424780274985 | 0 | Yes |
  | 10 features (refit) | 0.7998434150091929 | 0.7998434150091929 | 0 | Yes |
  | 11 features, PP and MAP removed (deposited model, scored) | 0.7999943341455275 | 0.799994 (JSON: 0.7999943341455275) | 3.3e-7 against the rounded target; 0 against the JSON value | Yes |
  | 12 features (refit) | 0.7993019606732928 | 0.7993019606732928 | 0 | Yes |
  | 13 features (refit) | 0.7995343666812331 | 0.7995343666812331 | 0 | Yes |

  The refits reproduce the table exactly under scikit-learn 1.7.2, although the table was probably produced under the later correction environment (scikit-learn 1.8.0).
- **Feature-set AUC intervals (Section 3A(b) convention: 2,000 resamples, seed 42, shared index vectors; 0 replicates discarded):** 3: 0.784129–0.801476; 6: 0.785511–0.803035; 10: 0.791321–0.808189; 11: 0.791445–0.808185; 12: 0.790831–0.807701; 13: 0.790982–0.807970.
- **Male-minus-female AUC difference (Amendment 11 convention: 2,000 within-group resamples, seed 42, female drawn first; 0 replicate pairs discarded).** The per-group intervals reproduce `lowcompute/gender_stratified_performance.csv` exactly for all twelve model-group cells.

  | Model | Δ (male − female) | 95% CI |
  |---|---|---|
  | Stacking Ensemble | +0.0093 | −0.0086 to 0.0280 |
  | XGBoost | +0.0091 | −0.0088 to 0.0277 |
  | CatBoost | +0.0078 | −0.0104 to 0.0266 |
  | FT-Transformer | +0.0110 | −0.0074 to 0.0299 |
  | SAINT-inspired | +0.0077 | −0.0100 to 0.0266 |
  | Random Forest | +0.0093 | −0.0087 to 0.0277 |

- **Prespecified expectations:**
  - **E1 (six- and thirteen-feature intervals overlap): HELD.** 0.785511–0.803035 against 0.790982–0.807970.
  - **E2 (the male-minus-female interval includes zero for all six models): HELD.** Every lower limit is negative and every upper limit positive.
  - As the amendment states, overlapping intervals and an interval that includes zero are not evidence of equivalence.
- **Discrepancy item 9** (`docs/CODE_MANUSCRIPT_DISCREPANCIES.md`): `src/run_guideline_ablation.py` kept neither fitted models nor predictions, a reproducibility gap. Closed by the refits and the deposited arrays above. The fitted ablation models are not deposited (about 22 MB each). No reported value changes.
- **Manuscript changes (revision copy):**
  - §4.5: intervals for the six feature sets, the E1 result, and the male-minus-female difference intervals.
  - Table 6 and Table S8: the gender row gains the difference intervals; Table S8 also lists `gender_auc_difference_ci.csv`.
  - Table S7: intervals in the AUC column, and a new 11-variable row.
  - Appendix A4: the interval method, the reason for the refit, and the status of the 11-variable row.
  - Appendix A12.4 is unchanged: no discrepancy arose in the results.
- **Deviations / reruns:** none.

## 2026-11-26 — Figure 2 regenerated from deposited output; discrepancy item 10

- **Gap:** no deposited script or notebook produced Figure 2. Its title occurs in no repository file.
- **What the submitted figure shows:** a digitisation of `results/figures/main/Figure_2_Corrected_AUC_95CI.png` matches Table 4 to four decimals for all 15 models. So the figure plots the 1,000-resample intervals that §3.9 and the Table 4 caption describe.
- **Where those intervals survive:**
  - for 14 models, only as printed output in `Statistical_Significance_Tests.ipynb` cell 9;
  - for the corrected stacking ensemble, only as text in `README.md` and `.zenodo.json` (0.791538–0.809095).
  - No output file holds them.
- **Script:** `src/revision/figure2_auc_ci.py` reads only `results/tables/validated_primary_metrics.csv` and `revision-results/lowcompute/bootstrap_auc_by_model.csv` (Protocol §3A(b): 2,000 resamples, seed 42).
  - It checks that the two files agree on every AUC (to 1e-12).
  - It asserts that every drawn point and interval equals the deposited value.
  - Output: `results/figures/main/Figure_2_AUC_95CI.pdf`, vector, 190 mm wide, no in-image title.
  - Original Anaconda environment.
- **Value comparison:**
  - The point AUCs are identical.
  - The deposited 2,000-resample limits differ from the plotted 1,000-resample limits by at most 0.0008 (k-NN lower limit; 0.7281 against 0.7289).
  - The stacking interval would read 0.7918–0.8089 instead of 0.7915–0.8091.
- **Not changed:** the submitted PNG, Table 4, §3.9, the abstract and Appendix A8. Reconciling them is the authors' decision, recorded as discrepancy item 10.
- **Deviations / reruns:** none. Figure only; no statistic was recomputed.

## 2026-11-26 — Deposited bootstrap intervals adopted; Figure 1 and Figure 4 vector versions; discrepancy item 10 resolved

- **Interval source (discrepancy item 10):**
  - The submitted Figure 2 and Table 4 used 1,000-resample AUC intervals. Those exist only as printed output in `notebooks/core/Statistical_Significance_Tests.ipynb` (cell 9, 14 models) and as README / `.zenodo.json` text (corrected stacking). No deposited output file holds them.
  - The authors decided to report the deposited Protocol §3A(b) intervals instead (`revision-results/lowcompute/bootstrap_auc_by_model.csv`; 2,000 resamples, seed 42).
  - Changed in the revised manuscript:
    - Figure 2, now drawn by `src/revision/figure2_auc_ci.py`;
    - all 15 rows of Table 4, and its caption;
    - §3.9;
    - the abstract and §4.2 (stacking 0.7915–0.8091 → 0.7918–0.8089; MLP 0.7892–0.8065 → 0.7895–0.8064);
    - Appendix A8.
  - Largest change in any limit: **0.0008** (k-NN lower limit, 0.7281 → 0.7289). Point AUCs are unchanged.
- **Figure 1:**
  - Vector PDF exported with draw.io Desktop 32.4.1 (installed for the user with winget; installer hash verified) from the diagram source embedded in `Figure_1_Methodology_Workflow.png`.
  - All 36 text lines of the source appear in the PDF as text (Times New Roman embedded; no raster images). A side-by-side render shows the same boxes, arrows, text and line breaks; the outer size differs by 3 px in 4,200.
  - New file: `results/figures/main/Figure_1_Methodology_Workflow.pdf`.
- **Figure 4:**
  - The notebook cell that drew it (cell 15) depends on earlier notebook state and cannot run alone. `src/revision/figure4_delong_heatmap.py` keeps its visual encoding but rebuilds `p_matrix` from `results/tables/validated_delong_all_pairs.csv` (105 pairs).
  - All 210 significance labels of the submitted figure agree with the categories those deposited p-values imply.
  - The submitted figure's continuous shading agrees only approximately: median |Δ(−log10 p)| 0.04, maximum 0.24 (Decision Tree vs Naive Bayes). Its colour map is not exactly the notebook's.
  - The new figure is drawn at its print width (165.1 mm). Its layout is recomputed because the notebook's fixed axes positions cannot hold larger text; the smallest text is 6.5 pt as drawn (7.3 pt when placed at 165.1 mm). The bold title is omitted.
  - Output: `results/figures/main/Figure_4_DeLong_Heatmap_v2.pdf`. The submitted PNG and PDF are left unchanged.
- **Deviations / reruns:** none. No statistic was recomputed; the figures draw deposited values only.

## 2026-11-26 — Figure 4: in-image line moved to the caption; discrepancy item 11

- `figure4_delong_heatmap.py` no longer draws the grey line "15 models · held-out test set (n = 10,281) · two-sided · α = 0.05"; the manuscript caption now states n = 10,281, two-sided tests and α = 0.05.
- Discrepancy item 11 (one line): the information content of the regenerated Figure 4 is identical (all 210 significance labels match); only the shading gradient differs (median |Δ(−log10 p)| 0.04, maximum 0.24 for Decision Tree vs Naive Bayes); it is drawn from the deposited DeLong table.
- **Deviations / reruns:** none.

## 2026-11-26 — Deposited plotting scripts now produce the submitted figures; Figure 1 box 7C; discrepancy item 12

- **Gap (register item 12):** the deposited scripts for Figures 3, 5 and 6 drew in-image titles, and Figure 6's script the label "SAINT Permutation". The submitted vector figures had both removed at save time by a wrapper that was not deposited, so running a deposited script gave a figure different from the submitted one.
- **Change:**
  - `src/run_validated_stats.py`: the calibration plot has no title; the script also writes `exact_primary_calibration_top6.pdf` (the submitted Figure 3) to its output directory. Its five result tables reproduce the deposited ones exactly.
  - `src/revision/figure5_learning_curve.py`: no title; also writes `results/figures/main/Figure_5_RF_Learning_Curve.pdf`.
  - `src/revision/figure6_rank_heatmap.py`: no title lines; label "SAINT-inspired Permutation"; also writes `results/figures/main/Figure_6_Cross_Pipeline_Rank_Heatmap.pdf`.
  - Deposited copy of the Figure 3 PDF: `results/figures/main/Figure_3_Top6_Calibration.pdf`. The Figure 5 and 6 PNGs are regenerated by the same scripts. The wrapper is retired.
- **Figure 1:** box 7C now reads "SAINT-inspired permutation". The three boxes of row 7 are one line taller (+32 diagram units), and boxes 8, 9 and "Reproducibility Controls" move down by the same amount; nothing else moves. The draw.io source is deposited as `results/figures/main/Figure_1_Methodology_Workflow.drawio`, with the re-exported `Figure_1_Methodology_Workflow.pdf`.
- **Check:** from a fresh clone, rerunning the three scripts produced PDFs byte-identical to the submitted Figures 3, 5 and 6 (see the commit's verification).
- **Deviations / reruns:** none. No statistic was recomputed beyond the figure scripts' own reads of deposited output.

## 2026-12-01 — Amendment 13: matched-age development-cohort marginals

- **Protocol commit:** `71407e1` (Amendment 13, POST HOC, pushed alone before the run).
- **Script:** `src/revision/amendment13_matched_age_marginals.py --data-file <stage-1 CSV>`, original Anaconda
  environment, CPU. Descriptive only: no model was refitted or scored, and no AUC, calibration or Brier value was
  computed. The Section 4.7 performance figures are untouched.
- **Cohort:** the development cohort (68,534 records, ages 30-65, no age filter in `build_cohort`) restricted to ages
  40-65 inclusive, matching the restriction Amendment 10 applies to both NHANES cohorts. 68,130 records retained; 404
  dropped (0.5895%), all of them below 40.
- **Check before anything was reported:** the recomputed original marginals reproduce
  `revision-results/nhanes/feature_marginals.csv` to a maximum absolute difference of 1.42e-14.
- **Result:** 0 of the 21 compared quantities moved materially, against the thresholds fixed by the amendment before
  the run (1 percentage point for a category share; 0.1 development-cohort standard deviations for a continuous
  feature). Largest shift: Age mean +0.0855 years, against its 0.677 threshold. Largest share shift: 0.050 percentage
  points. No gap to NHANES narrowed meaningfully and some widened slightly: the Age gap grew from 0.742 to 0.828
  years, the largest absolute gap change anywhere being 0.0855 in a table whose standing gaps reach 62.6 percentage
  points (Alcohol).
- **Outcome prevalence:** original 33,886/68,534 = 0.494441; ages 40-65 33,801/68,130 = 0.496125, a shift of
  +0.001684. Against the NHANES primary prevalence of 0.089 this is unchanged in substance.
- **Expectation:** held. The conclusion committed in advance therefore follows, and is recorded as such: the Table S15
  harmonisation failure is a problem of construct and measurement rather than of age, and the age asymmetry is a
  reporting defect rather than a source of the gaps.
- **Weights:** none applied, per Amendment 13 (iv). The two primary cycles were pooled by row concatenation rather
  than by the NCHS four-year MEC weighting, and the 2017-March 2020 release requires `WTMECPRP`. No NHANES figure in
  this paper is a population estimate.
- **Table S15 judgements:** the four-way rule is fixed by Amendment 13 (iii), with derived variables excluded from any
  summary count. No judgement has been assigned yet and no manuscript file was changed in this run.
- **Deviations / reruns:** the run specification names two output files; a third,
  `revision-results/nhanes/matched_age_comparison.csv`, was written for convenience and is recorded in
  `amendment13_summary.json` under `outputs_beyond_run_specification`. It contains no quantity that is not derivable
  from the other two, and no analysis choice differs from the amendment. No rerun.
