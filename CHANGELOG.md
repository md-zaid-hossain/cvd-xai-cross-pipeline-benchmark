# Changelog

## 1.0.1 - 2026-12-02

Revision release for the *Computers in Human Behavior Reports* major revision of
CHBR-D-26-02504. The v1.0.0 analysis is unchanged; everything here is added evidence,
repair of the published archive, or documentation.

**Repair of the v1.0.0 archive.** Restored thirteen files that were listed in
`provenance/SHA256SUMS.txt` but missing from the published release: the whole of
`results/tables/`, `results/figures/main/Figure_4_DeLong_Heatmap.png`, and
`.github/workflows/validate.yml`. The cause was a web upload that silently dropped those
paths; the local package had always been complete. `tools/verify_release.py` no longer
requires the unpublished manuscript file, so the validator can pass on a fresh clone, and
continuous integration now runs it on GitHub's own runner.

**Prespecified analysis protocol.** Added `docs/ANALYSIS_PROTOCOL.md`, locked in commit
`4366b20` before any revision analysis was run, with thirteen numbered amendments each
committed separately before the work it governs. Amendments 5, 6 and 13 are recorded as
post hoc. The protocol states, for each analysis, the hypothesis, the quantity to be
computed and the result that would count as refuting the authors' expectation; four such
statements were refuted and are reported as results.

**New analyses, deposited under `revision-results/`.** Retraining fidelity at seed 42;
the stacking before/after correction; DeLong effect sizes with confidence intervals and an
omnibus ROC test; decision-curve analysis; prevalence transport; an exact-profile collision
bound; grouped haemodynamic permutation with independent and partly-redundant controls;
correlation-aware (Owen value) attribution; a common-sample cross-pipeline XAI comparison
with the SAINT label correction decomposed; five-split stability; a re-executed learning
curve and profile-disjoint split; gender-stratified performance; ablation and
gender-difference intervals; and an attempted external validation on NHANES, reported as an
attempt rather than a validation.

**Documentation.** Added `docs/CODE_MANUSCRIPT_DISCREPANCIES.md`, an author-identified
register of twelve places where the manuscript's description and the deposited code
differed, and `revision-results/RUN_LOG.md`. Recorded SHAP versions in
`ORIGINAL_ENVIRONMENT.md`, and the inferred XGBoost version, marked as inferred.

**Figures.** Regenerated Figures 5 and 6 without in-image titles and with the corrected
column label, deposited the scripts that produce them, and made Figures 1 and 4 vector.

## 1.0.0 - 2026-08-26

- Consolidated the authoritative executed notebooks, PDF exports, results, prediction arrays, saved models, figures, and manuscript files.
- Replaced hard-coded correction paths with command-line arguments.
- Pointed the validated statistics pipeline to the corrected stacking probabilities.
- Added deterministic integrity checks, citation metadata, Zenodo metadata, licences, data provenance, and publication instructions.
- Separated incomplete legacy notebooks from the authoritative analysis.
- Excluded third-party patient-level CSVs pending confirmation of redistribution rights.
