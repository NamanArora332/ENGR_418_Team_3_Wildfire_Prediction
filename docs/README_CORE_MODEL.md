# ENGR 418 Team 3 — Wildfire Size Prediction

Course research prototype, UBC Okanagan. Predict final burned-area class from discovery-time candidate features. Not an operational warning system.

## Current multi-year core-model update (Role C)

This update uses Role A's **274,242 cleaned western-US fires (2011–2020)** and exact recommended **CORE_20** inputs. It is distinct from the older 2020-only experiment documented in [the archived README](README_2020_archive.md); the archive's result links describe an earlier experiment and may not exist in this snapshot.

| Class | Acres | Label |
|---|---|---|
| Small | <10 | 0 |
| Medium | 10 to <300 | 1 |
| Large | >=300 | 2 |

Train 2011–2016 (148,941), validation 2017–2018 (67,001), test 2019–2020 (58,300). Training, preprocessing, class weights, hyperparameters and threshold selection do not use the test set. Cause is used only for post-hoc error grouping. All 20 input columns pass the `at_discovery` policy; static layer vintages and full-day weather availability still need source-level verification.

### Reproduce

Use Python 3.13 (recorded run: 3.13.5), from the repo root. Place Role A's `fires_clean.parquet` and `column_policy.csv` in `data/` (or use their existing Drive paths). Do not commit the dataset.

```bash
python -m pip install -r requirements-core-tested.txt
python train_core_model.py --data data/fires_clean.parquet --policy data/column_policy.csv --output results/core_model --jobs 4
python -m pytest -q
```

The script uses the repository's `year_split` and `assert_no_leakage` APIs. It evaluates a two-feature four-leaf proxy, a 20-feature four-leaf tree, unweighted and weighted Random Forest / XGBoost, and validation-only threshold tuning. It writes all measured CSVs, configuration, hashes and figures in `results/core_model/`. The selected XGBoost uses 160 trees, depth 7, learning rate 0.1, subsample and column sample 0.85, balanced training weights, and Large score threshold 0.55. The models are retrained by the script; no binary model is bundled.

The actual execution environment lacked PyArrow; a narrowly scoped, checked fallback reader was used. Its results matched the supplied policy's per-column missingness and unique counts, target derivation, and Role A's class/year counts. Normal reproduction uses PyArrow. For this exact file only, the optional Linux fallback is `tools/decode_flat_parquet.py` (requires `thrift` and system `libsnappy.so.1`). Never open an untrusted pickle. See the report for limitations.

### Measured test results (2019–2020)

| Model | Macro-F1 | Large recall | Large precision |
|---|---:|---:|---:|
| Majority | 0.3199 | 0.00% | 0.00% |
| 2-feature proxy | 0.3199 | 0.00% | 0.00% |
| 20-feature tree | 0.3199 | 0.00% | 0.00% |
| RF unweighted | 0.3199 | 0.00% | 0.00% |
| XGB unweighted | 0.3362 | 1.12% | 28.57% |
| RF weighted, depth 14, argmax | 0.3920 | 53.82% | 7.38% |
| XGB weighted, depth 5, argmax | 0.3934 | 54.19% | 8.05% |
| RF tuned, threshold 0.45 | 0.4408 | 20.39% | 14.93% |
| XGB tuned, threshold 0.55 (validation-selected) | 0.4343 | 19.55% | 16.18% |

Selection was made on validation macro-F1: XGB 0.4620 vs RF 0.4612. RF scored slightly higher on test; we did not reselect using test outcomes. The chosen model missed 864 of 1,074 large fires and flagged 1,088 non-large fires as Large. Class weighting improves rare-class detection, but threshold tuning for macro-F1 sacrifices recall. A recall-focused operating point requires a separately predeclared objective and new evaluation. The two-feature proxy is not a faithful Coffield reproduction; it uses NDVI instead of spruce coverage, different class boundaries and a different region. The full 107-feature and pruned-feature experiments were not run as part of this requested core-model scope.

### Results and report

- [Role C model results PDF](../report/Role_C_Model_Results.pdf)
- [Methods and conclusion text](../report/role_c_methods_conclusion.md)
- [All model metrics](../results/core_model/model_metrics.csv), [threshold sweep](../results/core_model/threshold_sweep.csv), [run metadata](../results/core_model/metadata.json)
- [State errors](../results/core_model/errors_STATE.csv), [cause errors](../results/core_model/errors_NWCG_GENERAL_CAUSE.csv), [year errors](../results/core_model/errors_FIRE_YEAR.csv)
- [SHAP ranking](../results/core_model/shap_xgb_weighted_d7.csv) and [per-class report](../results/core_model/class_report.csv)

![Confusion matrix](../results/core_model/confusion_matrix.png)

![Large-class grouped TreeSHAP](../results/core_model/shap_xgb_weighted_d7.png)

### Academic report and presentation

- [Four-page double-column integration draft](../report/ENGR418_Team3_Technical_Report_Draft.pdf) — review with Roles A/B before Canvas submission.
- [Role C methods, conclusion and video notes](../report/role_c_methods_conclusion.md).
- [Recorded verification checks](../results/core_model/polish_audit.txt).

### Team responsibilities (project plan)

Role A — Naman: data and leakage policy. Role B — Aisyah: baselines, evaluation and results. Role C — Alan: models, tuning, SHAP, error analysis, Methods (Models), Conclusion and key findings. These assignments do not imply that any unverified work or commit was completed by a named person.

### References and academic integrity

- Pourmohamad et al. (2024), FPA FOD-Attributes dataset. https://doi.org/10.5194/essd-16-3045-2024
- Coffield et al. (2019), *Machine learning to predict final fire size at the time of ignition*. https://doi.org/10.1071/WF19023
- Breiman (2001), Random Forests. https://doi.org/10.1023/A:1010933404324
- Chen and Guestrin (2016), XGBoost. https://doi.org/10.1145/2939672.2939785
- Lundberg et al. (2020), TreeSHAP. https://doi.org/10.1038/s42256-019-0138-9
- Pedregosa et al. (2011), scikit-learn. https://www.jmlr.org/papers/v12/pedregosa11a.html
- Team Role A Data Pipeline Explained (Nov 14, 2026), pp. 15–16; team Wildfire Size Prediction ML Project Plan, pp. 2–5.

ChatGPT assisted in generating and executing this model analysis and drafting the documentation. Review and reproduce the results before submission; complete the required individual GenAI declaration and reflection with actual verification steps. The repository archive has no remote credentials and the update has not been pushed to GitHub.
