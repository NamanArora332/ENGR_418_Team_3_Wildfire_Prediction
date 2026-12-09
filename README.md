# Predicting Final Wildfire Size at Ignition

**ENGR 418 Applied Machine Learning for Engineers · UBC Okanagan · Team 3**
Course research prototype, not an operational wildfire warning system.

## Objective

When a wildfire is first reported, can we predict whether it will end up **Small (<10 acres)**, **Medium (10–299 acres)** or **Large (≥300 acres)**, using only information available at that moment (location, weather on the discovery day, terrain, vegetation and remoteness)?

We build on [Coffield et al. (2019)](https://doi.org/10.1071/WF19023), who predicted final fire size at ignition in Alaska with a small decision tree. We reproduce their idea on a much larger dataset, then test whether class-weighted tree ensembles (Random Forest, XGBoost) and richer inputs do better.

## Data

- **Source:** FPA FOD-Attributes (Pourmohamad et al., 2024, [doi:10.5194/essd-16-3045-2024](https://doi.org/10.5194/essd-16-3045-2024)), [Zenodo record 8381129](https://doi.org/10.5281/zenodo.8381129)
- **Scope:** 274,242 fires in 11 western US states, 2011–2020
- **Classes:** 92.0% Small · 6.0% Medium · 2.1% Large. Because always guessing "Small" already gives 92% accuracy, models are judged by **macro-F1** and **large-fire recall**, not accuracy.
- **Split by year:** train 2011–2016 · validate 2017–2018 (all choices made here) · test 2019–2020 (scored once, at the end)
- **Leakage control:** every one of the 308 raw columns is assigned a group by a rulebook (`src/wildfire/columns.py`). Only the 107 columns known at discovery (`at_discovery` tier) may be model inputs. Outcomes (containment, cause, official size class) and size-revealing records (`MTBS_*`, `ICS_209*`, fire names, daily `GACC_*` counts) are blocked. `SOURCE_SYSTEM_TYPE` (which database recorded the fire) is additionally excluded after a leakage check in `05_xgboost.ipynb`.

Full details: [`data/README.md`](data/README.md).

## Repository structure

```
src/wildfire/              Data pipeline: download, cleaning, column rulebook, year split
notebooks/
  01_build_dataset.ipynb     Build the clean table (Role A)
  02_eda.ipynb               Exploratory analysis and figures (Role A)
  04_decision_tree.ipynb     Decision trees incl. Coffield-style baseline (Aisyah)
  05_xgboost.ipynb           XGBoost input sets: core 20 vs all vs top 15 + leakage check (Naman)
  06_results_summary.ipynb   Combines every model's results into the final table and figures
train_core_model.py        Core-20 Random Forest + XGBoost, threshold tuning, SHAP (Alan)
results/core_model/        Alan's recorded results (metrics, SHAP, errors by state/cause/year)
results/core_model_reproduced/  Re-run of Alan's script from 06 (verification)
results/decision_tree/     Aisyah's decision tree results (validation, test, leaf sweep)
results/xgboost/           XGBoost input sets and leakage check (Naman)
results/final/             Final table and figures for the report
report/                    Role C results report and technical report draft
docs/                      Role C README and handoff notes, archived 2020-only README
tests/                     pytest checks for the pipeline and the core model
```

## How to run (Google Colab)

Each notebook has an **Open in Colab** badge and a setup cell that mounts Google Drive and clones this repo. Data and results live in the shared Drive folder `MyDrive/ENGR418_wildfire_data` (see [`data/README.md`](data/README.md) to share it).

| Order | Run | Time | Produces |
|---|---|---|---|
| 1 | `01_build_dataset.ipynb` | ~15 min | `processed/fires_clean.parquet`, `column_policy.csv` |
| 2 | `02_eda.ipynb` | ~1 min | `figures/*.png` |
| 3 | `04_decision_tree.ipynb` | ~35 min | `results/decision_tree/` |
| 4 | `05_xgboost.ipynb`, first with `RUN_TEST = False`, then with `True` | ~20 min each | `results/xgboost/` |
| 5 | `06_results_summary.ipynb` (also re-runs `train_core_model.py`) | ~10 min | `results/final/final_results.md` and figures |

Locally: `pip install -r requirements.txt`, then `python -m pytest -q` (55 tests; they use small fake data, no download needed).

## Results

All models, from `06_results_summary.ipynb` (`results/final/final_results.csv`). Validation = 2017–18, test = 2019–20.

| Source | Model | Inputs | Val macro-F1 | Test macro-F1 | Test Large recall | Test Large precision |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Always predict Small | 0 | 0.319 | 0.320 | 0.0% | 0.0% |
| Aisyah | Coffield-style tree (VPD + NDVI, 4 leaves) | 2 | 0.233 | 0.235 | 70.0% | 2.5% |
| Aisyah | Tuned decision tree ¹ | 107 | 0.399 | 0.367 | 54.2% | 5.9% |
| Alan | Random Forest, core 20, tuned threshold | 20 | 0.461 | 0.441 | 20.4% | 14.9% |
| Alan | XGBoost, core 20, tuned threshold | 20 | 0.460 | 0.436 | 27.5% | 14.7% |
| Naman | XGBoost, all inputs | 106 | 0.468 | 0.431 | 17.0% | 13.2% |
| Naman | **XGBoost, top 15 inputs (final model)** | 15 | 0.463 | 0.426 | 11.2% | 13.3% |
| Naman | XGBoost, core 20 | 20 | 0.446 | 0.428 | 19.7% | 17.4% |

¹ Includes `SOURCE_SYSTEM_TYPE`, which the leakage check later excluded, so it was not eligible as the final model.

**How the final model was chosen.** Same rule throughout: among models within 0.01 of the best **validation** macro-F1, take the one with the fewest inputs. That is XGBoost on the top 15 inputs. Test scores were computed once, after the choice, and played no part in it.

**Reproduction check.** `06_results_summary.ipynb` re-ran Alan's unchanged `train_core_model.py` on the shared data (`results/final/reproduction_check.csv`). Every model's macro-F1 matched his recorded run within 0.002 (small XGBoost library-version differences). Because his Random Forest and XGBoost were nearly tied on validation, the re-run's selected core model is the Random Forest instead of XGBoost; the table shows both. It uses the re-run numbers.

**Main findings**
- **All four ensemble models perform about the same.** Validation macro-F1 is 0.446–0.468 and test macro-F1 is 0.426–0.441. Every model scores lower on 2019–20 than on 2017–18, so the later years were harder to predict.
- **15 inputs are enough.** XGBoost with the 15 most important inputs scores within 0.005 of XGBoost with all 106 inputs, on both validation and test.
- **A record-keeping column leaked size.** `SOURCE_SYSTEM_TYPE` (which database recorded the fire) has a Large share of 0.5% for non-federal records against 6.1% for interagency records. It was excluded; removing it cost only 0.003 validation macro-F1.
- **Class weighting is essential.** Unweighted models predict only "Small".
- **Ensembles beat a single tree.** The best tuned decision tree reached 0.399 validation macro-F1, against about 0.46 for Random Forest and XGBoost.
- **Large fires remain hard.** The tuned models catch 11–28% of large fires on test, and about 85% of their large-fire alerts are false. Lower thresholds catch more than 50%, but over 90% of the alerts are then false.
- **Remoteness drives large fires.** Few people and few fire stations nearby are the strongest single signals in the EDA. Population, human footprint, slope and dryness (VPD, ERC) lead the SHAP analysis.
- **Coffield's two-input tree does not transfer.** With VPD and NDVI only, the tree flags nearly every dry-day fire as Large.

## Team

| Member | Role | Main contributions |
|---|---|---|
| Naman Arora | Data lead | Data pipeline, leakage rulebook, EDA, XGBoost input-set study and leakage check, results summary, README |
| Aisyah Fadhilah | Decision trees | Coffield-style baseline, tuned decision trees, under- and overfitting analysis |
| Alan | Models and improvement | Core-20 Random Forest and XGBoost, threshold tuning, SHAP, error analysis, report draft |

## Reproducibility

Seed 42 everywhere. The split and the column rulebook are defined once in `src/wildfire/`. All preprocessing (imputation, encoding, class weights) is fitted on the training years only. Raw and processed data are not committed; notebook 01 downloads and rebuilds them.

## Generative AI use

The team used generative AI tools (Claude, ChatGPT) to help write code and drafts. All results were run, checked and reviewed by team members; details are in each member's individual GenAI declaration.

## References

1. Coffield, S. R., et al. (2019). Machine learning to predict final fire size at the time of ignition. *International Journal of Wildland Fire*, 28(11), 861–873.
2. Pourmohamad, Y., et al. (2024). Physical, social, and biological attributes for improved understanding and prediction of wildfires: FPA FOD-Attributes dataset. *Earth System Science Data*, 16, 3045–3060.
3. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
5. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
