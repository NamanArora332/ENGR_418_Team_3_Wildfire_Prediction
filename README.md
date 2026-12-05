## Core-20 Model Development and Improvement

The Core-20 experiment evaluates Random Forest and XGBoost
classifiers using 274,242 wildfire records from 11 western
US states between 2011 and 2020.

### Implementation

- 20 discovery-time candidate features
- Random Forest and XGBoost
- Class weighting for imbalanced data
- Hyperparameter and decision-threshold tuning
- Chronological training, validation and testing
- SHAP feature importance and error analysis

### Experimental Results

| Model | Test Macro-F1 | Large-fire Recall |
|---|---:|---:|
| Majority baseline | 0.3199 | 0.00% |
| Weighted Random Forest | 0.3920 | 53.82% |
| Weighted XGBoost | 0.3934 | 54.19% |
| Tuned Random Forest | 0.4408 | 20.39% |
| Tuned XGBoost | 0.4343 | 19.55% |

XGBoost was selected using validation macro-F1.
Its test macro-F1 improved by approximately 35.76%
relative to the majority baseline.

Class weighting improved rare-class detection, but
threshold tuning demonstrated a trade-off between
macro-F1, recall and false alarms.

### Documentation and Reproduction

- [Core Model Documentation](docs/README_CORE_MODEL.md)
- [Full Model Script](train_core_model.py)
- [Model Results Report](report/Role_C_Model_Results.pdf)
- [Technical Report Draft](report/ENGR418_Team3_Technical_Report_Draft.pdf)
- [Experimental Results](results/core_model/model_metrics.csv)
- [SHAP Analysis](results/core_model/shap_xgb_weighted_d7.png)
- [Confusion Matrix](results/core_model/confusion_matrix.png)

Standard PyArrow reproduction remains pending.
This project is a research prototype and is not
intended for operational wildfire response.
