# Individual GenAI declaration support (not a completed declaration)

- Tool used: ChatGPT, December 5, 2026.
- Purpose: generate and run the core-20 training script, produce metrics, SHAP, error analysis, PDF and documentation from the supplied Role A dataset and project plan.
- Evidence: preserve this chat, code, output logs and the CSVs under `results/core_model/`.
- Verified in this run: unique IDs and class derivation; policy allowlist; all 26 decoded columns' missing percentages and cardinalities; class/year counts; second decode equality; SHAP additivity; three new unit tests.
- Outstanding human checks: rerun using PyArrow, review leakage and feature vintage assumptions, review tuning and report, compare against teammate's evaluation harness, perform reviewed commit / PR. Describe actual edits and checks in the individual's own reflection; do not claim unperformed checks.
