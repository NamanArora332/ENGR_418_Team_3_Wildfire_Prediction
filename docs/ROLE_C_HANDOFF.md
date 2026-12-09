# Role C handoff

Use a fresh clone of main and a new branch. Copy this overlay into the root; it deliberately does not overwrite the root README, requirements.txt, or Role A/B notebooks. Review the diff. Add a prominent link in the root README to [Core model](docs/README_CORE_MODEL.md); merge the proposed README after teammate agreement. Run commands from the repository root. The core-specific README links are relative to docs/. Do not commit raw Parquet/CSV or individual declaration.

## Verify before merge

```bash
python -m pip install -r requirements-core-tested.txt
python train_core_model.py --data data/fires_clean.parquet --policy data/column_policy.csv --output results/core_model_reproduced --jobs 4
python -m pytest -q
```
Compare reproduced output to recorded results; do not overwrite original evidence until reconciled. Standard PyArrow reproduction remains pending. The four-page PDF is a team integration draft, not a substitute for Role A/B review.
