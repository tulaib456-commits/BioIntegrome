# Testing

## Running the tests

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

GitHub Actions runs the same tests on every push and pull request.

## What the tests cover

| Layer | What it checks | Files |
|---|---|---|
| Known answers | Statistics match published R results and independent SciPy or lifelines calculations | `test_figure_studio_stats.py` |
| Planted truth | Simulated RNA-seq and proteomics data with known changes: does the pipeline find them, and does it invent others? | `test_transcriptomics_engine.py`, `test_proteomics_engine.py`, `sim_data.py` |
| Leakage | Classifiers score near chance when labels are shuffled | `test_transcriptomics_engine.py` |
| Messy input | Wide layouts, decimal commas, numbers stored as text, duplicate columns, missing values, tiny groups, constant columns | `test_figure_studio_data_and_plots.py` |
| Pages | The Streamlit pages are opened and clicked through | `test_*_page.py`, `test_proteomics_upgrade_pages.py` |

## Not covered

- Sign-in, account plans and hosting
- Enrichr, which needs internet access
- Deep learning training
- PDF report content
- Download behavior in Safari and Firefox
- Very large real datasets

## Reference results

A change in any of these results is treated as a bug until explained.

| Dataset | Analysis | Expected result |
|---|---|---|
| `tests/data/Hemoglobin.xlsx` (50 patients) | Paired t-test, before vs after | t = -3.9129, p = 0.000281, d_z = -0.553 |
| R `sleep` | Paired t-test | t = -4.0621, p = 0.002833 |
| R `PlantGrowth` | One-way ANOVA | F = 4.846, p = 0.01591 |
| R `PlantGrowth` | Tukey, trt2 vs trt1 | p = 0.0120 |

## Statistical rules

1. Analyses with multiple tests are corrected for multiple testing (Holm, Benjamini-Hochberg or Tukey).
2. Feature selection for machine learning happens inside each cross-validation fold.
3. Missing values are never silently converted to p = 1.0. Untestable genes are reported and left out of the FDR correction.
4. Invalid input is refused with a clear message.
5. Every confirmed bug gets a test that reproduces it.
