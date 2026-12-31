# BioIntegrome

BioIntegrome is a web platform that lets wet-lab researchers analyze transcriptomics and proteomics data, and make statistical figures, without writing code.

Live app: https://biointegrome.streamlit.app

## What it does

**Transcriptomics**
- Input checks for sample groups, negative counts, empty libraries and text columns
- Filtering, CPM and median-of-ratios normalization, quality control and PCA
- Two-group differential expression (Welch's t-test on log2 CPM, Benjamini-Hochberg FDR)
- Multi-group ANOVA with Tukey post-hoc tests
- Gene set enrichment through Enrichr
- Machine learning classifiers, with gene selection inside each cross-validation fold
- PDF reports

**Proteomics**
- Readers for MaxQuant and DIA-NN output
- Missing-value analysis, with a choice of no imputation or Perseus-style imputation
- A separate table for proteins detected in only one group, which cannot be t-tested
- Differential analysis, ANOVA and machine learning

**Proteomics Discovery**
- Ranked shortlist of candidate proteins
- UniProt profiles, STRING interactions, AlphaFold and PDB structures
- Dose-response (IC50) analysis

**Figure Studio**
- Long and wide data layouts, with PNG and SVG export
- Group comparisons with multiple-testing correction, paired tests, correlation, Kaplan-Meier with log-rank, forest and Venn plots

## How it is validated

The test suite checks whether the answers are right, not only whether the code runs:

- **Known answers:** statistics are compared with published R results and independent SciPy calculations.
- **Planted truth:** simulated RNA-seq and proteomics data contain known changes, so recall and false discoveries can be measured.
- **Null data:** when nothing truly differs, the pipeline should report almost nothing.
- **Leakage check:** with shuffled labels, classifiers should score near chance.
- **Messy input:** missing values, tiny groups, constant columns and unusual file formats.

Version 2.1 removed a machine learning option that chose genes using all samples before cross-validation. On pure noise, it reported 100% accuracy. See [CHANGES_v2.1.md](CHANGES_v2.1.md) and [TESTING.md](TESTING.md).

## Limitations

- Differential expression uses a t-test on log2 CPM. It does not fit a negative binomial model such as DESeq2 or edgeR, and does not support covariates or batch terms. For small RNA-seq studies, confirm key results with a dedicated count-based method.
- Machine learning results from small datasets are exploratory and need independent validation.
- Deep learning training is not covered by the test suite.
- For research use only, not for clinical decisions.

## Running the tests

Python 3.11 is used in continuous integration.

```bash
git clone https://github.com/tulaib456-commits/BioIntegrome.git
cd BioIntegrome
pip install -r requirements.txt pytest
python -m pytest -q
```

The app starts with `streamlit run app.py`. It needs Supabase sign-in settings, which are not included in this repository.

## Project layout

| Folder | Contents |
|---|---|
| `pages/` | Streamlit pages |
| `modules/transcriptomics/` | RNA-seq analysis |
| `modules/proteomics/` | Proteomics analysis and discovery tools |
| `modules/figure_studio/` | Data loading, plots and statistics |
| `tests/` | Test suite and simulated data |

## How it was built

Designed and developed by Muhammad Tulaib Iqbal, a molecular biologist and immunologist, using AI-assisted programming. He is responsible for the product design, biological requirements, method selection and validation.
