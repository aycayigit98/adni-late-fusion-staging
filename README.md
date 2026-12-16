# Multimodal late fusion for four-class Alzheimer's disease staging (ADNI)

Code for the paper **"A Multimodal Machine Learning Approach for Four-Class Alzheimer's Disease Staging"**
(Ayça Yiğit, Çiğdem Gökçek-Saraç, for the Alzheimer's Disease Neuroimaging Initiative; submitted to *Medical & Biological Engineering & Computing*).

Separate XGBoost one-vs-rest modules for neuropsychological tests (NP), regional MRI volumes,
plasma biomarkers (BIO) and amyloid PET produce out-of-fold probability scores, which a second-level
fusion classifier combines to stage participants as CN, EMCI, LMCI or AD. All steps are evaluated
with nested 5-fold cross-validation.

## Data

The data are **not included**. Under the ADNI Data Use Agreement they may not be redistributed.
Qualified researchers can apply for access at [adni.loni.usc.edu](https://adni.loni.usc.edu).

Download these files and put them in `data/` (or change `DATA_DIR` in `config.py`):

| File | Used for |
|---|---|
| `ADNIMERGE_11Nov2025.csv` | diagnoses, NP tests, FreeSurfer MRI volumes |
| `UPENN_PLASMA_FUJIREBIO_QUANTERIX_08Jan2026.csv` | plasma biomarkers |
| `UCBERKELEY_AMY_6MM_17Apr2026.csv` | amyloid PET |

Newer ADNI releases have different dates in the file names; update the names in the scripts if needed.

## Setup

Python 3.9.13 was used.

```bash
pip install -r requirements.txt
```

## Running

Run the scripts in `src/` in order. Each script prints its results and writes figures/tables to `outputs/`.

| Script | What it does |
|---|---|
| `01_np_module.py` | NP module: features, XGBoost OvR, out-of-fold scores |
| `02_mri_module.py` | MRI module (FreeSurfer volumes and ratios) |
| `03_plasma_module.py` | Plasma biomarker (BIO) module |
| `04_pet_module.py` | Amyloid PET module |
| `05_nested_cv_fusion.py` | Nested cross-validation of the full pipeline (main analysis) |
| `06_final_model_shap.py` | Final performance summary and SHAP interpretation |
| `07_subgroup_analysis.py` | Performance by modality-availability subgroup |
| `08_complete_case_analysis.py` | Imputed vs. complete-case modality contributions |
| `09_baseline_calibration.py` | Logistic-regression baseline and calibration |
| `10_cohort_and_phase.py` | Cohort characteristics and results by ADNI phase |
| `11_paper_figures.py` | Figures for the paper |
| `12_summary_figure.py` | Summary figure of complete-case results |

`05_nested_cv_fusion.py` runs the main model by default (no availability indicators, all 12 NP features,
imputation of missing modality scores). The analyses reported as sensitivity analyses use:

```bash
python src/05_nested_cv_fusion.py --flags          # with modality-availability indicators
python src/05_nested_cv_fusion.py --reduced-np     # NP without diagnosis-defining tests
python src/05_nested_cv_fusion.py --complete-case  # participants with NP, MRI and PET only
```

The random seed is fixed at 42. Code comments and console messages are partly in Turkish.

## Citation

If you use this code, please cite the paper (reference will be added after publication).

## Acknowledgments

Data used in this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database
(adni.loni.usc.edu). The ADNI investigators contributed to the design and implementation of ADNI and/or
provided data but did not participate in the analysis or writing of this work.

## License

MIT
