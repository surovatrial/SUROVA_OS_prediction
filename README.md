# Pretreatment machine-learning prediction of overall survival in epithelial ovarian cancer (SUROVA)

Code for: *Pretreatment Machine-Learning Prediction of Overall Survival in Epithelial Ovarian Cancer:
An International Multicenter Study* (International Journal of Gynecological Cancer; under revision).

The study develops and compares a random survival forest (RSF) and a DeepSurv neural network, with a Cox proportional hazards
model as conventional benchmark, using only information available before treatment, in patients from the SUROVA cohort who
underwent cytoreductive surgery. Time zero is the start of treatment; the outcome is overall survival.

> **No patient-level data are included in this repository.** See "Data availability".

## Contents

| File | Description |
|---|---|
| `SUROVA_RSF_DeepSurv.ipynb` | The complete analysis, to be run from top to bottom: data preparation, variable selection (training set only), RSF and DeepSurv, Cox benchmark, performance (C-index, time-dependent AUC, Brier score), calibration and variable importance. At the end it exports the trained models. |
| `SUROVA_sensitivity_analyses.py` | Sensitivity analyses, subgroup analyses and internal-external cross-validation by region (Supplementary Tables S2-S7). Run after the notebook, in the same session. |
| `SUROVA_formal_comparison.py` | Paired comparison of RSF, DeepSurv and Cox in the test set. Run after the notebook, in the same session. |
| `requirements.txt` | Exact package versions used. |
| `LICENSE` | PolyForm Strict License 1.0.0: noncommercial use only; no distribution or modification of the code. |

## How to run the analysis

1. Install Python 3.11 and the packages: `pip install -r requirements.txt`.
2. Place the SUROVA database in this folder as `surova_dataset.xlsx` (not distributed; see "Data availability").
3. Open `SUROVA_RSF_DeepSurv.ipynb` in Jupyter and run all cells **in order**, in a single session. Later sections use objects created by earlier ones.
4. Each section writes its tables to Excel files in the working folder (named in the first comment line of each cell).
5. After the notebook, in the same session, run `%run -i SUROVA_sensitivity_analyses.py` and `%run -i SUROVA_formal_comparison.py`. The analysis with time zero at surgery (Supplementary Table S4) also needs the database with the surgery-date column, saved as `surova_dataset_con_fecha_cirugia.xlsx`; it is skipped if that file is not present.

Approximate run times on a standard laptop (CPU only): variable selection about 20 min; RSF hyperparameter search about 100 min; DeepSurv search 10-15 min; permutation importance in the test set (RSF) about 80 min; sensitivity script about 1.5-2 hours.

**Reproducibility note.** The data split and all seeds are fixed (`random_state = 42`), but DeepSurv training is not guaranteed
to be bit-for-bit reproducible across hardware and library versions.

## Data availability

Individual patient data cannot be made publicly available because of ethical and data-protection restrictions
(the data are anonymised and centrally stored). In accordance with the journal's guidelines, the data will be provided for
independent analysis by a team selected by the Editorial Team, for additional analyses or for the reproducibility of this study
in other centres, if requested (contact: Pilar Ordás Cernadas, pordascerna@unav.es).

## Citation

If you use this code, please cite the article above.

## Contact

Pilar Ordás Cernadas, Clínica Universidad de Navarra, pordascerna@unav.es


