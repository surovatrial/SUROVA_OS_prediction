# Development of Pretreatment Machine-Learning Models to Predict Overall Survival in Patients With Advanced Epithelial Ovarian Cancer Undergoing Cytoreductive Surgery: An International Multicenter Study

Analysis code for: *Development of Pretreatment Machine-Learning Models to Predict Overall Survival in Patients With Advanced Epithelial Ovarian Cancer Undergoing Cytoreductive Surgery: An International Multicenter Study* (International Journal of Gynecological Cancer; under revision).

The study develops and compares a random survival forest (RSF) and a DeepSurv neural network, with a Cox proportional hazards
model as conventional comparator, using only information available before treatment, in patients from the SUROVA cohort who
underwent cytoreductive surgery. Time zero is the start of treatment; the outcome is overall survival.

> **No patient-level data are included in this repository.** See "Data availability".

## Contents

| File | Description |
|---|---|
| `SUROVA_RSF_DeepSurv.ipynb` | The analysis of ONE imputed dataset, to be run from top to bottom: data preparation, variable selection (training set only), RSF and DeepSurv, Cox comparator, performance (C-index, time-dependent AUC, Brier score), calibration and permutation importance. |
| `surova_prep.py` | Preprocessing fitted in the training set only: indicator variables for race and histology, histology rule and multiple imputation (chained equations). |
| `SUROVA_formal_comparison.py` | Paired bootstrap comparison of the C-index of RSF, DeepSurv and Cox in the test set (run from the notebook). |
| `SUROVA_pool_imputations.py` | Pools the results of the five imputed datasets (Rubin-type pooling) and redraws Figures 2-4 from the pooled results. |
| `Feature_selection_training_CV.xlsx` | Result of the variable selection in the training set (permutation importance in 5-fold cross-validation). It is reused by the notebook; delete it to repeat the selection. |
| `requirements.txt` | Exact package versions used. |
| `LICENSE` | Restricted research-use licence. |

## How to run the analysis

1. Install Python 3.11 and the packages: `pip install -r requirements.txt`.
2. Place the SUROVA database in this folder as `surova_dataset.xlsx` (not distributed; see "Data availability").
3. Run the notebook once for each imputed dataset (`SUROVA_IMP` = 1 to 5). Each run writes its results to `results/imputation_<k>/`.
   Windows (Command Prompt):
   ```
   set SUROVA_IMP=1
   python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results --output SUROVA_RSF_DeepSurv_imputation_1.ipynb SUROVA_RSF_DeepSurv.ipynb
   ```
   Linux / macOS:
   ```
   SUROVA_IMP=1 python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results --output SUROVA_RSF_DeepSurv_imputation_1.ipynb SUROVA_RSF_DeepSurv.ipynb
   ```
   Repeat with `SUROVA_IMP` = 2, 3, 4 and 5. The notebook can also be opened in Jupyter and run cell by cell, in a single session (later sections use objects created by earlier ones).
4. Pool the five runs: `cd results` and `python ../SUROVA_pool_imputations.py`. The pooled tables and figures are written to `results/pooled/`.

**Reproducibility note.** The data split and all seeds are fixed (`random_state = 42`; the seed of the imputation is the number of the imputed dataset), but DeepSurv training is not guaranteed
to be bit-for-bit reproducible across hardware and library versions.

**Intended use and limitations.** These models are research prototypes developed and internally validated in one cohort
(held-out test set, internal-external cross-validation and bootstrap estimates). They have not been externally validated and must not be used for
clinical decisions.

## Data availability

Individual patient data cannot be made publicly available because of ethical and data-protection restrictions
(the data are anonymised and centrally stored). In accordance with the journal's guidelines, the data will be provided for
independent analysis by a team selected by the Editorial Team, for additional analyses or for the reproducibility of this study
in other centres, if requested (contact: Pilar Ordás Cernadas, pordascerna@unav.es).

## Citation

If you use this code, please cite the article above.

## Contact

Pilar Ordás Cernadas, Clínica Universidad de Navarra, pordascerna@unav.es
