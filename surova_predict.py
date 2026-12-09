"""Apply the trained SUROVA overall-survival models (random survival forest and DeepSurv) to new patients.

Input: a pandas DataFrame with the pre-treatment predictors, coded exactly as in the SUROVA database
(the column names are stored in SUROVA_models/preprocessing.json). Missing values may be left empty.
Output: for each model, a risk score (higher = worse prognosis) and the predicted mortality at 12, 36 and 60 months.

Usage:
    import pandas as pd, surova_predict as sp
    M = sp.load("SUROVA_models")
    X = sp.preprocess(new_patients_df, M)
    print(sp.predict(M, X))

The preprocessing reproduces the training-set procedure: age = training mean; variables with <= 10% missing values
in the training set = training mode; pre-treatment histology missing = category 0 ("not available");
remaining missing values = the IterativeImputer fitted in the training set.
"""
import json
import joblib
import numpy as np
import pandas as pd


def load(folder="SUROVA_models"):
    """Loads the trained models and the preprocessing objects saved by the notebook (section 11)."""
    import torch
    prep = json.load(open(f"{folder}/preprocessing.json"))
    imputer = joblib.load(f"{folder}/imputer.joblib")
    rsf = joblib.load(f"{folder}/rsf_model.joblib")
    ck = torch.load(f"{folder}/deepsurv_model.pt", map_location="cpu")
    class InputScaler(torch.nn.Module):      # first layer: log(CA-125) + standardisation (values stored in the checkpoint)
        def __init__(self, p):
            super().__init__()
            self.register_buffer("log_mask", torch.zeros(p, dtype=torch.bool))
            self.register_buffer("mu", torch.zeros(p)); self.register_buffer("sd", torch.ones(p))
        def forward(self, x):
            x = torch.where(self.log_mask, torch.log(torch.clamp(x, min=1.0)), x)
            return (x - self.mu) / self.sd
    net = torch.nn.Sequential(InputScaler(ck["in_features"]), torch.nn.Linear(ck["in_features"], ck["nodes"]), torch.nn.ReLU(),
                              torch.nn.BatchNorm1d(ck["nodes"]), torch.nn.Dropout(ck["dropout"]),
                              torch.nn.Linear(ck["nodes"], 1))
    net.load_state_dict(ck["state_dict"]); net.eval()
    base = pd.read_csv(f"{folder}/deepsurv_baseline_hazards.csv")          # columns: duration, baseline_hazard
    return {"prep": prep, "imputer": imputer, "rsf": rsf, "net": net,
            "base_time": base["duration"].to_numpy(float), "base_cumhaz": base["baseline_hazard"].cumsum().to_numpy(float)}


def preprocess(df, M):
    """Raw predictors -> imputed matrix in the column order used for training."""
    prep = M["prep"]; feat = prep["feature_names"]
    missing = [c for c in feat if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = df[feat].apply(pd.to_numeric, errors="coerce").copy()
    # same data cleaning as in the notebook (idempotent for already clean values)
    if "albumina_diag" in X:
        X["albumina_diag"] = X["albumina_diag"].apply(lambda v: v / 10 if v >= 10 else v)
    if "p33_mut_diag" in X:
        X["p33_mut_diag"] = X["p33_mut_diag"].replace([3, 4, 6, 7], 8)
    X["p9_age"] = X["p9_age"].fillna(prep["age_mean"])
    for c, v in prep["mode_values"].items():
        X[c] = X[c].fillna(v)
    X[prep["histology_column"]] = X[prep["histology_column"]].fillna(prep["histology_not_available_code"])
    return pd.DataFrame(M["imputer"].transform(X), columns=feat, index=df.index)


def predict(M, X, horizons=(12, 36, 60)):
    """Risk scores and predicted mortality (1 - survival) at the given horizons (months) for both models."""
    import torch
    horizons = np.asarray(horizons, float)
    out = pd.DataFrame(index=X.index)
    # RSF
    out["RSF risk score"] = np.asarray(M["rsf"].predict(X), float)
    S = np.vstack([fn(horizons) for fn in M["rsf"].predict_survival_function(X)])
    for j, h in enumerate(horizons): out[f"RSF mortality {int(h)} m"] = 1 - S[:, j]
    # DeepSurv: S(t|x) = exp(-H0(t) * exp(g(x))), H0 = cumulative Breslow baseline hazard
    with torch.no_grad():
        g = M["net"](torch.tensor(X.to_numpy(float), dtype=torch.float32)).numpy().ravel().astype(float)
    out["DeepSurv risk score"] = g
    k = np.searchsorted(M["base_time"], horizons, side="right") - 1
    H0 = np.where(k >= 0, M["base_cumhaz"][np.clip(k, 0, None)], 0.0)
    for j, h in enumerate(horizons): out[f"DeepSurv mortality {int(h)} m"] = 1 - np.exp(-H0[j] * np.exp(g))
    return out
