# Paired comparison of RSF, DeepSurv and Cox in the test set. Run inside the session of the main notebook:  %run -i SUROVA_formal_comparison.py
_need = ['rsf', 'model', 'X_test', 'X_test_tensor', 'S_rf', 'S_ds', 'S_cox', 'risk_cox_te', 'y_tr_sk', 'y_te_sk', 'HORIZONS', 'feat']
_missing = [v for v in _need if v not in globals()]
assert not _missing, f'Run the main notebook first in this session. Missing objects: {_missing}'

import numpy as np, pandas as pd, torch
from sklearn.utils import resample
from sksurv.metrics import concordance_index_censored

t_te_ = np.asarray(y_test["p433_os"], float); e_te_ = np.asarray(y_test["status"]).astype(bool)
risk_te = {
    "RSF":      np.asarray(rsf.predict(pd.DataFrame(np.asarray(X_test, float), columns=feat)), float),
    "DeepSurv": np.asarray(model.predict(torch.from_numpy(np.ascontiguousarray(np.asarray(X_test), dtype=np.float32)))).ravel().astype(float),
    "Cox":      np.asarray(risk_cox_te, float)}
cidx = lambda e, t, r: concordance_index_censored(e, t, r)[0]
c_te = {k: cidx(e_te_, t_te_, v) for k, v in risk_te.items()}
print("Test-set C-index:", {k: round(v, 3) for k, v in c_te.items()}, "")

rng = np.random.RandomState(42); B = 1000; pares = (("RSF", "Cox"), ("RSF", "DeepSurv"), ("DeepSurv", "Cox"))
boot = {p: [] for p in pares}
for _ in range(B):
    i = resample(np.arange(len(t_te_)), replace=True, random_state=rng)
    cb = {k: cidx(e_te_[i], t_te_[i], v[i]) for k, v in risk_te.items()}
    for a, b in pares: boot[(a, b)].append(cb[a] - cb[b])
recs = []
for a, b in pares:
    lo, hi = np.percentile(boot[(a, b)], [2.5, 97.5])
    recs.append({"Comparison": f"{a} vs {b}", "C-index difference": round(c_te[a] - c_te[b], 3),
                  "95% CI (paired bootstrap)": f"{lo:+.3f} to {hi:+.3f}"})
res_pair = pd.DataFrame(recs)
print("\nTest-set C-index differences (paired bootstrap, 1,000 resamples, same patients):")
print(res_pair.to_string(index=False))
print("A CI that includes 0 means the difference cannot be distinguished from chance in this test set; see the cross-validation above for other splits.")
pd.DataFrame({"Model": list(c_te), "Test C-index": [round(v, 3) for v in c_te.values()]}).to_excel("Test_C_index_three_models.xlsx", index=False)
res_pair.to_excel("Paired_C_index_differences_test.xlsx", index=False)

import numpy as np, pandas as pd, time
from sklearn.utils import resample
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, brier_score

B_COMP = 1000
n_te = len(y_te_sk); t_b = np.asarray(y_te_sk["time"], float); e_b = np.asarray(y_te_sk["event"]).astype(bool)
risk_c = {
    "RSF":      np.asarray(rsf.predict(pd.DataFrame(np.asarray(X_test, float), columns=feat)), float),
    "DeepSurv": np.asarray(model.predict(X_test_tensor)).ravel().astype(float),
    "Cox":      np.asarray(risk_cox_te, float)}
S_c = {"RSF": np.asarray(S_rf), "DeepSurv": np.asarray(S_ds), "Cox": np.asarray(S_cox)}
cols = ["C-index"] + [f"AUC {int(h)} m" for h in HORIZONS] + [f"Brier {int(h)} m" for h in HORIZONS]

def metrics_by_model(k, idx):
    c   = concordance_index_censored(e_b[idx], t_b[idx], risk_c[k][idx])[0]
    auc = cumulative_dynamic_auc(y_tr_sk, y_te_sk[idx], 1 - S_c[k][idx], HORIZONS)[0]
    bs  = brier_score(y_tr_sk, y_te_sk[idx], S_c[k][idx], HORIZONS)[1]
    return np.concatenate([[c], auc, bs])

model_list = ["RSF", "DeepSurv", "Cox"]; pares = [("RSF", "DeepSurv"), ("RSF", "Cox"), ("DeepSurv", "Cox")]
point = {k: metrics_by_model(k, np.arange(n_te)) for k in model_list}
print("Point estimates in the test set:")
print(pd.DataFrame(point, index=cols).T.round(3).to_string())

t0 = time.time(); rng = np.random.RandomState(42); boots = {k: [] for k in model_list}; failures = 0
for _ in range(B_COMP):
    i = resample(np.arange(n_te), replace=True, random_state=rng)
    try:
        m = {k: metrics_by_model(k, i) for k in model_list}
    except ValueError:
        failures += 1; continue
    for k in model_list: boots[k].append(m[k])
boots = {k: np.array(v) for k, v in boots.items()}
print(f"Valid resamples: {len(boots['RSF'])} of {B_COMP} ({time.time()-t0:.0f} s)")

recs = []
for a, b in pares:
    d = boots[a] - boots[b]; lo, hi = np.percentile(d, [2.5, 97.5], axis=0); pt = point[a] - point[b]
    rec = {"Comparison": f"{a} vs {b}"}
    for j, c in enumerate(cols): rec[c] = f"{pt[j]:+.3f} ({lo[j]:+.3f} to {hi[j]:+.3f})"
    recs.append(rec)
comp = pd.DataFrame(recs)
print("\nDifferences (first − second) with paired-bootstrap 95% CI:")
print(comp.set_index("Comparison").T.to_string())
print("Note: 3 comparisons x 7 metrics; some intervals may exclude 0 by chance. The main comparison is the C-index.")
with pd.ExcelWriter("Formal_comparison_RSF_DeepSurv_Cox.xlsx") as w:
    pd.DataFrame(point, index=cols).T.round(4).to_excel(w, sheet_name="Point estimates")
    comp.to_excel(w, sheet_name="Paired differences", index=False)
