# Formal comparison of RSF, DeepSurv and Cox in the test set. Run INSIDE the session of the main notebook with:  %run -i SUROVA_formal_comparison.py
# (it uses the trained models and predictions of the main notebook: rsf, model, X_test, S_rf, S_ds, S_cox, risk_cox_te, y_tr_sk, y_te_sk, HORIZONS, feat).
# Output: Test_C_index_three_models.xlsx, Paired_C_index_differences_test.xlsx. A few minutes.
_need = ['rsf', 'model', 'X_test', 'y_test', 'risk_cox_te', 'feat']
_missing = [v for v in _need if v not in globals()]
assert not _missing, f'Run the main notebook first in this session. Missing objects: {_missing}'

# C-index of Cox, RSF and DeepSurv in the test set and paired differences (bootstrap over the same patients)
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
