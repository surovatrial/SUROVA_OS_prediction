# Sensitivity analyses (Supplementary Tables S2-S7). Run inside the session of the main notebook:  %run -i SUROVA_sensitivity_analyses.py
import numpy as np, pandas as pd, os, time, random, gc, traceback, warnings
warnings.filterwarnings("ignore")
import torch
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
from pycox.models import CoxPH
assert "make_ds_net" in globals() and "best_wd" in globals(), "Run the main notebook first, in this same session: it defines the DeepSurv network and its hyperparameters"

_need = ["rsf", "model", "data_filtrado", "before_decision", "y_train", "y_test", "X_test", "X_test_tensor",
         "best_leaf", "best_split", "best_nodes", "best_drop", "best_lr", "best_wd", "best_epochs", "idx_tr_sel", "cand", "SEL_VARS", "DATA_FILE"]
_missing = [v for v in _need if v not in globals()]
assert not _missing, f"Run the main notebook first in this session. Missing objects: {_missing}"

OS, HC = "p433_os", "p93_histology_preop"
HORIZ = np.array([12.0, 36.0, 60.0])
B_SENS = 500
S_OUT = "Sensitivity_results"; os.makedirs(S_OUT, exist_ok=True)
METRICS = ["C-index", "AUC 12 m", "AUC 36 m", "AUC 60 m"]

PRIMARY = [str(c) for c in rsf.feature_names_in_]
SUBJ = ["p91_vol_surgeon", "p104_complex"]
SUBJ3 = SUBJ + ["resectable_img"]
PROC = ["p39_ct_diag", "p40_petct_diag", "p88_diag_lap"]
DEC = ["p105_decision"]
GEO = ["lat", "lon", "cluster"]

IDX_ALL = data_filtrado.index
IDX_TR, IDX_TE = train_test_split(IDX_ALL, test_size=0.2, random_state=42)
assert len(IDX_TR) == len(y_train) and len(IDX_TE) == len(y_test) == len(X_test)
assert np.allclose(data_filtrado.loc[IDX_TE, OS].astype(float).values, np.asarray(y_test[OS], float)), "The split does not match the main analysis"
print("Training:", len(IDX_TR), "| test:", len(IDX_TE), "| primary predictors:", len(PRIMARY))

coordenadas_paises = {
    "Netherlands": {"lat": 52.1326, "lon": 5.2913},
    "Argentina": {"lat": -38.4161, "lon": -63.6167},
    "Bosnia and Herzegovina": {"lat": 43.9159, "lon": 17.6791},
    "Lebanon": {"lat": 33.8547, "lon": 35.8623},
    "Italy": {"lat": 41.8719, "lon": 12.5674},
    "Spain": {"lat": 40.4637, "lon": -3.7492},
    "United Kingdom": {"lat": 55.3781, "lon": -3.4360},
    "Armenia": {"lat": 40.0691, "lon": 45.0382},
    "Greece": {"lat": 39.0742, "lon": 21.8243},
    "Bulgaria": {"lat": 42.7339, "lon": 25.4858},
    "Ukraine": {"lat": 48.3794, "lon": 31.1656},
    "Taiwan": {"lat": 23.6978, "lon": 120.9605},
    "Ukrai": {"lat": 48.3794, "lon": 31.1656},
    "Turkey": {"lat": 38.9637, "lon": 35.2433},
    "Czechia (Czech Republic)": {"lat": 49.8175, "lon": 15.4730},
    "Jordan": {"lat": 30.5852, "lon": 36.2384},
    "Poland": {"lat": 51.9194, "lon": 19.1451},
    "Japan": {"lat": 36.2048, "lon": 138.2529},
    "Moldova": {"lat": 47.4116, "lon": 28.3699},
    "Switzerland": {"lat": 46.8182, "lon": 8.2275},
    "Portugal": {"lat": 39.3999, "lon": -8.2245},
    "Uruguay": {"lat": -32.5228, "lon": -55.7658},
    "India": {"lat": 20.5937, "lon": 78.9629},
    "Germany": {"lat": 51.1657, "lon": 10.4515},
    "Mexico": {"lat": 23.6345, "lon": -102.5528},
    "Slovenia": {"lat": 46.1512, "lon": 14.9955},
    "Egypt": {"lat": 26.8206, "lon": 30.8025},
    "Iran": {"lat": 32.4279, "lon": 53.6880},
    "Tunisia": {"lat": 33.8869, "lon": 9.5375},
    "Azerbaijan": {"lat": 40.1431, "lon": 47.5769},
    "Austria": {"lat": 47.5162, "lon": 14.5501},
    "Romania": {"lat": 45.9432, "lon": 24.9668},
    "Peru": {"lat": -9.1900, "lon": -75.0152},
    "Estonia": {"lat": 58.5953, "lon": 25.0136},
    "Belarus": {"lat": 53.7098, "lon": 27.9534},
    "China": {"lat": 35.8617, "lon": 104.1954},
    "Nepal": {"lat": 28.3949, "lon": 84.1240},
    "France": {"lat": 46.6034, "lon": 1.8883},
    "Georgia": {"lat": 42.3154, "lon": 43.3569},
    "Brazil": {"lat": -14.2350, "lon": -51.9253},
    "Croatia": {"lat": 45.1000, "lon": 15.2000},
    "Kazakhstan": {"lat": 48.0196, "lon": 66.9237},
    "Russia": {"lat": 61.5240, "lon": 105.3188},
    "Nigeria": {"lat": 9.0820, "lon": 8.6753},
    "Tanzania": {"lat": -6.3690, "lon": 34.8888},
    "Ireland": {"lat": 53.1424, "lon": -7.6921},
    "North Macedonia": {"lat": 41.6086, "lon": 21.7453},
    "Belgium": {"lat": 50.8503, "lon": 4.3517},
    "Vietnam": {"lat": 14.0583, "lon": 108.2772},
    "Sweden": {"lat": 60.1282, "lon": 18.6435},
    "Finland": {"lat": 61.9241, "lon": 25.7482},
    "Kenya": {"lat": -1.2921, "lon": 36.8219},
    "Pakistan": {"lat": 30.3753, "lon": 69.3451},
    "Indonesia": {"lat": -0.7893, "lon": 113.9213},
    "Venezuela": {"lat": 6.4238, "lon": -66.5897},
    "South korea": {"lat": 35.9078, "lon": 127.7669},
}
from sklearn.cluster import DBSCAN
_ctry = (before_decision["p5_country"] if "p5_country" in before_decision.columns else data["p5_country"]).reindex(before_decision.index)
GEOD = pd.DataFrame(index=before_decision.index)
GEOD["lat"] = _ctry.map(lambda x: coordenadas_paises.get(x, {}).get("lat"))
GEOD["lon"] = _ctry.map(lambda x: coordenadas_paises.get(x, {}).get("lon"))
assert GEOD.loc[IDX_ALL, ["lat", "lon"]].notna().all().all(), "Countries without coordinates: " + str(_ctry.loc[IDX_ALL][GEOD.loc[IDX_ALL, "lat"].isna()].unique())
GEOD["cluster"] = np.nan
GEOD.loc[IDX_ALL, "cluster"] = DBSCAN(eps=0.001, min_samples=5, metric="haversine").fit_predict(np.radians(GEOD.loc[IDX_ALL, ["lat", "lon"]].astype(float)))
print("Clusters:", GEOD.loc[IDX_ALL, "cluster"].nunique())

def sx_raw(idx, cols):
    """Raw (not imputed) predictor matrix for the patients 'idx' (before_decision already has the albumin and p33 cleaning)."""
    return pd.DataFrame({c: (GEOD.loc[idx, c] if c in GEO else pd.to_numeric(before_decision.loc[idx, c], errors="coerce")) for c in cols}, index=idx)

def sx_prepare(raw_tr, raw_te):
    """Same treatment as the main analysis, fitted in the training set only: age mean, mode (<= 10% missing), histology not available = 0, IterativeImputer."""
    tr, te = raw_tr.copy(), raw_te.copy()
    am = tr["p9_age"].mean(); tr["p9_age"] = tr["p9_age"].fillna(am); te["p9_age"] = te["p9_age"].fillna(am)
    thr = 0.1 * len(tr)
    for c in [c for c in tr.columns if c not in ("p9_age", HC) and tr[c].isnull().sum() <= thr]:
        mo = tr[c].mode()[0]; tr[c] = tr[c].fillna(mo); te[c] = te[c].fillna(mo)
    tr[HC] = tr[HC].fillna(0); te[HC] = te[HC].fillna(0)
    imp = IterativeImputer(random_state=42)
    Xtr = pd.DataFrame(imp.fit_transform(tr), columns=tr.columns, index=tr.index)
    Xte = pd.DataFrame(imp.transform(te), columns=te.columns, index=te.index)
    return Xtr, Xte

def _ds_horizons(sv):
    idx = np.asarray(sv.index, dtype=float)
    return np.column_stack([1 - sv.loc[sv.index[np.argmin(np.abs(idx - h))]].values for h in HORIZ])

def sx_fit(Xtr, t_tr, e_tr, Xte):
    """RSF and DeepSurv with the hyperparameters of the primary model. Returns risk scores and risk at 12/36/60 months for the test patients."""
    t_tr = np.asarray(t_tr, float); e_tr = np.asarray(e_tr).astype(bool)
    ysk = Surv.from_arrays(event=e_tr, time=t_tr)
    m_rsf = RandomSurvivalForest(n_estimators=500, min_samples_leaf=best_leaf, min_samples_split=best_split, n_jobs=-1, random_state=42).fit(Xtr, ysk)
    chf = m_rsf.predict_cumulative_hazard_function(Xte, return_array=True); ut = m_rsf.unique_times_
    out = {"rsf_risk": np.asarray(m_rsf.predict(Xte), float),
           "rsf_h": np.column_stack([chf[:, max(np.searchsorted(ut, h, side="right") - 1, 0)] for h in HORIZ])}
    del m_rsf; gc.collect()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    A = torch.tensor(np.ascontiguousarray(Xtr.to_numpy(), dtype=np.float32)); Z = torch.tensor(np.ascontiguousarray(Xte.to_numpy(), dtype=np.float32))
    net = make_ds_net(Xtr.to_numpy(), [str(c) for c in Xtr.columns], best_nodes, best_drop)
    m_ds = CoxPH(net, torch.optim.Adam(net.parameters(), lr=best_lr, weight_decay=best_wd))
    bs = 127 if len(A) % 128 == 1 else 128
    m_ds.fit(A, (torch.tensor(t_tr, dtype=torch.float32), torch.tensor(e_tr.astype(np.int64))), bs, best_epochs, verbose=False)
    m_ds.compute_baseline_hazards()
    out["ds_risk"] = np.asarray(m_ds.predict(Z, numpy=True)).ravel()
    out["ds_h"] = _ds_horizons(m_ds.predict_surv_df(Z))
    del m_ds, net; gc.collect()
    return out

def sx_pred_main():
    """Predictions of the primary models (already trained in the main notebook) for the test patients."""
    chf = rsf.predict_cumulative_hazard_function(X_test, return_array=True); ut = rsf.unique_times_
    return {"rsf_risk": np.asarray(rsf.predict(X_test), float),
            "rsf_h": np.column_stack([chf[:, max(np.searchsorted(ut, h, side="right") - 1, 0)] for h in HORIZ]),
            "ds_risk": np.asarray(model.predict(X_test_tensor, numpy=True)).ravel(),
            "ds_h": _ds_horizons(model.predict_surv_df(X_test_tensor))}

def _met(t, e, risk, risk_h, ysk_tr):
    c = concordance_index_censored(e.astype(bool), t, risk)[0]
    try: a = np.asarray(cumulative_dynamic_auc(ysk_tr, Surv.from_arrays(event=e.astype(bool), time=t), risk_h, HORIZ)[0], float)
    except Exception: a = np.full(len(HORIZ), np.nan)
    return np.r_[c, a]

def sx_compare(t, e, ysk_tr, scen, ref=None, B=B_SENS, seed=42, label_n=None):
    """Test-set C-index (Harrell) and IPCW AUC at 12/36/60 months for every scenario, with percentile bootstrap 95% CI over the test patients
    (the same resamples for all scenarios, so that the differences against the reference scenario 'ref' are paired).
    scen = {label: predictions dict}. Returns (readable table, numeric table)."""
    t = np.asarray(t, float); e = np.asarray(e).astype(int); n = len(t)
    labels = list(scen); ref = ref or labels[0]
    keys = [(l, m) for l in labels for m in ("rsf", "ds")]
    point = {k: _met(t, e, scen[k[0]][k[1] + "_risk"], scen[k[0]][k[1] + "_h"], ysk_tr) for k in keys}
    boots = {k: [] for k in keys}; rng = np.random.RandomState(seed)
    for _ in range(B):
        ii = rng.randint(0, n, n)
        if e[ii].sum() < 5: continue
        for k in keys:
            boots[k].append(_met(t[ii], e[ii], scen[k[0]][k[1] + "_risk"][ii], scen[k[0]][k[1] + "_h"][ii], ysk_tr))
    rows, num = [], []
    for k in keys:
        l, m = k; b = np.array(boots[k]); p = point[k]
        lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
        row = {"Scenario": l, "Model": "RSF" if m == "rsf" else "DeepSurv"}
        nrow = dict(row)
        for j, nm in enumerate(METRICS):
            row[nm] = f"{p[j]:.3f} ({lo[j]:.3f}-{hi[j]:.3f})"; nrow[nm] = p[j]; nrow[nm + " low"] = lo[j]; nrow[nm + " high"] = hi[j]
        if l != ref:
            br = np.array(boots[(ref, m)]); d = b - br; dp = p - point[(ref, m)]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5], axis=0)
            for j, nm in enumerate(METRICS):
                row[f"Diff. {nm} vs {ref}"] = f"{dp[j]:+.3f} ({dlo[j]:+.3f} to {dhi[j]:+.3f})"
                nrow[f"Diff. {nm}"] = dp[j]; nrow[f"Diff. {nm} low"] = dlo[j]; nrow[f"Diff. {nm} high"] = dhi[j]
        rows.append(row); num.append(nrow)
    return pd.DataFrame(rows), pd.DataFrame(num)

def sx_run(name, fn):
    """Runs one block; an error in one block does not stop the rest of the notebook."""
    t0 = time.time()
    try: fn(); print(f"\n[{name}] finished in {(time.time() - t0) / 60:.1f} min")
    except Exception:
        print(f"\n[{name}] FAILED:"); traceback.print_exc()

def sx_save(path, sheets):
    with pd.ExcelWriter(os.path.join(S_OUT, path)) as w:
        for nm, d in sheets.items(): d.to_excel(w, sheet_name=nm[:31], index=False)
    print("Saved:", os.path.join(S_OUT, path))

PRI = sx_pred_main()
t_te = data_filtrado.loc[IDX_TE, OS].astype(float).values
e_te = data_filtrado.loc[IDX_TE, "status"].astype(int).values
ysk_tr_main = Surv.from_arrays(event=np.asarray(y_train["status"]).astype(bool), time=np.asarray(y_train[OS], float))

def block_models():
    sets = {
        "Primary model (27 predictors)": None,
        "Control: primary refitted here": PRIMARY,
        "Without surgeon-estimated disease burden and anticipated surgical complexity": [c for c in PRIMARY if c not in SUBJ],
        "Without surgeon-estimated disease burden, anticipated surgical complexity and resectability on imaging": [c for c in PRIMARY if c not in SUBJ3],
        "Without race": [c for c in PRIMARY if c != "p15_race"],
        "Primary + geographic variables (latitude, longitude, cluster)": PRIMARY + GEO,
        "Primary + treatment decision and process of care (CT, PET-CT, diagnostic laparoscopy)": PRIMARY + DEC + PROC,
        "Primary + all variables removed from the first submission": PRIMARY + DEC + PROC + GEO,
    }
    scen = {}
    for lab, cols in sets.items():
        if cols is None: scen[lab] = PRI; continue
        t0 = time.time()
        Xtr, Xte = sx_prepare(sx_raw(IDX_TR, cols), sx_raw(IDX_TE, cols))
        scen[lab] = sx_fit(Xtr, data_filtrado.loc[IDX_TR, OS], data_filtrado.loc[IDX_TR, "status"], Xte)
        print(f"  {lab}: {len(cols)} predictors, {(time.time() - t0) / 60:.1f} min")
        if cols is PRIMARY:
            print("  Control check (RSF risk scores refitted vs main notebook): max abs difference =", float(np.abs(scen[lab]["rsf_risk"] - PRI["rsf_risk"]).max()),
                  "| DeepSurv:", float(np.abs(scen[lab]["ds_risk"] - PRI["ds_risk"]).max()), "(DeepSurv is not bit-reproducible: small differences are expected)")
    readable, numeric = sx_compare(t_te, e_te, ysk_tr_main, scen, ref="Primary model (27 predictors)")
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(readable.drop(columns=[c for c in readable.columns if c.startswith("Diff. AUC 12") or c.startswith("Diff. AUC 60")]).to_string(index=False))
    sx_save("S2_objective_and_addback_models.xlsx", {"Table": readable, "Numeric": numeric,
            "Predictors": pd.DataFrame([(l, len(c) if c else len(PRIMARY), ", ".join(c if c else PRIMARY)) for l, c in sets.items()], columns=["Scenario", "n predictors", "Predictors"])})
sx_run("1. objective-only and add-back models", block_models)

def block_strata():
    dec = before_decision.loc[IDX_TE, "p105_decision"].astype(float).values
    res_a, num_a, res_b, num_b = [], [], [], []
    for code_, nm in ((0, "Primary surgery"), (1, "Neoadjuvant chemotherapy")):
        mk = dec == code_
        r, n_ = sx_compare(t_te[mk], e_te[mk], ysk_tr_main, {f"{nm}: primary model evaluated in the stratum": {k: v[mk] for k, v in PRI.items()}})
        r.insert(1, "Test patients", int(mk.sum())); r.insert(2, "Deaths", int(e_te[mk].sum())); res_a.append(r); num_a.append(n_)
        ids = data_filtrado.index[before_decision.loc[data_filtrado.index, "p105_decision"].astype(float).values == code_]
        itr, ite = train_test_split(ids, test_size=0.2, random_state=42)
        Xtr, Xte = sx_prepare(sx_raw(itr, PRIMARY), sx_raw(ite, PRIMARY))
        ttr, etr = data_filtrado.loc[itr, OS].astype(float).values, data_filtrado.loc[itr, "status"].astype(int).values
        pr = sx_fit(Xtr, ttr, etr, Xte)
        r2, n2 = sx_compare(data_filtrado.loc[ite, OS].astype(float).values, data_filtrado.loc[ite, "status"].astype(int).values,
                            Surv.from_arrays(event=etr.astype(bool), time=ttr), {f"{nm}: models refitted in the stratum": pr})
        r2.insert(1, "Training patients", len(itr)); r2.insert(2, "Test patients", len(ite))
        r2.insert(3, "Test deaths", int(data_filtrado.loc[ite, "status"].sum())); res_b.append(r2); num_b.append(n2)
    A, Bt = pd.concat(res_a), pd.concat(res_b)
    pd.set_option("display.width", 250)
    print("(a) Primary models evaluated by stratum\n", A.to_string(index=False)); print("\n(b) Models refitted by stratum\n", Bt.to_string(index=False))
    sx_save("S3_by_treatment_strategy.xlsx", {"Evaluated_primary_model": A, "Refitted_by_stratum": Bt,
            "Numeric_a": pd.concat(num_a), "Numeric_b": pd.concat(num_b)})
sx_run("2. by treatment strategy", block_strata)

_cands = [os.path.splitext(DATA_FILE)[0] + "_con_fecha_cirugia.xlsx", "albumina_original_con_fecha_cirugia.xlsx", "surova_dataset_con_fecha_cirugia.xlsx"]
SURGERY_DATE_FILE = next((f for f in _cands if os.path.exists(f)), _cands[0])
def block_time_zero():
    if not os.path.exists(SURGERY_DATE_FILE):
        print(f"Skipped: '{SURGERY_DATE_FILE}' not found. Put the database with the surgery-date column in this folder (e.g. albumina_original_con_fecha_cirugia.xlsx) or write its name in SURGERY_DATE_FILE, and run this cell again."); return
    ts = pd.read_excel(SURGERY_DATE_FILE); col = "dias_inicio_a_cirugia"
    assert col in ts.columns, f"{col} not in the file"
    key = ["p6_code", "p7_code_number"]
    dias = None
    try:
        ok = len(ts) >= before_decision.index.max() + 1 and np.allclose(pd.to_numeric(ts.loc[before_decision.index, OS], errors="coerce").fillna(-1).values,
                                                                       pd.to_numeric(before_decision[OS], errors="coerce").fillna(-1).values)
        if ok: dias = pd.to_numeric(ts.loc[before_decision.index, col], errors="coerce")
    except Exception: dias = None
    if dias is None:
        bd = before_decision[key].copy(); bd["_ix"] = bd.index
        m = bd.merge(ts[key + [col]], on=key, how="left", validate="many_to_one")
        dias = pd.Series(pd.to_numeric(m[col], errors="coerce").values, index=m["_ix"].values)
        print("Rows matched by identifiers (p6_code, p7_code_number)")
    dias = dias.reindex(IDX_ALL)
    nact = before_decision.loc[IDX_ALL, "p105_decision"].astype(float) == 1
    t_orig = data_filtrado[OS].astype(float)
    t_surg = t_orig.where(~nact, t_orig - dias / 30.4375)
    valid = ((~nact) | dias.between(1, 365)) & (t_surg > 0)
    print(f"Neoadjuvant patients: {int(nact.sum())} | excluded (no valid surgery date or survival from surgery <= 0): {int((nact & ~valid).sum())} | patients analysed: {int(valid.sum())}")
    itr, ite = IDX_TR[valid.loc[IDX_TR].values], IDX_TE[valid.loc[IDX_TE].values]
    Xtr, Xte = sx_prepare(sx_raw(itr, PRIMARY), sx_raw(ite, PRIMARY))
    etr, ete = data_filtrado.loc[itr, "status"].astype(int).values, data_filtrado.loc[ite, "status"].astype(int).values
    rows, nums = [], []
    for lab, tser in (("Time zero at first treatment (control, same patients)", t_orig), ("Time zero at cytoreductive surgery", t_surg)):
        ttr, tte = tser.loc[itr].values, tser.loc[ite].values
        pr = sx_fit(Xtr, ttr, etr, Xte)
        r, n_ = sx_compare(tte, ete, Surv.from_arrays(event=etr.astype(bool), time=ttr), {lab: pr})
        r.insert(1, "Training patients", len(itr)); r.insert(2, "Test patients", len(ite)); r.insert(3, "Test deaths", int(ete.sum()))
        rows.append(r); nums.append(n_)
    R = pd.concat(rows); pd.set_option("display.width", 250); print(R.to_string(index=False))
    sx_save("S_time_zero_at_surgery.xlsx", {"Table": R, "Numeric": pd.concat(nums)})
sx_run("3. time zero at surgery", block_time_zero)

GRUPOS = {
    "Western & Northern Europe": ["United Kingdom", "Germany", "Belgium", "Sweden", "Switzerland", "Netherlands", "France", "Ireland", "Finland", "Austria", "Estonia"],
    "Southern Europe": ["Spain", "Italy", "Greece", "Portugal", "Croatia", "Slovenia", "North Macedonia", "Bosnia and Herzegovina"],
    "Eastern Europe & Central Asia": ["Poland", "Czechia (Czech Republic)", "Romania", "Ukraine", "Belarus", "Bulgaria", "Russia", "Moldova", "Kazakhstan", "Armenia", "Georgia", "Azerbaijan"],
    "Middle East, North Africa & Turkey": ["Turkey", "Lebanon", "Iran", "Jordan", "Egypt", "Tunisia"],
    "South & East Asia": ["India", "South korea", "Pakistan", "Nepal", "Japan", "China", "Taiwan", "Vietnam", "Indonesia"],
    "Latin America": ["Mexico", "Peru", "Brazil", "Argentina", "Uruguay", "Venezuela"],
    "Sub-Saharan Africa": ["Kenya", "Nigeria", "Tanzania"],
}
REGION_DE = {p: r for r, ps in GRUPOS.items() for p in ps}
REG_OUT = [r for r in GRUPOS if r != "Sub-Saharan Africa"]
RAZA = {1: "African", 2: "Asian", 3: "Caucasian", 4: "Latin American", 5: "Other"}

def _km_median(t, e):
    t = np.asarray(t, float); e = np.asarray(e, int); S = 1.0
    for u in np.unique(t[e == 1]):
        S *= 1 - ((t == u) & (e == 1)).sum() / (t >= u).sum()
        if S <= 0.5: return u
    return np.nan
def _followup_median(t, status): return _km_median(t, 1 - np.asarray(status, int))

def _counts(t, e, r):
    try:
        _, conc, disc, tie, _ = concordance_index_censored(e.astype(bool), t, r); return conc, disc, tie
    except Exception: return 0, 0, 0
def c_pooled_pairs(groups):
    """Harrell C counting only comparable pairs inside each group (fold)."""
    cc = dd = tt = 0
    for t, e, r in groups:
        a, b, c = _counts(t, e, r); cc += a; dd += b; tt += c
    den = cc + dd + tt
    return np.nan if den == 0 else (cc + 0.5 * tt) / den
def c_ci(groups, B=1000, seed=42):
    rng = np.random.RandomState(seed); p = c_pooled_pairs(groups); bs = []
    for _ in range(B):
        g = []
        for t, e, r in groups:
            i = rng.randint(0, len(t), len(t)); g.append((t[i], e[i], r[i]))
        c = c_pooled_pairs(g)
        if not np.isnan(c): bs.append(c)
    bs = np.array(bs); return p, np.percentile(bs, 2.5), np.percentile(bs, 97.5), bs.std(ddof=1)
def pool_random(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float); w = 1 / se ** 2
    fixed = (w * est).sum() / w.sum(); Q = (w * (est - fixed) ** 2).sum(); k = len(est)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (se ** 2 + tau2)
    re = (wr * est).sum() / wr.sum(); ser = np.sqrt(1 / wr.sum()); I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    return re, re - 1.96 * ser, re + 1.96 * ser, I2, tau2
fmt3 = lambda p, lo, hi: f"{p:.3f} ({lo:.3f}-{hi:.3f})"

def block_regions():
    ctry = (before_decision["p5_country"] if "p5_country" in before_decision.columns else data["p5_country"]).reindex(IDX_ALL).replace({"Ukrai": "Ukraine"})
    M = pd.DataFrame({"pais": ctry, "centro": before_decision.loc[IDX_ALL, "p6_code"], "t": data_filtrado[OS].astype(float), "e": data_filtrado["status"].astype(int)})
    M["region"] = M["pais"].map(REGION_DE); bad = M.loc[M["region"].isna(), "pais"].unique()
    assert len(bad) == 0, f"Countries without region: {bad}"
    fix = {"?UC": "IUC", "ÇUM": "CUM", "MUGDMUGD": "MUGD", "RUN": "RUM"}
    M["centro"] = M["centro"].astype(str).str.upper().str.strip().str.replace(r"[\s\-]*\d+$", "", regex=True).replace(fix)
    M["raza"] = pd.to_numeric(before_decision.loc[IDX_ALL, "p15_race"], errors="coerce").map(RAZA).fillna("Not reported")
    M["estrategia"] = pd.to_numeric(before_decision.loc[IDX_ALL, "p105_decision"], errors="coerce").map({0: "Primary surgery", 1: "Neoadjuvant chemotherapy"})
    def summ(g): return pd.Series({"Countries": g["pais"].nunique(), "Centers": g["centro"].nunique(), "Patients": len(g), "Deaths": int(g["e"].sum()),
                                   "Deaths, %": round(100 * g["e"].mean(), 1), "Median follow-up, months": round(_followup_median(g["t"], g["e"]), 1)})
    tab = M.groupby("region").apply(summ); tab.loc["All regions"] = summ(M); tab = tab.reset_index()
    print("TABLE BY REGION\n", tab.to_string(index=False))
    race_tab = M.groupby("raza").apply(lambda g: pd.Series({"Patients": len(g), "Deaths": int(g["e"].sum())})).reset_index()
    print("\nRACE/ETHNICITY\n", race_tab.to_string(index=False))

    Xall_raw = sx_raw(IDX_ALL, PRIMARY); tt, ee = M["t"].values, M["e"].values
    oof = pd.DataFrame(index=IDX_ALL, columns=["fold", "r_rsf", "r_ds"], dtype=object); rows = []
    for reg in REG_OUT:
        te = (M["region"] == reg).values; tr = ~te; t0 = time.time()
        Xtr, Xte = sx_prepare(Xall_raw[tr], Xall_raw[te])
        pr = sx_fit(Xtr, tt[tr], ee[tr], Xte)
        ysk_tr = Surv.from_arrays(event=ee[tr].astype(bool), time=tt[tr])
        oof.loc[IDX_ALL[te], "fold"] = reg; oof.loc[IDX_ALL[te], "r_rsf"] = pr["rsf_risk"]; oof.loc[IDX_ALL[te], "r_ds"] = pr["ds_risk"]
        c1 = c_ci([(tt[te], ee[te], pr["rsf_risk"])]); c2 = c_ci([(tt[te], ee[te], pr["ds_risk"])])
        a1 = _met(tt[te], ee[te], pr["rsf_risk"], pr["rsf_h"], ysk_tr)[1:]; a2 = _met(tt[te], ee[te], pr["ds_risk"], pr["ds_h"], ysk_tr)[1:]
        rows.append({"Held-out region": reg, "Patients (held out)": int(te.sum()), "Deaths": int(ee[te].sum()), "Patients (training)": int(tr.sum()),
                     "C RSF": c1[0], "RSF low": c1[1], "RSF high": c1[2], "RSF SE": c1[3], "C DeepSurv": c2[0], "DeepSurv low": c2[1], "DeepSurv high": c2[2], "DeepSurv SE": c2[3],
                     "AUC12 RSF": a1[0], "AUC36 RSF": a1[1], "AUC60 RSF": a1[2], "AUC12 DeepSurv": a2[0], "AUC36 DeepSurv": a2[1], "AUC60 DeepSurv": a2[2]})
        print(f"  {reg:36s} n={int(te.sum()):4d} deaths={int(ee[te].sum()):4d} | RSF {fmt3(*c1[:3])} | DeepSurv {fmt3(*c2[:3])} ({(time.time() - t0) / 60:.1f} min)")
    R = pd.DataFrame(rows); ok = R["Deaths"] >= 20
    pr_, pd_ = pool_random(R.loc[ok, "C RSF"], R.loc[ok, "RSF SE"]), pool_random(R.loc[ok, "C DeepSurv"], R.loc[ok, "DeepSurv SE"])
    pooled = pd.DataFrame({"Model": ["RSF", "DeepSurv"], "Pooled C-index": [pr_[0], pd_[0]], "95% CI low": [pr_[1], pd_[1]], "95% CI high": [pr_[2], pd_[2]],
                           "I2, %": [pr_[3], pd_[3]], "tau2": [pr_[4], pd_[4]]})
    print("\nPOOLED (random effects, regions with >= 20 deaths)\n", pooled.round(4).to_string(index=False))

    def perf_by(col):
        d = M.join(oof).dropna(subset=["fold"]); out = []
        for lev, sub in list(d.groupby(col)) + [("All (out-of-region predictions)", d)]:
            row = {col: lev, "Patients": len(sub), "Deaths": int(sub["e"].sum())}
            for nm, rc in (("RSF", "r_rsf"), ("DeepSurv", "r_ds")):
                if sub["e"].sum() >= 10:
                    g = [(s["t"].values.astype(float), s["e"].values.astype(int), s[rc].values.astype(float)) for _, s in sub.groupby("fold")]
                    cc = c_ci(g, B=500); row[f"C-index {nm}"] = fmt3(*cc[:3])
                    row[f"{nm} C"], row[f"{nm} low"], row[f"{nm} high"] = cc[0], cc[1], cc[2]
                else: row[f"C-index {nm}"] = "not estimable (<10 deaths)"
            out.append(row)
        return pd.DataFrame(out)
    by_race, by_strat = perf_by("raza"), perf_by("estrategia")
    print("\nBY RACE/ETHNICITY\n", by_race.to_string(index=False)); print("\nBY STRATEGY\n", by_strat.to_string(index=False))
    sx_save("S4_S5_S6_regions_IECV_race.xlsx", {"S4_by_region": tab, "S5_IECV_by_region": R, "S5_pooled": pooled, "Race_counts": race_tab, "S6_by_race": by_race, "By_strategy_out_of_region": by_strat})
sx_run("4. regions, IECV and race", block_regions)

def block_missing():
    rows = []
    for v in cand:
        x = pd.to_numeric(before_decision[v], errors="coerce") if v in before_decision.columns else data_filtrado[v]
        mall, mtr, mte = x.loc[IDX_ALL].isna(), x.loc[IDX_TR].isna(), x.loc[IDX_TE].isna()
        rows.append({"Variable": v, "In the final model": "Yes" if v in SEL_VARS else "No",
                     "Missing, all (n)": int(mall.sum()), "Missing, all (%)": round(100 * mall.mean(), 1),
                     "Missing, training (n)": int(mtr.sum()), "Missing, training (%)": round(100 * mtr.mean(), 1),
                     "Missing, test (n)": int(mte.sum()), "Missing, test (%)": round(100 * mte.mean(), 1)})
    miss = pd.DataFrame(rows).sort_values("Missing, all (%)", ascending=False)
    print(f"Analysed patients: {len(IDX_ALL)} | training {len(IDX_TR)} | test {len(IDX_TE)}\n", miss.to_string(index=False))

    raw = pd.read_excel(DATA_FILE)
    elig = raw[(raw["p14_inclusion_revisado"] != 0) & (raw["p9_age"] >= 18)]
    dropped_missing = [
        "p41_central_diag", "p42_rightupper_diag", "p43_epigastrium_diag", "p44_leftupper_diag", "p45_leftplank_diag", "p46_leftlower_diag", "p47_pelvis_diag",
        "p48_rightlower_diag", "p49_rightflank_diag", "p50_upperjejunum_diag", "p51_lowerjejunum_diag", "p52_upperileum_diag", "p53_lowerileum_diag",
        "p54_radpci_diag", "p69_liverpar_diag", "p70_splenicpar_diag", "p71_inguinal_lymph_diag", "p72_periocardio_diag", "p73_axilary_diag", "p74_mediastinal_diag",
        "p75_supraclav_diag", "p76_pleuraleff_diag", "p77_pleuraldis_diag", "p78_lung_diag", "p79_brain_diag", "p80_bone_diag", "p81_skin_diag", "p82_abdinf_diag",
        "p83_softtissue_diag", "p84_other_extraabd_diag", "p89_pci_diag_lap", "p90_fagotti_diag_lap", "p95_wt1_diag", "p96_p53_diag", "p97_p16_diag", "p98_strog_diag",
        "p99_prog_diag", "p100_hnf1_diag", "p101_pax8_diag", "p102_napsi_diag", "p103_ki67_diag", "cea_diag", "p94_grade_preop"]
    followup = ["p432_lastcontact", "p434_first_relapse", "p435_date_first_relapse", "p436_relapse_dfs", "p437_dfs", "p438_progression_pfs", "p439_pfs", "p440_pps",
                "p442_ecog_followup", "p443_trial", "p482_estado_pps"]
    ids = ["p5_country", "p6_code", "p7_code_number", "p8_birth", "p10_first_treatment"]
    apriori = ["p39_ct_diag", "p40_petct_diag", "p88_diag_lap", "p105_decision"]
    def reason(c):
        if c in SEL_VARS: return "Predictor in the final model"
        if c in cand: return "Candidate predictor not retained (mean permutation importance <= 0 in the training-set cross-validation)"
        if c in apriori: return "Excluded a priori (CT, PET-CT, diagnostic laparoscopy and treatment decision: process of care / treatment-related)"
        if c in dropped_missing: return "Excluded: high proportion of missing values (PCI sub-scores, immunohistochemistry, grade, CEA)"
        if c in followup: return "Follow-up variable (not available at the time of prediction)"
        if c in ("p433_os", "p441_status_followup"): return "Outcome (overall survival time and vital status)"
        if c in ids: return "Identifier, date or country (not a predictor; geographic variables are not used)"
        if c == "p14_inclusion_revisado": return "Inclusion criteria check (used to select patients)"
        return "Other column of the database (not used; review)"
    inv = pd.DataFrame({"Variable": raw.columns, "Missing among eligible patients (%)": [round(100 * elig[c].isna().mean(), 1) for c in raw.columns]})
    inv["Role / reason"] = inv["Variable"].map(reason)
    print(f"\nColumns in the database: {raw.shape[1]} | eligible patients: {len(elig)}\n", inv["Role / reason"].value_counts().to_string())

    keys = [k for k in ("p6_code", "p7_code_number") if k in raw.columns]
    dup = pd.DataFrame({"Check": ["Rows in the database", "Fully duplicated rows", f"Duplicated identifiers ({' + '.join(keys)})", "Duplicated identifiers + age + birth date + start of treatment"],
                        "n": [len(raw), int(raw.duplicated().sum()), int(raw.duplicated(subset=keys).sum()),
                              int(raw.duplicated(subset=keys + [c for c in ("p9_age", "p8_birth", "p10_first_treatment") if c in raw.columns]).sum())]})
    print("\n", dup.to_string(index=False))

    d = before_decision.loc[IDX_ALL]; strat = pd.to_numeric(d["p105_decision"], errors="coerce").map({0: "Primary surgery", 1: "Neoadjuvant chemotherapy"})
    elig_tab = []
    for v in ("p18_ecog_diagnosis", "resectable_img"):
        if v in d.columns:
            ct = pd.crosstab(pd.to_numeric(d[v], errors="coerce").fillna(-1).astype(int).replace({-1: "missing"}), strat, margins=True)
            ct.index.name = v; elig_tab.append(ct.reset_index()); print(f"\n{v} by strategy\n", ct.to_string())
    sx_save("S_missing_inventory_duplicates.xlsx", {"Missing_per_predictor": miss, "All_variables": inv, "Duplicates": dup,
            **({f"Eligibility_{t.columns[0]}": t for t in elig_tab})})
sx_run("5. missing data, inventory, duplicates", block_missing)

print("Files in", S_OUT + ":", sorted(os.listdir(S_OUT)))
