# SUROVA_pool_imputations.py  -  pools the M imputed-dataset runs of SUROVA_RSF_DeepSurv.ipynb
#
# Run from the folder that contains imputation_1 ... imputation_M (results/):      python ../SUROVA_pool_imputations.py
# The notebook is looked for in that folder and in its parent folder.
# Output: folder `pooled/`
#   * Tables (every .xlsx / .csv present in all the imputation folders): estimate = mean over the M imputed datasets.
#     95% intervals: Rubin-type pooling. For each interval, SE_k = (high_k - low_k) / 3.92; W = mean(SE_k^2); B = variance of the M estimates;
#     T = W + (1 + 1/M) B; the pooled limits are the mean of the M limits moved outwards by 1.96 * (sqrt(T) - sqrt(W)),
#     i.e. the bootstrap interval is kept (asymmetry included) and widened by the between-imputation variability.
#     Columns that are not numbers (labels, text) are taken from imputed dataset 1; if they differ between datasets this is written in Pooling_log.txt.
#   * pooled/figures_from_pooled_predictions/: ROC figure (Figure 2) and calibration figure (Figure 3), drawn from the AVERAGE of the M sets of
#     test-set predictions (each imputed dataset has its own fitted models; the predicted survival of every test patient is averaged over them).
#     Figure 2: curves from the averaged predictions; the AUCs and 95% CIs printed on it are the ones pooled across the imputed datasets (as in the tables).
#     Figure 3: the numbers printed come from the averaged predictions (the pooled Rubin-based calibration metrics are in Calibration_12_36_60.xlsx of pooled/).
#   * Figure 4 (permutation importance) is redrawn from the pooled importance table.
# No patient-level identifiers are written. (predictions_test.npz in each folder contains test-set predictions only, no identifiers.)
import os, re, sys, json, glob, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
warnings.filterwarnings("ignore")

BASE = os.getcwd()
NB_FILE = next((p for p in (os.path.join(BASE, "SUROVA_RSF_DeepSurv.ipynb"), os.path.join(os.path.dirname(BASE), "SUROVA_RSF_DeepSurv.ipynb")) if os.path.exists(p)), None)
assert NB_FILE, "SUROVA_RSF_DeepSurv.ipynb not found in the results folder or in its parent folder"
DIRS = sorted(glob.glob(os.path.join(BASE, "imputation_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
M = len(DIRS)
OUT = os.path.join(BASE, "pooled"); FIG = os.path.join(OUT, "figures_from_pooled_predictions")
os.makedirs(FIG, exist_ok=True)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); LOG.append(s); print(s)
if M < 2:
    sys.exit("Fewer than 2 imputation_k folders found in " + BASE)
log(f"{M} imputed datasets: {[os.path.basename(d) for d in DIRS]}")
try:
    log("settings of imputed dataset 1:", open(os.path.join(DIRS[0], "Run_settings.txt")).read().strip())
except Exception:
    pass

SKIP = ("Key_results", "~$")        # the key-results table is pooled separately below

# ---------------------------------------------------------------- pooling helpers
def rubin(est, lo, hi):
    """est, lo, hi: arrays (M, ...) -> pooled estimate, pooled low, pooled high."""
    est, lo, hi = (np.asarray(a, float) for a in (est, lo, hi))
    m = est.shape[0]
    se2 = ((hi - lo) / 3.92) ** 2
    W = np.nanmean(se2, axis=0); B = np.nanvar(est, axis=0, ddof=1) if m > 1 else 0 * W
    T = W + (1 + 1.0 / m) * B
    extra = 1.96 * (np.sqrt(T) - np.sqrt(W))
    e_, l_, h_ = np.nanmean(est, axis=0), np.nanmean(lo, axis=0) - extra, np.nanmean(hi, axis=0) + extra
    return e_, np.minimum(l_, e_), np.maximum(h_, e_)          # the pooled estimate always lies inside its pooled interval

LOW = re.compile(r"(low|lower)", re.I); HIGH_FOR = {"low": "high", "lower": "upper", "Low": "High", "LOW": "HIGH", "Lower": "Upper"}
def high_name(c):
    for k, v in HIGH_FOR.items():
        if k in c:
            for cand in (c.replace(k, v), c.replace(k, "high"), c.replace(k, "upper")):
                yield cand

TRI = re.compile(r"^\s*([+-]?\d+\.?\d*)\s*\(\s*([+-]?\d+\.?\d*)\s*(?:to|;|,|–|—)\s*([+-]?\d+\.?\d*)\s*\)\s*$")       # 0.96 (0.88 to 1.05), +0.003 (-0.020 to +0.026)
TRI_H = re.compile(r"^\s*(\d+\.?\d*)\s*\(\s*(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\s*\)\s*$")                                  # 0.637 (0.602-0.673)
TO = re.compile(r"^\s*([+-]?\d+\.?\d*)\s+to\s+([+-]?\d+\.?\d*)\s*$")                                          # -0.015 to +0.028  (interval only; the estimate is in the column to its left)
RNG = re.compile(r"^\s*(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*$")                                                   # 0.570-0.620
def decimals(s):
    m = re.search(r"\.(\d+)", s); return len(m.group(1)) if m else 0

def pool_frames(frames, name):
    base = frames[0].copy(); done = set()
    cols = list(base.columns)
    # 1) numeric columns with their interval columns (estimate, low, high next to each other)
    for j, c in enumerate(cols):
        if c in done or not LOW.search(str(c)) or j == 0:
            continue
        hi = next((h for h in high_name(str(c)) if h in cols), None); est = cols[j - 1]
        if hi is None or not all(pd.api.types.is_numeric_dtype(f[k]) for f in frames for k in (est, c, hi)):
            continue
        E = np.stack([f[est].values for f in frames]); L = np.stack([f[c].values for f in frames]); H = np.stack([f[hi].values for f in frames])
        base[est], base[c], base[hi] = rubin(E, L, H); done.update([est, c, hi])
    # 2) the rest
    for c in cols:
        if c in done:
            continue
        vals = [f[c] for f in frames]
        if all(pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v) for v in vals):
            base[c] = np.nanmean(np.stack([v.values.astype(float) for v in vals]), axis=0)
            if c in ("n", "N", "Deaths", "Events", "events", "Patients"):         # counts (identical in all datasets) stay as they are
                base[c] = vals[0]
            continue
        sv = [np.array(['' if (isinstance(x, float) and np.isnan(x)) or x is None or str(x) == 'nan' else str(x) for x in v], dtype=object) for v in vals]     # empty cells stay empty
        blank = lambda x: x == ''
        j = cols.index(c); prev = cols[j - 1] if j > 0 else None
        if prev is not None and all(all(blank(x) or TO.match(x) for x in s) for s in sv) and any(TO.match(x) for x in sv[0]) and all(pd.api.types.is_numeric_dtype(f[prev]) for f in frames):
            out, est_out = [], []                                                      # estimate in the previous column, interval as "low to high" text
            for r in range(len(base)):
                if blank(sv[0][r]): out.append(""); est_out.append(frames[0][prev].iloc[r]); continue
                lo_hi = np.array([[float(g) for g in TO.match(s[r]).groups()] for s in sv]); E = np.array([float(f[prev].iloc[r]) for f in frames])
                e, l, h = rubin(E, lo_hi[:, 0], lo_hi[:, 1]); d = decimals(sv[0][r].split(" to ")[0])
                f_ = lambda x, sgn: f"{x:{sgn}.{d}f}"
                out.append(f"{f_(l, '+' if sv[0][r].lstrip().startswith('+') or l > 0 else '')} to {f_(h, '+' if '+' in sv[0][r].split(' to ')[1] or h > 0 else '')}"); est_out.append(round(float(e), d))
            base[prev] = est_out; base[c] = out
        elif all(all(blank(x) or TRI.match(x) for x in s) for s in sv) and any(TRI.match(x) for x in sv[0]):
            out = []
            for r in range(len(base)):
                if blank(sv[0][r]): out.append(""); continue
                A = np.array([[float(g) for g in TRI.match(s[r]).groups()] for s in sv])
                e, l, h = rubin(A[:, 0], A[:, 1], A[:, 2]); d = decimals(sv[0][r].split("(")[0])
                sg = "+" if sv[0][r].lstrip().startswith("+") else ""                  # differences keep the explicit sign
                f = (lambda x: f"{x:{sg}.{d}f}")
                out.append(f"{f(e)} ({f(l)} to {f(h)})")
            base[c] = out
        elif all(all(blank(x) or TRI_H.match(x) for x in s) for s in sv) and any(TRI_H.match(x) for x in sv[0]):
            out = []
            for r in range(len(base)):
                if blank(sv[0][r]): out.append(""); continue
                A = np.array([[float(g) for g in TRI_H.match(s[r]).groups()] for s in sv])
                e, l, h = rubin(A[:, 0], A[:, 1], A[:, 2]); d = decimals(sv[0][r].split("(")[0])
                out.append(f"{e:.{d}f} ({l:.{d}f}-{h:.{d}f})")
            base[c] = out
        elif all(all(blank(x) or RNG.match(x) for x in s) for s in sv) and any(RNG.match(x) for x in sv[0]):
            out = []
            for r in range(len(base)):
                if blank(sv[0][r]): out.append(""); continue
                A = np.array([[float(g) for g in RNG.match(s[r]).groups()] for s in sv]); d = decimals(sv[0][r])
                out.append(f"{A[:, 0].mean():.{d}f}-{A[:, 1].mean():.{d}f}")
            base[c] = out
        else:
            if c != "CI excludes 0" and any((s != sv[0]).any() for s in sv[1:]):
                log(f"   NOTE {name}: text column '{c}' differs between imputed datasets; the value of dataset 1 is kept")
    # logical columns that depend on the pooled interval are recomputed
    if {"CI 95% low", "CI 95% high", "CI excludes 0"} <= set(base.columns):
        base["CI excludes 0"] = (base["CI 95% low"] > 0) | (base["CI 95% high"] < 0)
    return base

def pool_file(fname):
    paths = [os.path.join(d, fname) for d in DIRS]
    if not all(os.path.exists(p) for p in paths):
        log(f"SKIPPED (not in all folders): {fname}"); return
    out = os.path.join(OUT, fname); os.makedirs(os.path.dirname(out), exist_ok=True)
    if fname.lower().endswith(".csv"):
        fr = [pd.read_csv(p) for p in paths]
        if len({f.shape for f in fr}) != 1: log(f"SKIPPED (different shapes): {fname}"); return
        pool_frames(fr, fname).to_csv(out, index=False); log(f"pooled: {fname}"); return
    sheets = pd.ExcelFile(paths[0]).sheet_names
    with pd.ExcelWriter(out) as w:
        for sh in sheets:
            try:
                fr = [pd.read_excel(p, sheet_name=sh) for p in paths]
            except Exception:
                log(f"   sheet '{sh}' missing in some files: {fname}"); continue
            if len({f.shape for f in fr}) != 1 or len({tuple(f.columns) for f in fr}) != 1:
                log(f"   sheet '{sh}' of {fname}: different shape/columns between datasets; kept from dataset 1"); fr[0].to_excel(w, sheet_name=sh[:31], index=False); continue
            pool_frames(fr, f"{fname}[{sh}]").to_excel(w, sheet_name=sh[:31], index=False)
    log(f"pooled: {fname} ({len(sheets)} sheet(s))")

names = sorted({os.path.relpath(p, d) for d in DIRS for p in glob.glob(os.path.join(d, "*")) + glob.glob(os.path.join(d, "Sensitivity_results", "*")) if p.lower().endswith((".xlsx", ".csv"))})
for nme in names:
    if any(k in os.path.basename(nme) for k in SKIP):
        log(f"not pooled (raw/auxiliary file): {nme}"); continue
    try:
        pool_file(nme)
    except Exception as err:
        log(f"FAILED {nme}: {type(err).__name__}: {err}")

# key results table: pooled with the same rule (kept apart because the file name is in SKIP)
try:
    pool_frames([pd.read_excel(os.path.join(d, "Key_results_test_set.xlsx")) for d in DIRS], "Key_results").round(4).to_excel(os.path.join(OUT, "Key_results_test_set_pooled.xlsx"), index=False)
    log("pooled: Key_results_test_set_pooled.xlsx")
except Exception as err:
    log("Key results not pooled:", err)

# per-imputation values of the key results (to see the between-imputation variability)
try:
    allk = pd.concat([pd.read_excel(os.path.join(d, "Key_results_test_set.xlsx")).assign(imputed_dataset=i + 1) for i, d in enumerate(DIRS)])
    allk.round(4).to_excel(os.path.join(OUT, "Key_results_by_imputed_dataset.xlsx"), index=False)
except Exception:
    pass

# ---------------------------------------------------------------- pooled predictions -> Figures 2 and 3
try:
    P = [np.load(os.path.join(d, "predictions_test.npz")) for d in DIRS]
    HORIZONS = P[0]["HORIZONS"]; t_te, e_te = P[0]["t_te"], P[0]["e_te"]
    for p in P[1:]:
        assert np.allclose(p["t_te"], t_te) and np.array_equal(p["e_te"], e_te), "Test patients differ between imputed datasets"
    S_rf = np.mean([p["S_rf"] for p in P], axis=0); S_ds = np.mean([p["S_ds"] for p in P], axis=0); S_cox = np.mean([p["S_cox"] for p in P], axis=0)
    log("pooled predictions: test patients =", len(t_te), "| survival averaged over", M, "sets of models")

    nb = json.load(open(NB_FILE, encoding="utf-8")); CELLS = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    def cell(marker):
        hit = [s for s in CELLS if marker in s]; assert len(hit) == 1, (marker, len(hit)); return hit[0]
    os.chdir(FIG)

    # --- shims that let the original figure cells run on the pooled predictions
    class _Fn:
        def __init__(s, v): s.v = v
        def __call__(s, t): return s.v[int(np.argmin(np.abs(HORIZONS - float(np.asarray(t).ravel()[0]))))] if np.ndim(t) == 0 else np.array([s(x) for x in np.asarray(t).ravel()])
    class _RSF:
        feature_names_in_ = None
        def predict_survival_function(s, X, return_array=False): return [_Fn(S_rf[i]) for i in range(len(S_rf))]
    class _DS:
        def predict_surv_df(s, X): return pd.DataFrame(S_ds.T, index=pd.Index(HORIZONS.astype(float)))
    y_test = np.array(list(zip(e_te.astype(bool), t_te)), dtype=[("status", bool), ("p433_os", float)])
    y_te_sk = np.array(list(zip(e_te.astype(bool), t_te)), dtype=[("event", bool), ("time", float)])
    env = {"rsf": _RSF(), "model": _DS(), "X_test": None, "X_test_tensor": None, "y_test": y_test, "y_te_sk": y_te_sk, "HORIZONS": HORIZONS,
           "S_rf": S_rf, "S_ds": S_ds, "S_cox": S_cox, "np": np, "pd": pd,
           "POOLED_ROC": os.path.join(OUT, "ROC_AUC_12_36_60_bootstrap_CI.xlsx")}
    # Figure 2: ROC curves
    try:
        roc_src = cell("# CALCULATE ROC CURVES")
        # The curves come from the AVERAGED predictions, but the AUCs and 95% CIs printed on the figure are the ones POOLED across the
        # imputed datasets (Rubin), so that figure, table and text show a single set of numbers.
        banner = "# ============================================================\n# PLOT\n"
        assert roc_src.count(banner) == 1, "ROC cell: marker not found"
        override = (
            "_pt = pd.read_excel(POOLED_ROC)\n"
            "for _t in time_horizons:\n"
            "    _r = _pt.loc[_pt['Horizon (months)'] == _t].iloc[0]\n"
            "    roc_results[_t]['auc_rf'] = float(_r['RSF AUC']); roc_results[_t]['ci_rf'] = (float(_r['RSF CI low']), float(_r['RSF CI high']))\n"
            "    roc_results[_t]['auc_ds'] = float(_r['DeepSurv AUC']); roc_results[_t]['ci_ds'] = (float(_r['DeepSurv CI low']), float(_r['DeepSurv CI high']))\n"
            "    print(f'{_t} months | pooled AUC printed on the figure: RSF {roc_results[_t][\"auc_rf\"]:.3f} | DeepSurv {roc_results[_t][\"auc_ds\"]:.3f}')\n\n")
        roc_src = roc_src.replace(banner, override + banner)
        exec(compile(roc_src, "roc_cell", "exec"), env); log("figure 2 (ROC): curves from averaged predictions, AUCs and CIs printed = pooled across imputed datasets")
    except Exception as err:
        log("Figure 2 NOT drawn:", type(err).__name__, err)
    # Figure 3: calibration
    try:
        env3 = dict(env); exec(compile(cell("# Calibration at 12, 36 and 60 months in the test set: O/E ratio"), "cal_cell", "exec"), env3); log("figure 3 (calibration) drawn from pooled predictions")
    except Exception as err:
        log("Figure 3 NOT drawn:", type(err).__name__, err)
    os.chdir(BASE)
except Exception as err:
    os.chdir(BASE); log("Pooled-prediction figures NOT produced:", type(err).__name__, err)

# ---------------------------------------------------------------- Figure 4 from the pooled importance table
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pf = os.path.join(OUT, "Permutation_importance_test_set.xlsx")
    res_rsf = pd.read_excel(pf, sheet_name="RSF"); res_ds = pd.read_excel(pf, sheet_name="DeepSurv")
    c78 = [s for s in (("".join(c["source"])) for c in json.load(open(NB_FILE, encoding="utf-8"))["cells"] if c["cell_type"] == "code") if "# Permutation importance in the TEST set" in s][0]
    a = c78.index("# ---- Figure 4 (article format)"); b = c78.index('with pd.ExcelWriter("Permutation_importance_test_set.xlsx")')
    os.chdir(FIG)
    exec(compile(c78[a:b], "fig4_cell", "exec"), {"np": np, "pd": pd, "plt": plt, "res_rsf": res_rsf, "res_ds": res_ds, "GROUPS": {g: 1 for g in res_rsf.loc[res_rsf["Type"] == "Group", "Predictor"]}})
    os.chdir(BASE); log("figure 4 (permutation importance) drawn from the pooled table")
except Exception as err:
    os.chdir(BASE); log("Figure 4 NOT drawn:", type(err).__name__, err)

open(os.path.join(OUT, "Pooling_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
print("\nDone. Results in", OUT)
