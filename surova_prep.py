# surova_prep.py  -  preprocessing of the SUROVA predictors
#
#   * Race (p15_race) and histology (p93_histology_preop) are nominal: they enter every model as indicator variables (one column per category).
#     For histology "not available" (code 0) is its own category.
#   * Pretreatment histology is used only when a pretreatment biopsy is recorded as "yes"; otherwise it is "not available".
#
# Multiple imputation of every predictor with missing values - chained equations, written with numpy / scikit-learn only
#   * One imputed dataset = one seed. The imputation models are fitted in the TRAINING set only and then applied, unchanged, to training patients,
#     test patients and to any other set of patients. The outcome (time, event) is NOT in the imputation models, so a new
#     patient would be imputed in exactly the same way.
#   * Start: every missing value is filled with a random draw from the observed values of that variable (training set). Then 10 cycles; in each cycle
#     every variable is imputed in turn (increasing fraction of missing values) from all the other variables:
#       - binary variables (all values 0/1): logistic regression, imputed value = Bernoulli draw from the predicted probability;
#       - race (nominal, 5 categories): multinomial logistic regression, imputed value = draw from the predicted category probabilities;
#       - all other variables (continuous or ordinal: age, BMI, albumin, CA-125 [modelled on the log scale], radiological PCI, time to diagnosis,
#         ECOG, ascites, surgical complexity, surgeon volume): predictive mean matching (Ridge regression; the imputed value is the observed value of one
#         of the 5 patients with the closest predicted value, chosen at random), so imputed values are always values that exist in the data;
#       - histology is not imputed: "not available" is its own category; its indicator columns are predictors of the other models.
#         (exception: the histology columns are NOT predictors of the biopsy variable, because the histology rule derives them from the biopsy).
#     Predictors of every model: all other variables (race and histology as indicator columns), standardized; Ridge / L2-penalized (C = 1) models.
#     Parameter uncertainty is propagated: every model is fitted on a bootstrap resample of the patients with an observed value ("proper" imputation).
#   * Applying the models to a set of patients (training, test, new): missing values are first filled by random draws, then 5 cycles with the stored
#     models; observed values are never changed.
#
# Usage:
#     prep = Prep(seed=k, levels=LEVELS).fit(raw_train)   # raw_train: numeric DataFrame (NaN = missing), predictors only
#     X_train = prep.transform(raw_train); X_test = prep.transform(raw_test)
#
# NOTE: the fitted object keeps the observed values of the training set (donor pools) in memory; it must not be saved in a public repository.
# No patient-level data are stored in this file.
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

RACE, HC, BIO, CA125 = "p15_race", "p93_histology_preop", "p92_preop_biopsy", "ca125_diag"
HC_MISSING_CODE = 0          # histology "not available"


def apply_hist_rule(raw):
    """Histology counts as recorded only when the pretreatment biopsy is 'yes' (1); biopsy 'no' or unknown -> histology not available."""
    raw = raw.copy()
    if HC in raw.columns and BIO in raw.columns:
        raw.loc[~(raw[BIO] == 1), HC] = np.nan
    return raw


def observed_levels(raw, cols=(RACE, HC)):
    """Categories present in a (raw) data frame. Histology: missing = 0 ("not available") is always a level when it occurs."""
    raw = apply_hist_rule(raw.apply(pd.to_numeric, errors="coerce"))
    out = {}
    for c in cols:
        if c not in raw.columns:
            continue
        s = raw[c]
        if c == HC:
            s = s.fillna(HC_MISSING_CODE)
        out[c] = sorted(float(v) for v in np.unique(np.round(s.dropna().values)))
    return out


def _pmm(pred_q, donor_pred, donor_val, rng, k=5):
    """Predictive mean matching: for each query prediction take one of the k donors with the closest predicted value (donor_pred is sorted)."""
    n = len(donor_pred)
    k = max(1, min(k, n // 2)) if n >= 2 else 1
    w = min(2 * k, n)
    pos = np.searchsorted(donor_pred, pred_q)
    start = np.clip(pos - k, 0, n - w)
    idx = start[:, None] + np.arange(w)[None, :]
    dist = np.abs(donor_pred[idx] - pred_q[:, None])
    near = np.argpartition(dist, k - 1, axis=1)[:, :k] if w > k else np.tile(np.arange(w), (len(pred_q), 1))
    pick = near[np.arange(len(pred_q)), rng.randint(0, near.shape[1], size=len(pred_q))]
    return donor_val[idx[np.arange(len(pred_q)), pick]]


class Prep:
    def __init__(self, seed=1, levels=None, n_cycles=10, n_cycles_apply=5, donors=5, race_C=1.0):
        self.seed, self.levels_arg = seed, levels
        self.n_cycles, self.n_cycles_apply, self.donors, self.race_C = n_cycles, n_cycles_apply, donors, race_C

    # ------------------------------------------------------------------ fit (training data only)
    def fit(self, raw):
        raw = raw.apply(pd.to_numeric, errors="coerce")
        assert HC in raw.columns and BIO in raw.columns, "the histology rule needs the histology and the biopsy variables"
        raw = apply_hist_rule(raw)
        self.cols = list(raw.columns)
        self.cat_cols = [c for c in (RACE, HC) if c in self.cols]
        self.rng = np.random.RandomState(self.seed)
        self.levels = {c: list(v) for c, v in (self.levels_arg or observed_levels(raw, self.cat_cols)).items() if c in self.cat_cols}
        for c in self.cat_cols:
            self.levels.setdefault(c, observed_levels(raw, [c])[c])
        self.n_missing_fit = {c: int(raw[c].isnull().sum()) for c in self.cols}
        self.n_fit = len(raw)

        # reference categories (dropped only in the Cox model and in the design of the imputation models)
        self.ref_cols = []
        if RACE in self.cat_cols:
            cnt = pd.Series(np.round(raw[RACE].dropna().values)).value_counts()
            self.race_ref = float(cnt.idxmax()); self.ref_cols.append(self._dname(RACE, self.race_ref))
            self.race_counts_train = cnt.sort_index()
        if HC in self.cat_cols:
            self.hist_ref = 1.0 if 1.0 in self.levels[HC] else self.levels[HC][0]     # serous = reference
            self.ref_cols.append(self._dname(HC, self.hist_ref))
        self.var_cols = {c: ([self._dname(c, lv) for lv in self.levels[c]] if c in self.cat_cols else [c]) for c in self.cols}
        self.out_cols = [k for c in self.cols for k in self.var_cols[c]]

        self._fit_mi(raw)
        return self

    # ------------------------------------------------------------------ transform (training, test or new patients)
    def transform(self, raw):
        raw = apply_hist_rule(raw[self.cols].apply(pd.to_numeric, errors="coerce"))
        return self._transform_mi(raw)

    # ================================================================== multiple imputation of all predictors
    @staticmethod
    def _tx(c, x):
        return np.log(np.clip(x, 1.0, None)) if c == CA125 else x

    @staticmethod
    def _itx(c, x):
        return np.exp(x) if c == CA125 else x

    def _fit_mi(self, raw):
        self.vars = [c for c in self.cols if c != HC]
        self.vtype = {}
        for c in self.vars:
            obs = raw[c].dropna().values
            self.vtype[c] = "cat" if c == RACE else ("bin" if len(obs) and set(np.unique(obs)) <= {0.0, 1.0} else "num")
        self.order = sorted(self.vars, key=lambda c: self.n_missing_fit[c])
        self.obs_values = {c: self._tx(c, raw[c].dropna().values.astype(float)) for c in self.vars}
        obs = {c: raw[c].notna().values for c in self.vars}
        C = {c: self._tx(c, raw[c].values.astype(float)).copy() for c in self.vars}
        C[HC] = np.round(raw[HC].fillna(HC_MISSING_CODE).values) if HC in self.cols else None
        for c in self.vars:                                                      # start: random draws from the observed values
            m = ~obs[c]
            if m.any():
                C[c][m] = self.rng.choice(self.obs_values[c], size=int(m.sum()))
        self.models = {}
        for _ in range(self.n_cycles):
            for v in self.order:
                self.models[v] = self._fit_one(C, v, obs[v])
                mis = ~obs[v]
                if mis.any():
                    C[v][mis] = self._draw(self.models[v], C, v, mis)

    def _design(self, C, v):
        cols = [C[c] for c in self.vars if c != v and c != RACE]
        if RACE in self.vars and v != RACE:
            r = np.round(C[RACE])
            cols += [(r == lv).astype(float) for lv in self.levels[RACE] if lv != self.race_ref]
        if HC in self.cols and v != BIO:     # histology "not available" is derived from the biopsy: it is not used to impute the biopsy
            h = C[HC]
            cols += [(h == lv).astype(float) for lv in self.levels[HC] if lv != self.hist_ref]
        return np.column_stack(cols)

    def _fit_one(self, C, v, obs):
        t = self.vtype[v]
        X = self._design(C, v)
        sc = StandardScaler().fit(X)
        Xs = sc.transform(X)
        idx = np.flatnonzero(obs)
        boot = self.rng.choice(idx, size=len(idx), replace=True)             # parameter uncertainty of the imputation model
        y = C[v]
        if t == "num":
            mdl = Ridge(alpha=1.0).fit(Xs[boot], y[boot])
            p = mdl.predict(Xs[idx]); o = np.argsort(p)
            return dict(t=t, sc=sc, mdl=mdl, dp=p[o], dv=y[idx][o])
        yy = np.round(y[boot]) if t == "cat" else y[boot]
        if len(np.unique(yy)) < 2:
            return dict(t=t, sc=sc, mdl=None, const=float(yy[0]))
        return dict(t=t, sc=sc, mdl=LogisticRegression(C=self.race_C, max_iter=2000).fit(Xs[boot], yy))

    def _draw(self, m, C, v, rows):
        n = int(rows.sum())
        if m["mdl"] is None and m["t"] != "num":
            return np.full(n, m["const"])
        Xs = m["sc"].transform(self._design(C, v)[rows])
        if m["t"] == "num":
            return _pmm(m["mdl"].predict(Xs), m["dp"], m["dv"], self.rng, self.donors)
        P = m["mdl"].predict_proba(Xs)
        u = self.rng.uniform(size=(n, 1))
        return m["mdl"].classes_[(P.cumsum(axis=1) < u).sum(axis=1).clip(0, P.shape[1] - 1)].astype(float)

    def _transform_mi(self, raw):
        n = len(raw)
        obs = {c: raw[c].notna().values for c in self.vars}
        C = {c: self._tx(c, raw[c].values.astype(float)).copy() for c in self.vars}
        C[HC] = np.round(raw[HC].fillna(HC_MISSING_CODE).values) if HC in self.cols else None
        any_missing = False
        for c in self.vars:
            m = ~obs[c]
            if m.any():
                any_missing = True
                C[c][m] = self.rng.choice(self.obs_values[c], size=int(m.sum()))
        if any_missing:
            for _ in range(self.n_cycles_apply):
                for v in self.order:
                    mis = ~obs[v]
                    if mis.any():
                        C[v][mis] = self._draw(self.models[v], C, v, mis)
        out = {}
        for c in self.cols:
            if c == HC:
                for lv in self.levels[HC]:
                    out[self._dname(HC, lv)] = (C[HC] == lv).astype(float)
            else:
                val = np.where(obs[c], raw[c].values.astype(float), self._itx(c, C[c]))
                if c == RACE:
                    val = np.round(val)
                    self.last_unseen_race = int((~np.isin(val, self.levels[RACE])).sum())
                    for lv in self.levels[RACE]:
                        out[self._dname(RACE, lv)] = (val == lv).astype(float)
                else:
                    out[c] = val
        return pd.DataFrame(out, index=raw.index)[self.out_cols].astype(float)

    # ------------------------------------------------------------------ helpers / summary for the log
    @staticmethod
    def _dname(c, lv):
        return f"{c}={lv:g}"

    def describe(self):
        miss = {c: f"{100 * v / self.n_fit:.1f}%" for c, v in self.n_missing_fit.items() if v > 0}
        lines = [f"Preprocessing (imputed dataset seed {self.seed}):",
                 f"  missing values in the fitting set (after the histology rule): {miss}",
                 f"  race levels: {self.levels.get(RACE)} | reference (Cox) = {self.ref_cols}",
                 f"  histology levels: {self.levels.get(HC)} (0 = not available)",
                 f"  types: { {c: t for c, t in self.vtype.items()} }",
                 f"  chained equations: {self.n_cycles} cycles when fitted, {self.n_cycles_apply} when applied; PMM donors = {self.donors}"]
        return "\n".join(lines)
