"""Leakage-aware benchmarking and conformal uncertainty for concrete compressive strength.

Reproduces every table and figure in results/:  python src/pipeline.py [uci] [guangxi]
Data: see data/README.md (download with scripts/download_data.py).
"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
DATASETS = {
    # UCI Concrete Compressive Strength (Yeh 1998), DOI 10.24432/C5PK67
    "uci": dict(file="data/raw/uci/Concrete_Data.xls", sheet=0,
                raw=["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age"],
                scm=["slag", "flyash"], age_bins=[((0, 14), "<=14 d"), ((15, 56), "15-56 d"), ((57, 400), ">56 d")]),
    # Guangxi Road & Bridge production ledger (Lu & Qiu 2024), Mendeley Data DOI 10.17632/zrsbhndz9f.1
    "guangxi": dict(file="data/raw/guangxi/guangxi.xlsx", sheet=0,
                    raw=["cement", "fine", "coarse", "water", "sp", "flyash", "accel", "sf", "age"],
                    scm=["flyash", "sf"], age_bins=[((7, 7), "7 d"), ((28, 28), "28 d")]),
}
DS = None; RAW = None; OUT = None; NRAW = None

def set_dataset(name):
    global DS, RAW, OUT, NRAW
    DS = DATASETS[name]; RAW = DS["raw"]; NRAW = len(RAW)
    OUT = ROOT / "results" / name; OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ data
def group_ids(df, tol=0.0):
    """Mixture groups. tol=0: exact match of all proportions. tol>0: single-linkage union of mixtures whose
    every proportion differs by <= tol x (that component's range) -> near-duplicate families."""
    mix_cols = RAW[:-1]
    exact = df[mix_cols].round(2).astype(str).agg("|".join, axis=1).factorize()[0]
    if tol == 0: return exact
    U = df[mix_cols].groupby(exact).first().values
    rng = np.ptp(U, axis=0); rng[rng == 0] = 1
    close = (np.abs(U[:, None, :] - U[None, :, :]) <= tol * rng).all(-1)
    parent = np.arange(len(U))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(close, 1))): parent[find(i)] = find(j)
    fam = np.array([find(i) for i in range(len(U))])
    return pd.factorize(fam[exact])[0]

def load():
    df = pd.read_excel(ROOT / DS["file"], sheet_name=DS["sheet"])
    df.columns = RAW + ["fc"]
    df = df[df.fc > 0].reset_index(drop=True)
    df["mix_id"] = group_ids(df, 0.0)
    return df

def features(df, engineered=True):
    X = df[RAW].copy()
    if engineered:
        b = df.cement + df[DS["scm"]].sum(axis=1)
        X["w_b"] = df.water / b
        X["w_c"] = df.water / df.cement
        X["scm_frac"] = df[DS["scm"]].sum(axis=1) / b
        X["sp_b"] = df.sp / b
        X["log_age"] = np.log(df.age)
    return X.values.astype(float)

# ------------------------------------------------------------------ models
class AbramsBaseline:
    """Physics-motivated baseline: ln fc = a + b*(w/b) + c*ln(age) + d*ln(age)^2 + e*SCM fraction (OLS)."""
    def fit(self, X, y):
        self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=[1e-6])).fit(self._z(X), np.log(y)); return self
    def _z(self, X):
        wb, la, scm = X[:, NRAW], X[:, NRAW + 4], X[:, NRAW + 2]
        return np.c_[wb, la, la ** 2, scm]
    def predict(self, X): return np.exp(self.m.predict(self._z(X)))

def models():
    return {
        "Abrams-OLS": lambda: AbramsBaseline(),
        "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "MLP": lambda: make_pipeline(StandardScaler(), MLPRegressor((64, 64), alpha=1e-3, max_iter=3000,
                                                                     early_stopping=True, random_state=SEED)),
        "RF": lambda: RandomForestRegressor(500, min_samples_leaf=1, n_jobs=-1, random_state=SEED),
        "HGB": lambda: HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=15,
                                                     l2_regularization=1.0, random_state=SEED),
        "XGB": lambda: XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=5, subsample=0.8,
                                    colsample_bytree=0.8, n_jobs=-1, random_state=SEED),
    }

def metrics(y, p):
    return dict(RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p), R2=r2_score(y, p))

# ------------------------------------------------------------------ Exp 1: random vs grouped CV
def exp_cv(df, X, y, g, reps=5, k=10):
    rows = []
    for r in range(reps):
        rng = np.random.RandomState(SEED + r)
        perm = rng.permutation(np.unique(g)); gmap = {u: i for i, u in enumerate(perm)}
        g_shuf = np.array([gmap[v] for v in g])
        splitters = {"random": KFold(k, shuffle=True, random_state=SEED + r).split(X),
                     "grouped": GroupKFold(k).split(X, y, g_shuf)}
        for scheme, splits in splitters.items():
            for f, (tr, te) in enumerate(splits):
                for name, mk in models().items():
                    p = mk().fit(X[tr], y[tr]).predict(X[te])
                    rows.append(dict(rep=r, fold=f, scheme=scheme, model=name, **metrics(y[te], p)))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ Exp 2: conformal intervals
def conformal_q(scores, alpha):
    n = len(scores); lev = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(scores, lev, method="higher")

def run_conformal(X, y, g, alpha=0.10, reps=30, base="XGB", cals=("grouped", "random")):
    rows, cond = [], []
    for r in range(reps):
        gss = GroupShuffleSplit(1, test_size=0.2, random_state=SEED + r)
        trc, te = next(gss.split(X, y, g))
        for cal_scheme in cals:
            if cal_scheme == "grouped":
                s = GroupShuffleSplit(1, test_size=0.25, random_state=SEED + 100 + r)
                a, b = next(s.split(X[trc], y[trc], g[trc]))
            else:
                idx = np.random.RandomState(SEED + 100 + r).permutation(len(trc)); c = len(trc) // 4
                b, a = idx[:c], idx[c:]
            tr, ca = trc[a], trc[b]
            m = models()[base]().fit(X[tr], y[tr]); pc, pt = m.predict(X[ca]), m.predict(X[te])
            out = {}
            # (i) absolute-residual split conformal
            q = conformal_q(np.abs(y[ca] - pc), alpha); out["Split-ABS"] = (pt - q, pt + q)
            # (ii) normalised conformal: difficulty model sigma(x) fit on |residual| of OOF training preds
            oof = np.zeros(len(tr))
            for itr, ite in GroupKFold(5).split(X[tr], y[tr], g[tr]):
                oof[ite] = models()[base]().fit(X[tr][itr], y[tr][itr]).predict(X[tr][ite])
            sig = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED).fit(
                X[tr], np.log(np.abs(y[tr] - oof) + 1.0))
            sc, st = np.exp(sig.predict(X[ca])), np.exp(sig.predict(X[te]))
            q = conformal_q(np.abs(y[ca] - pc) / sc, alpha); out["Split-NORM"] = (pt - q * st, pt + q * st)
            # (iii) conformalised quantile regression (CQR)
            lo = HistGradientBoostingRegressor(loss="quantile", quantile=alpha / 2, max_iter=600, learning_rate=0.05,
                                               max_leaf_nodes=15, random_state=SEED).fit(X[tr], y[tr])
            hi = HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha / 2, max_iter=600, learning_rate=0.05,
                                               max_leaf_nodes=15, random_state=SEED).fit(X[tr], y[tr])
            lc, hc, lt, ht = lo.predict(X[ca]), hi.predict(X[ca]), lo.predict(X[te]), hi.predict(X[te])
            q = conformal_q(np.maximum(lc - y[ca], y[ca] - hc), alpha); out["CQR"] = (lt - q, ht + q)
            # (iv) naive (uncalibrated) quantile regression
            out["QR-uncal"] = (lt, ht)
            for meth, (L, U) in out.items():
                cov = (y[te] >= L) & (y[te] <= U)
                rows.append(dict(rep=r, cal=cal_scheme, method=meth, coverage=cov.mean(),
                                 width=np.mean(U - L), lower_viol=np.mean(y[te] < L)))
                if cal_scheme == "grouped":
                    for ab, lab in DS["age_bins"]:
                        mk_ = (X[te][:, NRAW - 1] >= ab[0]) & (X[te][:, NRAW - 1] <= ab[1])
                        cond.append(dict(rep=r, method=meth, age_bin=lab, coverage=cov[mk_].mean(),
                                         width=np.mean((U - L)[mk_]), n=mk_.sum()))
    return pd.DataFrame(rows), pd.DataFrame(cond)

# ------------------------------------------------------------------ stats helpers
def ci95(x):
    x = np.asarray(x); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h

def paired_cal_test(conf):
    out = []
    for m in ["Split-ABS", "Split-NORM", "CQR", "QR-uncal"]:
        a = conf[(conf.method == m) & (conf.cal == "grouped")].sort_values("rep").coverage.values
        b = conf[(conf.method == m) & (conf.cal == "random")].sort_values("rep").coverage.values
        out.append(dict(method=m, mean_cov_loss=float((a - b).mean()), wilcoxon_p=float(stats.wilcoxon(a, b).pvalue),
                        reps_grouped_gt_random=int((a > b).sum()), reps_random_below_target=int((b < 0.9).sum()),
                        n=len(a)))
    return pd.DataFrame(out)

def neardup_sensitivity(df, X, y, tols=(0.0, 0.02, 0.05), reps=10):
    """Item: robustness of conclusions to near-duplicate mixture families."""
    rows, crow = [], []
    for tol in tols:
        g = group_ids(df, tol); ng = len(np.unique(g))
        for r in range(3):
            perm = np.random.RandomState(SEED + r).permutation(np.unique(g)); gm = {u: i for i, u in enumerate(perm)}
            gs = np.array([gm[v] for v in g])
            for tr, te in GroupKFold(10).split(X, y, gs):
                p = models()["XGB"]().fit(X[tr], y[tr]).predict(X[te])
                rows.append(dict(tol=tol, n_groups=ng, rep=r, **metrics(y[te], p)))
        c, _ = run_conformal(X, y, g, reps=reps)
        c["tol"] = tol; c["n_groups"] = ng; crow.append(c)
    cvd = pd.DataFrame(rows).groupby(["tol", "n_groups"])[["RMSE", "R2"]].agg(["mean", "std"]).round(3)
    cf = pd.concat(crow).groupby(["tol", "n_groups", "cal", "method"]).agg(
        cov=("coverage", "mean"), cov_sd=("coverage", "std"), width=("width", "mean")).reset_index()
    return cvd, cf

def main(name):
    set_dataset(name)
    t0 = time.time(); df = load(); y = df.fc.values; g = df.mix_id.values
    X = features(df, True); Xraw = features(df, False)
    desc = dict(n=len(df), n_mix=int(df.mix_id.nunique()),
                n_mix_multi_age=int((df.groupby("mix_id").size() > 1).sum()),
                frac_rows_in_multi_age=float(df.groupby("mix_id").mix_id.transform("size").gt(1).mean()),
                n_exact_dup_rows=int(df.duplicated(RAW + ["fc"]).sum()),
                fc_mean=float(y.mean()), fc_sd=float(y.std(ddof=1)), fc_min=float(y.min()), fc_max=float(y.max()))
    print(desc)

    cv = exp_cv(df, X, y, g); cv.to_csv(OUT / "cv_folds.csv", index=False)
    per_rep = cv.groupby(["scheme", "model", "rep"])[["RMSE", "MAE", "R2"]].mean().reset_index()
    tab = []
    for (s, m), d in per_rep.groupby(["scheme", "model"]):
        r = {"scheme": s, "model": m}
        for k in ["RMSE", "MAE", "R2"]:
            mu, h = ci95(d[k]); r[k] = mu; r[k + "_ci"] = h
        tab.append(r)
    tab = pd.DataFrame(tab); tab.to_csv(OUT / "table_cv.csv", index=False); print(tab.round(3))
    # optimism gap (grouped - random) RMSE per model, paired on rep; Wilcoxon on fold-level pairs not valid (different folds)
    gap = per_rep.pivot_table(index=["model", "rep"], columns="scheme", values="RMSE").reset_index()
    gap["gap"] = gap.grouped - gap.random
    gapt = gap.groupby("model").gap.agg(["mean", "std", "min", "max"]).reset_index()
    gapt["rel_%"] = 100 * gapt["mean"] / gap.groupby("model").random.mean().values
    gapt.to_csv(OUT / "table_gap.csv", index=False); print(gapt.round(3))
    # rank stability: model ranking under each scheme
    rank = tab.pivot(index="model", columns="scheme", values="RMSE").rank()
    rank.to_csv(OUT / "table_rank.csv")
    # paired test best vs second (grouped), on matched folds
    gfold = cv[cv.scheme == "grouped"].pivot_table(index=["rep", "fold"], columns="model", values="RMSE")
    order = gfold.mean().sort_values().index.tolist()
    w = stats.wilcoxon(gfold[order[0]], gfold[order[1]])
    pair = dict(best=order[0], second=order[1], mean_diff=float((gfold[order[0]] - gfold[order[1]]).mean()),
                wilcoxon_p=float(w.pvalue), n_pairs=len(gfold))
    print(pair)

    # ablation: engineered features (grouped CV, 3 reps, tree + linear models)
    abl = []
    for nm, XX in [("raw", Xraw), ("raw+eng", X)]:
        for r in range(3):
            perm = np.random.RandomState(SEED + r).permutation(np.unique(g)); gm = {u: i for i, u in enumerate(perm)}
            gs = np.array([gm[v] for v in g])
            for tr, te in GroupKFold(10).split(XX, y, gs):
                for m in ["Ridge", "RF", "XGB"]:
                    p = models()[m]().fit(XX[tr], y[tr]).predict(XX[te])
                    abl.append(dict(feat=nm, model=m, rep=r, **metrics(y[te], p)))
    abl = pd.DataFrame(abl).groupby(["feat", "model"])[["RMSE", "R2"]].agg(["mean", "std"]).round(3)
    abl.to_csv(OUT / "table_ablation_features.csv"); print(abl)

    # conformal
    conf, cond = run_conformal(X, y, g); conf.to_csv(OUT / "conformal_reps.csv", index=False)
    ct = conf.groupby(["cal", "method"]).agg(cov=("coverage", "mean"), cov_sd=("coverage", "std"),
                                             cov_min=("coverage", "min"), width=("width", "mean"),
                                             width_sd=("width", "std"), lower_viol=("lower_viol", "mean")).reset_index()
    ct.to_csv(OUT / "table_conformal.csv", index=False); print(ct.round(3))
    pt_ = paired_cal_test(conf); pt_.to_csv(OUT / "table_paired_calibration.csv", index=False); print(pt_.round(4))
    cc = cond.groupby(["method", "age_bin"]).agg(cov=("coverage", "mean"), cov_sd=("coverage", "std"),
                                                 width=("width", "mean"), n=("n", "mean")).reset_index()
    cc.to_csv(OUT / "table_conformal_age.csv", index=False); print(cc.round(3))

    # sensitivity to alpha (grouped cal, Split-NORM & CQR)
    sens = []
    for a in [0.05, 0.10, 0.20]:
        c, _ = run_conformal(X, y, g, alpha=a, reps=10, cals=("grouped",))
        c = c[c.cal == "grouped"]
        for meth, d in c.groupby("method"):
            sens.append(dict(alpha=a, target=1 - a, method=meth, cov=d.coverage.mean(), cov_sd=d.coverage.std(),
                             width=d.width.mean()))
    sens = pd.DataFrame(sens); sens.to_csv(OUT / "table_alpha_sensitivity.csv", index=False); print(sens.round(3))

    # near-duplicate grouping sensitivity
    nd_cv, nd_cf = neardup_sensitivity(df, X, y)
    nd_cv.to_csv(OUT / "table_neardup_cv.csv"); nd_cf.to_csv(OUT / "table_neardup_conformal.csv", index=False)
    print(nd_cv); print(nd_cf.round(3))

    # ---------------- figures
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    mods = tab[tab.scheme == "random"].sort_values("RMSE").model.tolist(); xx = np.arange(len(mods))
    for i, (s, c) in enumerate([("random", "#9aa5b1"), ("grouped", "#1f5f8b")]):
        d = tab[tab.scheme == s].set_index("model").loc[mods]
        ax.bar(xx + (i - 0.5) * 0.38, d.RMSE, 0.38, yerr=d.RMSE_ci, color=c, label=f"{s} 10-fold CV", capsize=3)
    ax.set_xticks(xx, mods); ax.set_ylabel("RMSE (MPa)"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig1_cv_rmse.png", dpi=300)

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for j, cal in enumerate(["grouped", "random"]):
        d = conf[conf.cal == cal]
        ms = ["QR-uncal", "Split-ABS", "Split-NORM", "CQR"]
        ax[j].boxplot([d[d.method == m].coverage for m in ms], tick_labels=ms)
        ax[j].axhline(0.9, ls="--", c="k", lw=1); ax[j].set_title(f"calibration split: {cal}")
        ax[j].set_ylim(0.4, 1.0); ax[j].tick_params(axis="x", rotation=20)
    ax[0].set_ylabel("empirical coverage on unseen mixes")
    fig.tight_layout(); fig.savefig(OUT / "fig2_coverage.png", dpi=300)

    json.dump(dict(desc=desc, pair=pair, runtime_s=time.time() - t0), open(OUT / "summary.json", "w"), indent=2)
    print("done in %.0f s" % (time.time() - t0))

if __name__ == "__main__":
    import sys
    for nm in (sys.argv[1:] or ["uci", "guangxi"]):
        main(nm)
