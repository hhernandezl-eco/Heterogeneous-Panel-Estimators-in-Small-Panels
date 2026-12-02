"""Step 14 - Residual cross-sectional dependence of every fitted model, as a check on country-clustered inference.

Country-clustered standard errors allow arbitrary serial correlation within a country but assume independence across
countries.  For each model of the static, long-run and local-projection tables we compute the residuals and report
Pesaran's CD statistic and the mean (absolute) pairwise correlation of the residuals across countries.  Where the residuals
are strongly dependent, clustered standard errors (and the wild-cluster bootstrap) understate uncertainty; we then also
report Driscoll-Kraay standard errors, which are robust to cross-sectional dependence but rely on large T.

Output: tab_resid_cd.tex, macros.
"""
import numpy as np, pandas as pd
import statsmodels.api as sm
from config import *
import lib.econ as E
from lib.util import tabular, set_macros

df = pd.read_csv(PROC / "panel_main.csv").sort_values(["iso3", "year"])
ids, Y, X = E.to_arrays(df, Y_VAR, X_BASE)
N, T, K = X.shape
J = J_INET
Yd, Xd = E.csd_demean(Y), E.csd_demean(X)
rows, rec, rec_abs = [], {}, {}


def abs_indep(T_):
    """Mean absolute sample correlation of two independent series of length T_ (normal approximation)."""
    return float(np.sqrt(2 / (np.pi * T_)))



def add(label, Emat, table):
    Emat = Emat[:, np.all(np.isfinite(Emat), axis=0)]
    r = E.cd_test(Emat)
    C = np.corrcoef(E.within(Emat))
    iu = np.triu_indices(Emat.shape[0], 1)
    rows.append([table, label, f"{Emat.shape[1]}", f"{r['CD']:.1f}", f"{r['p']:.3f}" if r["p"] >= 0.001 else "$<$0.001", f"{C[iu].mean():.2f}", f"{np.abs(C[iu]).mean():.2f}"])
    rec[label] = r["CD"]
    rec_abs[label] = float(np.abs(C[iu]).mean())


# ---- static models (Table static) ----
Yw, Xw = E.within(Y), E.within(X)
b_fe = np.linalg.lstsq(Xw.reshape(-1, K), Yw.reshape(-1), rcond=None)[0]
add("Fixed effects (country)", Yw - Xw @ b_fe, "Static")
Ytw = Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean()
Xtw = X - X.mean(0, keepdims=True) - X.mean(1, keepdims=True) + X.mean(axis=(0, 1), keepdims=True)
b_tw = np.linalg.lstsq(Xtw.reshape(-1, K), Ytw.reshape(-1), rcond=None)[0]
add("Two-way fixed effects", Ytw - Xtw @ b_tw, "Static")

# ---- long-run estimators (Table longrun) ----
def unit_resid(Ym, Xm, B, const=True):
    out = np.empty_like(Ym)
    for i in range(N):
        e = Ym[i] - Xm[i] @ B[i]
        out[i] = e - e.mean() if const else e
    return out

fm = E.fmols_gm(Y, X)
add("FMOLS-GM", unit_resid(Yd, Xd, fm["units"]), "Long-run")
yD, ZD, gD = E.dols_pooled(Y, X, 1, 1, return_design=True)
bD = np.linalg.lstsq(ZD, yD, rcond=None)[0]
add("DOLS pooled", (yD - ZD @ bD).reshape(N, -1), "Long-run")
dg = E.dols_gm(Y, X, 0, 0)
add("DOLS-GM (0,0)", unit_resid(Yd, Xd, dg["units"]), "Long-run")
pm = E.pmg(Yd, Xd, n_random=20)
bpm, _ = pm["fit_fn"](pm["b"])
z = Yd[:, :-1] - Xd[:, :-1, :] @ pm["b"]
D = np.concatenate([np.ones((N, T - 1, 1)), z[:, :, None], np.diff(Xd, axis=1)], axis=2)
add("PMG", np.diff(Yd, axis=1) - np.einsum("nti,ni->nt", D, bpm), "Long-run")
res_mg = np.empty((N, T - 1))
for i in range(N):
    Dm = np.column_stack([np.ones(T - 1), Yd[i, :-1], Xd[i, :-1], np.diff(Xd[i], axis=0)])
    dy = np.diff(Yd[i])
    res_mg[i] = dy - Dm @ np.linalg.lstsq(Dm, dy, rcond=None)[0]
add("MG", res_mg, "Long-run")
H = np.column_stack([np.ones(T), Y.mean(0), X.mean(0)])
res_cce = np.empty((N, T))
for i in range(N):
    Dc = np.column_stack([H, X[i]])
    res_cce[i] = Y[i] - Dc @ np.linalg.lstsq(Dc, Y[i], rcond=None)[0]
add("CCE-MG", res_cce, "Long-run")
Mh = np.eye(T) - H @ np.linalg.pinv(H)
bP = E.cce_pooled(Y, X)["b"]
add("CCE-P", np.array([Mh @ (Y[i] - X[i] @ bP) for i in range(N)]), "Long-run")
res_cs = np.empty((N, T - 1))
dX = np.diff(X, axis=1)
for i in range(N):
    Dc = np.column_stack([H[1:], X[i, 1:], dX[i]])
    res_cs[i] = Y[i, 1:] - Dc @ np.linalg.lstsq(Dc, Y[i, 1:], rcond=None)[0]
add("CS-DL", res_cs, "Long-run")

# ---- local projections (Table lp) ----
lp = df.copy()
for v in ["ln_gfcf", "ln_hc", "ln_trade", "inet_s", "ln_gdppc"]:
    lp["d_" + v] = lp.groupby("iso3")[v].diff()
for l in (1, 2):
    lp[f"d_inet_s_l{l}"] = lp.groupby("iso3")["d_inet_s"].shift(l)
    lp[f"d_ln_gdppc_l{l}"] = lp.groupby("iso3")["d_ln_gdppc"].shift(l)
ctrl = ["d_inet_s_l1", "d_inet_s_l2", "d_ln_gdppc_l1", "d_ln_gdppc_l2", "d_ln_gfcf", "d_ln_hc", "d_ln_trade"]
dk_rows = []
for h in (0, 2, 4, 6):
    lp["y_h"] = lp.groupby("iso3")["ln_gdppc"].shift(-h) - lp.groupby("iso3")["ln_gdppc"].shift(1)
    d = lp.dropna(subset=["y_h", "d_inet_s"] + ctrl).copy()
    FE = pd.concat([pd.get_dummies(d[f], prefix=f, drop_first=True, dtype=float) for f in ("iso3", "year")], axis=1)
    Dm = sm.add_constant(pd.concat([d[["d_inet_s"] + ctrl], FE], axis=1))
    m = sm.OLS(d["y_h"], Dm).fit()
    d["e"] = m.resid
    Em = d.pivot(index="iso3", columns="year", values="e").to_numpy()
    add(f"LP, $h={h}$ (GDP response)", Em, "Local projections")
    cl = m.get_robustcov_results(cov_type="cluster", groups=pd.factorize(d["iso3"])[0])
    dk = sm.OLS(d["y_h"], Dm).fit(cov_type="hac-panel", cov_kwds={"groups": pd.factorize(d["year"])[0], "maxlags": 3}) if False else None
    # Driscoll-Kraay: HAC over time of the cross-sectional sums of the scores
    Xm, e = Dm.to_numpy(float), m.resid.to_numpy()
    XtXi = np.linalg.pinv(Xm.T @ Xm)
    years = d["year"].to_numpy()
    S = np.array([Xm[years == y_].T @ e[years == y_] for y_ in np.unique(years)])
    L = 3
    Om = S.T @ S
    for j in range(1, L + 1):
        G_ = S[j:].T @ S[:-j]
        Om += (1 - j / (L + 1)) * (G_ + G_.T)
    V_dk = XtXi @ Om @ XtXi
    k_ = list(Dm.columns).index("d_inet_s")
    dk_rows.append([str(h), f"{m.params['d_inet_s']:.3f}", f"{cl.bse[k_]:.3f}", f"{np.sqrt(V_dk[k_, k_]):.3f}"])

note = ("Residuals of each fitted model (data and specifications as in the corresponding tables). CD: Pesaran's statistic of cross-sectional dependence, $N(0,1)$ under independence "
        "(1\\% critical value 2.58); $\\bar\\rho$ and $|\\bar\\rho|$: mean and mean absolute pairwise correlation of the residuals across the 17 countries. "
        "CD is proportional to the mean signed correlation, so it can be close to zero when correlations of opposite sign cancel; removing year means makes the "
        "mean correlation about $-1/(N-1)$ mechanically. For independent series of $T$ periods the mean absolute correlation would be about $(2/\\pi T)^{1/2}$ "
        f"({abs_indep(24):.2f} for $T=24$, {abs_indep(15):.2f} for $T=15$). Periods: years over which the residuals are computed; for FMOLS-GM and DOLS-GM (0,0) "
        "these are the residuals of the cointegrating regression in levels (24 years), although the estimators use first differences and therefore 23 years "
        "of effective observations per country (Table~\\ref{tab:longrun}). Standard errors that treat countries as independent (country-clustered, "
        "nonparametric mean-group or likelihood-based) are better founded where both measures indicate weak dependence.")
(TAB / "tab_resid_cd.tex").write_text(tabular(rows, "llrrrrr", header=[["Table", "Model", "Periods", "CD", "$p$", "$\\bar\\rho$", "$|\\bar\\rho|$"]],
                                              midrules=[1, 9], note=note, resize=True), encoding="utf-8")
note = ("Impact coefficient of the local projection of the cumulative change in ln GDP per capita on the change in the Internet share, with country-clustered and "
        "Driscoll--Kraay (Bartlett kernel, 3 lags) standard errors.")
(TAB / "tab_lp_dk.tex").write_text(tabular(dk_rows, "lrrr", header=[["$h$", "Coefficient", "Clustered s.e.", "Driscoll--Kraay s.e."]], note=note), encoding="utf-8")
lr_cd = [v for k, v in rec.items() if k in ("FMOLS-GM", "DOLS pooled", "DOLS-GM (0,0)", "PMG", "MG", "CCE-MG", "CCE-P", "CS-DL")]
lp_cd = [v for k, v in rec.items() if k.startswith("LP")]
set_macros({"cdResidLrMin": f"{min(lr_cd):.1f}", "cdResidLrMax": f"{max(lr_cd):.1f}", "cdResidLpMin": f"{min(lp_cd):.1f}", "cdResidLpMax": f"{max(lp_cd):.1f}",
            "cdResidPmg": f"{rec['PMG']:.1f}", "cdResidCce": f"{rec['CCE-MG']:.1f}", "cdResidDols": f"{rec['DOLS pooled']:.1f}", "cdResidFmols": f"{rec['FMOLS-GM']:.1f}"})
lp_abs = [v for k, v in rec_abs.items() if k.startswith("LP")]
gm_abs = [rec_abs[k] for k in ("FMOLS-GM", "DOLS-GM (0,0)", "PMG", "MG", "CCE-MG", "CS-DL")]
set_macros({"absRhoTwfe": f"{rec_abs['Two-way fixed effects']:.2f}", "absRhoDols": f"{rec_abs['DOLS pooled']:.2f}",
            "absRhoCcep": f"{rec_abs['CCE-P']:.2f}", "absRhoGmMin": f"{min(gm_abs):.2f}", "absRhoGmMax": f"{max(gm_abs):.2f}",
            "absRhoLpFirst": f"{lp_abs[0]:.2f}", "absRhoLpLast": f"{lp_abs[-1]:.2f}",
            "absRhoIndep": f"{abs_indep(24):.2f}", "absRhoIndepShort": f"{abs_indep(15):.2f}"})
print(pd.DataFrame(rows, columns=["table", "model", "T", "CD", "p", "rho", "absrho"]).to_string())
print(pd.DataFrame(dk_rows, columns=["h", "b", "se_cl", "se_dk"]).to_string())
