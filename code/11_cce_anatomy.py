"""Step 11 - Anatomy of the CCE regression in small panels.

CCE (Pesaran 2006) projects every unit regression on H_t = (1, ybar_t, xbar_t')' (K+2 columns).  Two finite-sample
objects determine its behaviour when N and T are small:

  (i)  degrees of freedom of a unit regression: T - (2K + 2)  (versus T - K - 1 for a plain unit regression);
  (ii) the retention ratio  rho_ik = x_ik' Mbar x_ik / x_ik' M_iota x_ik,  the share of the within-unit
       variation of regressor k that survives the projection on H.  The unit-level variance of the CCE slope
       is proportional to 1/(x' Mbar x), so 1/rho is the variance inflation relative to the plain regression.

We compute rho by simulation for K = 1..6 regressors (I(1) with a global trend and a stationary factor), N = 17
and T in {20, 24, 30, 50, 100}, and its counterpart for the empirical panel.

Outputs: tab_cce_retention.tex, fig_cce_retention.pdf, macros.
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from config import *
import lib.econ as E
from lib import plotstyle as ps
from lib.util import tabular, set_macros

ps.setup()
N = 17
TS = [20, 24, 30, 50, 100]
KS = [1, 2, 3, 4, 5, 6]
R = 300
rng = np.random.default_rng(SEED + 11)


def retention(Y, X):
    """Mean over units and regressors of x'Mbar x / x'M_iota x (Y: N,T ; X: N,T,K)."""
    N_, T_, K_ = X.shape
    H = np.column_stack([np.ones(T_), Y.mean(0), X.mean(0)])
    Mb = np.eye(T_) - H @ np.linalg.pinv(H)
    Mi = np.eye(T_) - np.ones((T_, T_)) / T_
    r = []
    for i in range(N_):
        for k in range(K_):
            x = X[i, :, k]
            r.append((x @ Mb @ x) / (x @ Mi @ x))
    return np.mean(r)


def sim(T, K):
    f = np.zeros(T); g = np.zeros(T)
    for s in range(1, T):
        f[s] = 0.7 * f[s - 1] + 0.03 * rng.standard_normal()
        g[s] = g[s - 1] + 0.02 + 0.03 * rng.standard_normal()
    lam, gam, dl = rng.uniform(.5, 1.5, (N, K)), rng.uniform(.5, 1.5, (N, K)), rng.uniform(.5, 1.5, N)
    xi = np.cumsum(rng.standard_normal((N, T, K)) * 0.05 + 0.005, axis=1)
    X = gam[:, None, :] * g[None, :, None] + xi + lam[:, None, :] * f[None, :, None]
    e = np.zeros((N, T))
    v = rng.standard_normal((N, T)) * 0.03
    for s in range(1, T):
        e[:, s] = 0.5 * e[:, s - 1] + v[:, s]
    Y = X.sum(axis=2) * 0.25 + dl[:, None] * f[None, :] + e
    return Y, X


res = pd.DataFrame(index=KS, columns=TS, dtype=float)
for K in KS:
    for T in TS:
        res.loc[K, T] = np.mean([retention(*sim(T, K)) for _ in range(R)])
print(res.round(3))

# empirical panel
df = pd.read_csv(PROC / "panel_main.csv")
ids, Y, X = E.to_arrays(df, Y_VAR, X_BASE)
rho_emp = retention(Y, X)
# (the reliability of the adoption share under measurement error is computed in 12_calibration.py with the corrected formula)
rho_emp_nohc = retention(Y, X[:, :, [0, 2, 3]])      # without the (interpolated) schooling regressor
rho_emp_dig = float(np.mean([(X[i, :, 2] @ (np.eye(Y.shape[1]) - np.column_stack([np.ones(Y.shape[1]), Y.mean(0), X.mean(0)]) @ np.linalg.pinv(np.column_stack([np.ones(Y.shape[1]), Y.mean(0), X.mean(0)]))) @ X[i, :, 2]) / (X[i, :, 2] @ (np.eye(Y.shape[1]) - 1.0 / Y.shape[1]) @ X[i, :, 2]) for i in range(N)]))
set_macros({"retEmpNoHc": f"{rho_emp_nohc:.2f}", "retEmp": f"{rho_emp:.2f}", "retKfourTtwentyfour": f"{res.loc[4, 24]:.2f}", "retKfourThundred": f"{res.loc[4, 100]:.2f}",
            "retKoneTtwentyfour": f"{res.loc[1, 24]:.2f}", "retKsixTtwentyfour": f"{res.loc[6, 24]:.2f}",
            "retKfourTtwenty": f"{res.loc[4, 20]:.2f}", "retKfourTfifty": f"{res.loc[4, 50]:.2f}",
            "inflKfourTtwentyfour": f"{1 / res.loc[4, 24]:.1f}", "dfCceKfour": f"{24 - 2 * 4 - 2}", "dfPlainKfour": f"{24 - 4 - 1}"})

rows = []
for K in KS:
    rows.append([f"$K={K}$"] + [f"{res.loc[K, T]:.2f}" for T in TS] + [str(24 - 2 * K - 2), str(24 - K - 1)])
note = (f"Mean retention ratio $\\bar r$ (equation~\\eqref{{eq:retention}}) = share of the within-country variation of a regressor left after projecting on $(1,\\bar y_t,\\bar x_t)$, $N=17$, {R} simulated panels per cell "
        f"(I(1) regressors with a global trend and a stationary factor). The last two columns give the residual degrees of freedom of a unit regression with $T=24$ under CCE ($T-2K-2$) "
        f"and under a plain unit regression ($T-K-1$). In the empirical panel ($K=4$, $T=24$) the retention ratio averaged over the four regressors is {rho_emp:.2f} "
        f"and {rho_emp_dig:.3f} for the Internet share alone.")
(TAB / "tab_cce_retention.tex").write_text(tabular(rows, "lrrrrrrr", header=[["", *[f"$T={T}$" for T in TS], "df CCE ($T$=24)", "df plain ($T$=24)"]], note=note), encoding="utf-8")

fig, ax = plt.subplots(figsize=(4.8, 3.1))
cm = plt.get_cmap("viridis")
for i, K in enumerate(KS):
    ax.plot(range(len(TS)), res.loc[K].values, "-o", ms=3, color=cm(i / (len(KS) - 1)), label=f"$K={K}$")
ax.axhline(rho_emp, color=ps.RED, lw=1.0, ls="--")
ax.annotate(f"empirical ($K=4$, $T=24$): {rho_emp:.2f}", (0.05, rho_emp + 0.015), fontsize=7, color=ps.RED)
ax.set_xticks(range(len(TS))); ax.set_xticklabels(TS); ax.set_xlabel("$T$"); ax.set_ylabel("Retention ratio $\\bar r$")
ax.legend(fontsize=7, ncol=2)
ps.save(fig, FIG / "fig_cce_retention.pdf")
print("empirical retention", round(rho_emp, 3))

# --- Why FMOLS-GM is more biased than TWFE under endogeneity (design S1): pooling versus averaging unit ratios ---
# The same least-squares regression on the same year-demeaned data, pooled across countries (= TWFE) or estimated country by
# country and averaged (mean group), gives different simultaneity biases: the mean of unit ratios weights equally countries
# with little residual adoption variation, whose unit-level bias is large.  The panels are exactly the 2,000 replications of
# design S1 at T = 24 used in the Monte-Carlo tables (same seeds as code/10_montecarlo.py), so the TWFE and FMOLS-GM biases
# coincide with those reported there.
import lib.dgp as G
acc = {"tw": [], "pool": [], "mg": [], "fm": []}
for r in range(2000):
    rg = np.random.default_rng(np.random.SeedSequence([SEED, 2027, r, 24, 17]))
    Ys, Xs = G.simulate(rg, 24, G.scenario("S1"))
    Yw_, Xw_ = E.within(E.csd_demean(Ys)), E.within(E.csd_demean(Xs))
    Kx = Xs.shape[2]
    acc["pool"].append(np.linalg.lstsq(Xw_.reshape(-1, Kx), Yw_.reshape(-1), rcond=None)[0][2])
    acc["mg"].append(np.mean([np.linalg.lstsq(Xw_[i], Yw_[i], rcond=None)[0][2] for i in range(Xs.shape[0])]))
    acc["tw"].append(E.twfe_cluster(Ys, Xs)["b"][2]); acc["fm"].append(E.fmols_gm(Ys, Xs)["b"][2])
bias = {k: np.mean(v) - 0.30 for k, v in acc.items()}
_cache = ROOT / "output" / "mc_r1" / "core__S1_T24.npz"
if _cache.exists():                                   # consistency with the Monte-Carlo tables (TWFE = column 0, FMOLS-GM = column 1)
    _b = np.load(_cache)["base"][:, :, 0, 2]
    assert abs(_b[:, 0].mean() - 0.30 - bias["tw"]) < 1e-8 and abs(_b[:, 1].mean() - 0.30 - bias["fm"]) < 1e-8, "anatomy panels differ from the MC cache"
set_macros({"anatPoolBias": f"{bias['pool']:+.3f}", "anatMgBias": f"{bias['mg']:+.3f}", "anatTwBias": f"{bias['tw']:+.3f}", "anatFmBias": f"{bias['fm']:+.3f}"})
print("pooled vs mean-group simultaneity bias (S1):", {k: round(v, 3) for k, v in bias.items()})
