"""Step 15 - What the pooled estimators other than TWFE estimate when slopes differ (designs S1H and S1C, T = 24).

A pooled estimator that applies a projection M_E to each country's data and pools the projected moments estimates
    theta_P^E = (sum_i X_i' M_E X_i)^{-1} sum_i X_i' M_E X_i theta_i,
a matrix-weighted average of the country slopes with weights given by the variation of each country's regressors that
survives the estimator's own projection.  For two-way fixed effects (country and year means) the weights are those of
theta_P (with an additional term, because removing year means is not a per-country projection).  For CCE-P the
projection is M = I - H(H'H)^{-1}H' with H = (1, ybar_t, xbar_t), the same for every country, so the formula is exact:
CCE-P minus theta_P^CCE contains only the idiosyncratic errors.  The CCE projection removes most of the common
S-shaped component of adoption, so the variation it leaves is only weakly related to adoption timing and theta_P^CCE
stays close to the equal-weight mean theta_bar_N even when the slopes are related to that timing (S1C).

The panels of the core Monte-Carlo experiment are simulated again with the same seeds (the stored TWFE target theta_P
is reproduced exactly as a check), theta_P^CCE is computed from the observed regressors and the stored CCE-P estimates
are compared with it.  Outputs: macros (tgtCce..., mcSrCcepBias...).
Run after 10_montecarlo.py (the simulation draws in output/mc_r1/ are needed).
"""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *
import lib.dgp as G
from lib.util import set_macros

MC = ROOT / "output" / "mc_r1"
J, K = G.J, G.K
EST = ["TWFE", "FMOLS-GM", "DOLS pooled", "DOLS-GM", "PMG", "MG", "CCE-MG", "CCE-P", "CS-DL"]
T, N = 24, 17


def twfe_target(th, Xt):
    """Two-way fixed-effects coefficient of the noise-free signal on the true regressors (as in 10_montecarlo.targets)."""
    tw = lambda a: a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean(axis=(0, 1), keepdims=True)
    S = (Xt * th[:, None, :]).sum(axis=2)
    Xd, Sd = tw(Xt).reshape(N * T, K), tw(S[:, :, None])[:, :, 0].reshape(-1)
    return np.linalg.lstsq(Xd, Sd, rcond=None)[0]


def cce_target(Y, X, th):
    """theta_P^CCE = (sum_i X_i'M X_i)^{-1} sum_i X_i'M X_i theta_i with the CCE-P projection of lib.econ.cce_pooled."""
    H = np.column_stack([np.ones(T), Y.mean(0), X.mean(0)])
    Mh = np.eye(T) - H @ np.linalg.solve(H.T @ H, H.T)
    A = sum(X[i].T @ Mh @ X[i] for i in range(N))
    b = sum(X[i].T @ Mh @ X[i] @ th[i] for i in range(N))
    return np.linalg.solve(A, b)


out = {}
for s in ("S1H", "S1C"):
    a = np.load(MC / f"core__{s}_T24.npz")
    M = a["base"].shape[0]
    spec = G.scenario(s)
    tc = np.full(M, np.nan)
    for r in range(M):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 2027, r, T, N]))
        Y, X, info = G.simulate(rng, T, spec, return_info=True)
        th = info["theta_i"]
        if r < 50:                                    # same draws as the stored experiment
            assert np.allclose(th.mean(0), a["info"][r, 0]) and np.allclose(twfe_target(th, info["Xtrue"]), a["info"][r, 1]), (s, r)
        tc[r] = cce_target(Y, X, th)[J]
    bN, bP = a["info"][:, 0, J], a["info"][:, 1, J]
    b, se = a["base"][:, EST.index("CCE-P"), 0, J], a["base"][:, EST.index("CCE-P"), 1, J]
    ok = np.isfinite(b) & np.isfinite(se)
    out[s] = {"gapP": (bP - bN).mean(), "gapC": (tc - bN).mean(),
              "biasC": (b - tc)[ok].mean(), "biasN": (b - bN)[ok].mean(), "biasP": (b - bP)[ok].mean(),
              "covC": (np.abs(b - tc) < 1.96 * se)[ok].mean()}
    # the factor-based pooled estimators (IFE, CupFM-type; rev block): bias against the two benchmarks
    for k, e in ((0, "Ife"), (1, "Cupfm")):
        bf = a["rev"][:, k, 0, J]
        okf = np.isfinite(bf)
        out[s][f"{e}N"], out[s][f"{e}P"] = (bf - bN)[okf].mean(), (bf - bP)[okf].mean()
    print(s, {k: round(float(v), 3) for k, v in out[s].items()})

sc = out["S1C"]                                       # TAG of S1C in mc_summary.py: "Sr"
set_macros({"tgtCceSrGap": f"{sc['gapC']:+.3f}", "mcSrCcepBiasC": f"{sc['biasC']:+.2f}", "mcSrCcepCovC": f"{100 * sc['covC']:.0f}",
            "mcSrCcepBiasS": f"{sc['biasN']:+.2f}", "mcSrCcepBiasP": f"{sc['biasP']:+.2f}",
            "mcSrIfeBiasS": f"{sc['IfeN']:+.2f}", "mcSrIfeBiasP": f"{sc['IfeP']:+.2f}",
            "mcSrCupfmBiasS": f"{sc['CupfmN']:+.2f}", "mcSrCupfmBiasP": f"{sc['CupfmP']:+.2f}"})
print("pooled targets done")
