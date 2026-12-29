"""Step 16 - Simulation check of the reliability formula, equation (9) of the paper, when CCE uses noisy averages.

The formula R_E = 1 - kappa_E sigma_m^2 / V_E treats the projection M_E as given.  This is exact for two-way fixed effects,
whose projection (country and year effects, other regressors) does not involve the measurement error, but not for CCE, which
projects on the averages of the OBSERVED share, dbar_t = dbar*_t + mbar_t.  V_E accounts for mbar_t, because it is computed
with the observed averages; kappa_E does not.  Since M dbar = 0, M dbar* = -M mbar: with d*_i = b_i dbar* + r_i,
    M d_i = M r_i + M (m_i - b_i mbar),
and the mean over countries (the b_i average one) of the error variance left is kappa sigma_m^2 (1 - 1/N) when the errors are
independent across countries.  To first order in 1/N, kappa_E in equation (9) is therefore replaced by kappa_E (1 - 1/N).

For panels simulated from the calibrated design (true share known) the script compares
  - the attenuation factor of the pooled coefficient, sum_i d_i'M_i d*_i / sum_i d_i'M_i d_i, and the mean over countries of the
    unit factors d_i'M_i d*_i / d_i'M_i d_i (relevant for CCE-MG), with M_i built from the observed averages;
  - equation (9), with and without the (1 - 1/N) term.
Outputs: tab_reliability_check.tex, macros.  Needs calibration.json (12_calibration.py).  About 20 seconds on 12 cores.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *
import lib.dgp as G
from lib.util import tabular, set_macros

J, K, T = G.J, G.K, 24
OTHER = [k for k in range(K) if k != J]
PROCS = [("i.i.d.", 0.01, 0.0), ("i.i.d.", 0.02, 0.0), ("AR(1), 0.9", 0.05, 0.9)]
NS = (10, 17, 40)
R, CHUNK = 2000, 125


def corr_matrix(rho):
    lag = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    return np.where(lag == 0, 1.0, rho ** lag)


def chunk(job):
    """Sums over CHUNK replications of the numerators, denominators and surviving error variances (sigma_m = 1)."""
    p, N, c = job
    _, sd, rho = PROCS[p]
    spec = {**G.matched(dict(me_sd=sd, me_rho=rho)), "N": N}
    S = corr_matrix(rho)
    tw = lambda a: a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()
    out = np.zeros(7)
    for r in range(c * CHUNK, (c + 1) * CHUNK):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 16, r, T, N]))
        Y, X, info = G.simulate(rng, T, spec, return_info=True)
        d, ds = X[:, :, J], info["Xtrue"][:, :, J]
        # CCE unit regressions: annihilator of (1, ybar, xbar observed, other regressors of the country)
        H = np.column_stack([np.ones(T), Y.mean(0), X.mean(0)])
        Q = np.linalg.qr(np.concatenate([np.tile(H, (N, 1, 1)), X[:, :, OTHER]], axis=2))[0]
        M = np.eye(T) - Q @ Q.transpose(0, 2, 1)
        Md = np.einsum("nts,ns->nt", M, d)
        num, den = (Md * ds).sum(1), (Md * d).sum(1)
        out[:4] += [num.sum(), den.sum(), np.einsum("nts,st->", M, S), (num / den).mean()]
        # TWFE: two-way demeaning and the other regressors
        P = np.linalg.qr(np.column_stack([tw(X[:, :, k]).ravel() for k in OTHER]))[0]
        D = tw(d).ravel()
        D = D - P @ (P.T @ D)
        Pn = P.reshape(N, T, -1)
        out[4:] += [D @ ds.ravel(), D @ d.ravel(), (N - 1) * (np.trace(S) - S.sum() / T) - np.einsum("ntc,ts,nsc->", Pn, S, Pn)]
    return p, N, out


if __name__ == "__main__":
    jobs = [(p, N, c) for p in range(len(PROCS)) for N in NS for c in range(R // CHUNK)]
    tot = {}
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 1))) as ex:
        for p, N, o in ex.map(chunk, jobs):
            tot[p, N] = tot.get((p, N), 0) + o
    rows, res = [], {}
    for p, (lab, sd, rho) in enumerate(PROCS):
        for N in NS:
            n, v, k, u, nt, vt, kt = tot[p, N]
            res[p, N] = dict(sim=n / v, eq=1 - k * sd ** 2 / v, corr=1 - (1 - 1 / N) * k * sd ** 2 / v, unit=u / R, tw=nt / vt, tweq=1 - kt * sd ** 2 / vt)
            q = res[p, N]
            rows.append([lab if N == NS[0] else "", f"{sd:.2f}" if N == NS[0] else "", str(N), *[f"{q[c]:.2f}" for c in ("sim", "eq", "corr", "unit", "tw", "tweq")]])
            print(lab, sd, N, {a: round(float(b), 3) for a, b in q.items()})
    note = (rf"Attenuation factor of the adoption slope caused by measurement error in panels simulated from the calibrated design with endogenous regressors ($T=24$, {R:,} replications). "
            r"Simulated: $\sum_i\mathbf d_i'M_i\mathbf d_i^*/\sum_i\mathbf d_i'M_i\mathbf d_i$, the factor of a pooled coefficient, with $M_i$ the projection of the estimator, including the other regressors "
            r"and, for CCE, the averages of the observed share. Eq.~\eqref{eq:att}: the formula of the article, which takes the projection as given. With $(1-1/N)$: the formula with "
            r"$\kappa_{CCE}(1-1/N)$ in place of $\kappa_{CCE}$, which accounts for the measurement error in the averages. Unit mean: mean over countries of the unit factors "
            r"$\mathbf d_i'M_i\mathbf d_i^*/\mathbf d_i'M_i\mathbf d_i$, which weights the countries equally, as CCE-MG does.")
    (TAB / "tab_reliability_check.tex").write_text(
        tabular(rows, "lrrrrrrrr", header=[["", "", "", r"\multicolumn{4}{c}{CCE}", r"\multicolumn{2}{c}{TWFE}"],
                                           ["Error process", r"$\sigma_m$", "$N$", "Simulated", r"Eq.~\eqref{eq:att}", "With $(1-1/N)$", "Unit mean", "Simulated", r"Eq.~\eqref{eq:att}"]],
                midrules=[2, 5], note=note, resize=True), encoding="utf-8")
    # the same correction applied to the data (N = 17)
    rel = json.loads((TAB / "calibration.json").read_text())["reliability"]
    iid, n1 = rel["procs"]["i.i.d."], 1 - 1 / 17
    r_cc = lambda s: 1 - n1 * iid["kappa_cce"] * s ** 2 / rel["V_cce"]
    r_tw = lambda s: 1 - iid["kappa_tw"] * s ** 2 / rel["V_tw"]
    sm = np.sqrt((1 - rel["obs_ratio"]) / (n1 * iid["kappa_cce"] / rel["V_cce"] - rel["obs_ratio"] * iid["kappa_tw"] / rel["V_tw"]))
    b = lambda nm: rel["procs"][nm]["bound"] / np.sqrt(n1)
    print("data:", "R_CCE", r_cc(.01), r_cc(.02), "ratio", r_cc(.01) / r_tw(.01), r_cc(.02) / r_tw(.02), "bounds", {k: round(float(b(k)), 4) for k in rel["procs"]}, "sigma_m matching the ratio", sm)
    f = lambda p, c: f"{res[p, 17][c]:.2f}"
    set_macros({"rchkSimOne": f(0, "sim"), "rchkEqOne": f(0, "eq"), "rchkCorrOne": f(0, "corr"), "rchkUnitOne": f(0, "unit"),
                "rchkSimTwo": f(1, "sim"), "rchkEqTwo": f(1, "eq"), "rchkCorrTwo": f(1, "corr"), "rchkUnitTwo": f(1, "unit"),
                "rchkSimAr": f(2, "sim"), "rchkEqAr": f(2, "eq"), "rchkCorrAr": f(2, "corr"), "rchkUnitAr": f(2, "unit"),
                "smBoundIidCorr": f"{b('i.i.d.'):.3f}", "relCceOneCorr": f"{r_cc(.01):.2f}", "relCceTwoCorr": f"{r_cc(.02):.2f}",
                "ratioAttTwoCorr": f"{r_cc(.02) / r_tw(.02):.2f}", "smMatchRatioCorr": f"{sm:.3f}"})
    print("reliability check done")
