"""Step 13 - PMG inference as the adjustment speed approaches zero (weak identification of the long-run coefficient).

In the error-correction model  Delta y_it = mu_i + phi_i (y_{i,t-1} - theta x_{i,t-1}) + g_i Delta x_it + e_it  the
information about theta is proportional to phi_i^2 (mechanism M4 of the paper), so theta is weakly identified when the
adjustment speeds are small (Andrews and Cheng 2012).  The DGP is the PMG model itself (correctly specified, common
theta = 0.3, N = 17, T = 24, heterogeneous phi_i = phibar * U(0.5, 1.5)), with one regressor that is either an I(1)
random walk or the calibrated bounded adoption share.  For each phibar we report the coverage of the nominal 95% Wald
interval (curvature standard error with the degrees-of-freedom correction), the coverage of the likelihood-ratio
interval (LR statistic at the true value below 3.84), the median absolute error, and how often the likelihood has
more than one maximum and a materially different maximum (|difference| > 0.1).

Output: tab_pmg_weakid.tex, fig_pmg_weakid.pdf, macros.
"""
import sys, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from pathlib import Path
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *
import lib.econ as E
import lib.dgp as G
from lib import plotstyle as ps
from lib.util import tabular, set_macros

N, T, BURN, THETA = 17, 24, 20, 0.3
PHIS = [-0.6, -0.4, -0.2, -0.1, -0.05, -0.02]
REPS = 1000


def simulate(rng, phibar, reg):
    TT = T + BURN
    if reg == "rw":
        x = np.cumsum(0.05 * rng.standard_normal((N, TT)) + 0.01, axis=1)
    else:                                                      # calibrated bounded adoption share (true share, year-specific shock)
        _, X = G.simulate(rng, TT, G.scenario("S1N"))
        x = X[:, :, G.J]
    phi = phibar * rng.uniform(0.5, 1.5, N)
    g = rng.uniform(0.0, 0.4, N)
    mu = rng.normal(0, 0.01, N)
    y = np.zeros((N, TT)); y[:, 0] = THETA * x[:, 0]
    e = 0.02 * rng.standard_normal((N, TT))
    for s in range(1, TT):
        y[:, s] = y[:, s - 1] + mu + phi * (y[:, s - 1] - THETA * x[:, s - 1]) + g * (x[:, s] - x[:, s - 1]) + e[:, s]
    return y[:, BURN:], x[:, BURN:, None]


def one(args):
    phibar, reg, r = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 13, r, int(1000 * abs(phibar)), 0 if reg == "rw" else 1]))
    Y, X = simulate(rng, phibar, reg)
    try:
        o = E.pmg(Y, X, n_start=6)
    except Exception:
        return [np.nan] * 6 + [1.0]
    b, se = o["b"][0], o["se"][0]
    lr = 2 * (o["negll_fn"](np.array([THETA])) - o["negll"])
    return [b, se, float(abs(b - THETA) < 1.96 * se), float(lr <= 3.841), float(o["n_modes"] > 1), float(o["diag"]["material"]), 0.0]


def main():
    out = []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for reg in ("rw", "adoption"):
            for ph in PHIS:
                a = np.array(pool.map(one, [(ph, reg, r) for r in range(REPS)]), float)
                ok = a[:, 6] == 0
                b = a[ok, 0]
                out.append({"reg": reg, "phi": ph, "wald": np.nanmean(a[ok, 2]), "lr": np.nanmean(a[ok, 3]), "mae": np.nanmedian(np.abs(b - THETA)),
                            "q05": np.nanpercentile(b, 5), "q95": np.nanpercentile(b, 95), "multi": np.nanmean(a[ok, 4]), "material": np.nanmean(a[ok, 5]),
                            "fail": 1 - ok.mean()})
                print(out[-1], flush=True)
    res = pd.DataFrame(out)
    res.to_csv(TAB / "pmg_weakid.csv", index=False)
    rows = []
    for reg, lab in (("rw", "I(1) regressor"), ("adoption", "Bounded adoption share")):
        rows.append([f"\\textit{{{lab}}}"] + [""] * 7)
        for r_ in res[res.reg == reg].itertuples():
            rows.append([f"{r_.phi:.2f}", f"{100 * r_.wald:.0f}", f"{100 * r_.lr:.0f}", f"{r_.mae:.3f}", f"[{r_.q05:.2f}, {r_.q95:.2f}]", f"{100 * r_.multi:.0f}",
                         f"{100 * r_.material:.0f}", f"{100 * r_.fail:.1f}"])
    note = (f"Correctly specified PMG design: $\\Delta y_{{it}}=\\mu_i+\\phi_i(y_{{i,t-1}}-\\theta x_{{i,t-1}})+g_i\\Delta x_{{it}}+e_{{it}}$, $\\theta={THETA}$, "
            f"$\\phi_i=\\bar\\phi\\,U(0.5,1.5)$, $N={N}$, $T={T}$, {REPS} replications per cell. Wald: coverage (\\%) of the nominal 95\\% interval with the curvature standard error "
            "and the degrees-of-freedom correction; LR: coverage of the likelihood-ratio interval (true value inside when the LR statistic is below 3.84); MAE: median absolute error; "
            "5--95\\%: percentiles of the estimates; Multi: likelihood with more than one maximum among six starting values; Material: a maximum whose slope differs by more than 0.1; "
            "Fail: no starting value reaches a point satisfying the first- and second-order conditions.")
    (TAB / "tab_pmg_weakid.tex").write_text(tabular(rows, "lrrrcrrr", header=[["$\\bar\\phi$", "Wald \\%", "LR \\%", "MAE", "5--95\\%", "Multi \\%", "Material \\%", "Fail \\%"]],
                                                    note=note, resize=True), encoding="utf-8")
    g = lambda reg, ph, c: res[(res.reg == reg) & (res.phi == ph)][c].iloc[0]
    set_macros({"wkWaldSix": f"{100 * g('rw', -0.6, 'wald'):.0f}", "wkWaldTen": f"{100 * g('rw', -0.1, 'wald'):.0f}", "wkWaldTwo": f"{100 * g('rw', -0.02, 'wald'):.0f}",
                "wkLrSix": f"{100 * g('rw', -0.6, 'lr'):.0f}", "wkLrTen": f"{100 * g('rw', -0.1, 'lr'):.0f}", "wkLrTwo": f"{100 * g('rw', -0.02, 'lr'):.0f}",
                "wkWaldAdTen": f"{100 * g('adoption', -0.1, 'wald'):.0f}", "wkLrAdTen": f"{100 * g('adoption', -0.1, 'lr'):.0f}",
                "wkWaldAdSix": f"{100 * g('adoption', -0.6, 'wald'):.0f}", "wkWaldAdTwo": f"{100 * g('adoption', -0.02, 'wald'):.0f}",
                "wkMatTen": f"{100 * g('rw', -0.1, 'material'):.0f}", "wkMatAdTen": f"{100 * g('adoption', -0.1, 'material'):.0f}"})
    ps.setup()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, (reg, lab) in zip(axs, (("rw", "(a) I(1) regressor"), ("adoption", "(b) bounded adoption share"))):
        d = res[res.reg == reg]
        ax.plot(range(len(PHIS)), 100 * d.wald, "o-", color=ps.BLUE, label="Wald (curvature s.e.)")
        ax.plot(range(len(PHIS)), 100 * d.lr, "s-", color=ps.ORANGE, label="Likelihood ratio")
        ax.axhline(95, color=ps.DARK, lw=0.8, ls="--")
        ax.set_xticks(range(len(PHIS))); ax.set_xticklabels([f"{p:g}" for p in PHIS]); ax.set_xlabel("Mean adjustment speed $\\bar\\phi$")
        ax.set_title(lab, fontsize=8.5)
    axs[0].set_ylabel("Coverage of the 95% interval (%)"); axs[0].legend(fontsize=7)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_pmg_weakid.pdf")


if __name__ == "__main__":
    main()
