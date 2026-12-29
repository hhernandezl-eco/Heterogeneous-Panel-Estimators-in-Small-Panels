"""Summaries of the revised Monte-Carlo study (tables, figures, macros).  Called by `10_montecarlo.py summarize`.

Conventions
  * Performance is computed over the replications in which the estimator returned finite estimates and standard errors;
    the number of such replications is reported separately (tab_mc_success.tex), so that statistical performance and
    numerical reliability can be told apart.
  * Benchmarks: the population mean slope 0.30 (all cointegrated designs), the equal-weight mean of the country slopes in
    each draw (theta_bar_N, heterogeneous designs) and the TWFE (pooled) target theta_P, the coefficient that two-way fixed
    effects estimates without sampling or measurement error.  In S3 (no cointegration) the true slope is 0.
  * Rejection rules.  'Rejection' = |t| > 1.96 (two-sided 5% test of slope = 0).  'Significantly positive' = t > 1.96,
    i.e. a two-sided 5% test that rejects with a positive estimate (equivalently a one-sided 2.5% test, upper tail).
    The estimator search reports a significantly positive result if at least one estimator in the set satisfies t > 1.96.
"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from config import *
from lib import plotstyle as ps
from lib.util import tabular, set_macros

MC = ROOT / "output" / "mc_r1"
K, J = 4, 2
EST = ["TWFE", "FMOLS-GM", "DOLS pooled", "DOLS-GM", "PMG", "MG", "CCE-MG", "CCE-P", "CS-DL"]
EST_X = ["CCE-MG L1", "CCE-MG L2", "CS-DL L1", "DOLS-GM (1,1)"]
EST_R = ["IFE", "CupFM", "CCE-MG (known f)", "CCE-P (known f)", "HPJ CCE-MG", "HPJ CCE-P"]
EMP8 = ["FMOLS-GM", "DOLS pooled", "DOLS-GM", "PMG", "MG", "CCE-MG", "CCE-P", "CS-DL"]
CORE = ["S1N", "S1", "S1U", "S1L", "S2", "S3", "S1H", "S2H", "S1C", "S1F", "S1M", "S1P", "S1R", "S4"]
TAG = {"S1N": "Sn", "S1": "Sa", "S1U": "Su", "S1L": "Sl", "S2": "Sb", "S3": "Sc", "S1H": "Sh", "S2H": "Sk", "S1C": "Sr", "S1F": "Sf",
       "S1M": "Sm", "S1P": "Sp", "S1R": "Sy", "S4": "Sq"}
TTAG = {20: "Ttwenty", 24: "Tsmall", 30: "Tthirty", 50: "Tmid", 100: "Tlarge"}
ETAG = {"TWFE": "Twfe", "FMOLS-GM": "Fmols", "DOLS pooled": "Dols", "DOLS-GM": "Dolsgm", "PMG": "Pmg", "MG": "Mg", "CCE-MG": "Cce", "CCE-P": "Ccep",
        "CS-DL": "Csdl", "IFE": "Ife", "CupFM": "Cupfm", "CCE-MG (known f)": "Cceko", "CCE-P (known f)": "Ccepko", "HPJ CCE-MG": "Hpjcce", "HPJ CCE-P": "Hpjccep"}
SC_LAB = {"S1N": "S1N: exogenous regressors", "S1": "S1: endogenous regressors", "S1U": "S1U: unbounded I(1) adoption",
          "S1L": "S1L: bounded adoption, stochastic index", "S2": "S2: persistent errors", "S3": "S3: no cointegration",
          "S1H": "S1H: heterogeneous slopes", "S2H": "S2H: heterogeneous slopes, persistent errors", "S1C": "S1C: slopes correlated with regressors",
          "S1F": "S1F: loadings tied to adoption", "S1M": "S1M: i.i.d. measurement error", "S1P": "S1P: persistent measurement error",
          "S1R": "S1R: reverse causality", "S4": "S4: S1H + S1F + S1P"}
COL = {"TWFE": "#444444", "FMOLS-GM": "#8c564b", "DOLS pooled": "#2ca02c", "DOLS-GM": "#98df8a", "PMG": "#1f77b4",
       "MG": "#aec7e8", "CCE-MG": "#d62728", "CCE-P": "#ff9896", "CS-DL": "#9467bd", "IFE": "#e377c2", "CupFM": "#bcbd22"}
_cache = {}


def dn(e):
    return "DOLS--GM (0,0)" if e == "DOLS-GM" else e.replace("-", "--")


# cells of the auxiliary grids whose design is identical to a core design: use the core cell (2,000 replications), so that
# every number reported for the same design comes from the same replications
ALIAS = {("megrid", "iid0.01"): ("core", "S1M_T24"), ("megrid", "ar0.9_0.05"): ("core", "S1P_T24"), ("rcgrid", "kR0.5"): ("core", "S1R_T24")}


def load(exp, cell):
    exp, cell = ALIAS.get((exp, cell), (exp, cell))
    k = (exp, cell)
    if k not in _cache:
        f = MC / f"{exp}__{cell}.npz"
        _cache[k] = dict(np.load(f)) if f.exists() else None
    return _cache[k]


def truth_of(cell):
    return 0.0 if cell.startswith("S3") or cell.endswith("_S3") else 0.30


def est_arrays(a, block, e):
    names = {"base": EST, "extra": EST_X, "rev": EST_R}[block]
    j = names.index(e)
    return a[block][:, j, 0, J], a[block][:, j, 1, J]


def stats(exp, cell, e, block="base", bench="pop"):
    a = load(exp, cell)
    if a is None or block not in a:
        return None
    b, se = est_arrays(a, block, e)
    th = truth_of(cell) if bench == "pop" else (a["info"][:, 0, J] if bench == "sample" else a["info"][:, 1, J])
    th = np.broadcast_to(th, b.shape)
    ok = np.isfinite(b) & np.isfinite(se) & (se > 0)
    b, se, th = b[ok], se[ok], th[ok]
    if len(b) < 20:
        return {"n": int(ok.sum()), "M": len(ok)}
    t0 = b / se
    q1, q3 = np.percentile(b, [25, 75])
    return {"n": int(ok.sum()), "M": len(ok), "bias": float((b - th).mean()), "medbias": float(np.median(b - th)), "sd": float(b.std(ddof=1)),
            "iqrsd": float((q3 - q1) / 1.349), "rmse": float(np.sqrt(((b - th) ** 2).mean())), "cover": float((np.abs(b - th) < 1.96 * se).mean()),
            "reject0": float((np.abs(t0) > 1.96).mean()), "rejpos": float((t0 > 1.96).mean()), "median": float(np.median(b)),
            "ratio": float(np.median(se) / ((q3 - q1) / 1.349)) if q3 > q1 else np.nan}


def fmt_cells(st, s3=False):
    if st is None or "bias" not in st:
        return ["--", "--", "--"]
    if s3:
        return [f"{st['median']:+.3f}", f"{st['iqrsd']:.3f}", f"{100 * st['reject0']:.0f}"]
    return [f"{st['bias']:+.3f}", f"{st['rmse']:.3f}", f"{100 * st['cover']:.0f}"]


def block_table(scens, fname, note, exp="core", T=24, ests=EST, block="base", extra_rows=None):
    rows = []
    for e in ests:
        r = [dn(e)]
        for s in scens:
            r += fmt_cells(stats(exp, f"{s}_T{T}", e, block), s3=(s == "S3"))
        rows.append(r)
    if extra_rows:
        rows += extra_rows
    h1 = [""] + ["\\multicolumn{3}{c}{%s}" % SC_LAB[s] for s in scens]
    h2 = ["Estimator"] + sum([["Median", "IQR-s.d.", "Rej.\\%"] if s == "S3" else ["Bias", "RMSE", "Cov.\\%"] for s in scens], [])
    (TAB / fname).write_text(tabular(rows, "l" + "rrr" * len(scens), header=[h1, h2], note=note, resize=True), encoding="utf-8")


def macros_cell(s, T, exp="core", block="base", ests=EST):
    out = {}
    for e in ests:
        st = stats(exp, f"{s}_T{T}", e, block)
        if st is None or "bias" not in st:
            continue
        k = f"mc{TAG[s]}{ETAG[e]}"
        out.update({f"{k}Bias{TTAG[T]}": f"{st['bias']:+.2f}", f"{k}Med{TTAG[T]}": f"{st['medbias']:+.2f}", f"{k}Cov{TTAG[T]}": f"{100 * st['cover']:.0f}",
                    f"{k}Rej{TTAG[T]}": f"{100 * st['reject0']:.0f}", f"{k}Rmse{TTAG[T]}": f"{st['rmse']:.2f}", f"{k}Ratio{TTAG[T]}": f"{st['ratio']:.2f}",
                    f"{k}Rejpos{TTAG[T]}": f"{100 * st['rejpos']:.0f}", f"{k}Sd{TTAG[T]}": f"{st['sd']:.2f}"})
    return out


def main():
    ps.setup()
    a0 = load("core", "S1_T24")
    nrep = a0["base"].shape[0]
    nrep_other = load("core", "S1_T20")["base"].shape[0] if load("core", "S1_T20") is not None else nrep
    set_macros({"mcReps": f"{nrep:,}".replace(",", "\\,"), "mcRepsOther": f"{nrep_other:,}".replace(",", "\\,")})
    M = {}
    note_base = (f"$N=17$, $T=24$, {nrep:,} replications per design (common random numbers across designs). Slope on the digital-adoption regressor "
                 "(true value 0.30 except in S3). Bias = mean estimate minus the true value; RMSE around the true value; Cov.\\% = coverage of the nominal 95\\% interval "
                 "built with the estimator's own standard error. Statistics use the replications in which the estimator returned finite estimates (Table~\\ref{Stab:mcsuccess}).")
    block_table(["S1N", "S1", "S1U", "S1L"], "tab_mc_main.tex", note_base + " S1U: the adoption regressor is an unbounded I(1) random walk; S1L: bounded, with a random walk in the logistic index.")
    block_table(["S2", "S3"], "tab_mc_s3.tex", note_base + " In S3 the table reports the median estimate, a robust dispersion measure (IQR/1.349) and the rejection rate (\\%) of "
                "H$_0$: slope $=0$ at the nominal 5\\% level; because no cointegrating slope exists in S3, this rate measures how often each estimator reports a spurious "
                "significant long-run coefficient, not the size of a test in a correctly specified model.")
    block_table(["S1H", "S2H", "S1C"], "tab_mc_hetero.tex", note_base.replace("(true value 0.30 except in S3)", "(benchmark: the population mean slope 0.30; Table~\\ref{tab:mctargets} gives the other benchmarks)")
                + " Country slopes $\\theta_{ik}=\\theta_k+\\sigma_k\\nu_{ik}$, $\\sigma=(0.12,0.15,0.20,0.13)$; in S1C the deviations are correlated (0.7) with the scale of each regressor and with the earliness of adoption.")
    block_table(["S1F", "S1M", "S1P", "S1R"], "tab_mc_hetero2.tex", note_base + " S1F: the loading of $y$ on the global trend is tied to the timing of adoption (cointegration only conditional on the factor); "
                "S1M: i.i.d.\\ error with s.d.\\ 0.01 in the observed share; S1P: AR(0.9) error with s.d.\\ 0.05 (the error process that best matches the moments of the data, Table~\\ref{tab:calib}); "
                "S1R: adoption responds to the lagged income disturbance ($\\kappa_R=0.5$). Measurement-error designs are moment-matched (Section~\\ref{sec:calibration}).")
    for s in CORE:
        for T in (20, 24, 30, 50, 100):
            if load("core", f"{s}_T{T}") is not None:
                set_macros(macros_cell(s, T))
        if load("core", f"{s}_T24") is not None and "rev" in load("core", f"{s}_T24"):
            set_macros(macros_cell(s, 24, block="rev", ests=EST_R))

    # ---------------- benchmarks for heterogeneous slopes ----------------
    rows = []
    for e in EST:
        r = [dn(e)]
        for s in ("S1H", "S1C", "S4"):
            for bench in ("pop", "sample", "pooled"):
                st = stats("core", f"{s}_T24", e, bench=bench)
                r += [f"{st['bias']:+.3f}", f"{100 * st['cover']:.0f}"] if st and "bias" in st else ["--", "--"]
        rows.append(r)
    note = (note_base.replace(" (true value 0.30 except in S3)", "").replace("RMSE around the true value; ", "") + " Three benchmarks: $\\theta$ = population mean of the country slopes (0.30); $\\bar\\theta_N$ = equal-weight mean of the 17 "
            "country slopes in each draw; $\\theta_P$ = the pooled (TWFE) target, the coefficient that two-way fixed effects would estimate without sampling or measurement error, "
            "i.e.\\ the two-way fixed-effects coefficient of the noise-free signal $\\mathbf x_{it}'\\boldsymbol\\theta_i$ on $\\mathbf x_{it}$ (Section~\\ref{sec:framework}). "
            "Group-mean estimators target $\\bar\\theta_N$ (and $\\theta$); TWFE and pooled DOLS target $\\theta_P$, which differs from $\\bar\\theta_N$ when the slopes are correlated with the "
            "regressors' variation (S1C). CCE-P and PMG weight the countries differently (Section~\\ref{sec:framework}): the target of CCE-P stays close to $\\bar\\theta_N$, and PMG falls "
            "between the two. Against $\\theta_P$ the clustered intervals of TWFE and pooled DOLS are conservative (Section~\\ref{sec:mchet}).")
    h1 = [""] + ["\\multicolumn{6}{c}{%s}" % SC_LAB[s] for s in ("S1H", "S1C", "S4")]
    h2 = [""] + ["\\multicolumn{2}{c}{$\\theta$}", "\\multicolumn{2}{c}{$\\bar\\theta_N$}", "\\multicolumn{2}{c}{$\\theta_P$}"] * 3
    h3 = ["Estimator"] + ["Bias", "Cov."] * 9
    (TAB / "tab_mc_targets.tex").write_text(tabular(rows, "l" + "rr" * 9, header=[h1, h2, h3], note=note, resize=True), encoding="utf-8")
    for s in ("S1H", "S1C", "S4"):
        a = load("core", f"{s}_T24")
        if a is None:
            continue
        diffP = a["info"][:, 1, J] - a["info"][:, 0, J]
        set_macros({f"tgt{TAG[s]}SdBar": f"{a['info'][:, 0, J].std():.3f}", f"tgt{TAG[s]}MeanGap": f"{diffP.mean():+.3f}", f"tgt{TAG[s]}SdGap": f"{diffP.std():.3f}"})
        for e in ("TWFE", "DOLS pooled", "PMG", "CCE-MG", "FMOLS-GM"):
            for bench, bt in (("sample", "S"), ("pooled", "P")):
                st = stats("core", f"{s}_T24", e, bench=bench)
                if st and "bias" in st:
                    set_macros({f"mc{TAG[s]}{ETAG[e]}Bias{bt}": f"{st['bias']:+.2f}", f"mc{TAG[s]}{ETAG[e]}Cov{bt}": f"{100 * st['cover']:.0f}"})

    # ---------------- new estimators (rev block) ----------------
    rows = []
    sc_rev = ["S1N", "S1", "S1F", "S1P", "S4"]
    for e, blk in [(x, "rev") for x in EST_R] + [("CCE-MG", "base"), ("CCE-P", "base"), ("TWFE", "base")]:
        r = [dn(e) + (" (baseline)" if blk == "base" else "")]
        for s in sc_rev:
            st = stats("core", f"{s}_T24", e, blk)
            r += [f"{st['bias']:+.3f}", f"{st['rmse']:.3f}", f"{100 * st['cover']:.0f}"] if st and "bias" in st else ["--"] * 3
        rows.append(r)
    note = (note_base + " IFE: interactive fixed effects (Bai 2009) with two factors; CupFM: continuously-updated fully modified estimator in the spirit of Bai, Kao and Ng (2009); "
            "known f: CCE with the true factors $(g_t,f_t)$ in place of the cross-sectional averages (infeasible); HPJ: half-panel jackknife bias correction.")
    h1 = [""] + ["\\multicolumn{3}{c}{%s}" % SC_LAB[s].split(":")[0] for s in sc_rev]
    (TAB / "tab_mc_newest.tex").write_text(tabular(rows, "l" + "rrr" * len(sc_rev), header=[h1, ["Estimator"] + ["Bias", "RMSE", "Cov.\\%"] * len(sc_rev)],
                                                   midrules=[len(EST_R) - 1], note=note, resize=True), encoding="utf-8")

    # ---------------- dependence on T: fixed timing vs diffusion scaled with T ----------------
    TS = [20, 24, 30, 50, 100]
    key_est = ["TWFE", "FMOLS-GM", "DOLS pooled", "PMG", "CCE-MG", "CS-DL"]
    def cellT(s, T, scaled):
        if T == 24 or not scaled:
            return ("core", f"{s}_T{T}")
        return ("tscale", f"{s}_T{T}")
    rows = []
    for s, scaled, lab in (("S1N", False, "S1N, fixed timing: bias"), ("S1", False, "S1, fixed timing: bias"), ("S1", True, "S1, timing scaled with $T$: bias"),
                           ("S1", False, "S1, fixed timing: coverage (\\%)"), ("S1", True, "S1, timing scaled with $T$: coverage (\\%)"),
                           ("S1P", True, "S1P, timing scaled with $T$: bias"), ("S3", False, "S3, fixed timing: rejection (\\%)"), ("S3", True, "S3, timing scaled with $T$: rejection (\\%)")):
        rows.append([f"\\textit{{{lab}}}"] + [""] * len(TS))
        for e in key_est:
            r = [dn(e)]
            for T in TS:
                ex, c = cellT(s, T, scaled)
                st = stats(ex, c, e)
                if st is None or "bias" not in st:
                    r.append("--")
                elif "coverage" in lab:
                    r.append(f"{100 * st['cover']:.0f}")
                elif "rejection" in lab:
                    r.append(f"{100 * st['reject0']:.0f}")
                else:
                    r.append(f"{st['bias']:+.3f}")
            rows.append(r)
    note = (f"Slope on the adoption regressor, $N=17$; {nrep:,} replications at $T=24$ and {nrep_other:,} otherwise. Fixed timing: the diffusion parameters do not depend on $T$, "
            "so a longer panel mainly adds years after adoption has levelled off. Scaled timing: the centre and the speed of diffusion are scaled by $T/24$, so that every sample "
            "covers the same part of the S-curve (identical to the fixed design at $T=24$). ``--'' = not simulated.")
    (TAB / "tab_mc_T.tex").write_text(tabular(rows, "l" + "r" * len(TS), header=[["Estimator"] + [f"$T={T}$" for T in TS]], note=note, resize=False), encoding="utf-8")
    for s, scaled, tg in (("S1", False, "Fx"), ("S1", True, "Sc"), ("S1N", False, "Fx"), ("S3", False, "Fx"), ("S3", True, "Sc"), ("S1P", True, "Sc")):
        for e in ("CCE-MG", "TWFE", "FMOLS-GM", "DOLS pooled", "PMG"):
            for T in TS:
                ex, c = cellT(s, T, scaled)
                st = stats(ex, c, e)
                if st and "bias" in st:
                    set_macros({f"tT{TAG[s]}{ETAG[e]}{tg}{TTAG[T]}": f"{st['bias']:+.2f}", f"tC{TAG[s]}{ETAG[e]}{tg}{TTAG[T]}": f"{100 * st['cover']:.0f}",
                                f"tR{TAG[s]}{ETAG[e]}{tg}{TTAG[T]}": f"{100 * st['reject0']:.0f}"})
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    for ax, (s, scaled, ttl) in zip(axs, (("S1N", False, "S1N (exogenous), fixed timing"), ("S1", False, "S1 (endogenous), fixed timing"), ("S1", True, "S1, timing scaled with $T$"))):
        for e in key_est:
            ys = []
            for T in TS:
                ex, c = cellT(s, T, scaled)
                st = stats(ex, c, e)
                ys.append(st["bias"] if st and "bias" in st else np.nan)
            ax.plot(range(len(TS)), ys, "-o", ms=2.5, lw=1.1, color=COL[e], label=e if s == "S1N" else None)
        ax.axhline(0, color=ps.DARK, lw=0.8); ax.set_xticks(range(len(TS))); ax.set_xticklabels(TS, fontsize=7); ax.set_xlabel("$T$"); ax.set_title(ttl, fontsize=8)
    axs[0].set_ylabel("Bias of the adoption slope")
    fig.legend(loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1), fontsize=7)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_mc_bias_T.pdf")

    # ---------------- dependence on N ----------------
    NS = [10, 15, 17, 25, 40]
    def cellN(s, N):
        return ("core", f"{s}_T24") if N == 17 else ("nsens", f"{s}_N{N}")
    rows = []
    small = max(abs(stats(*cellN(s_, N), e)["bias"]) for s_ in ("S1N", "S1M") for N in NS for e in key_est + ["CCE-P"])
    for s, stat_, lab in (("S1", "bias", "S1: bias"), ("S1", "cover", "S1: coverage (\\%)"), ("S3", "reject0", "S3: rejection (\\%)"),
                          ("S1P", "bias", "S1P: bias"), ("S1H", "cover", "S1H: coverage (\\%)"), ("S4", "bias", "S4: bias")):
        rows.append([f"\\textit{{{lab}}}"] + [""] * len(NS))
        for e in key_est + ["CCE-P"]:
            r = [dn(e)]
            for N in NS:
                st = stats(*cellN(s, N), e)
                r.append("--" if st is None or "bias" not in st else (f"{st['bias']:+.3f}" if stat_ == "bias" else f"{100 * st[stat_]:.0f}"))
            rows.append(r)
    note = (f"$T=24$; {nrep:,} replications at $N=17$ and {nrep_other:,} for the other values of $N$; designs as in Section~\\ref{{sec:mcdesign}} with $N$ countries. "
            f"Not shown: in S1N (exogenous regressors) and S1M (i.i.d.\\ error of one point) every bias is at most {small:.3f} in absolute value for every $N$.")
    (TAB / "tab_mc_N.tex").write_text(tabular(rows, "l" + "r" * len(NS), header=[["Estimator"] + [f"$N={N}$" for N in NS]], note=note), encoding="utf-8")
    for s in ("S1", "S3", "S1P", "S1M", "S1H", "S4", "S1N"):
        for e in ("CCE-MG", "TWFE", "DOLS pooled", "PMG", "FMOLS-GM", "CS-DL", "CCE-P"):
            for N, nt in ((10, "Nten"), (15, "Nfifteen"), (25, "Ntwentyfive"), (40, "Nforty")):
                st = stats(*cellN(s, N), e)
                if st and "bias" in st:
                    set_macros({f"nB{TAG[s]}{ETAG[e]}{nt}": f"{st['bias']:+.2f}", f"nC{TAG[s]}{ETAG[e]}{nt}": f"{100 * st['cover']:.0f}",
                                f"nR{TAG[s]}{ETAG[e]}{nt}": f"{100 * st['reject0']:.0f}"})
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8))
    for ax, (s, stat_, ttl) in zip(axs, (("S1", "bias", "S1: bias"), ("S1", "cover", "S1: coverage (%)"), ("S3", "reject0", "S3: rejection of slope = 0 (%)"))):
        for e in key_est:
            ys = []
            for N in NS:
                st = stats(*cellN(s, N), e)
                ys.append(np.nan if st is None or "bias" not in st else (st["bias"] if stat_ == "bias" else 100 * st[stat_]))
            ax.plot(range(len(NS)), ys, "-o", ms=2.5, lw=1.1, color=COL[e], label=e if s == "S1" and stat_ == "bias" else None)
        ax.set_xlabel("Number of countries $N$"); ax.set_title(ttl, fontsize=8.5)
        ax.set_xticks(range(len(NS))); ax.set_xticklabels([str(n_) for n_ in NS])
        if stat_ == "cover":
            ax.axhline(95, color=ps.DARK, lw=0.8, ls="--")
        elif stat_ == "reject0":
            ax.axhline(5, color=ps.DARK, lw=0.8, ls="--")
        else:
            ax.axhline(0, color=ps.DARK, lw=0.8)
    fig.legend(loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1), fontsize=7)
    fig.tight_layout()
    ps.save(fig, FIG / "fig_mc_N.pdf")

    # ---------------- exposure to common shocks ----------------
    rows = []
    for s, stat_ in (("S1", "bias"), ("S1", "cover"), ("S3", "reject0")):
        rows.append([f"\\textit{{{s}: {'bias' if stat_ == 'bias' else ('coverage (%)' if stat_ == 'cover' else 'rejection (%)')}}}".replace("%", "\\%")] + [""] * 5)
        for e, blk in [(x, "base") for x in key_est + ["CCE-P"]] + [("IFE", "rev"), ("CCE-MG (known f)", "rev")]:
            r = [dn(e)]
            for cell in ("a0.1", None, "a1.0", "a1.5", "f2"):
                ex, c = ("core", f"{s}_T24") if cell is None else ("expo", f"{s}_{cell}")
                st = stats(ex, c, e, blk)
                r.append("--" if st is None or "bias" not in st else (f"{st['bias']:+.3f}" if stat_ == "bias" else f"{100 * st[stat_]:.0f}"))
            rows.append(r)
    note = (f"$N=17$, $T=24$; {nrep:,} replications for the baseline exposure and {nrep_other:,} otherwise. Loadings on the common factors drawn from $U(1-a,1+a)$: $a=0.1$ (nearly homogeneous "
            "exposure, removed by year means), $a=0.5$ (baseline), $a=1.0$ and $a=1.5$ (dispersed exposure, including negative loadings); ``Strong'': baseline dispersion with the "
            "innovations of both common factors doubled.")
    (TAB / "tab_mc_expo.tex").write_text(tabular(rows, "lrrrrr", header=[["Estimator", "$a=0.1$", "$a=0.5$ (base)", "$a=1.0$", "$a=1.5$", "Strong"]], note=note, resize=True), encoding="utf-8")
    for e in ("CCE-MG", "TWFE", "DOLS pooled", "PMG", "FMOLS-GM"):
        for cell, ct in (("a0.1", "Aone"), ("a1.5", "Afifteen"), ("f2", "Fstrong")):
            st = stats("expo", f"S1_{cell}", e); st3 = stats("expo", f"S3_{cell}", e)
            if st and "bias" in st:
                set_macros({f"xB{ETAG[e]}{ct}": f"{st['bias']:+.2f}", f"xC{ETAG[e]}{ct}": f"{100 * st['cover']:.0f}"})
            if st3 and "bias" in st3:
                set_macros({f"xR{ETAG[e]}{ct}": f"{100 * st3['reject0']:.0f}"})

    # ---------------- measurement-error grid and reverse causality ----------------
    cal = json.loads((TAB / "calibration.json").read_text())
    mm = cal.get("me_matched", {})
    emp = pd.read_csv(TAB / "estimates_inet.csv").set_index("estimator")["b"]
    emp_range = emp[EMP8].max() - emp[EMP8].min()
    def pattern(exp, cell):
        a = load(exp, cell)
        if a is None:
            return None
        idx = [EST.index(e) for e in EMP8]
        b = a["base"][:, idx, 0, J]
        ok = np.isfinite(b).all(1)
        b9 = a["base"][ok][:, :, 0, J]
        b = b[ok]
        rng_ = b.max(1) - b.min(1)
        cce = b9[:, [EST.index("CCE-MG"), EST.index("CCE-P"), EST.index("CS-DL")]]
        pool = b9[:, [EST.index("TWFE"), EST.index("DOLS pooled"), EST.index("PMG")]]
        order = cce.max(1) < pool.min(1)
        full = order & (rng_ >= emp_range) & (b > 0).all(1)
        ratio = np.median(b9[:, EST.index("CCE-MG")] / b9[:, EST.index("TWFE")])
        return {"order": order.mean(), "range": (rng_ >= emp_range).mean(), "full": full.mean(), "medrange": np.median(rng_), "allpos": (b > 0).all(1).mean(),
                "ratio": ratio, "mom": np.nanmean(a["mom"], axis=0)}
    # the uncalibrated (legacy) cells enter only the macros below (comparison reported in the response to the referees), not the table
    me_lab = [("iid0.01", "i.i.d., 0.01", "iid 0.01"), ("iid0.02", "i.i.d., 0.02", "iid 0.02"), ("iid0.03", "i.i.d., 0.03", "iid 0.03"), ("iid0.05", "i.i.d., 0.05", "iid 0.05"),
              ("ar0.5_0.02", "AR(0.5), 0.02", "AR(0.5) 0.02"), ("ar0.9_0.02", "AR(0.9), 0.02", "AR(0.9) 0.02"), ("ar0.9_0.03", "AR(0.9), 0.03", "AR(0.9) 0.03"),
              ("ar0.9_0.05", "AR(0.9), 0.05", "AR(0.9) 0.05"), ("interp0.02", "Interpolated, 0.02", "interp. 0.02"), ("interp0.05", "Interpolated, 0.05", "interp. 0.05")]
    rows = []
    base_none = stats("core", "S1_T24", "CCE-MG")
    rows.append(["Calibrated, no error (S1)", "--"] + [f"{stats('core', 'S1_T24', e)['bias']:+.3f}" for e in ("CCE-MG", "CCE-P", "CS-DL", "TWFE", "DOLS pooled", "PMG")] +
                [f"{pattern('core', 'S1_T24')['ratio']:.2f}", f"{100 * pattern('core', 'S1_T24')['order']:.0f}"])
    for cell, lab, mk in me_lab:
        st = {e: stats("megrid", cell, e) for e in ("CCE-MG", "CCE-P", "CS-DL", "TWFE", "DOLS pooled", "PMG")}
        pt = pattern("megrid", cell)
        if pt is None:
            continue
        dist = f"{mm[mk]['dist']:.2f}" if mk in mm else "--"
        rows.append([lab, dist] + [f"{st[e]['bias']:+.3f}" for e in st] + [f"{pt['ratio']:.2f}", f"{100 * pt['order']:.0f}"])
    note = (f"$N=17$, $T=24$, {nrep_other:,} replications per design (S1, S1M and S1P: {nrep:,}); endogenous regressors as in S1. Error process: s.d.\\ of the error in the observed adoption share "
            "and its persistence; ``interpolated'': independent errors in survey years every four years, linearly interpolated in between. Distance: moment distance of the observed share "
            "from the data (Table~\\ref{tab:calib}); the moments of the true share are re-matched for each error process. Ratio: median of the CCE-MG/TWFE ratio of the estimates "
            f"(observed in the data: {emp['CCE-MG'] / emp['Two-way FE']:.2f}). Order: \\% of replications in which the three CCE-type estimates are all below TWFE, pooled DOLS and PMG, as in the data.")
    (TAB / "tab_mc_megrid.tex").write_text(tabular(rows, "lrrrrrrrrr", header=[["Error process", "Distance", "CCE--MG", "CCE--P", "CS--DL", "TWFE", "DOLS pooled", "PMG", "Ratio", "Order \\%"]],
                                                   midrules=[0], note=note, resize=True), encoding="utf-8")
    set_macros({f"meDist{nm}": f"{mm[k]['dist']:.2f}" for k, nm in (("iid 0.01", "IidOne"), ("iid 0.02", "IidTwo"), ("iid 0.05", "IidFive"), ("AR(0.9) 0.05", "ArFive"),
                                                                     ("AR(0.9) 0.02", "ArTwo"), ("interp. 0.02", "InterpTwo")) if k in mm})
    pt0 = pattern("core", "S1_T24")
    set_macros({"orderSOne": f"{100 * pt0['order']:.0f}", "ratioSOne": f"{pt0['ratio']:.2f}"})
    for cell, nm in (("legacy_S1M", "LegacyMe"), ("legacy_S1", "Legacy"), ("iid0.01", "IidOne"), ("iid0.02", "IidTwo"), ("iid0.05", "IidFive"), ("ar0.9_0.05", "ArFive"),
                     ("ar0.9_0.02", "ArTwo"), ("interp0.02", "InterpTwo"), ("interp0.05", "InterpFive")):
        pt = pattern("megrid", cell)
        if pt is None:
            continue
        set_macros({f"meOrder{nm}": f"{100 * pt['order']:.0f}", f"meRatio{nm}": f"{pt['ratio']:.2f}", f"meFull{nm}": f"{100 * pt['full']:.1f}",
                    f"meCce{nm}": f"{stats('megrid', cell, 'CCE-MG')['bias']:+.2f}", f"meTwfe{nm}": f"{stats('megrid', cell, 'TWFE')['bias']:+.2f}",
                    f"meDols{nm}": f"{stats('megrid', cell, 'DOLS pooled')['bias']:+.2f}", f"mePmg{nm}": f"{stats('megrid', cell, 'PMG')['bias']:+.2f}"})
    rows = []
    for cell, lab in (("kR0.25", "$\\kappa_R=0.25$"), ("kR0.5", "$\\kappa_R=0.5$"), ("kR1.0", "$\\kappa_R=1$"), ("kR0.25_rho0.85", "$\\kappa_R=0.25$, $\\rho_e=0.85$"),
                      ("kR0.5_rho0.85", "$\\kappa_R=0.5$, $\\rho_e=0.85$"), ("kR1.0_rho0.85", "$\\kappa_R=1$, $\\rho_e=0.85$")):
        st = {e: stats("rcgrid", cell, e) for e in ("TWFE", "FMOLS-GM", "DOLS pooled", "PMG", "CCE-MG", "CS-DL")}
        if any(v is None or "bias" not in v for v in st.values()):
            continue
        pt = pattern("rcgrid", cell)
        rows.append([lab] + [f"{st[e]['bias']:+.3f}" for e in st] + [f"{100 * pt['order']:.0f}"])
    note = (f"$N=17$, $T=24$, {nrep_other:,} replications ({nrep:,} for $\kappa_R=0.5$, design S1R); S1 with the adoption share responding to the lagged income disturbance, $d^*_{{it}}=\\ldots+\\kappa_R u_{{i,t-1}}$. Entries: bias of the adoption slope "
            "(true value 0.30); Order: \\% of replications with the empirical ordering.")
    (TAB / "tab_mc_rc.tex").write_text(tabular(rows, "lrrrrrrr", header=[["Feedback", "TWFE", "FMOLS--GM", "DOLS pooled", "PMG", "CCE--MG", "CS--DL", "Order \\%"]], note=note, resize=True),
                                       encoding="utf-8")
    for cell, nm in (("kR1.0", "RcOne"), ("kR1.0_rho0.85", "RcOnePers"), ("kR0.5", "RcHalf")):
        st = stats("rcgrid", cell, "CCE-MG"); st2 = stats("rcgrid", cell, "TWFE"); st3 = stats("rcgrid", cell, "DOLS pooled"); pt = pattern("rcgrid", cell)
        if st and "bias" in st:
            set_macros({f"rcCce{nm}": f"{st['bias']:+.2f}", f"rcTwfe{nm}": f"{st2['bias']:+.2f}", f"rcDols{nm}": f"{st3['bias']:+.2f}", f"rcOrder{nm}": f"{100 * pt['order']:.0f}"})

    # ---------------- strength of the loading tied to adoption (S1F) ----------------
    rows = []
    for cell, ex_, lab in (("kF0.1", "kfgrid", r"$\kappa_F=0.1$"), ("kF0.25", "kfgrid", r"$\kappa_F=0.25$"), ("S1F_T24", "core", r"$\kappa_F=0.5$ (design S1F)"), ("kF1.0", "kfgrid", r"$\kappa_F=1$")):
        st = {e: stats(ex_, cell, e) for e in ("TWFE", "FMOLS-GM", "DOLS pooled", "PMG", "CCE-MG", "CS-DL")}
        if any(v is None or "bias" not in v for v in st.values()):
            continue
        pt = pattern(ex_, cell)
        rows.append([lab] + [f"{st[e]['bias']:+.3f}" for e in st] + [f"{100 * pt['order']:.0f}", f"{100 * pt['full']:.1f}"])
        nm = {"kF0.1": "KfOne", "kF0.25": "KfQuarter", "S1F_T24": "KfHalf", "kF1.0": "KfFull"}[cell]
        set_macros({f"kfTwfe{nm}": f"{st['TWFE']['bias']:+.2f}", f"kfDols{nm}": f"{st['DOLS pooled']['bias']:+.2f}", f"kfPmg{nm}": f"{st['PMG']['bias']:+.2f}",
                    f"kfCce{nm}": f"{st['CCE-MG']['bias']:+.2f}", f"kfOrder{nm}": f"{100 * pt['order']:.0f}", f"kfFull{nm}": f"{100 * pt['full']:.1f}"})
    note = (rf"$N=17$, $T=24$, {nrep_other:,} replications ({nrep:,} for S1F); S1 with a loading $\kappa_F z_i$ of $y$ on the global trend, $z_i$ = standardised earliness of adoption. "
            r"Entries: bias of the adoption slope (true value 0.30); Order and Full as in Table~\ref{tab:mcdisp}.")
    (TAB / "tab_mc_kf.tex").write_text(tabular(rows, "lrrrrrrrr", header=[["Loading", "TWFE", "FMOLS--GM", "DOLS pooled", "PMG", "CCE--MG", "CS--DL", r"Order \%", r"Full \%"]], note=note, resize=True),
                                       encoding="utf-8")

    # ---------------- structured factorial grid ----------------
    data_m = np.array([cal["data_moments"][k] for k in ("sd_tw", "sd_cce", "sd_dd", "ac_dd")])
    def mdist(m):
        dev = np.array([(m[0] - data_m[0]) / data_m[0], (m[1] - data_m[1]) / data_m[1], (m[2] - data_m[2]) / data_m[2], m[3] - data_m[3]])
        return float(np.sqrt((dev ** 2).sum()))
    recs = []
    for el in ("none", "iid0.01", "ar0.9_0.05"):
        for kr in (0.0, 0.5):
            for het in (0.0, 1.0):
                for kf in (0.0, 0.5):
                    for rho in (0.5, 0.85):
                        cell = f"e{el}_kR{kr}_h{het}_kF{kf}_r{rho}"
                        pt = pattern("grid", cell)
                        if pt is None:
                            continue
                        recs.append({"error": el, "kR": kr, "het": het, "kF": kf, "rho": rho, "coint": 1, **{k: pt[k] for k in ("order", "range", "full", "allpos", "ratio", "medrange")},
                                     "dist": mdist(pt["mom"])})
        pt = pattern("grid", f"e{el}_S3")
        if pt is not None:
            recs.append({"error": el, "kR": np.nan, "het": np.nan, "kF": np.nan, "rho": np.nan, "coint": 0, **{k: pt[k] for k in ("order", "range", "full", "allpos", "ratio", "medrange")},
                         "dist": mdist(pt["mom"])})
    G_ = pd.DataFrame(recs)
    G_.to_csv(TAB / "mc_grid_results.csv", index=False)
    if len(G_):
        rows = []
        lab_err = {"none": "none", "iid0.01": "i.i.d.\\ 0.01", "ar0.9_0.05": "AR(0.9) 0.05"}
        co = G_[G_.coint == 1]
        for fac, levels, lab in (("error", ["none", "iid0.01", "ar0.9_0.05"], "Measurement error"), ("kR", [0.0, 0.5], "Reverse causality $\\kappa_R$"),
                                 ("het", [0.0, 1.0], "Slope heterogeneity"), ("kF", [0.0, 0.5], "Loadings tied to adoption $\\kappa_F$"), ("rho", [0.5, 0.85], "Error persistence $\\rho_e$")):
            for lv in levels:
                g = co[co[fac] == lv]
                rows.append([lab if lv == levels[0] else "", lab_err[lv] if fac == "error" else f"{lv:g}", f"{100 * g.order.mean():.0f}", f"{100 * g.range.mean():.0f}",
                             f"{100 * g.full.mean():.1f}", f"{g.ratio.mean():.2f}", f"{g.dist.mean():.2f}"])
        for _, r_ in G_[G_.coint == 0].iterrows():
            rows.append(["No cointegration (S3)" if r_.error == "none" else "", lab_err[r_.error], f"{100 * r_.order:.0f}", f"{100 * r_.range:.0f}", f"{100 * r_.full:.1f}",
                         f"{r_.ratio:.2f}", f"{r_.dist:.2f}"])
        ngrid = load("grid", "enone_kR0.0_h0.0_kF0.0_r0.5")["base"].shape[0]
        d_norc = co[co.kR == 0].dist.mean()
        d_rc_nokf, d_rc_kf = co[(co.kR == 0.5) & (co.kF == 0)].dist.mean(), co[(co.kR == 0.5) & (co.kF == 0.5)].dist.mean()
        note = (f"Structured factorial grid ($3\\times2\\times2\\times2\\times2=48$ cointegrated designs plus S3 with each error process), $N=17$, $T=24$, {ngrid:,} replications per cell. "
                "For each level of a factor the entries average over all cells with that level (marginal means). Order: \\% of replications with the empirical ordering; Range: "
                "\\% with a range across the eight long-run estimators at least as large as in the data; Full: range, all eight estimates positive and the ordering together; Ratio: "
                f"median CCE-MG/TWFE ratio (data {emp['CCE-MG'] / emp['Two-way FE']:.2f}); Distance: moment distance of the simulated adoption share from the data (sd$_{{tw}}$, sd$_{{cce}}$, sd$_\\Delta$, ac$_\\Delta$). "
                "The adoption process and the measurement-error processes are those matched to the moments of the data without feedback (Table~\\ref{tab:calib}); the cells with feedback "
                f"($\\kappa_R=0.5$) are not re-matched. Without feedback the mean distance is {d_norc:.2f}; feedback raises it to {d_rc_nokf:.2f} with $\\kappa_F=0$ and to {d_rc_kf:.2f} with "
                "$\\kappa_F=0.5$, because the lagged disturbance $u_{i,t-1}$ that feeds back into adoption then contains the non-stationary global trend $\\kappa_F z_i g_{t-1}$.")
        (TAB / "tab_mc_grid.tex").write_text(tabular(rows, "llrrrrr", header=[["Factor", "Level", "Order \\%", "Range \\%", "Full \\%", "Ratio", "Distance"]],
                                                     midrules=[2, 4, 6, 8, 10], note=note, resize=True), encoding="utf-8")
        top = co.sort_values("full", ascending=False).head(8)
        rows = [[lab_err[r_.error], f"{r_.kR:g}", f"{r_.het:g}", f"{r_.kF:g}", f"{r_.rho:g}", f"{100 * r_.order:.0f}", f"{100 * r_.range:.0f}", f"{100 * r_.full:.1f}", f"{r_.dist:.2f}"]
                for _, r_ in top.iterrows()]
        note = "The eight cells of the structured factorial grid with the highest probability of the full empirical pattern. Columns as in Table~\\ref{tab:mcgrid}."
        (TAB / "tab_mc_grid_top.tex").write_text(tabular(rows, "lrrrrrrrr", header=[["Error", "$\\kappa_R$", "Het.", "$\\kappa_F$", "$\\rho_e$", "Order \\%", "Range \\%", "Full \\%", "Distance"]],
                                                         note=note, resize=True), encoding="utf-8")
        mfac = lambda fac, lv, col: co[co[fac] == lv][col].mean()
        set_macros({"gridFullMax": f"{100 * co.full.max():.1f}", "gridOrderMax": f"{100 * co.order.max():.0f}",
                    "gridFullNone": f"{100 * mfac('error', 'none', 'full'):.1f}", "gridFullIid": f"{100 * mfac('error', 'iid0.01', 'full'):.1f}", "gridFullAr": f"{100 * mfac('error', 'ar0.9_0.05', 'full'):.1f}",
                    "gridOrderNone": f"{100 * mfac('error', 'none', 'order'):.0f}", "gridOrderIid": f"{100 * mfac('error', 'iid0.01', 'order'):.0f}", "gridOrderAr": f"{100 * mfac('error', 'ar0.9_0.05', 'order'):.0f}",
                    "gridFullRcNo": f"{100 * mfac('kR', 0.0, 'full'):.1f}", "gridFullRcYes": f"{100 * mfac('kR', 0.5, 'full'):.1f}",
                    "gridFullHetNo": f"{100 * mfac('het', 0.0, 'full'):.1f}", "gridFullHetYes": f"{100 * mfac('het', 1.0, 'full'):.1f}",
                    "gridFullKfNo": f"{100 * mfac('kF', 0.0, 'full'):.1f}", "gridFullKfYes": f"{100 * mfac('kF', 0.5, 'full'):.1f}",
                    "gridFullRhoLo": f"{100 * mfac('rho', 0.5, 'full'):.1f}", "gridFullRhoHi": f"{100 * mfac('rho', 0.85, 'full'):.1f}",
                    "gridRangeRhoLo": f"{100 * mfac('rho', 0.5, 'range'):.0f}", "gridRangeRhoHi": f"{100 * mfac('rho', 0.85, 'range'):.0f}",
                    "gridTopError": lab_err[top.iloc[0].error], "gridTopFull": f"{100 * top.iloc[0].full:.1f}"})
        s3n = G_[(G_.coint == 0) & (G_.error == "none")]
        if len(s3n):
            set_macros({"gridFullSthree": f"{100 * s3n.full.iloc[0]:.1f}", "gridRangeSthree": f"{100 * s3n.range.iloc[0]:.0f}"})

    # ---------------- dispersion across estimators and the estimator search ----------------
    rows = []
    for s in CORE:
        a = load("core", f"{s}_T24")
        if a is None:
            continue
        pt = pattern("core", f"{s}_T24")
        b9, s9 = a["base"][:, :, 0, J], a["base"][:, :, 1, J]
        t9 = b9 / s9
        ok = np.isfinite(t9).all(1)
        t9 = t9[ok]
        idx8 = [EST.index(e) for e in EMP8]
        sigpos = t9[:, idx8] > 1.96
        mixed = sigpos.any(1) & ~sigpos.all(1)
        signdis = (b9[ok][:, idx8] > 0).any(1) & (b9[ok][:, idx8] < 0).any(1)
        best9 = (t9 > 1.96).any(1)
        nopmg = [i for i in range(9) if EST[i] != "PMG"]
        nopm_mg = [i for i in range(9) if EST[i] not in ("PMG", "MG")]
        best8 = (t9[:, nopmg] > 1.96).any(1)
        best7 = (t9[:, nopm_mg] > 1.96).any(1)
        rows.append([SC_LAB[s], f"{pt['medrange']:.2f}", f"{100 * pt['range']:.0f}", f"{100 * mixed.mean():.0f}", f"{100 * signdis.mean():.0f}", f"{100 * pt['order']:.0f}",
                     f"{100 * pt['full']:.1f}", f"{100 * best9.mean():.0f}", f"{100 * best8.mean():.0f}", f"{100 * best7.mean():.0f}"])
        set_macros({f"dispMed{TAG[s]}": f"{pt['medrange']:.2f}", f"dispP{TAG[s]}": f"{100 * pt['range']:.0f}", f"mixedP{TAG[s]}": f"{100 * mixed.mean():.0f}",
                    f"signP{TAG[s]}": f"{100 * signdis.mean():.0f}", f"orderP{TAG[s]}": f"{100 * pt['order']:.0f}", f"fullP{TAG[s]}": f"{100 * pt['full']:.1f}",
                    f"pickP{TAG[s]}": f"{100 * best9.mean():.0f}", f"pickNoPmgP{TAG[s]}": f"{100 * best8.mean():.0f}", f"pickNoPmgMgP{TAG[s]}": f"{100 * best7.mean():.0f}",
                    f"allposP{TAG[s]}": f"{100 * pt['allpos']:.0f}"})
    note = (f"$N=17$, $T=24$, {nrep:,} replications. Entries except the first are percentages of replications. Range = maximum minus minimum of the adoption slope across the eight "
            f"long-run estimators of Table~\\ref{{tab:longrun}} (empirical range {emp_range:.2f}); P(range) = range at least as large as in the data. Mixed = at least one of the eight is "
            "significantly positive and at least one is not; Sign = estimates of both signs; Order = the three CCE-type estimates below TWFE, pooled DOLS and PMG; Full = range, "
            "all eight positive and the ordering together. Search: at least one estimator in the set is significantly positive ($t>1.96$: a two-sided 5\\% test that rejects with a "
            "positive estimate, i.e.\\ the upper tail of a one-sided 2.5\\% test), over all nine estimators (9), without PMG (8), and without PMG and MG (7).")
    (TAB / "tab_mc_dispersion.tex").write_text(tabular(rows, "lrrrrrrrrr", header=[["Design", "Median range", "P(range)", "Mixed", "Sign", "Order", "Full", "Search (9)", "Search (8)", "Search (7)"]],
                                                       note=note, resize=True), encoding="utf-8")
    set_macros({"empRange": f"{emp_range:.2f}", "empMax": f"{emp[EMP8].max():.3f}", "empMin": f"{emp[EMP8].min():.3f}", "empMaxPct": f"{100 * 0.1 * emp[EMP8].max():.1f}"})
    # per-estimator positive rejection under S3 and a joint (max-t) critical value that accounts for dependence across estimators
    a3 = load("core", "S3_T24")
    t9 = a3["base"][:, :, 0, J] / a3["base"][:, :, 1, J]
    ok = np.isfinite(t9).all(1)
    t9 = t9[ok]
    C = np.corrcoef(t9.T)
    iu = np.triu_indices(9, 1)
    cv9 = np.quantile(t9.max(1), 0.95)
    nopmg = [i for i in range(9) if EST[i] != "PMG"]
    cv8 = np.quantile(t9[:, nopmg].max(1), 0.95)
    rows = [[dn(e), f"{100 * (t9[:, i] > 1.96).mean():.1f}", f"{100 * (np.abs(t9[:, i]) > 1.96).mean():.1f}"] for i, e in enumerate(EST)]
    rows.append(["Search over all nine", f"{100 * (t9 > 1.96).any(1).mean():.1f}", f"{100 * (np.abs(t9) > 1.96).any(1).mean():.1f}"])
    rows.append(["Search without PMG", f"{100 * (t9[:, nopmg] > 1.96).any(1).mean():.1f}", f"{100 * (np.abs(t9[:, nopmg]) > 1.96).any(1).mean():.1f}"])
    pw = {}
    for s in ("S1", "S1H", "S2H", "S4", "S1P"):
        a = load("core", f"{s}_T24")
        tt = a["base"][:, :, 0, J] / a["base"][:, :, 1, J]
        tt = tt[np.isfinite(tt).all(1)]
        pw[s] = (tt.max(1) > cv9).mean()
    note = (f"S3 (no cointegration), $N=17$, $T=24$, {ok.sum():,} replications with all nine estimators available. Positive: share (\\%) with $t>1.96$; two-sided: share with $|t|>1.96$. "
            f"The $t$-statistics are strongly dependent across estimators (mean pairwise correlation {C[iu].mean():.2f}), so the search rate is far below the 1-(0.975)$^9$ that independence "
            f"would imply, but far above the single-test rate. A joint one-sided (single-step max-$t$) critical value, the 95\\% quantile of $\\max_j t_j$ in S3 (the largest of the signed "
            f"$t$-statistics, not of their absolute values), controls the probability of at least one significantly positive estimate at 5\\%: it is "
            f"{cv9:.2f} for the nine estimators ({cv8:.2f} without PMG); the stepwise procedure of Romano and Wolf (2005) refines this idea.")
    (TAB / "tab_mc_search.tex").write_text(tabular(rows, "lrr", header=[["Estimator / rule", "Positive \\%", "Two-sided \\%"]], midrules=[8], note=note), encoding="utf-8")
    set_macros({"searchCorr": f"{C[iu].mean():.2f}", "maxtCv": f"{cv9:.2f}", "maxtCvNoPmg": f"{cv8:.2f}", "pickTwoSidedSc": f"{100 * (np.abs(t9) > 1.96).any(1).mean():.0f}",
                "maxtPowSOne": f"{100 * pw['S1']:.0f}", "maxtPowSOneH": f"{100 * pw['S1H']:.0f}", "maxtPowSFour": f"{100 * pw['S4']:.0f}", "maxtPowSTwoH": f"{100 * pw['S2H']:.0f}",
                **{f"posRej{ETAG[e]}Sc": f"{100 * (t9[:, i] > 1.96).mean():.0f}" for i, e in enumerate(EST)}})

    # ---------------- numerical reliability: success rates and PMG diagnostics ----------------
    rows, rows_p = [], []
    for s in CORE:
        a = load("core", f"{s}_T24")
        if a is None:
            continue
        okb = np.isfinite(a["base"][:, :, 0, J]) & np.isfinite(a["base"][:, :, 1, J]) & (a["base"][:, :, 1, J] > 0)
        r = [SC_LAB[s].split(":")[0]] + [f"{100 * okb[:, i].mean():.1f}" for i in range(9)]
        if "rev" in a:
            okr = np.isfinite(a["rev"][:, :, 0, J]) & np.isfinite(a["rev"][:, :, 1, J])
            r += [f"{100 * okr[:, i].mean():.1f}" for i in range(2)]
        rows.append(r)
        d = a["pmg"]
        mult = d[:, 2] > 1
        rows_p.append([SC_LAB[s], f"{100 * np.nanmean(d[:, 0]):.1f}", f"{np.nanmean(d[:, 1]):.1f}", f"{100 * np.nanmean(mult):.0f}", f"{100 * np.nanmean(d[:, 3]):.0f}",
                       f"{np.nanmedian(d[d[:, 3] == 1, 4]):.1f}" if (d[:, 3] == 1).any() else "--", f"{np.nanmean(d[:, 6]):.1f}"])
        set_macros({f"pmgFail{TAG[s]}": f"{100 * np.nanmean(d[:, 0]):.1f}", f"pmgMulti{TAG[s]}": f"{100 * np.nanmean(mult):.0f}", f"pmgMat{TAG[s]}": f"{100 * np.nanmean(d[:, 3]):.0f}",
                    f"pmgMatLr{TAG[s]}": f"{np.nanmedian(d[d[:, 3] == 1, 4]):.1f}" if (d[:, 3] == 1).any() else "NA", f"pmgPhiPos{TAG[s]}": f"{np.nanmean(d[:, 6]):.1f}"})
    note = (f"Percentage of the {nrep:,} replications ($N=17$, $T=24$) in which the estimator returned finite estimates and standard errors (PMG: at least one of six starting values reached a point "
            "satisfying the first- and second-order conditions). Performance statistics in the other tables are computed over these replications.")
    (TAB / "tab_mc_success.tex").write_text(tabular(rows, "l" + "r" * (len(rows[0]) - 1), header=[["Design"] + [dn(e) for e in EST] + ["IFE", "CupFM"][:len(rows[0]) - 10]], note=note, resize=True),
                                            encoding="utf-8")
    note = (f"PMG in the simulations ($N=17$, $T=24$, {nrep:,} replications, six starting values). Failed: no start reaches a point that satisfies the first-order (largest absolute gradient "
            "below $10^{-3}$) and second-order (positive-definite Hessian) conditions; Converged: mean number of the six runs that do; Multiple: more than one distinct maximum; "
            "Material: a maximum whose long-run slopes differ from those of the best by more than 0.1; LR: median likelihood-ratio distance between the best and that maximum; "
            "$\\#\\phi_i\\ge0$: mean number of countries with a non-negative adjustment coefficient at the reported maximum.")
    (TAB / "tab_mc_pmgdiag.tex").write_text(tabular(rows_p, "lrrrrrr", header=[["Design", "Failed \\%", "Converged", "Multiple \\%", "Material \\%", "LR", "$\\#\\phi_i\\ge0$"]],
                                                    note=note, resize=True), encoding="utf-8")

    # ---------------- dynamic augmentations (T = 30) ----------------
    rows = []
    for e in EST_X:
        r = [dn(e)]
        for s in ("S1N", "S1", "S4"):
            st = stats("core", f"{s}_T30", e, "extra")
            r += [f"{st['bias']:+.3f}", f"{st['rmse']:.3f}", f"{100 * st['cover']:.0f}"] if st and "bias" in st else ["--"] * 3
        rows.append(r)
    for e in ["CCE-MG", "CS-DL", "DOLS-GM"]:
        r = [dn(e) + " (baseline)"]
        for s in ("S1N", "S1", "S4"):
            st = stats("core", f"{s}_T30", e)
            r += [f"{st['bias']:+.3f}", f"{st['rmse']:.3f}", f"{100 * st['cover']:.0f}"] if st and "bias" in st else ["--"] * 3
        rows.append(r)
    note = (f"$N=17$, $T=30$, {nrep_other:,} replications; true value 0.30. L1/L2 = one / two lags of the cross-sectional averages; DOLS--GM (1,1) = one lead and one lag of the differenced regressors.")
    (TAB / "tab_mc_extra.tex").write_text(tabular(rows, "lrrrrrrrrr", header=[[""] + ["\\multicolumn{3}{c}{S1N}", "\\multicolumn{3}{c}{S1}", "\\multicolumn{3}{c}{S4}"],
                                                                         ["Estimator"] + ["Bias", "RMSE", "Cov.\\%"] * 3], midrules=[3], note=note, resize=True), encoding="utf-8")
    for e, key in [("CCE-MG L1", "CceLone"), ("CCE-MG L2", "CceLtwo"), ("DOLS-GM (1,1)", "DolsgmFull")]:
        for s_, tag in [("S1", "Sa"), ("S4", "Sq")]:
            st = stats("core", f"{s_}_T30", e, "extra")
            if st and "bias" in st:
                set_macros({f"mcx{tag}{key}Bias": f"{st['bias']:+.2f}", f"mcx{tag}{key}Rmse": f"{st['rmse']:.2f}", f"mcx{tag}{key}Cov": f"{100 * st['cover']:.0f}"})
    for e, key in [("CCE-MG", "Cce"), ("DOLS-GM", "Dolsgm")]:
        st = stats("core", "S1_T30", e)
        if st and "bias" in st:
            set_macros({f"mcxSa{key}BaseBias": f"{st['bias']:+.2f}", f"mcxSa{key}BaseRmse": f"{st['rmse']:.2f}"})

    # ---------------- figures ----------------
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, s in zip(axs, ["S1", "S3"]):
        a = load("core", f"{s}_T24")
        data = [a["base"][:, EST.index(e), 0, J] for e in EST]
        data = [np.clip(d[np.isfinite(d)], -1.5, 1.5) for d in data]
        bp = ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6)
        for patch, e in zip(bp["boxes"], EST):
            patch.set_facecolor(COL[e]); patch.set_alpha(0.6)
        ax.axvline(0.0 if s == "S3" else 0.30, color=ps.DARK, lw=1.0)
        ax.set_yticks(range(1, len(EST) + 1)); ax.set_yticklabels(EST, fontsize=7)
        ax.set_title(SC_LAB[s], fontsize=8); ax.set_xlabel("Estimated slope (clipped at $\\pm1.5$)")
    ps.save(fig, FIG / "fig_mc_dist_T24.pdf")

    sc_plot = ["S1", "S1H", "S1F", "S1M", "S1P", "S1R", "S4"]
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    XL = (-0.40, 0.75)
    outside = []
    for k_, e in enumerate(EST):
        xs = np.array([stats("core", f"{s_}_T24", e)["bias"] for s_ in sc_plot])
        ys = np.arange(len(sc_plot)) + (k_ - 4) * 0.045            # small vertical jitter so that coinciding points stay visible
        inside = (xs >= XL[0]) & (xs <= XL[1])
        ax.plot(xs[inside], ys[inside], "o", color=COL[e], ms=4.5, label=e)
        # points beyond the axis: an arrow at the edge of the axis with the value, and a list for the caption
        for x_, y_, s_ in zip(xs, ys, sc_plot):
            if np.isfinite(x_) and not XL[0] <= x_ <= XL[1]:
                left = x_ < XL[0]
                xe = XL[0] + 0.01 if left else XL[1] - 0.01
                ax.plot(xe, y_, "<" if left else ">", color=COL[e], ms=5.5)
                ax.annotate(f"{e} " + f"{x_:+.2f}".replace("-", "−"), (xe, y_), xytext=(6 if left else -6, 0), textcoords="offset points",
                            ha="left" if left else "right", va="center", fontsize=6.5, color=ps.DARK)
                outside.append(f"{e} in {s_} (mean bias ${x_:+.2f}$)")
    ax.axvline(0, color=ps.DARK, lw=0.8)
    ax.set_yticks(range(len(sc_plot))); ax.set_yticklabels([SC_LAB[s_] for s_ in sc_plot], fontsize=7.5)
    ax.set_xlim(*XL)
    ax.set_xlabel("Bias of the adoption slope at $T=24$ (true mean slope 0.30)")
    ax.invert_yaxis()
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=6.8, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    ps.save(fig, FIG / "fig_mc_hetero.pdf")
    set_macros({"mcHetOutside": "; ".join(outside) if outside else "none"})

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    cols = {"S1N": ps.GREEN, "S1": ps.BLUE, "S2H": ps.GREY, "S3": ps.ORANGE}
    for s in ["S1N", "S1", "S2H", "S3"]:
        a = load("core", f"{s}_T24")
        idx = [EST.index(e) for e in EMP8]
        b = a["base"][:, idx, 0, J]; b = b[np.isfinite(b).all(1)]
        ax.hist(np.clip(b.max(1) - b.min(1), 0, 2.0), bins=np.linspace(0, 2.0, 41), alpha=0.45, color=cols[s], label=SC_LAB[s].split(":")[0], density=True)
    ax.axvline(emp_range, color=ps.RED, lw=1.6, label=f"Empirical range ({emp_range:.2f})")
    ax.set_xlabel("Range of the adoption slope across eight estimators"); ax.set_ylabel("Density"); ax.legend(fontsize=7)
    ps.save(fig, FIG / "fig_mc_dispersion.pdf")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for e in EST:
        axs[0].plot(range(len(TS)), [100 * stats("core", f"S3_T{T}", e)["reject0"] for T in TS], "-o", ms=3, lw=1.2, color=COL[e], label=e)
        axs[1].plot(range(len(TS)), [100 * stats("core", f"S1_T{T}", e)["cover"] for T in TS], "-o", ms=3, lw=1.2, color=COL[e])
    axs[0].axhline(5, color=ps.DARK, lw=0.8, ls="--"); axs[1].axhline(95, color=ps.DARK, lw=0.8, ls="--")
    for ax, ttl, yl in [(axs[0], "(a) S3, no cointegration: spurious rejections", "Rejection rate of H$_0$: slope = 0 (%)"),
                        (axs[1], "(b) S1, endogenous regressors: 95% coverage", "Coverage (%)")]:
        ax.set_xticks(range(len(TS))); ax.set_xticklabels(TS); ax.set_xlabel("$T$ (fixed timing)"); ax.set_title(ttl, fontsize=8.5); ax.set_ylabel(yl)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout()
    ps.save(fig, FIG / "fig_mc_size_cover.pdf")
    print("summary done; empirical range", round(emp_range, 3))
    out = {s: pd.DataFrame({e: stats("core", f"{s}_T24", e) for e in EST}).T[["bias", "rmse", "cover", "reject0"]] for s in CORE if load("core", f"{s}_T24") is not None}
    print(pd.concat(out, axis=1).round(3).to_string())


if __name__ == "__main__":
    main()
