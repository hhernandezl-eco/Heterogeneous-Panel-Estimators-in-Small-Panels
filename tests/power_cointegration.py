"""Size and power of the panel cointegration tests, and power of CIPS against a bounded diffusion path, at the dimensions
of the application (N = 17, T = 24), using the data-generating processes of the Monte-Carlo study (code/lib/dgp.py).

Null designs (no cointegration):
  S3        global I(1) trend and stationary factor, loadings U(0.5, 1.5) (baseline)
  S3-exp    strong and dispersed exposure: loadings U(-0.5, 2.5), factor innovations doubled
  S3-pers   persistent common shock: the stationary factor has AR coefficient 0.95
  S3-mix    bounded diffusion with a stationary investment ratio and integrated other controls
Cointegrated designs: S1, S1U, S1L, S2, S1H, S2H, S1F, S1M, S1P, S1R, S4 and S1-mix (stationary investment ratio).

For each replication the p-values are stored, so that the table reports (i) rejection frequencies at the nominal 5% level
and (ii) size-adjusted power, i.e. the rejection frequency when the critical value is the 5% quantile of the p-values
under the baseline null S3 (power compared at the same actual size).  Pedroni-type p-values use two calibrations:
independent random walks (as in the original submission) and a dependence-robust null with common stochastic and
persistent factors (econ.pedroni_adf(null='factor')).  CIPS rejection frequencies for the adoption share measure how
often a panel unit-root test detects that a bounded, trend-stationary diffusion path is not I(1).

Usage: python tests/power_cointegration.py [R] [B]    (R replications per design, B bootstrap draws for Westerlund;
       p-values cached in output/mc_r1/power_pvalues.npz)
       python tests/power_cointegration.py summarize   (tables and macros from the cache)
Output: output/tables/tab_power.tex, tab_power_cips.tex, power_cointegration.csv, macros
"""
import sys, os, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from lib import econ as E
from lib import dgp as G
from lib.util import tabular, set_macros
from config import TAB, SEED

T = 24
TESTS = ["Kao", "Ped. group", "Ped. panel", "Ped. group (dep.)", "Ped. panel (dep.)", "West. Gt", "West. Pt"]
NULLS = [("S3", "No cointegration, baseline (S3)", G.scenario("S3")),
         ("S3-exp", "No cointegration, strong and dispersed exposure", G.scenario("S3", load_spread=1.5, fscale=2.0)),
         ("S3-pers", "No cointegration, persistent common shock ($\\rho_f=0.95$)", G.scenario("S3", rho_f=0.95)),
         ("S3-mix", "No cointegration, stationary investment ratio", G.scenario("S3", stationary_controls=True))]
ALTS = [("S1", "S1: cointegration, $\\rho_e=0.5$", G.scenario("S1")),
        ("S1U", "S1U: unbounded I(1) adoption", G.scenario("S1U")),
        ("S1L", "S1L: bounded adoption, stochastic index", G.scenario("S1L")),
        ("S1-mix", "S1 with a stationary investment ratio", G.scenario("S1", stationary_controls=True)),
        ("S2", "S2: $\\rho_e=0.85$", G.scenario("S2")),
        ("S1H", "S1H: heterogeneous slopes", G.scenario("S1H")),
        ("S2H", "S2H: heterogeneous slopes, $\\rho_e=0.85$", G.scenario("S2H")),
        ("S1F", "S1F: loadings tied to adoption", G.scenario("S1F")),
        ("S1M", "S1M: i.i.d. error in adoption", G.scenario("S1M")),
        ("S1P", "S1P: persistent error in adoption", G.scenario("S1P")),
        ("S1R", "S1R: reverse causality", G.scenario("S1R")),
        ("S4", "S4: S1H + S1F + S1P", G.scenario("S4"))]
DESIGNS = NULLS + ALTS


def one(args):
    tag, spec, r, B = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 99, r, T]))
    Y, X = G.simulate(rng, T, spec)
    Yd, Xd = E.csd_demean(Y), E.csd_demean(X)
    k = E.kao_adf(Y, X, p=1)["p"]
    pe = E.pedroni_adf(Y, X, p=0, R=1000)
    pf = E.pedroni_adf(Y, X, p=0, R=1000, null="factor")
    we = E.westerlund(Yd, Xd, p=0, B=B, seed=r)
    d = X[:, :, G.J]
    c0 = E.cips_test(d, p=0)["p"]
    c1 = E.cips_test(d, p=1)["p"]
    c1t = E.cips_test(d, p=1, trend=True)["p"]
    return [k, pe["p_group"], pe["p_panel"], pf["p_group"], pf["p_panel"], we["p_Gt"], we["p_Pt"], c0, c1, c1t]


CACHE = Path(__file__).resolve().parents[1] / "output" / "mc_r1" / "power_pvalues.npz"


def main(R=500, B=99, summarize_only=False):
    t0 = time.time()
    if summarize_only:
        z = np.load(CACHE)
        P = {tag: z[tag] for tag, _, _ in DESIGNS}
        R, B = int(z["R"]), int(z["B"])
    else:
        P = {}
        with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
            for tag, lab, spec in DESIGNS:
                P[tag] = np.array(pool.map(one, [(tag, spec, r, B) for r in range(R)]), float)
                print(tag, np.round((P[tag] < 0.05).mean(0), 2), f"({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(CACHE, R=R, B=B, **P)
    recs = []
    for tag, lab, _ in DESIGNS:
        for j, nm in enumerate(TESTS + ["CIPS(0)", "CIPS(1)", "CIPS(1), trend"]):
            recs.append({"design": tag, "test": nm, "rej05": (P[tag][:, j] < 0.05).mean()})
    pd.DataFrame(recs).to_csv(TAB / "power_cointegration.csv", index=False)
    q05 = np.quantile(P["S3"][:, :len(TESTS)], 0.05, axis=0)            # size-adjusting critical p-values (baseline null)
    rows = []
    for tag, lab, _ in NULLS:
        rows.append([lab] + [f"{v:.2f}" for v in (P[tag][:, :len(TESTS)] < 0.05).mean(0)])
    rows.append(["\\textit{Power at the nominal 5\\% level}"] + [""] * len(TESTS))
    for tag, lab, _ in ALTS:
        rows.append([lab] + [f"{v:.2f}" for v in (P[tag][:, :len(TESTS)] < 0.05).mean(0)])
    rows.append(["\\textit{Size-adjusted power (5\\% actual size under S3)}"] + [""] * len(TESTS))
    for tag, lab, _ in ALTS:
        rows.append([lab] + [f"{v:.2f}" for v in (P[tag][:, :len(TESTS)] <= q05).mean(0)])
    note = (f"Rejection frequencies over {R} replications, $N=17$, $T={T}$, $K=4$; designs as in the Monte-Carlo study (Section~\\ref{{sec:mcdesign}}). "
            "First block: empirical size under four null designs without cointegration (nominal 5\\%). Second block: rejection frequencies at the nominal 5\\% level. "
            "Third block: size-adjusted power, using as critical value the 5\\% quantile of each test's $p$-values under the baseline null S3, so that all tests are compared at the same actual size. "
            "Ped.: Pedroni-type group-mean and panel ADF tests with $p$-values from independent random walks; (dep.): $p$-values from a null with common stochastic and persistent factors and "
            f"heterogeneous loadings. West.: Westerlund (2007) tests with bootstrap $p$-values ({B} draws). An empirical rejection frequency above 5\\% under a null design is over-rejection, "
            "not evidence of cointegration.")
    (TAB / "tab_power.tex").write_text(tabular(rows, "l" + "c" * len(TESTS), header=[["Design"] + TESTS], midrules=[len(NULLS) - 1, len(NULLS) + len(ALTS)],
                                               note=note, resize=True), encoding="utf-8")
    rows = []
    for tag, lab, _ in DESIGNS:
        rows.append([lab] + [f"{v:.2f}" for v in (P[tag][:, len(TESTS):] < 0.05).mean(0)])
    note = (f"Rejection frequencies of the CIPS test of a unit root in the simulated adoption share (nominal 5\\%, critical values simulated for $N=17$, $T={T}$), {R} replications. "
            "In every design except S1U the share is bounded and, except S1L, trend-stationary (a logistic transition plus stationary deviations), so a rejection is the correct decision; "
            "low rejection frequencies mean that CIPS cannot distinguish such a path from a unit root at this sample size.")
    (TAB / "tab_power_cips.tex").write_text(tabular(rows, "lccc", header=[["Design", "CIPS(0)", "CIPS(1)", "CIPS(1), trend"]], midrules=[len(NULLS) - 1], note=note, resize=True),
                                            encoding="utf-8")
    rej = lambda tag, j: f"{100 * (P[tag][:, j] < 0.05).mean():.0f}"
    sadj = lambda tag, j: f"{100 * (P[tag][:, j] <= q05[j]).mean():.0f}"
    set_macros({"sizeKao": rej("S3", 0), "sizePedG": rej("S3", 1), "sizePedP": rej("S3", 2), "sizePedGdep": rej("S3", 3), "sizePedPdep": rej("S3", 4),
                "sizeWestGt": rej("S3", 5), "sizeWestPt": rej("S3", 6),
                "sizeExpPedG": rej("S3-exp", 1), "sizeExpPedGdep": rej("S3-exp", 3), "sizeExpWestGt": rej("S3-exp", 5), "sizeExpKao": rej("S3-exp", 0),
                "sizeExpPedP": rej("S3-exp", 2), "sizeExpPedPdep": rej("S3-exp", 4), "sizePersPedP": rej("S3-pers", 2), "sizeMixKao": rej("S3-mix", 0), "sizeMixWestPt": rej("S3-mix", 6),
                "sizePersPedG": rej("S3-pers", 1), "sizePersPedGdep": rej("S3-pers", 3), "sizePersWestGt": rej("S3-pers", 5), "sizePersKao": rej("S3-pers", 0),
                "sizeMixPedG": rej("S3-mix", 1), "sizeMixWestGt": rej("S3-mix", 5),
                "powSOneWestGtAdj": sadj("S1", 5), "powSOneWestGt": rej("S1", 5), "powSOnePedGAdj": sadj("S1", 1), "powSOnePedG": rej("S1", 1),
                "powSTwoWestGtAdj": sadj("S2", 5), "powSTwoWestGt": rej("S2", 5), "powSTwoPedG": rej("S2", 1), "powSTwoPedGAdj": sadj("S2", 1),
                "powSOneHWestGtAdj": sadj("S1H", 5), "powSOneHPedGAdj": sadj("S1H", 1), "powSOneHKao": rej("S1H", 0),
                "powSTwoHWestGtAdj": sadj("S2H", 5), "powSTwoHPedGAdj": sadj("S2H", 1), "powSFourWestGtAdj": sadj("S4", 5), "powSFourPedGAdj": sadj("S4", 1),
                "cipsRejSOne": rej("S1", len(TESTS) + 1), "cipsRejSOneZero": rej("S1", len(TESTS)), "cipsRejSOneTrend": rej("S1", len(TESTS) + 2),
                "cipsRejSOneU": rej("S1U", len(TESTS) + 1), "cipsRejSOneL": rej("S1L", len(TESTS) + 1)})
    print("done")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        main(summarize_only=True)
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 500, int(sys.argv[2]) if len(sys.argv) > 2 else 99)
