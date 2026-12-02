"""Step 10 - Monte-Carlo study of long-run panel estimators in small regional macro panels (revised design).

The data-generating processes are defined in lib/dgp.py (see its docstring); the adoption process and the measurement-
error designs are calibrated to the data by 12_calibration.py, which must be run first.

Experiments (each cell = scenario x T x N; replications are keyed by (replication, T, N) so that all scenarios use
common random numbers):
  core     14 named scenarios (S1N, S1, S1U, S1L, S2, S3, S1H, S2H, S1C, S1F, S1M, S1P, S1R, S4), N = 17,
           T in {20, 24, 30, 50} (and T = 100 for S1N, S1, S1U, S1L, S3); 2,000 replications at T = 24, 1,000 otherwise
  nsens    N in {10, 15, 25, 40} at T = 24 for S1N, S1, S3, S1H, S1M, S1P, S4 (base block)
  tscale   diffusion timing and speed scaled with T (S1N, S1, S3, S1P; T in {20, 30, 50, 100})
  expo     strength and dispersion of the exposure to the common factors (S1 and S3)
  megrid   size, persistence and type of the measurement error (moment-matched), plus the design of the original submission
  rcgrid   strength of the reverse-causality feedback
  kfgrid   strength of the global-trend loading tied to adoption timing (S1F with kappa_F in {0.1, 0.25, 1})
  grid     pre-specified factorial grid: error {none, i.i.d. 0.01, AR(0.9) 0.05} x feedback {0, 0.5} x heterogeneity {0, 1}
           x loadings tied to adoption {0, 0.5} x error persistence rho_e {0.5, 0.85}, plus S3 with the three error designs (500 replications per cell)

Blocks stored for every replication (output/mc_r1/<experiment>__<cell>.npz):
  base   (M, 9, 2, K)  TWFE, FMOLS-GM, DOLS pooled, DOLS-GM (0,0), PMG, MG, CCE-MG, CCE-P, CS-DL       (estimate, s.e.)
  extra  (M, 4, 2, K)  CCE-MG L1, CCE-MG L2, CS-DL L1, DOLS-GM (1,1)                       (core S1N, S1, S4 at T = 30)
  rev    (M, 6, 2, K)  IFE, CupFM, CCE-MG known factors, CCE-P known factors, HPJ CCE-MG, HPJ CCE-P
                       (core at T = 24; also T = 50 for S1N, S1, S1U, S1L, S3; expo)
  pmg    (M, 9)        PMG diagnostics: failed, n_conv, n_modes, material, lr_material, dtheta_material, n_phi_pos, phi_min, grad
  info   (M, 2, K)     equal-weight mean of the country slopes (theta_bar_N) and the TWFE (pooled) target theta_P
  mom    (M, 4)        moments of the observed adoption share (sd_tw, sd_cce, sd_dd, ac_dd)

Usage:  python code/10_montecarlo.py run [experiment ...] [--reps M]      (default: all experiments)
        python code/10_montecarlo.py summarize
"""
import sys, time, os
import numpy as np
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *
import lib.econ as E
import lib.dgp as G

MC = ROOT / "output" / "mc_r1"
MC.mkdir(parents=True, exist_ok=True)
K, J = G.K, G.J
EST = ["TWFE", "FMOLS-GM", "DOLS pooled", "DOLS-GM", "PMG", "MG", "CCE-MG", "CCE-P", "CS-DL"]
EST_X = ["CCE-MG L1", "CCE-MG L2", "CS-DL L1", "DOLS-GM (1,1)"]
EST_R = ["IFE", "CupFM", "CCE-MG (known f)", "CCE-P (known f)", "HPJ CCE-MG", "HPJ CCE-P"]
PMG_DIAG = ["failed", "n_conv", "n_modes", "material", "lr_material", "dtheta_material", "n_phi_pos", "phi_min", "grad"]
CORE = ["S1N", "S1", "S1U", "S1L", "S2", "S3", "S1H", "S2H", "S1C", "S1F", "S1M", "S1P", "S1R", "S4"]


def _wrap(f, min_df=None):
    try:
        r = f()
        if min_df is not None and r.get("df", 99) < min_df:
            raise ValueError("too few degrees of freedom")
        b, se = np.asarray(r["b"], float), np.asarray(r["se"], float)
        if not (np.all(np.isfinite(b)) and np.all(np.isfinite(se))):
            raise ValueError("non-finite")
        return b, se, r
    except Exception:
        return np.full(K, np.nan), np.full(K, np.nan), None


def estimate(Y, X):
    """Base block: list of (b, se) in the order of EST, and the PMG diagnostics vector."""
    Yd, Xd = E.csd_demean(Y), E.csd_demean(X)
    fns = [lambda: E.twfe_cluster(Y, X), lambda: E.fmols_gm(Y, X), lambda: E.dols_pooled(Y, X, 1, 1),
           lambda: E.dols_gm(Y, X, 0, 0), lambda: E.pmg(Yd, Xd), lambda: E.mg_ecm(Yd, Xd), lambda: E.cce_mg(Y, X),
           lambda: E.cce_pooled(Y, X), lambda: E.csdl_mg(Y, X, 1)]
    out, diag = [], np.full(len(PMG_DIAG), np.nan)
    for k, f in zip(EST, fns):
        b, se, r = _wrap(f)
        out.append((b, se))
        if k == "PMG":
            if r is None:
                diag[0] = 1
            else:
                d = r["diag"]
                diag[:] = [0, d["n_conv"], d["n_modes"], float(d["material"]), d["lr_material"], d["dtheta_material"],
                           d["n_phi_pos"], d["phi_min"], d["grad_best"]]
    return out, diag


def estimate_extra(Y, X):
    T = X.shape[1]
    out = [_wrap(lambda: E.cce_mg(Y, X, 1), 3)[:2], _wrap(lambda: E.cce_mg(Y, X, 2), 3)[:2], _wrap(lambda: E.csdl_mg(Y, X, 1, 1), 3)[:2]]
    if T - 2 - (1 + K + 3 * K) >= 3:
        out.append(_wrap(lambda: E.dols_gm(Y, X, 1, 1))[:2])
    else:
        out.append((np.full(K, np.nan), np.full(K, np.nan)))
    return out


def estimate_rev(Y, X, info):
    F = np.column_stack([info["g"], info["f"]])
    fns = [lambda: E.ife(Y, X, 2, tol=1e-6), lambda: E.cupfm(Y, X, 2, maxit=100), lambda: E.cce_known_factors(Y, X, F),
           lambda: E.cce_known_factors(Y, X, F, pooled=True), lambda: E.cce_mg_hpj(Y, X), lambda: E.cce_p_hpj(Y, X)]
    return [_wrap(f)[:2] for f in fns]


def targets(info):
    """Equal-weight mean of the country slopes and the TWFE (pooled) target: the coefficient of a two-way fixed-effects
    regression of the noise-free heterogeneous signal sum_k theta_ik x*_itk on the true regressors."""
    th, Xt = info["theta_i"], info["Xtrue"]
    N, T, _ = Xt.shape
    tw = lambda a: a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean(axis=(0, 1), keepdims=True)
    S = (Xt * th[:, None, :]).sum(axis=2)
    Xd, Sd = tw(Xt).reshape(N * T, K), tw(S[:, :, None])[:, :, 0].reshape(-1)
    bP = np.linalg.lstsq(Xd, Sd, rcond=None)[0]
    return np.vstack([th.mean(0), bP])


def _worker(args):
    spec, T, reps, blocks = args
    N = spec.get("N", 17)
    M = len(reps)
    res = {"base": np.full((M, len(EST), 2, K), np.nan), "pmg": np.full((M, len(PMG_DIAG)), np.nan),
           "info": np.full((M, 2, K), np.nan), "mom": np.full((M, 4), np.nan)}
    if "extra" in blocks:
        res["extra"] = np.full((M, len(EST_X), 2, K), np.nan)
    if "rev" in blocks:
        res["rev"] = np.full((M, len(EST_R), 2, K), np.nan)
    for ii, r in enumerate(reps):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 2027, r, T, N]))
        Y, X, info = G.simulate(rng, T, spec, return_info=True)
        res["info"][ii] = targets(info)
        res["mom"][ii] = G.adoption_moments(Y, X)
        if "base" in blocks:
            o, d = estimate(Y, X)
            for jj, (b, se) in enumerate(o):
                res["base"][ii, jj, 0], res["base"][ii, jj, 1] = b, se
            res["pmg"][ii] = d
        if "extra" in blocks:
            for jj, (b, se) in enumerate(estimate_extra(Y, X)):
                res["extra"][ii, jj, 0], res["extra"][ii, jj, 1] = b, se
        if "rev" in blocks:
            for jj, (b, se) in enumerate(estimate_rev(Y, X, info)):
                res["rev"][ii, jj, 0], res["rev"][ii, jj, 1] = b, se
    return res


# ------------------------------------------------------------------------------------------------------------------
# experiment registry: list of (cell name, spec, T, blocks)
# ------------------------------------------------------------------------------------------------------------------
def experiments():
    ex = {}
    cells = []
    for s in CORE:
        Ts = [20, 24, 30, 50] + ([100] if s in ("S1N", "S1", "S1U", "S1L", "S3") else [])
        for T in Ts:
            ref = s in ("S1N", "S1", "S1U", "S1L", "S3")
            blocks = ["base"] + (["extra"] if T == 30 and s in ("S1N", "S1", "S4") else []) + (["rev"] if T == 24 or (ref and T == 50) else [])
            cells.append((f"{s}_T{T}", G.scenario(s), T, blocks))
    ex["core"] = cells
    cells = []
    for N in (10, 15, 25, 40):
        for s in ("S1N", "S1", "S3", "S1H", "S1M", "S1P", "S4"):
            cells.append((f"{s}_N{N}", G.scenario(s, N=N), 24, ["base"]))
    ex["nsens"] = cells
    cells = []
    for s in ("S1N", "S1", "S3", "S1P"):
        for T in (20, 30, 50, 100):
            cells.append((f"{s}_T{T}", G.scenario(s, scale_T=True), T, ["base"]))
    ex["tscale"] = cells
    cells = []
    for s in ("S1", "S3"):
        for a, fs, lab in ((0.1, 1.0, "a0.1"), (1.0, 1.0, "a1.0"), (1.5, 1.0, "a1.5"), (0.5, 2.0, "f2")):
            cells.append((f"{s}_{lab}", G.scenario(s, load_spread=a, fscale=fs), 24, ["base", "rev"]))
    ex["expo"] = cells
    cells = []
    me = {"iid0.01": dict(me_sd=0.01), "iid0.02": dict(me_sd=0.02), "iid0.03": dict(me_sd=0.03), "iid0.05": dict(me_sd=0.05),
          "ar0.5_0.02": dict(me_sd=0.02, me_rho=0.5), "ar0.9_0.02": dict(me_sd=0.02, me_rho=0.9), "ar0.9_0.03": dict(me_sd=0.03, me_rho=0.9),
          "ar0.9_0.05": dict(me_sd=0.05, me_rho=0.9), "interp0.02": dict(me_sd=0.02, me_type="interp"), "interp0.05": dict(me_sd=0.05, me_type="interp")}
    for lab, sp in me.items():
        cells.append((lab, G.matched(sp), 24, ["base"]))
    cells.append(("legacy_S1", dict(calib="legacy"), 24, ["base"]))
    cells.append(("legacy_S1M", dict(calib="legacy", me_sd=0.05), 24, ["base"]))
    ex["megrid"] = cells
    ex["rcgrid"] = [(f"kR{k}", G.scenario("S1R", kappa_R=k), 24, ["base"]) for k in (0.25, 0.5, 1.0)] + \
                   [(f"kR{k}_rho0.85", G.scenario("S1R", kappa_R=k, rho_e=0.85), 24, ["base"]) for k in (0.25, 0.5, 1.0)]
    ex["kfgrid"] = [(f"kF{k}", G.scenario("S1F", kappa_F=k), 24, ["base"]) for k in (0.1, 0.25, 1.0)]
    cells = []
    err = {"none": dict(), "iid0.01": dict(me_sd=0.01), "ar0.9_0.05": dict(me_sd=0.05, me_rho=0.9)}
    for el, es in err.items():
        for kr in (0.0, 0.5):
            for het in (0.0, 1.0):
                for kf in (0.0, 0.5):
                    for rho in (0.5, 0.85):
                        sp = G.matched({**es, "kappa_R": kr, "het": het, "kappa_F": kf, "rho_e": rho})
                        cells.append((f"e{el}_kR{kr}_h{het}_kF{kf}_r{rho}", sp, 24, ["base"]))
        cells.append((f"e{el}_S3", G.matched({**es, "coint": False}), 24, ["base"]))
    ex["grid"] = cells
    return ex


REPS = {"core": 1000, "nsens": 1000, "tscale": 1000, "expo": 1000, "megrid": 1000, "rcgrid": 1000, "grid": 500, "kfgrid": 1000}


def fname(exp, cell):
    return MC / f"{exp}__{cell}.npz"


def run(which=None, reps_override=None):
    t0 = time.time()
    ex = experiments()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for exp in (which or list(ex)):
            cells = ex[exp]
            for cell, spec, T, blocks in cells:
                M = reps_override or (2000 if exp == "core" and T == 24 else REPS[exp])
                f = fname(exp, cell)
                if f.exists() and np.load(f)["base"].shape[0] >= M:
                    continue
                chunk = 20
                jobs = [(spec, T, list(range(a, min(a + chunk, M))), blocks) for a in range(0, M, chunk)]
                outs = pool.map(_worker, jobs)
                arrs = {k: np.concatenate([o[k] for o in outs], axis=0) for k in outs[0]}
                np.savez_compressed(f, **arrs, spec=np.array(repr(sorted(spec.items()))), T=T)
                print(f"{exp}/{cell} T={T}: {M} reps ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "run":
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        reps = None
        if "--reps" in sys.argv:
            reps = int(sys.argv[sys.argv.index("--reps") + 1])
            args = [a for a in args if a != str(reps)]
        run(args or None, reps)
    else:
        import importlib
        importlib.import_module("mc_summary").main()
