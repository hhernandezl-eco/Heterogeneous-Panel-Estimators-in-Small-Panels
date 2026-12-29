"""Step 12 - Calibration of the adoption process and of the measurement error to the data.

(a) Country-by-country logistic diffusion curves d_it = 1/(1+exp(-s_i (t - c_i))) fitted by non-linear least squares:
    distribution of timing c_i and speed s_i, size and persistence of the deviations from the curve.
(b) Moments of the observed share: s.d. after two-way demeaning, s.d. left after the CCE projection, s.d. and
    autocorrelation of the (two-way demeaned) first difference, and the local-projection response of the share
    itself four years after a change (a share response at or above one is hard to reconcile with large i.i.d. error).
(c) External anchor: revisions of the same country-year value across WDI releases (2018-2024 archives).
(d) Corrected attenuation arithmetic (equation (9) of the paper): reliability of estimator E is
        R_E = 1 - kappa_E sigma_m^2 / V_E,
    where V_E is the OBSERVED variance of the share after the projection that E applies (including the other
    regressors, Frisch-Waugh-Lovell) and kappa_E the share of the error variance that survives that projection
    (tr(M_E)/n for i.i.d. errors; computed by simulation for persistent errors).  V_E >= kappa_E sigma_m^2 gives an
    upper bound on sigma_m.
(e) Simulated method of moments for the deviations omega_it of the adoption process (persistence rho_w, innovation
    s.d. sigma_w), and moment-matched versions of every measurement-error design.

Outputs: output/tables/calibration.json, tab_calibration_moments.tex, tab_revisions.tex, tab_reliability.tex, macros.
"""
import json
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from config import *
import lib.econ as E
import lib.dgp as G
from lib.util import tabular, set_macros

df = pd.read_csv(PROC / "panel_main.csv").sort_values(["iso3", "year"])
ids, Y, X = E.to_arrays(df, Y_VAR, X_BASE)
N, T, K = X.shape
J = J_INET
t = np.arange(T, dtype=float)
CAL = TAB / "calibration.json"


def logistic(t, s, c):
    return 1.0 / (1.0 + np.exp(-s * (t - c)))


# ---------------- (a) logistic fits ----------------
fits, resid = [], []
for i in range(N):
    d = X[i, :, J]
    (s_, c_), _ = curve_fit(logistic, t, d, p0=[0.3, 12.0], maxfev=20000)
    r = d - logistic(t, s_, c_)
    fits.append({"iso3": ids[i], "s": s_, "c": c_, "sd_dev": r.std(), "ac_dev": np.corrcoef(r[1:], r[:-1])[0, 1]})
    resid.append(r)
fits = pd.DataFrame(fits)
resid = np.array(resid)
resid_id = resid - resid.mean(0, keepdims=True)                      # deviations net of the common (year) component
ar_id = (resid_id[:, 1:] * resid_id[:, :-1]).sum() / (resid_id[:, :-1] ** 2).sum()
cal = {"adoption": {"c_mean": float(fits.c.mean()), "c_sd": float(fits.c.std(ddof=1)), "s_mean": float(fits.s.mean()),
                    "s_sd": float(fits.s.std(ddof=1)), "rho_w": float(np.clip(ar_id, 0.3, 0.95)),
                    "sig_w": float(resid_id.std() * np.sqrt(1 - np.clip(ar_id, 0.3, 0.95) ** 2))},
       "fits": fits.round(4).to_dict(orient="records")}
CAL.write_text(json.dumps(cal, indent=1))
rows_f = [[LATAM[r_.iso3], f"{r_.c + YEAR0:.1f}", f"{r_.s:.3f}", f"{r_.sd_dev:.3f}", f"{r_.ac_dev:.2f}", f"{100 * X[ids.index(r_.iso3), 0, J]:.1f}", f"{100 * X[ids.index(r_.iso3), -1, J]:.1f}"]
          for r_ in fits.itertuples()]
note_f = ("Non-linear least-squares fit of $d_{it}=\Lambda(s_i(t-c_i))$ by country, 2000--2023. Half-adoption year $c_i$ (year in which the fitted share reaches 50\%), speed $s_i$, "
          "standard deviation and first-order autocorrelation of the deviations from the fitted curve, and the observed share (\%) in the first and last year.")
(TAB / "tab_logistic_fits.tex").write_text(tabular(rows_f, "lrrrrrr", header=[["Country", "Half-adoption year", "Speed $s_i$", "s.d.\ deviations", "AC deviations", "Share 2000", "Share 2023"]],
                                                   note=note_f), encoding="utf-8")
print(fits.round(3).to_string())
print("deviations: sd", resid.std(), "net of year means", resid_id.std(), "AR(1)", ar_id)


# ---------------- (b) data moments ----------------
def lp_share(Xd, h=4):
    """Two-way FE local projection of d_{t+h} - d_{t-1} on Delta d_t (no other controls)."""
    d = Xd
    dd = np.diff(d, axis=1)                                        # dd[:, s] = d_{s+1} - d_s
    ys, xs, ii, tt = [], [], [], []
    for s in range(1, T - h):
        ys.append(d[:, s + h] - d[:, s - 1]); xs.append(dd[:, s - 1]); ii.append(np.arange(N)); tt.append(np.full(N, s))
    y_, x_, i_, t_ = map(np.concatenate, (ys, xs, ii, tt))
    def tw(v):
        out = v.copy()
        for _ in range(20):
            out = out - (np.bincount(i_, out) / np.bincount(i_))[i_]
            out = out - (np.bincount(t_, out) / np.bincount(t_))[t_]
        return out
    yt, xt = tw(y_), tw(x_)
    return (xt @ yt) / (xt @ xt)


mom_data = np.append(G.adoption_moments(Y, X), lp_share(X[:, :, J]))
MOM = G.MOMENT_NAMES + ["lp4"]
print("data moments", dict(zip(MOM, mom_data.round(4))))


def sim_moments(spec, R=300, seed=7):
    out = []
    for r in range(R):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 12, seed, r]))
        Ys, Xs = G.simulate(rng, T, spec)
        out.append(np.append(G.adoption_moments(Ys, Xs), lp_share(Xs[:, :, J])))
    return np.array(out).mean(0)


W_MOM = np.array([1.0, 1.0, 1.0, 1.0, 1.0])


def distance(m):
    """Moment distance: relative deviations for the s.d.'s and the LP response, absolute deviation for the autocorrelation."""
    dev = np.array([(m[0] - mom_data[0]) / mom_data[0], (m[1] - mom_data[1]) / mom_data[1], (m[2] - mom_data[2]) / mom_data[2],
                    m[3] - mom_data[3], (m[4] - mom_data[4]) / mom_data[4]])
    return float(np.sqrt((W_MOM * dev ** 2).sum()))


# ---------------- (e) SMM for (rho_w, sigma_w) in the design without measurement error ----------------
best = None
for rho_w in (0.7, 0.8, 0.85, 0.9, 0.95):
    for sig_w in (0.010, 0.0125, 0.015, 0.0175, 0.020, 0.0225, 0.025, 0.030):
        cal["adoption"]["rho_w"], cal["adoption"]["sig_w"] = rho_w, sig_w
        CAL.write_text(json.dumps(cal, indent=1)); G._PAR_CACHE.clear()
        m = sim_moments({}, R=150)
        dist = distance(m)
        if best is None or dist < best[0]:
            best = (dist, rho_w, sig_w, m)
print("SMM best:", best)
cal["adoption"]["rho_w"], cal["adoption"]["sig_w"] = best[1], best[2]
CAL.write_text(json.dumps(cal, indent=1)); G._PAR_CACHE.clear()

# moment-matched measurement-error designs: for each error process choose sigma_w (deviations of the true share) so that the
# simulated moments of the OBSERVED share are as close as possible to the data
ME_DESIGNS = {"iid 0.01": dict(me_sd=0.01), "iid 0.02": dict(me_sd=0.02), "iid 0.03": dict(me_sd=0.03), "iid 0.05": dict(me_sd=0.05),
              "AR(0.5) 0.02": dict(me_sd=0.02, me_rho=0.5), "AR(0.9) 0.02": dict(me_sd=0.02, me_rho=0.9),
              "AR(0.9) 0.03": dict(me_sd=0.03, me_rho=0.9), "AR(0.9) 0.05": dict(me_sd=0.05, me_rho=0.9),
              "interp. 0.02": dict(me_sd=0.02, me_type="interp"),
              "interp. 0.05": dict(me_sd=0.05, me_type="interp")}
matched = {}
for nm, sp in ME_DESIGNS.items():
    bb = None
    for sig_w in (0.0, 0.0025, 0.005, 0.0075, 0.010, 0.0125, 0.015, 0.0175, 0.020, 0.025):
        m = sim_moments({**sp, "sig_w_override": sig_w}, R=150)
        dist = distance(m)
        if bb is None or dist < bb[0]:
            bb = (dist, sig_w, m)
    matched[nm] = {"spec": sp, "sig_w": bb[1], "dist": bb[0], "moments": bb[2].tolist()}
    print("matched", nm, round(bb[1], 4), round(bb[0], 3), bb[2].round(4))
cal["me_matched"] = matched

# final moment table (more replications)
rows_m = [["Data", *[f"{v:.3f}" for v in mom_data], "--"]]
# the uncalibrated (legacy) designs are simulated only for the macros of the comparison reported in the response to the referees;
# they are not part of the table (every design is simulated with its own seed, so the other rows do not depend on them)
legacy = [("legacy", {"calib": "legacy"}), ("legacy_me", {"calib": "legacy", "me_sd": 0.05})]
designs = [("Baseline (calibrated adoption), no error", {})]
designs += [(f"Calibrated, error {nm.replace('iid', 'i.i.d.')} (matched)", {**v["spec"], "sig_w_override": v["sig_w"]}) for nm, v in matched.items()]
mom_tab = {}
for lab, sp in legacy + designs:
    m = sim_moments(sp, R=500, seed=8)
    mom_tab[lab] = m
    if lab not in dict(legacy):
        rows_m.append([lab, *[f"{v:.3f}" for v in m], f"{distance(m):.2f}"])
note = ("Moments of the adoption share. sd$_{tw}$: standard deviation after removing country and year means; sd$_{cce}$: standard deviation left after the "
        "CCE projection of each country series on $(1,\\bar y_t,\\bar{\\mathbf x}_t)$; sd$_{\\Delta}$ and ac$_{\\Delta}$: standard deviation and first-order autocorrelation of the "
        "two-way demeaned first difference; LP$_4$: two-way fixed-effects local projection of $d_{i,t+4}-d_{i,t-1}$ on $\\Delta d_{it}$ (response of the share to its own change). "
        "Simulated values are means over 500 panels with $N=17$, $T=24$. Distance: root sum of squared relative deviations from the data (absolute deviation for ac$_\\Delta$). "
        "``Matched'': the standard deviation of the deviations of the true share from its logistic path is chosen to bring the moments of the observed (error-ridden) share "
        "as close as possible to the data.")
(TAB / "tab_calibration_moments.tex").write_text(tabular(rows_m, "lrrrrrr", header=[["Design", "sd$_{tw}$", "sd$_{cce}$", "sd$_\\Delta$", "ac$_\\Delta$", "LP$_4$", "Distance"]],
                                                         midrules=[0, 1], note=note, resize=True), encoding="utf-8")

# ---------------- (c) revisions across WDI releases ----------------
vf = RAW / "wdi_vintages_inet.csv"
rev_rows = []
if vf.exists():
    v = pd.read_csv(vf)
    cur = df[["iso3", "year", "inet"]]
    m = v.merge(cur, on=["iso3", "year"], how="inner")
    m["rev"] = (m["inet"] - m["value"]) / 100.0
    m["rel_year"] = m["version"].astype(str).str[:4].astype(int)
    m["age"] = m["rel_year"] - m["year"]                     # years between the observation and the release
    allrev = []
    for ver, g in m.groupby("version"):
        g = g.sort_values(["iso3", "year"])
        ac = []
        for _, gi in g.groupby("iso3"):
            r_ = gi["rev"].to_numpy()
            if len(r_) > 3 and r_[1:].std() > 0 and r_[:-1].std() > 0:
                ac.append(np.corrcoef(r_[1:], r_[:-1])[0, 1])
        recent = g[g.age <= 4]["rev"]
        old = g[g.age > 4]["rev"]
        rev_rows.append([str(ver)[:4] + "-" + str(ver)[4:], str(len(g)), f"{np.sqrt((g.rev ** 2).mean()):.3f}",
                         f"{np.sqrt((recent ** 2).mean()):.3f}", f"{np.sqrt((old ** 2).mean()):.3f}",
                         f"{(g.rev.abs() > 0.02).mean() * 100:.0f}", f"{np.nanmean(ac):.2f}"])
        allrev.append(g)
    allrev = pd.concat(allrev)
    rms_all = float(np.sqrt((allrev.rev ** 2).mean()))
    rms_recent = float(np.sqrt((allrev[allrev.age <= 4].rev ** 2).mean()))
    cal["revisions"] = {"rms_all": rms_all, "rms_recent": rms_recent}
    note = ("Revision = value in the current release (used in the paper) minus the value of the same country-year in an earlier release of the World Development Indicators "
            "(WDI Database Archives), in units of the share. RMS = root mean square. ``Recent'' = observations at most four years older than the earlier release (typically "
            "estimates or nowcasts at the time), ``older'' = more than four years. $|$rev$|>2$pp: percentage of country-years revised by more than two percentage points. "
            "AC: mean within-country first-order autocorrelation of the revisions.")
    (TAB / "tab_revisions.tex").write_text(tabular(rev_rows, "lrrrrrr", header=[["Earlier release", "Obs.", "RMS", "RMS recent", "RMS older", "$|$rev$|>$2pp (\\%)", "AC"]], note=note),
                                           encoding="utf-8")
    set_macros({"revRmsAll": f"{rms_all:.3f}", "revRmsRecent": f"{rms_recent:.3f}", "revRmsAllPp": f"{100 * rms_all:.1f}", "revRmsRecentPp": f"{100 * rms_recent:.1f}"})
    print("revisions", rev_rows)

# ---------------- (d) corrected reliability arithmetic ----------------
d = X[:, :, J]
others = [k for k in range(K) if k != J]
# TWFE with FWL: two-way demeaned d residualised on the two-way demeaned other regressors
def twd(a):
    return a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()
Dtw = twd(d).reshape(-1)
Otw = np.column_stack([twd(X[:, :, k]).reshape(-1) for k in others])
Mtw = lambda v: v - Otw @ np.linalg.lstsq(Otw, v, rcond=None)[0]
V_tw = float(Mtw(Dtw) @ Mtw(Dtw) / (N * T))
V_tw_noctrl = float(Dtw @ Dtw / (N * T))
# CCE unit regressions with FWL: M_i = annihilator of [1, ybar, xbar, other x_i]
H = np.column_stack([np.ones(T), Y.mean(0), X.mean(0)])
def M_cce(i):
    Z = np.column_stack([H, X[i][:, others]])
    return np.eye(T) - Z @ np.linalg.pinv(Z)
Mi = [M_cce(i) for i in range(N)]
V_cce = float(np.mean([d[i] @ Mi[i] @ d[i] / T for i in range(N)]))
Mb = np.eye(T) - H @ np.linalg.pinv(H)
V_cce_noctrl = float(np.mean([d[i] @ Mb @ d[i] / T for i in range(N)]))
Mw = np.eye(T) - np.ones((T, T)) / T
ret_d = float(np.mean([(d[i] @ Mb @ d[i]) / (d[i] @ Mw @ d[i]) for i in range(N)]))          # retention of the digital share
ret_d_tw = V_cce_noctrl / V_tw_noctrl                                                    # relative to two-way demeaned variation


def survival(proc, R=400, seed=5):
    """Share of the variance of a unit-variance error process that survives each projection: (kappa_TWFE, kappa_CCE)."""
    rng = np.random.default_rng(seed)
    ktw, kcc = [], []
    nodes = np.arange(0, T + 4, 4)
    for _ in range(R):
        e = rng.standard_normal((N, T + 10))
        if proc[0] == "ar":
            r = proc[1]
            m = np.zeros((N, T))
            m[:, 0] = e[:, 0]
            for s in range(1, T):
                m[:, s] = r * m[:, s - 1] + np.sqrt(1 - r ** 2) * e[:, s]
        else:
            m = np.array([np.interp(t, nodes, e[i, :len(nodes)]) for i in range(N)])
        m = m / np.sqrt((m ** 2).mean())
        mt = Mtw(twd(m).reshape(-1))
        ktw.append(mt @ mt / (N * T))
        kcc.append(np.mean([m[i] @ Mi[i] @ m[i] / T for i in range(N)]))
    return float(np.mean(ktw)), float(np.mean(kcc))


procs = {"i.i.d.": ("ar", 0.0), "AR(1), 0.5": ("ar", 0.5), "AR(1), 0.9": ("ar", 0.9), "interpolated (4-year nodes)": ("interp", None)}
rel_rows, relinfo = [], {}
emp = pd.read_csv(TAB / "estimates_inet.csv").set_index("estimator")["b"]
obs_ratio = emp["CCE-MG"] / emp["Two-way FE"]
for nm, pr in procs.items():
    ktw, kcc = survival(pr)
    bound = np.sqrt(V_cce / kcc)
    relinfo[nm] = {"kappa_tw": ktw, "kappa_cce": kcc, "bound": float(bound)}
    for sm in (0.01, 0.02, 0.03, 0.05):
        r_tw = 1 - ktw * sm ** 2 / V_tw
        r_cc = 1 - kcc * sm ** 2 / V_cce
        rel_rows.append([nm, f"{sm:.2f}", f"{r_tw:.2f}", f"{r_cc:.2f}" if r_cc > 0 else "$<0$", f"{r_cc / r_tw:.2f}" if r_cc > 0 else "--"])
    rel_rows[-4][0] = nm
    for rr in rel_rows[-3:]:
        rr[0] = ""
    rel_rows[-4].append(f"{bound:.3f}")
    for rr in rel_rows[-3:]:
        rr.append("")
cal["reliability"] = {"V_tw": V_tw, "V_cce": V_cce, "V_tw_noctrl": V_tw_noctrl, "V_cce_noctrl": V_cce_noctrl, "procs": relinfo,
                      "ret_d": ret_d, "ret_d_tw": ret_d_tw, "obs_ratio": float(obs_ratio)}
note = ("Reliability $\\mathcal R_E=1-\\kappa_E\\sigma_m^2/V_E$ of the adoption share for two-way fixed effects (TWFE) and the CCE unit regressions, computed from the observed data. "
        f"$V_E$ is the observed variance of the share after the projection applied by estimator $E$, including the other regressors ($V_{{TWFE}}={V_tw:.5f}$, s.d.\\ {np.sqrt(V_tw):.3f}; "
        f"$V_{{CCE}}={V_cce:.5f}$, s.d.\\ {np.sqrt(V_cce):.3f}); $\\kappa_E$ is the share of the error variance that survives the same projection (simulated for each error process). "
        "Ratio: predicted CCE/TWFE attenuation ratio $\\mathcal R_{CCE}/\\mathcal R_{TWFE}$; the observed ratio of the CCE-MG to the TWFE estimate is "
        f"{obs_ratio:.2f}. Bound: the largest $\\sigma_m$ compatible with $V_{{CCE}}\\geq\\kappa_{{CCE}}\\sigma_m^2$, i.e.\\ the error s.d.\\ at which all the variation "
        "left after the CCE projection would be noise. The projection is taken as given; accounting for the measurement error in the cross-sectional averages "
        "replaces $\\kappa_{CCE}$ by $\\kappa_{CCE}(1-1/N)$ (Table~\\ref{Stab:relcheck}).")
(TAB / "tab_reliability.tex").write_text(tabular(rel_rows, "llrrrr", header=[["Error process", "$\\sigma_m$", "$\\mathcal R_{TWFE}$", "$\\mathcal R_{CCE}$", "Ratio", "Bound on $\\sigma_m$"]],
                                                  midrules=[3, 7, 11], note=note), encoding="utf-8")
iid = relinfo["i.i.d."]
r_tw2, r_cc2 = 1 - iid["kappa_tw"] * 0.02 ** 2 / V_tw, 1 - iid["kappa_cce"] * 0.02 ** 2 / V_cce
r_tw1, r_cc1 = 1 - iid["kappa_tw"] * 0.01 ** 2 / V_tw, 1 - iid["kappa_cce"] * 0.01 ** 2 / V_cce
sm_match = np.sqrt((1 - obs_ratio) / (iid["kappa_cce"] / V_cce - obs_ratio * iid["kappa_tw"] / V_tw))   # sigma_m at which the predicted ratio equals the observed one
set_macros({"sdTw": f"{np.sqrt(V_tw_noctrl):.3f}", "sdCce": f"{np.sqrt(V_cce_noctrl):.3f}", "sdTwFwl": f"{np.sqrt(V_tw):.3f}", "sdCceFwl": f"{np.sqrt(V_cce):.3f}",
            "kappaTw": f"{iid['kappa_tw']:.2f}", "kappaCce": f"{iid['kappa_cce']:.2f}", "smBoundIid": f"{iid['bound']:.3f}",
            "smBoundArNine": f"{relinfo['AR(1), 0.9']['bound']:.3f}", "smBoundInterp": f"{relinfo['interpolated (4-year nodes)']['bound']:.3f}",
            "relTwOne": f"{r_tw1:.2f}", "relCceOne": f"{r_cc1:.2f}", "relTwTwo": f"{r_tw2:.2f}", "relCceTwo": f"{r_cc2:.2f}",
            "ratioAttTwo": f"{r_cc2 / r_tw2:.2f}", "ratioAttOne": f"{r_cc1 / r_tw1:.2f}", "obsRatio": f"{obs_ratio:.2f}", "smMatchRatio": f"{sm_match:.3f}",
            "retD": f"{ret_d:.3f}", "retDtw": f"{ret_d_tw:.2f}",
            "calCmean": f"{cal['adoption']['c_mean']:.1f}", "calCsd": f"{cal['adoption']['c_sd']:.1f}", "calSmean": f"{cal['adoption']['s_mean']:.3f}",
            "calSsd": f"{cal['adoption']['s_sd']:.3f}", "calRhoW": f"{cal['adoption']['rho_w']:.2f}", "calSigW": f"{cal['adoption']['sig_w']:.3f}",
            "devSd": f"{resid.std():.3f}", "devSdId": f"{resid_id.std():.3f}", "devAr": f"{ar_id:.2f}",
            "momSdTw": f"{mom_data[0]:.3f}", "momSdCce": f"{mom_data[1]:.3f}", "momSdDd": f"{mom_data[2]:.3f}", "momAcDd": f"{mom_data[3]:.2f}", "momLpFour": f"{mom_data[4]:.2f}",
            "legacyAcDd": f"{mom_tab['legacy'][3]:.2f}", "legacyMeAcDd": f"{mom_tab['legacy_me'][3]:.2f}",
            "legacyMeSdCce": f"{mom_tab['legacy_me'][1]:.3f}", "legacyMeLpFour": f"{mom_tab['legacy_me'][4]:.2f}",
            "legacySdCce": f"{mom_tab['legacy'][1]:.3f}"})
cal["data_moments"] = dict(zip(MOM, mom_data.tolist()))
CAL.write_text(json.dumps(cal, indent=1))
print("reliability", relinfo, "V_tw", V_tw, "V_cce", V_cce, "ret_d", ret_d, "sigma_m matching the observed ratio", sm_match)
print("calibration done")
