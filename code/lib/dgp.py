"""Data-generating processes of the Monte-Carlo study (revised version).

One function, `simulate(rng, T, spec)`, generates a balanced panel (Y: N x T, X: N x T x K) for every design of the
paper.  A design is a dictionary of switches (see DEFAULT); the named scenarios of the paper are defined in SCENARIOS.

Structure (unit i, period t; K = 4 regressors, the third, d, is the digital-adoption share):
    g_t = g_{t-1} + 0.02 + 0.03 s_F eta^g_t                     (global stochastic trend, I(1))
    f_t = 0.7 f_{t-1} + 0.03 s_F eta^f_t                        (stationary global shock)
    x_itk = gamma_ik g_t + xi_itk + lambda_ik f_t,   Delta xi_itk = drift_k + sd_k eps_itk      k in {1,2,4}  (I(1))
    d*_it = clip{ Lambda(s_i (t - c_i)) + omega_it + 0.5 lambda_i3 f_t + kappa_R u_{i,t-1} }   (bounded adoption share)
            omega_it = rho_w omega_{i,t-1} + sigma_w eps^w_it
    y_it  = alpha_i + theta_i' x*_it + delta_i f_t + kappa_F z_i g_t + e_it,   e_it = rho_e e_{i,t-1} + v_it
            v_it = 0.03 zeta_it + chi (0.15 Delta xi_it1 + 0.15 Delta xi_it4 + 0.15 Delta d*_it)
    observed d_it = d*_it + m_it   (measurement error; m = 0 except in the measurement-error designs)

The adoption share d* is bounded and *trend-stationary* in the baseline: a deterministic logistic transition with random
country-specific timing c_i and speed s_i plus stationary deviations.  It is not I(1).  Two alternatives are provided:
'stochastic' (the logistic index contains a random walk, so the share is bounded but has a stochastic trend in the
logit) and 'unbounded' (an I(1) random walk with drift, the conventional cointegration benchmark).

Common random numbers: all random components are drawn in the same order whatever the design, so that panels generated
with the same seed differ across designs only through the switches.  The seed is keyed by (replication, T, N).

calib = 'data' uses the adoption parameters estimated from the 17 countries (code/12_calibration.py writes them to
output/tables/calibration.json); calib = 'legacy' reproduces the adoption process of the original submission
(timing N(12, 3^2), speed N(0.28, 0.05^2), AR(1) deviations with coefficient 0.6 and innovation s.d. 0.03).
"""
import json
from pathlib import Path
import numpy as np

K = 4
J = 2                                            # index of the digital regressor
THETA = np.array([0.20, 0.10, 0.30, 0.05])       # mean long-run slopes
SIG_H = np.array([0.12, 0.15, 0.20, 0.13])       # s.d. of country-specific slopes in the heterogeneous designs
_CAL_FILE = Path(__file__).resolve().parents[2] / "output" / "tables" / "calibration.json"

LEGACY = {"c_mean": 12.0, "c_sd": 3.0, "s_mean": 0.28, "s_sd": 0.05, "rho_w": 0.6, "sig_w": 0.03}

DEFAULT = dict(
    N=17,
    coint=True,          # False: no long-run relation (S3)
    rho_e=0.5,           # AR(1) coefficient of the cointegrating error
    chi=1.0,             # endogeneity switch (0 = strictly exogenous regressors)
    adoption="logistic",  # 'logistic' | 'stochastic' | 'unbounded'
    calib="data",        # 'data' | 'legacy'
    scale_T=False,       # timing and speed of diffusion scaled with T (diffusion stretched over the sample)
    sig_zeta=0.15,       # s.d. of the random-walk innovation of the logistic index ('stochastic' adoption)
    het=0.0,             # multiplier of SIG_H (slope heterogeneity)
    het_corr=0.0,        # correlation of the slope deviations with the regressors' scale / adoption earliness
    kappa_F=0.0,         # loading of y on the global trend tied to adoption earliness
    kappa_R=0.0,         # reverse causality: adoption responds to the lagged income disturbance
    me_sd=0.0,           # s.d. of measurement error in the observed adoption share
    me_rho=0.0,          # AR(1) persistence of the measurement error
    me_type="ar",        # 'ar' (AR(1), iid if me_rho = 0) | 'interp' (errors at survey years every 4 years, linear in between)
    sig_w_override=None,  # override the s.d. of the adoption deviations omega (moment matching)
    load_spread=0.5,     # loadings ~ U(1 - a, 1 + a)
    fscale=1.0,          # scale of the common factors' innovations
    rho_f=0.7,           # persistence of the stationary common factor
    stationary_controls=False,  # GFCF stationary AR(0.8) instead of I(1) (mixed-integration controls)
)


def adoption_params(calib):
    if calib == "legacy":
        return dict(LEGACY)
    cal = json.loads(_CAL_FILE.read_text())["adoption"]
    return {k: cal[k] for k in ("c_mean", "c_sd", "s_mean", "s_sd", "rho_w", "sig_w")}


_PAR_CACHE = {}


def simulate(rng, T, spec, return_info=False):
    """One panel.  spec: dict overriding DEFAULT.  Returns (Y, X) or (Y, X, info)."""
    p = {**DEFAULT, **spec}
    N = p["N"]
    key = p["calib"]
    if key not in _PAR_CACHE:
        _PAR_CACHE[key] = adoption_params(key)
    ap = _PAR_CACHE[key]
    t = np.arange(T, dtype=float)
    a, fs = p["load_spread"], p["fscale"]
    # ---------------- draws (fixed order: common random numbers across designs) ----------------
    eg, ef = rng.standard_normal(T), rng.standard_normal(T)
    lam = rng.uniform(1 - a, 1 + a, (N, K)); gam = rng.uniform(1 - a, 1 + a, (N, K)); dlt = rng.uniform(1 - a, 1 + a, N)
    eps = rng.standard_normal((N, T, K))
    zc, zs = rng.standard_normal(N), rng.standard_normal(N)
    ew = rng.standard_normal((N, T))
    ezeta = rng.standard_normal((N, T))
    eu = rng.standard_normal((N, T))                 # unbounded adoption innovations
    zeta = rng.standard_normal((N, T))               # outcome innovations
    nu_h = rng.standard_normal((N, K))               # slope deviations
    nu_c = rng.standard_normal((N, K))
    em = rng.standard_normal((N, T))                 # measurement error
    # ---------------- common factors ----------------
    f = np.zeros(T); g = np.zeros(T)
    for s in range(1, T):
        f[s] = p["rho_f"] * f[s - 1] + 0.03 * fs * ef[s]
        g[s] = g[s - 1] + 0.02 + 0.03 * fs * eg[s]
    # ---------------- I(1) regressors ----------------
    sd_xi = np.array([0.08, 0.015, 0.0, 0.06]); drift = np.array([0.0, 0.01, 0.0, 0.005])
    eta = eps * sd_xi
    xi = np.cumsum(eta + drift, axis=1)
    if p["stationary_controls"]:                     # GFCF ratio stationary around a country mean
        x0 = np.zeros((N, T))
        for s in range(1, T):
            x0[:, s] = 0.8 * x0[:, s - 1] + 0.08 * eps[:, s, 0]
        xi[:, :, 0] = x0
        eta[:, :, 0] = np.diff(np.concatenate([np.zeros((N, 1)), x0], axis=1), axis=1)
    X = gam[:, None, :] * g[None, :, None] + xi + lam[:, None, :] * f[None, :, None]
    if p["stationary_controls"]:
        X[:, :, 0] = xi[:, :, 0] + lam[:, 0][:, None] * f[None, :]
    # ---------------- adoption ----------------
    scale = T / 24.0 if p["scale_T"] else 1.0
    c_i = ap["c_mean"] * scale + ap["c_sd"] * scale * zc
    s_i = np.clip(ap["s_mean"] / scale + ap["s_sd"] / scale * zs, 0.05 / scale, None)
    sig_w = ap["sig_w"] if p["sig_w_override"] is None else p["sig_w_override"]
    w = np.zeros((N, T))
    w[:, 0] = sig_w / np.sqrt(1 - ap["rho_w"] ** 2) * ew[:, 0]
    for s in range(1, T):
        w[:, s] = ap["rho_w"] * w[:, s - 1] + sig_w * ew[:, s]
    index = s_i[:, None] * (t[None, :] - c_i[:, None])
    if p["adoption"] == "stochastic":
        index = index + np.cumsum(p["sig_zeta"] * ezeta, axis=1)
    base = 1.0 / (1.0 + np.exp(-index))
    common = 0.5 * lam[:, J][:, None] * f[None, :]
    unbounded = p["adoption"] == "unbounded"
    if unbounded:
        base = gam[:, J][:, None] * g[None, :] + np.cumsum(0.05 * eu + 0.012, axis=1)
        common = lam[:, J][:, None] * f[None, :]
    # ---------------- slopes ----------------
    theta_i = np.tile(THETA, (N, 1))
    earliness = -zc                                   # standardised earliness of adoption
    if p["het"] > 0:
        if p["het_corr"] > 0:
            z_std = (gam - 1.0) / (a / np.sqrt(3.0))  # standardised loading on the global trend = scale of x_k
            z_std[:, J] = earliness
            nu = p["het_corr"] * z_std + np.sqrt(1 - p["het_corr"] ** 2) * nu_c
        else:
            nu = nu_h
        theta_i = theta_i + p["het"] * SIG_H * nu
    # ---------------- outcome, generated period by period (needed for the reverse-causality feedback) ----------------
    alpha = 0.2 * np.arange(N)
    dstar = np.zeros((N, T)); e = np.zeros((N, T)); Y = np.zeros((N, T))
    u_prev = np.zeros(N)
    for s in range(T):
        dd = base[:, s] + w[:, s] + common[:, s] + p["kappa_R"] * u_prev
        dstar[:, s] = dd if unbounded else np.clip(dd, 0.002, 0.998)
        X[:, s, J] = dstar[:, s]
        if p["coint"]:
            ddiff = dstar[:, s] - dstar[:, s - 1] if s > 0 else np.zeros(N)
            v = 0.03 * zeta[:, s] + p["chi"] * (0.15 * eta[:, s, 0] + 0.15 * eta[:, s, 3] + 0.15 * ddiff)
            e[:, s] = (p["rho_e"] * e[:, s - 1] if s > 0 else 0.0) + v
            u = dlt * f[s] + p["kappa_F"] * earliness * g[s] + e[:, s]
            Y[:, s] = alpha + (theta_i * X[:, s, :]).sum(axis=1) + u
        else:                                          # no cointegration: I(1) errors sharing the global trend
            v = 0.03 * zeta[:, s]
            e[:, s] = (e[:, s - 1] if s > 0 else 0.0) + v
            u = 1.5 * dlt * g[s] + dlt * f[s] + e[:, s]
            Y[:, s] = alpha + u
        u_prev = u
    # ---------------- measurement error in the observed share ----------------
    Xobs = X
    if p["me_sd"] > 0:
        Xobs = X.copy()
        if p["me_type"] == "interp":                   # survey-year errors every 4 years, linearly interpolated
            nodes = np.arange(0, T + 4, 4)
            vals = p["me_sd"] * em[:, :len(nodes)]
            m = np.array([np.interp(t, nodes, vals[i]) for i in range(N)])
        else:
            r = p["me_rho"]
            m = np.zeros((N, T))
            m[:, 0] = p["me_sd"] * em[:, 0]
            for s in range(1, T):
                m[:, s] = r * m[:, s - 1] + p["me_sd"] * np.sqrt(1 - r ** 2) * em[:, s]
        Xobs[:, :, J] = X[:, :, J] + m
    if not return_info:
        return Y, Xobs
    return Y, Xobs, {"theta_i": theta_i, "g": g, "f": f, "Xtrue": X}


def adoption_moments(Y, X, j=J):
    """Moments of the adoption share used to compare simulated and observed panels:
    s.d. after two-way demeaning (sd_tw), s.d. left after the CCE projection on (1, ybar, xbar) (sd_cce), s.d. and
    first-order autocorrelation of the two-way-demeaned first difference (sd_dd, ac_dd)."""
    N, T = Y.shape
    d = X[:, :, j]
    tw = d - d.mean(0, keepdims=True) - d.mean(1, keepdims=True) + d.mean()
    H = np.column_stack([np.ones(T), Y.mean(0), X.mean(0)])
    Mb = np.eye(T) - H @ np.linalg.pinv(H)
    sd_cce = np.sqrt(np.mean([(d[i] @ Mb @ d[i]) / T for i in range(N)]))
    dd = np.diff(d, axis=1)
    ddw = dd - dd.mean(0, keepdims=True) - dd.mean(1, keepdims=True) + dd.mean()
    num = (ddw[:, 1:] * ddw[:, :-1]).sum()
    ac = num / (ddw ** 2).sum()
    return np.array([tw.std(), sd_cce, ddw.std(), ac])


MOMENT_NAMES = ["sd_tw", "sd_cce", "sd_dd", "ac_dd"]


# ---------------------------------------------------------------------------------------------------------------
# Named designs.  Integration properties (see Table 'DGP properties' in the paper):
#   S1N/S1/S2   y, x_1, x_2, x_4 I(1); d bounded, trend-stationary; e I(0): cointegration
#   S1U         as S1 with an unbounded I(1) d;  S1L as S1 with a bounded d whose logistic index has a random walk
#   S3          e I(1): no cointegration
#   S1H/S2H/S1C unit-level cointegration with heterogeneous slopes; a common-slope residual contains nu_i'x_it (I(1))
#   S1F         e I(0) but u contains kappa_F z_i g_t (I(1)): cointegration only conditional on the global factor
#   S1M         cointegration in the true share; the observed share contains a stationary error
#   S1R         as S1 with adoption responding to the lagged income disturbance (reverse causality)
#   S4          S1H + S1F + S1M
# ---------------------------------------------------------------------------------------------------------------
SCENARIO_BASE = {
    "S1N": dict(chi=0.0),
    "S1": dict(),
    "S1U": dict(adoption="unbounded"),
    "S1L": dict(adoption="stochastic"),
    "S2": dict(rho_e=0.85),
    "S3": dict(coint=False),
    "S1H": dict(het=1.0),
    "S2H": dict(het=1.0, rho_e=0.85),
    "S1C": dict(het=1.0, het_corr=0.7),
    "S1F": dict(kappa_F=0.5),
    "S1M": dict(me_sd=0.01),                       # i.i.d. error consistent with the moments of the share (moment-matched)
    "S1P": dict(me_sd=0.05, me_rho=0.9),           # persistent error, the error process that best matches the moments (moment-matched)
    "S1R": dict(kappa_R=0.5),
    "S4": dict(het=1.0, kappa_F=0.5, me_sd=0.05, me_rho=0.9),
}
_MATCH_KEY = {(0.01, 0.0, "ar"): "iid 0.01", (0.02, 0.0, "ar"): "iid 0.02", (0.03, 0.0, "ar"): "iid 0.03", (0.05, 0.0, "ar"): "iid 0.05",
              (0.03, 0.9, "ar"): "AR(0.9) 0.03", (0.02, 0.5, "ar"): "AR(0.5) 0.02", (0.02, 0.9, "ar"): "AR(0.9) 0.02",
              (0.05, 0.9, "ar"): "AR(0.9) 0.05", (0.02, 0.0, "interp"): "interp. 0.02", (0.05, 0.0, "interp"): "interp. 0.05"}


def matched(spec):
    """Add the moment-matched s.d. of the adoption deviations to a measurement-error design (calibration.json, 12_calibration.py)."""
    p = {**DEFAULT, **spec}
    if p["me_sd"] <= 0 or p["calib"] != "data" or p.get("sig_w_override") is not None:
        return dict(spec)
    k = _MATCH_KEY.get((round(p["me_sd"], 3), round(p["me_rho"], 2), p["me_type"]))
    if k is None:
        return dict(spec)
    m = json.loads(_CAL_FILE.read_text()).get("me_matched", {})
    return {**spec, "sig_w_override": m[k]["sig_w"]} if k in m else dict(spec)


def scenario(name, **over):
    """Specification of a named scenario (measurement-error designs moment-matched), optionally overridden."""
    return matched({**SCENARIO_BASE[name], **over})
