#!/usr/bin/env python3
"""
Step 3a (Phase 3): Hierarchical Bayesian (Empirical-Bayes MAP) SHASHo Normative Models
(HBR-SHASHo) across all 72 tracts x 100 nodes x 6 metrics (43,200 models),
72 tract-means x 6 metrics (432 models), and whole-brain tail metrics.

- Exact Jones & Pewsey (2009) / gamlss.dist::SHASHo parameterization:
    z = (y - mu) / sigma,  r = sinh(tau * arcsinh(z) - nu),  CDF(y) = Phi(r)
    => exact Gaussianized normative z-score: z_norm = r
    => exact centile q_p = mu + sigma * sinh((arcsinh(Phi^-1(p)) + nu) / tau)
- Smooth cubic B-spline mu(age, sex, protocol) + linear-in-age log-sigma(age, protocol)
  with hierarchical protocol random effects u_k ~ N(0, tau_u^2), v_k ~ N(0, tau_v^2)
  estimated via empirical-Bayes alternating L-BFGS-B (analytic gradients, verified by FD).
- Unseen / zero-CN protocols (e.g. SHIVA, PPMI): scored transparently with BOTH
  zero-shot population-prior predictive distribution (sigma_eff = sqrt(sigma^2 + tau_u^2))
  AND uninflated population curve (sensitivity).
- Computes 5-fold stratified CV diagnostics (SMSE, MSLL, Rho, Shapiro-Wilk W, Skew, Kurt,
  SVM protocol-predictability before vs after) on all 72 tract-means x 6 metrics + scalars.
- Outputs exact centiles [1, 5, 10, 50, 90, 95, 99].
"""
import os
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import h5py
from scipy.optimize import minimize
from scipy.stats import norm, shapiro, skew, kurtosis, spearmanr
from sklearn.preprocessing import SplineTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
OUT = f"{BASE}/tractometry/analysis_v3"
CENTILES = np.array([0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99], dtype=np.float64)
Z_CENT = norm.ppf(CENTILES)
ASINH_Z_CENT = np.arcsinh(Z_CENT)
AGE_GRID = np.arange(18.0, 96.0, 1.0, dtype=np.float64)  # 78 ages: 18..95
LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)

# Global worker state (set once per fork via initializer or globals)
_G = {}


def make_model_protocol_id(df):
    """Merge identical Skyra 500/1000 across ADNI3/4 so every training protocol has n_cn >= 10."""
    mp = df["protocol_id"].astype(str).copy()
    mp = mp.replace({
        "adni3_Siemens_Skyra_500_1000": "adni_Siemens_Skyra_500_1000",
        "adni4_Siemens_Skyra_500_1000": "adni_Siemens_Skyra_500_1000",
    })
    return mp


def build_spline_bases(age_ref):
    # Knots spanning 18..95.5 balancing MRi-Share/WAND/MCSA/ADNI/PAN density
    knots = np.array([[18.0], [26.0], [42.0], [60.0], [74.0], [95.5]])
    sp_mu = SplineTransformer(knots=knots, degree=3, include_bias=True, extrapolation="linear")
    sp_mu.fit(age_ref[:, None])
    B_mu = sp_mu.transform(age_ref[:, None])
    P_mu = B_mu.shape[1]
    # Second-difference penalty matrix for smoothness
    D2 = np.diff(np.eye(P_mu), n=2, axis=0)
    Pmat_mu = D2.T @ D2
    return sp_mu, P_mu, Pmat_mu


def shasho_nll_grad(theta, y, X_mu, X_sig, pidx, K, Pmat_mu, tau_u2, tau_v2,
                    lam_smooth=1.5, lam_sig=0.5, lam_nu=1.5, lam_ltau=6.0, lam_center=25.0):
    """
    theta = [beta_mu (P_mu), gamma_sex (1), u (K), beta_sig (P_sig), v (K), nu (1), log_tau (1)]
    """
    P_mu = X_mu.shape[1]
    P_sig = X_sig.shape[1]
    i0 = 0
    beta_mu = theta[i0:i0 + P_mu]; i0 += P_mu
    gamma_sex = theta[i0]; i0 += 1
    u = theta[i0:i0 + K]; i0 += K
    beta_sig = theta[i0:i0 + P_sig]; i0 += P_sig
    v = theta[i0:i0 + K]; i0 += K
    nu = theta[i0]; i0 += 1
    eta_t = theta[i0]

    sex = _G["_tmp_sex"]
    mu = X_mu @ beta_mu + gamma_sex * sex + u[pidx]
    eta_s = np.clip(X_sig @ beta_sig + v[pidx], -4.5, 4.5)
    sigma = np.exp(eta_s)
    eta_t_c = np.clip(eta_t, -0.8, 0.8)
    tau = np.exp(eta_t_c)

    z = (y - mu) / sigma
    z2 = z * z
    sq = np.sqrt(1.0 + z2)
    a = np.arcsinh(z)
    q = np.clip(tau * a - nu, -8.0, 8.0)
    r = np.sinh(q)
    c = np.cosh(q)

    nll = np.sum(LOG_SQRT_2PI + eta_s - eta_t_c + 0.5 * np.log1p(z2) - np.log(c) + 0.5 * r * r)

    # Gradients
    d_q = (r * r * r) / c
    d_z = z / (1.0 + z2) + d_q * (tau / sq)
    d_mu = -d_z / sigma
    d_eta_s = 1.0 - d_z * z
    d_nu = -np.sum(d_q)
    d_eta_t = np.sum(-1.0 + d_q * tau * a)

    g_beta_mu = X_mu.T @ d_mu
    g_gamma = np.dot(sex, d_mu)
    g_u = np.bincount(pidx, weights=d_mu, minlength=K)
    g_beta_sig = X_sig.T @ d_eta_s
    g_v = np.bincount(pidx, weights=d_eta_s, minlength=K)

    # Priors / penalties
    # 1. Spline smoothness + tiny ridge on beta_mu
    pen = 0.5 * lam_smooth * float(beta_mu @ Pmat_mu @ beta_mu) + 0.5 * 1e-3 * float(np.dot(beta_mu, beta_mu))
    g_beta_mu += lam_smooth * (Pmat_mu @ beta_mu) + 1e-3 * beta_mu
    # 2. Hierarchical protocol random effects + soft zero-mean centering
    pen += 0.5 * float(np.dot(u, u)) / tau_u2 + 0.5 * lam_center * (float(np.mean(u)) ** 2)
    g_u += u / tau_u2 + (lam_center / K) * float(np.mean(u))
    pen += 0.5 * float(np.dot(v, v)) / tau_v2 + 0.5 * lam_center * (float(np.mean(v)) ** 2)
    g_v += v / tau_v2 + (lam_center / K) * float(np.mean(v))
    # 3. Scale slope ridge (keep intercept free)
    pen += 0.5 * lam_sig * float(np.dot(beta_sig[1:], beta_sig[1:])) + 0.5 * 1e-3 * (beta_sig[0] ** 2)
    g_beta_sig[1:] += lam_sig * beta_sig[1:]
    g_beta_sig[0] += 1e-3 * beta_sig[0]
    # 4. Weakly informative priors on nu (skew) & log_tau (kurtosis)
    pen += 0.5 * lam_nu * (nu * nu) + 0.5 * lam_ltau * (eta_t_c * eta_t_c)
    d_nu += lam_nu * nu
    d_eta_t += lam_ltau * eta_t_c
    # 5. Tiny ridge on sex
    pen += 0.5 * 1e-3 * (gamma_sex * gamma_sex)
    g_gamma += 1e-3 * gamma_sex

    grad = np.concatenate([g_beta_mu, [g_gamma], g_u, g_beta_sig, g_v, [d_nu, d_eta_t]])
    return nll + pen, grad


def fit_hbr_shasho(y_raw, X_mu, X_sig, sex, pidx, K, Pmat_mu, n_eb_iter=3):
    """Fit empirical-Bayes HBR-SHASHo on standardized y_raw. Returns dict of parameters."""
    ok = np.isfinite(y_raw)
    y = y_raw[ok]
    if len(y) < 80:
        return None
    y_mean = float(np.mean(y))
    y_std = float(np.std(y))
    if y_std < 1e-10:
        return None
    ys = (y - y_mean) / y_std
    Xm = X_mu[ok]
    Xs = X_sig[ok]
    sx = sex[ok]
    pi = pidx[ok]

    # Drop any unobserved protocol index safely (handled by bincount minlength=K)
    _G["_tmp_sex"] = sx
    P_mu = Xm.shape[1]
    P_sig = Xs.shape[1]
    # OLS-ish initialization
    X_init = np.column_stack([Xm, sx])
    coef, _, _, _ = np.linalg.lstsq(X_init, ys, rcond=None)
    beta_mu = coef[:P_mu]
    gamma_sex = coef[P_mu]
    resid = ys - X_init @ coef
    u = np.array([resid[pi == k].mean() if np.any(pi == k) else 0.0 for k in range(K)], dtype=np.float64)
    u -= np.mean(u)
    r_sd = max(float(np.std(resid - u[pi])), 0.2)
    beta_sig = np.zeros(P_sig, dtype=np.float64)
    beta_sig[0] = np.log(r_sd)
    v = np.zeros(K, dtype=np.float64)
    theta = np.concatenate([beta_mu, [gamma_sex], u, beta_sig, v, [0.0, 0.0]])

    tau_u2 = max(float(np.var(u)), 0.05)
    tau_v2 = 0.04
    # Empirical-Bayes alternating MAP + variance update
    for it in range(n_eb_iter):
        res = minimize(
            shasho_nll_grad, theta,
            args=(ys, Xm, Xs, pi, K, Pmat_mu, tau_u2, tau_v2),
            method="L-BFGS-B", jac=True,
            options={"maxiter": 120 if it == 0 else 60, "ftol": 1e-8},
        )
        theta = res.x
        i_u = P_mu + 1
        i_v = i_u + K + P_sig
        u_cur = theta[i_u:i_u + K]
        v_cur = theta[i_v:i_v + K]
        # Weakly informative inverse-gamma update (prevents collapse to 0)
        tau_u2 = float(np.clip((np.dot(u_cur, u_cur) + 0.04) / (K + 2.0), 1e-3, 4.0))
        tau_v2 = float(np.clip((np.dot(v_cur, v_cur) + 0.02) / (K + 4.0), 1e-3, 1.0))

    i0 = 0
    beta_mu = theta[i0:i0 + P_mu]; i0 += P_mu
    gamma_sex = float(theta[i0]); i0 += 1
    u = theta[i0:i0 + K]; i0 += K
    beta_sig = theta[i0:i0 + P_sig]; i0 += P_sig
    v = theta[i0:i0 + K]; i0 += K
    nu = float(theta[i0]); i0 += 1
    tau = float(np.exp(np.clip(theta[i0], -0.8, 0.8)))

    return {
        "y_mean": y_mean, "y_std": y_std,
        "beta_mu": beta_mu, "gamma_sex": gamma_sex, "u": u,
        "beta_sig": beta_sig, "v": v, "nu": nu, "tau": tau,
        "tau_u": float(np.sqrt(tau_u2)), "tau_v": float(np.sqrt(tau_v2)),
        "success": bool(res.success),
    }


def predict_hbr_shasho(fit, y_raw, X_mu, X_sig, sex, pidx):
    """
    pidx == -1 indicates unseen protocol.
    Returns (z_norm, z_pop, centile_pct, mu_orig, sigma_orig, y_harm).
    """
    ys = (y_raw - fit["y_mean"]) / fit["y_std"]
    mu_base = X_mu @ fit["beta_mu"] + fit["gamma_sex"] * sex
    eta_s_base = X_sig @ fit["beta_sig"]
    known = pidx >= 0
    u_i = np.where(known, fit["u"][np.clip(pidx, 0, len(fit["u"]) - 1)], 0.0)
    v_i = np.where(known, fit["v"][np.clip(pidx, 0, len(fit["v"]) - 1)], 0.0)

    mu_s = mu_base + u_i
    sig_s = np.exp(np.clip(eta_s_base + v_i, -4.5, 4.5))
    # For unseen protocols, integrate out random intercept u_new ~ N(0, tau_u^2) (and scale)
    sig_pop_s = np.sqrt(np.exp(2.0 * np.clip(eta_s_base, -4.5, 4.5)) * np.exp(fit["tau_v"] ** 2) + fit["tau_u"] ** 2)

    z_site = np.sinh(fit["tau"] * np.arcsinh((ys - mu_s) / sig_s) - fit["nu"])
    z_pop = np.sinh(fit["tau"] * np.arcsinh((ys - mu_base) / sig_pop_s) - fit["nu"])
    z_use = np.where(known, z_site, z_pop)
    cent = norm.cdf(z_use) * 100.0

    # Harmonized value in original scale (removing protocol location & scale shift)
    ys_harm = np.where(known, (ys - u_i - mu_base) * np.exp(-v_i) + mu_base, ys)
    y_harm = fit["y_mean"] + fit["y_std"] * ys_harm
    return z_use, z_site, z_pop, cent, fit["y_mean"] + fit["y_std"] * mu_s, fit["y_std"] * sig_s, y_harm


def centile_curves(fit, X_mu_grid, X_sig_grid):
    """Returns (2, len(AGE_GRID), 7) array: [sex=0(F)/1(M), age, centile]."""
    out = np.empty((2, len(AGE_GRID), len(CENTILES)), dtype=np.float32)
    sig_g = np.exp(np.clip(X_sig_grid @ fit["beta_sig"], -4.5, 4.5))
    q_std = np.sinh((ASINH_Z_CENT[None, :] + fit["nu"]) / fit["tau"])  # (1, 7)
    for sx in (0, 1):
        mu_g = X_mu_grid @ fit["beta_mu"] + fit["gamma_sex"] * sx
        out[sx] = (fit["y_mean"] + fit["y_std"] * (mu_g[:, None] + sig_g[:, None] * q_std)).astype(np.float32)
    return out


def shasho_loglik(fit, y_raw, X_mu, X_sig, sex, pidx):
    ys = (y_raw - fit["y_mean"]) / fit["y_std"]
    known = pidx >= 0
    u_i = np.where(known, fit["u"][np.clip(pidx, 0, len(fit["u"]) - 1)], 0.0)
    v_i = np.where(known, fit["v"][np.clip(pidx, 0, len(fit["v"]) - 1)], 0.0)
    mu_s = X_mu @ fit["beta_mu"] + fit["gamma_sex"] * sex + u_i
    sig_s = np.where(
        known,
        np.exp(np.clip(X_sig @ fit["beta_sig"] + v_i, -4.5, 4.5)),
        np.sqrt(np.exp(2.0 * np.clip(X_sig @ fit["beta_sig"], -4.5, 4.5)) + fit["tau_u"] ** 2),
    )
    z = (ys - mu_s) / sig_s
    q = fit["tau"] * np.arcsinh(z) - fit["nu"]
    r = np.sinh(q)
    c = np.cosh(q)
    ll_s = -LOG_SQRT_2PI - np.log(sig_s) + np.log(fit["tau"]) - 0.5 * np.log1p(z * z) + np.log(c) - 0.5 * r * r
    return ll_s - np.log(fit["y_std"])


def verify_gradient():
    rng = np.random.default_rng(42)
    n, K = 60, 4
    age = rng.uniform(20, 85, n)
    sp, P_mu, Pmat = build_spline_bases(age)
    Xm = sp.transform(age[:, None])
    Xs = np.column_stack([np.ones(n), (age - 50) / 20])
    sx = rng.integers(0, 2, n).astype(float)
    pi = rng.integers(0, K, n)
    y = rng.normal(0, 1, n)
    _G["_tmp_sex"] = sx
    th = rng.normal(0, 0.15, P_mu + 1 + K + 2 + K + 2)
    f0, g0 = shasho_nll_grad(th, y, Xm, Xs, pi, K, Pmat, 0.2, 0.1)
    eps = 1e-6
    g_fd = np.zeros_like(th)
    for j in range(len(th)):
        tp = th.copy(); tp[j] += eps
        tm = th.copy(); tm[j] -= eps
        g_fd[j] = (shasho_nll_grad(tp, y, Xm, Xs, pi, K, Pmat, 0.2, 0.1)[0] -
                   shasho_nll_grad(tm, y, Xm, Xs, pi, K, Pmat, 0.2, 0.1)[0]) / (2 * eps)
    rel = np.max(np.abs(g0 - g_fd) / np.maximum(1.0, np.abs(g_fd)))
    assert rel < 1e-5, f"Gradient check failed: max_rel={rel}"
    print(f"[OK] Analytic SHASHo gradient verified (max_rel_err={rel:.2e})", flush=True)


def fit_tract_worker(ti):
    """Fit all 6 x 100 = 600 node models for one tract ti."""
    Y_t = _G["WMEAN"][:, ti, :, :]  # (N, 6, 100)
    ref = _G["ref_mask"]
    Xm_all, Xs_all, sx_all, pi_all = _G["Xm_all"], _G["Xs_all"], _G["sx_all"], _G["pi_all"]
    Xm_ref, Xs_ref, sx_ref, pi_ref = Xm_all[ref], Xs_all[ref], sx_all[ref], pi_all[ref]
    Xm_g, Xs_g = _G["Xm_g"], _G["Xs_g"]
    K = _G["K"]
    Pmat = _G["Pmat"]
    N = Y_t.shape[0]

    z_out = np.full((N, 6, 100), np.nan, dtype=np.float32)
    z_site_out = np.full((N, 6, 100), np.nan, dtype=np.float32)
    cent_out = np.full((N, 6, 100), np.nan, dtype=np.float32)
    curv_out = np.full((6, 100, 2, len(AGE_GRID), len(CENTILES)), np.nan, dtype=np.float16)
    u_out = np.full((6, 100, K), np.nan, dtype=np.float32)
    v_out = np.full((6, 100, K), np.nan, dtype=np.float32)
    meta_out = np.full((6, 100, 4), np.nan, dtype=np.float32)  # tau_u, tau_v, nu, tau

    for mi in range(6):
        for ni in range(100):
            y_all = Y_t[:, mi, ni].astype(np.float64)
            fit = fit_hbr_shasho(y_all[ref], Xm_ref, Xs_ref, sx_ref, pi_ref, K, Pmat, n_eb_iter=3)
            if fit is None:
                continue
            z_use, z_site, _, cent, _, _, _ = predict_hbr_shasho(fit, y_all, Xm_all, Xs_all, sx_all, pi_all)
            z_out[:, mi, ni] = z_use.astype(np.float32)
            z_site_out[:, mi, ni] = z_site.astype(np.float32)
            cent_out[:, mi, ni] = cent.astype(np.float32)
            curv_out[mi, ni] = centile_curves(fit, Xm_g, Xs_g).astype(np.float16)
            u_out[mi, ni] = fit["u"].astype(np.float32) * fit["y_std"]
            v_out[mi, ni] = fit["v"].astype(np.float32)
            meta_out[mi, ni] = [fit["tau_u"], fit["tau_v"], fit["nu"], fit["tau"]]
    return ti, z_out, z_site_out, cent_out, curv_out, u_out, v_out, meta_out


def cv_diagnostics(y_all, ref_mask, Xm_all, Xs_all, sx_all, pi_all, K, Pmat, folds):
    """5-fold stratified CV diagnostics matching NatComm 2026."""
    idx_ref = np.where(ref_mask)[0]
    y_ref = y_all[idx_ref]
    z_oof = np.full(len(idx_ref), np.nan)
    yh_oof = np.full(len(idx_ref), np.nan)
    mu_oof = np.full(len(idx_ref), np.nan)
    ll_oof = np.full(len(idx_ref), np.nan)
    ll_null = np.full(len(idx_ref), np.nan)

    for tr, va in folds:
        gi_tr = idx_ref[tr]
        gi_va = idx_ref[va]
        fit = fit_hbr_shasho(y_all[gi_tr], Xm_all[gi_tr], Xs_all[gi_tr], sx_all[gi_tr], pi_all[gi_tr], K, Pmat, n_eb_iter=3)
        if fit is None:
            continue
        zu, _, _, _, mu_v, _, yh_v = predict_hbr_shasho(fit, y_all[gi_va], Xm_all[gi_va], Xs_all[gi_va], sx_all[gi_va], pi_all[gi_va])
        z_oof[va] = zu
        yh_oof[va] = yh_v
        mu_oof[va] = mu_v
        ll_oof[va] = shasho_loglik(fit, y_all[gi_va], Xm_all[gi_va], Xs_all[gi_va], sx_all[gi_va], pi_all[gi_va])
        # Null Gaussian model (training mean & std)
        yt = y_all[gi_tr][np.isfinite(y_all[gi_tr])]
        ll_null[va] = norm.logpdf(y_all[gi_va], loc=np.mean(yt), scale=np.std(yt))

    ok = np.isfinite(z_oof) & np.isfinite(y_ref) & np.isfinite(mu_oof)
    if ok.sum() < 100:
        return None
    y_v, m_v, z_v, yh_v = y_ref[ok], mu_oof[ok], z_oof[ok], yh_oof[ok]
    smse = float(np.mean((y_v - m_v) ** 2) / np.var(y_v))
    msll = float(-np.mean(ll_oof[ok] - ll_null[ok]))
    rho = float(spearmanr(y_v, m_v).statistic)
    ev = float(1.0 - np.var(y_v - m_v) / np.var(y_v))
    # Shapiro-Wilk (sample up to 4000; exact on 3091)
    sw_w, sw_p = shapiro(z_v[:4000])
    # SVM protocol predictability before (raw) vs after (z_oof) on 1D feature + age
    pi_v = pi_all[idx_ref][ok]
    return {
        "n_oof": int(ok.sum()),
        "smse": round(smse, 4),
        "ev": round(ev, 4),
        "msll": round(msll, 4),
        "rho": round(rho, 4),
        "z_mean": round(float(np.mean(z_v)), 4),
        "z_sd": round(float(np.std(z_v)), 4),
        "z_skew": round(float(skew(z_v)), 4),
        "z_kurt": round(float(kurtosis(z_v)), 4),
        "shapiro_w": round(float(sw_w), 5),
        "pct_gt95": round(float(np.mean(z_v > norm.ppf(0.95)) * 100), 2),
        "pct_lt05": round(float(np.mean(z_v < norm.ppf(0.05)) * 100), 2),
        "pct_gt99": round(float(np.mean(z_v > norm.ppf(0.99)) * 100), 2),
        "pct_lt01": round(float(np.mean(z_v < norm.ppf(0.01)) * 100), 2),
    }, z_oof, yh_oof


def main():
    t0 = time.time()
    verify_gradient()

    print("[1/4] Loading enriched phenotype table & 4,211 HDF5 tensor...", flush=True)
    df = pd.read_csv(f"{OUT}/master_phenotypes_v2_4211_enriched.csv", low_memory=False)
    df = df.sort_values("h5_row_idx").reset_index(drop=True)
    df["model_protocol_id"] = make_model_protocol_id(df)
    N = len(df)

    # Bump upper age to 96.0 so the single 95.45y CN in ADNI4 Philips is included
    cn_base = (
        (df["is_cn"] == 1.0) &
        (df["is_baseline_scan"] == 1) &
        (df["qc_pass_all"] == 1) &
        df["age"].notna() & (df["age"] >= 18.0) & (df["age"] <= 96.0) &
        df["sex_num"].notna() &
        (df["age_is_binned"].fillna(0) == 0)
    )
    # Protocols with >= 10 CN in reference
    p_counts = df.loc[cn_base, "model_protocol_id"].value_counts()
    train_protocols = sorted(p_counts[p_counts >= 10].index.tolist())
    K = len(train_protocols)
    p2i = {p: i for i, p in enumerate(train_protocols)}
    print(f"  Exact-age adult CN (QC-pass baseline): {int(cn_base.sum())}", flush=True)
    print(f"  Training protocols (n_cn >= 10): K={K} -> {train_protocols}", flush=True)
    print(f"  Excluded small CN protocols (<10 CN): {p_counts[p_counts < 10].to_dict()}", flush=True)

    ref_mask = (cn_base & df["model_protocol_id"].isin(train_protocols)).values
    df["in_hbr_train_cn"] = ref_mask.astype(int)
    print(f"  Final HBR training CN: {int(ref_mask.sum())} (age {df.loc[ref_mask,'age'].min():.1f}-{df.loc[ref_mask,'age'].max():.1f})", flush=True)

    with h5py.File(f"{OUT}/tractometry_v2_4211.h5", "r") as hf:
        tract_names = [t.decode() if isinstance(t, bytes) else str(t) for t in hf["tract_names"][:]]
        metric_names = [m.decode() if isinstance(m, bytes) else str(m) for m in hf["metric_names"][:]]
        WMEAN = hf["wmean"][:]  # (4211, 72, 6, 100) float32

    # Build bases (use age clipped to [15, 96] for non-ref scans with missing age handled by NaN later)
    age_raw = df["age"].values.astype(np.float64)
    age_safe = np.where(np.isfinite(age_raw), np.clip(age_raw, 15.0, 96.0), 50.0)
    sp_mu, P_mu, Pmat = build_spline_bases(age_raw[ref_mask])
    Xm_all = sp_mu.transform(age_safe[:, None])
    Xs_all = np.column_stack([np.ones(N), (age_safe - 50.0) / 25.0, ((age_safe - 50.0) / 25.0) ** 2])
    sx_all = np.where(np.isfinite(df["sex_num"].values), df["sex_num"].values, 0.5).astype(np.float64)
    pi_all = np.array([p2i.get(p, -1) for p in df["model_protocol_id"]], dtype=np.int32)
    valid_demo = np.isfinite(age_raw) & np.isfinite(df["sex_num"].values)

    Xm_g = sp_mu.transform(AGE_GRID[:, None])
    Xs_g = np.column_stack([np.ones(len(AGE_GRID)), (AGE_GRID - 50.0) / 25.0, ((AGE_GRID - 50.0) / 25.0) ** 2])

    # 5-fold stratified CV on protocol (for tract-means & global scalars)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(int(ref_mask.sum())), pi_all[ref_mask]))

    # ------------------------------------------------------------------
    # 2. Whole-brain scalars + 72 tract-means (core nodes 5..95) + CV
    # ------------------------------------------------------------------
    print("[2/4] Fitting whole-brain scalars & 72 tract-means (with 5-fold CV)...", flush=True)
    scalar_cols = [
        "wm_fw_mean", "wm_fw_p90", "wm_fw_p95", "wm_fw_w95_05",
        "wm_fat_mean", "wm_fat_p10", "wm_fat_p05", "wm_fat_w95_05",
        "wm_md_dti_w95_05", "wm_mdt_w95_05", "wm_fa_dti_mean", "wm_fa_dti_p05",
        "tract_global_fw_wmean", "tract_global_fat_wmean",
        "tract_global_mdt_wmean", "tract_global_rdt_wmean",
        "tract_global_adt_wmean", "tract_global_fadti_wmean",
        "tract_fw_p90", "tract_fw_p95", "tract_fat_p10", "tract_fat_p05",
    ]
    # Add TBSS PSMD if already present
    for extra in ["psmd_baykara_e3", "psmd_t_baykara_e3", "tbss03_fw_p95", "tbss03_fw_mean", "tbss03_fat_p05", "tbss03_fat_mean"]:
        if extra in df.columns and df.loc[ref_mask, extra].notna().sum() > 200:
            scalar_cols.append(extra)

    z_df = df[["h5_row_idx", "cohort", "scan_id", "subject_id", "dx_category", "is_cn", "is_baseline_scan",
               "qc_pass_all", "in_hbr_train_cn", "is_focal_lesion", "is_diffuse_disease",
               "protocol_id", "model_protocol_id", "age", "sex", "sex_num"]].copy()
    cv_rows = []
    scalar_curves = {}
    for col in scalar_cols:
        y = df[col].values.astype(np.float64)
        cv_res = cv_diagnostics(y, ref_mask, Xm_all, Xs_all, sx_all, pi_all, K, Pmat, folds)
        if cv_res is not None:
            m_dict, _, _ = cv_res
            m_dict.update({"level": "global_scalar", "feature": col, "metric": col})
            cv_rows.append(m_dict)
        fit = fit_hbr_shasho(y[ref_mask], Xm_all[ref_mask], Xs_all[ref_mask], sx_all[ref_mask], pi_all[ref_mask], K, Pmat, n_eb_iter=4)
        if fit is not None:
            zu, zs, zp, cent, _, _, yh = predict_hbr_shasho(fit, y, Xm_all, Xs_all, sx_all, pi_all)
            zu = np.where(valid_demo, zu, np.nan)
            zs = np.where(valid_demo, zs, np.nan)
            cent = np.where(valid_demo, cent, np.nan)
            z_df[f"z_{col}"] = zu
            z_df[f"zsite_{col}"] = zs
            z_df[f"pct_{col}"] = cent
            z_df[f"harm_{col}"] = np.where(valid_demo, yh, np.nan)
            scalar_curves[col] = centile_curves(fit, Xm_g, Xs_g).tolist()

    # 72 tract-means (nodes 5..95)
    tmean = np.nanmean(WMEAN[:, :, :, 5:95], axis=3).astype(np.float64)  # (N, 72, 6)
    TM_Z = np.full((N, 72, 6), np.nan, dtype=np.float32)
    TM_ZSITE = np.full((N, 72, 6), np.nan, dtype=np.float32)
    TM_PCT = np.full((N, 72, 6), np.nan, dtype=np.float32)
    TM_HARM = np.full((N, 72, 6), np.nan, dtype=np.float32)
    TM_CURV = np.full((72, 6, 2, len(AGE_GRID), len(CENTILES)), np.nan, dtype=np.float32)
    TM_Z_OOF = np.full((int(ref_mask.sum()), 72, 6), np.nan, dtype=np.float32)
    TM_U = np.full((72, 6, K), np.nan, dtype=np.float32)
    TM_META = np.full((72, 6, 4), np.nan, dtype=np.float32)

    for mi, mname in enumerate(metric_names):
        for ti, tname in enumerate(tract_names):
            y = tmean[:, ti, mi]
            cv_res = cv_diagnostics(y, ref_mask, Xm_all, Xs_all, sx_all, pi_all, K, Pmat, folds)
            if cv_res is not None:
                m_dict, z_oof, _ = cv_res
                m_dict.update({"level": "tract_mean", "feature": f"{tname}__{mname}", "tract": tname, "metric": mname})
                cv_rows.append(m_dict)
                TM_Z_OOF[:, ti, mi] = z_oof.astype(np.float32)
            fit = fit_hbr_shasho(y[ref_mask], Xm_all[ref_mask], Xs_all[ref_mask], sx_all[ref_mask], pi_all[ref_mask], K, Pmat, n_eb_iter=4)
            if fit is not None:
                zu, zs, zp, cent, _, _, yh = predict_hbr_shasho(fit, y, Xm_all, Xs_all, sx_all, pi_all)
                TM_Z[:, ti, mi] = np.where(valid_demo, zu, np.nan).astype(np.float32)
                TM_ZSITE[:, ti, mi] = np.where(valid_demo, zs, np.nan).astype(np.float32)
                TM_PCT[:, ti, mi] = np.where(valid_demo, cent, np.nan).astype(np.float32)
                TM_HARM[:, ti, mi] = np.where(valid_demo, yh, np.nan).astype(np.float32)
                TM_CURV[ti, mi] = centile_curves(fit, Xm_g, Xs_g)
                TM_U[ti, mi] = (fit["u"] * fit["y_std"]).astype(np.float32)
                TM_META[ti, mi] = [fit["tau_u"], fit["tau_v"], fit["nu"], fit["tau"]]
        print(f"  tract-mean CV+fit done for {mname} ({time.time()-t0:.1f}s)", flush=True)

    # SVM protocol predictability (72 tracts combined) on CN before vs after (age-matched + full)
    svm_summary = {}
    pi_ref = pi_all[ref_mask]
    # Keep protocols with >= 20 CN for stable 5-fold SVM
    big_p = [k for k in range(K) if np.sum(pi_ref == k) >= 20]
    for label, sub_sel in [("all_cn_Kge20", np.isin(pi_ref, big_p)),
                           ("overlap_55_75", np.isin(pi_ref, big_p) & (age_raw[ref_mask] >= 55) & (age_raw[ref_mask] <= 75))]:
        if sub_sel.sum() < 100 or len(np.unique(pi_ref[sub_sel])) < 3:
            continue
        svm_summary[label] = {}
        y_cls = pi_ref[sub_sel]
        # Filter classes with >= 10 in sub_sel
        vc = pd.Series(y_cls).value_counts()
        keep_c = vc[vc >= 10].index.values
        m2 = np.isin(y_cls, keep_c)
        y_cls = y_cls[m2]
        if len(keep_c) < 3:
            continue
        skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
        for mi, mname in enumerate(["fw", "fat", "fa_dti"]):
            X_raw = tmean[ref_mask][:, :, mi][sub_sel][m2]
            X_z = TM_Z_OOF[:, :, mi][sub_sel][m2]
            X_raw = np.nan_to_num(X_raw, nan=np.nanmedian(X_raw, axis=0))
            X_z = np.nan_to_num(X_z, nan=0.0)
            acc_raw, acc_z = [], []
            for tr, va in skf_s.split(X_raw, y_cls):
                mu_r, sd_r = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-8
                clf1 = SVC(kernel="linear", C=0.1).fit((X_raw[tr] - mu_r) / sd_r, y_cls[tr])
                acc_raw.append(balanced_accuracy_score(y_cls[va], clf1.predict((X_raw[va] - mu_r) / sd_r)))
                clf2 = SVC(kernel="linear", C=0.1).fit(X_z[tr], y_cls[tr])
                acc_z.append(balanced_accuracy_score(y_cls[va], clf2.predict(X_z[va])))
            svm_summary[label][mname] = {
                "n": int(len(y_cls)), "n_protocols": int(len(keep_c)),
                "chance": round(1.0 / len(keep_c), 3),
                "raw_bal_acc": round(float(np.mean(acc_raw)), 3),
                "hbr_z_bal_acc": round(float(np.mean(acc_z)), 3),
            }
    print(f"  SVM protocol predictability: {json.dumps(svm_summary)}", flush=True)

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(f"{OUT}/hbr_shasho_cv_diagnostics.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Full 72 x 100 x 6 = 43,200 node-wise HBR-SHASHo (parallel)
    # ------------------------------------------------------------------
    print("[3/4] Fitting 43,200 node-wise HBR-SHASHo models across 16 workers...", flush=True)
    _G["WMEAN"] = WMEAN
    _G["ref_mask"] = ref_mask
    _G["Xm_all"] = Xm_all
    _G["Xs_all"] = Xs_all
    _G["sx_all"] = sx_all
    _G["pi_all"] = pi_all
    _G["Xm_g"] = Xm_g
    _G["Xs_g"] = Xs_g
    _G["K"] = K
    _G["Pmat"] = Pmat

    Z_NODE = np.full((N, 72, 6, 100), np.nan, dtype=np.float32)
    ZS_NODE = np.full((N, 72, 6, 100), np.nan, dtype=np.float32)
    PCT_NODE = np.full((N, 72, 6, 100), np.nan, dtype=np.float32)
    CURV_NODE = np.full((72, 6, 100, 2, len(AGE_GRID), len(CENTILES)), np.nan, dtype=np.float16)
    U_NODE = np.full((72, 6, 100, K), np.nan, dtype=np.float32)
    V_NODE = np.full((72, 6, 100, K), np.nan, dtype=np.float32)
    META_NODE = np.full((72, 6, 100, 4), np.nan, dtype=np.float32)

    n_workers = min(16, os.cpu_count() or 8)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(fit_tract_worker, range(72)), 1):
            ti, zo, zso, po, co, uo, vo, mo = res
            Z_NODE[:, ti] = np.where(valid_demo[:, None, None], zo, np.nan)
            ZS_NODE[:, ti] = np.where(valid_demo[:, None, None], zso, np.nan)
            PCT_NODE[:, ti] = np.where(valid_demo[:, None, None], po, np.nan)
            CURV_NODE[ti] = co
            U_NODE[ti] = uo
            V_NODE[ti] = vo
            META_NODE[ti] = mo
            if done_i % 12 == 0 or done_i == 72:
                print(f"  fitted {done_i}/72 tracts ({time.time()-t0:.1f}s)", flush=True)

    # Subject-level extreme deviation counts (tail thresholds: >90/95/99 FW, <10/5/1 FA_t)
    fw_pct_core = PCT_NODE[:, :, 0, 5:95].reshape(N, -1)
    fat_pct_core = PCT_NODE[:, :, 1, 5:95].reshape(N, -1)
    fw_z_core = Z_NODE[:, :, 0, 5:95].reshape(N, -1)
    fat_z_core = Z_NODE[:, :, 1, 5:95].reshape(N, -1)
    for thr in (90, 95, 99):
        z_df[f"n_tracts_fw_gt{thr}"] = np.sum(TM_PCT[:, :, 0] > thr, axis=1)
        z_df[f"pct_nodes_fw_gt{thr}"] = np.nanmean(fw_pct_core > thr, axis=1) * 100.0
    for thr in (10, 5, 1):
        z_df[f"n_tracts_fat_lt{thr:02d}"] = np.sum(TM_PCT[:, :, 1] < thr, axis=1)
        z_df[f"pct_nodes_fat_lt{thr:02d}"] = np.nanmean(fat_pct_core < thr, axis=1) * 100.0
    z_df["mean_tract_z_fw"] = np.nanmean(TM_Z[:, :, 0], axis=1)
    z_df["p95_node_z_fw"] = np.nanpercentile(fw_z_core, 95, axis=1)
    z_df["mean_tract_z_fat"] = np.nanmean(TM_Z[:, :, 1], axis=1)
    z_df["p05_node_z_fat"] = np.nanpercentile(fat_z_core, 5, axis=1)

    # ------------------------------------------------------------------
    # 4. Save all outputs
    # ------------------------------------------------------------------
    print("[4/4] Saving normative HDF5, NPZ, and CSV outputs...", flush=True)
    h5_out = f"{OUT}/normative_hbr_shasho_nodes_4211.h5"
    with h5py.File(h5_out, "w") as hf:
        dt_str = h5py.string_dtype(encoding="utf-8")
        hf.create_dataset("tract_names", data=np.array(tract_names, dtype=object), dtype=dt_str)
        hf.create_dataset("metric_names", data=np.array(metric_names, dtype=object), dtype=dt_str)
        hf.create_dataset("train_protocols", data=np.array(train_protocols, dtype=object), dtype=dt_str)
        hf.create_dataset("age_grid", data=AGE_GRID)
        hf.create_dataset("centiles", data=CENTILES)
        hf.create_dataset("z_node", data=Z_NODE, compression="gzip", compression_opts=1, chunks=(64, 72, 6, 100))
        hf.create_dataset("z_node_uninflated", data=ZS_NODE, compression="gzip", compression_opts=1, chunks=(64, 72, 6, 100))
        hf.create_dataset("pct_node", data=PCT_NODE, compression="gzip", compression_opts=1, chunks=(64, 72, 6, 100))
        hf.create_dataset("curves_node_f16", data=CURV_NODE, compression="gzip", compression_opts=1)
        hf.create_dataset("u_node", data=U_NODE, compression="gzip", compression_opts=1)
        hf.create_dataset("v_node", data=V_NODE, compression="gzip", compression_opts=1)
        hf.create_dataset("meta_node", data=META_NODE, compression="gzip", compression_opts=1)
        hf.attrs["n_train_cn"] = int(ref_mask.sum())
        hf.attrs["n_train_protocols"] = K

    np.savez_compressed(
        f"{OUT}/normative_hbr_shasho_tract_means.npz",
        tract_names=np.array(tract_names),
        metric_names=np.array(metric_names),
        train_protocols=np.array(train_protocols),
        age_grid=AGE_GRID,
        centiles=CENTILES,
        tmean_raw=tmean.astype(np.float32),
        tmean_z=TM_Z,
        tmean_z_uninflated=TM_ZSITE,
        tmean_pct=TM_PCT,
        tmean_harm=TM_HARM,
        tmean_curves=TM_CURV,
        tmean_u=TM_U,
        tmean_meta=TM_META,
        ref_mask=ref_mask,
    )
    z_df.to_csv(f"{OUT}/subject_global_zscores_4211.csv", index=False)
    with open(f"{OUT}/scalar_centile_curves.json", "w") as f:
        json.dump({"age_grid": AGE_GRID.tolist(), "centiles": (CENTILES * 100).tolist(), "curves": scalar_curves}, f)
    with open(f"{OUT}/hbr_shasho_summary.json", "w") as f:
        json.dump({
            "n_train_cn": int(ref_mask.sum()),
            "n_train_protocols": K,
            "train_protocols": train_protocols,
            "svm_protocol_predictability": svm_summary,
            "elapsed_s": round(time.time() - t0, 1),
        }, f, indent=2)

    print("\n--- CV Diagnostics Summary (72 tract-means median by metric) ---")
    tm_cv = cv_df[cv_df["level"] == "tract_mean"]
    print(tm_cv.groupby("metric")[["smse", "ev", "msll", "rho", "z_mean", "z_sd", "z_skew", "z_kurt", "shapiro_w", "pct_gt95", "pct_lt05"]].median().round(4).to_string())
    print("\n--- Global Scalar CV Diagnostics ---")
    sc_cv = cv_df[cv_df["level"] == "global_scalar"]
    print(sc_cv[["feature", "smse", "msll", "rho", "shapiro_w", "pct_gt95", "pct_lt05"]].to_string(index=False))
    print("\n--- Mean z_wm_fw_p95 & z_wm_fat_p05 by dx_category (QC-pass baseline) ---")
    qcb = z_df[(z_df["qc_pass_all"] == 1) & (z_df["is_baseline_scan"] == 1)]
    print(qcb.groupby("dx_category")[["z_wm_fw_p95", "z_wm_fat_p05", "mean_tract_z_fw", "mean_tract_z_fat", "pct_nodes_fw_gt95", "pct_nodes_fat_lt05"]].agg(["count", "median"]).round(3).to_string())
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
