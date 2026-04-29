from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "meltpoolnet_regression_updated.csv"
DEFAULT_OUT = ROOT / "outputs" / "results"

TARGETS = ["depth of meltpool", "width of melt pool", "length of melt pool"]
BASE_MODELS = ["rf", "gpr", "svr", "ridge", "lasso", "gb", "nn"]
ALL_MODELS = [*BASE_MODELS, "rhs"]
BASE_FEATURES = [
    "Power",
    "Velocity",
    "density",
    "Cp",
    "k",
    "melting T",
    "beam D",
    "layer thickness",
    "absorption coefficient 2",
]
ROS5_COLS = [
    "physplus_ros_d_um",
    "physplus_ros_w_um",
    "physplus_ros_l_um",
    "physplus_ros_tmax_proxy_k",
    "physplus_ros_grad_proxy_k_per_m",
]
MATERIALS = ["SS316L", "Ti-6Al-4V", "SS17-4PH", "IN625", "IN718", "IN738LC", "Hastelloy X", "AlSi10Mg"]
INCLUDE_PAPER_IDS = [
    1, 2, 5, 6, 8, 9, 11, 12, 14, 16, 17, 19, 20, 21, 22, 23, 24, 25,
    28, 31, 33, 34, 38, 41, 44, 45, 47, 53, 54, 56, 57, 61, 65, 70,
    71, 75, 76, 78, 79,
]
MIN_ROWS = 20

V4_PARAMS: dict[str, Any] = {
    "e_line_ref": 0.592751,
    "e_line_span": 0.612197,
    "q_area_ref": 11327330000.0,
    "q_area_span": 15806970000.0,
    "pe_ref": 5.66466,
    "pe_span": 4.912833,
    "v4_heat_base": 0.829414,
    "v4_heat_gain": 0.174591,
    "v4_shape_base": 1.264392,
    "v4_shape_gain": 0.790809,
    "v4_loss_gain": 1.186648,
    "v4_loss_ref": 0.183247,
    "v4_loss_span": 0.247846,
    "v4_r0_mult": 0.83878,
    "v4_finite_source_mode": "enhanced",
    "v4_w_beam_base": 1.298955,
    "v4_w_beam_gain": 0.725585,
    "v4_w_depth_gain": 0.700568,
    "v4_l_base": 1.027266,
    "v4_l_pe_gain": 0.099741,
    "v4_l_regime_gain": 0.488003,
    "v4_use_family_overrides": False,
    "v4_use_keyhole_branch": True,
    "v4_kh_gate_mode": "normalized_enthalpy",
    "v4_kh_materials": ["IN738LC", "IN718", "SS316L", "Ti-6Al-4V", "SS17-4PH"],
    "v4_kh_family_mode": "all",
    "v4_kh_apply_mode": "threshold",
    "v4_kh_apply_threshold": 0.640984,
    "v4_kh_hn_ref": 2.498703,
    "v4_kh_hn_span": 0.221137,
    "v4_kh_depth_gain": 0.568048,
    "v4_kh_width_mult": 1.7336825310881263,
    "v4_kh_blend_center": 0.9753637353685248,
    "v4_kh_blend_span": 0.07421737875304064,
    "v4_kh_blend_strength": 0.435373,
    "v4_kh_vap_frac": 0.1831667800513459,
}


def _sf(v: Any, d: float) -> float:
    try:
        out = float(v)
        if not np.isfinite(out):
            return float(d)
        return out
    except Exception:
        return float(d)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def _family_from_material(row: dict[str, Any]) -> str:
    mat = str(row.get("Material", "") or "").lower()
    if any(t in mat for t in ["ss", "steel", "17-4", "304", "316", "4140", "ms1", "invar"]):
        return "steel"
    if any(t in mat for t in ["in718", "in625", "in738", "hastelloy", "cmsx", "k403", "inconel"]):
        return "nickel"
    if any(t in mat for t in ["ti-6al-4v", "ti6242", "ti-45al", "ti-49al", "ti"]):
        return "titanium"
    if any(t in mat for t in ["alsi", "aa7075", "al-2.5fe", "al-c-co-fe-mn-ni", "al"]):
        return "aluminum"
    if any(t in mat for t in ["cu10sn", "hcp cu", "cu"]):
        return "copper"
    if "tungsten" in mat:
        return "refractory"
    if "we43" in mat or "mg" in mat:
        return "magnesium"
    if "tic/" in mat or "mmc" in mat or "composite" in mat:
        return "composite"
    return "other"


def _regime_score(row: dict[str, Any], params: dict[str, Any]) -> float:
    p = _sf(row.get("Power"), 0.0)
    v_mm_s = max(_sf(row.get("Velocity"), 0.0), 1e-9)
    beam_um = max(_sf(row.get("beam D"), 80.0), 10.0)
    k = max(_sf(row.get("k"), 16.0), 1e-9)
    rho = max(_sf(row.get("density"), 8000.0), 1e-9)
    cp = max(_sf(row.get("Cp"), 500.0), 1e-9)
    e_line = p / v_mm_s
    q_area = p / (np.pi * (0.5 * beam_um * 1e-6) ** 2 + 1e-18)
    alpha = k / (rho * cp)
    pe = (v_mm_s / 1000.0) * (beam_um * 1e-6) / max(2.0 * alpha, 1e-18)
    s_e = _sigmoid((e_line - _sf(params.get("e_line_ref"), 0.6)) / max(_sf(params.get("e_line_span"), 0.25), 1e-6))
    s_q = _sigmoid((q_area - _sf(params.get("q_area_ref"), 1.0e10)) / max(_sf(params.get("q_area_span"), 3.0e9), 1e-6))
    s_p = _sigmoid((pe - _sf(params.get("pe_ref"), 10.0)) / max(_sf(params.get("pe_span"), 4.0), 1e-6))
    return float(np.clip((s_e + s_q + s_p) / 3.0, 0.0, 1.0))


def _normalized_enthalpy(row: dict[str, Any], params: dict[str, Any]) -> float:
    p = max(_sf(row.get("Power"), 0.0), 0.0)
    v = max(_sf(row.get("Velocity"), 0.0), 1e-9) / 1000.0
    beam_um = max(_sf(row.get("beam D"), 80.0), 10.0)
    r_l = max(0.5 * beam_um * 1e-6, 1e-9)
    rho = max(_sf(row.get("density"), 8000.0), 1e-9)
    cp = max(_sf(row.get("Cp"), 500.0), 1e-9)
    k = max(_sf(row.get("k"), 16.0), 1e-9)
    tm = max(_sf(row.get("melting T"), 1700.0), 1e-9)
    t0 = _sf(row.get("ambient_T"), 300.0)
    eta = _sf(row.get("minimum absorptivity"), _sf(row.get("absorption coefficient"), 0.3))
    eta = float(np.clip(eta, 0.0, 1.0))
    dt = k / max(rho * cp, 1e-12)
    tm_ref = max(tm - t0, 1e-9) if bool(params.get("v4_kh_hn_use_delta_t", False)) else tm
    denom = np.pi * rho * cp * tm_ref * dt * max(v, 1e-12) * (r_l ** 3)
    return float((eta * p) / max(denom, 1e-18))


def _keyhole_score(row: dict[str, Any], params: dict[str, Any]) -> float:
    hn = _normalized_enthalpy(row, params)
    hn_ref = _sf(params.get("v4_kh_hn_ref"), 0.9)
    hn_span = max(_sf(params.get("v4_kh_hn_span"), 0.25), 1e-6)
    return float(np.clip(_sigmoid((hn - hn_ref) / hn_span), 0.0, 1.0))


def _keyhole_depth_um(row: dict[str, Any], params: dict[str, Any]) -> float:
    p = max(_sf(row.get("Power"), 0.0), 0.0)
    v = max(_sf(row.get("Velocity"), 0.0), 1e-9) / 1000.0
    beam_um = max(_sf(row.get("beam D"), 80.0), 10.0)
    rho = max(_sf(row.get("density"), 8000.0), 1e-9)
    cp = max(_sf(row.get("Cp"), 500.0), 1e-9)
    tm = _sf(row.get("melting T"), 1700.0)
    t0 = _sf(row.get("ambient_T"), 300.0)
    eta = _sf(row.get("minimum absorptivity"), _sf(row.get("absorption coefficient"), 0.3))
    eta = float(np.clip(eta, 0.0, 1.0))
    latent = max(_sf(row.get("latent_heat"), 2.7e5), 0.0)
    lvap = max(_sf(params.get("v4_kh_lvap"), 6.0e6), 0.0)
    vap_frac = float(np.clip(_sf(params.get("v4_kh_vap_frac"), 0.08), 0.0, 1.0))
    q_len = eta * p / max(v, 1e-12)
    h_vol = rho * (cp * max(tm - t0, 1e-6) + latent + vap_frac * lvap)
    a_eff = q_len / max(h_vol, 1e-12)
    w_eff = max(_sf(params.get("v4_kh_width_mult"), 0.75) * beam_um * 1e-6, 1e-9)
    return float(np.clip((a_eff / w_eff) * max(_sf(params.get("v4_kh_depth_gain"), 1.0), 0.0) * 1e6, 0.0, 1e6))


def _solve_depth_um(
    P: float,
    V: float,
    eta: float,
    k: float,
    rho: float,
    cp: float,
    latent_heat: float,
    Tm: float,
    T0: float,
    r0: float,
    k_temp_slope: float,
    cp_temp_slope: float,
    k_mult_min: float,
    k_mult_max: float,
    cp_mult_min: float,
    cp_mult_max: float,
    heat_scalar: float,
    shape_scalar: float,
    loss_scalar: float,
    loss_temp_gain: float,
    loss_temp_ref_ratio: float,
    source_sigma_mult: float,
) -> float:
    dT_melt = max(Tm - T0, 1e-6)
    dT_enthalpy = dT_melt + max(latent_heat, 0.0) / max(cp, 1e-9)
    eta_eff_0 = max(eta * heat_scalar / max(1.0 + loss_scalar, 1e-9), 0.0)
    dT_surf_0 = (eta_eff_0 * P) / max(2.0 * np.pi * k * max(r0, 1e-12), 1e-18)
    theta = float(np.clip(dT_surf_0 / dT_melt, 0.0, 2.0))
    k_eff = k * float(np.clip(1.0 + k_temp_slope * theta, k_mult_min, k_mult_max))
    cp_eff = cp * float(np.clip(1.0 + cp_temp_slope * theta, cp_mult_min, cp_mult_max))
    alpha = k_eff / max(rho * cp_eff, 1e-12)
    T_surf_0 = T0 + dT_surf_0
    over_ratio = max(T_surf_0 / max(Tm, 1e-9) - loss_temp_ref_ratio, 0.0)
    loss_eff = loss_scalar * (1.0 + loss_temp_gain * over_ratio)
    eta_eff = max(eta * heat_scalar / max(1.0 + loss_eff, 1e-9), 0.0)
    A = (eta_eff * P) / max(2.0 * np.pi * k_eff * dT_enthalpy, 1e-18)
    beta = (V / max(2.0 * alpha, 1e-18)) * max(shape_scalar, 1e-6)
    r_eff = max(r0 * max(source_sigma_mult, 1e-6), 1e-9)

    def f(z: float) -> float:
        return (A * np.exp(-beta * z) / np.sqrt(z * z + r_eff * r_eff + 1e-30)) - 1.0

    f0 = f(0.0)
    if not np.isfinite(f0) or f0 <= 0.0:
        return 0.0
    z_lo, z_hi = 0.0, max(2e-5, 20.0 * r_eff)
    f_hi = f(z_hi)
    grow = 0
    while np.isfinite(f_hi) and f_hi > 0.0 and z_hi < 0.2 and grow < 60:
        z_hi *= 1.7
        f_hi = f(z_hi)
        grow += 1
    if not np.isfinite(f_hi):
        return 0.0
    if f_hi > 0.0:
        return float(z_hi * 1e6)
    for _ in range(100):
        z_mid = 0.5 * (z_lo + z_hi)
        if f(z_mid) > 0.0:
            z_lo = z_mid
        else:
            z_hi = z_mid
    return float(0.5 * (z_lo + z_hi) * 1e6)


def baseline_triplet_v4(row: dict[str, Any], params: dict[str, Any]) -> tuple[float, float, float, float, float, float, float]:
    P = _sf(row.get("Power"), 0.0)
    v_mm_s = max(_sf(row.get("Velocity"), 0.0), 1e-9)
    V = v_mm_s / 1000.0
    k = max(_sf(row.get("k"), 16.0), 1e-9)
    rho = max(_sf(row.get("density"), 8000.0), 1e-9)
    cp = max(_sf(row.get("Cp"), 500.0), 1e-9)
    latent_heat = max(_sf(row.get("latent_heat"), 2.7e5), 0.0)
    Tm = _sf(row.get("melting T"), 1700.0)
    T0 = _sf(row.get("ambient_T"), 300.0)
    eta = _sf(row.get("minimum absorptivity"), _sf(row.get("absorption coefficient"), 0.3))
    beam_um = max(_sf(row.get("beam D"), 80.0), 10.0)
    regime = _regime_score(row, params)
    heat_scalar = _sf(params.get("v4_heat_base"), 1.0) + _sf(params.get("v4_heat_gain"), 0.35) * regime
    shape_scalar = _sf(params.get("v4_shape_base"), 1.0) + _sf(params.get("v4_shape_gain"), 0.20) * regime
    e_line = P / v_mm_s
    loss_scalar = _sf(params.get("v4_loss_gain"), 0.30) * _sigmoid((e_line - _sf(params.get("v4_loss_ref"), 0.6)) / max(_sf(params.get("v4_loss_span"), 0.25), 1e-6))
    k_temp_slope = _sf(params.get("v4_k_temp_slope"), -0.12)
    cp_temp_slope = _sf(params.get("v4_cp_temp_slope"), 0.35)
    k_mult_min = _sf(params.get("v4_k_mult_min"), 0.6)
    k_mult_max = _sf(params.get("v4_k_mult_max"), 1.5)
    cp_mult_min = _sf(params.get("v4_cp_mult_min"), 0.9)
    cp_mult_max = _sf(params.get("v4_cp_mult_max"), 2.8)
    alpha = k / max(rho * cp, 1e-12)
    pe = float(np.clip(V * (beam_um * 1e-6) / max(2.0 * alpha, 1e-18), 0.0, 80.0))
    src_mult = 1.0
    if str(params.get("v4_finite_source_mode", "base")).strip().lower() in {"enhanced", "adaptive"}:
        s_pe = _sigmoid((pe - _sf(params.get("v4_src_pe_ref"), 10.0)) / max(_sf(params.get("v4_src_pe_span"), 4.0), 1e-6))
        s_e = _sigmoid((e_line - _sf(params.get("v4_src_eline_ref"), 0.6)) / max(_sf(params.get("v4_src_eline_span"), 0.25), 1e-6))
        src_mult = (
            _sf(params.get("v4_src_base"), 1.0)
            + _sf(params.get("v4_src_regime_gain"), 0.25) * regime
            + _sf(params.get("v4_src_pe_gain"), 0.10) * s_pe
            + _sf(params.get("v4_src_eline_gain"), 0.10) * s_e
        )
    src_mult = float(np.clip(src_mult, _sf(params.get("v4_src_mult_min"), 0.8), _sf(params.get("v4_src_mult_max"), 2.2)))
    r0 = max((_sf(params.get("v4_r0_mult"), 0.6) * beam_um) * 1e-6, 5e-6)
    d_um = _solve_depth_um(
        P, V, eta, k, rho, cp, latent_heat, Tm, T0, r0,
        k_temp_slope, cp_temp_slope, k_mult_min, k_mult_max, cp_mult_min, cp_mult_max,
        heat_scalar, shape_scalar, loss_scalar,
        _sf(params.get("v4_loss_temp_gain"), 1.2),
        _sf(params.get("v4_loss_temp_ref_ratio"), 1.0),
        src_mult,
    )
    use_kh = bool(params.get("v4_use_keyhole_branch", False))
    if use_kh:
        allowed = {str(x).strip().lower() for x in params.get("v4_kh_materials", [])}
        if str(row.get("Material", "")).strip().lower() not in allowed:
            use_kh = False
    if use_kh:
        kh_s = _keyhole_score(row, params)
        if kh_s >= float(np.clip(_sf(params.get("v4_kh_apply_threshold"), 0.85), 0.0, 1.0)):
            kh_d = _keyhole_depth_um(row, params)
            kh_w = _sigmoid((kh_s - _sf(params.get("v4_kh_blend_center"), 0.55)) / max(_sf(params.get("v4_kh_blend_span"), 0.12), 1e-6))
            kh_w = float(np.clip(_sf(params.get("v4_kh_blend_strength"), 1.0) * kh_w, 0.0, 1.0))
            d_um = float((1.0 - kh_w) * d_um + kh_w * kh_d)
    w = max(
        beam_um * (_sf(params.get("v4_w_beam_base"), 0.90) + _sf(params.get("v4_w_beam_gain"), 1.00) * regime),
        _sf(params.get("v4_w_depth_gain"), 0.45) * max(d_um, 0.0) + 0.65 * beam_um,
    )
    l = max(
        w * (_sf(params.get("v4_l_base"), 1.30) + _sf(params.get("v4_l_pe_gain"), 0.16) * pe + _sf(params.get("v4_l_regime_gain"), 0.35) * regime),
        1.2 * w,
    )
    return float(np.clip(d_um, 0.0, 1e6)), float(np.clip(w, 0.0, 1e6)), float(np.clip(l, 0.0, 1e6)), float(regime), float(heat_scalar), float(shape_scalar), float(loss_scalar)


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-10)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "mape": _mape(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def _fit_direct_nn(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> dict[str, Any]:
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) <= 1e-12, 1.0, X_tr.std(axis=0))
    xtr = (X_tr - mu) / sd
    yt = np.log1p(np.maximum(y_tr, 0.0))
    ymu = float(np.mean(yt))
    ysd = float(np.std(yt))
    if ysd <= 1e-12:
        ysd = 1.0
    yn = (yt - ymu) / ysd
    use_es = int(xtr.shape[0]) >= 25
    m = MLPRegressor(
        hidden_layer_sizes=(192, 96),
        activation="relu",
        alpha=5e-4,
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=use_es,
        n_iter_no_change=20,
        validation_fraction=(0.2 if use_es else 0.1),
        random_state=int(seed),
    )
    m.fit(xtr, yn)
    return {"kind": "nn", "model": m, "mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd}


def _predict_direct(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    x = (X - bundle["mu"]) / bundle["sd"]
    pn = bundle["model"].predict(x).reshape(-1)
    p = np.expm1(np.clip(pn * bundle["ysd"] + bundle["ymu"], -20.0, 20.0))
    return np.clip(np.nan_to_num(p, nan=0.0, posinf=1e6, neginf=0.0), 0.0, 1e6)


def _fit_residual_rf(X_tr: np.ndarray, d_tr: np.ndarray, y_tr: np.ndarray, reg_tr: np.ndarray, seed: int) -> dict[str, Any]:
    r = y_tr - d_tr
    Xa = np.hstack([X_tr, d_tr.reshape(-1, 1)])
    global_model = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=int(seed), n_jobs=-1)
    global_model.fit(Xa, r)
    by_regime: dict[str, Any] = {}
    for reg in ("keyhole", "non_keyhole"):
        mask = reg_tr == reg
        if int(np.sum(mask)) >= 15:
            m = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=int(seed) + (13 if reg == "keyhole" else 17), n_jobs=-1)
            m.fit(Xa[mask], r[mask])
            by_regime[reg] = m
    return {"global": global_model, "by_regime": by_regime}


def _predict_residual_with_std(bundle: dict[str, Any], X: np.ndarray, d: np.ndarray, reg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xa = np.hstack([X, d.reshape(-1, 1)])
    out = bundle["global"].predict(Xa).reshape(-1)
    for reg_name, model in bundle["by_regime"].items():
        mask = reg == reg_name
        if np.any(mask):
            out[mask] = model.predict(np.hstack([X[mask], d[mask].reshape(-1, 1)])).reshape(-1)
    trees = bundle["global"].estimators_
    if trees:
        pred_t = np.vstack([t.predict(Xa) for t in trees])
        std = np.std(pred_t, axis=0)
    else:
        std = np.zeros(len(X), dtype=float)
    return out, std


def _fit_rhs_baseline(Xtr: np.ndarray, ytr: np.ndarray, reg_tr: np.ndarray, seed: int) -> dict[str, Any]:
    direct = _fit_direct_nn(Xtr, ytr, seed + 1)
    dtr = _predict_direct(direct, Xtr)
    resid = _fit_residual_rf(Xtr, dtr, ytr, reg_tr, seed + 2)
    idx = np.arange(len(ytr))
    rng = np.random.default_rng(seed + 3)
    rng.shuffle(idx)
    cut = max(6, int(0.75 * len(idx)))
    core, val = idx[:cut], idx[cut:]
    if len(val) < 4:
        val = idx[-4:]
        core = idx[:-4]
    d_core = _fit_direct_nn(Xtr[core], ytr[core], seed + 4)
    d_val = _predict_direct(d_core, Xtr[val])
    d_core_pred = _predict_direct(d_core, Xtr[core])
    r_core = _fit_residual_rf(Xtr[core], d_core_pred, ytr[core], reg_tr[core], seed + 5)
    rv, sv = _predict_residual_with_std(r_core, Xtr[val], d_val, reg_tr[val])
    alpha_star = np.where(np.abs(rv) > 1e-6, (ytr[val] - d_val) / rv, 0.0)
    alpha_star = np.clip(alpha_star, -0.5, 2.0)
    reg_num = np.where(reg_tr[val] == "keyhole", 1.0, 0.0)
    Xg = np.column_stack([d_val, rv, np.abs(rv), sv, np.log1p(np.maximum(d_val, 0.0)), reg_num])
    gate = RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=3, random_state=seed + 6, n_jobs=-1)
    gate.fit(Xg, alpha_star)
    return {"direct": direct, "residual": resid, "gate": gate}


def _predict_rhs_baseline(bundle: dict[str, Any], X: np.ndarray, reg: np.ndarray) -> np.ndarray:
    d = _predict_direct(bundle["direct"], X)
    r, s = _predict_residual_with_std(bundle["residual"], X, d, reg)
    reg_num = np.where(reg == "keyhole", 1.0, 0.0)
    Xg = np.column_stack([d, r, np.abs(r), s, np.log1p(np.maximum(d, 0.0)), reg_num])
    a = np.clip(bundle["gate"].predict(Xg), -0.5, 2.0)
    return np.clip(d + a * r, 0.0, 1e6)


def _fit_baseline_model(model_id: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int):
    if model_id == "rf":
        return RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=-1)
    if model_id == "gpr":
        kernel = ConstantKernel(1.0, (1e-1, 1e3)) * RBF(1.0, (1e-3, 1e3))
        return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=0.5, normalize_y=True, random_state=seed)
    if model_id == "svr":
        return SVR(C=992, kernel="rbf")
    if model_id == "ridge":
        return Ridge(alpha=0.1)
    if model_id == "lasso":
        return Lasso(alpha=0.1, max_iter=20000)
    if model_id == "gb":
        return GradientBoostingRegressor(n_estimators=489, random_state=seed)
    if model_id == "nn":
        return MLPRegressor(hidden_layer_sizes=(64, 32, 64), activation="relu", solver="adam", alpha=0.0655326529902821, max_iter=20000, random_state=seed)
    raise ValueError(model_id)


def _fit_predict_baseline(model_id: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> np.ndarray:
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) <= 1e-12, 1.0, X_tr.std(axis=0))
    model = _fit_baseline_model(model_id, X_tr, y_tr, seed)
    model.fit((X_tr - mu) / sd, y_tr)
    yp = model.predict((X_te - mu) / sd).reshape(-1)
    return np.clip(np.nan_to_num(yp, nan=0.0, posinf=1e6, neginf=0.0), 0.0, 1e6)


def _with_regime_labels(df: pd.DataFrame) -> np.ndarray:
    if "meltpool shape" not in df.columns:
        return np.array(["non_keyhole"] * len(df), dtype=object)
    s = df["meltpool shape"].astype(str).str.lower()
    return np.where(s.str.contains("keyhole", na=False), "keyhole", "non_keyhole")


def _build_filtered_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    paper_text = df["paper ID"].astype(str).str.strip()
    paper_num = pd.to_numeric(df["paper ID"], errors="coerce")
    mask = (
        (df["Process"] == "PBF")
        & (df["Sub-process"] == "SLM")
        & (df["Material"].isin(MATERIALS))
        & (paper_num.isin(INCLUDE_PAPER_IDS) | paper_text.isin({str(x) for x in INCLUDE_PAPER_IDS}))
    )
    return df.loc[mask].copy()


def _compute_ros5(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    P = pd.to_numeric(out["Power"], errors="coerce").to_numpy(float)
    k = pd.to_numeric(out["k"], errors="coerce").to_numpy(float)
    beam_um = pd.to_numeric(out["beam D"], errors="coerce").to_numpy(float)
    beam_m = np.maximum(beam_um * 1e-6, 1e-9)
    eta_min = pd.to_numeric(out.get("minimum absorptivity"), errors="coerce").to_numpy(float)
    eta_abs = pd.to_numeric(out.get("absorption coefficient"), errors="coerce").to_numpy(float)
    eta = eta_min.copy()
    bad = ~np.isfinite(eta) | (eta <= 0.0) | (eta > 1.0)
    eta[bad] = eta_abs[bad]
    bad = ~np.isfinite(eta) | (eta <= 0.0) | (eta > 1.0)
    eta[bad] = 0.3
    vals = np.zeros((len(out), 7), dtype=float)
    for i, row in out.iterrows():
        d, w, l, regime, hs, ss, ls = baseline_triplet_v4(row.to_dict(), V4_PARAMS)
        vals[out.index.get_loc(i)] = [d, w, l, regime, hs, ss, ls]
    out["physplus_ros_d_um"] = vals[:, 0]
    out["physplus_ros_w_um"] = vals[:, 1]
    out["physplus_ros_l_um"] = vals[:, 2]
    out["physplus_regime_score"] = np.clip(vals[:, 3], 0.0, 1.5)
    regime = np.clip(out["physplus_regime_score"].to_numpy(float), 0.0, 2.0)
    eta_prior = np.clip(eta * (1.0 + 0.35 * regime), 0.01, 1.0)
    out["physplus_ros_tmax_proxy_k"] = 300.0 + eta_prior * P / np.maximum(2.0 * np.pi * np.maximum(k, 1e-6) * np.maximum(beam_m, 1e-9), 1e-12)
    out["physplus_ros_grad_proxy_k_per_m"] = np.maximum(out["physplus_ros_tmax_proxy_k"].to_numpy(float) - 300.0, 0.0) / np.maximum(beam_m, 1e-9)
    return out


def _prepare_matrix(df: pd.DataFrame, target: str, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sub = df.copy()
    for col in feature_cols + [target]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    drop_cols = [c for c in feature_cols if sub[c].isna().all()]
    use_cols = [c for c in feature_cols if c not in drop_cols]
    for col in use_cols:
        med = sub[col].median()
        if not np.isnan(med):
            sub[col] = sub[col].fillna(med)
    sub = sub.dropna(subset=[target]).copy()
    X = sub[use_cols].to_numpy(float)
    if X.size:
        med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X = np.where(np.isfinite(X), X, med[np.newaxis, :])
    y = sub[target].to_numpy(float)
    return X, y, sub


def _plot_parity(df: pd.DataFrame, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.0, 4.6), dpi=180)
    ax.scatter(df["y_true"], df["y_pred"], s=16, alpha=0.65)
    vals = pd.concat([df["y_true"], df["y_pred"]], ignore_index=True).astype(float)
    vals = vals[np.isfinite(vals)]
    lo = float(vals.min())
    hi = float(vals.max())
    pad = 0.05 * max(hi - lo, 1.0)
    lo -= pad
    hi += pad
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.0)
    s = _score(df["y_true"].to_numpy(float), df["y_pred"].to_numpy(float))
    ax.set_title(f"{title}\nMAPE={s['mape']:.3f}, R2={s['r2']:.3f}, n={len(df)}", fontsize=10)
    ax.set_xlabel("Measured")
    ax.set_ylabel("Predicted")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(alpha=0.2, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_table(df: pd.DataFrame, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    view = df.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    fig_h = max(2.2, 0.38 * len(view) + 1.2)
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=180)
    ax.axis("off")
    ax.set_title(title, fontsize=12, loc="left", pad=10)
    table = ax.table(cellText=view.values, colLabels=view.columns, loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_experiment(out_dir: Path, test_size: float, random_state: int, min_rows: int) -> None:
    raw = _build_filtered_df()
    full = _compute_ros5(raw)
    metrics_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    for target in TARGETS:
        for material in sorted(full["Material"].astype(str).unique()):
            df_mat = full[full["Material"].astype(str) == material].copy()
            Xb, yb, db = _prepare_matrix(df_mat, target, BASE_FEATURES)
            Xr, yr, dr = _prepare_matrix(df_mat, target, [*BASE_FEATURES, *ROS5_COLS])
            if len(yb) < min_rows or len(yr) < min_rows:
                continue
            common = pd.Index(db.index).intersection(pd.Index(dr.index))
            if len(common) < min_rows:
                continue
            db = db.loc[common].copy()
            dr = dr.loc[common].copy()
            Xb = db[BASE_FEATURES].to_numpy(float)
            Xr = dr[[c for c in [*BASE_FEATURES, *ROS5_COLS] if c in dr.columns]].to_numpy(float)
            for j in range(Xb.shape[1]):
                if not np.isfinite(Xb[:, j]).all():
                    med = np.nanmedian(Xb[:, j])
                    Xb[:, j] = np.where(np.isfinite(Xb[:, j]), Xb[:, j], med if np.isfinite(med) else 0.0)
            for j in range(Xr.shape[1]):
                if not np.isfinite(Xr[:, j]).all():
                    med = np.nanmedian(Xr[:, j])
                    Xr[:, j] = np.where(np.isfinite(Xr[:, j]), Xr[:, j], med if np.isfinite(med) else 0.0)
            y = pd.to_numeric(db[target], errors="coerce").to_numpy(float)
            reg = _with_regime_labels(db)
            idx = np.arange(len(y))
            tr_idx, te_idx = train_test_split(idx, test_size=float(test_size), random_state=int(random_state), shuffle=True)
            row_idx_te = db.index.to_numpy()[te_idx]
            for model_id in BASE_MODELS:
                yp = _fit_predict_baseline(model_id, Xb[tr_idx], y[tr_idx], Xb[te_idx], int(random_state))
                s = _score(y[te_idx], yp)
                metrics_rows.append({"target": target, "material": material, "model": model_id, "n_total": int(len(y)), "n_test": int(len(te_idx)), "test_mae": s["mae"], "test_mape": s["mape"], "test_r2": s["r2"]})
                for i in range(len(te_idx)):
                    pred_rows.append({"target": target, "material": material, "model": model_id, "row_index": int(row_idx_te[i]), "y_true": float(y[te_idx][i]), "y_pred": float(yp[i])})
            rhs = _fit_rhs_baseline(Xr[tr_idx], y[tr_idx], reg[tr_idx], int(random_state) + 100)
            yp = _predict_rhs_baseline(rhs, Xr[te_idx], reg[te_idx])
            s = _score(y[te_idx], yp)
            metrics_rows.append({"target": target, "material": material, "model": "rhs", "n_total": int(len(y)), "n_test": int(len(te_idx)), "test_mae": s["mae"], "test_mape": s["mape"], "test_r2": s["r2"]})
            for i in range(len(te_idx)):
                pred_rows.append({"target": target, "material": material, "model": "rhs", "row_index": int(row_idx_te[i]), "y_true": float(y[te_idx][i]), "y_pred": float(yp[i])})
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(pred_rows)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "per_material_target_metrics.csv", index=False)
    pred_df.to_csv(out_dir / "predictions_test.csv", index=False)
    macro = metrics_df.groupby(["target", "model"], as_index=False).agg(macro_mae=("test_mae", "mean"), macro_mape=("test_mape", "mean"), macro_r2=("test_r2", "mean"), n_rows_eval=("n_test", "sum"), n_materials=("material", "nunique"))
    pooled_rows = []
    for (target, model), g in pred_df.groupby(["target", "model"], dropna=False):
        s = _score(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float))
        pooled_rows.append({"target": target, "model": model, "pooled_mae": s["mae"], "pooled_mape": s["mape"], "pooled_r2": s["r2"], "pooled_n": int(len(g))})
    pooled_df = pd.DataFrame(pooled_rows)
    agg = macro.merge(pooled_df, on=["target", "model"], how="left").sort_values(["target", "pooled_mape"])
    agg.to_csv(out_dir / "aggregate_by_target.csv", index=False)
    img_dir = out_dir / "presentation_images"
    (img_dir / "tables").mkdir(parents=True, exist_ok=True)
    by_target = []
    per_material = []
    for (target, model), g in pred_df.groupby(["target", "model"], dropna=False):
        s = _score(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float))
        by_target.append({"target": target, "model": model, "mae": s["mae"], "mape": s["mape"], "r2": s["r2"], "n": int(len(g))})
    for (target, material, model), g in pred_df.groupby(["target", "material", "model"], dropna=False):
        s = _score(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float))
        per_material.append({"target": target, "material": material, "model": model, "mae": s["mae"], "mape": s["mape"], "r2": s["r2"], "n": int(len(g))})
    by_target_df = pd.DataFrame(by_target).sort_values(["target", "mape"])
    per_material_df = pd.DataFrame(per_material).sort_values(["target", "material", "mape"])
    by_target_df.to_csv(img_dir / "tables" / "by_target_model_metrics.csv", index=False)
    per_material_df.to_csv(img_dir / "tables" / "per_material_model_metrics.csv", index=False)
    _plot_table(by_target_df, img_dir / "tables" / "by_target_model_metrics.png", "By Target Model Metrics")
    _plot_table(per_material_df.head(60), img_dir / "tables" / "per_material_model_metrics.png", "Per Material Model Metrics")
    label_map = {"depth of meltpool": "depth", "width of melt pool": "width", "length of melt pool": "length"}
    for target in TARGETS:
        tdir = img_dir / label_map[target]
        for model, g in pred_df[pred_df["target"] == target].groupby("model", dropna=False):
            _plot_parity(g, tdir / "combined_by_model" / f"{model}__all_materials.png", f"{target} | {model} | all materials")
        for (material, model), g in pred_df[pred_df["target"] == target].groupby(["material", "model"], dropna=False):
            _plot_parity(g, tdir / "per_material_per_model" / f"{material.replace('/', '_')}__{model}.png", f"{material} | {target} | {model}")
    summary = [
        "Unified MeltPoolNet Final Presentation Run",
        f"out_dir: {out_dir}",
        "",
        "models:",
        *[f"- {m}" for m in ALL_MODELS],
        "",
        "rhs definition:",
        "- rhs = base + Rosenthal 5 only",
        "- Rosenthal 5: physplus_ros_d_um, physplus_ros_w_um, physplus_ros_l_um, physplus_ros_tmax_proxy_k, physplus_ros_grad_proxy_k_per_m",
        "- gated residual hybrid: direct nn + residual rf + rf gate",
        "",
        "key files:",
        f"- {out_dir / 'aggregate_by_target.csv'}",
        f"- {out_dir / 'per_material_target_metrics.csv'}",
        f"- {out_dir / 'predictions_test.csv'}",
        f"- {img_dir / 'tables' / 'by_target_model_metrics.csv'}",
        f"- {img_dir / 'tables' / 'per_material_model_metrics.csv'}",
    ]
    (out_dir / "README.txt").write_text("\n".join(summary), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=0)
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    args = ap.parse_args()
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = DEFAULT_OUT / f"meltpoolnet_project_{stamp}"
    run_experiment(out_dir, float(args.test_size), int(args.random_state), int(args.min_rows))
    print(f"Saved full experiment to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
