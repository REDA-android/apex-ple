#!/usr/bin/env python3
"""
APEX-HERMES v10.166 (Wave 179) — Deterministic Verification Guards:
  1. Industrial Pipe Thermal Insulation, Multi-Layer Cylindrical Conduction +
     Radiation/Convection & Critical Radius (ASTM C680 / ASTM C1055 / Magnus-Tetens)
  2. Spur & Helical Gear Bending & Contact Stress (ANSI/AGMA 2101-D04 / 2101:2025)
  3. Anytime-Valid Optimal Stopping vs Best-of-N (Kalayci, Raman & Dughmi,
     arXiv:2510.01394)

Pure Python 3 standard library only. Zero external dependencies.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

SIGMA_SB = 5.670374419e-8  # Exact CODATA 2022 Stefan-Boltzmann [W/(m^2*K^4)]
KELVIN_OFFSET = 273.15


# =============================================================================
# PILLAR 1: INDUSTRIAL PIPE THERMAL INSULATION (ASTM C680 / ASTM C1055)
# =============================================================================

def magnus_tetens_dew_point_c(temp_c: float, rh_pct: float) -> float:
    """Alduchov & Eskridge (1996) Magnus-Tetens dew point [deg C]."""
    if not (0.0 < rh_pct <= 100.0):
        raise ValueError(f"rh_pct must be in (0, 100], got {rh_pct}")
    a, b = 17.625, 243.04
    alpha = math.log(rh_pct / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * alpha) / (a - alpha)


def linearized_radiation_coeff(t_surf_k: float, t_surr_k: float, emissivity: float) -> float:
    """Linearized radiation coefficient h_r [W/(m^2*K)] requiring Kelvin inputs."""
    if t_surf_k <= 0.0 or t_surr_k <= 0.0:
        raise ValueError("Temperatures must be strictly positive in Kelvin")
    if not (0.0 <= emissivity <= 1.0):
        raise ValueError(f"emissivity must be in [0, 1], got {emissivity}")
    return emissivity * SIGMA_SB * (t_surf_k ** 2 + t_surr_k ** 2) * (t_surf_k + t_surr_k)


def verify_pipe_insulation_astm_c680(
    r_inner_m: float,
    layers: Sequence[Tuple[float, float]],
    h_in_w_m2k: float,
    h_conv_out_w_m2k: float,
    emissivity: float,
    t_fluid_c: float,
    t_amb_c: float,
    t_surr_c: Optional[float] = None,
    rh_pct: Optional[float] = None,
    burn_limit_c: float = 60.0,
    claimed_ts_c: Optional[float] = None,
    claimed_q_prime_w_m: Optional[float] = None,
) -> Dict[str, object]:
    """
    Deterministic multi-layer cylindrical pipe thermal solver (ASTM C680):
      layers: sequence of (r_outer_m, k_w_mk) from innermost solid layer outward.
    Solves coupled nonlinear conduction + convection + T^4 radiation by bisection.
    """
    if r_inner_m <= 0.0:
        raise ValueError("r_inner_m must be > 0")
    if h_in_w_m2k <= 0.0 or h_conv_out_w_m2k <= 0.0:
        raise ValueError("Convection coefficients must be > 0")
    if t_surr_c is None:
        t_surr_c = t_amb_c

    r_conv_in = 1.0 / (2.0 * math.pi * r_inner_m * h_in_w_m2k)
    r_cond_layers: List[float] = []
    r_prev = r_inner_m
    for r_next, k_val in layers:
        if r_next <= r_prev or k_val <= 0.0:
            raise ValueError(f"Invalid layer ({r_next}, {k_val}) after r={r_prev}")
        r_cond_layers.append(math.log(r_next / r_prev) / (2.0 * math.pi * k_val))
        r_prev = r_next
    r_outer_m = r_prev
    r_internal = r_conv_in + sum(r_cond_layers)

    t_fluid_k = t_fluid_c + KELVIN_OFFSET
    t_amb_k = t_amb_c + KELVIN_OFFSET
    t_surr_k = t_surr_c + KELVIN_OFFSET

    def residual(ts_k: float) -> float:
        q_in = (t_fluid_k - ts_k) / r_internal
        q_out = 2.0 * math.pi * r_outer_m * (
            h_conv_out_w_m2k * (ts_k - t_amb_k)
            + emissivity * SIGMA_SB * (ts_k ** 4 - t_surr_k ** 4)
        )
        return q_in - q_out

    lo = max(1.0, min(t_fluid_k, t_amb_k, t_surr_k) - 10.0)
    hi = max(t_fluid_k, t_amb_k, t_surr_k) + 10.0
    f_lo, f_hi = residual(lo), residual(hi)
    if f_lo * f_hi > 0.0:
        raise RuntimeError("Bisection bracket failed to enclose surface temperature root")

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)
        if abs(f_mid) < 1e-12 or (hi - lo) < 1e-12:
            lo = hi = mid
            break
        if f_lo * f_mid <= 0.0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid

    ts_k = 0.5 * (lo + hi)
    ts_c = ts_k - KELVIN_OFFSET
    h_r = linearized_radiation_coeff(ts_k, t_surr_k, emissivity)
    h_tot = h_conv_out_w_m2k + h_r
    r_surf = 1.0 / (2.0 * math.pi * r_outer_m * h_tot)
    q_prime = (t_fluid_k - ts_k) / r_internal
    res_w_m = residual(ts_k)

    # Safety guards: OSHA/ASTM C1055 burn limit & cold-pipe condensation
    burn_pass = ts_c <= burn_limit_c
    dew_point_c: Optional[float] = None
    condensation_pass: Optional[bool] = None
    condensation_margin_c: Optional[float] = None
    if rh_pct is not None:
        dew_point_c = magnus_tetens_dew_point_c(t_amb_c, rh_pct)
        condensation_margin_c = ts_c - dew_point_c
        condensation_pass = ts_c > dew_point_c

    # Diagnostic checks for silent LLM traps
    traps: List[str] = []
    if claimed_ts_c is not None and abs(claimed_ts_c - ts_c) > 1.0:
        # Check if radiation was omitted (h_r = 0)
        r_surf_norad = 1.0 / (2.0 * math.pi * r_outer_m * h_conv_out_w_m2k)
        ts_norad_c = t_amb_c + (t_fluid_c - t_amb_c) * r_surf_norad / (r_internal + r_surf_norad)
        if emissivity > 0.1 and abs(claimed_ts_c - ts_norad_c) < 0.5:
            traps.append("MISSING_RADIATION_HR_OR_CELSIUS_T4_TRAP")
        else:
            traps.append("SURFACE_TEMP_MISMATCH")

    if claimed_q_prime_w_m is not None and abs(q_prime) > 1e-9:
        rel_err = abs(claimed_q_prime_w_m - q_prime) / abs(q_prime)
        if rel_err > 0.03:
            traps.append(f"HEAT_FLUX_MISMATCH_{rel_err*100:.1f}PCT")

    return {
        "r_outer_m": r_outer_m,
        "r_conv_in_mk_w": r_conv_in,
        "r_cond_layers_mk_w": r_cond_layers,
        "r_internal_mk_w": r_internal,
        "r_surf_mk_w": r_surf,
        "t_surf_k": ts_k,
        "t_surf_c": ts_c,
        "h_r_w_m2k": h_r,
        "h_tot_w_m2k": h_tot,
        "q_prime_w_m": q_prime,
        "residual_w_m": res_w_m,
        "burn_limit_pass": burn_pass,
        "dew_point_c": dew_point_c,
        "condensation_pass": condensation_pass,
        "condensation_margin_c": condensation_margin_c,
        "traps": traps,
    }


def critical_radius_guard(
    geometry: str,
    r_inner_m: float,
    r_outer_m: float,
    k_ins_w_mk: float,
    h_tot_w_m2k: float,
    delta_t_k: float,
) -> Dict[str, object]:
    """
    Critical radius of insulation for cylinder (k/h) vs sphere (2k/h).
    Flags when adding insulation increases heat transfer above bare pipe.
    """
    if geometry not in ("cylinder", "sphere"):
        raise ValueError("geometry must be 'cylinder' or 'sphere'")
    if r_inner_m <= 0.0 or r_outer_m < r_inner_m or k_ins_w_mk <= 0.0 or h_tot_w_m2k <= 0.0:
        raise ValueError("Invalid physical parameters for critical radius check")

    if geometry == "cylinder":
        r_crit = k_ins_w_mk / h_tot_w_m2k
        q_bare = 2.0 * math.pi * r_inner_m * h_tot_w_m2k * delta_t_k
        r_tot = math.log(r_outer_m / r_inner_m) / (2.0 * math.pi * k_ins_w_mk) + 1.0 / (
            2.0 * math.pi * r_outer_m * h_tot_w_m2k
        )
        q_ins = delta_t_k / r_tot
    else:
        r_crit = 2.0 * k_ins_w_mk / h_tot_w_m2k
        q_bare = 4.0 * math.pi * (r_inner_m ** 2) * h_tot_w_m2k * delta_t_k
        r_tot = (1.0 / r_inner_m - 1.0 / r_outer_m) / (4.0 * math.pi * k_ins_w_mk) + 1.0 / (
            4.0 * math.pi * (r_outer_m ** 2) * h_tot_w_m2k
        )
        q_ins = delta_t_k / r_tot

    heat_loss_increased = (r_outer_m > r_inner_m) and (q_ins > q_bare * (1.0 + 1e-12))
    in_amplification_zone = r_inner_m < r_outer_m <= r_crit
    return {
        "geometry": geometry,
        "r_crit_m": r_crit,
        "q_bare": q_bare,
        "q_insulated": q_ins,
        "pct_change_vs_bare": ((q_ins - q_bare) / q_bare) * 100.0 if q_bare != 0 else 0.0,
        "heat_loss_increased": heat_loss_increased,
        "in_amplification_zone": in_amplification_zone,
    }


# =============================================================================
# PILLAR 2: SPUR & HELICAL GEAR STRESS (ANSI/AGMA 2101-D04 / 2101:2025)
# =============================================================================

def agma_elastic_coefficient_ze(
    e1_mpa: float = 207000.0,
    nu1: float = 0.292,
    e2_mpa: float = 207000.0,
    nu2: float = 0.292,
) -> float:
    """Metric elastic coefficient Z_E [sqrt(MPa)]."""
    denom = math.pi * ((1.0 - nu1 ** 2) / e1_mpa + (1.0 - nu2 ** 2) / e2_mpa)
    return math.sqrt(1.0 / denom)


def agma_dynamic_factor_kv_metric(vt_m_s: float, q_v: float) -> Tuple[float, float, bool]:
    """
    ANSI/AGMA 2101-D04 metric dynamic factor K_v for Q_v in [6, 11].
    Returns (K_v, vt_max_m_s, within_limit).
    """
    if not (6.0 <= q_v <= 11.0):
        raise ValueError(f"Q_v must be in [6, 11] for standard AGMA formula, got {q_v}")
    if vt_m_s < 0.0:
        raise ValueError("Pitch-line velocity vt_m_s must be >= 0")
    b_exp = 0.25 * ((12.0 - q_v) ** (2.0 / 3.0))
    a_coef = 50.0 + 56.0 * (1.0 - b_exp)
    vt_max = ((a_coef + (q_v - 3.0)) ** 2) / 200.0
    kv = ((a_coef + math.sqrt(200.0 * vt_m_s)) / a_coef) ** b_exp
    return kv, vt_max, (vt_m_s <= vt_max)


def verify_agma_2101_gear(
    module_normal_mm: float,
    z1: int,
    z2: int,
    pressure_angle_normal_deg: float,
    face_width_b_mm: float,
    n1_rpm: float,
    helix_angle_deg: float = 0.0,
    torque1_nm: Optional[float] = None,
    power_kw: Optional[float] = None,
    q_v: float = 7.0,
    k_o: float = 1.0,
    k_s: float = 1.0,
    k_h: float = 1.0,
    k_b: float = 1.0,
    z_r: float = 1.0,
    y_j: float = 0.33,
    m_n_load_sharing: float = 1.0,
    sigma_fp_mpa: float = 400.0,
    y_n: float = 1.0,
    sigma_hp_mpa: float = 1200.0,
    z_n: float = 1.0,
    z_w: float = 1.0,
    y_theta: float = 1.0,
    y_z: float = 1.0,
    z_e_override: Optional[float] = None,
    claimed_sf: Optional[float] = None,
    claimed_sh_power: Optional[float] = None,
) -> Dict[str, object]:
    """
    Deterministic ANSI/AGMA 2101-D04 metric spur & helical gear stress & safety
    factor verifier. Enforces m_t = m_n/cos(beta), metric 200*v_t in K_v,
    Z_E in sqrt(MPa), and squared pitting safety factor S_H^2 for power/torque.
    """
    if abs(helix_angle_deg) > 50.0:
        raise ValueError("AGMA 2101 scope exclusion: helix angle > 50 deg")
    if (torque1_nm is None) == (power_kw is None):
        raise ValueError("Provide exactly one of torque1_nm or power_kw")

    beta_rad = math.radians(helix_angle_deg)
    phi_n_rad = math.radians(pressure_angle_normal_deg)
    m_t = module_normal_mm / math.cos(beta_rad)
    phi_t_rad = math.atan(math.tan(phi_n_rad) / math.cos(beta_rad))
    d_w1 = m_t * z1
    m_g = z2 / z1

    v_t = (math.pi * d_w1 * n1_rpm) / 60000.0
    if torque1_nm is not None:
        w_t = (2000.0 * torque1_nm) / d_w1
        p_kw = (w_t * v_t) / 1000.0
        t1_nm = torque1_nm
    else:
        assert power_kw is not None
        p_kw = power_kw
        w_t = (1000.0 * p_kw) / v_t
        t1_nm = (w_t * d_w1) / 2000.0

    k_v, vt_max, vt_ok = agma_dynamic_factor_kv_metric(v_t, q_v)
    z_e = z_e_override if z_e_override is not None else agma_elastic_coefficient_ze()
    z_i = (math.cos(phi_t_rad) * math.sin(phi_t_rad) / (2.0 * m_n_load_sharing)) * (
        m_g / (m_g + 1.0)
    )

    sigma_b = w_t * k_o * k_v * k_s * (1.0 / (face_width_b_mm * m_t)) * (k_h * k_b / y_j)
    sigma_c = z_e * math.sqrt(
        w_t * k_o * k_v * k_s * (k_h / (d_w1 * face_width_b_mm)) * (z_r / z_i)
    )

    s_f = (sigma_fp_mpa * y_n / (y_theta * y_z)) / sigma_b
    s_h = (sigma_hp_mpa * z_n * z_w / (y_theta * y_z)) / sigma_c
    s_h_sq = s_h ** 2  # True power/torque pitting safety factor!
    governing_mode = "pitting" if s_h_sq < s_f else "bending"

    traps: List[str] = []
    if not vt_ok:
        traps.append("PITCH_VELOCITY_EXCEEDS_AGMA_QV_LIMIT")
    if claimed_sh_power is not None:
        if abs(claimed_sh_power - s_h) < 0.02 and abs(claimed_sh_power - s_h_sq) > 0.05:
            traps.append("REPORTED_SH_INSTEAD_OF_SH_SQUARED")
    if claimed_sf is not None and abs(claimed_sf - s_f) / max(s_f, 1e-9) > 0.05:
        traps.append("BENDING_SF_MISMATCH")

    return {
        "m_t_mm": m_t,
        "phi_t_deg": math.degrees(phi_t_rad),
        "d_w1_mm": d_w1,
        "m_g": m_g,
        "v_t_m_s": v_t,
        "v_t_max_m_s": vt_max,
        "v_t_within_limit": vt_ok,
        "power_kw": p_kw,
        "torque1_nm": t1_nm,
        "w_t_n": w_t,
        "k_v": k_v,
        "z_e_sqrt_mpa": z_e,
        "z_i": z_i,
        "sigma_b_mpa": sigma_b,
        "sigma_c_mpa": sigma_c,
        "s_f": s_f,
        "s_h": s_h,
        "s_h_squared": s_h_sq,
        "governing_mode": governing_mode,
        "traps": traps,
    }


# =============================================================================
# PILLAR 3: OPTIMAL STOPPING VS BEST-OF-N (Kalayci, Raman & Dughmi, 2510.01394)
# =============================================================================

def anytime_valid_radius(n: int, delta: float) -> float:
    """Theorem 6 anytime-valid confidence radius r_delta(n) capped at 1/2."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    rad = math.sqrt((6.0 / n) * math.log((2.0 * n * (n + 1)) / delta))
    return min(0.5, rad)


def pandora_ucb_fair_cap_decision(
    samples: Sequence[float],
    cost_c: float,
    delta: float = 0.05,
) -> Dict[str, object]:
    """
    Theorem 6 anytime-valid UCB Weitzman fair-cap stopping rule:
      tau_delta^+(n) = mu_hat * (1 + r_delta(n)) * ln(mu_hat * (1 + r_delta(n)) / c)
    Stop when max(samples) >= tau_delta^+.
    """
    if not samples or cost_c <= 0.0:
        raise ValueError("samples must be non-empty and cost_c > 0")
    n = len(samples)
    mu_hat = sum(samples) / n
    r_del = anytime_valid_radius(n, delta)
    mu_ucb = mu_hat * (1.0 + r_del)
    if mu_ucb <= cost_c:
        tau_ucb = 0.0
    else:
        tau_ucb = mu_ucb * math.log(mu_ucb / cost_c)
    best_v = max(samples)
    return {
        "n": n,
        "mu_hat": mu_hat,
        "r_delta": r_del,
        "tau_ucb": tau_ucb,
        "best_v": best_v,
        "stop": best_v >= tau_ucb,
    }


def bradley_terry_acceptance_rate(v: float, kappa: float) -> float:
    """Numerically stable AR_kappa(v) = min(2 / (1 + exp(kappa - v)), 1)."""
    diff = kappa - v
    if diff <= 0.0:
        return 1.0
    if diff > 700.0:
        return 0.0
    return min(2.0 / (1.0 + math.exp(diff)), 1.0)


def target_acceptance_rate_stop(
    rewards: Sequence[float],
    delta: float = 0.05,
    alpha: float = 0.99,
    tau_target: float = 0.85,
    min_samples: int = 10,
    candidate_reward: Optional[float] = None,
) -> Dict[str, object]:
    """
    Algorithm 1 + Section 4.3 shifted-exponential right-tail UCB stopping rule.
    If candidate_reward is passed, evaluates it against the pre-update tail
    estimate kappa_ucb (avoids small-n outlier self-inflation).
    """
    n = len(rewards)
    if n < min_samples:
        return {"stop": False, "reason": "warmup", "n": n}

    med = statistics.median(rewards)
    tail_shifted = [math.exp(r - med) - 1.0 for r in rewards if r > med]
    if not tail_shifted:
        return {"stop": False, "reason": "degenerate_tail", "n": n, "median": med}

    mu_hat_shifted = sum(tail_shifted) / len(tail_shifted)
    ucb_factor = 1.0 + math.sqrt((math.log(n) * math.log(1.0 / delta)) / n)
    mu_ucb_shifted = mu_hat_shifted * ucb_factor
    kappa_ucb = med + math.log(1.0 + mu_ucb_shifted * (-math.log(1.0 - alpha)))

    eval_r = candidate_reward if candidate_reward is not None else max(rewards)
    ar = bradley_terry_acceptance_rate(eval_r, kappa_ucb)
    return {
        "stop": ar >= tau_target,
        "reason": "threshold_met" if ar >= tau_target else "continue",
        "n": n,
        "median": med,
        "mu_ucb_shifted": mu_ucb_shifted,
        "kappa_ucb": kappa_ucb,
        "eval_reward": eval_r,
        "ar": ar,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12 TESTS)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # 1. ASTM C680 BM1: Hot DN50 steam pipe + 50 mm mineral wool (matte jacket)
    b1_matte = verify_pipe_insulation_astm_c680(
        r_inner_m=0.02625,
        layers=[(0.03015, 45.0), (0.08015, 0.045)],
        h_in_w_m2k=5000.0,
        h_conv_out_w_m2k=8.0,
        emissivity=0.85,
        t_fluid_c=200.0,
        t_amb_c=25.0,
    )
    assert _approx(float(b1_matte["t_surf_c"]), 32.2403, 1e-3), b1_matte
    assert _approx(float(b1_matte["q_prime_w_m"]), 48.4902, 1e-3), b1_matte
    assert _approx(float(b1_matte["h_r_w_m2k"]), 5.2989, 1e-3), b1_matte
    assert abs(float(b1_matte["residual_w_m"])) < 1e-9
    assert b1_matte["burn_limit_pass"] is True

    # 2. ASTM C680 BM1: Bare pipe burn-limit FAIL & missing-radiation trap detection
    b1_bare = verify_pipe_insulation_astm_c680(
        r_inner_m=0.02625,
        layers=[(0.03015, 45.0)],
        h_in_w_m2k=5000.0,
        h_conv_out_w_m2k=8.0,
        emissivity=0.80,
        t_fluid_c=200.0,
        t_amb_c=25.0,
    )
    assert _approx(float(b1_bare["t_surf_c"]), 198.9401, 1e-3)
    assert _approx(float(b1_bare["q_prime_w_m"]), 622.5443, 1e-2)
    assert b1_bare["burn_limit_pass"] is False

    b1_trap = verify_pipe_insulation_astm_c680(
        r_inner_m=0.02625,
        layers=[(0.03015, 45.0), (0.08015, 0.045)],
        h_in_w_m2k=5000.0,
        h_conv_out_w_m2k=8.0,
        emissivity=0.85,
        t_fluid_c=200.0,
        t_amb_c=25.0,
        claimed_ts_c=36.7149,  # exact no-radiation value
    )
    assert "MISSING_RADIATION_HR_OR_CELSIUS_T4_TRAP" in b1_trap["traps"]

    # 3. ASTM C680 BM2: Cold DN80 chilled-water pipe anti-condensation guard
    b2_13mm_80rh = verify_pipe_insulation_astm_c680(
        r_inner_m=0.03895,
        layers=[(0.04445, 45.0), (0.05745, 0.036)],
        h_in_w_m2k=1500.0,
        h_conv_out_w_m2k=6.0,
        emissivity=0.90,
        t_fluid_c=5.0,
        t_amb_c=30.0,
        rh_pct=80.0,
    )
    assert _approx(float(b2_13mm_80rh["t_surf_c"]), 25.6510, 1e-3)
    assert _approx(float(b2_13mm_80rh["dew_point_c"]), 26.1709, 1e-3)
    assert b2_13mm_80rh["condensation_pass"] is False

    b2_25mm_80rh = verify_pipe_insulation_astm_c680(
        r_inner_m=0.03895,
        layers=[(0.04445, 45.0), (0.06945, 0.036)],
        h_in_w_m2k=1500.0,
        h_conv_out_w_m2k=6.0,
        emissivity=0.90,
        t_fluid_c=5.0,
        t_amb_c=30.0,
        rh_pct=80.0,
    )
    assert _approx(float(b2_25mm_80rh["t_surf_c"]), 27.7319, 1e-3)
    assert b2_25mm_80rh["condensation_pass"] is True

    # 4. Critical radius of insulation: cylinder (k/h = 18 mm) vs sphere (2k/h = 36 mm)
    rc_cyl = critical_radius_guard("cylinder", 0.005, 0.018, 0.18, 10.0, 60.0)
    rc_sph = critical_radius_guard("sphere", 0.005, 0.036, 0.18, 10.0, 60.0)
    assert _approx(float(rc_cyl["r_crit_m"]), 0.018, 1e-6)
    assert _approx(float(rc_cyl["q_insulated"]), 29.7503, 1e-3)
    assert rc_cyl["heat_loss_increased"] is True
    assert _approx(float(rc_sph["r_crit_m"]), 0.036, 1e-6)
    assert _approx(float(rc_sph["q_insulated"]), 0.7292, 1e-3)
    assert rc_sph["heat_loss_increased"] is True

    # 5. ANSI/AGMA 2101-D04 BM1: External Spur Gear Pinion
    g1 = verify_agma_2101_gear(
        module_normal_mm=2.5,
        z1=20,
        z2=40,
        pressure_angle_normal_deg=20.0,
        face_width_b_mm=25.0,
        n1_rpm=1500.0,
        torque1_nm=80.0,
        q_v=7.0,
        k_o=1.25,
        k_s=1.0,
        k_h=1.167,
        k_b=1.0,
        z_r=1.0,
        y_j=0.33,
        sigma_fp_mpa=440.0,
        y_n=0.94,
        sigma_hp_mpa=1551.0,
        z_n=0.948,
    )
    assert _approx(float(g1["v_t_m_s"]), 3.926991, 1e-4)
    assert _approx(float(g1["w_t_n"]), 3200.0, 1e-3)
    assert _approx(float(g1["k_v"]), 1.299312, 1e-4)
    assert _approx(float(g1["sigma_b_mpa"]), 294.0698, 1e-2)
    assert _approx(float(g1["sigma_c_mpa"]), 1277.1926, 0.05)
    assert _approx(float(g1["s_f"]), 1.4065, 1e-3)
    assert _approx(float(g1["s_h"]), 1.1512, 1e-3)
    assert _approx(float(g1["s_h_squared"]), 1.3253, 1e-3)
    assert g1["governing_mode"] == "pitting"

    # 6. ANSI/AGMA 2101-D04 BM1 Wheel: S_H vs S_H^2 trap detection
    g1_wheel = verify_agma_2101_gear(
        module_normal_mm=2.5,
        z1=20,
        z2=40,
        pressure_angle_normal_deg=20.0,
        face_width_b_mm=25.0,
        n1_rpm=1500.0,
        torque1_nm=80.0,
        q_v=7.0,
        k_o=1.25,
        k_h=1.167,
        y_j=0.33,
        sigma_hp_mpa=958.3,
        z_n=0.964,
        z_w=1.094,
        claimed_sh_power=0.7913,  # non-conservative S_H instead of S_H^2=0.6262
    )
    assert _approx(float(g1_wheel["s_h"]), 0.7913, 1e-3)
    assert _approx(float(g1_wheel["s_h_squared"]), 0.6262, 1e-3)
    assert "REPORTED_SH_INSTEAD_OF_SH_SQUARED" in g1_wheel["traps"]

    # 7. ANSI/AGMA 2101-D04 BM2: External Helical Gear (m_t != m_n, phi_t != phi_n)
    g2 = verify_agma_2101_gear(
        module_normal_mm=4.0,
        z1=22,
        z2=66,
        pressure_angle_normal_deg=20.0,
        face_width_b_mm=60.0,
        n1_rpm=1800.0,
        helix_angle_deg=20.0,
        power_kw=45.0,
        q_v=9.0,
        k_o=1.0,
        k_h=1.25,
        y_j=0.48,
        m_n_load_sharing=0.65,
        sigma_fp_mpa=340.0,
        sigma_hp_mpa=1050.0,
    )
    assert _approx(float(g2["m_t_mm"]), 4.256711, 1e-4)
    assert _approx(float(g2["phi_t_deg"]), 21.172832, 1e-4)
    assert _approx(float(g2["d_w1_mm"]), 93.6476, 1e-3)
    assert _approx(float(g2["w_t_n"]), 5098.5247, 1e-2)
    assert _approx(float(g2["sigma_b_mpa"]), 65.2160, 1e-2)
    assert _approx(float(g2["sigma_c_mpa"]), 513.5564, 0.05)
    assert _approx(float(g2["s_h_squared"]), 4.1803, 1e-2)
    assert g2["governing_mode"] == "pitting"

    # 8. ANSI/AGMA 2101 scope & velocity limit guards
    g_fast = verify_agma_2101_gear(
        module_normal_mm=2.5,
        z1=20,
        z2=40,
        pressure_angle_normal_deg=20.0,
        face_width_b_mm=25.0,
        n1_rpm=12000.0,  # v_t = 31.4 m/s > vt_max = 23.85 m/s for Q_v=7
        torque1_nm=40.0,
        q_v=7.0,
    )
    assert g_fast["v_t_within_limit"] is False
    assert "PITCH_VELOCITY_EXCEEDS_AGMA_QV_LIMIT" in g_fast["traps"]

    # 9. arXiv:2510.01394 Theorem 6: Anytime-valid UCB fair-cap stopping rule
    t6 = pandora_ucb_fair_cap_decision(
        [1.0, 2.0, 1.5, 2.5, 3.0, 0.5, 1.0, 4.0, 2.0, 2.5],
        cost_c=0.2,
        delta=0.05,
    )
    assert _approx(float(t6["mu_hat"]), 2.0, 1e-6)
    assert _approx(float(t6["r_delta"]), 0.5, 1e-6)
    assert _approx(float(t6["tau_ucb"]), 8.124151, 1e-4)
    assert t6["stop"] is False

    # 10. arXiv:2510.01394 Section 4.3: Low stream continues, strong online candidate stops
    low_stream = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
    r_cont = target_acceptance_rate_stop(low_stream, delta=0.05, alpha=0.99, tau_target=0.85)
    assert r_cont["stop"] is False
    assert _approx(float(r_cont["kappa_ucb"]), 1.237966, 1e-4)
    assert _approx(float(r_cont["ar"]), 0.737322, 1e-4)

    r_stop = target_acceptance_rate_stop(
        low_stream, delta=0.05, alpha=0.99, tau_target=0.85, candidate_reward=1.5
    )
    assert r_stop["stop"] is True
    assert _approx(float(r_stop["ar"]), 1.0, 1e-6)

    # 11. arXiv:2510.01394 Small-n outlier self-inflation vs pre-update guard
    inflated_stream = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 3.5]
    r_infl = target_acceptance_rate_stop(inflated_stream, delta=0.05, alpha=0.99, tau_target=0.85)
    assert r_infl["stop"] is False  # Self-inflation raises kappa_ucb to ~4.023
    assert _approx(float(r_infl["kappa_ucb"]), 4.023308, 1e-3)

    # 12. arXiv:2510.01394 Edge cases (large n shrinkage, infeasible cost, extreme logits, degenerate tail)
    assert _approx(anytime_valid_radius(500, 0.05), 0.439819, 1e-4)
    t6_infeas = pandora_ucb_fair_cap_decision([0.1, 0.2], cost_c=10.0, delta=0.05)
    assert t6_infeas["tau_ucb"] == 0.0 and t6_infeas["stop"] is True
    assert bradley_terry_acceptance_rate(1000.0, 500.0) == 1.0
    assert bradley_terry_acceptance_rate(-1000.0, 500.0) == 0.0
    assert bradley_terry_acceptance_rate(42.0, 42.0) == 1.0
    r_deg = target_acceptance_rate_stop([1.0] * 12)
    assert r_deg["stop"] is False and r_deg["reason"] == "degenerate_tail"

    print("wave179_insulation_gears_calib_v10_166: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
