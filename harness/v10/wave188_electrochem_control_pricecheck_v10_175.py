"""APEX-HERMES v10.175 (Wave 188): Deterministic Verification Guards.

Modules included (pure Python 3 stdlib, zero external dependencies):
1. Electrochemistry, Corrosion & Battery Engineering (SI):
   - Nernst equation with explicit ln vs log10 and K vs C unit-trap guards
   - Butler-Volmer kinetics & high-overpotential anodic/cathodic Tafel slopes (V/dec & mV/dec)
   - Faraday's law of electrolysis & ASTM G102 uniform corrosion penetration rate (SI & K1 equivalence)
   - Battery cell C-rate, ohmic terminal voltage (charge vs discharge sign guard), Joule loss & efficiency
   References: NIST CODATA 2022 (F, R), ASTM G102-23, Bard-Faulkner-White 3e, Newman-Balsara 4e, MIT 10.626.
2. Control Systems & Signal Processing (SI):
   - Canonical 2nd-order underdamped response (omega_d, Mp, tp, ts_2%, ts_5%, resonant peak guard zeta < 1/sqrt(2))
   - General n-th order Routh-Hurwitz stability array with zero-pivot & all-zero-row flags
   - Type-1 3rd-order Bode gain/phase margins (20*log10 & deg/rad guards, exact omega_pc, bisection omega_gc)
   - Nyquist-Shannon folding/aliasing frequency & N-th order Butterworth low-pass attenuation/order
   References: MIT OCW 6.302 / 2.004 / 6.003 / RES.6-DTSP (Oppenheim & Schafer), Ogata, Franklin et al.
3. PriceCheck Risk-Controlled Selective LLM Answering (arXiv:2609.37493):
   - Method-of-moments Beta-Binomial count-price fitting & tail probability (ICC overdispersion)
   - Closed-form adaptive stopping race (k, j) acceptance & expected draws + two-stage cascade pricing
   - Finite-family Learn-then-Test binomial certification F(e; n, alpha) <= delta / |G| & schedule selector
   Reference: Lee, Lee, Park, Moon, Lim (2026), arXiv:2609.37493 (github.com/js-lee-AI/PriceCheck).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

R_SI: float = 8.314462618        # Exact CODATA 2022 molar gas constant [J/(mol*K)]
F_SI: float = 96485.33212        # Exact CODATA 2022 Faraday constant [C/mol]
LN10: float = math.log(10.0)
SEC_PER_JULIAN_YEAR: float = 365.25 * 86400.0  # 31,557,600 s
ASTM_G102_K1: float = 3.27e-3    # mm*g / (uA*cm*yr)


# =============================================================================
# 1. Electrochemistry, Corrosion & Battery Engineering (SI)
# =============================================================================

def nernst_potential(
    e0_v: float,
    n_electrons: int,
    q_quotient: float,
    temperature: float = 298.15,
    t_unit: str = "K",
) -> Dict[str, float]:
    """Compute Nernst electrode/cell potential with explicit K-vs-C and ln-vs-log10 guards."""
    if n_electrons < 1:
        raise ValueError("n_electrons must be >= 1.")
    if q_quotient <= 0.0:
        raise ValueError("Reaction quotient q_quotient must be > 0.")
    if t_unit == "K":
        t_k = temperature
    elif t_unit == "C":
        t_k = temperature + 273.15
    else:
        raise ValueError(f"Unsupported t_unit: {t_unit}. Use 'K' or 'C'.")
    if t_k <= 0.0:
        raise ValueError("Absolute temperature must be > 0 K.")

    thermal_v = (R_SI * t_k) / F_SI
    nernst_dec_v = LN10 * thermal_v
    e_ln = e0_v - (thermal_v / n_electrons) * math.log(q_quotient)
    e_log10 = e0_v - (nernst_dec_v / n_electrons) * math.log10(q_quotient)
    e_missing_ln10_trap = e0_v - (thermal_v / n_electrons) * math.log10(q_quotient)

    return {
        "t_k": t_k,
        "thermal_v": thermal_v,
        "nernst_dec_v": nernst_dec_v,
        "e_v": e_ln,
        "e_log10_check_v": e_log10,
        "e_missing_ln10_trap_v": e_missing_ln10_trap,
    }


def butler_volmer_tafel(
    j0_a_m2: float,
    eta_v: float,
    alpha_a: float = 0.5,
    alpha_c: float = 0.5,
    n_electrons: int = 1,
    temperature_k: float = 298.15,
) -> Dict[str, float]:
    """Compute Butler-Volmer current density and high-overpotential Tafel slopes (per decade)."""
    if j0_a_m2 <= 0.0 or alpha_a <= 0.0 or alpha_c <= 0.0 or n_electrons < 1 or temperature_k <= 0.0:
        raise ValueError("j0, alpha_a, alpha_c, n_electrons, and temperature_k must be > 0.")

    f_over_rt = F_SI / (R_SI * temperature_k)
    j_anodic = j0_a_m2 * math.exp(alpha_a * n_electrons * f_over_rt * eta_v)
    j_cathodic = j0_a_m2 * math.exp(-alpha_c * n_electrons * f_over_rt * eta_v)
    j_net = j_anodic - j_cathodic

    b_a_v_dec = (LN10 * R_SI * temperature_k) / (alpha_a * n_electrons * F_SI)
    b_c_v_dec = (LN10 * R_SI * temperature_k) / (alpha_c * n_electrons * F_SI)
    b_a_efold_trap_v = (R_SI * temperature_k) / (alpha_a * n_electrons * F_SI)

    return {
        "j_net_a_m2": j_net,
        "j_anodic_a_m2": j_anodic,
        "j_cathodic_a_m2": j_cathodic,
        "b_a_v_dec": b_a_v_dec,
        "b_a_mv_dec": b_a_v_dec * 1000.0,
        "b_c_v_dec": b_c_v_dec,
        "b_c_mv_dec": b_c_v_dec * 1000.0,
        "b_a_efold_trap_mv": b_a_efold_trap_v * 1000.0,
    }


def faraday_corrosion_rate(
    molar_mass_kg_mol: float,
    valence_z: int,
    density_kg_m3: float,
    current_a: Optional[float] = None,
    time_s: Optional[float] = None,
    j_corr_a_m2: Optional[float] = None,
) -> Dict[str, float]:
    """Compute Faraday electrolysis mass and SI / ASTM G102 uniform corrosion penetration rate."""
    if molar_mass_kg_mol <= 0.0 or valence_z < 1 or density_kg_m3 <= 0.0:
        raise ValueError("molar_mass_kg_mol, valence_z, and density_kg_m3 must be > 0.")

    ew_g_mol_e = (molar_mass_kg_mol * 1000.0) / valence_z
    out: Dict[str, float] = {"ew_g_mol_e": ew_g_mol_e}

    if current_a is not None and time_s is not None:
        if current_a < 0.0 or time_s < 0.0:
            raise ValueError("current_a and time_s must be >= 0.")
        mass_kg = (current_a * time_s * molar_mass_kg_mol) / (valence_z * F_SI)
        out["mass_kg"] = mass_kg
        out["mass_g"] = mass_kg * 1000.0

    if j_corr_a_m2 is not None:
        if j_corr_a_m2 < 0.0:
            raise ValueError("j_corr_a_m2 must be >= 0.")
        cpr_si_mm_yr = (
            (molar_mass_kg_mol * j_corr_a_m2) / (valence_z * F_SI * density_kg_m3)
            * SEC_PER_JULIAN_YEAR
            * 1000.0
        )
        i_corr_ua_cm2 = j_corr_a_m2 * 100.0  # 1 A/m^2 = 100 uA/cm^2
        rho_g_cm3 = density_kg_m3 / 1000.0
        cr_g102_mm_yr = ASTM_G102_K1 * (i_corr_ua_cm2 / rho_g_cm3) * ew_g_mol_e
        out["cpr_si_mm_yr"] = cpr_si_mm_yr
        out["cr_astm_g102_mm_yr"] = cr_g102_mm_yr
    return out


def battery_cell_ohmic_efficiency(
    q_nom_ah: float,
    v_ocv_v: float,
    r_int_ohm: float,
    current_a: float,
    eta_coulombic: float = 1.0,
) -> Dict[str, float]:
    """Compute battery C-rate, discharge/charge voltages, Joule loss, and round-trip efficiency."""
    if q_nom_ah <= 0.0 or v_ocv_v <= 0.0 or r_int_ohm < 0.0 or current_a < 0.0:
        raise ValueError("q_nom_ah, v_ocv_v must be > 0; r_int_ohm, current_a >= 0.")
    if not (0.0 < eta_coulombic <= 1.0):
        raise ValueError("eta_coulombic must lie in (0, 1].")

    c_rate = current_a / q_nom_ah
    v_drop = current_a * r_int_ohm
    v_dis = v_ocv_v - v_drop
    v_chg = v_ocv_v + v_drop
    if v_dis <= 0.0:
        raise ValueError("Discharge terminal voltage <= 0 V (excessive current or R_int).")
    p_loss_w = (current_a ** 2) * r_int_ohm
    eta_v = v_dis / v_chg
    eta_e = eta_coulombic * eta_v

    return {
        "c_rate": c_rate,
        "v_dis_v": v_dis,
        "v_chg_v": v_chg,
        "p_loss_w": p_loss_w,
        "eta_voltaic": eta_v,
        "eta_energy": eta_e,
    }


# =============================================================================
# 2. Control Systems & Signal Processing (SI)
# =============================================================================

def second_order_underdamped(
    omega_n_rad_s: float,
    zeta: float,
    dc_gain_k: float = 1.0,
) -> Dict[str, Optional[float]]:
    """Compute canonical 2nd-order underdamped step & frequency-domain metrics."""
    if omega_n_rad_s <= 0.0:
        raise ValueError("omega_n_rad_s must be > 0.")
    if not (0.0 < zeta < 1.0):
        raise ValueError("Underdamped system requires 0 < zeta < 1.")

    sqrt_term = math.sqrt(1.0 - zeta ** 2)
    omega_d = omega_n_rad_s * sqrt_term
    mp_pct = 100.0 * math.exp(-math.pi * zeta / sqrt_term)
    t_p = math.pi / omega_d
    t_s_2pct = 4.0 / (zeta * omega_n_rad_s)
    t_s_5pct = 3.0 / (zeta * omega_n_rad_s)

    has_resonance = zeta < (1.0 / math.sqrt(2.0))
    if has_resonance:
        m_r = 1.0 / (2.0 * zeta * sqrt_term)
        m_r_db = 20.0 * math.log10(m_r)
        omega_r = omega_n_rad_s * math.sqrt(1.0 - 2.0 * (zeta ** 2))
    else:
        m_r = None
        m_r_db = None
        omega_r = None

    return {
        "dc_gain_k": dc_gain_k,
        "omega_d_rad_s": omega_d,
        "overshoot_pct": mp_pct,
        "peak_time_s": t_p,
        "settling_2pct_s": t_s_2pct,
        "settling_5pct_s": t_s_5pct,
        "m_r_lin": m_r,
        "m_r_db": m_r_db,
        "omega_r_rad_s": omega_r,
    }


def routh_hurwitz_stability(
    coeffs_desc: Sequence[float],
    tol: float = 1e-12,
) -> Dict[str, object]:
    """Build Routh-Hurwitz array for a_n*s^n + ... + a_0 = 0 with special-case flags."""
    if len(coeffs_desc) < 2:
        raise ValueError("Polynomial requires at least 2 coefficients.")
    c = [float(x) for x in coeffs_desc]
    if abs(c[0]) <= tol:
        raise ValueError("Leading coefficient a_n must be non-zero.")
    if c[0] < 0.0:
        c = [-x for x in c]

    n = len(c) - 1
    necessary_ok = all(x > tol for x in c)
    n_cols = (n + 2) // 2

    row0 = [c[i] for i in range(0, len(c), 2)]
    row1 = [c[i] for i in range(1, len(c), 2)]
    while len(row0) < n_cols:
        row0.append(0.0)
    while len(row1) < n_cols:
        row1.append(0.0)

    table: List[List[float]] = [row0, row1]
    special_flag: Optional[str] = None

    for i in range(2, n + 1):
        prev = table[i - 1]
        prev2 = table[i - 2]
        if all(abs(x) <= tol for x in prev):
            special_flag = f"ALL_ZERO_ROW at s^{n - (i - 1)}"
            break
        if abs(prev[0]) <= tol:
            special_flag = f"ZERO_PIVOT at s^{n - (i - 1)}"
            break
        new_row: List[float] = []
        pivot = prev[0]
        for j in range(n_cols - 1):
            val = (pivot * prev2[j + 1] - prev2[0] * prev[j + 1]) / pivot
            new_row.append(val)
        new_row.append(0.0)
        table.append(new_row)

    first_col = [r[0] for r in table]
    sign_changes = 0
    if special_flag is None:
        signs = [1 if v > tol else (-1 if v < -tol else 0) for v in first_col]
        for k in range(len(signs) - 1):
            if signs[k] * signs[k + 1] < 0:
                sign_changes += 1
        strictly_stable = necessary_ok and (sign_changes == 0) and all(v > tol for v in first_col)
    else:
        strictly_stable = False

    return {
        "necessary_coeffs_positive": necessary_ok,
        "special_flag": special_flag,
        "first_column": first_col,
        "rhp_sign_changes": sign_changes,
        "strictly_stable": strictly_stable,
    }


def bode_type1_third_order_margins(
    k_gain: float,
    tau1_s: float,
    tau2_s: float,
) -> Dict[str, float]:
    """Compute exact omega_pc, Gain Margin (lin & dB), omega_gc, and Phase Margin for L(s)=K/[s(t1 s+1)(t2 s+1)]."""
    if k_gain <= 0.0 or tau1_s <= 0.0 or tau2_s <= 0.0:
        raise ValueError("k_gain, tau1_s, and tau2_s must be > 0.")

    def _mag(w: float) -> float:
        return k_gain / (w * math.sqrt(1.0 + (w * tau1_s) ** 2) * math.sqrt(1.0 + (w * tau2_s) ** 2))

    def _phase_deg(w: float) -> float:
        return -90.0 - math.degrees(math.atan(w * tau1_s)) - math.degrees(math.atan(w * tau2_s))

    omega_pc = 1.0 / math.sqrt(tau1_s * tau2_s)
    gm_lin = (tau1_s + tau2_s) / (k_gain * tau1_s * tau2_s)
    gm_db = 20.0 * math.log10(gm_lin)
    gm_10log_trap_db = 10.0 * math.log10(gm_lin)

    # Monotonic bisection for |L(j*w_gc)| == 1.0
    lo = 1e-12
    hi = max(k_gain, 1.0)
    while _mag(hi) > 1.0:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _mag(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    omega_gc = 0.5 * (lo + hi)
    phase_gc_deg = _phase_deg(omega_gc)
    pm_deg = 180.0 + phase_gc_deg
    pm_rad = math.radians(pm_deg)

    return {
        "omega_pc_rad_s": omega_pc,
        "gm_lin": gm_lin,
        "gm_db": gm_db,
        "gm_10log_trap_db": gm_10log_trap_db,
        "omega_gc_rad_s": omega_gc,
        "phase_gc_deg": phase_gc_deg,
        "pm_deg": pm_deg,
        "pm_rad": pm_rad,
    }


def dsp_aliasing_butterworth(
    f_signal_hz: float,
    f_sample_hz: float,
    f_pass_hz: Optional[float] = None,
    a_pass_db: Optional[float] = None,
    f_stop_hz: Optional[float] = None,
    a_stop_db: Optional[float] = None,
    f_cutoff_hz: Optional[float] = None,
    f_eval_hz: Optional[float] = None,
) -> Dict[str, float]:
    """Compute Nyquist-Shannon folded alias frequency and optional Butterworth order/magnitude."""
    if f_signal_hz < 0.0 or f_sample_hz <= 0.0:
        raise ValueError("f_signal_hz >= 0 and f_sample_hz > 0 required.")

    # Use round-half-to-even safe nearest integer folding
    k_fold = math.floor(f_signal_hz / f_sample_hz + 0.5)
    f_alias = abs(f_signal_hz - f_sample_hz * k_fold)
    out: Dict[str, float] = {
        "f_nyquist_hz": 0.5 * f_sample_hz,
        "f_alias_hz": f_alias,
    }

    if (
        f_pass_hz is not None
        and a_pass_db is not None
        and f_stop_hz is not None
        and a_stop_db is not None
    ):
        if not (0.0 < f_pass_hz < f_stop_hz) or not (0.0 < a_pass_db < a_stop_db):
            raise ValueError("Require 0 < f_pass < f_stop and 0 < a_pass < a_stop.")
        num = math.log((10.0 ** (a_stop_db / 10.0) - 1.0) / (10.0 ** (a_pass_db / 10.0) - 1.0))
        den = 2.0 * math.log(f_stop_hz / f_pass_hz)
        n_exact = num / den
        n_order = math.ceil(n_exact)
        out["butterworth_n_exact"] = n_exact
        out["butterworth_n_order"] = float(n_order)

        if f_cutoff_hz is not None and f_eval_hz is not None:
            if f_cutoff_hz <= 0.0 or f_eval_hz < 0.0:
                raise ValueError("f_cutoff_hz > 0 and f_eval_hz >= 0 required.")
            mag = 1.0 / math.sqrt(1.0 + (f_eval_hz / f_cutoff_hz) ** (2 * n_order))
            gain_db = -10.0 * math.log10(1.0 + (f_eval_hz / f_cutoff_hz) ** (2 * n_order))
            out["butterworth_mag"] = mag
            out["butterworth_gain_db"] = gain_db
    return out


# =============================================================================
# 3. PriceCheck: Risk-Controlled Selective Answering (arXiv:2609.37493)
# =============================================================================

def pricecheck_fit_beta_binomial(
    counts: Sequence[int],
    m_draws: int,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Fit class-conditional completeness/leak p and overdispersion (ICC) rho via MoM."""
    n = len(counts)
    if n < 2 or m_draws < 1:
        raise ValueError("Require at least 2 observations and m_draws >= 1.")
    mean_c = sum(counts) / float(n)
    p = mean_c / float(m_draws)
    if m_draws == 1 or p <= 0.0 or p >= 1.0:
        return {"p": p, "rho": 0.0}
    var_c = sum((c - mean_c) ** 2 for c in counts) / float(n - 1)
    denom = m_draws * p * (1.0 - p)
    raw_rho = ((var_c / denom) - 1.0) / float(m_draws - 1)
    rho = max(0.0, min(1.0 - eps, raw_rho))
    return {"p": p, "rho": rho}


def pricecheck_bb_pmf(k: int, m: int, p: float, rho: float) -> float:
    """Beta-Binomial PMF P(M = k) collapsing to exact Binomial when rho == 0."""
    if not (0 <= k <= m):
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == m else 0.0
    if rho <= 0.0:
        return math.comb(m, k) * (p ** k) * ((1.0 - p) ** (m - k))

    kappa = (1.0 - rho) / rho
    a = p * kappa
    b = (1.0 - p) * kappa
    log_pmf = (
        math.log(math.comb(m, k))
        + math.lgamma(k + a)
        + math.lgamma(m - k + b)
        - math.lgamma(m + a + b)
        + math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
    )
    return math.exp(log_pmf)


def pricecheck_race_and_cascade(
    q2_1: float,
    q2_0: float,
    k_agree: int,
    j_refuse: int,
    m1_probe: Optional[int] = None,
    p1_1: Optional[float] = None,
    rho1_1: float = 0.0,
    p1_0: Optional[float] = None,
    rho1_0: float = 0.0,
    c1_cost: float = 0.0,
    c2_cost: float = 1.0,
    base_acc_pi: float = 0.95,
) -> Dict[str, float]:
    """Compute closed-form adaptive stopping race (k, j) and optional two-stage cascade pricing."""
    if k_agree < 1 or j_refuse < 1:
        raise ValueError("k_agree and j_refuse must be >= 1.")

    def _race(q: float) -> Tuple[float, float]:
        accept = 0.0
        exp_draws = 0.0
        for r in range(j_refuse):
            prob = math.comb(k_agree - 1 + r, r) * (q ** k_agree) * ((1.0 - q) ** r)
            accept += prob
            exp_draws += (k_agree + r) * prob
        for a in range(k_agree):
            prob = math.comb(j_refuse - 1 + a, a) * ((1.0 - q) ** j_refuse) * (q ** a)
            exp_draws += (j_refuse + a) * prob
        return accept, exp_draws

    r_acc1, r_d1 = _race(q2_1)
    r_acc0, r_d0 = _race(q2_0)

    out: Dict[str, float] = {
        "race_accept_y1": r_acc1,
        "race_exp_draws_y1": r_d1,
        "race_accept_y0": r_acc0,
        "race_exp_draws_y0": r_d0,
    }

    if m1_probe is not None and p1_1 is not None and p1_0 is not None:
        ps1_1 = pricecheck_bb_pmf(m1_probe, m1_probe, p1_1, rho1_1)
        pa1_1 = pricecheck_bb_pmf(0, m1_probe, p1_1, rho1_1)
        pb1_1 = max(0.0, 1.0 - ps1_1 - pa1_1)

        ps1_0 = pricecheck_bb_pmf(m1_probe, m1_probe, p1_0, rho1_0)
        pa1_0 = pricecheck_bb_pmf(0, m1_probe, p1_0, rho1_0)
        pb1_0 = max(0.0, 1.0 - ps1_0 - pa1_0)

        a1 = ps1_1 + pb1_1 * r_acc1
        a0 = ps1_0 + pb1_0 * r_acc0
        cost1 = c1_cost + pb1_1 * r_d1 * c2_cost
        cost0 = c1_cost + pb1_0 * r_d0 * c2_cost

        cov = base_acc_pi * a1 + (1.0 - base_acc_pi) * a0
        risk = ((1.0 - base_acc_pi) * a0) / cov if cov > 0.0 else 0.0
        mean_cost = base_acc_pi * cost1 + (1.0 - base_acc_pi) * cost0

        out.update({
            "cascade_a1": a1,
            "cascade_a0": a0,
            "pred_coverage": cov,
            "pred_selective_risk": risk,
            "pred_mean_cost": mean_cost,
        })
    return out


def pricecheck_certify_and_select(
    schedules: Sequence[Tuple[str, int, int, float]],
    n_cal_total: int,
    alpha: float = 0.015,
    delta: float = 0.05,
    family_size_g: int = 23,
    min_cov_for_cheapest: float = 0.60,
) -> Dict[str, object]:
    """Certify schedules via finite-family LTT binomial CDF F(e; n, alpha) <= delta/|G|."""
    if n_cal_total < 1 or not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0) or family_size_g < 1:
        raise ValueError("Invalid certification hyperparameters.")

    cutoff = delta / float(family_size_g)
    results: List[Dict[str, object]] = []
    certified: List[Dict[str, object]] = []

    for name, n_served, e_wrong, mean_cost in schedules:
        if n_served <= 0:
            p_val = 1.0
            is_cert = False
        else:
            p_val = sum(
                math.comb(n_served, i) * (alpha ** i) * ((1.0 - alpha) ** (n_served - i))
                for i in range(e_wrong + 1)
            )
            is_cert = p_val <= cutoff
        rec: Dict[str, object] = {
            "name": name,
            "n_served": n_served,
            "e_wrong": e_wrong,
            "coverage": n_served / float(n_cal_total),
            "mean_cost": mean_cost,
            "p_value": p_val,
            "certified": is_cert,
        }
        results.append(rec)
        if is_cert:
            certified.append(rec)

    max_cov_pick: Optional[str] = None
    cheapest_pick: Optional[str] = None
    if certified:
        best_cov = max(certified, key=lambda r: (float(r["coverage"]), -float(r["mean_cost"])))
        max_cov_pick = str(best_cov["name"])
        eligible = [r for r in certified if float(r["coverage"]) >= min_cov_for_cheapest]
        if eligible:
            best_cheap = min(eligible, key=lambda r: (float(r["mean_cost"]), -float(r["coverage"])))
            cheapest_pick = str(best_cheap["name"])

    return {
        "bonferroni_cutoff": cutoff,
        "certified_count": len(certified),
        "max_coverage_schedule": max_cov_pick,
        "cheapest_schedule": cheapest_pick,
        "schedules": results,
    }


# =============================================================================
# 12 Deterministic Selftests
# =============================================================================

def _run_selftests() -> None:
    # 1. Nernst Daniell cell (ln == log10, detects missing ln(10) trap)
    n1 = nernst_potential(e0_v=1.10, n_electrons=2, q_quotient=100.0, temperature=25.0, t_unit="C")
    assert math.isclose(n1["nernst_dec_v"], 0.059159350, rel_tol=1e-6)
    assert math.isclose(n1["e_v"], 1.040841, rel_tol=1e-5)
    assert math.isclose(n1["e_v"], n1["e_log10_check_v"], abs_tol=1e-12)
    assert math.isclose(n1["e_missing_ln10_trap_v"], 1.074307, rel_tol=1e-5)

    # 2. Butler-Volmer & Tafel slopes (per decade vs per e-fold trap)
    bv = butler_volmer_tafel(j0_a_m2=1e-3, eta_v=0.120, alpha_a=0.5, alpha_c=0.5, n_electrons=1)
    assert math.isclose(bv["j_net_a_m2"], 0.010236, rel_tol=1e-4)
    assert math.isclose(bv["b_a_mv_dec"], 118.3187, rel_tol=1e-4)
    assert math.isclose(bv["b_a_efold_trap_mv"], 51.3852, rel_tol=1e-4)

    # 3. Faraday electrolysis & ASTM G102 corrosion rate (Fe -> Fe2+)
    fc = faraday_corrosion_rate(
        molar_mass_kg_mol=0.055845, valence_z=2, density_kg_m3=7874.0,
        current_a=2.0, time_s=3600.0, j_corr_a_m2=0.10,
    )
    assert math.isclose(fc["mass_g"], 2.083654, rel_tol=1e-5)
    assert math.isclose(fc["cpr_si_mm_yr"], 0.115985, rel_tol=1e-4)
    assert math.isclose(fc["cr_astm_g102_mm_yr"], 0.115960, rel_tol=1e-4)

    # 4. Battery cell C-rate, ohmic voltages, Joule loss, round-trip efficiency
    bat = battery_cell_ohmic_efficiency(
        q_nom_ah=5.0, v_ocv_v=3.70, r_int_ohm=0.040, current_a=10.0, eta_coulombic=0.995
    )
    assert math.isclose(bat["c_rate"], 2.0, rel_tol=1e-9)
    assert math.isclose(bat["v_dis_v"], 3.30, rel_tol=1e-9)
    assert math.isclose(bat["v_chg_v"], 4.10, rel_tol=1e-9)
    assert math.isclose(bat["p_loss_w"], 4.0, rel_tol=1e-9)
    assert math.isclose(bat["eta_energy"], 0.800854, rel_tol=1e-5)

    # 5. Canonical 2nd-order underdamped response + resonance domain guard
    s2 = second_order_underdamped(omega_n_rad_s=10.0, zeta=0.5, dc_gain_k=1.0)
    assert math.isclose(s2["omega_d_rad_s"], 8.660254, rel_tol=1e-5)
    assert math.isclose(s2["overshoot_pct"], 16.303353, rel_tol=1e-5)
    assert math.isclose(s2["peak_time_s"], 0.362760, rel_tol=1e-5)
    assert math.isclose(s2["settling_2pct_s"], 0.80, rel_tol=1e-9)
    assert s2["m_r_lin"] is not None and math.isclose(s2["m_r_lin"], 1.154701, rel_tol=1e-5)
    s2_no_res = second_order_underdamped(omega_n_rad_s=10.0, zeta=0.8)
    assert s2_no_res["m_r_lin"] is None and s2_no_res["omega_r_rad_s"] is None

    # 6. Routh-Hurwitz stability array (unstable, stable, zero-pivot, all-zero-row)
    rh_u = routh_hurwitz_stability([1, 2, 3, 4, 5])
    assert rh_u["strictly_stable"] is False and rh_u["rhp_sign_changes"] == 2
    rh_s = routh_hurwitz_stability([1, 6, 11, 6])
    assert rh_s["strictly_stable"] is True and rh_s["rhp_sign_changes"] == 0
    rh_zp = routh_hurwitz_stability([1, 2, 2, 4, 1])
    assert str(rh_zp["special_flag"]).startswith("ZERO_PIVOT")
    rh_az = routh_hurwitz_stability([1, 1, 1, 1])
    assert str(rh_az["special_flag"]).startswith("ALL_ZERO_ROW")

    # 7. Type-1 3rd-order Bode gain/phase margins (20*log10 & deg guard)
    bm = bode_type1_third_order_margins(k_gain=2.0, tau1_s=0.5, tau2_s=0.2)
    assert math.isclose(bm["omega_pc_rad_s"], 3.162278, rel_tol=1e-5)
    assert math.isclose(bm["gm_lin"], 3.50, rel_tol=1e-9)
    assert math.isclose(bm["gm_db"], 10.881361, rel_tol=1e-5)
    assert math.isclose(bm["omega_gc_rad_s"], 1.522399, rel_tol=1e-5)
    assert math.isclose(bm["pm_deg"], 35.787194, rel_tol=1e-5)

    # 8. DSP Nyquist folding aliasing & Butterworth order/attenuation
    dsp = dsp_aliasing_butterworth(
        f_signal_hz=750.0, f_sample_hz=1000.0,
        f_pass_hz=1000.0, a_pass_db=1.0, f_stop_hz=2500.0, a_stop_db=40.0,
        f_cutoff_hz=1000.0, f_eval_hz=2500.0,
    )
    assert math.isclose(dsp["f_alias_hz"], 250.0, rel_tol=1e-9)
    assert dsp["butterworth_n_order"] == 6.0
    assert math.isclose(dsp["butterworth_gain_db"], -47.752874, rel_tol=1e-5)

    # 9. PriceCheck Test 1: Beta-Binomial MoM fit & unanimous tail inflation
    bb = pricecheck_fit_beta_binomial([3, 3, 3, 3, 3, 3, 2, 2, 1, 0], m_draws=3)
    assert math.isclose(bb["p"], 0.766667, rel_tol=1e-5)
    assert math.isclose(bb["rho"], 0.545549, rel_tol=1e-4)
    pmf_sum = sum(pricecheck_bb_pmf(k, 3, bb["p"], bb["rho"]) for k in range(4))
    assert math.isclose(pmf_sum, 1.0, abs_tol=1e-12)
    p_m3_bb = pricecheck_bb_pmf(3, 3, bb["p"], bb["rho"])
    p_m3_bin = pricecheck_bb_pmf(3, 3, bb["p"], 0.0)
    assert math.isclose(p_m3_bb, 0.638348, rel_tol=1e-4) and p_m3_bb > p_m3_bin

    # 10. PriceCheck Test 2: Closed-form Race(2, 3) & Two-Stage Cascade pricing
    pc_race = pricecheck_race_and_cascade(q2_1=0.701, q2_0=0.108, k_agree=2, j_refuse=3)
    assert math.isclose(pc_race["race_accept_y1"], 0.917054, rel_tol=1e-5)
    assert math.isclose(pc_race["race_exp_draws_y1"], 2.696609, rel_tol=1e-5)
    pc_casc = pricecheck_race_and_cascade(
        q2_1=0.85, q2_0=0.12, k_agree=2, j_refuse=2,
        m1_probe=3, p1_1=0.701, rho1_1=0.25, p1_0=0.108, rho1_0=0.15,
        c1_cost=3400.0, c2_cost=5384.0, base_acc_pi=1.0 - 99.0 / 2326.0,
    )
    assert math.isclose(pc_casc["pred_coverage"], 0.852139, rel_tol=1e-4)
    assert math.isclose(pc_casc["pred_selective_risk"], 0.000932, rel_tol=1e-3)
    assert math.isclose(pc_casc["pred_mean_cost"], 9006.41, rel_tol=1e-4)

    # 11. PriceCheck Test 3: Finite-family LTT binomial certification & selector
    cert = pricecheck_certify_and_select(
        schedules=[
            ("Race (2, 3)", 1494, 9, 13383.0),
            ("Probe m>=2, 1.7B", 1173, 6, 714.0),
            ("Unchecked", 1865, 85, 0.0),
            ("Small-N", 100, 2, 500.0),
        ],
        n_cal_total=1865,
        alpha=0.015,
        delta=0.05,
        family_size_g=23,
    )
    assert cert["certified_count"] == 2
    assert cert["max_coverage_schedule"] == "Race (2, 3)"
    assert cert["cheapest_schedule"] == "Probe m>=2, 1.7B"

    # 12. Safety guard check: battery discharge voltage <= 0 raises ValueError
    raised = False
    try:
        battery_cell_ohmic_efficiency(q_nom_ah=5.0, v_ocv_v=3.70, r_int_ohm=0.50, current_a=10.0)
    except ValueError:
        raised = True
    assert raised, "Excessive ohmic drop (V_dis <= 0) must raise ValueError."

    print("WAVE 188 (v10.175) SELFTESTS PASSED: 12/12")


if __name__ == "__main__":
    _run_selftests()
