#!/usr/bin/env python3
"""
APEX-HERMES v10.168 (Wave 181) — Deterministic Verification Guards:
  1. Dynamic Wind Loads (ASCE 7-22 Ch. 26-29 recalibrated K_z=2.41 & relocated K_d)
     & von Karman Vortex Shedding / Scruton Number (EN 1991-1-4 Annex E)
  2. Differential-Pressure Orifice Flow Metering (ISO 5167-2:2022 Reader-Harris/
     Gallagher iterative C <-> Re_D, expansibility epsilon, permanent loss)
  3. BOSS: Token-Budgeted Online Sampling and Selection (Chang et al.,
     arXiv:2610.26383)

Pure Python 3 standard library only. Zero external dependencies.
"""

from __future__ import annotations

import collections
import math
from typing import Dict, List, Optional, Sequence, Tuple

# ASCE 7-22 Table 26.11-1 SI terrain exposure constants: (alpha, z_g_m, z_min_m)
ASCE_7_22_EXPOSURE_SI: Dict[str, Tuple[float, float, float]] = {
    "B": (7.5, 1000.0, 9.14),
    "C": (9.8, 750.0, 4.57),
    "D": (11.5, 590.0, 2.13),
}

# ASCE 7-16 legacy constants (used only for silent-trap detection)
ASCE_7_16_EXPOSURE_SI: Dict[str, Tuple[float, float, float]] = {
    "B": (7.0, 365.76, 9.14),
    "C": (9.5, 274.32, 4.57),
    "D": (11.5, 213.36, 2.13),
}


# =============================================================================
# PILLAR 1: ASCE 7-22 WIND LOADS & EN 1991-1-4 ANNEX E VORTEX SHEDDING
# =============================================================================

def asce_7_22_kz(z_m: float, exposure: str) -> float:
    """ASCE 7-22 Table 26.10-1 Note 1 SI velocity pressure exposure coefficient."""
    exp_key = exposure.upper()
    if exp_key not in ASCE_7_22_EXPOSURE_SI:
        raise ValueError(f"Unsupported exposure '{exposure}'; use B, C, or D")
    if z_m < 0.0:
        raise ValueError("Height z_m must be >= 0")
    alpha, z_g, _ = ASCE_7_22_EXPOSURE_SI[exp_key]
    z_eff = max(z_m, 4.6)
    if z_eff >= z_g:
        return 2.41
    return 2.41 * ((z_eff / z_g) ** (2.0 / alpha))


def verify_asce_7_22_wind_load(
    v_m_s: float,
    z_m: float,
    exposure: str,
    z_e_m: float = 0.0,
    k_zt: float = 1.0,
    k_d: float = 0.85,
    g_gust: float = 0.85,
    c_p_or_cf: float = 0.80,
    area_af_m2: Optional[float] = None,
    gc_pi: Optional[float] = None,
    claimed_qz_pa: Optional[float] = None,
    claimed_pressure_pa: Optional[float] = None,
) -> Dict[str, object]:
    """
    ASCE 7-22 Eq. 26.10-1 SI velocity pressure q_z = 0.613*K_z*K_zt*K_e*V^2
    (K_d removed from q_z and applied explicitly in Eq. 27.3-1 / Eq. 29.4-1).
    """
    if v_m_s <= 0.0 or k_zt <= 0.0 or not (0.0 < k_d <= 1.0):
        raise ValueError("Invalid ASCE 7-22 wind parameters")

    k_z = asce_7_22_kz(z_m, exposure)
    k_e = math.exp(-0.000119 * z_e_m)
    q_z_pa = 0.613 * k_z * k_zt * k_e * (v_m_s ** 2)

    # Design pressure (MWFRS Eq. 27.3-1) or chimney/structure force (Eq. 29.4-1)
    p_design_pa: Optional[float] = None
    f_design_n: Optional[float] = None
    if gc_pi is not None:
        p_design_pa = q_z_pa * k_d * (g_gust * c_p_or_cf - gc_pi)
    else:
        p_design_pa = q_z_pa * k_d * g_gust * c_p_or_cf
    if area_af_m2 is not None:
        f_design_n = p_design_pa * area_af_m2

    # Silent LLM trap detection
    traps: List[str] = []
    if claimed_qz_pa is not None:
        if abs(claimed_qz_pa - q_z_pa * (0.00256 / 0.613)) / max(claimed_qz_pa, 1e-9) < 0.05:
            traps.append("US_CUSTOMARY_0_00256_WITH_SI_MS_TRAP")
        elif abs(claimed_qz_pa - q_z_pa * k_d) / q_z_pa < 0.015 and k_d < 0.99:
            traps.append("ASCE_7_16_KD_INCLUDED_IN_QZ_TRAP")
        elif z_e_m >= 500.0 and abs(claimed_qz_pa - q_z_pa / k_e) / q_z_pa < 0.02:
            traps.append("OMITTED_ELEVATION_FACTOR_KE_TRAP")
    if claimed_pressure_pa is not None and p_design_pa is not None and abs(p_design_pa) > 1e-9:
        if k_d < 0.99 and abs(claimed_pressure_pa - p_design_pa * k_d) / abs(p_design_pa) < 0.02:
            traps.append("DOUBLE_COUNTED_KD_TRAP")
        elif k_d < 0.99 and abs(claimed_pressure_pa - p_design_pa / k_d) / abs(p_design_pa) < 0.02:
            traps.append("OMITTED_KD_IN_DESIGN_PRESSURE_TRAP")

    return {
        "k_z": k_z,
        "k_e": k_e,
        "q_z_pa": q_z_pa,
        "p_design_pa": p_design_pa,
        "f_design_n": f_design_n,
        "traps": traps,
    }


def verify_en1991_vortex_shedding(
    b_width_m: float,
    n_freq_hz: float,
    delta_s_log_dec: float,
    m_equiv_kg_m: float,
    v_m_s: float,
    section_shape: str = "circular",
    rho_air_kg_m3: float = 1.25,
    claimed_sc: Optional[float] = None,
) -> Dict[str, object]:
    """
    EN 1991-1-4 Annex E von Karman vortex shedding check:
      v_crit = b * n / St (St=0.18 circular, 0.12 sharp square)
      Sc = 2 * delta_s * m_e / (rho * b^2)
      Lock-in assessment required when v_crit < 1.25 * v_m.
    """
    st_map = {"circular": 0.18, "square": 0.12}
    if section_shape not in st_map:
        raise ValueError("section_shape must be 'circular' or 'square'")
    if b_width_m <= 0.0 or n_freq_hz <= 0.0 or delta_s_log_dec <= 0.0 or m_equiv_kg_m <= 0.0:
        raise ValueError("Invalid vortex shedding parameters")

    st = st_map[section_shape]
    v_crit = (b_width_m * n_freq_hz) / st
    sc = (2.0 * delta_s_log_dec * m_equiv_kg_m) / (rho_air_kg_m3 * (b_width_m ** 2))
    lock_in_check_required = v_crit < 1.25 * v_m_s

    traps: List[str] = []
    if claimed_sc is not None:
        if abs(claimed_sc - 0.5 * sc) / sc < 0.02:
            traps.append("OMITTED_FACTOR_2_IN_SCRUTON_TRAP")
        elif abs(claimed_sc - sc / (2.0 * math.pi)) / sc < 0.02:
            traps.append("DAMPING_RATIO_ZETA_INSTEAD_OF_LOG_DEC_TRAP")

    return {
        "strouhal": st,
        "v_crit_m_s": v_crit,
        "v_threshold_m_s": 1.25 * v_m_s,
        "lock_in_check_required": lock_in_check_required,
        "scruton_sc": sc,
        "traps": traps,
    }


# =============================================================================
# PILLAR 2: ISO 5167-2:2022 ORIFICE PLATE FLOW METERING (RHG EQUATION)
# =============================================================================

def rhg_discharge_coefficient(
    beta: float,
    re_d: float,
    d_pipe_m: float,
    tap_type: str = "flange",
) -> float:
    """Exact Reader-Harris/Gallagher (1998) ISO 5167-2:2022 discharge coeff C."""
    if not (0.10 <= beta <= 0.75) or re_d <= 0.0 or d_pipe_m <= 0.0:
        raise ValueError("Parameters outside ISO 5167-2 RHG domain")
    d_mm = d_pipe_m * 1000.0
    if tap_type == "corner":
        l1, l2_p = 0.0, 0.0
    elif tap_type == "flange":
        l1 = l2_p = 25.4 / d_mm
    elif tap_type == "d_d2":
        l1, l2_p = 1.0, 0.47
    else:
        raise ValueError("tap_type must be 'corner', 'flange', or 'd_d2'")

    a_term = (19000.0 * beta / re_d) ** 0.8
    m2_p = (2.0 * l2_p) / (1.0 - beta)
    c_val = (
        0.5961
        + 0.0261 * (beta ** 2)
        - 0.216 * (beta ** 8)
        + 0.000521 * ((1e6 * beta / re_d) ** 0.7)
        + (0.0188 + 0.0063 * a_term) * (beta ** 3.5) * ((1e6 / re_d) ** 0.3)
        + (0.043 + 0.080 * math.exp(-10.0 * l1) - 0.123 * math.exp(-7.0 * l1))
        * (1.0 - 0.11 * a_term)
        * ((beta ** 4) / (1.0 - beta ** 4))
        - 0.031 * (m2_p - 0.8 * (m2_p ** 1.1)) * (beta ** 1.3)
    )
    if d_mm < 71.12:
        c_val += 0.011 * (0.75 - beta) * (2.8 - d_mm / 25.4)
    return c_val


def verify_iso5167_orifice_flow(
    d_pipe_m: float,
    d_orifice_m: float,
    dp_pa: float,
    rho1_kg_m3: float,
    mu_pa_s: float,
    tap_type: str = "flange",
    p1_pa: Optional[float] = None,
    kappa_isentropic: Optional[float] = None,
    claimed_qm_kg_s: Optional[float] = None,
) -> Dict[str, object]:
    """
    Deterministic ISO 5167-2:2022 orifice plate mass-flow solver with fixed-point
    C <-> Re_D iteration, gas expansibility epsilon, and exact permanent loss.
    """
    beta = d_orifice_m / d_pipe_m
    d_mm = d_pipe_m * 1000.0
    d_orif_mm = d_orifice_m * 1000.0
    if not (0.10 <= beta <= 0.75) or d_orif_mm < 12.5 or not (50.0 <= d_mm <= 1000.0):
        raise ValueError("Orifice geometry outside ISO 5167-2:2022 limits")
    if dp_pa <= 0.0 or rho1_kg_m3 <= 0.0 or mu_pa_s <= 0.0:
        raise ValueError("Fluid properties / delta-p must be > 0")

    e_v = 1.0 / math.sqrt(1.0 - beta ** 4)
    if p1_pa is not None and kappa_isentropic is not None:
        tau = (p1_pa - dp_pa) / p1_pa
        if tau < 0.75:
            raise ValueError(f"p2/p1={tau:.4f} < 0.75 violates ISO 5167-2 limit")
        epsilon = 1.0 - (0.351 + 0.256 * (beta ** 4) + 0.93 * (beta ** 8)) * (
            1.0 - (tau ** (1.0 / kappa_isentropic))
        )
    else:
        epsilon = 1.0

    # Fixed-point iteration C <-> Re_D
    c_curr = 0.60
    qm = 0.0
    re_d = 0.0
    iters = 0
    area_d = 0.25 * math.pi * (d_orifice_m ** 2)
    base_flow = e_v * epsilon * area_d * math.sqrt(2.0 * dp_pa * rho1_kg_m3)
    for it in range(1, 51):
        iters = it
        qm = c_curr * base_flow
        re_d = (4.0 * qm) / (math.pi * mu_pa_s * d_pipe_m)
        c_next = rhg_discharge_coefficient(beta, re_d, d_pipe_m, tap_type)
        if abs(c_next - c_curr) < 1e-12:
            c_curr = c_next
            qm = c_curr * base_flow
            re_d = (4.0 * qm) / (math.pi * mu_pa_s * d_pipe_m)
            break
        c_curr = c_next

    # ISO 5167-2 minimum Re_D check
    if tap_type == "flange":
        re_min = max(5000.0, 170.0 * (beta ** 2) * d_mm)
    else:
        re_min = 5000.0 if beta <= 0.56 else 16000.0 * (beta ** 2)
    re_valid = re_d >= re_min

    # Permanent pressure loss (ISO 5167-2 §5.4.1)
    rad = math.sqrt(1.0 - (beta ** 4) * (1.0 - c_curr ** 2))
    loss_ratio = (rad - c_curr * (beta ** 2)) / (rad + c_curr * (beta ** 2))
    dp_perm_pa = loss_ratio * dp_pa

    traps: List[str] = []
    if not re_valid:
        traps.append("REYNOLDS_BELOW_ISO5167_MIN")
    if claimed_qm_kg_s is not None:
        if abs(claimed_qm_kg_s - qm / e_v) / qm < 0.015:
            traps.append("OMITTED_VELOCITY_OF_APPROACH_EV_TRAP")
        elif epsilon < 0.99 and abs(claimed_qm_kg_s - qm / epsilon) / qm < 0.015:
            traps.append("OMITTED_GAS_EXPANSIBILITY_EPSILON_TRAP")

    return {
        "beta": beta,
        "e_v": e_v,
        "epsilon": epsilon,
        "c_discharge": c_curr,
        "q_m_kg_s": qm,
        "re_d": re_d,
        "re_min": re_min,
        "re_valid": re_valid,
        "iterations": iters,
        "perm_loss_ratio": loss_ratio,
        "dp_perm_pa": dp_perm_pa,
        "traps": traps,
    }


# =============================================================================
# PILLAR 3: BOSS — TOKEN-BUDGETED ONLINE SAMPLING & SELECTION (arXiv:2610.26383)
# =============================================================================

def boss_stage1_decision(
    answers: Sequence[Optional[str]],
    used_tokens: int,
    budget_b: int,
    judge_prompt_tokens: int,
    l_judge: int = 4,
    tau_cons: float = 0.70,
    m_gap: int = 2,
    w_window: int = 4,
    rho_novel: float = 0.25,
) -> Dict[str, object]:
    """
    BOSS Stage I (Eqs. 3-6, 9-13): consensus early return vs novelty-triggered
    switch to Stage II adjudication, gated by worst-case judge token feasibility.
    """
    parsed = [a for a in answers if a is not None]
    n_parsed = len(parsed)
    counts = collections.Counter(parsed)
    top2 = counts.most_common(2)
    if top2:
        best_ans, n1 = top2[0]
        n2 = top2[1][1] if len(top2) > 1 else 0
        cons_ratio = n1 / n_parsed
        gap = n1 - n2
    else:
        best_ans, cons_ratio, gap = None, 0.0, 0

    if n_parsed > 0 and cons_ratio >= tau_cons and gap >= m_gap:
        return {
            "action": "RETURN",
            "answer": best_ans,
            "cons_ratio": cons_ratio,
            "gap": gap,
            "novelty": None,
        }

    t = len(answers)
    novelty: Optional[float] = None
    if t >= w_window:
        u_all = {a for a in answers if a is not None}
        u_prev = {a for a in answers[: t - w_window] if a is not None}
        novelty = len(u_all - u_prev) / w_window
        judge_feasible = (used_tokens + judge_prompt_tokens + l_judge) <= budget_b
        if novelty <= rho_novel and len(u_all) >= 2 and judge_feasible:
            return {
                "action": "ADJUDICATE",
                "answer": None,
                "cons_ratio": cons_ratio,
                "gap": gap,
                "novelty": novelty,
            }

    return {
        "action": "GENERATE",
        "answer": None,
        "cons_ratio": cons_ratio,
        "gap": gap,
        "novelty": novelty,
    }


def boss_stage2_ucb_prune(
    hypotheses: Sequence[str],
    wins: Dict[str, float],
    matches: Dict[str, int],
    stage1_freq: Dict[str, int],
    rep_len: Dict[str, int],
    alpha: float = 1.0,
    delta: float = 0.05,
) -> Dict[str, object]:
    """
    BOSS Stage II (Eqs. 20-27): smoothed win-rate p_hat, Hoeffding radius r,
    UCB/LCB pruning, next-pair UCB scheduling, and deterministic tie-breaking.
    """
    h_size = len(hypotheses)
    if h_size == 0:
        raise ValueError("hypotheses must be non-empty")
    log_term = math.log((2.0 * h_size) / delta)

    stats: Dict[str, Dict[str, float]] = {}
    for h in hypotheses:
        w_a = wins.get(h, 0.0)
        g_a = matches.get(h, 0)
        p_hat = (w_a + alpha) / (g_a + 2.0 * alpha)
        r_a = math.sqrt(log_term / (2.0 * (g_a + 1)))
        ucb = min(1.0, p_hat + r_a)
        lcb = max(0.0, p_hat - r_a)
        stats[h] = {"p_hat": p_hat, "r": r_a, "ucb": ucb, "lcb": lcb}

    ell_star = max(stats[h]["lcb"] for h in hypotheses)
    active = [h for h in hypotheses if stats[h]["ucb"] >= ell_star]
    if not active:
        active = [max(hypotheses, key=lambda h: stats[h]["ucb"])]

    # Deterministic tie-break: (-p_hat, -stage1_freq, rep_len, lex)
    best_answer = min(
        active,
        key=lambda h: (-stats[h]["p_hat"], -stage1_freq.get(h, 0), rep_len.get(h, 0), h),
    )

    next_pair: Optional[Tuple[str, str]] = None
    if len(active) >= 2:
        ranked_ucb = sorted(
            active,
            key=lambda h: (-stats[h]["ucb"], -stage1_freq.get(h, 0), rep_len.get(h, 0), h),
        )
        next_pair = (ranked_ucb[0], ranked_ucb[1])

    return {
        "ell_star": ell_star,
        "stats": stats,
        "active_after_prune": active,
        "next_pair": next_pair,
        "best_answer": best_answer,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12 TESTS)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # 1. ASCE 7-22 BM1: High-altitude chimney (Exp B, z=20m, z_e=2000m, V=50m/s)
    w1 = verify_asce_7_22_wind_load(
        v_m_s=50.0, z_m=20.0, exposure="B", z_e_m=2000.0,
        k_zt=1.0, k_d=1.0, g_gust=0.85, c_p_or_cf=0.60, area_af_m2=80.0,
    )
    assert _approx(float(w1["k_e"]), 0.788203, 1e-5)
    assert _approx(float(w1["k_z"]), 0.849099, 1e-5)
    assert _approx(float(w1["q_z_pa"]), 1025.6443, 1e-2)
    assert _approx(float(w1["f_design_n"]), 41846.29, 0.1)

    # 2. ASCE 7-22 BM2: Enclosed building MWFRS (Exp C, z=15m, V=50m/s, Kd=0.85)
    w2 = verify_asce_7_22_wind_load(
        v_m_s=50.0, z_m=15.0, exposure="C", z_e_m=0.0,
        k_zt=1.0, k_d=0.85, g_gust=0.85, c_p_or_cf=0.80, gc_pi=-0.18,
    )
    assert _approx(float(w2["k_z"]), 1.084647, 1e-5)
    assert _approx(float(w2["q_z_pa"]), 1662.2217, 1e-2)
    assert _approx(float(w2["p_design_pa"]), 1215.0841, 1e-2)

    # 3. ASCE 7-22 silent traps: US 0.00256 in SI & double-counted Kd
    w_trap1 = verify_asce_7_22_wind_load(
        v_m_s=50.0, z_m=20.0, exposure="B", z_e_m=2000.0, claimed_qz_pa=4.2833,
    )
    assert "US_CUSTOMARY_0_00256_WITH_SI_MS_TRAP" in w_trap1["traps"]
    w_trap2 = verify_asce_7_22_wind_load(
        v_m_s=50.0, z_m=15.0, exposure="C", k_d=0.85, g_gust=0.85,
        c_p_or_cf=0.80, gc_pi=-0.18, claimed_pressure_pa=1215.0841 * 0.85,
    )
    assert "DOUBLE_COUNTED_KD_TRAP" in w_trap2["traps"]

    # 4. EN 1991-1-4 Annex E BM3: Circular steel chimney vortex shedding & Scruton trap
    vs = verify_en1991_vortex_shedding(
        b_width_m=1.8, n_freq_hz=0.90, delta_s_log_dec=0.02,
        m_equiv_kg_m=450.0, v_m_s=25.0, section_shape="circular",
        claimed_sc=2.222222,  # omitted factor of 2
    )
    assert _approx(float(vs["v_crit_m_s"]), 9.0, 1e-5)
    assert _approx(float(vs["scruton_sc"]), 4.444444, 1e-5)
    assert vs["lock_in_check_required"] is True
    assert "OMITTED_FACTOR_2_IN_SCRUTON_TRAP" in vs["traps"]

    # 5. ISO 5167-2:2022 RHG exact 8-decimal reference table checks (incl. small-pipe term)
    assert _approx(rhg_discharge_coefficient(0.5, 1e6, 0.2, "corner"), 0.60377709, 1e-7)
    assert _approx(rhg_discharge_coefficient(0.7, 1e5, 0.2, "flange"), 0.61104093, 1e-7)
    assert _approx(rhg_discharge_coefficient(0.2, 1e4, 0.2, "d_d2"), 0.60091917, 1e-7)
    c_small_diff = (
        rhg_discharge_coefficient(0.5, 1e5, 0.0525, "corner")
        - (rhg_discharge_coefficient(0.5, 1e5, 0.2, "corner"))
    )
    assert _approx(c_small_diff, 0.00201594, 1e-7)

    # 6. ISO 5167-2 BM1: Liquid water orifice (NPS 4 Sch 40, flange taps)
    fl1 = verify_iso5167_orifice_flow(
        d_pipe_m=0.10226, d_orifice_m=0.05113, dp_pa=25000.0,
        rho1_kg_m3=998.21, mu_pa_s=1.002e-3, tap_type="flange",
    )
    assert _approx(float(fl1["c_discharge"]), 0.60593833, 1e-6)
    assert _approx(float(fl1["q_m_kg_s"]), 9.077792, 1e-4)
    assert _approx(float(fl1["re_d"]), 112802.01, 0.5)
    assert _approx(float(fl1["dp_perm_pa"]), 18306.1, 1.0)
    assert fl1["re_valid"] is True

    # 7. ISO 5167-2 BM2: Compressible natural gas orifice (p2/p1=0.85, flange taps)
    fl2 = verify_iso5167_orifice_flow(
        d_pipe_m=0.15408, d_orifice_m=0.09245, dp_pa=75000.0,
        rho1_kg_m3=3.605454, mu_pa_s=1.1e-5, tap_type="flange",
        p1_pa=500000.0, kappa_isentropic=1.30,
    )
    assert _approx(float(fl2["epsilon"]), 0.95301670, 1e-6)
    assert _approx(float(fl2["c_discharge"]), 0.60461795, 1e-6)
    assert _approx(float(fl2["q_m_kg_s"]), 3.048978, 1e-4)
    assert _approx(float(fl2["dp_perm_pa"]), 47228.1, 2.0)

    # 8. ISO 5167-2 silent traps: omitted E_v and omitted gas expansibility epsilon
    fl_t1 = verify_iso5167_orifice_flow(
        d_pipe_m=0.10226, d_orifice_m=0.05113, dp_pa=25000.0,
        rho1_kg_m3=998.21, mu_pa_s=1.002e-3, tap_type="flange",
        claimed_qm_kg_s=8.789534,
    )
    assert "OMITTED_VELOCITY_OF_APPROACH_EV_TRAP" in fl_t1["traps"]
    fl_t2 = verify_iso5167_orifice_flow(
        d_pipe_m=0.15408, d_orifice_m=0.09245, dp_pa=75000.0,
        rho1_kg_m3=3.605454, mu_pa_s=1.1e-5, tap_type="flange",
        p1_pa=500000.0, kappa_isentropic=1.30, claimed_qm_kg_s=3.199291,
    )
    assert "OMITTED_GAS_EXPANSIBILITY_EPSILON_TRAP" in fl_t2["traps"]

    # 9. BOSS (arXiv:2610.26383) Test 1a & 1b: Consensus return vs novelty switch
    t1a = boss_stage1_decision(["42", "42", "42", "7"], used_tokens=1800, budget_b=4000, judge_prompt_tokens=600)
    assert t1a["action"] == "RETURN" and t1a["answer"] == "42" and _approx(float(t1a["cons_ratio"]), 0.75)
    t1b = boss_stage1_decision(["42", "7", "42", "7", "42", "7"], used_tokens=2200, budget_b=4000, judge_prompt_tokens=600)
    assert t1b["action"] == "ADJUDICATE" and _approx(float(t1b["novelty"]), 0.0)

    # 10. BOSS Test 1c: Budget safety gate blocks infeasible judge call (3400+600+4 > 4000)
    t1c = boss_stage1_decision(["42", "7", "42", "7", "42", "7"], used_tokens=3400, budget_b=4000, judge_prompt_tokens=600)
    assert t1c["action"] == "GENERATE"

    # 11. BOSS Test 2: Stage II p_hat, r, UCB, LCB & active pruning
    t2 = boss_stage2_ucb_prune(
        hypotheses=["A", "B", "C"],
        wins={"A": 4.0, "B": 1.0, "C": 0.0},
        matches={"A": 4, "B": 3, "C": 3},
        stage1_freq={"A": 3, "B": 3, "C": 2},
        rep_len={"A": 120, "B": 100, "C": 150},
    )
    assert _approx(float(t2["ell_star"]), 0.141416, 1e-4)
    assert _approx(float(t2["stats"]["A"]["p_hat"]), 0.833333, 1e-4)
    assert t2["active_after_prune"] == ["A", "B", "C"]
    assert t2["best_answer"] == "A" and t2["next_pair"] == ("B", "A")

    # 12. BOSS Test 3: All-None Stage I + half-win tie broken by shorter representative
    t3a = boss_stage1_decision([None, None, None, None], used_tokens=1000, budget_b=4000, judge_prompt_tokens=500)
    assert t3a["action"] == "GENERATE" and t3a["cons_ratio"] == 0.0
    t3b = boss_stage2_ucb_prune(
        hypotheses=["ans_b", "ans_a"],
        wins={"ans_b": 0.5, "ans_a": 0.5},
        matches={"ans_b": 1, "ans_a": 1},
        stage1_freq={"ans_b": 2, "ans_a": 2},
        rep_len={"ans_b": 80, "ans_a": 95},
    )
    assert t3b["best_answer"] == "ans_b" and _approx(float(t3b["stats"]["ans_b"]["r"]), 1.046665, 1e-4)

    print("wave181_wind_iso5167_boss_v10_168: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
