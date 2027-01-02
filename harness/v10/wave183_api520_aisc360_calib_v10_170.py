#!/usr/bin/env python3
"""
APEX-HERMES v10.170 (Wave 183) — Deterministic Verification Guards:
1. Process Safety PSV Sizing (API 520 Part I 10th Ed. & API 526 Orifice Selection, SI)
   - Critical / subcritical gas & vapor relief (C(k), P_cf/P_1, F_2)
   - Certified viscous liquid relief (§5.8) with iterative API 526 step-up & K_v(Re)
   - Silent LLM trap audit (gauge P1, missing OP, US constant 520, choked-on-subcritical, Kv=1)
2. Bolted & Welded Steel Connections (AISC 360-22 Chapter J, SI LRFD)
   - Group 120 / 144 / 150 bolts (Table J3.2 SI), combined tension+shear (Eq. J3-3a)
   - Slip-critical connections (Eqs. J3-4, J3-5a, Table J3.1M), block shear (Eq. J4-5)
   - Directional fillet welds (Eqs. J2-4, J2-5, k_ds = 1 + 0.5 sin^1.5(theta))
3. ModCue Causal Multi-Agent Failure Attribution (arXiv:2612.26013, Peng et al., Dec 2026)
   - Smoothed log-frequency-ratio suspiciousness Lambda_c / Lambda_I (Eq. 1)
   - Smoothed DTMC transition model (pi, T) (Eq. 3) & Algorithm 2 unseen-interaction guard
   - Stage 1 WHO (softmax-aggregated p_t, Eq. 4) & Stage 2 WHEN (surprisal e_t = p_t * h_t, Eqs. 5-6)

Pure Python 3 stdlib only. Zero external dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# =============================================================================
# 1. API 520 PART I (10TH ED.) & API 526 PSV SIZING (SI UNITS)
# =============================================================================

# Standard API 526 effective orifice areas: (letter, area_in2, area_mm2)
API_526_ORIFICES: Tuple[Tuple[str, float, float], ...] = (
    ("D", 0.110, 71.0),
    ("E", 0.196, 126.5),
    ("F", 0.307, 198.1),
    ("G", 0.503, 324.5),
    ("H", 0.785, 506.5),
    ("J", 1.287, 830.3),
    ("K", 1.838, 1185.8),
    ("L", 2.853, 1840.6),
    ("M", 3.600, 2322.6),
    ("N", 4.340, 2800.0),
    ("P", 6.380, 4116.1),
    ("Q", 11.050, 7129.0),
    ("R", 16.000, 10322.6),
    ("T", 26.000, 16774.2),
)


def select_api526_orifice(required_area_mm2: float) -> Dict[str, object]:
    """Select the smallest API 526 orifice with effective area >= required_area_mm2."""
    if required_area_mm2 <= 0.0:
        raise ValueError("required_area_mm2 must be > 0")
    for idx, (letter, area_in2, area_mm2) in enumerate(API_526_ORIFICES):
        if area_mm2 >= required_area_mm2:
            margin_pct = 100.0 * (area_mm2 - required_area_mm2) / required_area_mm2
            return {
                "letter": letter,
                "index": idx,
                "area_in2": area_in2,
                "area_mm2": area_mm2,
                "margin_pct": margin_pct,
                "multiple_valves_required": False,
            }
    max_letter, max_in2, max_mm2 = API_526_ORIFICES[-1]
    n_valves = math.ceil(required_area_mm2 / max_mm2)
    return {
        "letter": f"{n_valves}x{max_letter}",
        "index": len(API_526_ORIFICES) - 1,
        "area_in2": n_valves * max_in2,
        "area_mm2": n_valves * max_mm2,
        "margin_pct": 100.0 * (n_valves * max_mm2 - required_area_mm2) / required_area_mm2,
        "multiple_valves_required": True,
    }


def api520_relieving_pressure_kpa_abs(
    p_set_kpa_g: float,
    overpressure_frac: float = 0.10,
    p_atm_kpa: float = 101.325,
) -> float:
    """Absolute relieving pressure P1 [kPa(a)] = P_set*(1 + OP) + P_atm."""
    if p_set_kpa_g <= 0.0 or overpressure_frac < 0.0 or p_atm_kpa <= 0.0:
        raise ValueError("Invalid pressure or overpressure inputs")
    return p_set_kpa_g * (1.0 + overpressure_frac) + p_atm_kpa


def api520_gas_constant_c_si(k: float) -> float:
    """API 520 Part I SI gas constant C(k) = 0.03948 * sqrt(k * (2/(k+1))^((k+1)/(k-1)))."""
    if k <= 1.0:
        raise ValueError("Specific heat ratio k must be > 1.0")
    return 0.03948 * math.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))


def api520_critical_pressure_ratio(k: float) -> float:
    """Critical pressure ratio P_cf / P_1 = (2 / (k + 1))^(k / (k - 1))."""
    if k <= 1.0:
        raise ValueError("Specific heat ratio k must be > 1.0")
    return (2.0 / (k + 1.0)) ** (k / (k - 1.0))


def api520_subcritical_f2(k: float, r: float) -> float:
    """Subcritical flow coefficient F2 for r = P2 / P1 in (0, 1)."""
    if k <= 1.0:
        raise ValueError("Specific heat ratio k must be > 1.0")
    if not (0.0 < r < 1.0):
        raise ValueError("Pressure ratio r = P2/P1 must lie strictly in (0, 1)")
    return math.sqrt((k / (k - 1.0)) * (r ** (2.0 / k)) * ((1.0 - r ** ((k - 1.0) / k)) / (1.0 - r)))


def api520_size_gas_psv_si(
    w_kg_h: float,
    p1_kpa_abs: float,
    p2_kpa_abs: float,
    t_k: float,
    m_kg_kmol: float,
    k: float,
    z: float = 1.0,
    kd: float = 0.975,
    kb: float = 1.0,
    kc: float = 1.0,
) -> Dict[str, object]:
    """
    Size a gas/vapor PSV per API 520 Part I (10th Ed., SI units).
    Automatically detects critical vs. subcritical flow and selects API 526 orifice.
    """
    if min(w_kg_h, p1_kpa_abs, p2_kpa_abs, t_k, m_kg_kmol, z, kd, kb, kc) <= 0.0:
        raise ValueError("All physical inputs and coefficients must be > 0")
    if p2_kpa_abs >= p1_kpa_abs:
        raise ValueError("Backpressure P2 must be strictly less than relieving pressure P1")

    r = p2_kpa_abs / p1_kpa_abs
    p_crit_ratio = api520_critical_pressure_ratio(k)
    c_si = api520_gas_constant_c_si(k)
    a_critical = (w_kg_h / (c_si * kd * p1_kpa_abs * kb * kc)) * math.sqrt((t_k * z) / m_kg_kmol)

    if r <= p_crit_ratio:
        regime = "CRITICAL"
        f2 = None
        area_mm2 = a_critical
    else:
        regime = "SUBCRITICAL"
        f2 = api520_subcritical_f2(k, r)
        area_mm2 = (
            (17.9 * w_kg_h)
            / (f2 * kd * kc)
            * math.sqrt((z * t_k) / (m_kg_kmol * p1_kpa_abs * (p1_kpa_abs - p2_kpa_abs)))
        )

    orifice = select_api526_orifice(area_mm2)
    return {
        "regime": regime,
        "r": r,
        "p_crit_ratio": p_crit_ratio,
        "C_si": c_si,
        "F2": f2,
        "area_mm2": area_mm2,
        "area_if_critical_mm2": a_critical,
        "orifice": orifice,
    }


def api520_liquid_kv(re: float) -> float:
    """API 520 Part I §5.8 viscosity correction factor K_v(Re)."""
    if re <= 0.0:
        raise ValueError("Reynolds number Re must be > 0")
    return 1.0 / (0.9935 + 2.878 / (re ** 0.5) + 342.75 / (re ** 1.5))


def api520_size_liquid_psv_si(
    q_l_min: float,
    g_l: float,
    mu_cp: float,
    p1_kpa: float,
    p2_kpa: float,
    kd: float = 0.65,
    kw: float = 1.0,
    kc: float = 1.0,
) -> Dict[str, object]:
    """
    Size a certified liquid PSV with API 520 Part I §5.8 iterative viscosity correction.
    Both P1 and P2 must be on the same basis (both gauge or both absolute).
    """
    if min(q_l_min, g_l, mu_cp, kd, kw, kc) <= 0.0:
        raise ValueError("Flow, specific gravity, viscosity, and coefficients must be > 0")
    delta_p = p1_kpa - p2_kpa
    if delta_p <= 0.0:
        raise ValueError("Relieving pressure P1 must exceed backpressure P2")

    a_prelim = (11.78 * q_l_min / (kd * kw * kc)) * math.sqrt(g_l / delta_p)
    prelim_orifice = select_api526_orifice(a_prelim)
    start_idx = int(prelim_orifice["index"])

    history: List[Dict[str, object]] = []
    chosen_orifice = prelim_orifice
    re_final = 0.0
    kv_final = 1.0
    a_corr_final = a_prelim
    converged = False

    for idx in range(start_idx, len(API_526_ORIFICES)):
        letter, area_in2, area_mm2 = API_526_ORIFICES[idx]
        re = (q_l_min * 18800.0 * g_l) / (mu_cp * math.sqrt(area_mm2))
        kv = api520_liquid_kv(re)
        a_corr = a_prelim / kv
        history.append(
            {
                "letter": letter,
                "area_sel_mm2": area_mm2,
                "Re": re,
                "Kv": kv,
                "area_corr_mm2": a_corr,
            }
        )
        re_final, kv_final, a_corr_final = re, kv, a_corr
        if a_corr <= area_mm2:
            chosen_orifice = {
                "letter": letter,
                "index": idx,
                "area_in2": area_in2,
                "area_mm2": area_mm2,
                "margin_pct": 100.0 * (area_mm2 - a_corr) / a_corr,
                "multiple_valves_required": False,
            }
            converged = True
            break

    if not converged:
        chosen_orifice = select_api526_orifice(a_corr_final)

    return {
        "area_prelim_mm2": a_prelim,
        "prelim_letter": prelim_orifice["letter"],
        "Re_final": re_final,
        "Kv_final": kv_final,
        "area_corr_mm2": a_corr_final,
        "orifice": chosen_orifice,
        "re_below_80_warning": re_final < 80.0,
        "iterations": history,
    }


def audit_api520_gas_traps(
    claimed_area_mm2: float,
    w_kg_h: float,
    p_set_kpa_g: float,
    p2_kpa_abs: float,
    t_k: float,
    m_kg_kmol: float,
    k: float,
    overpressure_frac: float = 0.10,
    p_atm_kpa: float = 101.325,
    z: float = 1.0,
    kd: float = 0.975,
    kb: float = 1.0,
    kc: float = 1.0,
    tol_rel: float = 0.02,
) -> Dict[str, object]:
    """Diagnose silent LLM traps in API 520 SI gas PSV sizing."""
    p1_true = api520_relieving_pressure_kpa_abs(p_set_kpa_g, overpressure_frac, p_atm_kpa)
    truth = api520_size_gas_psv_si(w_kg_h, p1_true, p2_kpa_abs, t_k, m_kg_kmol, k, z, kd, kb, kc)
    a_true = float(truth["area_mm2"])
    rel_err = (claimed_area_mm2 - a_true) / a_true

    flags: List[str] = []
    if abs(rel_err) <= tol_rel:
        return {"status": "PASS", "true_area_mm2": a_true, "rel_err": rel_err, "flags": flags}

    # Check Trap A: gauge P1 instead of absolute P1
    p1_gauge = p_set_kpa_g * (1.0 + overpressure_frac)
    if p1_gauge > p2_kpa_abs:
        a_gauge = float(
            api520_size_gas_psv_si(w_kg_h, p1_gauge, p2_kpa_abs, t_k, m_kg_kmol, k, z, kd, kb, kc)["area_mm2"]
        )
        if abs(claimed_area_mm2 - a_gauge) / a_gauge <= tol_rel:
            flags.append("TRAP_GAUGE_P1_USED_IN_GAS_SIZING")

    # Check Trap B: forgot overpressure on P_set
    p1_no_op = p_set_kpa_g + p_atm_kpa
    if p1_no_op > p2_kpa_abs:
        a_no_op = float(
            api520_size_gas_psv_si(w_kg_h, p1_no_op, p2_kpa_abs, t_k, m_kg_kmol, k, z, kd, kb, kc)["area_mm2"]
        )
        if abs(claimed_area_mm2 - a_no_op) / a_no_op <= tol_rel:
            flags.append("TRAP_MISSING_OVERPRESSURE_ACCUMULATION")

    # Check Trap C: US constant 520 used inside SI equation
    c_us = 520.0 * math.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))
    a_us_const = (w_kg_h / (c_us * kd * p1_true * kb * kc)) * math.sqrt((t_k * z) / m_kg_kmol)
    if abs(claimed_area_mm2 - a_us_const) / a_us_const <= 0.05:
        flags.append("TRAP_US_CONSTANT_520_IN_SI_EQUATION")

    # Check Trap D: critical equation applied to subcritical flow
    if truth["regime"] == "SUBCRITICAL":
        a_crit = float(truth["area_if_critical_mm2"])
        if abs(claimed_area_mm2 - a_crit) / a_crit <= tol_rel:
            flags.append("TRAP_CRITICAL_EQ_ON_SUBCRITICAL_FLOW")

    if not flags:
        flags.append("UNCLASSIFIED_AREA_MISMATCH")

    return {"status": "FAIL", "true_area_mm2": a_true, "rel_err": rel_err, "flags": flags}


# =============================================================================
# 2. AISC 360-22 CHAPTER J — BOLTED & WELDED STEEL CONNECTIONS (SI LRFD)
# =============================================================================

# AISC 360-22 Table J3.2 SI nominal stresses (MPa): (Fnt, Fnv_N, Fnv_X)
AISC360_22_BOLT_TABLE_SI: Dict[str, Tuple[float, float, float]] = {
    "120": (620.0, 370.0, 470.0),  # Group 120 (A325/A325M, F1852)
    "144": (750.0, 450.0, 560.0),  # Group 144 (F3148, new in 360-22)
    "150": (780.0, 470.0, 580.0),  # Group 150 (A490/A490M, F2280)
}

# AISC 360-22 Table J3.1M Minimum Bolt Pretension Tb (kN) for Group 120 (A325M)
AISC360_22_TB_GROUP120_KN: Dict[int, float] = {
    16: 91.0,
    20: 142.0,
    22: 176.0,
    24: 205.0,
    27: 267.0,
    30: 326.0,
}

# Slip-critical phi factors per AISC 360-22 §J3.9
AISC360_22_SC_PHI: Dict[str, float] = {
    "STD": 1.00,
    "SSL_TRANS": 1.00,
    "OVS": 0.85,
    "SSL_PAR": 0.85,
    "LSL": 0.70,
}


def aisc360_22_bolt_combined_lrfd(
    bolt_group: str,
    thread_condition: str,
    d_b_mm: float,
    v_u_kn: float,
    t_u_kn: float = 0.0,
    n_shear_planes: int = 1,
    phi: float = 0.75,
) -> Dict[str, object]:
    """
    AISC 360-22 §J3.7 & §J3.8 (Eq. J3-3a) LRFD single-bolt shear & combined tension-shear.
    Units: d_b_mm [mm], v_u_kn & t_u_kn [kN], stresses [MPa].
    """
    if bolt_group not in AISC360_22_BOLT_TABLE_SI:
        raise ValueError(f"Unsupported bolt_group {bolt_group!r}; use '120', '144', or '150'")
    tc = thread_condition.upper()
    if tc not in ("N", "X"):
        raise ValueError("thread_condition must be 'N' (threads included) or 'X' (excluded)")
    if d_b_mm <= 0.0 or n_shear_planes < 1 or v_u_kn < 0.0 or t_u_kn < 0.0:
        raise ValueError("Invalid bolt geometry or demand")

    f_nt, f_nv_n, f_nv_x = AISC360_22_BOLT_TABLE_SI[bolt_group]
    f_nv = f_nv_n if tc == "N" else f_nv_x
    a_b = 0.25 * math.pi * (d_b_mm ** 2)

    # Pure shear & tension design strengths (kN)
    phi_r_nv_kn = phi * f_nv * a_b * n_shear_planes / 1000.0
    phi_r_nt_pure_kn = phi * f_nt * a_b / 1000.0

    # Required shear stress per shear plane (MPa)
    f_rv = (v_u_kn * 1000.0) / (a_b * n_shear_planes)

    # Eq. J3-3a (phi = 0.75 MUST be in denominator!)
    f_nt_prime = min(f_nt, max(0.0, 1.3 * f_nt - (f_nt / (phi * f_nv)) * f_rv))
    phi_r_nt_prime_kn = phi * f_nt_prime * a_b / 1000.0

    shear_dcr = v_u_kn / phi_r_nv_kn if phi_r_nv_kn > 0 else float("inf")
    tension_dcr = t_u_kn / phi_r_nt_prime_kn if phi_r_nt_prime_kn > 0 else (0.0 if t_u_kn == 0.0 else float("inf"))

    # Silent trap diagnostics (if phi omitted from Eq. J3-3a denominator)
    f_nt_prime_no_phi = min(f_nt, max(0.0, 1.3 * f_nt - (f_nt / f_nv) * f_rv))
    phi_r_nt_no_phi_kn = phi * f_nt_prime_no_phi * a_b / 1000.0

    return {
        "A_b_mm2": a_b,
        "F_nt_mpa": f_nt,
        "F_nv_mpa": f_nv,
        "f_rv_mpa": f_rv,
        "phi_R_nv_kn": phi_r_nv_kn,
        "phi_R_nt_pure_kn": phi_r_nt_pure_kn,
        "F_nt_prime_mpa": f_nt_prime,
        "phi_R_nt_prime_kn": phi_r_nt_prime_kn,
        "trap_no_phi_denom_kn": phi_r_nt_no_phi_kn,
        "shear_dcr": shear_dcr,
        "tension_dcr": tension_dcr,
        "pass_lrfd": (shear_dcr <= 1.0 + 1e-12) and (tension_dcr <= 1.0 + 1e-12),
    }


def aisc360_22_slip_critical_lrfd(
    n_bolts: int,
    t_b_kn: float,
    n_s: int = 1,
    faying_class: str = "A",
    hole_type: str = "STD",
    h_f: float = 1.0,
    d_u: float = 1.13,
    t_u_total_kn: float = 0.0,
) -> Dict[str, object]:
    """
    AISC 360-22 §J3.9 (Eq. J3-4) & §J3.10 (Eq. J3-5a) Slip-Critical LRFD strength (kN).
    """
    cls = faying_class.upper()
    if cls == "A":
        mu = 0.30
    elif cls == "B":
        mu = 0.50
    else:
        raise ValueError("faying_class must be 'A' (mu=0.30) or 'B' (mu=0.50)")
    ht = hole_type.upper()
    if ht not in AISC360_22_SC_PHI:
        raise ValueError(f"Unsupported hole_type {hole_type!r}")
    if n_bolts < 1 or t_b_kn <= 0.0 or n_s < 1 or h_f <= 0.0 or t_u_total_kn < 0.0:
        raise ValueError("Invalid slip-critical parameters")

    phi = AISC360_22_SC_PHI[ht]
    k_sc = max(0.0, 1.0 - t_u_total_kn / (d_u * t_b_kn * n_bolts)) if t_u_total_kn > 0.0 else 1.0
    r_n_total_kn = n_bolts * mu * d_u * h_f * t_b_kn * n_s * k_sc
    phi_r_n_total_kn = phi * r_n_total_kn
    return {
        "mu": mu,
        "phi": phi,
        "k_sc": k_sc,
        "R_n_kn": r_n_total_kn,
        "phi_R_n_kn": phi_r_n_total_kn,
    }


def aisc360_22_block_shear_lrfd(
    f_y_mpa: float,
    f_u_mpa: float,
    a_gv_mm2: float,
    a_nv_mm2: float,
    a_nt_mm2: float,
    u_bs: float = 1.0,
    phi: float = 0.75,
) -> Dict[str, object]:
    """
    AISC 360-22 §J4.3 (Eq. J4-5) Block Shear Rupture LRFD design strength (kN).
    R_n = min(0.60 * F_u * A_nv, 0.60 * F_y * A_gv) + U_bs * F_u * A_nt.
    """
    if min(f_y_mpa, f_u_mpa, a_gv_mm2, a_nv_mm2, a_nt_mm2) <= 0.0 or u_bs not in (0.5, 1.0):
        raise ValueError("Invalid block shear inputs")
    shear_rupture_kn = 0.60 * f_u_mpa * a_nv_mm2 / 1000.0
    shear_yield_kn = 0.60 * f_y_mpa * a_gv_mm2 / 1000.0
    tension_rupture_kn = u_bs * f_u_mpa * a_nt_mm2 / 1000.0
    shear_governs = "SHEAR_YIELD_CAP" if shear_yield_kn < shear_rupture_kn else "SHEAR_RUPTURE"
    r_n_kn = min(shear_rupture_kn, shear_yield_kn) + tension_rupture_kn
    phi_r_n_kn = phi * r_n_kn
    trap_no_cap_kn = phi * (shear_rupture_kn + tension_rupture_kn)
    return {
        "shear_rupture_kn": shear_rupture_kn,
        "shear_yield_kn": shear_yield_kn,
        "tension_rupture_kn": tension_rupture_kn,
        "shear_governs": shear_governs,
        "R_n_kn": r_n_kn,
        "phi_R_n_kn": phi_r_n_kn,
        "trap_no_yield_cap_kn": trap_no_cap_kn,
    }


def aisc360_22_fillet_weld_lrfd(
    leg_w_mm: float,
    length_l_mm: float,
    theta_deg: float = 0.0,
    f_exx_mpa: float = 485.0,
    phi: float = 0.75,
) -> Dict[str, object]:
    """
    AISC 360-22 §J2.4(a) Eqs. J2-4 & J2-5 Directional Fillet Weld LRFD strength (kN).
    A_we = (sqrt(2)/2) * w * L, k_ds = 1.0 + 0.50 * sin(theta)^1.5, R_n = 0.60 * F_EXX * k_ds * A_we.
    """
    if leg_w_mm <= 0.0 or length_l_mm <= 0.0 or f_exx_mpa <= 0.0:
        raise ValueError("Invalid fillet weld geometry or electrode strength")
    if not (0.0 <= theta_deg <= 90.0):
        raise ValueError("Load angle theta_deg must be in [0, 90]")

    t_e_mm = (math.sqrt(2.0) / 2.0) * leg_w_mm
    a_we_mm2 = t_e_mm * length_l_mm
    k_ds = 1.0 + 0.50 * (math.sin(math.radians(theta_deg)) ** 1.5)
    r_n_kn = 0.60 * f_exx_mpa * k_ds * a_we_mm2 / 1000.0
    phi_r_n_kn = phi * r_n_kn
    trap_leg_as_throat_kn = phi * (0.60 * f_exx_mpa * k_ds * leg_w_mm * length_l_mm / 1000.0)
    return {
        "t_e_mm": t_e_mm,
        "A_we_mm2": a_we_mm2,
        "k_ds": k_ds,
        "R_n_kn": r_n_kn,
        "phi_R_n_kn": phi_r_n_kn,
        "trap_leg_as_throat_kn": trap_leg_as_throat_kn,
    }


# =============================================================================
# 3. MODCUE CAUSAL MULTI-AGENT FAILURE ATTRIBUTION (ARXIV:2612.26013)
# =============================================================================


def modcue_fit_log_odds(
    fault_counts: Dict[object, float],
    other_counts: Dict[object, float],
    alpha: float = 1.0,
) -> Dict[object, float]:
    """
    ModCue Eq. (1): Smoothed log-frequency-ratio suspiciousness Lambda(v).
    Lambda(v) = log( Pr(v | fault) / Pr(v | other) ) with additive smoothing alpha > 0.
    """
    if alpha <= 0.0:
        raise ValueError("Smoothing parameter alpha must be > 0")
    vocab = set(fault_counts.keys()) | set(other_counts.keys())
    if not vocab:
        return {}
    v_size = len(vocab)
    total_f = sum(fault_counts.values())
    total_o = sum(other_counts.values())
    denom_f = total_f + alpha * v_size
    denom_o = total_o + alpha * v_size
    return {
        token: math.log(((fault_counts.get(token, 0.0) + alpha) / denom_f) / ((other_counts.get(token, 0.0) + alpha) / denom_o))
        for token in vocab
    }


def modcue_fit_dtmc(
    traces_q: Sequence[Sequence[Sequence[float]]],
    num_states: int,
    beta: float = 0.1,
    trace_weights: Optional[Sequence[float]] = None,
) -> Tuple[List[float], List[List[float]]]:
    """
    ModCue Eq. (3): Smoothed DTMC initial distribution pi and transition matrix T.
    pi_k = (eta_k + beta) / (sum_l eta_l + K*beta)
    T_jk = (A_jk + beta) / (sum_l A_jl + K*beta)
    """
    if num_states < 1 or beta <= 0.0:
        raise ValueError("num_states must be >= 1 and beta > 0")
    eta = [0.0] * num_states
    trans = [[0.0] * num_states for _ in range(num_states)]

    weights = trace_weights if trace_weights is not None else [1.0] * len(traces_q)
    for trace, w_i in zip(traces_q, weights):
        if not trace:
            continue
        q0 = trace[0]
        for k in range(num_states):
            eta[k] += w_i * q0[k]
        for t in range(1, len(trace)):
            q_prev = trace[t - 1]
            q_curr = trace[t]
            for j in range(num_states):
                if q_prev[j] == 0.0:
                    continue
                for k in range(num_states):
                    trans[j][k] += w_i * q_prev[j] * q_curr[k]

    eta_sum = sum(eta) + num_states * beta
    pi = [(eta[k] + beta) / eta_sum for k in range(num_states)]

    t_mat: List[List[float]] = []
    for j in range(num_states):
        row_sum = sum(trans[j]) + num_states * beta
        t_mat.append([(trans[j][k] + beta) / row_sum for k in range(num_states)])
    return pi, t_mat


def modcue_step_content_score(
    field_terms: Dict[str, Sequence[Sequence[object]]],
    lambda_fields: Dict[str, Dict[object, float]],
    interactions: Sequence[Tuple[object, object]],
    lambda_interactions: Dict[Tuple[object, object], float],
) -> float:
    """
    ModCue Algorithm 2 (lines 6-9): Step content suspiciousness u_t.
    Each field c has total weight 1 split equally across entries and distinct terms.
    Interaction term is added ONLY if interactions is non-empty AND ALL pairs exist in lambda_interactions.
    """
    u_t = 0.0
    for field_name, entries in field_terms.items():
        if not entries or field_name not in lambda_fields:
            continue
        lam_c = lambda_fields[field_name]
        w_entry = 1.0 / len(entries)
        for entry in entries:
            distinct_terms = list(dict.fromkeys(entry))
            if not distinct_terms:
                continue
            w_term = w_entry / len(distinct_terms)
            for term in distinct_terms:
                u_t += w_term * lam_c.get(term, 0.0)

    if interactions and all(pair in lambda_interactions for pair in interactions):
        u_t += sum(lambda_interactions[pair] for pair in interactions) / len(interactions)
    return u_t


def modcue_transition_probs(
    q_seq: Sequence[Sequence[float]],
    pi: Sequence[float],
    t_mat: Sequence[Sequence[float]],
) -> List[float]:
    """ModCue Eq. (5): b_1 = q_1^T pi, b_t = q_{t-1}^T T q_t (t >= 2)."""
    if not q_seq:
        return []
    k_dim = len(pi)
    b_probs: List[float] = []
    b1 = sum(q_seq[0][k] * pi[k] for k in range(k_dim))
    b_probs.append(b1)
    for t in range(1, len(q_seq)):
        q_prev = q_seq[t - 1]
        q_curr = q_seq[t]
        bt = 0.0
        for j in range(k_dim):
            if q_prev[j] == 0.0:
                continue
            row = t_mat[j]
            bt += q_prev[j] * sum(row[k] * q_curr[k] for k in range(k_dim))
        b_probs.append(bt)
    return b_probs


def modcue_attribute_failure(
    agents: Sequence[str],
    u_scores: Sequence[float],
    b_probs: Sequence[float],
) -> Dict[str, object]:
    """
    ModCue Stage 1 (WHO, Eq. 4) & Stage 2 (WHEN, Eqs. 5-6) attribution.
    - Numerically stable max-shifted softmax for p_t.
    - Tie-break WHO: first-appearing agent in trace.
    - Tie-break WHEN: earliest 1-based step index among steps of predicted agent.
    """
    n = len(agents)
    if n == 0 or len(u_scores) != n or len(b_probs) != n:
        raise ValueError("agents, u_scores, and b_probs must have identical non-zero length")

    u_max = max(u_scores)
    exps = [math.exp(u - u_max) for u in u_scores]
    denom = sum(exps)
    p_t = [e / denom for e in exps]

    # Stage 1: WHO (preserve first-appearance order for tie-break)
    agent_order: List[str] = []
    agent_scores: Dict[str, float] = {}
    for a, p in zip(agents, p_t):
        if a not in agent_scores:
            agent_order.append(a)
            agent_scores[a] = 0.0
        agent_scores[a] += p

    who_agent = agent_order[0]
    best_agent_score = agent_scores[who_agent]
    for a in agent_order[1:]:
        if agent_scores[a] > best_agent_score:
            best_agent_score = agent_scores[a]
            who_agent = a

    # Stage 2: WHEN (surprisal h_t = -log(b_t), e_t = p_t * h_t)
    eps = 1e-300
    h_t = [-math.log(max(b, eps)) for b in b_probs]
    e_t = [p * h for p, h in zip(p_t, h_t)]

    when_step_1based = -1
    best_e = -1.0
    for idx, (a, e_val) in enumerate(zip(agents, e_t), start=1):
        if a == who_agent and e_val > best_e:
            best_e = e_val
            when_step_1based = idx

    return {
        "who": who_agent,
        "when_step": when_step_1based,
        "p_t": p_t,
        "agent_scores": agent_scores,
        "h_t": h_t,
        "e_t": e_t,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12 TESTS)
# =============================================================================


def _approx(a: float, b: float, rel: float = 1e-3, abs_tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def run_selftests() -> None:
    tests_passed = 0
    total_tests = 12

    # T1: API 520 Ex. 1 — Critical Gas PSV (P1=670 kPa(a), P2=101.3 kPa(a)) -> 3699.05 mm2, Orifice P
    res1 = api520_size_gas_psv_si(
        w_kg_h=24270.0, p1_kpa_abs=670.0, p2_kpa_abs=101.3, t_k=348.0, m_kg_kmol=51.0, k=1.11, z=0.90
    )
    assert res1["regime"] == "CRITICAL", f"T1 regime={res1['regime']}"
    assert _approx(float(res1["p_crit_ratio"]), 0.5826, rel=5e-4)
    assert _approx(float(res1["C_si"]), 0.024890, rel=5e-4)
    assert _approx(float(res1["area_mm2"]), 3699.05, rel=5e-4)
    assert res1["orifice"]["letter"] == "P"
    tests_passed += 1

    # T2: API 520 Ex. 2 — Subcritical Gas PSV (P2=532 kPa(a), r=0.7940) -> 4248.36 mm2, Orifice Q
    res2 = api520_size_gas_psv_si(
        w_kg_h=24270.0, p1_kpa_abs=670.0, p2_kpa_abs=532.0, t_k=348.0, m_kg_kmol=51.0, k=1.11, z=0.90
    )
    assert res2["regime"] == "SUBCRITICAL"
    assert _approx(float(res2["F2"]), 0.85476, rel=5e-4)
    assert _approx(float(res2["area_mm2"]), 4248.36, rel=5e-4)
    assert res2["orifice"]["letter"] == "Q"
    tests_passed += 1

    # T3: API 520 §5.8 — Viscous Liquid PSV Iterative Step-Up (J -> K, Re=275.16, Kv=0.8051, A=945.44 mm2)
    res3 = api520_size_liquid_psv_si(
        q_l_min=1400.0, g_l=0.90, mu_cp=2500.0, p1_kpa=1100.0, p2_kpa=100.0
    )
    assert res3["prelim_letter"] == "J"
    assert _approx(float(res3["area_prelim_mm2"]), 761.17, rel=5e-4)
    assert res3["orifice"]["letter"] == "K"
    assert _approx(float(res3["Re_final"]), 275.16, rel=1e-3)
    assert _approx(float(res3["Kv_final"]), 0.8051, rel=1e-3)
    assert _approx(float(res3["area_corr_mm2"]), 945.44, rel=1e-3)
    assert res3["re_below_80_warning"] is False
    assert len(res3["iterations"]) == 2
    tests_passed += 1

    # T4: API 520 Silent LLM Trap Auditor (gauge P1, missing OP, US const 520, critical-on-subcritical)
    p_set_g = (670.0 - 101.325) / 1.10  # 516.9773 kPa(g)
    t_gauge = audit_api520_gas_traps(4358.13, 24270.0, p_set_g, 101.3, 348.0, 51.0, 1.11, z=0.90)
    assert "TRAP_GAUGE_P1_USED_IN_GAS_SIZING" in t_gauge["flags"]
    t_noop = audit_api520_gas_traps(4008.33, 24270.0, p_set_g, 101.3, 348.0, 51.0, 1.11, z=0.90)
    assert "TRAP_MISSING_OVERPRESSURE_ACCUMULATION" in t_noop["flags"]
    t_us = audit_api520_gas_traps(0.2808, 24270.0, p_set_g, 101.3, 348.0, 51.0, 1.11, z=0.90)
    assert "TRAP_US_CONSTANT_520_IN_SI_EQUATION" in t_us["flags"]
    t_sub = audit_api520_gas_traps(3699.05, 24270.0, p_set_g, 532.0, 348.0, 51.0, 1.11, z=0.90)
    assert "TRAP_CRITICAL_EQ_ON_SUBCRITICAL_FLOW" in t_sub["flags"]
    tests_passed += 1

    # T5: AISC 360-22 B1a/b — 1xM22 Gr. 120-N combined tension+shear (Eq. J3-3a)
    b1 = aisc360_22_bolt_combined_lrfd("120", "N", d_b_mm=22.0, v_u_kn=70.0, t_u_kn=90.0)
    assert _approx(float(b1["A_b_mm2"]), 380.1327, rel=1e-4)
    assert _approx(float(b1["phi_R_nv_kn"]), 105.487, rel=5e-4)
    assert _approx(float(b1["F_nt_prime_mpa"]), 394.574, rel=5e-4)
    assert _approx(float(b1["phi_R_nt_prime_kn"]), 112.493, rel=5e-4)
    assert _approx(float(b1["trap_no_phi_denom_kn"]), 141.817, rel=5e-4)
    assert b1["pass_lrfd"] is True
    tests_passed += 1

    # T6: AISC 360-22 B1d — Slip-Critical 6xM22 Gr. 120 (Tb=176 kN, ns=2) across hole types & Class B
    sc_std = aisc360_22_slip_critical_lrfd(6, AISC360_22_TB_GROUP120_KN[22], n_s=2, faying_class="A", hole_type="STD")
    sc_ovs = aisc360_22_slip_critical_lrfd(6, 176.0, n_s=2, faying_class="A", hole_type="OVS")
    sc_lsl = aisc360_22_slip_critical_lrfd(6, 176.0, n_s=2, faying_class="A", hole_type="LSL")
    sc_cls_b = aisc360_22_slip_critical_lrfd(6, 176.0, n_s=2, faying_class="B", hole_type="STD")
    assert _approx(float(sc_std["phi_R_n_kn"]), 715.968, rel=1e-4)
    assert _approx(float(sc_ovs["phi_R_n_kn"]), 608.573, rel=1e-4)
    assert _approx(float(sc_lsl["phi_R_n_kn"]), 501.178, rel=1e-4)
    assert _approx(float(sc_cls_b["phi_R_n_kn"]), 1193.280, rel=1e-4)
    tests_passed += 1

    # T7: AISC 360-22 B2 — Block Shear Rupture (Eq. J4-5), Shear-Yield Cap governs + Ubs=0.5 check
    bs1 = aisc360_22_block_shear_lrfd(345.0, 450.0, 3000.0, 2400.0, 1200.0, u_bs=1.0)
    bs_nonunif = aisc360_22_block_shear_lrfd(345.0, 450.0, 3000.0, 2400.0, 1200.0, u_bs=0.5)
    assert bs1["shear_governs"] == "SHEAR_YIELD_CAP"
    assert _approx(float(bs1["phi_R_n_kn"]), 870.750, rel=1e-4)
    assert _approx(float(bs1["trap_no_yield_cap_kn"]), 891.000, rel=1e-4)
    assert _approx(float(bs_nonunif["phi_R_n_kn"]), 668.250, rel=1e-4)
    tests_passed += 1

    # T8: AISC 360-22 B3 — Directional Fillet Weld (w=8 mm, L=150 mm, E70XX=485 MPa) at 0/45/90 deg
    w0 = aisc360_22_fillet_weld_lrfd(8.0, 150.0, theta_deg=0.0, f_exx_mpa=485.0)
    w45 = aisc360_22_fillet_weld_lrfd(8.0, 150.0, theta_deg=45.0, f_exx_mpa=485.0)
    w90 = aisc360_22_fillet_weld_lrfd(8.0, 150.0, theta_deg=90.0, f_exx_mpa=485.0)
    assert _approx(float(w0["phi_R_n_kn"]), 185.191, rel=5e-4)
    assert _approx(float(w0["trap_leg_as_throat_kn"]), 261.900, rel=5e-4)
    assert _approx(float(w45["phi_R_n_kn"]), 240.249, rel=5e-4)
    assert _approx(float(w90["phi_R_n_kn"]), 277.787, rel=5e-4)
    tests_passed += 1

    # T9: ModCue Paper Worked Example (AG/37, Examples 6 & 7) -> WHO=Cubing_Expert, WHEN=step 2
    mc1 = modcue_attribute_failure(
        agents=[
            "Cubing_Expert",
            "Cubing_Expert",
            "Verification_Expert",
            "Computer_terminal",
            "Verification_Expert",
            "Geometry_Expert",
        ],
        u_scores=[-0.92, 4.91, 3.90, -4.60, 0.67, -0.38],
        b_probs=[0.060, 0.049, 0.149, 0.040, 0.110, 0.407],
    )
    assert mc1["who"] == "Cubing_Expert"
    assert mc1["when_step"] == 2
    assert _approx(float(mc1["agent_scores"]["Cubing_Expert"]), 0.7233, rel=2e-3)
    assert _approx(float(mc1["e_t"][1]), 2.1749, rel=2e-3)
    tests_passed += 1

    # T10: ModCue Eq. (1) + Eq. (3) + Algorithm 2 All-or-Nothing Unseen-Interaction Guard
    lam_agent = modcue_fit_log_odds({"expert": 5.0, "terminal": 1.0}, {"expert": 6.0, "terminal": 6.0}, alpha=1.0)
    lam_int = modcue_fit_log_odds(
        {("deduce", "claim"): 4.0, ("execute_code", "error"): 0.0},
        {("deduce", "claim"): 1.0, ("execute_code", "error"): 5.0},
        alpha=0.5,
    )
    u_with_unseen = modcue_step_content_score(
        {"Agent": [["expert"]]},
        {"Agent": lam_agent},
        interactions=[("deduce", "claim"), ("unseen_op", "attr")],
        lambda_interactions=lam_int,
    )
    u_without_int = modcue_step_content_score(
        {"Agent": [["expert"]]},
        {"Agent": lam_agent},
        interactions=[],
        lambda_interactions=lam_int,
    )
    assert _approx(u_with_unseen, u_without_int, rel=1e-12)
    pi, t_mat = modcue_fit_dtmc([[[1.0, 0.0], [0.0, 1.0]]], num_states=2, beta=0.1)
    assert _approx(pi[0], 1.1 / 1.2, rel=1e-6)
    assert _approx(t_mat[0][1], 1.1 / 1.2, rel=1e-6)
    assert _approx(t_mat[1][0], 0.5, rel=1e-6)
    tests_passed += 1

    # T11: ModCue Edge Cases — Zero-Count DTMC, Extreme Logits, Exact Ties
    pi_z, t_z = modcue_fit_dtmc([], num_states=2, beta=0.5)
    assert _approx(pi_z[0], 0.5) and _approx(t_z[0][1], 0.5)
    b_ext = modcue_transition_probs([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], pi_z, t_z)
    mc_ext = modcue_attribute_failure(["Alpha", "Beta", "Gamma"], [1000.0, 2000.0, 1000.0], b_ext)
    assert mc_ext["who"] == "Beta" and mc_ext["when_step"] == 2
    assert _approx(float(mc_ext["p_t"][1]), 1.0, rel=1e-9)
    b_tie = modcue_transition_probs([[0.5, 0.5]] * 4, pi_z, t_z)
    mc_tie = modcue_attribute_failure(["Alpha", "Beta", "Alpha", "Beta"], [500.0] * 4, b_tie)
    assert mc_tie["who"] == "Alpha" and mc_tie["when_step"] == 1
    tests_passed += 1

    # T12: API 520 Re < 80 validity warning & AISC 360-22 Group 144 + SC combined tension reduction (Eq. J3-5a)
    res_low_re = api520_size_liquid_psv_si(q_l_min=150.0, g_l=0.95, mu_cp=15000.0, p1_kpa=1100.0, p2_kpa=100.0)
    assert res_low_re["re_below_80_warning"] is True
    b144 = aisc360_22_bolt_combined_lrfd("144", "N", d_b_mm=20.0, v_u_kn=60.0, t_u_kn=80.0)
    assert b144["F_nt_mpa"] == 750.0 and b144["F_nv_mpa"] == 450.0 and b144["pass_lrfd"] is True
    sc_comb = aisc360_22_slip_critical_lrfd(4, 142.0, n_s=1, faying_class="A", hole_type="STD", t_u_total_kn=160.46)
    assert _approx(float(sc_comb["k_sc"]), 0.75, rel=1e-3)
    tests_passed += 1

    print(
        f"wave183_api520_aisc360_calib_v10_170 SELFTEST: {tests_passed}/{total_tests} PASS "
        f"(API520_crit={res1['area_mm2']:.2f}mm2/{res1['orifice']['letter']}, "
        f"API520_sub={res2['area_mm2']:.2f}mm2/{res2['orifice']['letter']}, "
        f"API520_visc={res3['area_corr_mm2']:.2f}mm2/{res3['orifice']['letter']}, "
        f"AISC_J3={b1['phi_R_nt_prime_kn']:.3f}kN, AISC_SC={sc_std['phi_R_n_kn']:.3f}kN, "
        f"ModCue={mc1['who']}@{mc1['when_step']})"
    )


if __name__ == "__main__":
    run_selftests()
