#!/usr/bin/env python3
"""
APEX-HERMES v10.167 (Wave 180) — Deterministic Verification Guards:
  1. Pressure Vessel Internal/External Pressure, Vacuum Buckling & Head Sizing
     (ASME BPVC Section VIII Div. 1 — UG-27, UG-28, UG-32, UG-99, App. 1-2/1-4)
  2. Three-Phase Short-Circuit Current, Peak Asymmetrical Current & Adiabatic
     Thermal Withstand (IEC 60909-0:2016 / IEC 60364-4-43)
  3. RouteNLP Conformal Cascading & Split-Conformal Escalation Thresholds
     (Guo, Wu & Yiu, ACL 2026 Industry Track, arXiv:2604.23577)

Pure Python 3 standard library only. Zero external dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# PILLAR 1: ASME BPVC SECTION VIII DIV. 1 (UG-27, UG-28, UG-32, UG-99)
# =============================================================================

def verify_asme_viii_internal_shell_and_heads(
    p_mpa: float,
    r_inner_nom_mm: float,
    s_design_mpa: float,
    joint_eff_e: float,
    corrosion_allowance_mm: float = 0.0,
    t_nom_mm: Optional[float] = None,
    s_test_mpa: Optional[float] = None,
    head_crown_l_mm: Optional[float] = None,
    head_knuckle_r_mm: Optional[float] = None,
    claimed_t_cyl_mm: Optional[float] = None,
    claimed_p_test_mpa: Optional[float] = None,
) -> Dict[str, object]:
    """
    ASME VIII Div. 1 UG-27 (corroded R = R_nom + CA), UG-32 formed heads,
    App. 1-2 thick-wall Lamé cross-check, and UG-99 hydrostatic test pressure
    (factor 1.3 * MAWP * LSR, NOT legacy 1.5).
    """
    if p_mpa <= 0.0 or r_inner_nom_mm <= 0.0 or s_design_mpa <= 0.0 or not (0.0 < joint_eff_e <= 1.0):
        raise ValueError("Invalid ASME VIII input parameters")

    r_corr = r_inner_nom_mm + corrosion_allowance_mm
    d_corr = 2.0 * r_corr
    se = s_design_mpa * joint_eff_e

    # UG-27(c)(1) hoop & UG-27(c)(2) longitudinal
    thin_wall_valid = p_mpa <= 0.385 * se
    t_c = (p_mpa * r_corr) / (se - 0.6 * p_mpa)
    t_l = (p_mpa * r_corr) / (2.0 * se + 0.4 * p_mpa)
    t_s = (p_mpa * r_corr) / (2.0 * se - 0.2 * p_mpa)
    t_min_cyl = max(t_c, t_l)
    t_req_cyl = t_min_cyl + corrosion_allowance_mm

    # App. 1-2 Lamé thick-wall exact
    lame_z = (se + p_mpa) / (se - p_mpa) if p_mpa < se else float("inf")
    t_lame_cyl = r_corr * (math.sqrt(lame_z) - 1.0) if math.isfinite(lame_z) else float("inf")

    # UG-32 heads (net corroded thicknesses)
    t_ellip_2to1 = (p_mpa * d_corr) / (2.0 * se - 0.2 * p_mpa)
    t_hemi = (p_mpa * r_corr) / (2.0 * se - 0.2 * p_mpa)
    l_crown = head_crown_l_mm if head_crown_l_mm is not None else d_corr
    t_fd_std = (0.885 * p_mpa * l_crown) / (se - 0.1 * p_mpa)
    t_tori_gen: Optional[float] = None
    m_factor: Optional[float] = None
    if head_knuckle_r_mm is not None and head_knuckle_r_mm > 0.0:
        m_factor = 0.25 * (3.0 + math.sqrt(l_crown / head_knuckle_r_mm))
        t_tori_gen = (p_mpa * l_crown * m_factor) / (2.0 * se - 0.2 * p_mpa)

    # MAWP & UG-99 hydrotest
    p_mawp_mpa: Optional[float] = None
    p_test_mpa: Optional[float] = None
    if t_nom_mm is not None:
        t_net = t_nom_mm - corrosion_allowance_mm
        if t_net <= 0.0:
            raise ValueError("Corroded net thickness t_nom - CA must be > 0")
        p_mawp_mpa = (se * t_net) / (r_corr + 0.6 * t_net)
        lsr = (s_test_mpa / s_design_mpa) if s_test_mpa is not None else 1.0
        p_test_mpa = 1.3 * p_mawp_mpa * lsr

    # Silent LLM trap detection
    traps: List[str] = []
    if not thin_wall_valid or t_c > 0.5 * r_corr:
        traps.append("THICK_WALL_APPENDIX_1_2_REQUIRED")
    if claimed_t_cyl_mm is not None:
        t_barlow = (p_mpa * r_corr) / se
        if abs(claimed_t_cyl_mm - t_barlow) / max(t_c, 1e-9) < 0.015 and abs(t_c - t_barlow) / t_c > 0.03:
            traps.append("BARLOW_THIN_WALL_OMITTED_0_6P_TRAP")
        elif abs(claimed_t_cyl_mm - t_c) / max(t_c, 1e-9) > 0.03:
            traps.append("CYLINDER_THICKNESS_MISMATCH")
    if claimed_p_test_mpa is not None and p_test_mpa is not None:
        legacy_15 = p_test_mpa * (1.5 / 1.3)
        if abs(claimed_p_test_mpa - legacy_15) / p_test_mpa < 0.02:
            traps.append("LEGACY_HYDROTEST_1_5_INSTEAD_OF_1_3_TRAP")

    return {
        "r_corr_mm": r_corr,
        "d_corr_mm": d_corr,
        "thin_wall_valid": thin_wall_valid,
        "t_hoop_mm": t_c,
        "t_long_mm": t_l,
        "t_sphere_mm": t_s,
        "t_req_cyl_mm": t_req_cyl,
        "t_lame_cyl_mm": t_lame_cyl,
        "t_ellip_2to1_mm": t_ellip_2to1,
        "t_hemi_mm": t_hemi,
        "t_fd_std_mm": t_fd_std,
        "m_factor": m_factor,
        "t_tori_gen_mm": t_tori_gen,
        "p_mawp_mpa": p_mawp_mpa,
        "p_test_mpa": p_test_mpa,
        "traps": traps,
    }


def verify_asme_viii_external_buckling(
    d_outer_m: float,
    t_mm: float,
    e_mod_gpa: float = 200.0,
    nu: float = 0.30,
    stiffener_spacing_l_m: Optional[float] = None,
    p_ext_design_kpa: float = 101.325,
) -> Dict[str, object]:
    """
    ASME VIII Div. 1 UG-28 elastic external-pressure / vacuum buckling guard:
      - Long unstiffened cylinder (Roark / ASME elastic Factor A = 1.1/(Do/t)^2, FS=3)
      - Finite stiffened cylinder (Windenburg-Trilling, FS=3)
    """
    t_m = t_mm / 1000.0
    if d_outer_m <= 0.0 or t_m <= 0.0 or e_mod_gpa <= 0.0:
        raise ValueError("Invalid buckling geometry/modulus")
    do_over_t = d_outer_m / t_m
    e_kpa = e_mod_gpa * 1e6

    p_cr_long_kpa = (2.0 * e_kpa / (1.0 - nu ** 2)) * ((t_m / d_outer_m) ** 3)
    factor_a_long = 1.1 / (do_over_t ** 2)
    b_elastic_mpa = 0.5 * factor_a_long * (e_mod_gpa * 1e3)
    p_a_asme_long_kpa = (2.0 * factor_a_long * e_kpa) / (3.0 * do_over_t)

    p_cr_wt_kpa: Optional[float] = None
    p_a_wt_kpa: Optional[float] = None
    if stiffener_spacing_l_m is not None:
        l_over_do = stiffener_spacing_l_m / d_outer_m
        denom = l_over_do - 0.45 * math.sqrt(t_m / d_outer_m)
        if denom <= 0.0:
            raise ValueError("Stiffener spacing too short for Windenburg-Trilling validity")
        p_cr_wt_kpa = (2.60 * e_kpa * ((t_m / d_outer_m) ** 2.5)) / denom
        p_a_wt_kpa = p_cr_wt_kpa / 3.0

    p_allow_governing_kpa = p_a_wt_kpa if p_a_wt_kpa is not None else p_a_asme_long_kpa
    return {
        "do_over_t": do_over_t,
        "p_cr_long_kpa": p_cr_long_kpa,
        "factor_a_long": factor_a_long,
        "b_elastic_mpa": b_elastic_mpa,
        "p_a_asme_long_kpa": p_a_asme_long_kpa,
        "p_cr_wt_kpa": p_cr_wt_kpa,
        "p_a_wt_kpa": p_a_wt_kpa,
        "p_allow_governing_kpa": p_allow_governing_kpa,
        "passes_external_pressure": p_allow_governing_kpa >= p_ext_design_kpa,
    }


# =============================================================================
# PILLAR 2: THREE-PHASE SHORT-CIRCUIT & THERMAL WITHSTAND (IEC 60909-0:2016)
# =============================================================================

def verify_iec_60909_short_circuit(
    u_n_v: float,
    s_kq_va: float,
    r_over_x_q: float,
    s_rt_va: float,
    u_kr_pct: float,
    u_rr_pct: Optional[float] = None,
    p_krt_w: Optional[float] = None,
    c_max: float = 1.05,
    freq_hz: float = 50.0,
    t_decay_s: float = 0.01,
    t_k_s: float = 0.10,
    k_adiabatic: float = 143.0,
    apply_kt: bool = True,
    claimed_ik_ka: Optional[float] = None,
    claimed_ip_ka: Optional[float] = None,
) -> Dict[str, object]:
    """
    Deterministic IEC 60909-0:2016 3-phase short-circuit verifier for a radial
    feeder + two-winding network transformer bus, plus IEC 60364-4-43 adiabatic
    cable minimum cross-section S_min.
    """
    if u_n_v <= 0.0 or s_kq_va <= 0.0 or s_rt_va <= 0.0 or u_kr_pct <= 0.0:
        raise ValueError("Invalid IEC 60909 electrical parameters")
    if (u_rr_pct is None) == (p_krt_w is None):
        raise ValueError("Provide exactly one of u_rr_pct or p_krt_w")

    # Feeder impedance referred to fault-side U_n
    z_q = (c_max * (u_n_v ** 2)) / s_kq_va
    x_q = z_q / math.sqrt(1.0 + r_over_x_q ** 2)
    r_q = r_over_x_q * x_q

    # Two-winding network transformer impedance referred to fault-side U_n
    z_base_t = (u_n_v ** 2) / s_rt_va
    z_t = (u_kr_pct / 100.0) * z_base_t
    if u_rr_pct is not None:
        r_t = (u_rr_pct / 100.0) * z_base_t
    else:
        assert p_krt_w is not None
        r_t = p_krt_w * (u_n_v ** 2) / (s_rt_va ** 2)
    if r_t > z_t:
        raise ValueError("Transformer R_T cannot exceed Z_T")
    x_t = math.sqrt(z_t ** 2 - r_t ** 2)
    x_t_pu = x_t / z_base_t

    k_t = (0.95 * c_max) / (1.0 + 0.6 * x_t_pu) if apply_kt else 1.0
    r_tk = k_t * r_t
    x_tk = k_t * x_t

    r_k = r_q + r_tk
    x_k = x_q + x_tk
    z_k = math.hypot(r_k, x_k)
    r_over_x = r_k / x_k

    # Initial symmetrical, peak, DC decay & asymmetrical currents
    ik_a = (c_max * u_n_v) / (math.sqrt(3.0) * z_k)
    kappa = 1.02 + 0.98 * math.exp(-3.0 * r_over_x)
    ip_a = kappa * math.sqrt(2.0) * ik_a
    idc_a = math.sqrt(2.0) * ik_a * math.exp(-2.0 * math.pi * freq_hz * t_decay_s * r_over_x)
    iasym_a = math.hypot(ik_a, idc_a)

    # Thermal equivalent current (Clause 14, n=1 far-from-generator)
    if kappa >= 1.999999:
        m_factor = 2.0
    else:
        ln_km1 = math.log(kappa - 1.0)
        m_factor = (math.exp(4.0 * freq_hz * t_k_s * ln_km1) - 1.0) / (
            2.0 * freq_hz * t_k_s * ln_km1
        )
    ith_a = ik_a * math.sqrt(m_factor + 1.0)
    s_min_mm2 = (ith_a * math.sqrt(t_k_s)) / k_adiabatic

    # Silent LLM trap detection
    traps: List[str] = []
    ik_ka = ik_a / 1000.0
    ip_ka = ip_a / 1000.0
    if claimed_ik_ka is not None:
        if abs(claimed_ik_ka - ik_ka * math.sqrt(3.0)) / ik_ka < 0.03:
            traps.append("OMITTED_SQRT3_IN_IK_TRAP")
        elif abs(claimed_ik_ka - ik_ka / c_max) / ik_ka < 0.015:
            traps.append("OMITTED_C_MAX_VOLTAGE_FACTOR_TRAP")
    if claimed_ip_ka is not None:
        if abs(claimed_ip_ka - (kappa * ik_ka)) / ip_ka < 0.03:
            traps.append("OMITTED_SQRT2_IN_PEAK_IP_TRAP")

    return {
        "k_t": k_t,
        "r_k_mohm": r_k * 1000.0,
        "x_k_mohm": x_k * 1000.0,
        "z_k_mohm": z_k * 1000.0,
        "r_over_x": r_over_x,
        "ik_ka": ik_ka,
        "kappa": kappa,
        "ip_ka": ip_ka,
        "idc_ka": idc_a / 1000.0,
        "iasym_ka": iasym_a / 1000.0,
        "m_factor": m_factor,
        "ith_ka": ith_a / 1000.0,
        "s_min_mm2": s_min_mm2,
        "traps": traps,
    }


# =============================================================================
# PILLAR 3: ROUTENLP CONFORMAL CASCADING (Guo, Wu & Yiu, arXiv:2604.23577)
# =============================================================================

def token_uncertainty(token_probs: Sequence[float]) -> float:
    """RouteNLP Eq. 3: u(m_k, x) = (1/L) * sum(1 - p_i)."""
    if not token_probs:
        raise ValueError("token_probs must be non-empty")
    for p in token_probs:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Probability out of [0, 1]: {p}")
    return sum(1.0 - p for p in token_probs) / len(token_probs)


def calibrate_conformal_threshold(
    calib_records: Sequence[Tuple[float, float]],
    tau_quality: float,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Split-conformal escalation threshold delta_{k,t} from (uncertainty, quality)
    calibration pairs: r = ceil((1 - alpha)*(n_0 + 1)), delta = u_(r) among
    correctly-handled examples (quality >= tau_quality).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    correct_u = sorted(u for u, q in calib_records if q >= tau_quality)
    n0 = len(correct_u)
    if n0 == 0:
        return {"n0": 0, "rank": 0, "delta": -math.inf}
    rank = math.ceil((1.0 - alpha) * (n0 + 1))
    if rank > n0:
        return {"n0": n0, "rank": rank, "delta": math.inf}
    return {"n0": n0, "rank": rank, "delta": correct_u[rank - 1]}


def run_conformal_cascade(
    tier_uncertainties: Sequence[float],
    tier_deltas: Sequence[float],
    tier_costs: Sequence[float],
) -> Dict[str, object]:
    """
    Executes RouteNLP cascade: escalate k -> k+1 iff u_k > delta_k; final tier
    K always accepts. Returns selected 1-indexed tier and cumulative cost.
    """
    k_tiers = len(tier_costs)
    if len(tier_uncertainties) != k_tiers or len(tier_deltas) != k_tiers - 1:
        raise ValueError("Mismatch between tiers, deltas (K-1), and costs (K)")
    cum_cost = 0.0
    for idx in range(k_tiers):
        cum_cost += tier_costs[idx]
        if idx == k_tiers - 1 or tier_uncertainties[idx] <= tier_deltas[idx]:
            return {
                "selected_tier": idx + 1,
                "escalations": idx,
                "cumulative_cost": cum_cost,
            }
    raise RuntimeError("Unreachable cascade state")


def wilson_score_ci(k_events: int, n_trials: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score confidence interval (pure stdlib) for violation monitoring."""
    if n_trials <= 0 or not (0 <= k_events <= n_trials):
        raise ValueError("Invalid (k_events, n_trials)")
    p_hat = k_events / n_trials
    z2 = z * z
    denom = 1.0 + z2 / n_trials
    center = (p_hat + z2 / (2.0 * n_trials)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_trials)) / n_trials)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12 TESTS)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # 1. ASME VIII Div. 1 BM1: High-pressure reactor shell, heads, MAWP & UG-99 hydrotest
    pv1 = verify_asme_viii_internal_shell_and_heads(
        p_mpa=18.0,
        r_inner_nom_mm=600.0,
        s_design_mpa=120.0,
        joint_eff_e=1.0,
        corrosion_allowance_mm=3.0,
        t_nom_mm=105.0,
        s_test_mpa=138.0,
        head_crown_l_mm=1206.0,
        head_knuckle_r_mm=150.75,  # 80:10 ratio L/r = 8.0
    )
    assert pv1["thin_wall_valid"] is True
    assert _approx(float(pv1["t_hoop_mm"]), 99.3956, 1e-2)
    assert _approx(float(pv1["t_req_cyl_mm"]), 102.3956, 1e-2)
    assert _approx(float(pv1["t_ellip_2to1_mm"]), 91.8274, 1e-2)
    assert _approx(float(pv1["t_hemi_mm"]), 45.9137, 1e-2)
    assert _approx(float(pv1["t_fd_std_mm"]), 162.5345, 1e-2)
    assert _approx(float(pv1["m_factor"]), 1.457107, 1e-4)
    assert _approx(float(pv1["p_mawp_mpa"]), 18.4282, 1e-2)
    assert _approx(float(pv1["p_test_mpa"]), 27.5501, 1e-2)

    # 2. ASME VIII Div. 1 silent trap detection (Barlow -0.6P omitted & legacy 1.5 hydrotest)
    pv_traps = verify_asme_viii_internal_shell_and_heads(
        p_mpa=18.0,
        r_inner_nom_mm=600.0,
        s_design_mpa=120.0,
        joint_eff_e=1.0,
        corrosion_allowance_mm=3.0,
        t_nom_mm=105.0,
        s_test_mpa=138.0,
        claimed_t_cyl_mm=90.45,
        claimed_p_test_mpa=31.79,
    )
    assert "BARLOW_THIN_WALL_OMITTED_0_6P_TRAP" in pv_traps["traps"]
    assert "LEGACY_HYDROTEST_1_5_INSTEAD_OF_1_3_TRAP" in pv_traps["traps"]

    # 3. ASME VIII Div. 1 BM3: MechanixCalc published low-pressure worked example
    pv3 = verify_asme_viii_internal_shell_and_heads(
        p_mpa=1.2,
        r_inner_nom_mm=300.0,
        s_design_mpa=138.0,
        joint_eff_e=1.0,
        corrosion_allowance_mm=1.5,
        t_nom_mm=6.0,
    )
    assert _approx(float(pv3["t_hoop_mm"]), 2.6355, 1e-3)
    assert _approx(float(pv3["t_req_cyl_mm"]), 4.1355, 1e-3)
    assert _approx(float(pv3["p_mawp_mpa"]), 2.0414, 1e-3)

    # 4. ASME VIII Div. 1 UG-28 BM2A & BM2B: Long vs stiffened column vacuum buckling
    bk_long = verify_asme_viii_external_buckling(2.0, 8.0, 200.0, 0.30)
    assert _approx(float(bk_long["p_cr_long_kpa"]), 28.132, 0.05)
    assert _approx(float(bk_long["p_a_asme_long_kpa"]), 9.387, 0.05)
    assert bk_long["passes_external_pressure"] is False

    bk_stiff = verify_asme_viii_external_buckling(2.0, 8.0, 200.0, 0.30, stiffener_spacing_l_m=4.0)
    assert _approx(float(bk_stiff["p_cr_wt_kpa"]), 266.90, 0.2)
    assert _approx(float(bk_stiff["p_a_wt_kpa"]), 88.97, 0.1)
    assert bk_stiff["passes_external_pressure"] is False  # FS=3 flips 266.9 -> 88.97 < 101.325!

    # 5. IEC 60909-0 BM1: LV 400 V bus (630 kVA transformer, c_max=1.05, P_krT=6.5 kW)
    sc1 = verify_iec_60909_short_circuit(
        u_n_v=400.0,
        s_kq_va=250e6,
        r_over_x_q=0.10,
        s_rt_va=630e3,
        u_kr_pct=4.0,
        p_krt_w=6500.0,
        c_max=1.05,
        freq_hz=50.0,
        t_decay_s=0.01,
        t_k_s=0.10,
        k_adiabatic=143.0,
    )
    assert _approx(float(sc1["k_t"]), 0.974894, 1e-4)
    assert _approx(float(sc1["ik_ka"]), 22.9464, 1e-2)
    assert _approx(float(sc1["kappa"]), 1.474574, 1e-4)
    assert _approx(float(sc1["ip_ka"]), 47.8516, 1e-2)
    assert _approx(float(sc1["idc_ka"]), 14.5165, 1e-2)
    assert _approx(float(sc1["ith_ka"]), 24.4373, 1e-2)
    assert _approx(float(sc1["s_min_mm2"]), 54.04, 0.05)

    # 6. IEC 60909-0 BM2: MV 20 kV bus (40 MVA transformer, c_max=1.10, high X/R=21.1)
    sc2 = verify_iec_60909_short_circuit(
        u_n_v=20000.0,
        s_kq_va=2000e6,
        r_over_x_q=0.10,
        s_rt_va=40e6,
        u_kr_pct=12.0,
        u_rr_pct=0.45,
        c_max=1.10,
        freq_hz=50.0,
        t_decay_s=0.05,
        t_k_s=0.10,
        k_adiabatic=143.0,
    )
    assert _approx(float(sc2["k_t"]), 0.974859, 1e-4)
    assert _approx(float(sc2["ik_ka"]), 9.1414, 1e-2)
    assert _approx(float(sc2["kappa"]), 1.870150, 1e-4)
    assert _approx(float(sc2["ip_ka"]), 24.1770, 1e-2)
    assert _approx(float(sc2["idc_ka"]), 6.1419, 1e-2)
    assert _approx(float(sc2["ith_ka"]), 11.8289, 1e-2)
    assert _approx(float(sc2["s_min_mm2"]), 26.16, 0.05)

    # 7. IEC 60909-0 silent trap detection (omitted sqrt(3) in Ik'' & omitted sqrt(2) in ip)
    sc_trap = verify_iec_60909_short_circuit(
        u_n_v=400.0,
        s_kq_va=250e6,
        r_over_x_q=0.10,
        s_rt_va=630e3,
        u_kr_pct=4.0,
        p_krt_w=6500.0,
        c_max=1.05,
        claimed_ik_ka=39.7444,
        claimed_ip_ka=33.8362,
    )
    assert "OMITTED_SQRT3_IN_IK_TRAP" in sc_trap["traps"]
    assert "OMITTED_SQRT2_IN_PEAK_IP_TRAP" in sc_trap["traps"]

    # 8. IEC 60909-0 K_T omission check on BM1 (-2.36% error)
    sc1_nokt = verify_iec_60909_short_circuit(
        u_n_v=400.0,
        s_kq_va=250e6,
        r_over_x_q=0.10,
        s_rt_va=630e3,
        u_kr_pct=4.0,
        p_krt_w=6500.0,
        c_max=1.05,
        apply_kt=False,
    )
    assert _approx(float(sc1_nokt["ik_ka"]), 22.4057, 1e-2)

    # 9. RouteNLP (arXiv:2604.23577) Test 1: n0=20 split-conformal calibration + easy query stops at T1
    calib_20 = [(0.05 + 0.03 * i, 0.90) for i in range(20)] + [(0.75, 0.50), (0.85, 0.40)]
    cal = calibrate_conformal_threshold(calib_20, tau_quality=0.80, alpha=0.05)
    assert cal["n0"] == 20 and cal["rank"] == 20
    assert _approx(float(cal["delta"]), 0.62, 1e-4)
    u_easy = token_uncertainty([0.92, 0.88, 0.85, 0.91])
    assert _approx(u_easy, 0.11, 1e-4)
    res_easy = run_conformal_cascade([u_easy, 0.08, 0.02], [float(cal["delta"]), 0.25], [1.0, 5.0, 50.0])
    assert res_easy["selected_tier"] == 1 and _approx(float(res_easy["cumulative_cost"]), 1.0, 1e-6)

    # 10. RouteNLP Test 1b: Hard query escalates T1 -> T2 -> T3 with cumulative cost 56.0
    u_hard = token_uncertainty([0.40, 0.35, 0.25, 0.30])
    assert _approx(u_hard, 0.675, 1e-4)
    res_hard = run_conformal_cascade([u_hard, 0.32, 0.05], [float(cal["delta"]), 0.25], [1.0, 5.0, 50.0])
    assert res_hard["selected_tier"] == 3 and _approx(float(res_hard["cumulative_cost"]), 56.0, 1e-6)

    # 11. RouteNLP Test 2: Finite-sample edge cases (n0=5 -> +inf; n0=0 -> -inf forces escalation)
    cal_small = calibrate_conformal_threshold([(0.1 * i, 0.9) for i in range(1, 6)], tau_quality=0.80, alpha=0.05)
    assert cal_small["rank"] == 6 and cal_small["delta"] == math.inf
    cal_zero = calibrate_conformal_threshold([(0.2, 0.4), (0.3, 0.5)], tau_quality=0.80, alpha=0.05)
    assert cal_zero["n0"] == 0 and cal_zero["delta"] == -math.inf
    res_forced = run_conformal_cascade([0.05, 0.01], [float(cal_zero["delta"])], [1.0, 50.0])
    assert res_forced["selected_tier"] == 2 and _approx(float(res_forced["cumulative_cost"]), 51.0, 1e-6)

    # 12. RouteNLP Test 3: Exact Wilson score 95% CI monitoring (n=500, k=21 -> [2.8%, 6.3%])
    lo500, hi500 = wilson_score_ci(21, 500)
    assert _approx(lo500 * 100.0, 2.757, 0.1)
    assert _approx(hi500 * 100.0, 6.333, 0.1)

    print("wave180_asme8_iec60909_routenlp_v10_167: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
