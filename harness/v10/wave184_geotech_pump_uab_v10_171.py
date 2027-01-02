#!/usr/bin/env python3
"""
APEX-HERMES v10.171 (Wave 184) — Deterministic Verification Guards:
1. Geotechnical Shallow Foundations & 1D Terzaghi Consolidation (SI)
   - Meyerhof / Vesic / Eurocode 7 bearing capacity with 3-case water-table correction
   - 1D Terzaghi primary consolidation (NC, OC Case A, OC Case B) & time-rate T_v(U) + Fourier exact check
   - Silent LLM trap auditor (gamma_sat vs gamma', ln vs log10, H_dr double drainage 4x error, T_v > 60%)
2. Centrifugal Pump Hydraulics & Cavitation Margin (ISO 9906 / ANSI/HI 9.6.1, SI)
   - Arden Buck (1996) water vapor pressure P_v(T), NPSH_a & ANSI/HI 9.6.1 margin/ratio check
   - Affinity laws (N, D scaling for Q, H, P, NPSH_r), hydraulic/shaft/motor power, n_q & S_s
   - Silent LLM trap auditor (flipped z_s sign, omitted P_v, gauge P_tank, N^2 power, P_h * eta_p)
3. UAB — Uncertainty-Aware Budget Allocation for Adaptive Test-Time Reasoning (arXiv:2605.26849v2)
   - Normalized Shannon vote entropy H_i (Eq. 5), p_i = exp(-H_i / tau) (Eq. 6)
   - Exact marginal-greedy concave coverage allocator Delta_i = p_i * (1 - p_i)^(K + n_i) (Algorithm 1)
   - Production early-exit guard when max marginal gain == 0.0 on unanimous batches

Pure Python 3 stdlib only. Zero external dependencies.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. GEOTECHNICAL BEARING CAPACITY (VESIC/MEYERHOF/EC7) & 1D CONSOLIDATION
# =============================================================================

GAMMA_W_KN_M3 = 9.81
G_STD_M_S2 = 9.80665


def bearing_capacity_factors(phi_deg: float, n_gamma_method: str = "vesic") -> Dict[str, float]:
    """Compute Reissner N_q, Prandtl N_c, and N_gamma (vesic | meyerhof | ec7)."""
    if not (0.0 <= phi_deg < 60.0):
        raise ValueError("phi_deg must be in [0, 60)")
    method = n_gamma_method.lower()
    if method not in ("vesic", "meyerhof", "ec7"):
        raise ValueError("n_gamma_method must be 'vesic', 'meyerhof', or 'ec7'")

    if phi_deg == 0.0:
        return {"N_q": 1.0, "N_c": math.pi + 2.0, "N_gamma": 0.0}

    phi = math.radians(phi_deg)
    tan_phi = math.tan(phi)
    n_q = math.exp(math.pi * tan_phi) * (math.tan(math.pi / 4.0 + phi / 2.0) ** 2)
    n_c = (n_q - 1.0) / tan_phi
    if method == "vesic":
        n_gamma = 2.0 * (n_q + 1.0) * tan_phi
    elif method == "meyerhof":
        n_gamma = (n_q - 1.0) * math.tan(1.4 * phi)
    else:  # ec7 / Hansen
        n_gamma = 2.0 * (n_q - 1.0) * tan_phi
    return {"N_q": n_q, "N_c": n_c, "N_gamma": n_gamma}


def shallow_foundation_bearing_si(
    b_m: float,
    l_m: float,
    d_f_m: float,
    c_prime_kpa: float,
    phi_deg: float,
    gamma_moist: float,
    gamma_sat: float,
    z_w_m: float,
    fs: float = 3.0,
    n_gamma_method: str = "vesic",
    d_c_method: str = "vesic",
    e_b_m: float = 0.0,
    e_l_m: float = 0.0,
    gamma_w: float = GAMMA_W_KN_M3,
) -> Dict[str, object]:
    """
    General shallow foundation bearing capacity (SI) with 3-case water-table correction.
    Case I: 0 <= z_w <= D_f
    Case II: D_f < z_w < D_f + B'
    Case III: z_w >= D_f + B'
    """
    b_eff = b_m - 2.0 * e_b_m
    l_eff = l_m - 2.0 * e_l_m
    if min(b_eff, l_eff, gamma_moist, gamma_sat, fs) <= 0.0 or d_f_m < 0.0 or c_prime_kpa < 0.0 or z_w_m < 0.0:
        raise ValueError("Invalid shallow foundation parameters")
    if b_eff > l_eff:
        b_eff, l_eff = l_eff, b_eff

    factors = bearing_capacity_factors(phi_deg, n_gamma_method=n_gamma_method)
    n_q, n_c, n_gamma = factors["N_q"], factors["N_c"], factors["N_gamma"]
    phi = math.radians(phi_deg)
    tan_phi = math.tan(phi)
    sin_phi = math.sin(phi)

    # Shape factors (De Beer / Vesic)
    b_over_l = b_eff / l_eff
    s_c = 1.0 + b_over_l * (n_q / n_c)
    s_q = 1.0 + b_over_l * tan_phi
    s_gamma = 1.0 - 0.4 * b_over_l

    # Depth factors (Hansen / Vesic)
    df_over_b = d_f_m / b_eff
    k_depth = df_over_b if df_over_b <= 1.0 else math.atan(df_over_b)
    d_q = 1.0 + 2.0 * tan_phi * ((1.0 - sin_phi) ** 2) * k_depth if phi_deg > 0.0 else 1.0
    if phi_deg == 0.0 or d_c_method.lower() == "hansen":
        d_c = 1.0 + 0.4 * k_depth
    else:
        d_c = d_q - (1.0 - d_q) / (n_c * tan_phi)
    d_gamma = 1.0

    # 3-case water-table correction
    gamma_sub = gamma_sat - gamma_w
    if z_w_m <= d_f_m:
        wt_case = "CASE_I"
        q_prime = gamma_moist * z_w_m + gamma_sub * (d_f_m - z_w_m)
        gamma_eff = gamma_sub
    elif z_w_m < d_f_m + b_eff:
        wt_case = "CASE_II"
        q_prime = gamma_moist * d_f_m
        gamma_eff = gamma_sub + ((z_w_m - d_f_m) / b_eff) * (gamma_moist - gamma_sub)
    else:
        wt_case = "CASE_III"
        q_prime = gamma_moist * d_f_m
        gamma_eff = gamma_moist

    term_c = c_prime_kpa * n_c * s_c * d_c
    term_q = q_prime * n_q * s_q * d_q
    term_gamma = 0.5 * gamma_eff * b_eff * n_gamma * s_gamma * d_gamma
    q_u = term_c + term_q + term_gamma
    q_all = q_u / fs
    q_load_all = q_all * b_eff * l_eff

    return {
        "wt_case": wt_case,
        "gamma_sub": gamma_sub,
        "gamma_eff": gamma_eff,
        "q_prime_kpa": q_prime,
        "N_q": n_q,
        "N_c": n_c,
        "N_gamma": n_gamma,
        "s_c": s_c,
        "s_q": s_q,
        "s_gamma": s_gamma,
        "d_c": d_c,
        "d_q": d_q,
        "d_gamma": d_gamma,
        "term_c_kpa": term_c,
        "term_q_kpa": term_q,
        "term_gamma_kpa": term_gamma,
        "q_u_kpa": q_u,
        "q_all_kpa": q_all,
        "Q_all_kn": q_load_all,
    }


def terzaghi_tv_from_u(u_frac: float) -> float:
    """Casagrande/Terzaghi time factor T_v(U) for U in (0, 1)."""
    if not (0.0 < u_frac < 1.0):
        raise ValueError("Consolidation degree u_frac must lie strictly in (0, 1)")
    if u_frac <= 0.60:
        return (math.pi / 4.0) * (u_frac ** 2)
    return 1.781 - 0.933 * math.log10(100.0 * (1.0 - u_frac))


def terzaghi_u_fourier(t_v: float, n_terms: int = 200) -> float:
    """Exact 1D Terzaghi Fourier series U(T_v) = 1 - sum_{m=0}^{inf} (2/M^2) exp(-M^2 T_v)."""
    if t_v < 0.0:
        raise ValueError("t_v must be >= 0")
    if t_v == 0.0:
        return 0.0
    total = 0.0
    for m in range(n_terms):
        m_val = 0.5 * math.pi * (2 * m + 1)
        exponent = -(m_val * m_val) * t_v
        if exponent < -700.0:
            break
        total += (2.0 / (m_val * m_val)) * math.exp(exponent)
    return max(0.0, min(1.0, 1.0 - total))


def terzaghi_consolidation_si(
    h0_m: float,
    e0: float,
    c_c: float,
    c_s: float,
    sigma0_kpa: float,
    sigma_p_kpa: float,
    delta_sigma_kpa: float,
    c_v_m2_yr: float,
    double_drainage: bool = True,
    target_u_frac: float = 0.90,
) -> Dict[str, object]:
    """
    1D Terzaghi primary consolidation settlement S_c [m] and time-to-U [yr].
    Handles NC, OC Case A (sigma_f <= sigma_p), and OC Case B (sigma_0 < sigma_p < sigma_f).
    """
    if min(h0_m, c_c, c_s, sigma0_kpa, sigma_p_kpa, delta_sigma_kpa, c_v_m2_yr) <= 0.0 or e0 <= 0.0:
        raise ValueError("Invalid consolidation parameters")

    sigma_f = sigma0_kpa + delta_sigma_kpa
    ocr = sigma_p_kpa / sigma0_kpa
    factor = h0_m / (1.0 + e0)

    if sigma_p_kpa <= sigma0_kpa + 1e-12:
        regime = "NC"
        s_recomp_m = 0.0
        s_virgin_m = c_c * factor * math.log10(sigma_f / sigma0_kpa)
    elif sigma_f <= sigma_p_kpa:
        regime = "OC_CASE_A"
        s_recomp_m = c_s * factor * math.log10(sigma_f / sigma0_kpa)
        s_virgin_m = 0.0
    else:
        regime = "OC_CASE_B"
        s_recomp_m = c_s * factor * math.log10(sigma_p_kpa / sigma0_kpa)
        s_virgin_m = c_c * factor * math.log10(sigma_f / sigma_p_kpa)

    s_total_m = s_recomp_m + s_virgin_m
    h_dr = (0.5 * h0_m) if double_drainage else h0_m
    t_v = terzaghi_tv_from_u(target_u_frac)
    t_yr = (t_v * (h_dr ** 2)) / c_v_m2_yr
    u_fourier_check = terzaghi_u_fourier(t_v)

    return {
        "regime": regime,
        "OCR": ocr,
        "sigma_f_kpa": sigma_f,
        "S_recomp_mm": s_recomp_m * 1000.0,
        "S_virgin_mm": s_virgin_m * 1000.0,
        "S_total_mm": s_total_m * 1000.0,
        "H_dr_m": h_dr,
        "T_v": t_v,
        "U_fourier_check": u_fourier_check,
        "t_target_yr": t_yr,
        "trap_ln_instead_of_log10_mm": s_total_m * 1000.0 * math.log(10.0),
        "trap_single_drainage_yr": (t_v * (h0_m ** 2)) / c_v_m2_yr,
        "trap_parabolic_tv_yr": ((math.pi / 4.0) * (target_u_frac ** 2) * (h_dr ** 2)) / c_v_m2_yr,
    }


# =============================================================================
# 2. CENTRIFUGAL PUMP HYDRAULICS — NPSH, AFFINITY LAWS & SPECIFIC SPEED (SI)
# =============================================================================


def water_vapor_pressure_buck_pa(temp_c: float) -> float:
    """Arden Buck (1996) saturation vapor pressure of liquid water [Pa] for T in [0, 100] degC."""
    if not (0.0 <= temp_c <= 100.0):
        raise ValueError("temp_c must be in [0, 100] degC")
    return 611.21 * math.exp((18.678 - temp_c / 234.5) * (temp_c / (257.14 + temp_c)))


def pump_npsh_check_si(
    p_atm_pa: float,
    p_g_tank_pa: float,
    p_v_pa: float,
    rho_kg_m3: float,
    z_s_m: float,
    h_f_s_m: float,
    npsh_r_m: float,
    margin_abs_m: float = 1.0,
    margin_ratio_hi: float = 1.30,
    g: float = G_STD_M_S2,
) -> Dict[str, object]:
    """
    Compute NPSH_a and evaluate ANSI/HI 9.6.1 cavitation safety margins.
    z_s_m > 0 for flooded suction, z_s_m < 0 for suction lift.
    """
    if min(p_atm_pa, rho_kg_m3, npsh_r_m, g) <= 0.0 or p_v_pa < 0.0 or h_f_s_m < 0.0:
        raise ValueError("Invalid NPSH parameters")
    p_abs_surf = p_atm_pa + p_g_tank_pa
    h_surf = p_abs_surf / (rho_kg_m3 * g)
    h_vap = p_v_pa / (rho_kg_m3 * g)
    npsh_a = h_surf - h_vap + z_s_m - h_f_s_m
    delta_npsh = npsh_a - npsh_r_m
    ratio = npsh_a / npsh_r_m
    cavitates = npsh_a < npsh_r_m
    pass_hi = (delta_npsh >= margin_abs_m) and (ratio >= margin_ratio_hi)

    return {
        "h_surf_m": h_surf,
        "h_vap_m": h_vap,
        "NPSH_a_m": npsh_a,
        "delta_NPSH_m": delta_npsh,
        "ratio_NPSH": ratio,
        "cavitates": cavitates,
        "pass_hi_margin": pass_hi,
        "trap_flipped_zs_m": h_surf - h_vap - z_s_m - h_f_s_m,
        "trap_omitted_pv_m": h_surf + z_s_m - h_f_s_m,
        "trap_gauge_only_m": (p_g_tank_pa - p_v_pa) / (rho_kg_m3 * g) + z_s_m - h_f_s_m,
    }


def pump_affinity_and_power_si(
    n1_rpm: float,
    q1_m3_s: float,
    h1_m: float,
    npsh_r1_m: float,
    rho_kg_m3: float,
    eta_p: float,
    eta_m: float,
    n2_rpm: float,
    d1_m: float = 1.0,
    d2_m: float = 1.0,
    double_suction: bool = False,
    g: float = G_STD_M_S2,
) -> Dict[str, object]:
    """
    Centrifugal pump baseline power, metric specific speeds (n_q, S_s),
    and affinity-law scaling to (N2, D2).
    """
    if min(n1_rpm, q1_m3_s, h1_m, npsh_r1_m, rho_kg_m3, n2_rpm, d1_m, d2_m) <= 0.0:
        raise ValueError("All pump physical quantities must be > 0")
    if not (0.0 < eta_p <= 1.0 and 0.0 < eta_m <= 1.0):
        raise ValueError("Efficiencies eta_p and eta_m must be in (0, 1]")

    # Baseline (state 1)
    p_h1_kw = rho_kg_m3 * g * q1_m3_s * h1_m / 1000.0
    p_shaft1_kw = p_h1_kw / eta_p
    p_elec1_kw = p_shaft1_kw / eta_m
    n_q1 = n1_rpm * math.sqrt(q1_m3_s) / (h1_m ** 0.75)
    q_eye1 = 0.5 * q1_m3_s if double_suction else q1_m3_s
    s_s1 = n1_rpm * math.sqrt(q_eye1) / (npsh_r1_m ** 0.75)

    # Affinity scaling (state 2)
    r_n = n2_rpm / n1_rpm
    r_d = d2_m / d1_m
    scale = r_n * r_d
    q2_m3_s = q1_m3_s * scale
    h2_m = h1_m * (scale ** 2)
    p_h2_kw = p_h1_kw * (scale ** 3)
    p_shaft2_kw = p_shaft1_kw * (scale ** 3)
    p_elec2_kw = p_elec1_kw * (scale ** 3)
    npsh_r2_m = npsh_r1_m * (r_n ** 2)
    n_q2 = n2_rpm * math.sqrt(q2_m3_s) / (h2_m ** 0.75)

    return {
        "P_h1_kw": p_h1_kw,
        "P_shaft1_kw": p_shaft1_kw,
        "P_elec1_kw": p_elec1_kw,
        "n_q1": n_q1,
        "S_s1": s_s1,
        "Q2_m3_s": q2_m3_s,
        "Q2_m3_h": q2_m3_s * 3600.0,
        "H2_m": h2_m,
        "P_h2_kw": p_h2_kw,
        "P_shaft2_kw": p_shaft2_kw,
        "P_elec2_kw": p_elec2_kw,
        "NPSH_r2_m": npsh_r2_m,
        "n_q2": n_q2,
        "trap_n2_power_kw": p_shaft1_kw * (scale ** 2),
        "trap_mul_eta_p_kw": p_h1_kw * eta_p,
    }


# =============================================================================
# 3. UAB — UNCERTAINTY-AWARE BUDGET ALLOCATION (ARXIV:2605.26849V2)
# =============================================================================


def uab_normalized_vote_entropy(votes: Sequence[object]) -> float:
    """
    UAB Eq. (4)-(5): Normalized Shannon vote entropy H_i in [0, 1] for K >= 2 votes.
    """
    k = len(votes)
    if k < 2:
        raise ValueError("Phase-1 reveal count K must be >= 2 for vote entropy")
    counts = Counter(votes)
    if len(counts) == 1:
        return 0.0
    log_k = math.log(k)
    entropy = 0.0
    for cnt in counts.values():
        q = cnt / k
        entropy -= q * math.log(q)
    return max(0.0, min(1.0, entropy / log_k))


def uab_unimodal_peak_p(k: int, extra_e: int = 0) -> float:
    """UAB Appendix C Eq. (15): Unimodal marginal-gain peak p* = 1 / (K + e + 1)."""
    if k < 1 or extra_e < 0:
        raise ValueError("k >= 1 and extra_e >= 0 required")
    return 1.0 / (k + extra_e + 1)


def uab_allocate_budget(
    phase1_votes: Sequence[Sequence[object]],
    avg_budget_n: int,
    tau: float = 1.0,
    early_exit_on_zero_gain: bool = False,
) -> Dict[str, object]:
    """
    UAB Algorithm 1 (arXiv:2605.26849v2):
    Exact marginal-greedy concave coverage maximization:
      Delta_i(N_i) = p_i * (1 - p_i)^(K + n_i),  p_i = exp(-H_i / tau).
    Tie-breaks by lowest question index i.
    If early_exit_on_zero_gain=True, stops allocating once max Delta_i == 0.0
    (production cost-saving guard for unanimous batches).
    """
    m = len(phase1_votes)
    if m == 0:
        raise ValueError("phase1_votes must be non-empty")
    k = len(phase1_votes[0])
    if k < 2 or any(len(v) != k for v in phase1_votes):
        raise ValueError("All questions must have the same Phase-1 vote count K >= 2")
    if avg_budget_n < k or tau <= 0.0:
        raise ValueError("avg_budget_n must be >= K and tau > 0")

    b_total = avg_budget_n * m
    b_eff = b_total - k * m

    entropies = [uab_normalized_vote_entropy(v) for v in phase1_votes]
    probs = [math.exp(-h / tau) for h in entropies]
    extra = [0] * m

    # Max-heap via (-Delta_i, index) for deterministic lowest-index tie-breaking
    heap: List[Tuple[float, int]] = []
    for i, p_i in enumerate(probs):
        delta = p_i * ((1.0 - p_i) ** k)
        heapq.heappush(heap, (-delta, i))

    allocated_extra = 0
    for _ in range(b_eff):
        neg_delta, idx = heapq.heappop(heap)
        if early_exit_on_zero_gain and (-neg_delta) <= 0.0:
            heapq.heappush(heap, (neg_delta, idx))
            break
        extra[idx] += 1
        allocated_extra += 1
        p_i = probs[idx]
        next_delta = p_i * ((1.0 - p_i) ** (k + extra[idx]))
        heapq.heappush(heap, (-next_delta, idx))

    allocations = [k + e for e in extra]
    expected_cov = sum(1.0 - ((1.0 - p_i) ** n_i) for p_i, n_i in zip(probs, allocations))
    uniform_cov = sum(1.0 - ((1.0 - p_i) ** avg_budget_n) for p_i in probs)

    return {
        "H": entropies,
        "p": probs,
        "n_extra": extra,
        "N_alloc": allocations,
        "budget_used": k * m + allocated_extra,
        "budget_saved": b_eff - allocated_extra,
        "expected_coverage": expected_cov,
        "uniform_coverage": uniform_cov,
        "coverage_gain": expected_cov - uniform_cov,
        "p_star_e0": uab_unimodal_peak_p(k, 0),
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12 TESTS)
# =============================================================================


def _approx(a: float, b: float, rel: float = 1e-3, abs_tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def run_selftests() -> None:
    passed = 0
    total = 12

    # T1: Vesic Rectangular Footing with Intermediate Water Table (Case II)
    f1 = shallow_foundation_bearing_si(
        b_m=2.5, l_m=4.0, d_f_m=1.5, c_prime_kpa=12.0, phi_deg=32.0,
        gamma_moist=18.5, gamma_sat=20.8, z_w_m=2.3, fs=3.0,
        n_gamma_method="vesic", d_c_method="vesic",
    )
    assert f1["wt_case"] == "CASE_II"
    assert _approx(float(f1["gamma_eff"]), 13.3932, rel=1e-4)
    assert _approx(float(f1["q_u_kpa"]), 2125.4635, rel=1e-4)
    assert _approx(float(f1["Q_all_kn"]), 7084.88, rel=1e-4)
    passed += 1

    # T2: Bearing capacity method cross-checks (Hansen d_c, Meyerhof N_gamma, phi=0 limit)
    f_hansen = shallow_foundation_bearing_si(
        2.5, 4.0, 1.5, 12.0, 32.0, 18.5, 20.8, 2.3, n_gamma_method="vesic", d_c_method="hansen"
    )
    f_meyer = shallow_foundation_bearing_si(
        2.5, 4.0, 1.5, 12.0, 32.0, 18.5, 20.8, 2.3, n_gamma_method="meyerhof", d_c_method="vesic"
    )
    f_phi0 = bearing_capacity_factors(0.0, "vesic")
    assert _approx(float(f_hansen["q_u_kpa"]), 2165.5427, rel=1e-4)
    assert _approx(float(f_meyer["q_u_kpa"]), 2022.6017, rel=1e-4)
    assert _approx(f_phi0["N_c"], 5.141593, rel=1e-5) and f_phi0["N_gamma"] == 0.0
    passed += 1

    # T3: 1D Terzaghi Consolidation — OC Case B, Double Drainage, t_90 & Fourier cross-check
    c1 = terzaghi_consolidation_si(
        h0_m=4.0, e0=0.92, c_c=0.36, c_s=0.06,
        sigma0_kpa=80.0, sigma_p_kpa=135.0, delta_sigma_kpa=110.0,
        c_v_m2_yr=2.8, double_drainage=True, target_u_frac=0.90,
    )
    assert c1["regime"] == "OC_CASE_B"
    assert _approx(float(c1["S_recomp_mm"]), 28.405, rel=1e-3)
    assert _approx(float(c1["S_virgin_mm"]), 111.315, rel=1e-3)
    assert _approx(float(c1["S_total_mm"]), 139.720, rel=1e-3)
    assert _approx(float(c1["T_v"]), 0.8480, rel=1e-4)
    assert _approx(float(c1["U_fourier_check"]), 0.899979, rel=1e-4)
    assert _approx(float(c1["t_target_yr"]), 1.211429, rel=1e-4)
    passed += 1

    # T4: Geotech Silent Traps (ln vs log10 = 2.3026x, single drainage = 4.0x, parabolic Tv at U=90% = -24.98%)
    assert _approx(float(c1["trap_ln_instead_of_log10_mm"]), 321.718, rel=1e-3)
    assert _approx(float(c1["trap_single_drainage_yr"]) / float(c1["t_target_yr"]), 4.0, rel=1e-9)
    assert _approx(float(c1["trap_parabolic_tv_yr"]), 0.908818, rel=1e-4)
    passed += 1

    # T5: Arden Buck (1996) Water Vapor Pressure at 20, 60, 80 degC (<= 0.05% error vs IAPWS)
    pv20 = water_vapor_pressure_buck_pa(20.0)
    pv60 = water_vapor_pressure_buck_pa(60.0)
    pv80 = water_vapor_pressure_buck_pa(80.0)
    assert _approx(pv20, 2338.34, rel=1e-4)
    assert _approx(pv60, 19945.15, rel=1e-4)
    assert _approx(pv80, 47410.27, rel=1e-4)
    passed += 1

    # T6: Hot-Water Suction-Lift Cavitation / NPSH (80 degC, z_s=-1.80 m) -> Cavitates!
    p1 = pump_npsh_check_si(
        p_atm_pa=101325.0, p_g_tank_pa=0.0, p_v_pa=pv80, rho_kg_m3=971.8,
        z_s_m=-1.80, h_f_s_m=0.90, npsh_r_m=3.20, margin_abs_m=1.0, margin_ratio_hi=1.30,
    )
    assert _approx(float(p1["NPSH_a_m"]), 2.9573, rel=1e-4)
    assert p1["cavitates"] is True and p1["pass_hi_margin"] is False
    assert _approx(float(p1["ratio_NPSH"]), 0.9242, rel=1e-3)
    passed += 1

    # T7: NPSH Silent Traps (flipped z_s = 6.5573 m, omitted P_v = 7.9321 m, gauge-only = -7.6748 m)
    assert _approx(float(p1["trap_flipped_zs_m"]), 6.5573, rel=1e-4)
    assert _approx(float(p1["trap_omitted_pv_m"]), 7.9321, rel=1e-4)
    assert _approx(float(p1["trap_gauge_only_m"]), -7.6748, rel=1e-4)
    passed += 1

    # T8: Centrifugal Pump VFD Speed-Scaling Affinity, Power & Specific Speed (1450 -> 1160 rpm)
    a1 = pump_affinity_and_power_si(
        n1_rpm=1450.0, q1_m3_s=0.050, h1_m=42.0, npsh_r1_m=3.50,
        rho_kg_m3=998.2, eta_p=0.78, eta_m=0.93, n2_rpm=1160.0,
    )
    assert _approx(float(a1["P_shaft1_kw"]), 26.3550, rel=1e-4)
    assert _approx(float(a1["P_elec1_kw"]), 28.3387, rel=1e-4)
    assert _approx(float(a1["n_q1"]), 19.652, rel=5e-4)
    assert _approx(float(a1["S_s1"]), 126.71, rel=5e-4)
    assert _approx(float(a1["Q2_m3_h"]), 144.0, rel=1e-6)
    assert _approx(float(a1["H2_m"]), 26.88, rel=1e-6)
    assert _approx(float(a1["P_shaft2_kw"]), 13.4938, rel=1e-4)
    assert _approx(float(a1["NPSH_r2_m"]), 2.24, rel=1e-6)
    assert _approx(float(a1["n_q1"]), float(a1["n_q2"]), rel=1e-12)
    assert _approx(float(a1["trap_n2_power_kw"]), 16.8672, rel=1e-4)
    assert _approx(float(a1["trap_mul_eta_p_kw"]), 16.0344, rel=1e-4)
    passed += 1

    # T9: UAB Test 1 — Paper Fig. 1 Canonical K=2 Degeneracy (M=4, N=4, B=16)
    u1 = uab_allocate_budget([["A", "A"], ["42", "42"], ["3", "5"], ["x", "y"]], avg_budget_n=4, tau=1.0)
    assert u1["N_alloc"] == [2, 2, 6, 6]
    assert u1["budget_used"] == 16
    assert _approx(float(u1["expected_coverage"]), 3.872406, rel=1e-5)
    assert _approx(float(u1["p_star_e0"]), 1.0 / 3.0, rel=1e-9)
    passed += 1

    # T10: UAB Test 2 — Non-degenerate 3-tier Difficulty (K=4, M=3, N=6, B=18)
    u2 = uab_allocate_budget(
        [["A", "A", "A", "A"], ["A", "A", "A", "B"], ["A", "B", "C", "D"]],
        avg_budget_n=6, tau=1.0,
    )
    assert u2["N_alloc"] == [4, 5, 9]
    assert _approx(float(u2["expected_coverage"]), 2.979764, rel=1e-5)
    assert _approx(float(u2["uniform_coverage"]), 2.934829, rel=1e-5)
    assert float(u2["coverage_gain"]) > 0.044
    passed += 1

    # T11: UAB Test 3 — Unanimous Batch Tie-Break vs Production Early-Exit Guard
    u3_std = uab_allocate_budget([["7", "7"], ["7", "7"], ["7", "7"]], avg_budget_n=4, early_exit_on_zero_gain=False)
    u3_opt = uab_allocate_budget([["7", "7"], ["7", "7"], ["7", "7"]], avg_budget_n=4, early_exit_on_zero_gain=True)
    assert u3_std["N_alloc"] == [8, 2, 2] and u3_std["budget_saved"] == 0
    assert u3_opt["N_alloc"] == [2, 2, 2] and u3_opt["budget_saved"] == 6
    passed += 1

    # T12: Geotech Case I WT & NC/OC_CASE_A Consolidation Branches
    f_c1 = shallow_foundation_bearing_si(2.0, 2.0, 1.5, 0.0, 30.0, 18.0, 20.0, z_w_m=0.5)
    assert f_c1["wt_case"] == "CASE_I"
    assert _approx(float(f_c1["q_prime_kpa"]), 18.0 * 0.5 + (20.0 - 9.81) * 1.0, rel=1e-6)
    c_nc = terzaghi_consolidation_si(3.0, 0.80, 0.30, 0.05, 100.0, 100.0, 50.0, 2.0, double_drainage=False, target_u_frac=0.50)
    c_oca = terzaghi_consolidation_si(3.0, 0.80, 0.30, 0.05, 100.0, 200.0, 50.0, 2.0, double_drainage=False, target_u_frac=0.50)
    assert c_nc["regime"] == "NC" and c_oca["regime"] == "OC_CASE_A"
    assert _approx(float(c_nc["S_total_mm"]) / float(c_oca["S_total_mm"]), 6.0, rel=1e-6)
    passed += 1

    print(
        f"wave184_geotech_pump_uab_v10_171 SELFTEST: {passed}/{total} PASS "
        f"(Vesic_qu={f1['q_u_kpa']:.2f}kPa, Terzaghi_Sc={c1['S_total_mm']:.2f}mm/t90={c1['t_target_yr']:.3f}yr, "
        f"NPSHa={p1['NPSH_a_m']:.3f}m, P_shaft2={a1['P_shaft2_kw']:.3f}kW, "
        f"UAB_N={u2['N_alloc']}/cov={u2['expected_coverage']:.4f})"
    )


if __name__ == "__main__":
    run_selftests()
