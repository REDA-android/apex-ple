#!/usr/bin/env python3
"""
APEX-HERMES v10.172 (Wave 185) — Deterministic Verification Guards:
1. Power Systems, Harmonics & Transformer Derating (IEEE 519-2022, IEEE C57.110, IEC 60364)
   - Harmonic RMS, THD_I vs TDD, IEEE 519-2022 Table 2 limits (<= 69 kV) incl. even-harmonic rule
   - IEEE C57.110 F_HL, K-factor = F_HL * (I_rms / I_R)^2, I_max(pu) derating
   - 3-phase AC feeder voltage drop & transformer efficiency / x_max = sqrt(P0 / Pcu)
2. High-Cycle Metal Fatigue & LEFM Fracture Mechanics (Shigley Ch. 6, ASTM E647, SI)
   - Modified Goodman, Soderberg, Gerber (exact quadratic root), ASME-Elliptic + mandatory Langer yield
   - Basquin S-N curve & Palmgren-Miner cumulative damage D = sum(n_i / N_i)
   - LEFM K_I = Y * sigma * sqrt(pi * a), critical crack a_c, Paris Law N_f (m != 2 & m == 2) + closure
3. IEW — Inverse-Entropy Weighted Voting (arXiv:2511.02309, Sharma & Chopra, Nov 2025)
   - Token Shannon entropy (bits, [0, 20] guard), chain aggregators (mean/median/max/min)
   - w_i = 1 / max(H_i, 1e-10), normalized weighted voting, and Appendix E.1 majority fallback

Pure Python 3 stdlib only. Zero external dependencies.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. POWER SYSTEMS — IEEE 519-2022, IEEE C57.110 & 3-PHASE VOLTAGE DROP
# =============================================================================

# IEEE 519-2022 Table 2 (120 V through 69 kV):
# (max_isc_il_exclusive, lim_2_10, lim_11_16, lim_17_22, lim_23_34, lim_35_50, lim_tdd)
IEEE_519_2022_TABLE2: Tuple[Tuple[float, float, float, float, float, float, float], ...] = (
    (20.0, 4.0, 2.0, 1.5, 0.6, 0.3, 5.0),
    (50.0, 7.0, 3.5, 2.5, 1.0, 0.5, 8.0),
    (100.0, 10.0, 4.5, 4.0, 1.5, 0.7, 12.0),
    (1000.0, 12.0, 5.5, 5.0, 2.0, 1.0, 15.0),
    (float("inf"), 15.0, 7.0, 6.0, 2.5, 1.4, 20.0),
)


def ieee519_table2_row(isc_over_il: float) -> Tuple[float, float, float, float, float, float]:
    """Return IEEE 519-2022 Table 2 limits (%) for systems <= 69 kV given I_sc / I_L."""
    if isc_over_il <= 0.0:
        raise ValueError("isc_over_il must be > 0")
    for bound, b1, b2, b3, b4, b5, tdd_lim in IEEE_519_2022_TABLE2:
        if isc_over_il < bound:
            return (b1, b2, b3, b4, b5, tdd_lim)
    return IEEE_519_2022_TABLE2[-1][1:]


def harmonic_and_transformer_derating_si(
    harmonics_a: Dict[int, float],
    i_l_demand_a: float,
    i_sc_a: float,
    i_rated_tx_a: float,
    p_ec_r_pu: float = 0.15,
) -> Dict[str, object]:
    """
    Evaluate IEEE 519-2022 THD_I / TDD & individual harmonic limits plus
    IEEE C57.110 F_HL, K-factor, and transformer I_max(pu) derating.
    """
    if 1 not in harmonics_a or harmonics_a[1] <= 0.0:
        raise ValueError("Fundamental current harmonics_a[1] must be present and > 0")
    if min(i_l_demand_a, i_sc_a, i_rated_tx_a) <= 0.0 or p_ec_r_pu < 0.0:
        raise ValueError("Invalid demand, short-circuit, rated current, or P_EC-R")

    i1 = harmonics_a[1]
    sum_i2 = sum(val * val for val in harmonics_a.values())
    sum_h_i2 = sum(val * val for h, val in harmonics_a.items() if h >= 2)
    i_rms = math.sqrt(sum_i2)
    i_harm_rms = math.sqrt(sum_h_i2)

    thd_i_pct = 100.0 * i_harm_rms / i1
    tdd_pct = 100.0 * i_harm_rms / i_l_demand_a

    isc_il = i_sc_a / i_l_demand_a
    b1, b2, b3, b4, b5, tdd_limit_pct = ieee519_table2_row(isc_il)
    tdd_pass = tdd_pct <= tdd_limit_pct + 1e-12

    failed_orders: List[int] = []
    for h, val in sorted(harmonics_a.items()):
        if h < 2 or h > 50:
            continue
        pct_il = 100.0 * val / i_l_demand_a
        if h < 11:
            lim = b1
        elif h < 17:
            lim = b2
        elif h < 23:
            lim = b3
        elif h < 35:
            lim = b4
        else:
            lim = b5
        # IEEE 519-2022: even harmonics h <= 6 limited to 50% of table limit
        if h <= 6 and (h % 2 == 0):
            lim *= 0.5
        if pct_il > lim + 1e-12:
            failed_orders.append(h)

    # IEEE C57.110 F_HL (exact h^2) and K-factor
    f_hl = sum((val * val) * (h * h) for h, val in harmonics_a.items()) / sum_i2
    k_factor = sum(((val / i_rated_tx_a) ** 2) * (h * h) for h, val in harmonics_a.items())
    i_max_pu = math.sqrt((1.0 + p_ec_r_pu) / (1.0 + f_hl * p_ec_r_pu))

    # Silent trap: linear h instead of h^2
    f_hl_trap_linear_h = sum((val * val) * h for h, val in harmonics_a.items()) / sum_i2
    i_max_pu_trap_linear_h = math.sqrt((1.0 + p_ec_r_pu) / (1.0 + f_hl_trap_linear_h * p_ec_r_pu))

    return {
        "I_rms_a": i_rms,
        "I_harm_rms_a": i_harm_rms,
        "THD_I_pct": thd_i_pct,
        "TDD_pct": tdd_pct,
        "Isc_over_IL": isc_il,
        "TDD_limit_pct": tdd_limit_pct,
        "tdd_pass": tdd_pass,
        "failed_harmonic_orders": failed_orders,
        "F_HL": f_hl,
        "K_factor": k_factor,
        "I_max_pu": i_max_pu,
        "trap_F_HL_linear_h": f_hl_trap_linear_h,
        "trap_I_max_pu_linear_h": i_max_pu_trap_linear_h,
    }


def feeder_voltage_drop_and_tx_eff_si(
    v_ll_v: float,
    current_a: float,
    length_km: float,
    r_ohm_km: float,
    x_ohm_km: float,
    pf: float,
    s_rated_kva: float,
    p0_kw: float,
    p_cu_full_kw: float,
    load_fraction_x: float = 1.0,
) -> Dict[str, object]:
    """
    3-phase balanced AC feeder voltage drop (IEC 60364) and transformer efficiency / x_max.
    """
    if min(v_ll_v, current_a, length_km, s_rated_kva, p0_kw, p_cu_full_kw) <= 0.0:
        raise ValueError("Invalid positive feeder or transformer parameters")
    if r_ohm_km < 0.0 or x_ohm_km < 0.0 or not (0.0 < pf <= 1.0) or load_fraction_x <= 0.0:
        raise ValueError("Invalid impedance, power factor, or load fraction")

    sin_phi = math.sqrt(max(0.0, 1.0 - pf * pf))
    dv_3ph_v = math.sqrt(3.0) * current_a * length_km * (r_ohm_km * pf + x_ohm_km * sin_phi)
    dv_3ph_pct = 100.0 * dv_3ph_v / v_ll_v

    # Silent traps on voltage drop
    dv_trap_factor2_v = 2.0 * current_a * length_km * (r_ohm_km * pf + x_ohm_km * sin_phi)
    dv_trap_no_x_v = math.sqrt(3.0) * current_a * length_km * (r_ohm_km * pf)

    # Transformer efficiency & maximum efficiency load fraction
    x_max = math.sqrt(p0_kw / p_cu_full_kw)
    p_out_kw = load_fraction_x * s_rated_kva * pf
    eta_pct = 100.0 * p_out_kw / (p_out_kw + p0_kw + (load_fraction_x ** 2) * p_cu_full_kw)
    p_out_xmax_kw = x_max * s_rated_kva * pf
    eta_max_pct = 100.0 * p_out_xmax_kw / (p_out_xmax_kw + 2.0 * p0_kw)

    # Silent trap: linear x * P_cu instead of x^2 * P_cu
    eta_trap_linear_cu_pct = 100.0 * p_out_kw / (p_out_kw + p0_kw + load_fraction_x * p_cu_full_kw)

    return {
        "dV_3ph_v": dv_3ph_v,
        "dV_3ph_pct": dv_3ph_pct,
        "pass_iec_3pct": dv_3ph_pct <= 3.0,
        "pass_iec_5pct": dv_3ph_pct <= 5.0,
        "trap_dV_factor2_v": dv_trap_factor2_v,
        "trap_dV_no_reactance_v": dv_trap_no_x_v,
        "x_max": x_max,
        "S_xmax_kva": x_max * s_rated_kva,
        "eta_pct": eta_pct,
        "eta_max_pct": eta_max_pct,
        "trap_eta_linear_cu_pct": eta_trap_linear_cu_pct,
    }


# =============================================================================
# 2. HIGH-CYCLE METAL FATIGUE & LEFM PARIS LAW CRACK GROWTH (SI)
# =============================================================================


def fatigue_mean_stress_factors(
    sigma_max_mpa: float,
    sigma_min_mpa: float,
    s_e_mpa: float,
    s_y_mpa: float,
    s_ut_mpa: float,
) -> Dict[str, object]:
    """
    Shigley Ch. 6 mean-stress infinite-life safety factors (Goodman, Soderberg,
    Gerber, ASME-Elliptic) + mandatory Langer first-cycle yield check (sigma_m >= 0).
    """
    if sigma_max_mpa <= sigma_min_mpa or min(s_e_mpa, s_y_mpa, s_ut_mpa) <= 0.0:
        raise ValueError("Invalid cyclic stress or material strength inputs")
    sigma_a = 0.5 * (sigma_max_mpa - sigma_min_mpa)
    sigma_m = 0.5 * (sigma_max_mpa + sigma_min_mpa)
    r_ratio = sigma_min_mpa / sigma_max_mpa if sigma_max_mpa != 0.0 else float("inf")
    if sigma_m < 0.0:
        raise ValueError("Mean-stress criteria here require tensile/zero mean stress (sigma_m >= 0)")

    n_goodman = 1.0 / (sigma_a / s_e_mpa + sigma_m / s_ut_mpa)
    n_soderberg = 1.0 / (sigma_a / s_e_mpa + sigma_m / s_y_mpa)

    if sigma_m == 0.0:
        n_gerber = s_e_mpa / sigma_a
    else:
        a_coef = (sigma_m / s_ut_mpa) ** 2
        b_coef = sigma_a / s_e_mpa
        n_gerber = (-b_coef + math.sqrt(b_coef * b_coef + 4.0 * a_coef)) / (2.0 * a_coef)

    n_asme_elliptic = 1.0 / math.sqrt((sigma_a / s_e_mpa) ** 2 + (sigma_m / s_y_mpa) ** 2)
    n_langer_yield = s_y_mpa / (sigma_a + sigma_m)

    return {
        "sigma_a_mpa": sigma_a,
        "sigma_m_mpa": sigma_m,
        "R": r_ratio,
        "n_goodman": n_goodman,
        "n_soderberg": n_soderberg,
        "n_gerber": n_gerber,
        "n_asme_elliptic": n_asme_elliptic,
        "n_langer_yield": n_langer_yield,
        "first_cycle_yield_fail": n_langer_yield < 1.0,
        "safe_goodman_and_yield": (n_goodman >= 1.0) and (n_langer_yield >= 1.0),
    }


def basquin_palmgren_miner_damage(
    s_ut_mpa: float,
    s_e_mpa: float,
    f_1000: float,
    blocks: Sequence[Tuple[float, float]],
) -> Dict[str, object]:
    """
    Basquin S-N life (N1=1e3 at f*Sut, N2=1e6 at Se) + Palmgren-Miner cumulative damage D.
    blocks: sequence of (stress_amplitude_mpa, applied_cycles_n_i).
    """
    if min(s_ut_mpa, s_e_mpa, f_1000) <= 0.0 or f_1000 * s_ut_mpa <= s_e_mpa:
        raise ValueError("Invalid Basquin parameters (require f*Sut > Se > 0)")
    s_1000 = f_1000 * s_ut_mpa
    a_basquin = (s_1000 ** 2) / s_e_mpa
    b_basquin = -(1.0 / 3.0) * math.log10(s_1000 / s_e_mpa)

    total_damage = 0.0
    block_details: List[Dict[str, float]] = []
    for s_i, n_i in blocks:
        if s_i <= s_e_mpa:
            n_life = float("inf")
            d_i = 0.0
        else:
            n_life = (s_i / a_basquin) ** (1.0 / b_basquin)
            d_i = n_i / n_life
        total_damage += d_i
        block_details.append({"S_i_mpa": s_i, "n_i": n_i, "N_i": n_life, "d_i": d_i})

    blocks_to_failure = (1.0 / total_damage) if total_damage > 0.0 else float("inf")
    return {
        "a_basquin": a_basquin,
        "b_basquin": b_basquin,
        "D_total": total_damage,
        "blocks_to_failure": blocks_to_failure,
        "safe_miner": total_damage < 1.0,
        "blocks": block_details,
    }


def lefm_paris_crack_growth_si(
    y_geom: float,
    k_ic_mpa_sqrt_m: float,
    c_paris: float,
    m_paris: float,
    a0_m: float,
    sigma_max_mpa: float,
    sigma_min_mpa: float = 0.0,
    apply_closure: bool = True,
) -> Dict[str, object]:
    """
    LEFM K_I, critical crack length a_c [m], and closed-form Paris Law life N_f [cycles].
    Strictly enforces SI meters for crack length and MPa for stress.
    """
    if min(y_geom, k_ic_mpa_sqrt_m, c_paris, a0_m, sigma_max_mpa) <= 0.0 or m_paris <= 0.0:
        raise ValueError("Invalid LEFM / Paris parameters")
    if sigma_min_mpa >= sigma_max_mpa:
        raise ValueError("sigma_max_mpa must exceed sigma_min_mpa")

    k_i_init = y_geom * sigma_max_mpa * math.sqrt(math.pi * a0_m)
    a_c_m = ((k_ic_mpa_sqrt_m / (y_geom * sigma_max_mpa)) ** 2) / math.pi
    if k_i_init >= k_ic_mpa_sqrt_m or a_c_m <= a0_m:
        raise ValueError("Immediate brittle fracture: K_I(a0) >= K_IC")

    delta_sigma_eff = (
        sigma_max_mpa - max(0.0, sigma_min_mpa) if apply_closure else (sigma_max_mpa - sigma_min_mpa)
    )
    const_term = y_geom * delta_sigma_eff * math.sqrt(math.pi)

    if abs(m_paris - 2.0) < 1e-12:
        n_f = math.log(a_c_m / a0_m) / (c_paris * (const_term ** 2))
    else:
        exp = 1.0 - 0.5 * m_paris
        n_f = (a_c_m ** exp - a0_m ** exp) / (c_paris * exp * (const_term ** m_paris))

    # Silent trap diagnostics
    k_i_trap_mm = y_geom * sigma_max_mpa * math.sqrt(math.pi * (a0_m * 1000.0))
    n_f_trap_sigma_a = n_f * (2.0 ** m_paris)

    return {
        "delta_sigma_eff_mpa": delta_sigma_eff,
        "K_I_init_mpa_sqrt_m": k_i_init,
        "a_c_m": a_c_m,
        "a_c_mm": a_c_m * 1000.0,
        "N_f_cycles": n_f,
        "trap_K_I_if_a_in_mm": k_i_trap_mm,
        "trap_N_f_if_sigma_a_used": n_f_trap_sigma_a,
    }


# =============================================================================
# 3. IEW — INVERSE-ENTROPY WEIGHTED VOTING (ARXIV:2511.02309)
# =============================================================================

IEW_EPS = 1e-10


def iew_token_entropy_bits(logprobs_at_t: Sequence[float]) -> Optional[float]:
    """Shannon entropy H_t in bits from token log-probabilities."""
    if not logprobs_at_t:
        return None
    h = 0.0
    for lp in logprobs_at_t:
        p = math.exp(lp)
        if p > 0.0:
            h -= p * math.log2(p)
    return h


def iew_chain_entropy(token_logprobs: Optional[Sequence[Sequence[float]]], agg: str = "mean") -> Optional[float]:
    """Aggregate token entropies (Appendix E.1 guard: H_t in [0, 20] bits)."""
    if not token_logprobs:
        return None
    entropies: List[float] = []
    for tok_lps in token_logprobs:
        ht = iew_token_entropy_bits(tok_lps)
        if ht is not None and 0.0 <= ht <= 20.0:
            entropies.append(ht)
    if not entropies:
        return None
    if agg == "mean":
        return sum(entropies) / len(entropies)
    if agg == "median":
        return float(statistics.median(entropies))
    if agg == "max":
        return max(entropies)
    if agg == "min":
        return min(entropies)
    raise ValueError(f"Unknown aggregator: {agg!r}")


def iew_vote(
    chains: Sequence[Dict[str, object]],
    agg: str = "mean",
    eps: float = IEW_EPS,
    min_valid: int = 2,
) -> Dict[str, object]:
    """
    Inverse-Entropy Weighted Voting (arXiv:2511.02309 Algorithm 1 & Appendix E.1).
    Falls back cleanly to majority voting if any valid chain lacks logprobs.
    """
    valid = [c for c in chains if c.get("answer") is not None]
    if len(valid) < min_valid:
        if len(valid) == 1:
            ans = valid[0]["answer"]
            return {
                "winner": ans,
                "mode": "single_valid",
                "weights": [1.0],
                "scores": {ans: 1.0},
                "entropies": [iew_chain_entropy(valid[0].get("token_logprobs"), agg)],
            }
        return {"winner": None, "mode": "insufficient_valid", "weights": [], "scores": {}, "entropies": []}

    entropies = [iew_chain_entropy(c.get("token_logprobs"), agg=agg) for c in valid]
    if any(h is None for h in entropies):
        raw_w = [1.0] * len(valid)
        mode = "majority_fallback"
    else:
        raw_w = [1.0 / max(float(h), eps) for h in entropies]
        mode = "iew"

    total_w = sum(raw_w)
    weights = [w / total_w for w in raw_w]
    scores: Dict[object, float] = {}
    for c, w in zip(valid, weights):
        ans = c["answer"]
        scores[ans] = scores.get(ans, 0.0) + w

    winner = max(scores.items(), key=lambda kv: kv[1])[0]
    return {
        "winner": winner,
        "mode": mode,
        "entropies": entropies,
        "weights": weights,
        "scores": scores,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12 TESTS)
# =============================================================================


def _approx(a: float, b: float, rel: float = 1e-3, abs_tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def run_selftests() -> None:
    passed = 0
    total = 12

    # T1: IEEE 519-2022 & IEEE C57.110 Full-Load Nonlinear Spectrum
    spec_full = {1: 100.0, 5: 18.0, 7: 11.0, 11: 5.5, 13: 4.0, 17: 2.2, 19: 1.6}
    h_full = harmonic_and_transformer_derating_si(spec_full, i_l_demand_a=100.0, i_sc_a=3500.0, i_rated_tx_a=100.0, p_ec_r_pu=0.15)
    assert _approx(float(h_full["I_rms_a"]), 102.4629, rel=1e-4)
    assert _approx(float(h_full["TDD_pct"]), 22.3305, rel=1e-4)
    assert h_full["tdd_pass"] is False and h_full["failed_harmonic_orders"] == [5, 7, 11, 13]
    assert _approx(float(h_full["F_HL"]), 3.1162, rel=1e-4)
    assert _approx(float(h_full["K_factor"]), 3.2716, rel=1e-4)
    assert _approx(float(h_full["I_max_pu"]), 0.8853, rel=1e-4)
    assert _approx(float(h_full["trap_F_HL_linear_h"]), 1.2515, rel=1e-4)
    passed += 1

    # T2: IEEE 519-2022 Light-Load (25%) THD_I vs TDD Distinction & K = F_HL * (I_rms / I_R)^2
    spec_light = {h: 0.25 * val for h, val in spec_full.items()}
    h_light = harmonic_and_transformer_derating_si(spec_light, i_l_demand_a=100.0, i_sc_a=3500.0, i_rated_tx_a=100.0, p_ec_r_pu=0.15)
    assert _approx(float(h_light["THD_I_pct"]), 22.3305, rel=1e-4)
    assert _approx(float(h_light["TDD_pct"]), 5.5826, rel=1e-4)
    assert h_light["tdd_pass"] is True
    assert _approx(float(h_light["K_factor"]), 0.2045, rel=1e-3)
    passed += 1

    # T3: 3-Phase AC Feeder Voltage Drop & Transformer Efficiency / x_max
    v1 = feeder_voltage_drop_and_tx_eff_si(
        v_ll_v=400.0, current_a=100.0, length_km=0.120, r_ohm_km=0.387, x_ohm_km=0.080,
        pf=0.85, s_rated_kva=500.0, p0_kw=1.2, p_cu_full_kw=5.0, load_fraction_x=0.50,
    )
    assert _approx(float(v1["dV_3ph_v"]), 7.7130, rel=1e-4)
    assert _approx(float(v1["dV_3ph_pct"]), 1.9283, rel=1e-4)
    assert _approx(float(v1["trap_dV_factor2_v"]), 8.9062, rel=1e-4)
    assert _approx(float(v1["trap_dV_no_reactance_v"]), 6.8371, rel=1e-4)
    assert _approx(float(v1["x_max"]), 0.489898, rel=1e-4)
    assert _approx(float(v1["eta_max_pct"]), 98.8604, rel=1e-4)
    assert _approx(float(v1["eta_pct"]), 98.8602, rel=1e-4)
    assert _approx(float(v1["trap_eta_linear_cu_pct"]), 98.2886, rel=1e-4)
    passed += 1

    # T4: High-Cycle Fatigue Mean-Stress Criteria (Goodman, Soderberg, Gerber, ASME-Elliptic, Langer)
    fg = fatigue_mean_stress_factors(310.0, 90.0, s_e_mpa=260.0, s_y_mpa=530.0, s_ut_mpa=700.0)
    assert _approx(float(fg["n_goodman"]), 1.410853, rel=1e-5)
    assert _approx(float(fg["n_soderberg"]), 1.249320, rel=1e-5)
    assert _approx(float(fg["n_gerber"]), 1.763545, rel=1e-5)
    assert _approx(float(fg["n_asme_elliptic"]), 1.763930, rel=1e-5)
    assert _approx(float(fg["n_langer_yield"]), 1.709677, rel=1e-5)
    assert fg["safe_goodman_and_yield"] is True
    passed += 1

    # T5: High-Mean-Stress First-Cycle Yield Trap (Gerber/Goodman > 1 but Langer < 1)
    fg_trap = fatigue_mean_stress_factors(560.0, 400.0, s_e_mpa=260.0, s_y_mpa=530.0, s_ut_mpa=700.0)
    assert float(fg_trap["n_gerber"]) > 1.15 and float(fg_trap["n_goodman"]) > 1.0
    assert _approx(float(fg_trap["n_langer_yield"]), 530.0 / 560.0, rel=1e-5)
    assert fg_trap["first_cycle_yield_fail"] is True and fg_trap["safe_goodman_and_yield"] is False
    passed += 1

    # T6: Basquin + Palmgren-Miner 3-Block Cumulative Damage
    pm = basquin_palmgren_miner_damage(
        s_ut_mpa=700.0, s_e_mpa=260.0, f_1000=0.85,
        blocks=[(420.0, 5000.0), (350.0, 25000.0), (290.0, 120000.0)],
    )
    assert _approx(float(pm["D_total"]), 0.870470, rel=1e-4)
    assert _approx(float(pm["blocks_to_failure"]), 1.1488, rel=1e-3)
    assert pm["safe_miner"] is True
    passed += 1

    # T7: LEFM K_I & Paris Law Crack Growth (m=3.0, compressive closure vs no closure)
    lefm_cl = lefm_paris_crack_growth_si(1.12, 60.0, 6.9e-12, 3.0, 0.002, 180.0, -40.0, apply_closure=True)
    lefm_raw = lefm_paris_crack_growth_si(1.12, 60.0, 6.9e-12, 3.0, 0.002, 180.0, -40.0, apply_closure=False)
    assert _approx(float(lefm_cl["K_I_init_mpa_sqrt_m"]), 15.980136, rel=1e-4)
    assert _approx(float(lefm_cl["a_c_mm"]), 28.1950, rel=1e-4)
    assert _approx(float(lefm_cl["N_f_cycles"]), 104223.81, rel=1e-4)
    assert _approx(float(lefm_raw["N_f_cycles"]), 57084.27, rel=1e-4)
    assert _approx(float(lefm_cl["trap_K_I_if_a_in_mm"]) / float(lefm_cl["K_I_init_mpa_sqrt_m"]), math.sqrt(1000.0), rel=1e-9)
    assert _approx(float(lefm_cl["trap_N_f_if_sigma_a_used"]) / float(lefm_cl["N_f_cycles"]), 8.0, rel=1e-9)
    passed += 1

    # T8: LEFM Paris Law Special Branch m == 2.0 (logarithmic integral)
    lefm_m2 = lefm_paris_crack_growth_si(1.12, 60.0, 6.9e-12, 2.0, 0.002, 180.0, 0.0, apply_closure=True)
    expected_m2 = math.log(float(lefm_m2["a_c_m"]) / 0.002) / (6.9e-12 * ((1.12 * 180.0 * math.sqrt(math.pi)) ** 2))
    assert _approx(float(lefm_m2["N_f_cycles"]), expected_m2, rel=1e-9)
    passed += 1

    # T9: IEW Test 1 — Confident Chain Overturns 2-vs-1 Uncertain Majority
    lp_conf = [[math.log(p) for p in [0.95, 0.02, 0.01, 0.01, 0.01]]] * 3
    lp_unc = [[math.log(0.20)] * 5] * 3
    v_iew1 = iew_vote([{"answer": "A", "token_logprobs": lp_conf}, {"answer": "B", "token_logprobs": lp_unc}, {"answer": "B", "token_logprobs": lp_unc}])
    assert v_iew1["mode"] == "iew" and v_iew1["winner"] == "A"
    assert _approx(float(v_iew1["scores"]["A"]), 0.752184, rel=1e-4)
    passed += 1

    # T10: IEW Test 2 — Zero-Entropy Epsilon Stability Guard (eps = 1e-10)
    v_iew2 = iew_vote([{"answer": 42, "token_logprobs": [[0.0]]}, {"answer": 99, "token_logprobs": [[math.log(0.5), math.log(0.5)]]}])
    assert v_iew2["mode"] == "iew" and v_iew2["winner"] == 42
    assert _approx(float(v_iew2["scores"][42]), 1.0, rel=1e-6)
    passed += 1

    # T11: IEW Test 3 — Missing Logprobs Majority Fallback + Invalid Answer Exclusion
    v_iew3 = iew_vote([
        {"answer": "C", "token_logprobs": None},
        {"answer": "D", "token_logprobs": [[math.log(0.5), math.log(0.5)]]},
        {"answer": "D", "token_logprobs": [[math.log(0.9), math.log(0.1)]]},
        {"answer": None, "token_logprobs": [[0.0]]},
    ])
    assert v_iew3["mode"] == "majority_fallback" and v_iew3["winner"] == "D"
    assert _approx(float(v_iew3["scores"]["D"]), 2.0 / 3.0, rel=1e-6)
    passed += 1

    # T12: IEEE 519-2022 Even-Harmonic h <= 6 50% Rule Check
    h_even = harmonic_and_transformer_derating_si({1: 100.0, 2: 3.6}, i_l_demand_a=100.0, i_sc_a=3500.0, i_rated_tx_a=100.0)
    # Band 20<50 odd limit for h<11 is 7.0%, so even h=2 limit is 3.5% -> 3.6% must FAIL
    assert h_even["failed_harmonic_orders"] == [2]
    passed += 1

    print(
        f"wave185_power_fatigue_iew_v10_172 SELFTEST: {passed}/{total} PASS "
        f"(F_HL={h_full['F_HL']:.4f}/Imax={h_full['I_max_pu']:.4f}, dV3={v1['dV_3ph_pct']:.3f}%, "
        f"n_G={fg['n_goodman']:.3f}/MinerD={pm['D_total']:.4f}, Paris_Nf={lefm_cl['N_f_cycles']:.1f}, "
        f"IEW={v_iew1['winner']}/{v_iew1['scores']['A']:.4f})"
    )


if __name__ == "__main__":
    run_selftests()
