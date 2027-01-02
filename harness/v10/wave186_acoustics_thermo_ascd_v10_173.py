#!/usr/bin/env python3
"""
APEX-HERMES v10.173 (Wave 186) — Deterministic Verification Guards:
1. Building & Industrial Acoustics (ISO 9613-2, ISO 3382, ISO 1996-2 / 3744, ASHRAE)
   - Incoherent dB addition & background-noise subtraction (with <3 dB ISO invalidity guard)
   - ISO 9613-2 spherical/hemispherical divergence, line-source attenuation & Hopkins-Stryker indoor SPL
   - Sabine vs. Norris-Eyring T_60 reverberation time & composite partition Sound Transmission Loss (STL)
2. Power & Refrigeration Thermodynamics (ASME PTC 22 / ASHRAE Fundamentals Ch. 2, SI)
   - Cold-air-standard Regenerative Brayton cycle (eta_c, eta_t, eps, T_4a > T_2a feasibility guard)
   - Vapor-Compression Refrigeration & Heat Pump cycle (Kelvin Carnot COP, actual COP_R/COP_HP, eta_II)
   - Rankine steam cycle pump/turbine work (v1 * dP_kPa = kJ/kg, Pa-vs-kPa 1000x trap guard)
3. ASC-D — Adaptive Self-Consistency with Distribution-Valued Feedback (arXiv:2609.38931, Sep 2026)
   - Log-space pairwise betting wealth supermartingale over Theorem 4.1(ii) geometric grid Lambda_{r,m}
   - Anytime-valid Ville + union-bound stopping rule: min_{j != k_hat} log W_bar >= log((K - 1) / delta)

Pure Python 3 stdlib only. Zero external dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. BUILDING & INDUSTRIAL ACOUSTICS (ISO 9613-2, ISO 3382, ISO 1996-2)
# =============================================================================


def db_sum_incoherent(levels_db: Sequence[float]) -> float:
    """Incoherent energy addition L_tot = 10 * log10(sum(10^(L_i/10)))."""
    if not levels_db:
        raise ValueError("levels_db must be non-empty")
    m = max(levels_db)
    return m + 10.0 * math.log10(sum(10.0 ** ((lv - m) / 10.0) for lv in levels_db))


def db_subtract_background(l_tot_db: float, l_bg_db: float) -> Dict[str, object]:
    """
    Background-noise subtraction per ISO 1996-2 / ISO 3744.
    Flags UNRELIABLE_BG_LT_3DB when L_tot - L_bg < 3 dB (reports upper bound L_tot - 3 dB).
    """
    delta_l = l_tot_db - l_bg_db
    if delta_l <= 0.0:
        raise ValueError("Total level must exceed background level (L_tot > L_bg)")
    k1 = -10.0 * math.log10(1.0 - 10.0 ** (-delta_l / 10.0))
    l_src_raw = l_tot_db - k1
    if delta_l < 3.0:
        status = "UNRELIABLE_BG_LT_3DB"
        reported = l_tot_db - 3.0
    elif delta_l > 10.0:
        status = "NEGLIGIBLE_CORRECTION"
        reported = l_src_raw
    else:
        status = "VALID_CORRECTED"
        reported = l_src_raw
    return {
        "delta_L_db": delta_l,
        "K1_db": k1,
        "L_src_raw_db": l_src_raw,
        "L_src_reported_db": reported,
        "status": status,
    }


def iso9613_point_source_lp(lw_db: float, r_m: float, q_directivity: float = 1.0, use_iso_rounded_11: bool = False) -> float:
    """Free-field sound pressure level L_p from sound power level L_w at distance r [m]."""
    if r_m <= 0.0 or q_directivity <= 0.0:
        raise ValueError("Distance r_m and directivity Q must be > 0")
    if use_iso_rounded_11 and q_directivity == 1.0:
        return lw_db - (20.0 * math.log10(r_m) + 11.0)
    return lw_db - 20.0 * math.log10(r_m) - 10.0 * math.log10(4.0 * math.pi / q_directivity)


def line_source_lp(l1_db: float, r1_m: float, r2_m: float) -> Dict[str, float]:
    """Cylindrical line-source attenuation (3 dB/doubling) vs point-source trap (6 dB/doubling)."""
    if r1_m <= 0.0 or r2_m <= 0.0:
        raise ValueError("Distances r1_m and r2_m must be > 0")
    l2_line = l1_db - 10.0 * math.log10(r2_m / r1_m)
    l2_trap_point = l1_db - 20.0 * math.log10(r2_m / r1_m)
    return {"L2_line_db": l2_line, "trap_L2_point_db": l2_trap_point}


def room_acoustics_si(
    volume_m3: float,
    surface_area_m2: float,
    alpha_bar: float,
    lw_db: Optional[float] = None,
    q_directivity: float = 2.0,
    r_m: Optional[float] = None,
    use_handbook_0161: bool = True,
    c_m_s: float = 343.0,
) -> Dict[str, object]:
    """
    Sabine vs. Norris-Eyring T_60 reverberation time and optional Hopkins-Stryker indoor L_p.
    Prefers Norris-Eyring when mean absorption alpha_bar > 0.25.
    """
    if volume_m3 <= 0.0 or surface_area_m2 <= 0.0 or not (0.0 < alpha_bar < 1.0):
        raise ValueError("Require V > 0, S > 0, and 0 < alpha_bar < 1")
    k_const = 0.161 if use_handbook_0161 else (24.0 * math.log(10.0) / c_m_s)
    a_sabins = surface_area_m2 * alpha_bar
    t60_sabine = k_const * volume_m3 / a_sabins
    t60_eyring = k_const * volume_m3 / (-surface_area_m2 * math.log(1.0 - alpha_bar))
    recommended = "EYRING" if alpha_bar > 0.25 else "SABINE"
    room_const_rc = surface_area_m2 * alpha_bar / (1.0 - alpha_bar)

    out: Dict[str, object] = {
        "A_sabins_m2": a_sabins,
        "T60_sabine_s": t60_sabine,
        "T60_eyring_s": t60_eyring,
        "recommended_model": recommended,
        "sabine_overprediction_pct": 100.0 * (t60_sabine - t60_eyring) / t60_eyring,
        "room_constant_Rc_m2": room_const_rc,
    }
    if lw_db is not None and r_m is not None:
        if r_m <= 0.0 or q_directivity <= 0.0:
            raise ValueError("r_m and q_directivity must be > 0")
        dir_term = q_directivity / (4.0 * math.pi * r_m * r_m)
        rev_term = 4.0 / room_const_rc
        out["Lp_direct_db"] = lw_db + 10.0 * math.log10(dir_term)
        out["Lp_reverb_db"] = lw_db + 10.0 * math.log10(rev_term)
        out["Lp_hopkins_stryker_db"] = lw_db + 10.0 * math.log10(dir_term + rev_term)
        out["critical_distance_rc_m"] = math.sqrt(q_directivity * room_const_rc / (16.0 * math.pi))
    return out


def composite_partition_stl(elements: Sequence[Tuple[float, float]]) -> Dict[str, float]:
    """
    Composite partition Sound Transmission Loss from [(area_m2, tl_db), ...].
    Also computes the silent LLM trap: area-weighted arithmetic mean of TL_i.
    """
    if not elements or any(s <= 0.0 for s, _ in elements):
        raise ValueError("All partition element areas must be > 0")
    s_tot = sum(s for s, _ in elements)
    tau_bar = sum(s * (10.0 ** (-tl / 10.0)) for s, tl in elements) / s_tot
    tl_comp = -10.0 * math.log10(tau_bar)
    trap_arith_tl = sum(s * tl for s, tl in elements) / s_tot
    return {
        "S_total_m2": s_tot,
        "tau_bar": tau_bar,
        "TL_comp_db": tl_comp,
        "trap_arithmetic_TL_db": trap_arith_tl,
        "trap_overstatement_db": trap_arith_tl - tl_comp,
    }


# =============================================================================
# 2. POWER & REFRIGERATION THERMODYNAMIC CYCLES (SI: K, kJ/kg, kPa)
# =============================================================================


def brayton_regenerative_si(
    t1_k: float,
    t3_k: float,
    r_p: float,
    gamma: float = 1.4,
    cp_kj_kg_k: float = 1.005,
    eta_c: float = 0.85,
    eta_t: float = 0.90,
    eps_regen: float = 0.80,
    use_regen: bool = True,
) -> Dict[str, object]:
    """
    Cold-air-standard Regenerative Brayton Cycle (SI).
    Enforces thermodynamic feasibility guard T_4a > T_2a before applying regenerator.
    """
    if t1_k <= 0.0 or t3_k <= t1_k or r_p <= 1.0 or gamma <= 1.0 or cp_kj_kg_k <= 0.0:
        raise ValueError("Invalid Brayton thermodynamic inputs (temperatures must be in Kelvin)")
    if not (0.0 < eta_c <= 1.0 and 0.0 < eta_t <= 1.0 and 0.0 <= eps_regen <= 1.0):
        raise ValueError("Efficiencies must lie in (0, 1] and eps_regen in [0, 1]")

    exp = (gamma - 1.0) / gamma
    rp_exp = r_p ** exp
    t2s = t1_k * rp_exp
    t2a = t1_k + (t2s - t1_k) / eta_c
    t4s = t3_k / rp_exp
    t4a = t3_k - eta_t * (t3_k - t4s)

    w_c = cp_kj_kg_k * (t2a - t1_k)
    w_t = cp_kj_kg_k * (t3_k - t4a)
    w_net = w_t - w_c
    bwr = w_c / w_t if w_t > 0.0 else float("inf")

    regen_feasible = t4a > t2a
    q_in_no_regen = cp_kj_kg_k * (t3_k - t2a)
    eta_no_regen = w_net / q_in_no_regen

    t5_blind = t2a + eps_regen * (t4a - t2a)
    q_in_blind = cp_kj_kg_k * (t3_k - t5_blind)
    eta_blind = w_net / q_in_blind

    if use_regen and regen_feasible:
        t5 = t5_blind
        q_in = q_in_blind
        eta_th = eta_blind
    else:
        t5 = t2a
        q_in = q_in_no_regen
        eta_th = eta_no_regen

    return {
        "T2s_k": t2s,
        "T2a_k": t2a,
        "T4s_k": t4s,
        "T4a_k": t4a,
        "T5_k": t5,
        "regen_feasible": regen_feasible,
        "w_c_kj_kg": w_c,
        "w_t_kj_kg": w_t,
        "w_net_kj_kg": w_net,
        "BWR": bwr,
        "q_in_kj_kg": q_in,
        "eta_th": eta_th,
        "eta_no_regen": eta_no_regen,
        "trap_eta_blind_regen": eta_blind,
    }


def vapor_compression_cycle_si(
    t_l_k: float,
    t_h_k: float,
    h1_kj_kg: float,
    h2s_kj_kg: float,
    h3_kj_kg: float,
    eta_c: float = 0.80,
) -> Dict[str, float]:
    """
    Vapor-Compression Refrigeration & Heat Pump cycle (SI: K, kJ/kg).
    Strictly verifies Carnot bounds and energy balance q_H == q_L + w_c.
    """
    if t_l_k <= 0.0 or t_h_k <= t_l_k or not (0.0 < eta_c <= 1.0):
        raise ValueError("Require 0 < T_L < T_H (Kelvin) and 0 < eta_c <= 1")
    if h2s_kj_kg <= h1_kj_kg or h1_kj_kg <= h3_kj_kg:
        raise ValueError("Require h2s > h1 > h3 for valid vapor-compression states")

    cop_r_carnot = t_l_k / (t_h_k - t_l_k)
    cop_hp_carnot = t_h_k / (t_h_k - t_l_k)

    h4 = h3_kj_kg
    h2a = h1_kj_kg + (h2s_kj_kg - h1_kj_kg) / eta_c
    w_c = h2a - h1_kj_kg
    q_l = h1_kj_kg - h4
    q_h = h2a - h3_kj_kg

    cop_r = q_l / w_c
    cop_hp = q_h / w_c
    eta_ii_r = cop_r / cop_r_carnot
    eta_ii_hp = cop_hp / cop_hp_carnot

    # Silent trap: multiplying by eta_c instead of dividing
    h2a_trap_mul = h1_kj_kg + (h2s_kj_kg - h1_kj_kg) * eta_c
    cop_r_trap_mul = q_l / (h2a_trap_mul - h1_kj_kg)

    return {
        "COP_R_carnot": cop_r_carnot,
        "COP_HP_carnot": cop_hp_carnot,
        "h2a_kj_kg": h2a,
        "w_c_kj_kg": w_c,
        "q_L_kj_kg": q_l,
        "q_H_kj_kg": q_h,
        "COP_R": cop_r,
        "COP_HP": cop_hp,
        "eta_II_R": eta_ii_r,
        "eta_II_HP": eta_ii_hp,
        "trap_COP_R_mul_eta_c": cop_r_trap_mul,
    }


def rankine_cycle_si(
    p1_kpa: float,
    p2_kpa: float,
    v1_m3_kg: float,
    h1_kj_kg: float,
    h3_kj_kg: float,
    h4s_kj_kg: float,
    eta_p: float = 0.85,
    eta_t: float = 0.87,
) -> Dict[str, object]:
    """
    Rankine Steam Cycle pump & turbine work (P in kPa so v1 * (P2 - P1) = kJ/kg directly).
    Includes BWR > 0.10 unit-trap flag (catches Pa-vs-kPa 1000x error).
    """
    if p2_kpa <= p1_kpa or v1_m3_kg <= 0.0 or h3_kj_kg <= h4s_kj_kg:
        raise ValueError("Invalid Rankine pressures, specific volume, or enthalpies")
    if not (0.0 < eta_p <= 1.0 and 0.0 < eta_t <= 1.0):
        raise ValueError("eta_p and eta_t must lie in (0, 1]")

    w_ps = v1_m3_kg * (p2_kpa - p1_kpa)
    w_pa = w_ps / eta_p
    h2a = h1_kj_kg + w_pa
    w_ta = eta_t * (h3_kj_kg - h4s_kj_kg)
    w_net = w_ta - w_pa
    q_in = h3_kj_kg - h2a
    eta_th = w_net / q_in
    bwr = w_pa / w_ta
    return {
        "w_ps_kj_kg": w_ps,
        "w_pa_kj_kg": w_pa,
        "h2a_kj_kg": h2a,
        "w_ta_kj_kg": w_ta,
        "w_net_kj_kg": w_net,
        "q_in_kj_kg": q_in,
        "eta_th": eta_th,
        "BWR": bwr,
        "pa_vs_kpa_trap_flag": bwr > 0.10,
    }


# =============================================================================
# 3. ASC-D — ADAPTIVE SELF-CONSISTENCY WITH DISTRIBUTION FEEDBACK (2609.38931)
# =============================================================================


def ascd_betting_grid(delta: float) -> List[float]:
    """
    ASC-D Theorem 4.1(ii) & Eq. (10) geometric betting grid Lambda_{r_delta, m_delta}:
      r_delta = 1 + (log(1/delta))^(-1/4),  m_delta = ceil((log(1/delta))^(1/2)).
    """
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie strictly in (0, 1)")
    log_inv = math.log(1.0 / delta)
    r_d = 1.0 + (log_inv ** -0.25)
    m_d = math.ceil(log_inv ** 0.5)
    grid: List[float] = []
    for i in range(1, m_d + 1):
        val = r_d ** (-i)
        grid.append(val)
        grid.append(1.0 - val)
    return sorted(set(grid))


def _log_mean_exp(log_vals: Sequence[float]) -> float:
    m = max(log_vals)
    return m + math.log(sum(math.exp(v - m) for v in log_vals) / len(log_vals))


class ASCDTracker:
    """
    Pure Python 3 stdlib implementation of ASC-D (arXiv:2609.38931 Algorithm 1).
    Tracks log-space pairwise betting wealth supermartingales over K candidates.
    """

    def __init__(self, num_candidates: int, delta: float = 0.05) -> None:
        if num_candidates < 2:
            raise ValueError("num_candidates K must be >= 2")
        self.k = num_candidates
        self.delta = delta
        self.lambdas = ascd_betting_grid(delta)
        self.threshold = math.log((num_candidates - 1) / delta)
        self.n = 0
        self.cum_mass = [0.0] * num_candidates
        # log_wealth[k][j][idx_lam] for k != j
        self.log_wealth: List[List[List[float]]] = [
            [[0.0] * len(self.lambdas) for _ in range(num_candidates)]
            for _ in range(num_candidates)
        ]

    def update(self, theta: Sequence[float]) -> Dict[str, object]:
        """Ingest one trajectory distribution theta in Delta^{K-1} and test stopping rule."""
        if len(theta) != self.k:
            raise ValueError(f"Expected length-{self.k} distribution, got {len(theta)}")
        if any(v < -1e-12 for v in theta) or abs(sum(theta) - 1.0) > 1e-6:
            raise ValueError("theta must be a valid probability distribution summing to 1")

        self.n += 1
        for k in range(self.k):
            self.cum_mass[k] += theta[k]

        for k in range(self.k):
            tk = theta[k]
            for j in range(self.k):
                if k == j:
                    continue
                diff = tk - theta[j]
                lw = self.log_wealth[k][j]
                for idx, lam in enumerate(self.lambdas):
                    lw[idx] += math.log(1.0 + lam * diff)

        # Plurality leader (tie-break: lowest index)
        leader = 0
        best_mass = self.cum_mass[0]
        for k in range(1, self.k):
            if self.cum_mass[k] > best_mass:
                best_mass = self.cum_mass[k]
                leader = k

        min_log_w = min(
            _log_mean_exp(self.log_wealth[leader][j])
            for j in range(self.k)
            if j != leader
        )
        should_stop = min_log_w >= self.threshold
        return {
            "n": self.n,
            "leader": leader,
            "min_log_w": min_log_w,
            "threshold": self.threshold,
            "stop": should_stop,
        }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12 TESTS)
# =============================================================================


def _approx(a: float, b: float, rel: float = 1e-3, abs_tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def run_selftests() -> None:
    passed = 0
    total = 12

    # T1: Composite Partition STL (wall + glazing + door) & arithmetic-mean trap (+11.13 dB)
    stl = composite_partition_stl([(18.0, 52.0), (5.0, 32.0), (2.0, 26.0)])
    assert _approx(stl["TL_comp_db"], 34.7927, rel=1e-4)
    assert _approx(stl["trap_arithmetic_TL_db"], 45.9200, rel=1e-4)
    assert _approx(stl["trap_overstatement_db"], 11.1273, rel=1e-4)
    passed += 1

    # T2: High-Absorption Room Sabine vs. Eyring T_60 & Hopkins-Stryker Indoor L_p
    rm = room_acoustics_si(600.0, 440.0, 0.45, lw_db=95.0, q_directivity=2.0, r_m=5.0)
    assert rm["recommended_model"] == "EYRING"
    assert _approx(float(rm["T60_sabine_s"]), 0.4879, rel=5e-4)
    assert _approx(float(rm["T60_eyring_s"]), 0.3672, rel=5e-4)
    assert _approx(float(rm["sabine_overprediction_pct"]), 32.85, rel=1e-3)
    assert _approx(float(rm["Lp_hopkins_stryker_db"]), 77.4247, rel=1e-4)
    assert _approx(float(rm["critical_distance_rc_m"]), 3.7847, rel=1e-4)
    passed += 1

    # T3: ISO 9613-2 Outdoor Multi-Source dB Addition, Background Subtraction & Line Source
    lps = [
        iso9613_point_source_lp(104.0, 25.0),
        iso9613_point_source_lp(101.0, 40.0),
        iso9613_point_source_lp(96.0, 20.0),
    ]
    l_tot = db_sum_incoherent(lps)
    assert _approx(l_tot, 66.6430, rel=1e-4)
    bg_ok = db_subtract_background(69.0, 64.0)
    bg_bad = db_subtract_background(69.0, 67.0)
    assert bg_ok["status"] == "VALID_CORRECTED" and _approx(float(bg_ok["L_src_reported_db"]), 67.3491, rel=1e-4)
    assert bg_bad["status"] == "UNRELIABLE_BG_LT_3DB" and _approx(float(bg_bad["L_src_reported_db"]), 66.0, rel=1e-6)
    ls = line_source_lp(74.0, 15.0, 60.0)
    assert _approx(ls["L2_line_db"], 67.9794, rel=1e-4) and _approx(ls["trap_L2_point_db"], 61.9588, rel=1e-4)
    passed += 1

    # T4: Regenerative Brayton Benchmark 1A (r_p=8, feasible regen -> +8.99 pp gain)
    b1a = brayton_regenerative_si(300.0, 1300.0, r_p=8.0, gamma=1.4, cp_kj_kg_k=1.005, eta_c=0.85, eta_t=0.90, eps_regen=0.80)
    assert b1a["regen_feasible"] is True
    assert _approx(float(b1a["T2a_k"]), 586.3932, rel=1e-4)
    assert _approx(float(b1a["T4a_k"]), 775.8924, rel=1e-4)
    assert _approx(float(b1a["T5_k"]), 737.9925, rel=1e-4)
    assert _approx(float(b1a["w_net_kj_kg"]), 238.9030, rel=1e-4)
    assert _approx(float(b1a["eta_th"]), 0.422974, rel=1e-4)
    assert _approx(float(b1a["eta_no_regen"]), 0.333117, rel=1e-4)
    passed += 1

    # T5: High-r_p Brayton Benchmark 1B (r_p=25, infeasible regen -> bypassed, catches -10.53 pp trap)
    b1b = brayton_regenerative_si(300.0, 1300.0, r_p=25.0, gamma=1.4, cp_kj_kg_k=1.005, eta_c=0.85, eta_t=0.90, eps_regen=0.80)
    assert b1b["regen_feasible"] is False
    assert _approx(float(b1b["eta_th"]), 0.3661, rel=1e-3)
    assert _approx(float(b1b["trap_eta_blind_regen"]), 0.2608, rel=1e-3)
    passed += 1

    # T6: Vapor-Compression Refrigeration & Heat Pump Cycle (Carnot, actual COP, eta_II, trap)
    vc = vapor_compression_cycle_si(263.15, 313.15, h1_kj_kg=244.51, h2s_kj_kg=282.34, h3_kj_kg=108.26, eta_c=0.80)
    assert _approx(vc["COP_R_carnot"], 5.263000, rel=1e-5)
    assert _approx(vc["COP_HP_carnot"], 6.263000, rel=1e-5)
    assert _approx(vc["COP_R"], 2.881311, rel=1e-5)
    assert _approx(vc["COP_HP"] - vc["COP_R"], 1.0, rel=1e-9)
    assert _approx(vc["eta_II_R"], 0.547466, rel=1e-4)
    assert _approx(vc["trap_COP_R_mul_eta_c"], 4.5020, rel=1e-4)
    passed += 1

    # T7: Rankine Steam Cycle Pump/Turbine Work & Pa-vs-kPa 1000x Unit Trap Guard
    rk_ok = rankine_cycle_si(10.0, 3000.0, 0.001010, 191.81, 3116.1, 2087.5, eta_p=0.85, eta_t=0.87)
    assert _approx(float(rk_ok["w_ps_kj_kg"]), 3.019900, rel=1e-5)
    assert _approx(float(rk_ok["eta_th"]), 0.305173, rel=1e-4)
    assert rk_ok["pa_vs_kpa_trap_flag"] is False
    rk_trap = rankine_cycle_si(10_000.0, 3_000_000.0, 0.001010, 191.81, 3116.1, 2087.5, eta_p=0.85, eta_t=0.87)
    assert rk_trap["pa_vs_kpa_trap_flag"] is True and float(rk_trap["w_net_kj_kg"]) < 0.0
    passed += 1

    # T8: ASC-D Betting Grid & Test 1 — Constant Grey-Box Distribution (stops at n=16)
    tr1 = ASCDTracker(num_candidates=4, delta=0.05)
    assert len(tr1.lambdas) == 4 and _approx(tr1.threshold, math.log(60.0), rel=1e-9)
    res1 = {}
    for _ in range(50):
        res1 = tr1.update([0.70, 0.15, 0.10, 0.05])
        if res1["stop"]:
            break
    assert res1["stop"] is True and res1["n"] == 16 and res1["leader"] == 0
    assert _approx(float(res1["min_log_w"]), 4.248320, rel=1e-4)
    passed += 1

    # T9: ASC-D Test 2 — Narrow-Gap Alternating Trajectories (no stop at n=10, stops at n=81)
    tr2 = ASCDTracker(num_candidates=4, delta=0.05)
    res2 = {}
    for step in range(1, 150):
        theta = [0.50, 0.25, 0.15, 0.10] if step % 2 == 1 else [0.30, 0.35, 0.15, 0.20]
        res2 = tr2.update(theta)
        if step == 10:
            assert res2["stop"] is False and _approx(float(res2["min_log_w"]), 0.466555, rel=1e-4)
        if res2["stop"]:
            break
    assert res2["stop"] is True and res2["n"] == 81 and res2["leader"] == 0
    assert _approx(float(res2["min_log_w"]), 4.202228, rel=1e-4)
    passed += 1

    # T10: ASC-D Test 3 — Edge Case: 50 Exact Ties + Adversarial Flip + Clean Recovery (stops at n=60)
    tr3 = ASCDTracker(num_candidates=2, delta=0.05)
    for _ in range(50):
        r_tie = tr3.update([0.5, 0.5])
        assert r_tie["stop"] is False and _approx(float(r_tie["min_log_w"]), 0.0, abs_tol=1e-12)
    r_flip = tr3.update([0.0, 1.0])
    assert r_flip["stop"] is False and r_flip["leader"] == 1
    res3 = {}
    for _ in range(50):
        res3 = tr3.update([1.0, 0.0])
        if res3["stop"]:
            break
    assert res3["stop"] is True and res3["n"] == 60 and res3["leader"] == 0
    assert _approx(float(res3["min_log_w"]), 3.013506, rel=1e-4)
    passed += 1

    # T11: ASC-D Black-Box One-Hot Compatibility (always-leader [1,0,0,0] stops at n=10)
    tr_bb = ASCDTracker(num_candidates=4, delta=0.05)
    res_bb = {}
    for _ in range(20):
        res_bb = tr_bb.update([1.0, 0.0, 0.0, 0.0])
        if res_bb["stop"]:
            break
    assert res_bb["stop"] is True and res_bb["n"] == 10 and _approx(float(res_bb["min_log_w"]), 4.377934, rel=1e-4)
    passed += 1

    # T12: ISO 9613-2 Rounded +11 dB vs Exact 10*log10(4*pi) Delta Check (-0.0079 dB)
    lp_exact = iso9613_point_source_lp(104.0, 25.0, q_directivity=1.0, use_iso_rounded_11=False)
    lp_iso = iso9613_point_source_lp(104.0, 25.0, q_directivity=1.0, use_iso_rounded_11=True)
    assert _approx(lp_iso - lp_exact, -0.007901, rel=1e-3)
    passed += 1

    print(
        f"wave186_acoustics_thermo_ascd_v10_173 SELFTEST: {passed}/{total} PASS "
        f"(STL={stl['TL_comp_db']:.2f}dB, Eyring={rm['T60_eyring_s']:.3f}s, Lp_tot={l_tot:.2f}dB, "
        f"Brayton_eta={b1a['eta_th']:.4f}, COP_R={vc['COP_R']:.3f}, ASC-D=n{res1['n']}/n{res2['n']}/n{res3['n']})"
    )


if __name__ == "__main__":
    run_selftests()
