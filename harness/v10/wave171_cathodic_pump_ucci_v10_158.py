"""APEX-HERMES v10.158 (Wave 171) — Cathodic Protection, Centrifugal Pump NPSH & UCCI Routing Guards.

Pure Python 3 stdlib module implementing:
1. Cathodic Protection Sacrificial Anode Sizing & Dwight Resistance Guard (NACE SP0169 / DNV-RP-B401).
2. Centrifugal Pump NPSH Cavitation Margin, Power & Affinity Laws Guard (ANSI/HI 9.6.1 / ISO 9906).
3. UCCI Calibrated Uncertainty Cascade Router with PAVA Isotonic Calibration (arXiv:2605.18796).
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

G_STD = 9.80665

# ---------------------------------------------------------------------------
# 1. Cathodic Protection & Buried Pipeline / Submerged Steel Anode Sizing
# ---------------------------------------------------------------------------

def verify_cathodic_protection_anodes(
    surface_area_m2: float,
    coating_breakdown_factor: float,
    j_prot_a_m2: float,
    design_life_yr: float,
    utilization_factor: float,
    capacity_ah_kg: float,
    anode_mass_kg: float,
    resistivity_ohm_m: float,
    anode_length_m: float,
    anode_radius_m: float,
    e_prot_v: float,
    e_anode_v: float,
    j_init_a_m2: Optional[float] = None,
    j_final_a_m2: Optional[float] = None,
    claimed_mass_kg: Optional[float] = None,
    claimed_r_v_ohm: Optional[float] = None,
    claimed_anode_count: Optional[int] = None,
    tol_rel: float = 0.02,
) -> Dict[str, Any]:
    """Verify cathodic protection sacrificial anode mass, Dwight resistance, and governing count (SI)."""
    if (
        surface_area_m2 <= 0
        or not (0.0 < coating_breakdown_factor <= 1.0)
        or j_prot_a_m2 <= 0
        or design_life_yr <= 0
        or not (0.0 < utilization_factor <= 1.0)
        or capacity_ah_kg <= 0
        or anode_mass_kg <= 0
        or resistivity_ohm_m <= 0
        or anode_length_m <= 0
        or anode_radius_m <= 0
    ):
        raise ValueError("All cathodic protection physical parameters must be strictly positive (u, f_c in (0, 1]).")

    i_mean_a = surface_area_m2 * coating_breakdown_factor * j_prot_a_m2
    i_init_a = i_mean_a if j_init_a_m2 is None else surface_area_m2 * coating_breakdown_factor * j_init_a_m2
    i_final_a = i_mean_a if j_final_a_m2 is None else surface_area_m2 * coating_breakdown_factor * j_final_a_m2

    # Faraday's law sacrificial mass (kg)
    m_tot_kg = (i_mean_a * design_life_yr * 8760.0) / (utilization_factor * capacity_ah_kg)
    n_mass = math.ceil(m_tot_kg / anode_mass_kg)

    # Dwight's vertical cylindrical anode resistance: R_v = (rho / (2*pi*L)) * (ln(4*L/r) - 1)
    ratio_init = (4.0 * anode_length_m) / anode_radius_m
    if ratio_init <= math.e:
        raise ValueError("Anode geometry violates Dwight slender cylinder condition (4*L/r > e).")
    r_v_init_ohm = (resistivity_ohm_m / (2.0 * math.pi * anode_length_m)) * (math.log(ratio_init) - 1.0)

    delta_e_v = e_prot_v - e_anode_v
    if delta_e_v <= 0:
        raise ValueError("Driving voltage delta_E = E_prot - E_anode must be strictly positive.")

    i_a_init_a = delta_e_v / r_v_init_ohm
    n_curr_init = math.ceil(i_init_a / i_a_init_a)

    # End-of-life depleted radius r_f = r_i * sqrt(1 - u) when final current density is checked
    r_final_m = anode_radius_m * math.sqrt(max(1.0 - utilization_factor, 1e-6))
    r_v_final_ohm = (resistivity_ohm_m / (2.0 * math.pi * anode_length_m)) * (
        math.log((4.0 * anode_length_m) / r_final_m) - 1.0
    )
    i_a_final_a = delta_e_v / r_v_final_ohm
    n_curr_final = math.ceil(i_final_a / i_a_final_a) if j_final_a_m2 is not None else 0

    n_required = max(n_mass, n_curr_init, n_curr_final)
    governing_mode = "mass_limited" if n_required == n_mass else "current_output_limited"

    flags: List[str] = []
    if claimed_mass_kg is not None:
        rel_m = abs(claimed_mass_kg - m_tot_kg) / max(m_tot_kg, 1e-12)
        if rel_m > tol_rel:
            m_no_u = (i_mean_a * design_life_yr * 8760.0) / capacity_ah_kg
            trap = ""
            if abs(claimed_mass_kg - m_no_u) / max(m_no_u, 1e-12) < 0.02:
                trap = f" [TRAP: omitted utilization factor u={utilization_factor:.2f}]"
            flags.append(f"CLAIMED_CP_MASS_MISMATCH: claimed={claimed_mass_kg:.4f} vs exact={m_tot_kg:.4f} kg ({rel_m*100:.2f}%){trap}")

    if claimed_r_v_ohm is not None:
        rel_r = abs(claimed_r_v_ohm - r_v_init_ohm) / max(r_v_init_ohm, 1e-12)
        if rel_r > tol_rel:
            trap = ""
            r_d_bug = (resistivity_ohm_m / (2.0 * math.pi * anode_length_m)) * (
                math.log((4.0 * anode_length_m) / (2.0 * anode_radius_m)) - 1.0
            )
            if abs(claimed_r_v_ohm - r_v_init_ohm * 100.0) / (r_v_init_ohm * 100.0) < 0.02:
                trap = " [TRAP: resistivity plugged in Ohm*cm instead of Ohm*m (100x error)]"
            elif abs(claimed_r_v_ohm - r_d_bug) / max(r_d_bug, 1e-12) < 0.02:
                trap = " [TRAP: diameter d used in ln(4L/r) instead of radius r (or ln(8L/d))]"
            flags.append(f"CLAIMED_DWIGHT_R_MISMATCH: claimed={claimed_r_v_ohm:.4f} vs exact={r_v_init_ohm:.4f} Ohm ({rel_r*100:.2f}%){trap}")

    if claimed_anode_count is not None and claimed_anode_count != n_required:
        trap = ""
        if claimed_anode_count == n_mass and n_curr_init > n_mass:
            trap = f" [TRAP: checked mass only (N_mass={n_mass}) and ignored current-output limit (N_curr={n_curr_init})]"
        flags.append(f"CLAIMED_ANODE_COUNT_MISMATCH: claimed={claimed_anode_count} vs required={n_required}{trap}")

    return {
        "i_mean_a": i_mean_a,
        "i_init_a": i_init_a,
        "i_final_a": i_final_a,
        "m_tot_kg": m_tot_kg,
        "n_mass": n_mass,
        "r_v_init_ohm": r_v_init_ohm,
        "r_v_final_ohm": r_v_final_ohm,
        "delta_e_v": delta_e_v,
        "i_a_init_a": i_a_init_a,
        "i_a_final_a": i_a_final_a,
        "n_curr_init": n_curr_init,
        "n_curr_final": n_curr_final,
        "n_required": n_required,
        "governing_mode": governing_mode,
        "flags": flags,
        "pass": len(flags) == 0,
    }


# ---------------------------------------------------------------------------
# 2. Centrifugal Pump Sizing, Cavitation NPSH & Affinity Laws (SI)
# ---------------------------------------------------------------------------

def verify_centrifugal_pump_npsh_affinity(
    p_surface_abs_pa: float,
    p_vapor_pa: float,
    rho_kg_m3: float,
    z_s_m: float,
    h_f_s_m: float,
    npsh_r_m: float,
    q_m3_s: float,
    head_m: float,
    speed_rpm: float,
    eta_pump: float,
    eta_motor: float = 0.94,
    margin_abs_m: float = 1.0,
    margin_ratio: float = 1.1,
    target_speed_rpm: Optional[float] = None,
    claimed_npsh_a_m: Optional[float] = None,
    claimed_p_shaft_kw: Optional[float] = None,
    claimed_p_shaft_scaled_kw: Optional[float] = None,
    tol_rel: float = 0.02,
) -> Dict[str, Any]:
    """Verify centrifugal pump NPSH_a cavitation margin, shaft/elec power, Ns, and VFD affinity scaling."""
    if (
        p_surface_abs_pa <= 0
        or p_vapor_pa < 0
        or rho_kg_m3 <= 0
        or h_f_s_m < 0
        or npsh_r_m <= 0
        or q_m3_s <= 0
        or head_m <= 0
        or speed_rpm <= 0
        or not (0.0 < eta_pump <= 1.0)
        or not (0.0 < eta_motor <= 1.0)
    ):
        raise ValueError("Invalid physical pump parameters.")

    npsh_a_m = (p_surface_abs_pa - p_vapor_pa) / (rho_kg_m3 * G_STD) + z_s_m - h_f_s_m
    npsh_req_margin_m = max(npsh_r_m + margin_abs_m, margin_ratio * npsh_r_m)
    npsh_margin_m = npsh_a_m - npsh_r_m
    npsh_ratio = npsh_a_m / npsh_r_m
    cavitation_pass = npsh_a_m >= npsh_req_margin_m

    p_h_kw = (rho_kg_m3 * G_STD * q_m3_s * head_m) / 1000.0
    p_shaft_kw = p_h_kw / eta_pump
    p_elec_kw = p_shaft_kw / eta_motor
    n_s_si = speed_rpm * math.sqrt(q_m3_s) / (head_m ** 0.75)

    scaled: Dict[str, float] = {}
    if target_speed_rpm is not None and target_speed_rpm > 0:
        r = target_speed_rpm / speed_rpm
        scaled = {
            "speed_ratio": r,
            "q2_m3_s": q_m3_s * r,
            "h2_m": head_m * (r ** 2),
            "p_h2_kw": p_h_kw * (r ** 3),
            "p_shaft2_kw": p_shaft_kw * (r ** 3),
            "p_elec2_kw": p_elec_kw * (r ** 3),
        }

    flags: List[str] = []
    if not cavitation_pass:
        shortfall = npsh_req_margin_m - npsh_a_m
        flags.append(
            f"CAVITATION_MARGIN_FAIL: NPSHa={npsh_a_m:.4f} m < required={npsh_req_margin_m:.4f} m (shortfall={shortfall:.4f} m)"
        )

    if claimed_npsh_a_m is not None:
        rel_n = abs(claimed_npsh_a_m - npsh_a_m) / max(abs(npsh_a_m), 1e-12)
        if rel_n > tol_rel:
            trap = ""
            npsh_flipped_z = (p_surface_abs_pa - p_vapor_pa) / (rho_kg_m3 * G_STD) - z_s_m - h_f_s_m
            npsh_no_pv = p_surface_abs_pa / (rho_kg_m3 * G_STD) + z_s_m - h_f_s_m
            if z_s_m < 0 and abs(claimed_npsh_a_m - npsh_flipped_z) / max(abs(npsh_flipped_z), 1e-12) < 0.02:
                trap = " [TRAP: flipped z_s sign on suction lift (+z_s instead of -z_s)]"
            elif p_vapor_pa > 5000.0 and abs(claimed_npsh_a_m - npsh_no_pv) / max(abs(npsh_no_pv), 1e-12) < 0.02:
                trap = " [TRAP: ignored high liquid vapor pressure P_v]"
            flags.append(f"CLAIMED_NPSHA_MISMATCH: claimed={claimed_npsh_a_m:.4f} vs exact={npsh_a_m:.4f} m ({rel_n*100:.2f}%){trap}")

    if claimed_p_shaft_kw is not None:
        rel_p = abs(claimed_p_shaft_kw - p_shaft_kw) / max(p_shaft_kw, 1e-12)
        if rel_p > tol_rel:
            trap = ""
            p_mult_eta = p_h_kw * eta_pump
            if abs(claimed_p_shaft_kw - p_mult_eta) / max(p_mult_eta, 1e-12) < 0.02:
                trap = " [TRAP: multiplied by eta_p instead of dividing P_h / eta_p]"
            elif abs(claimed_p_shaft_kw - p_shaft_kw * 3600.0) / (p_shaft_kw * 3600.0) < 0.02:
                trap = " [TRAP: used Q in m3/h instead of m3/s (3600x error)]"
            flags.append(f"CLAIMED_PSHAFT_MISMATCH: claimed={claimed_p_shaft_kw:.4f} vs exact={p_shaft_kw:.4f} kW ({rel_p*100:.2f}%){trap}")

    if claimed_p_shaft_scaled_kw is not None and scaled:
        p2_exact = scaled["p_shaft2_kw"]
        rel_p2 = abs(claimed_p_shaft_scaled_kw - p2_exact) / max(p2_exact, 1e-12)
        if rel_p2 > tol_rel:
            r = scaled["speed_ratio"]
            p2_quad = p_shaft_kw * (r ** 2)
            trap = ""
            if abs(claimed_p_shaft_scaled_kw - p2_quad) / max(p2_quad, 1e-12) < 0.02:
                trap = " [TRAP: used quadratic r^2 instead of cubic r^3 power scaling]"
            flags.append(
                f"CLAIMED_SCALED_POWER_MISMATCH: claimed={claimed_p_shaft_scaled_kw:.4f} vs exact={p2_exact:.4f} kW ({rel_p2*100:.2f}%){trap}"
            )

    return {
        "npsh_a_m": npsh_a_m,
        "npsh_req_margin_m": npsh_req_margin_m,
        "npsh_margin_m": npsh_margin_m,
        "npsh_ratio": npsh_ratio,
        "cavitation_pass": cavitation_pass,
        "p_h_kw": p_h_kw,
        "p_shaft_kw": p_shaft_kw,
        "p_elec_kw": p_elec_kw,
        "n_s_si": n_s_si,
        "scaled": scaled,
        "flags": flags,
        "pass": len(flags) == 0,
    }


# ---------------------------------------------------------------------------
# 3. UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing (arXiv:2605.18796)
# ---------------------------------------------------------------------------

def ucci_margin_uncertainty(top2_logprobs: Sequence[Tuple[float, float]]) -> float:
    """Compute UCCI Eq. (4) top-2 token-probability margin uncertainty u(x) in [0, 1]."""
    if not top2_logprobs:
        raise ValueError("top2_logprobs must be non-empty.")
    margins: List[float] = []
    for lp_a, lp_b in top2_logprobs:
        p1, p2 = math.exp(lp_a), math.exp(lp_b)
        if p2 > p1:
            p1, p2 = p2, p1
        margins.append(max(0.0, min(1.0, p1 - p2)))
    return max(0.0, min(1.0, 1.0 - (sum(margins) / len(margins))))


def ucci_fit_pava_isotonic(
    u_cal: Sequence[float],
    e_cal: Sequence[int],
) -> List[Tuple[float, float]]:
    """Fit non-decreasing isotonic calibrator g(u) via Pool-Adjacent-Violators (PAVA)."""
    if len(u_cal) != len(e_cal) or not u_cal:
        raise ValueError("u_cal and e_cal must be non-empty sequences of equal length.")

    pairs = sorted(zip(u_cal, e_cal), key=lambda x: x[0])
    # Each block: [xs_list, sum_y, count]
    blocks: List[List[Any]] = []
    for u_val, e_val in pairs:
        blocks.append([[float(u_val)], float(e_val), 1])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][1] / blocks[-2][2]
            curr_mean = blocks[-1][1] / blocks[-1][2]
            if prev_mean > curr_mean:
                last = blocks.pop()
                blocks[-1][0].extend(last[0])
                blocks[-1][1] += last[1]
                blocks[-1][2] += last[2]
            else:
                break

    knots: List[Tuple[float, float]] = []
    for xs, sum_y, cnt in blocks:
        val = sum_y / cnt
        for x in xs:
            knots.append((x, val))
    return knots


def ucci_predict_isotonic(knots: Sequence[Tuple[float, float]], u: float) -> float:
    """Linearly interpolate isotonic PAVA calibrator g(u), clipped outside calibration range."""
    if not knots:
        raise ValueError("knots must be non-empty.")
    xs = [k[0] for k in knots]
    ys = [k[1] for k in knots]
    if u <= xs[0]:
        return ys[0]
    if u >= xs[-1]:
        return ys[-1]
    idx = bisect.bisect_right(xs, u) - 1
    x0, y0 = xs[idx], ys[idx]
    x1, y1 = xs[idx + 1], ys[idx + 1]
    if x1 == x0:
        return y0
    frac = (u - x0) / (x1 - x0)
    return y0 + frac * (y1 - y0)


def ucci_select_threshold(
    p_hat_val: Sequence[float],
    small_correct: Sequence[int],
    large_correct: Sequence[int],
    target_acc: float,
    c_small: float = 1.0,
    c_large: float = 3.02,
    sequential_cost: bool = True,
) -> Dict[str, Any]:
    """Select cost-optimal escalation threshold theta* s.t. Acc(pi_theta) >= target_acc (Eq. 7)."""
    n = len(p_hat_val)
    if n == 0 or len(small_correct) != n or len(large_correct) != n:
        raise ValueError("Validation sequences must be non-empty and of equal length.")

    # Candidate thresholds: -1e-9 (always escalate), all unique p_hat values, and 1.0 (never escalate)
    candidates = sorted(set([-1e-9] + [float(p) for p in p_hat_val] + [1.0]))
    best: Optional[Dict[str, Any]] = None

    for theta in candidates:
        acc_sum = 0.0
        cost_sum = 0.0
        esc_cnt = 0
        for p_hat, s_ok, l_ok in zip(p_hat_val, small_correct, large_correct):
            if p_hat > theta:
                esc_cnt += 1
                acc_sum += float(l_ok)
                cost_sum += (c_small + c_large) if sequential_cost else c_large
            else:
                acc_sum += float(s_ok)
                cost_sum += c_small
        acc = acc_sum / n
        avg_cost = cost_sum / n
        esc_rate = esc_cnt / n
        if acc >= target_acc - 1e-12:
            if best is None or avg_cost < best["val_cost"] - 1e-12 or (
                abs(avg_cost - best["val_cost"]) <= 1e-12 and theta < best["theta_star"]
            ):
                best = {
                    "feasible": True,
                    "theta_star": max(0.0, theta),
                    "val_acc": acc,
                    "val_cost": avg_cost,
                    "esc_rate": esc_rate,
                    "cost_model": "sequential" if sequential_cost else "routing",
                }

    if best is None:
        # Target accuracy infeasible even with full escalation: fall back to always escalate
        return {
            "feasible": False,
            "theta_star": 0.0,
            "val_acc": sum(large_correct) / n,
            "val_cost": (c_small + c_large) if sequential_cost else c_large,
            "esc_rate": 1.0,
            "cost_model": "sequential" if sequential_cost else "routing",
        }
    return best


# ---------------------------------------------------------------------------
# 4. Unified Dispatcher & Self-Tests
# ---------------------------------------------------------------------------

def run_wave171_guards(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run any combination of Wave 171 guards requested in payload."""
    results: Dict[str, Any] = {}
    if "cathodic_protection" in payload:
        results["cathodic_protection"] = verify_cathodic_protection_anodes(**payload["cathodic_protection"])
    if "pump_npsh" in payload:
        results["pump_npsh"] = verify_centrifugal_pump_npsh_affinity(**payload["pump_npsh"])
    if "ucci_margin" in payload:
        results["ucci_margin"] = ucci_margin_uncertainty(payload["ucci_margin"])
    if "ucci_threshold" in payload:
        results["ucci_threshold"] = ucci_select_threshold(**payload["ucci_threshold"])
    return results


def run_selftests() -> int:
    """Execute 12 deterministic unit selftests covering all Wave 171 guards and traps."""
    passed = 0

    # 1. CP BM1: Buried coated 16-in pipeline with Mg AZ63 anodes (current-output limited)
    area_bm1 = math.pi * 0.4064 * 5000.0
    r1 = verify_cathodic_protection_anodes(
        surface_area_m2=area_bm1,
        coating_breakdown_factor=0.04,
        j_prot_a_m2=0.020,
        design_life_yr=20.0,
        utilization_factor=0.85,
        capacity_ah_kg=1230.0,
        anode_mass_kg=14.5,
        resistivity_ohm_m=50.0,
        anode_length_m=0.76,
        anode_radius_m=0.10,
        e_prot_v=-0.85,
        e_anode_v=-1.55,
    )
    assert r1["pass"] and math.isclose(r1["i_mean_a"], 5.106973, rel_tol=1e-5)
    assert math.isclose(r1["m_tot_kg"], 855.802652, rel_tol=1e-5)
    assert math.isclose(r1["r_v_init_ohm"], 25.280952, rel_tol=1e-5)
    assert r1["n_mass"] == 60 and r1["n_curr_init"] == 185 and r1["n_required"] == 185
    assert r1["governing_mode"] == "current_output_limited"
    passed += 1

    # 2. CP BM2: Seawater bare steel structure with Al-Zn-In anodes (mass-limited, DNV-RP-B401)
    r2 = verify_cathodic_protection_anodes(
        surface_area_m2=500.0,
        coating_breakdown_factor=1.0,
        j_prot_a_m2=0.070,
        j_init_a_m2=0.150,
        j_final_a_m2=0.100,
        design_life_yr=20.0,
        utilization_factor=0.90,
        capacity_ah_kg=2000.0,
        anode_mass_kg=40.0,
        resistivity_ohm_m=0.25,
        anode_length_m=1.20,
        anode_radius_m=0.075,
        e_prot_v=-0.80,
        e_anode_v=-1.05,
    )
    assert r2["pass"] and math.isclose(r2["m_tot_kg"], 3406.666667, rel_tol=1e-5)
    assert r2["n_mass"] == 86 and r2["n_curr_init"] == 32 and r2["n_curr_final"] == 29
    assert r2["n_required"] == 86 and r2["governing_mode"] == "mass_limited"
    passed += 1

    # 3. CP traps: omitting u=0.85, diameter d instead of r in Dwight, and mass-only count
    r3 = verify_cathodic_protection_anodes(
        surface_area_m2=area_bm1,
        coating_breakdown_factor=0.04,
        j_prot_a_m2=0.020,
        design_life_yr=20.0,
        utilization_factor=0.85,
        capacity_ah_kg=1230.0,
        anode_mass_kg=14.5,
        resistivity_ohm_m=50.0,
        anode_length_m=0.76,
        anode_radius_m=0.10,
        e_prot_v=-0.85,
        e_anode_v=-1.55,
        claimed_mass_kg=727.4323,
        claimed_r_v_ohm=18.0232,
        claimed_anode_count=60,
    )
    assert not r3["pass"]
    assert any("utilization factor" in f for f in r3["flags"])
    assert any("diameter d" in f for f in r3["flags"])
    assert any("mass only" in f for f in r3["flags"])
    passed += 1

    # 4. CP trap: resistivity in Ohm*cm instead of Ohm*m (100x)
    r4 = verify_cathodic_protection_anodes(
        surface_area_m2=area_bm1,
        coating_breakdown_factor=0.04,
        j_prot_a_m2=0.020,
        design_life_yr=20.0,
        utilization_factor=0.85,
        capacity_ah_kg=1230.0,
        anode_mass_kg=14.5,
        resistivity_ohm_m=50.0,
        anode_length_m=0.76,
        anode_radius_m=0.10,
        e_prot_v=-0.85,
        e_anode_v=-1.55,
        claimed_r_v_ohm=2528.0952,
    )
    assert not r4["pass"] and any("Ohm*cm" in f for f in r4["flags"])
    passed += 1

    # 5. Pump BM1: Cold water (20 C) suction-lift pump + VFD +20% affinity scaling
    r5 = verify_centrifugal_pump_npsh_affinity(
        p_surface_abs_pa=101325.0,
        p_vapor_pa=2339.3,
        rho_kg_m3=998.2067,
        z_s_m=-2.50,
        h_f_s_m=0.85,
        npsh_r_m=3.20,
        q_m3_s=0.050,
        head_m=42.0,
        speed_rpm=1480.0,
        eta_pump=0.78,
        eta_motor=0.94,
        target_speed_rpm=1776.0,
    )
    assert r5["pass"] and math.isclose(r5["npsh_a_m"], 6.761866, rel_tol=1e-5)
    assert math.isclose(r5["p_h_kw"], 20.557034, rel_tol=1e-5)
    assert math.isclose(r5["p_shaft_kw"], 26.355172, rel_tol=1e-5)
    assert math.isclose(r5["p_elec_kw"], 28.037417, rel_tol=1e-5)
    assert math.isclose(r5["n_s_si"], 20.059022, rel_tol=1e-5)
    assert math.isclose(r5["scaled"]["p_shaft2_kw"], 45.541737, rel_tol=1e-5)
    passed += 1

    # 6. Pump BM2: Hot water (80 C) flooded suction fails margin check (high P_v = 47.414 kPa)
    r6 = verify_centrifugal_pump_npsh_affinity(
        p_surface_abs_pa=101325.0,
        p_vapor_pa=47414.0,
        rho_kg_m3=971.79,
        z_s_m=2.00,
        h_f_s_m=1.15,
        npsh_r_m=5.80,
        q_m3_s=0.035,
        head_m=85.0,
        speed_rpm=2950.0,
        eta_pump=0.74,
        eta_motor=0.935,
        margin_abs_m=1.50,
        margin_ratio=1.20,
    )
    assert not r6["cavitation_pass"] and math.isclose(r6["npsh_a_m"], 6.506975, rel_tol=1e-5)
    assert math.isclose(r6["p_shaft_kw"], 38.313193, rel_tol=1e-5)
    assert any("CAVITATION_MARGIN_FAIL" in f for f in r6["flags"])
    passed += 1

    # 7. Pump traps: flipped z_s sign, multiplying by eta_p, quadratic instead of cubic power scaling
    r7 = verify_centrifugal_pump_npsh_affinity(
        p_surface_abs_pa=101325.0,
        p_vapor_pa=2339.3,
        rho_kg_m3=998.2067,
        z_s_m=-2.50,
        h_f_s_m=0.85,
        npsh_r_m=3.20,
        q_m3_s=0.050,
        head_m=42.0,
        speed_rpm=1480.0,
        eta_pump=0.78,
        target_speed_rpm=1776.0,
        claimed_npsh_a_m=11.761866,
        claimed_p_shaft_kw=16.034486,
        claimed_p_shaft_scaled_kw=37.951447,
    )
    assert not r7["pass"]
    assert any("flipped z_s" in f for f in r7["flags"])
    assert any("multiplied by eta_p" in f for f in r7["flags"])
    assert any("quadratic r^2" in f for f in r7["flags"])
    passed += 1

    # 8. Pump trap: ignoring P_v at 80 C (+76.46%)
    r8 = verify_centrifugal_pump_npsh_affinity(
        p_surface_abs_pa=101325.0,
        p_vapor_pa=47414.0,
        rho_kg_m3=971.79,
        z_s_m=2.00,
        h_f_s_m=1.15,
        npsh_r_m=5.80,
        q_m3_s=0.035,
        head_m=85.0,
        speed_rpm=2950.0,
        eta_pump=0.74,
        claimed_npsh_a_m=11.482209,
    )
    assert not r8["pass"] and any("vapor pressure" in f for f in r8["flags"])
    passed += 1

    # 9. UCCI Test Case 1: Eq. (4) margin uncertainty from top-2 logprobs
    u_val = ucci_margin_uncertainty([(-0.01, -4.7), (-0.9, -0.6), (-0.05, -3.2)])
    assert math.isclose(u_val, 0.322112, rel_tol=1e-5)
    passed += 1

    # 10. UCCI Test Case 2: PAVA isotonic calibration + linear interpolation
    knots = ucci_fit_pava_isotonic(
        [0.05, 0.10, 0.20, 0.30, 0.40, 0.55, 0.70, 0.90],
        [0, 0, 0, 1, 0, 1, 1, 1],
    )
    p_val = [ucci_predict_isotonic(knots, u) for u in [0.05, 0.25, 0.35, 0.60, 0.80, 0.95]]
    assert [round(p, 4) for p in p_val] == [0.0, 0.25, 0.5, 1.0, 1.0, 1.0]
    passed += 1

    # 11. UCCI Test Case 2b: Constrained threshold selection (routing & sequential cost models)
    sel_route = ucci_select_threshold(
        p_hat_val=p_val,
        small_correct=[1, 1, 0, 0, 1, 0],
        large_correct=[1, 1, 1, 1, 1, 0],
        target_acc=0.80,
        c_small=1.0,
        c_large=3.02,
        sequential_cost=False,
    )
    sel_seq = ucci_select_threshold(
        p_hat_val=p_val,
        small_correct=[1, 1, 0, 0, 1, 0],
        large_correct=[1, 1, 1, 1, 1, 0],
        target_acc=0.80,
        c_small=1.0,
        c_large=3.02,
        sequential_cost=True,
    )
    assert sel_route["feasible"] and math.isclose(sel_route["theta_star"], 0.25, abs_tol=1e-9)
    assert math.isclose(sel_route["val_cost"], 2.346667, rel_tol=1e-5)
    assert math.isclose(sel_seq["val_cost"], 3.013333, rel_tol=1e-5)
    passed += 1

    # 12. Unified dispatcher smoke test
    r12 = run_wave171_guards(
        {
            "ucci_margin": [(-0.01, -4.7), (-0.9, -0.6), (-0.05, -3.2)],
            "pump_npsh": {
                "p_surface_abs_pa": 108883.0,
                "p_vapor_pa": 47414.0,
                "rho_kg_m3": 971.79,
                "z_s_m": 2.00,
                "h_f_s_m": 1.15,
                "npsh_r_m": 5.80,
                "q_m3_s": 0.035,
                "head_m": 85.0,
                "speed_rpm": 2950.0,
                "eta_pump": 0.74,
                "margin_abs_m": 1.50,
                "margin_ratio": 1.20,
            },
        }
    )
    assert math.isclose(r12["ucci_margin"], 0.322112, rel_tol=1e-5)
    assert r12["pump_npsh"]["cavitation_pass"] and math.isclose(r12["pump_npsh"]["npsh_a_m"], 7.30, rel_tol=1e-4)
    passed += 1

    return passed


if __name__ == "__main__":
    n_pass = run_selftests()
    print(f"WAVE171_SELFTESTS_PASS: {n_pass}/12")
