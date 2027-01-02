"""APEX-HERMES v10.174 (Wave 187): Deterministic Verification Guards.

Modules included (pure Python 3 stdlib, zero external dependencies):
1. Chemical Engineering Reactors & Mass Transfer (SI):
   - Isothermal 1st/2nd-order CSTR vs. PFR sizing, Damkohler numbers, N equal CSTRs in series
   - Arrhenius kinetics & two-temperature ratio with Ea (kJ/mol vs J/mol) and T (C vs K) guards
   - Fenske minimum theoretical stages at total reflux (total stages vs. column trays)
   - Kremser dilute countercurrent absorption/stripping with smooth A=1 L'Hopital limit guard
   References: NIST CODATA R_SI, Fogler (UMich), Levenspiel 3e, MIT OCW 10.37, Seader & Henley 4e.
2. Open-Channel Hydraulics & Urban Hydrology (SI):
   - Manning's uniform flow (rectangular, trapezoidal, partially full circular; SI guard vs US 1.486)
   - Froude number using hydraulic depth D_h = A/T (vs R_h trap), critical depth, Belanger hydraulic jump
   - ISO 1438 / USBR sharp-crested rectangular (Francis end contraction) & V-notch weirs
   - Rational Method urban peak runoff (ha/360 vs km2/3.6) & Kirpich SI time of concentration
   References: Ven Te Chow (1959), USBR Water Measurement Manual, ISO 1438:2017, FHWA HDS-4 & HEC-22.
3. DeepConf Confidence-Weighted Voting & Online Early-Stopping (arXiv:2508.15260, ICLR 2026):
   - Token, sliding-window group, bottom-q%, lowest-group (C_least), and tail confidence metrics
   - Offline top-eta filtering + confidence-weighted majority voting
   - Warmup percentile calibration & streaming O(N) early-stopping gate
   Reference: Fu, Wang, Tian, Zhao (2025/2026), "Deep Think with Confidence", arXiv:2508.15260.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

R_SI: float = 8.314462618  # Exact CODATA SI molar gas constant [J/(mol*K)]
G_SI: float = 9.80665      # Standard gravity [m/s^2]


# =============================================================================
# 1. Chemical Engineering Reactors & Mass Transfer (SI)
# =============================================================================

def reactor_sizing_isothermal(
    order: int,
    v0_m3_s: float,
    conversion_x: float,
    k_si: float,
    ca0_mol_m3: Optional[float] = None,
    n_cstr_series: int = 1,
) -> Dict[str, float]:
    """Size isothermal constant-density liquid-phase CSTR, PFR, and N CSTRs in series.

    Args:
        order: Reaction order (1 or 2).
        v0_m3_s: Volumetric flow rate [m^3/s] (> 0).
        conversion_x: Fractional conversion X in (0, 1).
        k_si: Rate constant (1st order: [s^-1]; 2nd order: [m^3/(mol*s)]).
        ca0_mol_m3: Inlet concentration [mol/m^3] (required for order == 2).
        n_cstr_series: Number of equal CSTRs in series (>= 1; 1st-order closed form).
    """
    if order not in (1, 2):
        raise ValueError(f"Unsupported reaction order: {order}. Expected 1 or 2.")
    if v0_m3_s <= 0.0:
        raise ValueError("v0_m3_s must be > 0.")
    if not (0.0 < conversion_x < 1.0):
        raise ValueError("conversion_x must lie strictly in (0, 1).")
    if k_si <= 0.0:
        raise ValueError("k_si must be > 0.")
    if n_cstr_series < 1:
        raise ValueError("n_cstr_series must be >= 1.")

    one_minus_x = 1.0 - conversion_x

    if order == 1:
        v_cstr = (v0_m3_s / k_si) * (conversion_x / one_minus_x)
        v_pfr = (v0_m3_s / k_si) * math.log(1.0 / one_minus_x)
        da_cstr = k_si * (v_cstr / v0_m3_s)
        da_pfr = k_si * (v_pfr / v0_m3_s)
        v_ratio = v_cstr / v_pfr
        tau_i_series = ((1.0 / one_minus_x) ** (1.0 / n_cstr_series) - 1.0) / k_si
        v_total_series = n_cstr_series * v0_m3_s * tau_i_series
        # Also compute conversion achieved if single-CSTR volume is split into n_cstr_series equal tanks
        tau_split = (v_cstr / n_cstr_series) / v0_m3_s
        x_split_series = 1.0 - 1.0 / ((1.0 + k_si * tau_split) ** n_cstr_series)
        return {
            "v_cstr_m3": v_cstr,
            "v_pfr_m3": v_pfr,
            "da_cstr": da_cstr,
            "da_pfr": da_pfr,
            "v_cstr_over_v_pfr": v_ratio,
            "tau_i_series_s": tau_i_series,
            "v_total_series_m3": v_total_series,
            "x_if_vcstr_split_n": x_split_series,
        }

    # 2nd order: -r_A = k_2 * C_A^2
    if ca0_mol_m3 is None or ca0_mol_m3 <= 0.0:
        raise ValueError("ca0_mol_m3 must be provided and > 0 for 2nd-order kinetics.")
    k_eff = k_si * ca0_mol_m3
    v_cstr = (v0_m3_s / k_eff) * (conversion_x / (one_minus_x ** 2))
    v_pfr = (v0_m3_s / k_eff) * (conversion_x / one_minus_x)
    da_cstr = k_eff * (v_cstr / v0_m3_s)
    da_pfr = k_eff * (v_pfr / v0_m3_s)
    v_ratio = v_cstr / v_pfr  # Exact identity: 1 / (1 - X)
    # Inverse check from Da_2 for CSTR & PFR
    x_cstr_check = ((1.0 + 2.0 * da_cstr) - math.sqrt(1.0 + 4.0 * da_cstr)) / (2.0 * da_cstr)
    x_pfr_check = da_pfr / (1.0 + da_pfr)
    return {
        "v_cstr_m3": v_cstr,
        "v_pfr_m3": v_pfr,
        "da_cstr": da_cstr,
        "da_pfr": da_pfr,
        "v_cstr_over_v_pfr": v_ratio,
        "x_cstr_check": x_cstr_check,
        "x_pfr_check": x_pfr_check,
    }


def arrhenius_kinetics(
    a_preexp: float,
    ea_value: float,
    t1_value: float,
    t2_value: Optional[float] = None,
    ea_unit: str = "J/mol",
    t_unit: str = "K",
) -> Dict[str, float]:
    """Compute Arrhenius rate constants with explicit unit-trap guards."""
    if a_preexp <= 0.0:
        raise ValueError("Pre-exponential factor a_preexp must be > 0.")
    if ea_value < 0.0:
        raise ValueError("Activation energy ea_value must be >= 0.")

    if ea_unit == "J/mol":
        ea_j_mol = ea_value
    elif ea_unit == "kJ/mol":
        ea_j_mol = ea_value * 1000.0
    else:
        raise ValueError(f"Unsupported ea_unit: {ea_unit}. Use 'J/mol' or 'kJ/mol'.")

    def _to_kelvin(t_val: float) -> float:
        if t_unit == "K":
            tk = t_val
        elif t_unit == "C":
            tk = t_val + 273.15
        else:
            raise ValueError(f"Unsupported t_unit: {t_unit}. Use 'K' or 'C'.")
        if tk <= 0.0:
            raise ValueError(f"Absolute temperature must be > 0 K, got {tk} K.")
        return tk

    t1_k = _to_kelvin(t1_value)
    k1 = a_preexp * math.exp(-ea_j_mol / (R_SI * t1_k))
    result: Dict[str, float] = {
        "ea_j_mol": ea_j_mol,
        "t1_k": t1_k,
        "k1": k1,
    }

    if t2_value is not None:
        t2_k = _to_kelvin(t2_value)
        ln_ratio = -(ea_j_mol / R_SI) * (1.0 / t2_k - 1.0 / t1_k)
        ratio = math.exp(ln_ratio)
        k2 = k1 * ratio
        result.update({
            "t2_k": t2_k,
            "k2": k2,
            "k2_over_k1": ratio,
            "ln_k2_over_k1": ln_ratio,
        })
    return result


def fenske_min_stages(
    x_d: float,
    x_b: float,
    alpha_avg: float,
    partial_condenser: bool = False,
) -> Dict[str, float]:
    """Compute Fenske minimum theoretical stages at total reflux.

    Standard convention: N_min_total includes the partial reboiler.
    With a total condenser, column trays = N_min_total - 1;
    with a partial condenser, column trays = N_min_total - 2.
    """
    if not (0.0 < x_b < x_d < 1.0):
        raise ValueError("Require 0 < x_b < x_d < 1.")
    if alpha_avg <= 1.0:
        raise ValueError("Relative volatility alpha_avg must be > 1.")

    sep_factor = (x_d / (1.0 - x_d)) * ((1.0 - x_b) / x_b)
    n_min_total = math.log(sep_factor) / math.log(alpha_avg)
    deduct = 2.0 if partial_condenser else 1.0
    n_min_trays = max(0.0, n_min_total - deduct)
    return {
        "separation_factor": sep_factor,
        "n_min_total": n_min_total,
        "n_min_total_ceil": float(math.ceil(n_min_total)),
        "n_min_column_trays": n_min_trays,
        "n_min_column_trays_ceil": float(math.ceil(n_min_trays)),
    }


def kremser_absorption(
    y_in: float,
    y_out: float,
    x_in: float,
    m_eq: float,
    absorption_factor_a: float,
    a_tol: float = 1e-7,
) -> Dict[str, float]:
    """Compute Kremser theoretical stages for dilute countercurrent absorption.

    Includes smooth L'Hopital limit guard when |A - 1| <= a_tol.
    """
    if m_eq <= 0.0 or absorption_factor_a <= 0.0:
        raise ValueError("m_eq and absorption_factor_a must be > 0.")
    y_star_in = m_eq * x_in
    if not (y_in > y_out > y_star_in):
        raise ValueError("Require y_in > y_out > m_eq * x_in for absorption.")

    frac_absorbed = (y_in - y_out) / (y_in - y_star_in)
    frac_unabsorbed = (y_out - y_star_in) / (y_in - y_star_in)

    if abs(absorption_factor_a - 1.0) <= a_tol:
        n_stages = (y_in - y_out) / (y_out - y_star_in)
        used_lhopital = 1.0
        frac_absorbed_check = n_stages / (n_stages + 1.0)
    else:
        arg = (1.0 - 1.0 / absorption_factor_a) * ((y_in - y_star_in) / (y_out - y_star_in)) + (
            1.0 / absorption_factor_a
        )
        if arg <= 0.0:
            raise ValueError("Infeasible Kremser operating point: logarithm argument <= 0.")
        n_stages = math.log(arg) / math.log(absorption_factor_a)
        used_lhopital = 0.0
        a_pow = absorption_factor_a ** (n_stages + 1.0)
        frac_absorbed_check = (a_pow - absorption_factor_a) / (a_pow - 1.0)

    return {
        "n_stages": n_stages,
        "n_stages_ceil": float(math.ceil(n_stages)),
        "frac_absorbed": frac_absorbed,
        "frac_unabsorbed": frac_unabsorbed,
        "frac_absorbed_check": frac_absorbed_check,
        "used_lhopital_limit": used_lhopital,
    }


# =============================================================================
# 2. Open-Channel Hydraulics & Urban Hydrology (SI)
# =============================================================================

def manning_uniform_flow(
    shape: str,
    n_manning: float,
    slope_s0: float,
    depth_y_m: float,
    width_b_m: Optional[float] = None,
    side_slope_z: float = 0.0,
    diameter_d_m: Optional[float] = None,
    g_si: float = G_SI,
) -> Dict[str, float]:
    """Compute SI Manning's uniform open-channel flow (no US 1.486 factor).

    Shapes supported: 'rectangular', 'trapezoidal', 'circular'.
    Computes Froude number strictly with hydraulic depth D_h = A / T.
    """
    if n_manning <= 0.0 or slope_s0 <= 0.0 or depth_y_m <= 0.0:
        raise ValueError("n_manning, slope_s0, and depth_y_m must be > 0.")

    shape_l = shape.lower().strip()
    q_full_m3_s: Optional[float] = None

    if shape_l == "rectangular":
        if width_b_m is None or width_b_m <= 0.0:
            raise ValueError("width_b_m must be > 0 for rectangular channel.")
        area = width_b_m * depth_y_m
        perimeter = width_b_m + 2.0 * depth_y_m
        top_width = width_b_m
    elif shape_l == "trapezoidal":
        if width_b_m is None or width_b_m <= 0.0 or side_slope_z < 0.0:
            raise ValueError("width_b_m > 0 and side_slope_z >= 0 required for trapezoidal.")
        area = (width_b_m + side_slope_z * depth_y_m) * depth_y_m
        perimeter = width_b_m + 2.0 * depth_y_m * math.sqrt(1.0 + side_slope_z ** 2)
        top_width = width_b_m + 2.0 * side_slope_z * depth_y_m
    elif shape_l == "circular":
        if diameter_d_m is None or diameter_d_m <= 0.0:
            raise ValueError("diameter_d_m must be > 0 for circular channel.")
        if depth_y_m >= diameter_d_m:
            raise ValueError("For partially full circular open-channel flow, require 0 < y < D.")
        theta = 2.0 * math.acos(1.0 - 2.0 * depth_y_m / diameter_d_m)
        area = (diameter_d_m ** 2 / 8.0) * (theta - math.sin(theta))
        perimeter = 0.5 * diameter_d_m * theta
        top_width = diameter_d_m * math.sin(0.5 * theta)
        a_full = math.pi * (diameter_d_m ** 2) / 4.0
        r_full = diameter_d_m / 4.0
        q_full_m3_s = (1.0 / n_manning) * a_full * (r_full ** (2.0 / 3.0)) * math.sqrt(slope_s0)
    else:
        raise ValueError(f"Unsupported channel shape: {shape}.")

    r_h = area / perimeter
    d_h = area / top_width
    velocity = (1.0 / n_manning) * (r_h ** (2.0 / 3.0)) * math.sqrt(slope_s0)
    discharge = area * velocity
    froude = velocity / math.sqrt(g_si * d_h)
    froude_rh_trap = velocity / math.sqrt(g_si * r_h)

    out: Dict[str, float] = {
        "area_m2": area,
        "wetted_perimeter_m": perimeter,
        "top_width_m": top_width,
        "hydraulic_radius_m": r_h,
        "hydraulic_depth_m": d_h,
        "velocity_m_s": velocity,
        "discharge_m3_s": discharge,
        "froude_dh": froude,
        "froude_rh_trap": froude_rh_trap,
    }
    if q_full_m3_s is not None:
        out["q_full_m3_s"] = q_full_m3_s
        out["q_over_q_full"] = discharge / q_full_m3_s
    return out


def hydraulic_jump_belanger(
    width_b_m: float,
    discharge_q_m3_s: float,
    y1_m: float,
    g_si: float = G_SI,
) -> Dict[str, float]:
    """Compute Belanger conjugate depth, energy loss, and efficiency in a rectangular channel.

    Enforces supercritical upstream guard Fr1 > 1.0.
    """
    if width_b_m <= 0.0 or discharge_q_m3_s <= 0.0 or y1_m <= 0.0:
        raise ValueError("width_b_m, discharge_q_m3_s, and y1_m must be > 0.")

    q_unit = discharge_q_m3_s / width_b_m
    v1 = q_unit / y1_m
    fr1 = v1 / math.sqrt(g_si * y1_m)
    if fr1 <= 1.0:
        raise ValueError(
            f"Hydraulic jump requires supercritical upstream flow (Fr1 > 1.0), got Fr1={fr1:.6f}."
        )

    y_c = (q_unit ** 2 / g_si) ** (1.0 / 3.0)
    y2 = 0.5 * y1_m * (math.sqrt(1.0 + 8.0 * (fr1 ** 2)) - 1.0)
    v2 = q_unit / y2
    fr2 = v2 / math.sqrt(g_si * y2)
    e1 = y1_m + (v1 ** 2) / (2.0 * g_si)
    e2 = y2 + (v2 ** 2) / (2.0 * g_si)
    delta_e = ((y2 - y1_m) ** 3) / (4.0 * y1_m * y2)
    delta_e_direct = e1 - e2
    efficiency = e2 / e1

    return {
        "q_unit_m2_s": q_unit,
        "v1_m_s": v1,
        "fr1": fr1,
        "y_c_m": y_c,
        "y2_m": y2,
        "v2_m_s": v2,
        "fr2": fr2,
        "e1_m": e1,
        "e2_m": e2,
        "delta_e_m": delta_e,
        "delta_e_direct_m": delta_e_direct,
        "efficiency": efficiency,
    }


def sharp_crested_weir(
    weir_type: str,
    head_h_m: float,
    cd: float,
    crest_length_l_m: Optional[float] = None,
    n_contractions: int = 0,
    notch_angle_deg: float = 90.0,
    g_si: float = G_SI,
) -> Dict[str, float]:
    """Compute SI discharge for ISO 1438 / USBR sharp-crested rectangular or V-notch weirs."""
    if head_h_m <= 0.0 or not (0.0 < cd <= 1.0):
        raise ValueError("head_h_m must be > 0 and cd in (0, 1].")

    wt = weir_type.lower().strip()
    sqrt_2g = math.sqrt(2.0 * g_si)

    if wt == "rectangular":
        if crest_length_l_m is None or crest_length_l_m <= 0.0:
            raise ValueError("crest_length_l_m must be > 0 for rectangular weir.")
        if n_contractions not in (0, 1, 2):
            raise ValueError("n_contractions must be 0, 1, or 2.")
        l_eff = crest_length_l_m - 0.1 * n_contractions * head_h_m
        if l_eff <= 0.0:
            raise ValueError("Effective crest length L_eff <= 0; H too large for contractions.")
        q_m3_s = (2.0 / 3.0) * cd * sqrt_2g * l_eff * (head_h_m ** 1.5)
        return {
            "l_eff_m": l_eff,
            "discharge_m3_s": q_m3_s,
            "discharge_l_s": q_m3_s * 1000.0,
        }

    if wt == "v_notch":
        if not (0.0 < notch_angle_deg < 180.0):
            raise ValueError("notch_angle_deg must be in (0, 180).")
        tan_half = math.tan(math.radians(notch_angle_deg / 2.0))
        q_m3_s = (8.0 / 15.0) * cd * sqrt_2g * tan_half * (head_h_m ** 2.5)
        return {
            "tan_half_theta": tan_half,
            "discharge_m3_s": q_m3_s,
            "discharge_l_s": q_m3_s * 1000.0,
        }

    raise ValueError(f"Unsupported weir_type: {weir_type}. Use 'rectangular' or 'v_notch'.")


def rational_method_kirpich(
    c_runoff: float,
    intensity_mm_h: float,
    area_value: float,
    area_unit: str = "ha",
    flow_length_m: Optional[float] = None,
    elevation_drop_m: Optional[float] = None,
) -> Dict[str, float]:
    """Compute SI Rational Method peak runoff and optional Kirpich time of concentration."""
    if not (0.0 <= c_runoff <= 1.0):
        raise ValueError("c_runoff must lie in [0, 1].")
    if intensity_mm_h < 0.0 or area_value <= 0.0:
        raise ValueError("intensity_mm_h >= 0 and area_value > 0 required.")

    au = area_unit.lower().strip()
    if au == "ha":
        q_m3_s = (c_runoff * intensity_mm_h * area_value) / 360.0
        area_ha = area_value
    elif au == "km2":
        q_m3_s = (c_runoff * intensity_mm_h * area_value) / 3.6
        area_ha = area_value * 100.0
    elif au == "m2":
        q_m3_s = c_runoff * (intensity_mm_h * 1e-3 / 3600.0) * area_value
        area_ha = area_value / 1e4
    else:
        raise ValueError(f"Unsupported area_unit: {area_unit}. Use 'ha', 'km2', or 'm2'.")

    out: Dict[str, float] = {
        "area_ha": area_ha,
        "peak_discharge_m3_s": q_m3_s,
    }
    if flow_length_m is not None and elevation_drop_m is not None:
        if flow_length_m <= 0.0 or elevation_drop_m <= 0.0:
            raise ValueError("flow_length_m and elevation_drop_m must be > 0.")
        slope = elevation_drop_m / flow_length_m
        tc_min = 0.0195 * (flow_length_m ** 0.77) * (slope ** -0.385)
        out["slope_m_m"] = slope
        out["kirpich_tc_min"] = tc_min
    return out


# =============================================================================
# 3. DeepConf: Confidence-Weighted Voting & Online Early-Stopping (arXiv:2508.15260)
# =============================================================================

def deepconf_token_metrics(
    top_k_logprobs_seq: Optional[Sequence[Sequence[float]]] = None,
    surrogate_conf_seq: Optional[Sequence[float]] = None,
    window_size: int = 3,
    bottom_q: float = 0.10,
    tail_len: int = 2,
) -> Dict[str, object]:
    """Compute DeepConf (arXiv:2508.15260) token, group, bottom-q%, lowest, and tail confidence.

    Accepts either top-k token log-probabilities (Eq. 2: C_i = -(1/k) sum log P_i(j))
    or a direct surrogate step-confidence sequence when token logprobs are unavailable.
    """
    if top_k_logprobs_seq is not None:
        if not top_k_logprobs_seq:
            raise ValueError("top_k_logprobs_seq cannot be empty.")
        c_seq: List[float] = []
        for step_lp in top_k_logprobs_seq:
            if not step_lp:
                raise ValueError("Each token top-k logprobs entry must be non-empty.")
            c_seq.append(-sum(step_lp) / float(len(step_lp)))
    elif surrogate_conf_seq is not None:
        if not surrogate_conf_seq:
            raise ValueError("surrogate_conf_seq cannot be empty.")
        c_seq = [float(x) for x in surrogate_conf_seq]
    else:
        raise ValueError("Provide either top_k_logprobs_seq or surrogate_conf_seq.")

    n = len(c_seq)
    if window_size < 1 or window_size > n:
        raise ValueError(f"window_size must be in [1, {n}], got {window_size}.")
    if not (0.0 < bottom_q <= 1.0):
        raise ValueError("bottom_q must lie in (0, 1].")
    if tail_len < 1:
        raise ValueError("tail_len must be >= 1.")

    c_avg = sum(c_seq) / n

    # O(N) sliding-window group confidences (Eq. 4)
    groups: List[float] = []
    win_sum = sum(c_seq[:window_size])
    groups.append(win_sum / window_size)
    for i in range(window_size, n):
        win_sum += c_seq[i] - c_seq[i - window_size]
        groups.append(win_sum / window_size)

    sorted_groups = sorted(groups)
    m_bottom = max(1, math.ceil(bottom_q * len(sorted_groups)))
    c_bottom_q = sum(sorted_groups[:m_bottom]) / m_bottom
    c_least = sorted_groups[0]

    tail_slice = c_seq[-min(tail_len, n):]
    c_tail = sum(tail_slice) / len(tail_slice)

    return {
        "c_seq": c_seq,
        "groups": groups,
        "c_avg": c_avg,
        "c_bottom_q": c_bottom_q,
        "c_least": c_least,
        "c_tail": c_tail,
    }


def deepconf_weighted_vote(
    traces: Sequence[Tuple[str, float]],
    keep_eta: float = 0.90,
) -> Dict[str, object]:
    """Offline top-eta filtering + DeepConf confidence-weighted majority vote."""
    if not traces:
        raise ValueError("traces cannot be empty.")
    if not (0.0 < keep_eta <= 1.0):
        raise ValueError("keep_eta must lie in (0, 1].")

    # Unweighted majority vote baseline
    unweighted_counts: Dict[str, int] = {}
    for ans, _ in traces:
        unweighted_counts[ans] = unweighted_counts.get(ans, 0) + 1
    unweighted_winner = max(unweighted_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    # Retain top ceil(eta * |T|) traces by confidence
    ranked = sorted(traces, key=lambda item: item[1], reverse=True)
    k_keep = max(1, math.ceil(keep_eta * len(ranked)))
    kept = ranked[:k_keep]

    weighted_scores: Dict[str, float] = {}
    for ans, conf in kept:
        weighted_scores[ans] = weighted_scores.get(ans, 0.0) + max(0.0, float(conf))
    weighted_winner = max(weighted_scores.items(), key=lambda kv: (kv[1], kv[0]))[0]

    return {
        "unweighted_winner": unweighted_winner,
        "weighted_winner": weighted_winner,
        "kept_count": k_keep,
        "weighted_scores": weighted_scores,
    }


def deepconf_online_gate(
    warmup_c_least: Sequence[float],
    stream_c_seq: Sequence[float],
    keep_eta: float = 0.20,
    window_size: int = 3,
) -> Dict[str, object]:
    """Calibrate warmup threshold s = Percentile_{100*(1-eta)}(warmup_c_least) and run online gate."""
    if not warmup_c_least:
        raise ValueError("warmup_c_least cannot be empty.")
    if not (0.0 < keep_eta < 1.0):
        raise ValueError("keep_eta must lie in (0, 1).")
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")

    sorted_w = sorted(float(x) for x in warmup_c_least)
    pct = 100.0 * (1.0 - keep_eta)
    pos = (pct / 100.0) * (len(sorted_w) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    threshold_s = sorted_w[lo] + frac * (sorted_w[hi] - sorted_w[lo])

    n = len(stream_c_seq)
    if n < window_size:
        return {
            "threshold_s": threshold_s,
            "stopped": False,
            "stop_step": n,
            "final_group_conf": sum(stream_c_seq) / n if n else 0.0,
            "tokens_saved": 0,
        }

    win_sum = sum(stream_c_seq[:window_size])
    for idx in range(window_size - 1, n):
        if idx >= window_size:
            win_sum += stream_c_seq[idx] - stream_c_seq[idx - window_size]
        gc = win_sum / window_size
        if gc < threshold_s:
            stop_step = idx + 1  # 1-indexed step
            return {
                "threshold_s": threshold_s,
                "stopped": True,
                "stop_step": stop_step,
                "final_group_conf": gc,
                "tokens_saved": n - stop_step,
            }

    return {
        "threshold_s": threshold_s,
        "stopped": False,
        "stop_step": n,
        "final_group_conf": win_sum / window_size,
        "tokens_saved": 0,
    }


# =============================================================================
# 12 Deterministic Selftests
# =============================================================================

def _run_selftests() -> None:
    # 1. Isothermal 1st-order CSTR vs PFR + N=4 CSTRs in series
    r1 = reactor_sizing_isothermal(order=1, v0_m3_s=0.01, conversion_x=0.80, k_si=0.05, n_cstr_series=4)
    assert math.isclose(r1["v_cstr_m3"], 0.800000, rel_tol=1e-6)
    assert math.isclose(r1["v_pfr_m3"], 0.321888, rel_tol=1e-5)
    assert math.isclose(r1["v_cstr_over_v_pfr"], 2.485340, rel_tol=1e-5)
    assert math.isclose(r1["v_total_series_m3"], 0.396279, rel_tol=1e-5)
    assert math.isclose(r1["x_if_vcstr_split_n"], 0.937500, rel_tol=1e-6)

    # 2. Isothermal 2nd-order CSTR vs PFR (ratio = 1/(1-X) = 5.0)
    r2 = reactor_sizing_isothermal(
        order=2, v0_m3_s=0.01, conversion_x=0.80, k_si=2.5e-5, ca0_mol_m3=2000.0
    )
    assert math.isclose(r2["v_cstr_m3"], 4.000000, rel_tol=1e-6)
    assert math.isclose(r2["v_pfr_m3"], 0.800000, rel_tol=1e-6)
    assert math.isclose(r2["v_cstr_over_v_pfr"], 5.000000, rel_tol=1e-6)
    assert math.isclose(r2["x_cstr_check"], 0.80, rel_tol=1e-9)

    # 3. Arrhenius kinetics with kJ/mol & C unit-trap guards
    arr = arrhenius_kinetics(
        a_preexp=1.0e11, ea_value=85.0, t1_value=25.0, t2_value=75.0, ea_unit="kJ/mol", t_unit="C"
    )
    assert math.isclose(arr["k1"], 1.284234e-4, rel_tol=1e-5)
    assert math.isclose(arr["k2"], 1.767197e-2, rel_tol=1e-5)
    assert math.isclose(arr["k2_over_k1"], 137.607079, rel_tol=1e-5)

    # 4. Fenske minimum theoretical stages (total vs column trays)
    fen = fenske_min_stages(x_d=0.98, x_b=0.02, alpha_avg=2.45, partial_condenser=False)
    assert math.isclose(fen["separation_factor"], 2401.0, rel_tol=1e-9)
    assert math.isclose(fen["n_min_total"], 8.686246, rel_tol=1e-5)
    assert fen["n_min_total_ceil"] == 9.0
    assert fen["n_min_column_trays_ceil"] == 8.0

    # 5. Kremser dilute absorption (A=1.4 and A=1.0 L'Hopital limit guard)
    kr1 = kremser_absorption(y_in=0.05, y_out=0.005, x_in=0.001, m_eq=0.8, absorption_factor_a=1.4)
    assert math.isclose(kr1["n_stages"], 4.165231, rel_tol=1e-5)
    assert math.isclose(kr1["frac_absorbed"], kr1["frac_absorbed_check"], rel_tol=1e-12)
    kr_lim = kremser_absorption(y_in=0.05, y_out=0.005, x_in=0.001, m_eq=0.8, absorption_factor_a=1.0)
    assert kr_lim["used_lhopital_limit"] == 1.0
    assert math.isclose(kr_lim["n_stages"], 10.714286, rel_tol=1e-5)

    # 6. Manning's uniform flow (rectangular, trapezoidal Froude D_h vs R_h, partially full circular)
    m_rect = manning_uniform_flow("rectangular", n_manning=0.015, slope_s0=0.001, depth_y_m=1.2, width_b_m=3.0)
    assert math.isclose(m_rect["discharge_m3_s"], 5.791847, rel_tol=1e-5)
    m_trap = manning_uniform_flow(
        "trapezoidal", n_manning=0.025, slope_s0=0.0008, depth_y_m=1.5, width_b_m=2.5, side_slope_z=2.0
    )
    assert math.isclose(m_trap["discharge_m3_s"], 8.674510, rel_tol=1e-5)
    assert math.isclose(m_trap["froude_dh"], 0.340811, rel_tol=1e-5)
    assert math.isclose(m_trap["froude_rh_trap"], 0.354724, rel_tol=1e-5)
    m_circ = manning_uniform_flow("circular", n_manning=0.013, slope_s0=0.002, depth_y_m=0.9, diameter_d_m=1.2)
    assert math.isclose(m_circ["discharge_m3_s"], 1.589918, rel_tol=1e-5)
    assert math.isclose(m_circ["q_over_q_full"], 0.911878, rel_tol=1e-5)

    # 7. Belanger hydraulic jump & supercritical guard (Fr1 <= 1 must raise)
    jmp = hydraulic_jump_belanger(width_b_m=4.0, discharge_q_m3_s=12.0, y1_m=0.35)
    assert math.isclose(jmp["fr1"], 4.626567, rel_tol=1e-5)
    assert math.isclose(jmp["y_c_m"], 0.971793, rel_tol=1e-5)
    assert math.isclose(jmp["y2_m"], 2.121711, rel_tol=1e-5)
    assert math.isclose(jmp["delta_e_m"], 1.872252, rel_tol=1e-5)
    assert math.isclose(jmp["delta_e_m"], jmp["delta_e_direct_m"], abs_tol=1e-12)
    raised = False
    try:
        hydraulic_jump_belanger(width_b_m=4.0, discharge_q_m3_s=12.0, y1_m=1.5)
    except ValueError:
        raised = True
    assert raised, "Belanger jump must reject subcritical Fr1 <= 1.0."

    # 8. Sharp-crested rectangular (suppressed & contracted) and 90-deg V-notch weirs
    w_sup = sharp_crested_weir("rectangular", head_h_m=0.35, cd=0.62, crest_length_l_m=2.0, n_contractions=0)
    assert math.isclose(w_sup["discharge_m3_s"], 0.758067, rel_tol=1e-5)
    w_con = sharp_crested_weir("rectangular", head_h_m=0.35, cd=0.62, crest_length_l_m=2.0, n_contractions=2)
    assert math.isclose(w_con["l_eff_m"], 1.93, rel_tol=1e-9)
    assert math.isclose(w_con["discharge_m3_s"], 0.731535, rel_tol=1e-5)
    w_v = sharp_crested_weir("v_notch", head_h_m=0.25, cd=0.585, notch_angle_deg=90.0)
    assert math.isclose(w_v["discharge_m3_s"], 0.043180, rel_tol=1e-4)

    # 9. Rational Method (ha/360 == km2/3.6) & Kirpich SI time of concentration
    rat_ha = rational_method_kirpich(
        c_runoff=0.65, intensity_mm_h=85.0, area_value=12.5, area_unit="ha", flow_length_m=450.0, elevation_drop_m=9.0
    )
    rat_km2 = rational_method_kirpich(c_runoff=0.65, intensity_mm_h=85.0, area_value=0.125, area_unit="km2")
    assert math.isclose(rat_ha["peak_discharge_m3_s"], 1.918403, rel_tol=1e-5)
    assert math.isclose(rat_ha["peak_discharge_m3_s"], rat_km2["peak_discharge_m3_s"], rel_tol=1e-12)
    assert math.isclose(rat_ha["kirpich_tc_min"], 9.707596, rel_tol=1e-5)

    # 10. DeepConf Test 1: token, group, bottom-10%, lowest, and tail confidence
    dc1 = deepconf_token_metrics(
        top_k_logprobs_seq=[
            [-0.1, -2.5], [-0.2, -3.0], [-0.05, -3.95],
            [-1.0, -1.2], [-1.2, -1.4], [-0.1, -4.1],
        ],
        window_size=3,
        bottom_q=0.10,
        tail_len=2,
    )
    assert math.isclose(dc1["c_least"], 1.466667, rel_tol=1e-5)
    assert math.isclose(dc1["c_bottom_q"], 1.466667, rel_tol=1e-5)
    assert math.isclose(dc1["c_tail"], 1.7, rel_tol=1e-9)

    # 11. DeepConf Test 2: offline filtering + confidence-weighted vote beats unweighted MV
    traces = [("WRONG", 0.40), ("WRONG", 0.35), ("WRONG", 0.30), ("42", 1.80), ("42", 1.60)]
    vote_all = deepconf_weighted_vote(traces, keep_eta=1.0)
    vote_top = deepconf_weighted_vote(traces, keep_eta=0.40)
    assert vote_all["unweighted_winner"] == "WRONG"
    assert vote_all["weighted_winner"] == "42"
    assert vote_top["weighted_winner"] == "42"
    assert vote_top["kept_count"] == 2
    assert math.isclose(vote_top["weighted_scores"]["42"], 3.4, rel_tol=1e-9)

    # 12. DeepConf Test 3: warmup percentile calibration & online early-stopping gate
    warmup = [0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50]
    stream_bad = [1.50, 1.45, 1.55, 1.00, 0.90, 0.80, 1.60, 1.70]
    stream_good = [1.50, 1.45, 1.55, 1.40, 1.42, 1.48, 1.60, 1.70]
    g_bad = deepconf_online_gate(warmup, stream_bad, keep_eta=0.20, window_size=3)
    g_good = deepconf_online_gate(warmup, stream_good, keep_eta=0.20, window_size=3)
    assert math.isclose(g_bad["threshold_s"], 1.32, rel_tol=1e-9)
    assert g_bad["stopped"] is True and g_bad["stop_step"] == 5 and g_bad["tokens_saved"] == 3
    assert math.isclose(g_bad["final_group_conf"], 1.15, rel_tol=1e-9)
    assert g_good["stopped"] is False and g_good["stop_step"] == 8 and g_good["tokens_saved"] == 0

    print("WAVE 187 (v10.174) SELFTESTS PASSED: 12/12")


if __name__ == "__main__":
    _run_selftests()
