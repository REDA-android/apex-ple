#!/usr/bin/env python3
"""
APEX-HERMES v10.169 (Wave 182) — Deterministic Verification Guards:
  1. Seismic Equivalent Lateral Force (ELF), Accidental Torsion & P-Delta
     Stability (ASCE 7-22 Chapter 12, SI Table 12.8-2 & Eqs. 12.8-1..18)
  2. Shell-and-Tube Heat Exchanger Flow-Induced Vibration (TEMA / ASME App.
     N-1300 Connors Fluidelastic Instability, Added Mass) & Bell-Delaware
  3. ucagent: Uncertainty-Aware Risk Control & Fixed-Sequence LTT Calibration
     (Spitieris, Ruocco & Auran, arXiv:2612.48205)

Pure Python 3 standard library only. Zero external dependencies.
"""

from __future__ import annotations

import collections
import math
from typing import Dict, List, Optional, Sequence, Tuple

# ASCE 7-22 Table 12.8-2 SI period constants: (C_t_si, x, C_t_us_legacy)
ASCE_7_22_PERIOD_SI: Dict[str, Tuple[float, float, float]] = {
    "steel_mrf": (0.0724, 0.80, 0.028),
    "concrete_mrf": (0.0466, 0.90, 0.016),
    "steel_ebf_brbf": (0.0731, 0.75, 0.030),
    "other": (0.0488, 0.75, 0.020),
}

# Beam first-mode eigenvalue constants C_n = (beta_1 * L)^2
BEAM_EIGEN_CN: Dict[str, float] = {
    "pinned_pinned": math.pi ** 2,
    "fixed_pinned": 15.4182,
    "fixed_fixed": 22.3733,
}


# =============================================================================
# PILLAR 1: ASCE 7-22 CHAPTER 12 SEISMIC ELF, TORSION & P-DELTA
# =============================================================================

def verify_asce_7_22_seismic_elf(
    system: str,
    story_weights_kn: Sequence[float],
    story_heights_m: Sequence[float],
    r_factor: float,
    c_d: float,
    i_e: float,
    s_ds: float,
    s_d1: float,
    s_1: float,
    t_l_s: float,
    t_override_s: Optional[float] = None,
    claimed_t_s: Optional[float] = None,
    claimed_cs: Optional[float] = None,
) -> Dict[str, object]:
    """
    ASCE 7-22 Ch. 12 ELF verifier (SI meters, Method 2 Eqs. 12.8-3..7,
    vertical distribution Eqs. 12.8-12..13).
    """
    if system not in ASCE_7_22_PERIOD_SI:
        raise ValueError(f"Unknown system '{system}'")
    if len(story_weights_kn) != len(story_heights_m) or not story_weights_kn:
        raise ValueError("story_weights_kn and story_heights_m must be non-empty and equal length")

    c_t_si, x_exp, c_t_us = ASCE_7_22_PERIOD_SI[system]
    h_n = max(story_heights_m)
    t_a = c_t_si * (h_n ** x_exp)
    t_use = t_override_s if t_override_s is not None else t_a

    r_over_ie = r_factor / i_e
    cs_base = s_ds / r_over_ie
    cs_max = (s_d1 / (t_use * r_over_ie)) if t_use <= t_l_s else ((s_d1 * t_l_s) / ((t_use ** 2) * r_over_ie))
    cs_min1 = max(0.044 * s_ds * i_e, 0.01)
    cs_min2 = (0.5 * s_1 / r_over_ie) if s_1 >= 0.6 else 0.0
    cs_gov = max(min(cs_base, cs_max), cs_min1, cs_min2)

    w_total = sum(story_weights_kn)
    v_base_kn = cs_gov * w_total

    if t_use <= 0.5:
        k_exp = 1.0
    elif t_use >= 2.5:
        k_exp = 2.0
    else:
        k_exp = 1.0 + 0.5 * (t_use - 0.5)

    wh_k = [w * (h ** k_exp) for w, h in zip(story_weights_kn, story_heights_m)]
    sum_wh_k = sum(wh_k)
    cvx = [v / sum_wh_k for v in wh_k]
    fx_kn = [c * v_base_kn for c in cvx]

    traps: List[str] = []
    if claimed_t_s is not None:
        t_us_bug = c_t_us * (h_n ** x_exp)
        if abs(claimed_t_s - t_us_bug) / t_a < 0.02:
            traps.append("US_CUSTOMARY_CT_WITH_METERS_TRAP")
    if claimed_cs is not None and abs(claimed_cs - cs_gov) / cs_gov > 0.02:
        if cs_gov == cs_min1 and abs(claimed_cs - min(cs_base, cs_max)) / cs_gov < 0.02:
            traps.append("OMITTED_CS_MIN_0_044_SDS_IE_TRAP")
        elif cs_gov == cs_min2 and abs(claimed_cs - cs_min1) / cs_gov < 0.02:
            traps.append("OMITTED_S1_GE_0_6_FLOOR_TRAP")

    return {
        "t_a_s": t_a,
        "t_used_s": t_use,
        "cs_base": cs_base,
        "cs_max": cs_max,
        "cs_min1": cs_min1,
        "cs_min2": cs_min2,
        "cs_governing": cs_gov,
        "v_base_kn": v_base_kn,
        "k_exp": k_exp,
        "cvx": cvx,
        "fx_kn": fx_kn,
        "traps": traps,
    }


def verify_asce_7_22_torsion_and_pdelta(
    delta_max_mm: float,
    delta_avg_mm: float,
    p_x_kn: float,
    v_x_kn: float,
    h_sx_m: float,
    c_d: float,
    i_e: float,
    delta_inelastic_m: Optional[float] = None,
    delta_elastic_m: Optional[float] = None,
    beta_shear_ratio: float = 1.0,
    claimed_ax: Optional[float] = None,
    claimed_theta: Optional[float] = None,
) -> Dict[str, object]:
    """
    ASCE 7-22 Eq. 12.8-15 accidental torsion amplification A_x in [1, 3] and
    Eqs. 12.8-17/18 P-Delta stability coefficient theta & theta_max.
    Accepts either inelastic delta or elastic delta_e to prevent double-division by C_d.
    """
    if (delta_inelastic_m is None) == (delta_elastic_m is None):
        raise ValueError("Provide exactly one of delta_inelastic_m or delta_elastic_m")
    if delta_avg_mm <= 0.0 or v_x_kn <= 0.0 or h_sx_m <= 0.0 or c_d <= 0.0 or beta_shear_ratio <= 0.0:
        raise ValueError("Invalid torsion or P-Delta parameters")

    ratio = delta_max_mm / (1.2 * delta_avg_mm)
    ax_raw = ratio ** 2
    ax = min(3.0, max(1.0, ax_raw))

    if delta_inelastic_m is not None:
        theta = (p_x_kn * delta_inelastic_m * i_e) / (v_x_kn * h_sx_m * c_d)
        delta_el = delta_inelastic_m * i_e / c_d
    else:
        assert delta_elastic_m is not None
        theta = (p_x_kn * delta_elastic_m) / (v_x_kn * h_sx_m)
        delta_el = delta_elastic_m

    theta_max = min(0.5 / (beta_shear_ratio * c_d), 0.25)
    if theta > theta_max:
        status, ad_factor = "REDESIGN", float("inf")
    elif theta > 0.10:
        status, ad_factor = "AMPLIFY", 1.0 / (1.0 - theta)
    else:
        status, ad_factor = "NEGLIGIBLE", 1.0

    traps: List[str] = []
    if claimed_ax is not None:
        if ratio > 1.0 and abs(claimed_ax - ratio) / ax < 0.02:
            traps.append("UNSQUARED_AX_TRAP")
        elif ax_raw > 3.0 and abs(claimed_ax - ax_raw) / ax_raw < 0.02:
            traps.append("UNCLAMPED_AX_ABOVE_3_TRAP")
    if claimed_theta is not None:
        theta_double_cd = (p_x_kn * delta_el * i_e) / (v_x_kn * h_sx_m * c_d)
        if c_d > 1.5 and abs(claimed_theta - theta_double_cd) / max(theta, 1e-9) < 0.02:
            traps.append("DOUBLE_DIVIDED_CD_ON_ELASTIC_DRIFT_TRAP")

    return {
        "ax_raw": ax_raw,
        "ax_clamped": ax,
        "theta": theta,
        "theta_max": theta_max,
        "pdelta_status": status,
        "ad_factor": ad_factor,
        "traps": traps,
    }


# =============================================================================
# PILLAR 2: HEAT EXCHANGER FIV (TEMA / CONNORS) & BELL-DELAWARE
# =============================================================================

def verify_heat_exchanger_fiv_and_bell(
    d_o_m: float,
    d_i_m: float,
    pitch_p_m: float,
    layout: str,
    span_l_m: float,
    bc: str,
    e_mod_pa: float,
    rho_tube: float,
    rho_in: float,
    rho_shell: float,
    zeta_damping: float,
    k_connors: float,
    v_freestream_m_s: float,
    h_ideal_w_m2k: Optional[float] = None,
    j_factors: Optional[Tuple[float, float, float, float, float]] = None,
    claimed_fn_hz: Optional[float] = None,
    claimed_v_ratio: Optional[float] = None,
) -> Dict[str, object]:
    """
    TEMA / ASME App. N-1300 Connors fluidelastic instability + Chen/Pettigrew
    added mass + Bell-Delaware shell-side correction product.
    Guards m_e, f_n, and MDP separately because m_e cancels algebraically in V_crit!
    """
    if layout not in ("triangular", "square"):
        raise ValueError("layout must be 'triangular' or 'square'")
    if bc not in BEAM_EIGEN_CN:
        raise ValueError("bc must be 'pinned_pinned', 'fixed_pinned', or 'fixed_fixed'")
    if not (0.0 < d_i_m < d_o_m < pitch_p_m):
        raise ValueError("Must satisfy 0 < d_i < d_o < pitch_p")

    pr = pitch_p_m / d_o_m
    de_over_do = ((0.96 + 0.50 * pr) * pr) if layout == "triangular" else ((1.07 + 0.56 * pr) * pr)
    c_m = (de_over_do ** 2 + 1.0) / (de_over_do ** 2 - 1.0)

    m_tube = rho_tube * 0.25 * math.pi * (d_o_m ** 2 - d_i_m ** 2)
    m_int = rho_in * 0.25 * math.pi * (d_i_m ** 2)
    m_added = c_m * rho_shell * 0.25 * math.pi * (d_o_m ** 2)
    m_e = m_tube + m_int + m_added

    i_hollow = (math.pi / 64.0) * (d_o_m ** 4 - d_i_m ** 4)
    c_n = BEAM_EIGEN_CN[bc]
    f_n = (c_n / (2.0 * math.pi * (span_l_m ** 2))) * math.sqrt((e_mod_pa * i_hollow) / m_e)

    delta_log_dec = 2.0 * math.pi * zeta_damping
    mdp = (m_e * delta_log_dec) / (rho_shell * (d_o_m ** 2))
    v_crit = k_connors * f_n * d_o_m * math.sqrt(mdp)
    v_gap = v_freestream_m_s * (pitch_p_m / (pitch_p_m - d_o_m))
    v_ratio = v_gap / v_crit

    j_prod: Optional[float] = None
    h_shell: Optional[float] = None
    if j_factors is not None:
        j_prod = 1.0
        for jf in j_factors:
            j_prod *= jf
        if h_ideal_w_m2k is not None:
            h_shell = h_ideal_w_m2k * j_prod

    traps: List[str] = []
    if claimed_fn_hz is not None:
        fn_no_added = f_n * math.sqrt(m_e / (m_tube + m_int))
        if m_added / m_e > 0.05 and abs(claimed_fn_hz - fn_no_added) / fn_no_added < 0.02:
            traps.append("OMITTED_HYDRODYNAMIC_ADDED_MASS_TRAP")
        fn_solid = f_n * math.sqrt((d_o_m ** 4) / (d_o_m ** 4 - d_i_m ** 4))
        if abs(claimed_fn_hz - fn_solid) / fn_solid < 0.02:
            traps.append("SOLID_ROD_INERTIA_INSTEAD_OF_HOLLOW_TUBE_TRAP")
    if claimed_v_ratio is not None:
        ratio_freestream = v_freestream_m_s / v_crit
        if abs(claimed_v_ratio - ratio_freestream) / max(v_ratio, 1e-9) < 0.03:
            traps.append("USED_FREESTREAM_INSTEAD_OF_GAP_VELOCITY_TRAP")
        ratio_zeta_bug = v_ratio * math.sqrt(2.0 * math.pi)
        if abs(claimed_v_ratio - ratio_zeta_bug) / ratio_zeta_bug < 0.03:
            traps.append("PASSED_ZETA_INSTEAD_OF_LOG_DEC_DELTA_TRAP")

    return {
        "c_m": c_m,
        "m_tube_kg_m": m_tube,
        "m_internal_kg_m": m_int,
        "m_added_kg_m": m_added,
        "m_e_kg_m": m_e,
        "i_hollow_m4": i_hollow,
        "f_n_hz": f_n,
        "delta_log_dec": delta_log_dec,
        "mdp": mdp,
        "v_crit_m_s": v_crit,
        "v_gap_m_s": v_gap,
        "instability_ratio": v_ratio,
        "safe_lt_1": v_ratio < 1.0,
        "j_product": j_prod,
        "h_shell_w_m2k": h_shell,
        "traps": traps,
    }


# =============================================================================
# PILLAR 3: UCAGENT RISK CONTROL & FIXED-SEQUENCE LTT (arXiv:2612.48205)
# =============================================================================

def ucagent_step_uncertainties(
    answers: Sequence[str],
    confidences: Sequence[Optional[float]],
) -> Dict[str, float]:
    """
    arXiv:2612.48205 Sec. 3.1: u_disagreement, u_entropy, u_verbalised, and
    u_weighted (resolves unanimous-wrong entropy = 0 blind spot).
    """
    k = len(answers)
    if k == 0 or len(confidences) != k:
        raise ValueError("answers and confidences must be non-empty and equal length")

    counts = collections.Counter(answers)
    # Winning cluster: largest count, tie-break earliest sample
    first_idx: Dict[str, int] = {}
    for idx, ans in enumerate(answers):
        if ans not in first_idx:
            first_idx[ans] = idx
    winning = min(counts.keys(), key=lambda a: (-counts[a], first_idx[a]))

    probs = [cnt / k for cnt in counts.values()]
    u_dis = 1.0 - max(probs)
    u_ent = 0.0 if k == 1 else (-(sum(p * math.log(p) for p in probs if p > 0.0)) / math.log(k) + 0.0)

    present_c = [c for c in confidences if c is not None]
    u_verb = 1.0 - (sum(present_c) / len(present_c)) if present_c else 0.0
    win_c_sum = sum((1.0 if c is None else c) for ans, c in zip(answers, confidences) if ans == winning)
    u_weighted = 1.0 - (win_c_sum / k)

    return {
        "u_disagreement": u_dis,
        "u_entropy": u_ent,
        "u_verbalised": u_verb,
        "u_weighted": u_weighted,
    }


def ucagent_voi_gate_and_bayes(
    prior_survival_s_prev: float,
    g_downstream: float,
    w_i: float,
    eps_i: float,
    tau: float,
    action_deltas: Dict[str, float],
    action_costs: Dict[str, float],
    miss_rate_m: float = 0.0,
) -> Dict[str, object]:
    """
    arXiv:2612.48205 Sec. 3.2: propagated risk R_hat(proceed), multi-action
    VoI selector argmax(Delta_a - tau * c_a), and imperfect-reviewer Bayes update.
    """
    r_proceed = 1.0 - prior_survival_s_prev * (1.0 - w_i * eps_i) * g_downstream
    delta_h_exact = prior_survival_s_prev * g_downstream * w_i * eps_i
    delta_h_imp = delta_h_exact * (1.0 - miss_rate_m)

    e_cap = min(eps_i, 0.99)
    eps_posterior = (miss_rate_m * e_cap) / (miss_rate_m * e_cap + (1.0 - e_cap))

    best_action = "proceed"
    best_net = 0.0
    for act, delta_a in action_deltas.items():
        net = delta_a - tau * action_costs[act]
        if net > best_net:
            best_net = net
            best_action = act

    return {
        "r_proceed": r_proceed,
        "delta_h_exact": delta_h_exact,
        "delta_h_imperfect": delta_h_imp,
        "eps_posterior": eps_posterior,
        "selected_action": best_action,
        "best_net_voi": best_net,
    }


def ucagent_ltt_fixed_sequence(
    labels: Sequence[str],
    error_counts: Sequence[int],
    n_cal: int,
    alpha: float = 0.10,
    delta: float = 0.10,
) -> Dict[str, object]:
    """
    arXiv:2612.48205 Sec. 3.3: exact fixed-sequence Learn-then-Test calibration
    via one-sided binomial p-value Pr{Bin(n_cal, alpha) <= X_k} <= delta.
    Halts at first failure without skipping ahead.
    """
    if len(labels) != len(error_counts) or n_cal <= 0:
        raise ValueError("Invalid LTT inputs")

    def binom_cdf(x_k: int) -> float:
        return sum(
            math.comb(n_cal, j) * (alpha ** j) * ((1.0 - alpha) ** (n_cal - j))
            for j in range(x_k + 1)
        )

    selected: Optional[str] = None
    p_values: List[float] = []
    halted_at: Optional[str] = None
    for lbl, x_k in zip(labels, error_counts):
        pk = binom_cdf(x_k)
        p_values.append(pk)
        if pk <= delta:
            selected = lbl
        else:
            halted_at = lbl
            break

    return {
        "selected_setting": selected,
        "halted_at": halted_at,
        "p_values": p_values,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12 TESTS)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # 1. ASCE 7-22 BM1: 10-story Steel Special MRF (SI meters, k=1.4424, V=3159.30 kN)
    w10 = [5000.0] * 10
    h10 = [4.0 * i for i in range(1, 11)]
    s1 = verify_asce_7_22_seismic_elf(
        system="steel_mrf", story_weights_kn=w10, story_heights_m=h10,
        r_factor=8.0, c_d=5.5, i_e=1.0, s_ds=1.10, s_d1=0.70, s_1=0.75, t_l_s=8.0,
    )
    assert _approx(float(s1["t_a_s"]), 1.384798, 1e-4)
    assert _approx(float(s1["cs_governing"]), 0.063186, 1e-4)
    assert _approx(float(s1["v_base_kn"]), 3159.30, 0.2)
    assert _approx(float(s1["k_exp"]), 1.442399, 1e-4)
    assert _approx(float(s1["fx_kn"][-1]), 686.02, 0.2)

    # 2. ASCE 7-22 BM2 & S1 >= 0.6g strict floor + US C_t trap
    s2 = verify_asce_7_22_seismic_elf(
        system="concrete_mrf", story_weights_kn=[4000.0] * 5,
        story_heights_m=[3.5 * i for i in range(1, 6)],
        r_factor=8.0, c_d=5.5, i_e=1.25, s_ds=0.80, s_d1=0.30, s_1=0.25, t_l_s=12.0,
    )
    assert _approx(float(s2["t_a_s"]), 0.612520, 1e-4)
    assert _approx(float(s2["cs_governing"]), 0.076528, 1e-4)
    assert _approx(float(s2["v_base_kn"]), 1530.56, 0.2)

    s_floor = verify_asce_7_22_seismic_elf(
        system="steel_mrf", story_weights_kn=w10, story_heights_m=h10,
        r_factor=8.0, c_d=5.5, i_e=1.0, s_ds=1.00, s_d1=0.70, s_1=0.90, t_l_s=8.0,
        t_override_s=3.0, claimed_t_s=0.535557, claimed_cs=0.044,
    )
    assert _approx(float(s_floor["cs_governing"]), 0.056250, 1e-5)
    assert "US_CUSTOMARY_CT_WITH_METERS_TRAP" in s_floor["traps"]
    assert "OMITTED_S1_GE_0_6_FLOOR_TRAP" in s_floor["traps"]

    # 3. ASCE 7-22 Torsion A_x (exact & clamped) + P-Delta elastic/inelastic equivalence
    tp1 = verify_asce_7_22_torsion_and_pdelta(
        delta_max_mm=36.0, delta_avg_mm=20.0, p_x_kn=50000.0, v_x_kn=3159.30,
        h_sx_m=4.0, c_d=5.5, i_e=1.0, delta_inelastic_m=0.0825,
        claimed_ax=1.50, claimed_theta=0.010791,
    )
    assert _approx(float(tp1["ax_clamped"]), 2.25, 1e-5)
    assert _approx(float(tp1["theta"]), 0.059349, 1e-4)
    assert tp1["pdelta_status"] == "NEGLIGIBLE"
    assert "UNSQUARED_AX_TRAP" in tp1["traps"]
    assert "DOUBLE_DIVIDED_CD_ON_ELASTIC_DRIFT_TRAP" in tp1["traps"]

    # 4. ASCE 7-22 P-Delta AMPLIFY & REDESIGN regimes + A_x upper clamp 3.0
    tp_amp = verify_asce_7_22_torsion_and_pdelta(
        delta_max_mm=45.0, delta_avg_mm=20.0, p_x_kn=50000.0, v_x_kn=2500.0,
        h_sx_m=4.0, c_d=4.0, i_e=1.0, delta_inelastic_m=0.09,
    )
    assert _approx(float(tp_amp["ax_clamped"]), 3.0, 1e-6)
    assert _approx(float(tp_amp["theta"]), 0.1125, 1e-5)
    assert tp_amp["pdelta_status"] == "AMPLIFY" and _approx(float(tp_amp["ad_factor"]), 1.126761, 1e-4)

    tp_red = verify_asce_7_22_torsion_and_pdelta(
        delta_max_mm=24.0, delta_avg_mm=20.0, p_x_kn=50000.0, v_x_kn=2500.0,
        h_sx_m=4.0, c_d=5.5, i_e=1.0, delta_inelastic_m=0.15,
    )
    assert tp_red["pdelta_status"] == "REDESIGN"

    # 5. TEMA/Connors BM1: Liquid-shell 316L SS triangular bundle (added mass = 34.3%)
    hx1 = verify_heat_exchanger_fiv_and_bell(
        d_o_m=0.01905, d_i_m=0.01575, pitch_p_m=0.0238125, layout="triangular",
        span_l_m=1.0, bc="fixed_pinned", e_mod_pa=1.93e11,
        rho_tube=8000.0, rho_in=998.0, rho_shell=998.0,
        zeta_damping=0.015, k_connors=3.0, v_freestream_m_s=0.45,
        h_ideal_w_m2k=5200.0, j_factors=(0.98, 0.76, 0.85, 0.94, 1.00),
    )
    assert _approx(float(hx1["c_m"]), 1.683679, 1e-4)
    assert _approx(float(hx1["m_e_kg_m"]), 1.394926, 1e-4)
    assert _approx(float(hx1["f_n_hz"]), 53.5669, 1e-2)
    assert _approx(float(hx1["v_crit_m_s"]), 1.844437, 1e-3)
    assert _approx(float(hx1["instability_ratio"]), 1.219885, 1e-3)
    assert hx1["safe_lt_1"] is False
    assert _approx(float(hx1["h_shell_w_m2k"]), 3094.50, 0.5)

    # 6. TEMA/Connors BM2: Gas-shell carbon-steel square bundle
    hx2 = verify_heat_exchanger_fiv_and_bell(
        d_o_m=0.0254, d_i_m=0.02118, pitch_p_m=0.03175, layout="square",
        span_l_m=1.2, bc="pinned_pinned", e_mod_pa=2.00e11,
        rho_tube=7850.0, rho_in=998.0, rho_shell=0.834,
        zeta_damping=0.005, k_connors=3.3, v_freestream_m_s=3.5,
        h_ideal_w_m2k=180.0, j_factors=(1.02, 0.72, 0.80, 0.92, 1.00),
    )
    assert _approx(float(hx2["f_n_hz"]), 40.0710, 1e-2)
    assert _approx(float(hx2["v_crit_m_s"]), 32.0981, 0.05)
    assert _approx(float(hx2["instability_ratio"]), 0.545204, 1e-3)
    assert hx2["safe_lt_1"] is True
    assert _approx(float(hx2["h_shell_w_m2k"]), 97.29, 0.1)

    # 7. TEMA/Connors silent trap detection: omitted m_added & freestream instead of gap
    hx_t1 = verify_heat_exchanger_fiv_and_bell(
        d_o_m=0.01905, d_i_m=0.01575, pitch_p_m=0.0238125, layout="triangular",
        span_l_m=1.0, bc="fixed_pinned", e_mod_pa=1.93e11,
        rho_tube=8000.0, rho_in=998.0, rho_shell=998.0,
        zeta_damping=0.015, k_connors=3.0, v_freestream_m_s=0.45,
        claimed_fn_hz=66.103526, claimed_v_ratio=0.243977,
    )
    assert "OMITTED_HYDRODYNAMIC_ADDED_MASS_TRAP" in hx_t1["traps"]
    assert "USED_FREESTREAM_INSTEAD_OF_GAP_VELOCITY_TRAP" in hx_t1["traps"]

    # 8. TEMA/Connors silent trap detection: solid-rod inertia & zeta instead of delta
    hx_t2 = verify_heat_exchanger_fiv_and_bell(
        d_o_m=0.01905, d_i_m=0.01575, pitch_p_m=0.0238125, layout="triangular",
        span_l_m=1.0, bc="fixed_pinned", e_mod_pa=1.93e11,
        rho_tube=8000.0, rho_in=998.0, rho_shell=998.0,
        zeta_damping=0.015, k_connors=3.0, v_freestream_m_s=0.45,
        claimed_fn_hz=73.389127, claimed_v_ratio=3.057798,
    )
    assert "SOLID_ROD_INERTIA_INSTEAD_OF_HOLLOW_TUBE_TRAP" in hx_t2["traps"]
    assert "PASSED_ZETA_INSTEAD_OF_LOG_DEC_DELTA_TRAP" in hx_t2["traps"]

    # 9. ucagent (arXiv:2612.48205) Test 1: Unanimous low-confidence batch
    u1 = ucagent_step_uncertainties(["A"] * 5, [0.60, 0.55, 0.65, 0.50, None])
    assert u1["u_disagreement"] == 0.0 and u1["u_entropy"] == 0.0
    assert _approx(u1["u_verbalised"], 0.425, 1e-6)
    assert _approx(u1["u_weighted"], 0.34, 1e-6)

    # 10. ucagent Test 2: VoI gate selects local_check at tau=0.20, proceed at tau=1.50
    deltas = {"resample": 0.04, "local_check": 0.306, "handover": 0.541}
    costs = {"resample": 0.05, "local_check": 1.0, "handover": 10.0}
    v_low = ucagent_voi_gate_and_bayes(0.90, 0.85, 1.0, 0.40, 0.20, deltas, costs, miss_rate_m=0.20)
    assert _approx(float(v_low["r_proceed"]), 0.541, 1e-5)
    assert _approx(float(v_low["delta_h_exact"]), 0.306, 1e-5)
    assert _approx(float(v_low["delta_h_imperfect"]), 0.2448, 1e-5)
    assert _approx(float(v_low["eps_posterior"]), 0.117647, 1e-5)
    assert v_low["selected_action"] == "local_check"

    v_high = ucagent_voi_gate_and_bayes(0.90, 0.85, 1.0, 0.40, 1.50, deltas, costs, miss_rate_m=0.20)
    assert v_high["selected_action"] == "proceed"

    # 11. ucagent Test 3a: Fixed-sequence LTT MuSiQue boundary (n=200, alpha=0.10, delta=0.10 -> max 14 errs)
    ltt1 = ucagent_ltt_fixed_sequence(
        ["tau=0.05", "tau=0.15", "tau=0.30", "tau=0.50", "tau=0.80"],
        [6, 12, 14, 16, 11],
        n_cal=200, alpha=0.10, delta=0.10,
    )
    assert ltt1["selected_setting"] == "tau=0.30" and ltt1["halted_at"] == "tau=0.50"
    assert _approx(float(ltt1["p_values"][2]), 0.092946, 1e-4)

    # 12. ucagent Test 3b: First setting fails -> None, and Bayes prior cap eps=1.0 -> 0.951923
    ltt_fail = ucagent_ltt_fixed_sequence(["t1", "t2"], [20, 5], n_cal=200, alpha=0.10, delta=0.10)
    assert ltt_fail["selected_setting"] is None and ltt_fail["halted_at"] == "t1"
    v_cap = ucagent_voi_gate_and_bayes(0.0, 0.85, 1.0, 1.0, 0.20, deltas, costs, miss_rate_m=0.20)
    assert v_cap["delta_h_exact"] == 0.0 and _approx(float(v_cap["eps_posterior"]), 0.951923, 1e-5)

    print("wave182_seismic_fiv_ucagent_v10_169: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
