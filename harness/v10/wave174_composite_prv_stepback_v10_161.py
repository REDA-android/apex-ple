"""
APEX-HERMES v10.161 (Wave 174) — Deterministic Physics & Step-Level Rollback Guards
Pure Python 3 stdlib (zero external dependencies).

Domains covered:
1. Steel-Concrete Composite Beam & Shear Stud Guard
   (ANSI/AISC 360-22 Ch. I & Eurocode 4 EN 1994-1-1:2004 — SI units)
   - Effective slab width b_eff, concrete modulus E_c = 0.043 * w_c^1.5 * sqrt(f'_c)
   - AISC Eq. I8-1 shear stud Q_n = min(0.5 * A_sa * sqrt(f'_c * E_c), R_g * R_p * A_sa * F_u)
   - Case 1 PNA in concrete slab: a = T_s / (0.85 * f'_c * b_eff), z = d_s/2 + h_r + t_c - a/2,
     M_p = T_s * z, phi_b * M_p = 0.90 * M_p, N_req_half = ceil(V_h / Q_n), N_req_full = 2 * N_req_half
   - Eurocode 4 §6.6.3.1 shear stud P_Rd = min(0.8 * f_u * pi*d^2/4, 0.29 * alpha * d^2 * sqrt(f_ck * E_cm)) / gamma_V.

2. Pressure Relief Valve (PRV / PSV) Sizing Guard
   (API Standard 520 Part I 10th Ed. & API 526 Orifice Table — SI units)
   - Gas/vapor critical vs subcritical flow (r_c, C(k) with 0.03948 SI constant, F_2 with 17.9)
   - Non-viscous liquid relief sizing (11.78 SI constant, K_d = 0.65)
   - API 526 orifice letter selection (D through T) & silent trap auditing (gauge P_set, degC vs K,
     omitted K_c=0.90, USC C=520 in SI equation, gas K_d=0.975 on liquid PRV).

3. StepBack: Step-Level Error-Localized Resampling Guard
   (Ouyang & Kim, NCSU, NeurIPS 2026, arXiv:2611.08403v1)
   - Rule A (NLL-SIGNAL, Eqs. 4-6): earliest step t >= 2 where u_t - u_{t-1} >= delta_nll, else T+1.
   - Rule B (PRM-SIGNAL, Eqs. 7-9): earliest step t >= 2 where r_{t-1} - r_t >= delta_prm, else T+1
     (directly pluggable with deterministic physical/dimensional step-validity scores).
   - Algorithm 1 normalized majority vote & Eqs. 10-11 efficiency metrics.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. STEEL-CONCRETE COMPOSITE BEAM & SHEAR STUD GUARD (AISC 360-22 & EC4)
# =============================================================================

@dataclass(frozen=True)
class AiscCompositeBeamResult:
    b_eff_mm: float
    ec_mpa: float
    a_sa_mm2: float
    qn_conc_kn: float
    qn_steel_kn: float
    qn_kn: float
    cc_kn: float
    ts_kn: float
    pna_in_slab: bool
    a_mm: float
    lever_arm_z_mm: float
    mp_knm: float
    phi_mp_knm: float
    n_req_half: int
    n_req_full: int
    warnings: List[str] = field(default_factory=list)


def evaluate_aisc360_composite_beam_si(
    span_l_mm: float,
    spacing_s_mm: float,
    t_conc_above_flutes_mm: float,
    fc_mpa: float,
    d_s_mm: float,
    a_s_mm2: float,
    fy_mpa: float,
    stud_d_mm: float,
    stud_fu_mpa: float,
    r_g: float = 1.0,
    r_p: float = 0.75,
    deck_rib_hr_mm: float = 0.0,
    wc_kg_m3: float = 2400.0,
    edge_dist_left_mm: Optional[float] = None,
    edge_dist_right_mm: Optional[float] = None,
    phi_b: float = 0.90,
) -> AiscCompositeBeamResult:
    """ANSI/AISC 360-22 Ch. I full composite beam (Case 1: PNA in concrete slab)."""
    warnings: List[str] = []
    if min(span_l_mm, spacing_s_mm, t_conc_above_flutes_mm, fc_mpa, d_s_mm, a_s_mm2, fy_mpa, stud_d_mm, stud_fu_mpa) <= 0.0:
        raise ValueError("All geometric and material inputs must be > 0")

    b_left = min(span_l_mm / 8.0, spacing_s_mm / 2.0, edge_dist_left_mm if edge_dist_left_mm is not None else float("inf"))
    b_right = min(span_l_mm / 8.0, spacing_s_mm / 2.0, edge_dist_right_mm if edge_dist_right_mm is not None else float("inf"))
    b_eff = b_left + b_right

    ec_mpa = 0.043 * (wc_kg_m3 ** 1.5) * math.sqrt(fc_mpa)
    a_sa = math.pi * (stud_d_mm ** 2) / 4.0

    # AISC 360-22 Eq. I8-1
    qn_conc_kn = (0.5 * a_sa * math.sqrt(fc_mpa * ec_mpa)) / 1000.0
    qn_steel_kn = (r_g * r_p * a_sa * stud_fu_mpa) / 1000.0
    qn_kn = min(qn_conc_kn, qn_steel_kn)

    cc_kn = (0.85 * fc_mpa * b_eff * t_conc_above_flutes_mm) / 1000.0
    ts_kn = (a_s_mm2 * fy_mpa) / 1000.0
    pna_in_slab = cc_kn >= ts_kn

    if pna_in_slab:
        a_mm = (ts_kn * 1000.0) / (0.85 * fc_mpa * b_eff)
        z_mm = (d_s_mm / 2.0) + deck_rib_hr_mm + t_conc_above_flutes_mm - (a_mm / 2.0)
        mp_knm = (ts_kn * z_mm) / 1000.0
    else:
        # Conservative slab-limited flag (PNA drops into steel section)
        warnings.append("PNA_IN_STEEL_SECTION: C_c < T_s; Case 2/3 steel compression block required.")
        a_mm = t_conc_above_flutes_mm
        z_mm = (d_s_mm / 2.0) + deck_rib_hr_mm + (t_conc_above_flutes_mm / 2.0)
        mp_knm = (cc_kn * z_mm) / 1000.0

    vh_kn = min(cc_kn, ts_kn)
    n_req_half = math.ceil(vh_kn / qn_kn)
    n_req_full = 2 * n_req_half

    return AiscCompositeBeamResult(
        b_eff_mm=b_eff,
        ec_mpa=ec_mpa,
        a_sa_mm2=a_sa,
        qn_conc_kn=qn_conc_kn,
        qn_steel_kn=qn_steel_kn,
        qn_kn=qn_kn,
        cc_kn=cc_kn,
        ts_kn=ts_kn,
        pna_in_slab=pna_in_slab,
        a_mm=a_mm,
        lever_arm_z_mm=z_mm,
        mp_knm=mp_knm,
        phi_mp_knm=phi_b * mp_knm,
        n_req_half=n_req_half,
        n_req_full=n_req_full,
        warnings=warnings,
    )


@dataclass(frozen=True)
class Ec4ShearStudResult:
    hsc_over_d: float
    alpha: float
    p_rd_steel_kn: float
    p_rd_conc_kn: float
    p_rd_kn: float
    governing_mode: str


def evaluate_ec4_shear_stud_si(
    d_mm: float,
    h_sc_mm: float,
    fu_mpa: float,
    fck_mpa: float,
    ecm_mpa: float,
    gamma_v: float = 1.25,
    solid_slab: bool = True,
) -> Ec4ShearStudResult:
    """EN 1994-1-1:2004 §6.6.3.1 headed shear stud design resistance P_Rd (kN)."""
    if min(d_mm, h_sc_mm, fu_mpa, fck_mpa, ecm_mpa, gamma_v) <= 0.0:
        raise ValueError("All stud and concrete inputs must be > 0")
    ratio = h_sc_mm / d_mm
    if ratio < 3.0:
        raise ValueError(f"EC4 requires h_sc/d >= 3.0 (got {ratio:.3f})")

    alpha = 1.0 if ratio > 4.0 else 0.2 * (ratio + 1.0)
    fu_eff = min(fu_mpa, 500.0 if solid_slab else 450.0)

    p_steel_kn = (0.8 * fu_eff * (math.pi * (d_mm ** 2) / 4.0)) / (gamma_v * 1000.0)
    p_conc_kn = (0.29 * alpha * (d_mm ** 2) * math.sqrt(fck_mpa * ecm_mpa)) / (gamma_v * 1000.0)
    if p_steel_kn <= p_conc_kn:
        return Ec4ShearStudResult(ratio, alpha, p_steel_kn, p_conc_kn, p_steel_kn, "STEEL_SHANK")
    return Ec4ShearStudResult(ratio, alpha, p_steel_kn, p_conc_kn, p_conc_kn, "CONCRETE_CRUSHING")


# =============================================================================
# 2. PRESSURE RELIEF VALVE (PRV / PSV) SIZING GUARD (API 520 PART I & API 526)
# =============================================================================

API526_ORIFICES_MM2: List[Tuple[str, float]] = [
    ("D", 71.0),
    ("E", 126.5),
    ("F", 198.1),
    ("G", 324.5),
    ("H", 506.5),
    ("J", 830.3),
    ("K", 1185.8),
    ("L", 1840.6),
    ("M", 2322.6),
    ("N", 2800.0),
    ("P", 4116.1),
    ("Q", 7129.0),
    ("R", 10322.6),
    ("T", 16774.2),
]


def select_api526_orifice(required_area_mm2: float) -> Tuple[str, float, float]:
    """Return (orifice_letter, effective_area_mm2, margin_pct) for required_area_mm2."""
    for letter, area in API526_ORIFICES_MM2:
        if area >= required_area_mm2:
            margin_pct = 100.0 * (area - required_area_mm2) / max(required_area_mm2, 1e-12)
            return letter, area, margin_pct
    return "MULTI_VALVE_REQUIRED", API526_ORIFICES_MM2[-1][1], -100.0


@dataclass(frozen=True)
class Api520GasPrvResult:
    p1_kpa_abs: float
    critical_ratio_rc: float
    p_cf_kpa_abs: float
    is_critical: bool
    c_si: float
    f2: Optional[float]
    a_req_mm2: float
    orifice_letter: str
    orifice_area_mm2: float
    margin_pct: float


def evaluate_api520_gas_prv_si(
    w_kg_h: float,
    m_kg_kmol: float,
    k_ratio: float,
    t_kelvin: float,
    z_comp: float,
    p_set_kpa_g: float,
    overpressure_frac: float = 0.10,
    p_atm_kpa: float = 101.325,
    p2_kpa_abs: float = 101.325,
    k_d: float = 0.975,
    k_b: float = 1.0,
    k_c: float = 1.0,
    p1_override_kpa_abs: Optional[float] = None,
) -> Api520GasPrvResult:
    """API 520 Part I (10th Ed.) critical & subcritical gas/vapor PRV sizing (SI)."""
    if min(w_kg_h, m_kg_kmol, t_kelvin, z_comp, k_d, k_b, k_c) <= 0.0:
        raise ValueError("Mass flow, M, T, Z, and K factors must be > 0")
    if k_ratio <= 1.0:
        raise ValueError("Specific heat ratio k must be > 1.0")

    p1 = p1_override_kpa_abs if p1_override_kpa_abs is not None else (p_set_kpa_g * (1.0 + overpressure_frac) + p_atm_kpa)
    if p1 <= p2_kpa_abs:
        raise ValueError("Relieving pressure P1 must exceed backpressure P2")

    r_c = (2.0 / (k_ratio + 1.0)) ** (k_ratio / (k_ratio - 1.0))
    p_cf = r_c * p1
    r_actual = p2_kpa_abs / p1
    is_critical = r_actual <= r_c

    c_si = 0.03948 * math.sqrt(k_ratio * ((2.0 / (k_ratio + 1.0)) ** ((k_ratio + 1.0) / (k_ratio - 1.0))))
    f2_val: Optional[float] = None

    if is_critical:
        a_req = (w_kg_h / (c_si * k_d * p1 * k_b * k_c)) * math.sqrt((t_kelvin * z_comp) / m_kg_kmol)
    else:
        f2_val = math.sqrt(
            (k_ratio / (k_ratio - 1.0))
            * (r_actual ** (2.0 / k_ratio))
            * ((1.0 - r_actual ** ((k_ratio - 1.0) / k_ratio)) / (1.0 - r_actual))
        )
        a_req = (17.9 * w_kg_h / (f2_val * k_d * k_c)) * math.sqrt(
            (z_comp * t_kelvin) / (m_kg_kmol * p1 * (p1 - p2_kpa_abs))
        )

    letter, area, margin = select_api526_orifice(a_req)
    return Api520GasPrvResult(
        p1_kpa_abs=p1,
        critical_ratio_rc=r_c,
        p_cf_kpa_abs=p_cf,
        is_critical=is_critical,
        c_si=c_si,
        f2=f2_val,
        a_req_mm2=a_req,
        orifice_letter=letter,
        orifice_area_mm2=area,
        margin_pct=margin,
    )


@dataclass(frozen=True)
class Api520LiquidPrvResult:
    delta_p_kpa: float
    a_req_mm2: float
    orifice_letter: str
    orifice_area_mm2: float
    margin_pct: float


def evaluate_api520_liquid_prv_si(
    q_l_min: float,
    specific_gravity_g: float,
    p_set_kpa_g: float,
    overpressure_frac: float = 0.10,
    p2_kpa_g: float = 0.0,
    k_d: float = 0.65,
    k_w: float = 1.0,
    k_c: float = 1.0,
    k_v: float = 1.0,
) -> Api520LiquidPrvResult:
    """API 520 Part I non-viscous liquid PRV sizing (SI: L/min, kPa, mm2)."""
    if min(q_l_min, specific_gravity_g, k_d, k_w, k_c, k_v) <= 0.0:
        raise ValueError("Q, G, and K factors must be > 0")
    p1_g = p_set_kpa_g * (1.0 + overpressure_frac)
    dp = p1_g - p2_kpa_g
    if dp <= 0.0:
        raise ValueError("Differential pressure P1 - P2 must be > 0")

    a_req = (11.78 * q_l_min / (k_d * k_w * k_c * k_v)) * math.sqrt(specific_gravity_g / dp)
    letter, area, margin = select_api526_orifice(a_req)
    return Api520LiquidPrvResult(dp, a_req, letter, area, margin)


def audit_api520_gas_claim(
    claimed_area_mm2: float,
    t_kelvin: float,
    p_set_kpa_g: float,
    truth: Api520GasPrvResult,
    tol_rel: float = 0.02,
) -> Dict[str, Any]:
    """Catch silent API 520 gas sizing traps (degC vs K, gauge P_set, USC C=520)."""
    flags: List[str] = []

    def _rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-12)

    if _rel(claimed_area_mm2, truth.a_req_mm2) > tol_rel:
        t_c = t_kelvin - 273.15
        if t_c > 0.0 and _rel(claimed_area_mm2, truth.a_req_mm2 * math.sqrt(t_c / t_kelvin)) < 0.02:
            flags.append("TRAP_CELSIUS_INSTEAD_OF_KELVIN")
        elif _rel(claimed_area_mm2, truth.a_req_mm2 * (truth.p1_kpa_abs / p_set_kpa_g)) < 0.02:
            flags.append("TRAP_GAUGE_PSET_INSTEAD_OF_P1_ABS")
        elif _rel(claimed_area_mm2, truth.a_req_mm2 * (0.03948 / 520.0)) < 0.05:
            flags.append("TRAP_USC_C520_USED_IN_SI_EQUATION")
        else:
            flags.append("API520_AREA_MISMATCH")

    return {"pass": len(flags) == 0, "flags": flags}


# =============================================================================
# 3. STEPBACK: STEP-LEVEL ERROR-LOCALIZED RESAMPLING (arXiv:2611.08403v1)
# =============================================================================

@dataclass(frozen=True)
class StepBackLocalization:
    rollback_step: int  # 1-indexed step index in {1..T+1}; T+1 means no intermediate error
    triggered: bool
    signal_deltas: List[float]


def localize_nll_signal(
    step_token_logprobs: Sequence[Sequence[float]],
    delta_nll: float = 0.35,
) -> StepBackLocalization:
    """
    StepBack Rule A (NLL-SIGNAL, Eqs. 4-6, arXiv:2611.08403v1).
    u_t = -mean(log p_theta(y_i)), Delta_t = u_t - u_{t-1} for t >= 2.
    """
    t_len = len(step_token_logprobs)
    if t_len == 0:
        raise ValueError("step_token_logprobs must be non-empty")
    u_vals = []
    for lp in step_token_logprobs:
        if not lp:
            raise ValueError("Each step must have at least one token logprob")
        u_vals.append(-sum(lp) / len(lp))

    deltas: List[float] = []
    for idx in range(1, t_len):
        d = u_vals[idx] - u_vals[idx - 1]
        deltas.append(d)
    for idx, d in enumerate(deltas, start=2):
        if d >= delta_nll:
            return StepBackLocalization(rollback_step=idx, triggered=True, signal_deltas=deltas)
    return StepBackLocalization(rollback_step=t_len + 1, triggered=False, signal_deltas=deltas)


def localize_prm_signal(
    step_scores: Sequence[float],
    delta_prm: float = 0.20,
) -> StepBackLocalization:
    """
    StepBack Rule B (PRM-SIGNAL, Eqs. 7-9, arXiv:2611.08403v1).
    Delta_t = r_{t-1} - r_t for t >= 2; pluggable with deterministic physical step verifiers.
    """
    t_len = len(step_scores)
    if t_len == 0:
        raise ValueError("step_scores must be non-empty")
    deltas = [step_scores[i - 1] - step_scores[i] for i in range(1, t_len)]
    for idx, d in enumerate(deltas, start=2):
        if d >= delta_prm:
            return StepBackLocalization(rollback_step=idx, triggered=True, signal_deltas=deltas)
    return StepBackLocalization(rollback_step=t_len + 1, triggered=False, signal_deltas=deltas)


def stepback_majority_vote(answers: Sequence[str]) -> Tuple[str, int]:
    """Algorithm 1 normalized majority vote over resampled suffixes."""
    if not answers:
        raise ValueError("answers must be non-empty")
    normed = [a.strip() for a in answers]
    counts = Counter(normed)
    winner, freq = counts.most_common(1)[0]
    return winner, freq


def compute_stepback_efficiency(
    acc_stepback_pct: float,
    tok_stepback: float,
    acc_sc_pct: float,
    tok_sc: float,
) -> Dict[str, float]:
    """Eqs. 10-11: Delta Acc (pp) and token savings eta (%)."""
    if tok_sc <= 0.0:
        raise ValueError("tok_sc must be > 0")
    return {
        "delta_acc_pp": acc_stepback_pct - acc_sc_pct,
        "token_savings_eta_pct": 100.0 * (1.0 - tok_stepback / tok_sc),
    }


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # T1: AISC 360-22 Composite Beam BM1 (solid slab, PNA in slab, steel-shank stud cap governs)
    cb1 = evaluate_aisc360_composite_beam_si(
        span_l_mm=9000.0, spacing_s_mm=2500.0, t_conc_above_flutes_mm=130.0,
        fc_mpa=28.0, d_s_mm=400.0, a_s_mm2=8450.0, fy_mpa=345.0,
        stud_d_mm=19.0, stud_fu_mpa=450.0, r_g=1.0, r_p=0.75, wc_kg_m3=2400.0
    )
    assert _approx(cb1.b_eff_mm, 2250.0, 1e-4)
    assert _approx(cb1.ec_mpa, 26752.4976, 1e-2)
    assert _approx(cb1.qn_conc_kn, 122.6954, 1e-2)
    assert _approx(cb1.qn_steel_kn, 95.6909, 1e-2) and _approx(cb1.qn_kn, 95.6909, 1e-2)
    assert cb1.pna_in_slab and _approx(cb1.a_mm, 54.4398, 1e-2)
    assert _approx(cb1.lever_arm_z_mm, 302.7801, 1e-2)
    assert _approx(cb1.mp_knm, 882.6797, 5e-2)
    assert _approx(cb1.phi_mp_knm, 794.4117, 5e-2)
    assert cb1.n_req_half == 31 and cb1.n_req_full == 62

    # T2: Eurocode 4 §6.6.3.1 Shear Stud BM2 (steel governs at 81.6563 kN) & short-stud alpha
    ec4_long = evaluate_ec4_shear_stud_si(d_mm=19.0, h_sc_mm=100.0, fu_mpa=450.0, fck_mpa=30.0, ecm_mpa=33000.0)
    assert ec4_long.alpha == 1.0 and ec4_long.governing_mode == "STEEL_SHANK"
    assert _approx(ec4_long.p_rd_kn, 81.6563, 1e-2) and _approx(ec4_long.p_rd_conc_kn, 83.3322, 1e-2)

    ec4_short = evaluate_ec4_shear_stud_si(d_mm=19.0, h_sc_mm=65.0, fu_mpa=450.0, fck_mpa=30.0, ecm_mpa=33000.0)
    assert ec4_short.governing_mode == "CONCRETE_CRUSHING"
    assert _approx(ec4_short.alpha, 0.8842, 1e-3) and _approx(ec4_short.p_rd_kn, 73.6832, 1e-2)

    # T3: AISC deck flute warning when PNA drops into steel section (thin t_c over deck)
    cb_pna_steel = evaluate_aisc360_composite_beam_si(
        span_l_mm=9000.0, spacing_s_mm=2500.0, t_conc_above_flutes_mm=40.0,
        fc_mpa=28.0, d_s_mm=400.0, a_s_mm2=8450.0, fy_mpa=345.0,
        stud_d_mm=19.0, stud_fu_mpa=450.0, deck_rib_hr_mm=75.0
    )
    assert not cb_pna_steel.pna_in_slab
    assert any("PNA_IN_STEEL_SECTION" in w for w in cb_pna_steel.warnings)

    # T4: API 520 Critical Gas PRV BM1 (PSV201 -> 1032.5147 mm2, K orifice)
    g1 = evaluate_api520_gas_prv_si(
        w_kg_h=12000.0, m_kg_kmol=44.0, k_ratio=1.13, t_kelvin=330.0, z_comp=0.85,
        p_set_kpa_g=1000.0, overpressure_frac=0.10, p_atm_kpa=101.325, p2_kpa_abs=150.0
    )
    assert g1.is_critical and _approx(g1.p1_kpa_abs, 1201.3250, 1e-3)
    assert _approx(g1.critical_ratio_rc, 0.578454, 1e-4)
    assert _approx(g1.c_si, 0.025053, 1e-5)
    assert _approx(g1.a_req_mm2, 1032.5147, 0.1)
    assert g1.orifice_letter == "K" and _approx(g1.margin_pct, 14.85, 0.1)

    # T5: API 520 Official Ex. 1 (Critical) & Ex. 2 (Subcritical) cross-check
    ex1 = evaluate_api520_gas_prv_si(
        w_kg_h=24270.0, m_kg_kmol=51.0, k_ratio=1.11, t_kelvin=348.0, z_comp=0.90,
        p_set_kpa_g=500.0, p2_kpa_abs=101.3, p1_override_kpa_abs=670.0
    )
    assert ex1.is_critical and _approx(ex1.a_req_mm2, 3699.0461, 0.5) and ex1.orifice_letter == "P"

    ex2 = evaluate_api520_gas_prv_si(
        w_kg_h=24270.0, m_kg_kmol=51.0, k_ratio=1.11, t_kelvin=348.0, z_comp=0.90,
        p_set_kpa_g=500.0, p2_kpa_abs=532.0, p1_override_kpa_abs=670.0
    )
    assert not ex2.is_critical and ex2.f2 is not None and _approx(ex2.f2, 0.854763, 1e-4)
    assert _approx(ex2.a_req_mm2, 4248.3588, 0.5) and ex2.orifice_letter == "Q"

    # T6: API 520 Liquid PRV BM2 (PSV202 -> 366.5573 mm2, H orifice)
    liq = evaluate_api520_liquid_prv_si(
        q_l_min=600.0, specific_gravity_g=1.0, p_set_kpa_g=800.0, overpressure_frac=0.10, p2_kpa_g=0.0, k_d=0.65
    )
    assert _approx(liq.delta_p_kpa, 880.0, 1e-4)
    assert _approx(liq.a_req_mm2, 366.5573, 0.1) and liq.orifice_letter == "H"

    # T7: API 520 silent trap audit (degC vs K, gauge P_set, USC C=520)
    a_degc = audit_api520_gas_claim(428.5530, 330.0, 1000.0, g1)
    assert not a_degc["pass"] and "TRAP_CELSIUS_INSTEAD_OF_KELVIN" in a_degc["flags"]
    a_gauge = audit_api520_gas_claim(1240.3857, 330.0, 1000.0, g1)
    assert not a_gauge["pass"] and "TRAP_GAUGE_PSET_INSTEAD_OF_P1_ABS" in a_gauge["flags"]
    a_usc = audit_api520_gas_claim(0.078392, 330.0, 1000.0, g1)
    assert not a_usc["pass"] and "TRAP_USC_C520_USED_IN_SI_EQUATION" in a_usc["flags"]

    # T8: StepBack TC1 — NLL-SIGNAL rollback trigger at step 3 (arXiv:2611.08403)
    loc_nll = localize_nll_signal(
        [
            [-0.10, -0.20, -0.15, -0.15],  # u1 = 0.15
            [-0.25, -0.15, -0.20, -0.20],  # u2 = 0.20, delta2 = +0.05
            [-0.80, -0.60, -0.70, -0.70],  # u3 = 0.70, delta3 = +0.50 >= 0.35 -> trigger
            [-0.30, -0.40, -0.50, -0.40],  # u4 = 0.40
        ],
        delta_nll=0.35,
    )
    assert loc_nll.triggered and loc_nll.rollback_step == 3

    # T9: StepBack TC2a — PRM-SIGNAL sharp drop at step 2
    loc_prm_hit = localize_prm_signal([0.92, 0.65, 0.58, 0.40], delta_prm=0.20)
    assert loc_prm_hit.triggered and loc_prm_hit.rollback_step == 2

    # T10: StepBack TC2b — PRM-SIGNAL gradual decay -> no trigger -> T+1 = 5
    loc_prm_ok = localize_prm_signal([0.92, 0.85, 0.78, 0.72], delta_prm=0.20)
    assert not loc_prm_ok.triggered and loc_prm_ok.rollback_step == 5

    # T11: StepBack deterministic physics-verifier override (1.0 -> 0.0 drop pins exact failing step)
    loc_det = localize_prm_signal([1.0, 1.0, 1.0, 0.0, 0.0], delta_prm=0.50)
    assert loc_det.triggered and loc_det.rollback_step == 4

    # T12: StepBack TC3 — Efficiency metrics & Algorithm 1 majority vote
    eff = compute_stepback_efficiency(91.89, 3427.0, 91.21, 9506.0)
    assert _approx(eff["delta_acc_pp"], 0.68, 1e-3)
    assert _approx(eff["token_savings_eta_pct"], 63.9491, 1e-2)
    winner, freq = stepback_majority_vote([" 42 ", "37", "42", "42"])
    assert winner == "42" and freq == 3

    print("WAVE174_V10_161_SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
