"""APEX-HERMES v10.165 (Wave 178) — Deterministic Engineering & Adaptive Sampling Guards.

Pure Python 3 stdlib module implementing three verified non-Kaggle guards:
1. API Std 650 Welded Atmospheric Storage Tanks Guard (§5.6.1.1, §5.6.3, §5.9.7):
   - 1-Foot Method shell thickness (design t_d, hydrotest t_t with G=1.0 & CA=0, min nominal t_min)
   - D <= 61 m validity gate (VDP required above 61 m)
   - Wind buckling max unstiffened height H1 (km/h gust speed) & transformed height h_tr
2. Reverse Osmosis (RO) Desalination & SEC Guard (Van 't Hoff / FilmTec / Isobaric PX ERD):
   - Van 't Hoff osmotic pressure (ideal & non-ideal osmotic coefficient phi)
   - Mass balance brine salinity C_c, element CPF = exp(0.7 * Y_el), membrane NDP
   - Specific Energy Consumption (SEC) without ERD, lumped PX ERD, and exact split HP + booster pump
3. First-to-Repeat (F2R_m) Adaptive Majority Voting Guard (arXiv:2612.08857, Alon et al., Dec 2026):
   - Online F2R_m stopping rule with unparseable-rollout handling & hard budget cap plurality fallback
   - Theorem 1 closed-form agreement lower bounds, Theorem 2 Wald-adjusted expected cost upper bound,
     Proposition 1 geometric tail bound, and Poissonized exact E[T_m] / q_i quadrature
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. API 650 WELDED ATMOSPHERIC STORAGE TANKS GUARD
# =============================================================================

@dataclass(frozen=True)
class API650CourseResult:
    t_design_mm: float
    t_hydrotest_mm: float
    t_min_nominal_mm: float
    t_required_mm: float
    governing: str  # "design", "hydrotest", or "min_nominal"


@dataclass(frozen=True)
class API650WindBucklingResult:
    h_transformed_courses_m: Tuple[float, ...]
    total_h_transformed_m: float
    h1_max_unstiffened_m: float
    intermediate_wind_girder_required: bool
    h1_mps_unit_trap_m: float


def api650_min_nominal_thickness_mm(diameter_m: float) -> float:
    """API 650 §5.6.1.1 minimum nominal shell plate thickness [mm]."""
    if diameter_m <= 0.0:
        raise ValueError("diameter_m must be > 0")
    if diameter_m < 15.0:
        return 5.0
    if diameter_m < 36.0:
        return 6.0
    if diameter_m <= 60.0:
        return 8.0
    return 10.0


def evaluate_api650_1foot_course(
    diameter_m: float,
    liquid_level_h_m: float,
    specific_gravity_g: float,
    s_d_mpa: float,
    s_t_mpa: float,
    ca_mm: float = 0.0,
) -> API650CourseResult:
    """API 650 §5.6.3 1-Foot Method shell course thickness [mm] (valid for D <= 61 m)."""
    if diameter_m <= 0.0 or liquid_level_h_m <= 0.3 or specific_gravity_g <= 0.0:
        raise ValueError("Invalid diameter_m, liquid_level_h_m (>0.3), or specific_gravity_g")
    if s_d_mpa <= 0.0 or s_t_mpa <= 0.0 or ca_mm < 0.0:
        raise ValueError("Allowable stresses must be > 0 and ca_mm >= 0")
    if diameter_m > 61.0:
        raise ValueError(f"API 650 1-foot method invalid for D={diameter_m:.2f} m > 61 m (use Section 5.6.4 VDP)")

    t_d = (4.9 * diameter_m * (liquid_level_h_m - 0.3) * specific_gravity_g) / s_d_mpa + ca_mm
    # Hydrostatic test always uses water (G = 1.0) and zero corrosion allowance (CA = 0)
    t_t = (4.9 * diameter_m * (liquid_level_h_m - 0.3)) / s_t_mpa
    t_min = api650_min_nominal_thickness_mm(diameter_m)
    t_req = max(t_d, t_t, t_min)

    if t_req == t_d and t_d >= t_t and t_d >= t_min:
        gov = "design"
    elif t_req == t_t and t_t >= t_min:
        gov = "hydrotest"
    else:
        gov = "min_nominal"

    return API650CourseResult(
        t_design_mm=t_d,
        t_hydrotest_mm=t_t,
        t_min_nominal_mm=t_min,
        t_required_mm=t_req,
        governing=gov,
    )


def evaluate_api650_wind_buckling(
    diameter_m: float,
    course_heights_m: Sequence[float],
    course_thicknesses_mm: Sequence[float],
    wind_speed_kmh: float,
) -> API650WindBucklingResult:
    """API 650 §5.9.7.1 max unstiffened height H1 & §5.9.7.2 transformed height H_tr."""
    if diameter_m <= 0.0 or wind_speed_kmh <= 0.0:
        raise ValueError("diameter_m and wind_speed_kmh must be > 0")
    if not course_heights_m or len(course_heights_m) != len(course_thicknesses_mm):
        raise ValueError("course_heights_m and course_thicknesses_mm must be non-empty and equal length")
    if any(h <= 0.0 for h in course_heights_m) or any(t <= 0.0 for t in course_thicknesses_mm):
        raise ValueError("Course heights and thicknesses must be > 0")

    t_top = course_thicknesses_mm[-1]
    h_tr_list = [h * math.sqrt((t_top / t_act) ** 5) for h, t_act in zip(course_heights_m, course_thicknesses_mm)]
    total_h_tr = sum(h_tr_list)
    h1 = 9.47 * t_top * math.sqrt((t_top / diameter_m) ** 3) * ((190.0 / wind_speed_kmh) ** 2)
    # Classic 12.96x silent LLM trap if wind speed is passed in m/s instead of km/h
    h1_mps_trap = 9.47 * t_top * math.sqrt((t_top / diameter_m) ** 3) * ((190.0 / (wind_speed_kmh / 3.6)) ** 2)

    return API650WindBucklingResult(
        h_transformed_courses_m=tuple(h_tr_list),
        total_h_transformed_m=total_h_tr,
        h1_max_unstiffened_m=h1,
        intermediate_wind_girder_required=(total_h_tr > h1),
        h1_mps_unit_trap_m=h1_mps_trap,
    )


def audit_api650_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    rel_tol: float = 0.02,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit an API 650 storage tank claim and flag silent LLM unit/code traps."""
    flags: List[str] = []
    rel_err = (claimed_value - reference_value) / max(abs(reference_value), 1e-12)

    if extra_context:
        if "usc_2_6_ref" in extra_context and abs(claimed_value - extra_context["usc_2_6_ref"]) / max(
            abs(extra_context["usc_2_6_ref"]), 1e-12
        ) < 0.03:
            flags.append("API650_USC_2_6_CONSTANT_IN_SI_TRAP")
        if "h1_mps_trap" in extra_context and abs(claimed_value - extra_context["h1_mps_trap"]) / max(
            abs(extra_context["h1_mps_trap"]), 1e-12
        ) < 0.03:
            flags.append("API650_WIND_SPEED_MPS_INSTEAD_OF_KMH_12_96X_TRAP")
        if "hydrotest_wrong_g_ref" in extra_context and abs(claimed_value - extra_context["hydrotest_wrong_g_ref"]) / max(
            abs(extra_context["hydrotest_wrong_g_ref"]), 1e-12
        ) < 0.03:
            flags.append("API650_HYDROTEST_USED_G_BELOW_1_TRAP")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append(f"API650_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 2. REVERSE OSMOSIS (RO) MEMBRANE DESALINATION & SEC GUARD
# =============================================================================

R_GAS_CODATA = 8.314462618  # J/(mol*K)
M_NACL_G_MOL = 58.44


@dataclass(frozen=True)
class ROTrainHydraulicsResult:
    c_conc_g_l: float
    c_perm_g_l: float
    pi_feed_bar: float
    pi_conc_bar: float
    pi_avg_bar: float
    cpf_element: float
    pi_membrane_bar: float
    ndp_bar: float
    ndp_no_cpf_bar: float
    ndp_feed_only_bar: float


@dataclass(frozen=True)
class ROSECResult:
    sec_no_erd_kwh_m3: float
    sec_erd_lumped_kwh_m3: Optional[float]
    sec_erd_split_kwh_m3: Optional[float]
    sec_missing_1_over_y_trap_kwh_m3: float
    erd_savings_pct: Optional[float]


def evaluate_van_t_hoff_osmotic_bar(
    conc_g_l: float,
    temp_c: float = 25.0,
    molar_mass_g_mol: float = M_NACL_G_MOL,
    van_t_hoff_i: float = 2.0,
    osmotic_coeff_phi: float = 1.0,
) -> float:
    """Van 't Hoff osmotic pressure in bar (1 bar = 1e5 Pa)."""
    if conc_g_l < 0.0 or molar_mass_g_mol <= 0.0 or van_t_hoff_i <= 0.0 or osmotic_coeff_phi <= 0.0:
        raise ValueError("Invalid concentration, molar mass, i, or phi")
    temp_k = temp_c + 273.15
    if temp_k <= 0.0:
        raise ValueError("Absolute temperature must be > 0 K")
    molarity_mol_m3 = (conc_g_l / molar_mass_g_mol) * 1000.0
    pi_pa = osmotic_coeff_phi * van_t_hoff_i * molarity_mol_m3 * R_GAS_CODATA * temp_k
    return pi_pa / 1e5


def evaluate_ro_train_hydraulics(
    c_feed_g_l: float,
    recovery_y: float,
    salt_rejection: float,
    p_feed_bar: float,
    dp_drop_bar: float = 2.0,
    p_perm_bar: float = 0.5,
    temp_c: float = 25.0,
    phi_feed: float = 0.924,
    phi_conc: float = 0.924,
    element_recovery_y_el: float = 0.12,
) -> ROTrainHydraulicsResult:
    """RO mass balance, element CPF = exp(0.7 * Y_el), and net driving pressure (NDP)."""
    if c_feed_g_l <= 0.0 or not (0.0 < recovery_y < 1.0) or not (0.0 <= salt_rejection <= 1.0):
        raise ValueError("Invalid c_feed_g_l, recovery_y, or salt_rejection")
    if p_feed_bar <= 0.0 or dp_drop_bar < 0.0 or p_perm_bar < 0.0 or element_recovery_y_el < 0.0:
        raise ValueError("Invalid hydraulic pressures or element recovery")

    c_perm = c_feed_g_l * (1.0 - salt_rejection)
    c_conc = c_feed_g_l * (1.0 - recovery_y * (1.0 - salt_rejection)) / (1.0 - recovery_y)
    pi_feed = evaluate_van_t_hoff_osmotic_bar(c_feed_g_l, temp_c=temp_c, osmotic_coeff_phi=phi_feed)
    pi_conc = evaluate_van_t_hoff_osmotic_bar(c_conc, temp_c=temp_c, osmotic_coeff_phi=phi_conc)
    pi_perm = evaluate_van_t_hoff_osmotic_bar(c_perm, temp_c=temp_c, osmotic_coeff_phi=phi_feed)
    pi_avg = 0.5 * (pi_feed + pi_conc)

    cpf = math.exp(0.7 * element_recovery_y_el)
    pi_mem = pi_perm + cpf * (pi_avg - pi_perm)

    p_drive = p_feed_bar - 0.5 * dp_drop_bar - p_perm_bar
    ndp = p_drive - (pi_mem - pi_perm)
    ndp_no_cpf = p_drive - (pi_avg - pi_perm)
    ndp_feed_only = p_drive - (pi_feed - pi_perm)

    return ROTrainHydraulicsResult(
        c_conc_g_l=c_conc,
        c_perm_g_l=c_perm,
        pi_feed_bar=pi_feed,
        pi_conc_bar=pi_conc,
        pi_avg_bar=pi_avg,
        cpf_element=cpf,
        pi_membrane_bar=pi_mem,
        ndp_bar=ndp,
        ndp_no_cpf_bar=ndp_no_cpf,
        ndp_feed_only_bar=ndp_feed_only,
    )


def evaluate_ro_sec(
    p_feed_bar: float,
    recovery_y: float,
    eta_hp_pump: float = 0.85,
    dp_drop_bar: float = 2.0,
    eta_erd: Optional[float] = None,
    eta_booster_pump: Optional[float] = None,
) -> ROSECResult:
    """RO Specific Energy Consumption [kWh/m^3 permeate] with and without PX ERD."""
    if p_feed_bar <= 0.0 or not (0.0 < recovery_y < 1.0) or not (0.0 < eta_hp_pump <= 1.0):
        raise ValueError("Invalid p_feed_bar, recovery_y, or eta_hp_pump")

    sec_no_erd = p_feed_bar / (36.0 * eta_hp_pump * recovery_y)
    sec_trap = p_feed_bar / (36.0 * eta_hp_pump)  # Missing 1/Y trap (per m^3 feed!)

    sec_lumped: Optional[float] = None
    sec_split: Optional[float] = None
    savings_pct: Optional[float] = None
    if eta_erd is not None:
        if not (0.0 < eta_erd <= 1.0):
            raise ValueError("eta_erd must be in (0, 1]")
        eta_bp = eta_hp_pump if eta_booster_pump is None else eta_booster_pump
        if not (0.0 < eta_bp <= 1.0):
            raise ValueError("eta_booster_pump must be in (0, 1]")
        p_brine_avail = max(0.0, p_feed_bar - dp_drop_bar)
        sec_lumped = (p_feed_bar - eta_erd * (1.0 - recovery_y) * p_brine_avail) / (36.0 * eta_hp_pump * recovery_y)
        dp_boost = p_feed_bar - eta_erd * p_brine_avail
        sec_split = (p_feed_bar / (36.0 * eta_hp_pump)) + ((1.0 - recovery_y) / recovery_y) * (dp_boost / (36.0 * eta_bp))
        savings_pct = ((sec_no_erd - sec_split) / sec_no_erd) * 100.0

    return ROSECResult(
        sec_no_erd_kwh_m3=sec_no_erd,
        sec_erd_lumped_kwh_m3=sec_lumped,
        sec_erd_split_kwh_m3=sec_split,
        sec_missing_1_over_y_trap_kwh_m3=sec_trap,
        erd_savings_pct=savings_pct,
    )


def audit_ro_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    rel_tol: float = 0.02,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit an RO desalination claim and flag silent LLM traps."""
    flags: List[str] = []
    rel_err = (claimed_value - reference_value) / max(abs(reference_value), 1e-12)

    if extra_context:
        if "missing_1_over_y_sec" in extra_context and abs(claimed_value - extra_context["missing_1_over_y_sec"]) / max(
            abs(extra_context["missing_1_over_y_sec"]), 1e-12
        ) < 0.02:
            flags.append("RO_SEC_OMITTED_1_OVER_Y_TRAP")
        if "ndp_no_cpf" in extra_context and abs(claimed_value - extra_context["ndp_no_cpf"]) / max(
            abs(extra_context["ndp_no_cpf"]), 1e-12
        ) < 0.03:
            flags.append("RO_NDP_OMITTED_CPF_TRAP")
        if "ndp_feed_only" in extra_context and abs(claimed_value - extra_context["ndp_feed_only"]) / max(
            abs(extra_context["ndp_feed_only"]), 1e-12
        ) < 0.03:
            flags.append("RO_NDP_USED_FEED_PI_INSTEAD_OF_MEMBRANE")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append(f"RO_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 3. FIRST-TO-REPEAT (F2R_m) ADAPTIVE MAJORITY VOTING GUARD (arXiv:2612.08857)
# =============================================================================

@dataclass(frozen=True)
class F2RStopResult:
    answer: Optional[object]
    rollouts_used: int
    capped: bool


def f2r_stop(
    stream: Sequence[Optional[object]],
    m: int = 2,
    max_budget: int = 64,
) -> F2RStopResult:
    """Online First-to-Repeat (F2R_m) stopping rule (arXiv:2612.08857 Eq. 1).

    Skips unparseable (None) rollouts while still charging them to the budget.
    Returns the first answer reaching count m, or running plurality at max_budget.
    """
    if m < 1 or max_budget < 1:
        raise ValueError("m and max_budget must be >= 1")
    counts: Counter = Counter()
    used = 0
    for item in stream:
        if used >= max_budget:
            break
        used += 1
        if item is None:
            continue
        counts[item] += 1
        if counts[item] >= m:
            return F2RStopResult(answer=item, rollouts_used=used, capped=False)

    if not counts:
        return F2RStopResult(answer=None, rollouts_used=used, capped=True)
    best_ans = counts.most_common(1)[0][0]
    return F2RStopResult(answer=best_ans, rollouts_used=used, capped=True)


def f2r_agreement_lower_bounds(probs: Sequence[float]) -> Tuple[float, float, float, float]:
    """Theorem 1 closed-form agreement lower bounds for F2R (m=2): (merge, union, best, simple)."""
    if len(probs) < 2 or abs(sum(probs) - 1.0) > 1e-6 or any(p <= 0.0 for p in probs):
        raise ValueError("probs must be positive probabilities summing to 1.0")
    s_probs = sorted(probs, reverse=True)
    p1 = s_probs[0]
    p2 = s_probs[1]

    def _beta(u: float) -> float:
        return (u * u) * (3.0 - 2.0 * u)

    merge_b = _beta(p1)
    union_b = 1.0 - sum(_beta(pj / (p1 + pj)) for pj in s_probs[1:])
    best_b = max(merge_b, union_b)
    rho = p2 / p1
    simple_b = 1.0 - (3.0 * rho * (1.0 - p1)) / p1
    return merge_b, union_b, best_b, simple_b


def f2r_cost_and_tail_bounds(
    probs: Sequence[float],
    k_cap: int,
    pi_unparseable: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Theorem 2 expected cost upper bound & Proposition 1 geometric tail bound.

    Returns (P2, H2_nats, E_T_upper, Pr_T_gt_k_upper).
    """
    if abs(sum(probs) - 1.0) > 1e-6 or any(p <= 0.0 for p in probs):
        raise ValueError("probs must be positive probabilities summing to 1.0")
    if k_cap < 1 or not (0.0 <= pi_unparseable < 1.0):
        raise ValueError("k_cap must be >= 1 and pi_unparseable in [0, 1)")

    p2 = sum(p * p for p in probs)
    h2 = -math.log(p2)
    e_t_upper = 2.0 / ((1.0 - pi_unparseable) * math.sqrt(p2))
    tail_upper = (1.0 - p2) ** (k_cap - 1)
    return p2, h2, e_t_upper, tail_upper


def f2r_exact_poissonized(
    probs: Sequence[float],
    m: int = 2,
    t_max: float = 80.0,
    n_steps: int = 4000,
) -> Tuple[float, Optional[List[float]]]:
    """Poissonized exact E[T_m] (and output law q_i for m=2) via Simpson quadrature (Eqs. 2-4)."""
    if m < 2 or n_steps % 2 != 0:
        raise ValueError("m must be >= 2 and n_steps must be even")
    h = t_max / n_steps

    def _e_trunc(x: float) -> float:
        s = 1.0
        term = 1.0
        for j in range(1, m):
            term *= x / j
            s += term
        return s

    def _integrand_et(t: float) -> float:
        log_val = -t
        for p in probs:
            log_val += math.log(_e_trunc(p * t))
        return math.exp(log_val)

    def _simpson(fn) -> float:
        acc = fn(0.0) + fn(t_max)
        for idx in range(1, n_steps):
            w = 4.0 if (idx % 2 == 1) else 2.0
            acc += w * fn(idx * h)
        return acc * (h / 3.0)

    e_tm = _simpson(_integrand_et)
    if m != 2:
        return e_tm, None

    q_list: List[float] = []
    for p_i in probs:
        def _int_qi(t: float, pi_val: float = p_i) -> float:
            if t == 0.0:
                return 0.0
            log_g = -t + sum(math.log(1.0 + p * t) for p in probs)
            return ((pi_val * pi_val * t) / (1.0 + pi_val * t)) * math.exp(log_g)

        q_list.append(_simpson(_int_qi))
    return e_tm, q_list


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def run_selftests() -> Tuple[int, int]:
    tests_passed = 0
    total_tests = 12

    # T1: API 650 BM1 — Medium diesel tank (D=20 m, design-governing bottom course & min_nom top)
    c1 = evaluate_api650_1foot_course(20.0, 12.0, 0.90, 160.0, 171.0, ca_mm=1.5)
    c3 = evaluate_api650_1foot_course(20.0, 7.2, 0.90, 160.0, 171.0, ca_mm=1.5)
    assert math.isclose(c1.t_design_mm, 7.9496, abs_tol=5e-4)
    assert math.isclose(c1.t_hydrotest_mm, 6.7053, abs_tol=5e-4)
    assert c1.governing == "design" and math.isclose(c1.t_required_mm, 7.9496, abs_tol=5e-4)
    assert c3.governing == "min_nominal" and c3.t_required_mm == 6.0
    # Catch USC 2.6 constant trap (-38.08%)
    usc_trap = (2.6 * 20.0 * (12.0 - 0.3) * 0.90) / 160.0 + 1.5
    aud_usc = audit_api650_claim(usc_trap, c1.t_design_mm, "t_d", extra_context={"usc_2_6_ref": usc_trap})
    assert "API650_USC_2_6_CONSTANT_IN_SI_TRAP" in aud_usc["flags"]
    tests_passed += 1

    # T2: API 650 BM2 — Light-product hydrotest-governing tank + D > 61 m validity gate
    b2 = evaluate_api650_1foot_course(40.0, 14.4, 0.72, 160.0, 171.0, ca_mm=1.0)
    assert math.isclose(b2.t_design_mm, 13.4362, abs_tol=5e-4)
    assert math.isclose(b2.t_hydrotest_mm, 16.1614, abs_tol=5e-4)
    assert b2.governing == "hydrotest"
    raised_d62 = False
    try:
        evaluate_api650_1foot_course(62.0, 14.4, 0.85, 160.0, 171.0, ca_mm=1.0)
    except ValueError:
        raised_d62 = True
    assert raised_d62
    tests_passed += 1

    # T3: API 650 BM3 — Wind buckling H1 & transformed height H_tr + 12.96x m/s unit trap
    wb190 = evaluate_api650_wind_buckling(20.0, [2.4] * 5, [9.0, 8.0, 6.0, 6.0, 6.0], wind_speed_kmh=190.0)
    wb220 = evaluate_api650_wind_buckling(20.0, [2.4] * 5, [9.0, 8.0, 6.0, 6.0, 6.0], wind_speed_kmh=220.0)
    assert math.isclose(wb190.total_h_transformed_m, 9.240064, abs_tol=1e-4)
    assert math.isclose(wb190.h1_max_unstiffened_m, 9.336479, abs_tol=1e-4)
    assert not wb190.intermediate_wind_girder_required
    assert math.isclose(wb220.h1_max_unstiffened_m, 6.963779, abs_tol=1e-4)
    assert wb220.intermediate_wind_girder_required
    aud_w = audit_api650_claim(wb190.h1_mps_unit_trap_m, wb190.h1_max_unstiffened_m, "H1", extra_context={"h1_mps_trap": wb190.h1_mps_unit_trap_m})
    assert "API650_WIND_SPEED_MPS_INSTEAD_OF_KMH_12_96X_TRAP" in aud_w["flags"]
    tests_passed += 1

    # T4: RO Van 't Hoff osmotic pressure (ideal vs non-ideal phi=0.924) & i=2 dissociation check
    pi_ideal = evaluate_van_t_hoff_osmotic_bar(35.0, temp_c=25.0, osmotic_coeff_phi=1.0)
    pi_real = evaluate_van_t_hoff_osmotic_bar(35.0, temp_c=25.0, osmotic_coeff_phi=0.924)
    assert math.isclose(pi_ideal, 29.6932, abs_tol=5e-3)
    assert math.isclose(pi_real, 27.4365, abs_tol=5e-3)
    tests_passed += 1

    # T5: RO Benchmark A — SWRO (Y=0.45) mass balance, CPF, NDP + CPF/feed-pi traps
    hyd = evaluate_ro_train_hydraulics(35.0, 0.45, 0.996, 60.0, dp_drop_bar=2.0, p_perm_bar=0.5, temp_c=25.0, phi_feed=0.924, phi_conc=0.924, element_recovery_y_el=0.12)
    assert math.isclose(hyd.c_conc_g_l, 63.5218, abs_tol=1e-3)
    assert math.isclose(hyd.pi_conc_bar, 49.7948, abs_tol=1e-3)
    assert math.isclose(hyd.cpf_element, 1.08763, abs_tol=1e-4)
    assert math.isclose(hyd.ndp_bar, 16.6289, abs_tol=1e-2)
    aud_cpf = audit_ro_claim(hyd.ndp_no_cpf_bar, hyd.ndp_bar, "ndp", extra_context={"ndp_no_cpf": hyd.ndp_no_cpf_bar})
    assert "RO_NDP_OMITTED_CPF_TRAP" in aud_cpf["flags"]
    tests_passed += 1

    # T6: RO SEC Benchmark A & B (no-ERD, lumped PX ERD, split HP+booster) & missing 1/Y trap
    sec_a = evaluate_ro_sec(60.0, 0.45, eta_hp_pump=0.85, dp_drop_bar=2.0, eta_erd=0.96, eta_booster_pump=0.82)
    sec_b = evaluate_ro_sec(60.0, 0.50, eta_hp_pump=0.85, dp_drop_bar=2.0, eta_erd=0.96, eta_booster_pump=0.85)
    assert math.isclose(sec_a.sec_no_erd_kwh_m3, 4.35730, abs_tol=1e-4)
    assert sec_a.sec_erd_lumped_kwh_m3 is not None and math.isclose(sec_a.sec_erd_lumped_kwh_m3, 2.13333, abs_tol=1e-4)
    assert sec_a.sec_erd_split_kwh_m3 is not None and math.isclose(sec_a.sec_erd_split_kwh_m3, 2.13965, abs_tol=1e-4)
    assert sec_b.sec_erd_lumped_kwh_m3 is not None and sec_b.sec_erd_split_kwh_m3 is not None
    assert math.isclose(sec_b.sec_erd_lumped_kwh_m3, sec_b.sec_erd_split_kwh_m3, abs_tol=1e-12)
    aud_y = audit_ro_claim(sec_b.sec_missing_1_over_y_trap_kwh_m3, sec_b.sec_no_erd_kwh_m3, "sec", extra_context={"missing_1_over_y_sec": sec_b.sec_missing_1_over_y_trap_kwh_m3})
    assert "RO_SEC_OMITTED_1_OVER_Y_TRAP" in aud_y["flags"] and math.isclose(aud_y["rel_error"], -0.50, abs_tol=1e-4)
    tests_passed += 1

    # T7: RO Benchmark C — BWRO (Y=0.75, 3 g/L) sanity check
    sec_c = evaluate_ro_sec(14.0, 0.75, eta_hp_pump=0.80)
    assert math.isclose(sec_c.sec_no_erd_kwh_m3, 0.64815, abs_tol=1e-4)
    tests_passed += 1

    # T8: F2R arXiv:2612.08857 TC1 — Peaked distribution p=[0.90, 0.06, 0.04]
    et1, q1 = f2r_exact_poissonized([0.90, 0.06, 0.04], m=2)
    assert q1 is not None and math.isclose(et1, 2.197760, abs_tol=1e-4)
    assert math.isclose(q1[0], 0.983664, abs_tol=1e-4)
    merge1, union1, best1, simple1 = f2r_agreement_lower_bounds([0.90, 0.06, 0.04])
    assert math.isclose(merge1, 0.972000, abs_tol=1e-5) and math.isclose(union1, 0.983491, abs_tol=1e-5)
    assert best1 <= q1[0] + 1e-9 and math.isclose(simple1, 0.977778, abs_tol=1e-5)
    p2_1, h2_1, et_up1, tail5 = f2r_cost_and_tail_bounds([0.90, 0.06, 0.04], k_cap=5)
    assert math.isclose(p2_1, 0.815200, abs_tol=1e-6) and et1 <= et_up1
    assert math.isclose(tail5, 1.166294e-3, abs_tol=1e-6)
    tests_passed += 1

    # T9: F2R arXiv:2612.08857 TC2 — Diffuse hard distribution (m=2 and m=5)
    p_diff = [0.35, 0.25, 0.20, 0.10, 0.10]
    et2, q2 = f2r_exact_poissonized(p_diff, m=2)
    et5, _ = f2r_exact_poissonized(p_diff, m=5)
    assert q2 is not None and math.isclose(et2, 3.311800, abs_tol=1e-3)
    assert math.isclose(q2[0], 0.44198, abs_tol=5e-4)
    assert math.isclose(et5, 11.615519, abs_tol=2e-3)
    _, _, best2, _ = f2r_agreement_lower_bounds(p_diff)
    assert best2 <= q2[0]
    tests_passed += 1

    # T10: F2R TC3a — Binary exact equality n=2 (p=[0.60, 0.40]) & Wald unparseable pi=0.25
    et_bin, q_bin = f2r_exact_poissonized([0.60, 0.40], m=2)
    merge_b, union_b, _, _ = f2r_agreement_lower_bounds([0.60, 0.40])
    assert q_bin is not None and math.isclose(et_bin, 2.480000, abs_tol=1e-4)
    assert math.isclose(q_bin[0], 0.648000, abs_tol=1e-4)
    assert math.isclose(merge_b, 0.648000, abs_tol=1e-6) and math.isclose(union_b, 0.648000, abs_tol=1e-6)
    _, _, et_up_pi, _ = f2r_cost_and_tail_bounds([0.60, 0.40], k_cap=10, pi_unparseable=0.25)
    assert math.isclose(et_up_pi, 3.698001, abs_tol=1e-4)
    tests_passed += 1

    # T11: F2R TC3b — Online stopping with None unparseable rollouts & cap plurality fallback
    r1 = f2r_stop([None, "A", "B", None, "A", "C"], m=2, max_budget=64)
    r2 = f2r_stop(["A", "B", "C", "D"], m=2, max_budget=3)
    r3 = f2r_stop([None, None, None], m=2, max_budget=3)
    assert (r1.answer, r1.rollouts_used, r1.capped) == ("A", 5, False)
    assert (r2.answer, r2.rollouts_used, r2.capped) == ("A", 3, True)
    assert (r3.answer, r3.rollouts_used, r3.capped) == (None, 3, True)
    tests_passed += 1

    # T12: F2R m=3 early stopping & zero-waste check
    r4 = f2r_stop(["X", "Y", "X", "Z", "X", "Y"], m=3, max_budget=10)
    assert (r4.answer, r4.rollouts_used, r4.capped) == ("X", 5, False)
    tests_passed += 1

    return tests_passed, total_tests


if __name__ == "__main__":
    passed, total = run_selftests()
    print(f"wave178_api650_ro_f2r_v10_165 selftests: {passed}/{total} PASS")
    assert passed == total
