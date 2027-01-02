"""APEX-HERMES v10.162 (Wave 175) — Deterministic Engineering & Calibration Guards.

Pure Python 3 stdlib module implementing three verified non-Kaggle guards:
1. Rock Mechanics & Tunnel Support Guard:
   - Generalized Hoek-Brown (2002) failure criterion (m_b, s, a, sigma_1, UCS, tensile strength)
   - Hoek & Diederichs (2006) simplified rock mass deformation modulus E_rm
   - Kirsch (1898) circular tunnel tangential wall stresses & tensile cracking check
   - Barton Q-System (NGI 2015/2022/2025) Q, D_e, P_roof (J_n >= 9 and J_n < 9), P_wall
2. Stationary Battery / UPS / BESS Sizing Guard:
   - IEEE Std 485-2020 peak end-of-discharge DC current, Table 1 K_T interpolation,
     design margin f_design, aging factor f_aging (1/0.80 = 1.25), required Ah capacity
   - Peukert's Law actual discharge time, effective capacity, two-rate k extraction
3. Multi-Verifier Log-Odds Fusion & Split Conformal Abstention Guard (arXiv:2605.09702):
   - Bayesian one-coin log-odds fusion with Laplace smoothing & automatic anti-expert flipping
   - Calibrated Jury Theorem exponential error upper bound
   - Beta calibration transform
   - Split conformal selective abstention (ACCEPT / REJECT / ABSTAIN_ESCALATE)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. ROCK MECHANICS & TUNNEL SUPPORT GUARD
# =============================================================================

@dataclass(frozen=True)
class HoekBrownResult:
    m_b: float
    s: float
    a: float
    sigma_1_mpa: float
    sigma_cm_ucs_mpa: float
    sigma_tm_mpa: float
    e_rm_mpa: float


@dataclass(frozen=True)
class KirschResult:
    sigma_theta_springline_mpa: float
    sigma_theta_crown_mpa: float
    sigma_theta_at_angle_mpa: float
    crown_in_tension: bool
    tensile_cracking_risk: bool


@dataclass(frozen=True)
class BartonQResult:
    q_value: float
    d_e_m: float
    p_roof_mpa: float
    p_roof_kgf_cm2: float
    q_wall: float
    p_wall_mpa: float
    used_low_jn_formula: bool


def evaluate_hoek_brown(
    sigma_ci_mpa: float,
    m_i: float,
    gsi: float,
    disturbance_d: float,
    sigma_3_mpa: float = 0.0,
) -> HoekBrownResult:
    """Generalized Hoek-Brown (2002) & Hoek-Diederichs (2006) simplified modulus."""
    if sigma_ci_mpa <= 0.0:
        raise ValueError("sigma_ci_mpa must be > 0")
    if m_i <= 0.0:
        raise ValueError("m_i must be > 0")
    if not (0.0 < gsi <= 100.0):
        raise ValueError("gsi must be in (0, 100]")
    if not (0.0 <= disturbance_d <= 1.0):
        raise ValueError("disturbance_d must be in [0, 1]")

    m_b = m_i * math.exp((gsi - 100.0) / (28.0 - 14.0 * disturbance_d))
    s = math.exp((gsi - 100.0) / (9.0 - 3.0 * disturbance_d))
    a = 0.5 + (1.0 / 6.0) * (math.exp(-gsi / 15.0) - math.exp(-20.0 / 3.0))

    inside = m_b * (sigma_3_mpa / sigma_ci_mpa) + s
    if inside < 0.0:
        raise ValueError("sigma_3_mpa violates Hoek-Brown tensile cutoff (m_b*sigma_3/sigma_ci + s < 0)")

    sigma_1_mpa = sigma_3_mpa + sigma_ci_mpa * (inside ** a)
    sigma_cm_ucs_mpa = sigma_ci_mpa * (s ** a)
    sigma_tm_mpa = -(s * sigma_ci_mpa) / m_b

    # Hoek & Diederichs (2006) simplified rock mass deformation modulus [MPa]
    e_rm_mpa = 100000.0 * (1.0 - disturbance_d / 2.0) / (
        1.0 + math.exp((75.0 + 25.0 * disturbance_d - gsi) / 11.0)
    )

    return HoekBrownResult(
        m_b=m_b,
        s=s,
        a=a,
        sigma_1_mpa=sigma_1_mpa,
        sigma_cm_ucs_mpa=sigma_cm_ucs_mpa,
        sigma_tm_mpa=sigma_tm_mpa,
        e_rm_mpa=e_rm_mpa,
    )


def evaluate_kirsch_tunnel_wall(
    p_v_mpa: float,
    k_ratio: float,
    theta_deg: float = 0.0,
    sigma_tm_mpa: Optional[float] = None,
) -> KirschResult:
    """Kirsch (1898) circular tunnel wall tangential stress (theta=0 springline, theta=90 crown)."""
    if p_v_mpa < 0.0:
        raise ValueError("p_v_mpa must be >= 0")
    if k_ratio < 0.0:
        raise ValueError("k_ratio must be >= 0")

    theta_rad = math.radians(theta_deg)
    sigma_theta_angle = p_v_mpa * ((1.0 + k_ratio) + 2.0 * (1.0 - k_ratio) * math.cos(2.0 * theta_rad))
    sigma_springline = (3.0 - k_ratio) * p_v_mpa
    sigma_crown = (3.0 * k_ratio - 1.0) * p_v_mpa
    crown_in_tension = sigma_crown < 0.0
    if sigma_tm_mpa is not None:
        tensile_cracking_risk = sigma_crown < sigma_tm_mpa
    else:
        tensile_cracking_risk = crown_in_tension

    return KirschResult(
        sigma_theta_springline_mpa=sigma_springline,
        sigma_theta_crown_mpa=sigma_crown,
        sigma_theta_at_angle_mpa=sigma_theta_angle,
        crown_in_tension=crown_in_tension,
        tensile_cracking_risk=tensile_cracking_risk,
    )


def evaluate_barton_q_system(
    rqd: float,
    j_n: float,
    j_r: float,
    j_a: float,
    j_w: float,
    srf: float,
    span_m: float,
    esr: float = 1.0,
) -> BartonQResult:
    """NGI Barton Q-System (2015/2022/2025) rock mass quality and support pressures."""
    for name, val in (
        ("rqd", rqd),
        ("j_n", j_n),
        ("j_r", j_r),
        ("j_a", j_a),
        ("j_w", j_w),
        ("srf", srf),
        ("span_m", span_m),
        ("esr", esr),
    ):
        if val <= 0.0:
            raise ValueError(f"{name} must be > 0")

    q_val = (rqd / j_n) * (j_r / j_a) * (j_w / srf)
    d_e = span_m / esr

    used_low_jn = j_n < 9.0
    if used_low_jn:
        p_roof_mpa = (0.2 * math.sqrt(j_n) / (3.0 * j_r)) * (q_val ** (-1.0 / 3.0))
    else:
        p_roof_mpa = (0.2 / j_r) * (q_val ** (-1.0 / 3.0))

    p_roof_kgf_cm2 = p_roof_mpa * 10.0

    if q_val > 10.0:
        q_wall = 5.0 * q_val
    elif q_val >= 0.1:
        q_wall = 2.5 * q_val
    else:
        q_wall = q_val

    p_wall_mpa = (0.2 / j_r) * (q_wall ** (-1.0 / 3.0))

    return BartonQResult(
        q_value=q_val,
        d_e_m=d_e,
        p_roof_mpa=p_roof_mpa,
        p_roof_kgf_cm2=p_roof_kgf_cm2,
        q_wall=q_wall,
        p_wall_mpa=p_wall_mpa,
        used_low_jn_formula=used_low_jn,
    )


def audit_rock_mechanics_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    rel_tol: float = 0.02,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit a candidate rock-mechanics calculation and flag common silent LLM traps."""
    flags: List[str] = []
    denom = abs(reference_value) if abs(reference_value) > 1e-12 else 1.0
    rel_err = (claimed_value - reference_value) / denom

    if extra_context:
        if "p_roof_kgf_cm2" in extra_context and abs(claimed_value - extra_context["p_roof_kgf_cm2"]) / max(
            abs(extra_context["p_roof_kgf_cm2"]), 1e-12
        ) < 0.05:
            flags.append("BARTON_KGF_CM2_AS_MPA_10X_TRAP")
        if "no_d_ref" in extra_context and abs(claimed_value - extra_context["no_d_ref"]) / max(
            abs(extra_context["no_d_ref"]), 1e-12
        ) < 0.05:
            flags.append("HOEK_BROWN_DISTURBANCE_D_OMITTED_TRAP")
        if "fixed_a_half_ref" in extra_context and abs(claimed_value - extra_context["fixed_a_half_ref"]) / max(
            abs(extra_context["fixed_a_half_ref"]), 1e-12
        ) < 0.05:
            flags.append("HOEK_BROWN_FIXED_A_0_5_TRAP")
        if "swapped_kirsch_ref" in extra_context and abs(claimed_value - extra_context["swapped_kirsch_ref"]) / max(
            abs(extra_context["swapped_kirsch_ref"]), 1e-12
        ) < 0.05:
            flags.append("KIRSCH_CROWN_SPRINGLINE_SWAP_TRAP")
        if "high_jn_ref" in extra_context and abs(claimed_value - extra_context["high_jn_ref"]) / max(
            abs(extra_context["high_jn_ref"]), 1e-12
        ) < 0.05:
            flags.append("BARTON_LOW_JN_SQRT_OMITTED_TRAP")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append(f"ROCK_MECHANICS_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 2. STATIONARY BATTERY / UPS / BESS SIZING GUARD (IEEE 485-2020 & PEUKERT)
# =============================================================================

# IEEE Std 485-2020 Table 1 temperature correction factors K_T (deg C -> K_T)
IEEE485_KT_TABLE: Tuple[Tuple[float, float], ...] = (
    (4.4, 1.30),
    (7.2, 1.25),
    (10.0, 1.19),
    (12.8, 1.15),
    (15.6, 1.11),
    (21.1, 1.04),
    (25.0, 1.00),
)


def ieee485_temperature_factor(temp_c: float) -> float:
    """Interpolate IEEE Std 485-2020 Table 1 K_T, capped at >= 1.00 (never credit >25 C)."""
    if temp_c >= 25.0:
        return 1.00
    if temp_c <= IEEE485_KT_TABLE[0][0]:
        # Conservative linear extrapolation below 4.4 C
        t0, k0 = IEEE485_KT_TABLE[0]
        t1, k1 = IEEE485_KT_TABLE[1]
        slope = (k1 - k0) / (t1 - t0)
        return max(1.00, k0 + slope * (temp_c - t0))

    for idx in range(len(IEEE485_KT_TABLE) - 1):
        t0, k0 = IEEE485_KT_TABLE[idx]
        t1, k1 = IEEE485_KT_TABLE[idx + 1]
        if t0 <= temp_c <= t1:
            frac = (temp_c - t0) / (t1 - t0)
            return k0 + frac * (k1 - k0)
    return 1.00


@dataclass(frozen=True)
class IEEE485SizingResult:
    p_load_kw: float
    p_dc_kw: float
    i_dc_max_a: float
    i_dc_nom_a: float
    c_base_ah: float
    k_t: float
    f_design: float
    f_aging: float
    total_multiplier: float
    c_req_ah: float


@dataclass(frozen=True)
class PeukertResult:
    linear_time_h: float
    actual_time_h: float
    effective_capacity_ah: float
    linear_overprediction_pct: float
    c_rate: float


def evaluate_ieee485_ups_sizing(
    p_load_kw: Optional[float] = None,
    s_kva: Optional[float] = None,
    power_factor: float = 0.80,
    eta_inv: float = 0.94,
    v_dc_min_v: float = 420.0,
    v_dc_nom_v: float = 480.0,
    autonomy_h: float = 0.5,
    min_temp_c: float = 10.0,
    f_design: float = 1.15,
    eol_capacity_fraction: float = 0.80,
) -> IEEE485SizingResult:
    """IEEE Std 485-2020 simplified stationary battery / UPS Ah sizing."""
    if p_load_kw is None:
        if s_kva is None:
            raise ValueError("Either p_load_kw or s_kva must be provided")
        if s_kva <= 0.0 or not (0.0 < power_factor <= 1.0):
            raise ValueError("Invalid s_kva or power_factor")
        p_load_kw = s_kva * power_factor
    if p_load_kw <= 0.0:
        raise ValueError("p_load_kw must be > 0")
    if not (0.0 < eta_inv <= 1.0):
        raise ValueError("eta_inv must be in (0, 1]")
    if v_dc_min_v <= 0.0 or v_dc_nom_v <= 0.0 or v_dc_min_v > v_dc_nom_v:
        raise ValueError("Must satisfy 0 < v_dc_min_v <= v_dc_nom_v")
    if autonomy_h <= 0.0:
        raise ValueError("autonomy_h must be > 0")
    if f_design < 1.0:
        raise ValueError("f_design must be >= 1.0")
    if not (0.0 < eol_capacity_fraction <= 1.0):
        raise ValueError("eol_capacity_fraction must be in (0, 1]")

    p_dc_kw = p_load_kw / eta_inv
    i_dc_max_a = (p_dc_kw * 1000.0) / v_dc_min_v
    i_dc_nom_a = (p_dc_kw * 1000.0) / v_dc_nom_v
    c_base_ah = i_dc_max_a * autonomy_h

    k_t = ieee485_temperature_factor(min_temp_c)
    f_aging = 1.0 / eol_capacity_fraction
    total_multiplier = k_t * f_design * f_aging
    c_req_ah = c_base_ah * total_multiplier

    return IEEE485SizingResult(
        p_load_kw=p_load_kw,
        p_dc_kw=p_dc_kw,
        i_dc_max_a=i_dc_max_a,
        i_dc_nom_a=i_dc_nom_a,
        c_base_ah=c_base_ah,
        k_t=k_t,
        f_design=f_design,
        f_aging=f_aging,
        total_multiplier=total_multiplier,
        c_req_ah=c_req_ah,
    )


def evaluate_peukert_discharge(
    c_rated_ah: float,
    h_rated_h: float,
    discharge_current_a: float,
    peukert_k: float,
) -> PeukertResult:
    """Peukert's Law discharge time and effective capacity."""
    if c_rated_ah <= 0.0 or h_rated_h <= 0.0 or discharge_current_a <= 0.0:
        raise ValueError("c_rated_ah, h_rated_h, and discharge_current_a must be > 0")
    if peukert_k < 1.0:
        raise ValueError("peukert_k must be >= 1.0")

    linear_time_h = c_rated_ah / discharge_current_a
    actual_time_h = h_rated_h * ((c_rated_ah / (discharge_current_a * h_rated_h)) ** peukert_k)
    effective_capacity_ah = discharge_current_a * actual_time_h
    overpred_pct = ((linear_time_h - actual_time_h) / actual_time_h) * 100.0
    c_rate = discharge_current_a / c_rated_ah

    return PeukertResult(
        linear_time_h=linear_time_h,
        actual_time_h=actual_time_h,
        effective_capacity_ah=effective_capacity_ah,
        linear_overprediction_pct=overpred_pct,
        c_rate=c_rate,
    )


def extract_peukert_exponent(c0_ah: float, t0_h: float, c1_ah: float, t1_h: float) -> float:
    """Extract Peukert exponent k from two rated discharge points (C0, t0) and (C1, t1)."""
    if min(c0_ah, t0_h, c1_ah, t1_h) <= 0.0 or abs(t1_h - t0_h) < 1e-12:
        raise ValueError("Two distinct positive discharge points required")
    ratio_slope = math.log(c1_ah / c0_ah) / math.log(t1_h / t0_h)
    denom = 1.0 - ratio_slope
    if denom <= 0.0:
        raise ValueError("Unphysical discharge ratings yield non-positive Peukert denominator")
    return 1.0 / denom


def audit_battery_sizing_claim(
    claimed_ah: float,
    ref: IEEE485SizingResult,
    rel_tol: float = 0.02,
) -> Dict[str, object]:
    """Audit a claimed IEEE 485 battery capacity and diagnose specific silent LLM traps."""
    flags: List[str] = []
    rel_err = (claimed_ah - ref.c_req_ah) / ref.c_req_ah

    # Check common individual & compounded failure modes
    if abs(claimed_ah - (ref.c_req_ah * (ref.i_dc_nom_a / ref.i_dc_max_a))) / ref.c_req_ah < 0.02:
        flags.append("IEEE485_USED_VDC_NOM_INSTEAD_OF_VDC_MIN")
    if abs(claimed_ah - (ref.c_req_ah / ref.f_aging)) / ref.c_req_ah < 0.02:
        flags.append("IEEE485_AGING_FACTOR_OMITTED")
    if abs(claimed_ah - (ref.c_req_ah * (1.0 / (ref.f_aging ** 2)))) / ref.c_req_ah < 0.02:
        flags.append("IEEE485_MULTIPLIED_BY_0_80_INSTEAD_OF_1_25")
    if abs(claimed_ah - (ref.c_req_ah / ref.k_t)) / ref.c_req_ah < 0.02:
        flags.append("IEEE485_TEMPERATURE_FACTOR_KT_OMITTED")
    if rel_err < -0.35:
        flags.append("IEEE485_COMPOUNDED_SEVERE_UNDERSIZING")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append("IEEE485_CAPACITY_MISMATCH")

    return {
        "passed": passed,
        "claimed_ah": claimed_ah,
        "reference_ah": ref.c_req_ah,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 3. MULTI-VERIFIER LOG-ODDS FUSION & SPLIT CONFORMAL ABSTENTION (arXiv:2605.09702)
# =============================================================================

@dataclass(frozen=True)
class VerifierCalibrationStats:
    name: str
    correct_count: int
    total_count: int

    @property
    def alpha(self) -> float:
        return float(self.correct_count + 1)

    @property
    def beta(self) -> float:
        return float(self.total_count - self.correct_count + 1)

    @property
    def log_odds_weight(self) -> float:
        return math.log(self.alpha / self.beta)


@dataclass(frozen=True)
class ConformalDecision:
    raw_logit: float
    fused_prob: float
    calibrated_prob: float
    prediction_set: Tuple[int, ...]
    action: str  # "ACCEPT", "REJECT", or "ABSTAIN_ESCALATE"
    active_verifiers: int
    anti_expert_flips: List[str] = field(default_factory=list)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def fuse_verifiers_log_odds(
    verifier_stats: Sequence[VerifierCalibrationStats],
    verdicts: Dict[str, Optional[int]],
) -> Tuple[float, float, int, List[str]]:
    """Bayesian One-Coin Log-Odds Fusion (arXiv:2605.09702 Eq. 1).

    verdicts maps verifier name -> 1 (PASS), 0 (FAIL), or None (missing/abstained).
    Anti-experts (c_k < n_k/2 => w_k < 0) automatically flip sign rather than being pruned.
    """
    logit = 0.0
    active = 0
    anti_experts: List[str] = []

    for stat in verifier_stats:
        if stat.name not in verdicts or verdicts[stat.name] is None:
            continue
        v = verdicts[stat.name]
        if v not in (0, 1):
            raise ValueError(f"Verdict for {stat.name} must be 0, 1, or None; got {v}")
        x_tk = 1.0 if v == 1 else -1.0
        w_k = stat.log_odds_weight
        if w_k < 0.0:
            anti_experts.append(stat.name)
        logit += x_tk * w_k
        active += 1

    return logit, _sigmoid(logit), active, anti_experts


def calibrated_jury_error_bound(accuracies: Sequence[float]) -> Tuple[List[float], float]:
    """Calibrated Jury Theorem (arXiv:2605.09702 Theorem 1, Eq. 10).

    C_k = -0.5 * ln(1 - (2*p_k - 1)^2); Pr(delta_K != Y) <= 0.5 * exp(-sum C_k).
    Symmetric around 0.5: C(0.3) == C(0.7).
    """
    c_values: List[float] = []
    for p_k in accuracies:
        if not (0.0 < p_k < 1.0):
            raise ValueError("Each verifier accuracy p_k must be strictly in (0, 1)")
        margin_sq = (2.0 * p_k - 1.0) ** 2
        c_k = -0.5 * math.log(1.0 - margin_sq)
        c_values.append(c_k)
    bound = 0.5 * math.exp(-sum(c_values))
    return c_values, bound


def beta_calibrate_probability(
    p: float,
    a: float = 1.0,
    b: float = -1.0,
    c: float = 0.0,
    eps: float = 0.001,
) -> float:
    """Beta Calibration transform (arXiv:2605.09702 Eq. 4).

    Clips p into [eps, 1 - eps] and computes sigmoid(a*ln(p) + b*ln(1-p) + c).
    Default (a=1, b=-1, c=0) is the exact identity on [eps, 1-eps].
    """
    p_clip = min(max(p, eps), 1.0 - eps)
    return _sigmoid(a * math.log(p_clip) + b * math.log(1.0 - p_clip) + c)


def split_conformal_abstain(
    calibrated_prob: float,
    q_hat: float,
) -> Tuple[Tuple[int, ...], str]:
    """Split conformal selective abstention guard for binary verification.

    Nonconformity score s(z) = 1 - P(z). C(x) = {z in {0, 1} : 1 - P(z) <= q_hat}.
    """
    if not (0.0 <= calibrated_prob <= 1.0):
        raise ValueError("calibrated_prob must be in [0, 1]")
    if not (0.0 <= q_hat <= 1.0):
        raise ValueError("q_hat must be in [0, 1]")

    pred_set: List[int] = []
    if (1.0 - (1.0 - calibrated_prob)) <= q_hat + 1e-12:  # s(0) = calibrated_prob
        pred_set.append(0)
    if (1.0 - calibrated_prob) <= q_hat + 1e-12:  # s(1) = 1 - calibrated_prob
        pred_set.append(1)

    pred_tuple = tuple(pred_set)
    if pred_tuple == (1,):
        action = "ACCEPT"
    elif pred_tuple == (0,):
        action = "REJECT"
    else:
        action = "ABSTAIN_ESCALATE"
    return pred_tuple, action


def evaluate_calibrated_verifier_panel(
    verifier_stats: Sequence[VerifierCalibrationStats],
    verdicts: Dict[str, Optional[int]],
    q_hat: float,
    beta_params: Tuple[float, float, float] = (1.0, -1.0, 0.0),
) -> ConformalDecision:
    """End-to-end Bayesian log-odds fusion + Beta calibration + conformal abstention."""
    logit, fused_p, active, anti_experts = fuse_verifiers_log_odds(verifier_stats, verdicts)
    a, b, c = beta_params
    cal_p = beta_calibrate_probability(fused_p, a=a, b=b, c=c)
    pred_set, action = split_conformal_abstain(cal_p, q_hat=q_hat)
    return ConformalDecision(
        raw_logit=logit,
        fused_prob=fused_p,
        calibrated_prob=cal_p,
        prediction_set=pred_set,
        action=action,
        active_verifiers=active,
        anti_expert_flips=anti_experts,
    )


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def run_selftests() -> Tuple[int, int]:
    tests_passed = 0
    total_tests = 12

    # T1: Hoek-Brown (2002) & Hoek-Diederichs (2006) BM1 exact benchmark
    hb = evaluate_hoek_brown(sigma_ci_mpa=80.0, m_i=17.0, gsi=55.0, disturbance_d=0.8, sigma_3_mpa=1.5)
    assert math.isclose(hb.m_b, 1.167240, abs_tol=1e-5), f"m_b mismatch: {hb.m_b}"
    assert math.isclose(hb.s, 0.001094, abs_tol=1e-5), f"s mismatch: {hb.s}"
    assert math.isclose(hb.a, 0.504048, abs_tol=1e-5), f"a mismatch: {hb.a}"
    assert math.isclose(hb.sigma_1_mpa, 13.443354, abs_tol=1e-4), f"sigma_1 mismatch: {hb.sigma_1_mpa}"
    assert math.isclose(hb.sigma_cm_ucs_mpa, 2.573675, abs_tol=1e-4), f"UCS mismatch: {hb.sigma_cm_ucs_mpa}"
    assert math.isclose(hb.sigma_tm_mpa, -0.074960, abs_tol=1e-5), f"sigma_tm mismatch: {hb.sigma_tm_mpa}"
    assert math.isclose(hb.e_rm_mpa, 1540.295181, abs_tol=1e-3), f"E_rm mismatch: {hb.e_rm_mpa}"
    tests_passed += 1

    # T2: Hoek-Brown disturbance D=0 omission trap detection (+806.66% E_rm blowup)
    hb_nod = evaluate_hoek_brown(sigma_ci_mpa=80.0, m_i=17.0, gsi=55.0, disturbance_d=0.0, sigma_3_mpa=1.5)
    audit_d = audit_rock_mechanics_claim(
        claimed_value=hb_nod.e_rm_mpa,
        reference_value=hb.e_rm_mpa,
        metric_name="e_rm_mpa",
        extra_context={"no_d_ref": hb_nod.e_rm_mpa},
    )
    assert not audit_d["passed"]
    assert "HOEK_BROWN_DISTURBANCE_D_OMITTED_TRAP" in audit_d["flags"]
    assert audit_d["rel_error"] > 8.0  # +806.66%
    tests_passed += 1

    # T3: Kirsch (1898) tunnel wall stresses & tensile cracking risk (K=0.25 < 1/3)
    kirsch = evaluate_kirsch_tunnel_wall(p_v_mpa=12.0, k_ratio=0.25, theta_deg=90.0, sigma_tm_mpa=hb.sigma_tm_mpa)
    assert math.isclose(kirsch.sigma_theta_springline_mpa, 33.0, abs_tol=1e-6)
    assert math.isclose(kirsch.sigma_theta_crown_mpa, -3.0, abs_tol=1e-6)
    assert math.isclose(kirsch.sigma_theta_at_angle_mpa, -3.0, abs_tol=1e-6)
    assert kirsch.crown_in_tension and kirsch.tensile_cracking_risk
    tests_passed += 1

    # T4: Barton Q-System BM2 (J_n=9) + 10x kgf/cm^2 vs MPa unit trap detection
    bq = evaluate_barton_q_system(rqd=60.0, j_n=9.0, j_r=1.5, j_a=2.0, j_w=0.66, srf=2.5, span_m=10.0, esr=1.0)
    assert math.isclose(bq.q_value, 1.32, abs_tol=1e-6)
    assert math.isclose(bq.d_e_m, 10.0, abs_tol=1e-6)
    assert math.isclose(bq.p_roof_mpa, 0.121548, abs_tol=1e-5)
    assert math.isclose(bq.p_wall_mpa, 0.089557, abs_tol=1e-5)
    assert not bq.used_low_jn_formula
    audit_b = audit_rock_mechanics_claim(
        claimed_value=bq.p_roof_kgf_cm2,
        reference_value=bq.p_roof_mpa,
        metric_name="p_roof_mpa",
        extra_context={"p_roof_kgf_cm2": bq.p_roof_kgf_cm2},
    )
    assert not audit_b["passed"]
    assert "BARTON_KGF_CM2_AS_MPA_10X_TRAP" in audit_b["flags"]
    tests_passed += 1

    # T5: Barton Q-System low J_n (<9) branch verification (J_n=4 -> factor sqrt(4)/3 = 2/3)
    bq_low = evaluate_barton_q_system(rqd=80.0, j_n=4.0, j_r=2.0, j_a=1.0, j_w=1.0, srf=1.0, span_m=8.0, esr=1.0)
    assert bq_low.used_low_jn_formula
    expected_high_jn = (0.2 / 2.0) * (bq_low.q_value ** (-1.0 / 3.0))
    assert math.isclose(bq_low.p_roof_mpa, expected_high_jn * (2.0 / 3.0), rel_tol=1e-9)
    audit_jn = audit_rock_mechanics_claim(
        claimed_value=expected_high_jn,
        reference_value=bq_low.p_roof_mpa,
        metric_name="p_roof_mpa",
        extra_context={"high_jn_ref": expected_high_jn},
    )
    assert "BARTON_LOW_JN_SQRT_OMITTED_TRAP" in audit_jn["flags"]
    tests_passed += 1

    # T6: IEEE Std 485-2020 UPS sizing BM1 exact benchmark
    ups = evaluate_ieee485_ups_sizing(
        s_kva=125.0,
        power_factor=0.80,
        eta_inv=0.94,
        v_dc_min_v=420.0,
        v_dc_nom_v=480.0,
        autonomy_h=0.5,
        min_temp_c=10.0,
        f_design=1.15,
        eol_capacity_fraction=0.80,
    )
    assert math.isclose(ups.p_load_kw, 100.0, abs_tol=1e-6)
    assert math.isclose(ups.p_dc_kw, 106.382979, abs_tol=1e-4)
    assert math.isclose(ups.i_dc_max_a, 253.292806, abs_tol=1e-4)
    assert math.isclose(ups.i_dc_nom_a, 221.631206, abs_tol=1e-4)
    assert math.isclose(ups.c_base_ah, 126.646403, abs_tol=1e-4)
    assert math.isclose(ups.total_multiplier, 1.710625, abs_tol=1e-6)
    assert math.isclose(ups.c_req_ah, 216.644502, abs_tol=1e-4)
    tests_passed += 1

    # T7: IEEE 485 silent traps: V_DC_nom, aging factor omitted, & compounded naive undersizing
    naive_ah = (100.0 * 1000.0 / 480.0) * 0.5  # 104.1667 Ah (-51.92%)
    aud_nom = audit_battery_sizing_claim(ups.c_req_ah * (420.0 / 480.0), ups)
    aud_age = audit_battery_sizing_claim(ups.c_req_ah / 1.25, ups)
    aud_naive = audit_battery_sizing_claim(naive_ah, ups)
    assert "IEEE485_USED_VDC_NOM_INSTEAD_OF_VDC_MIN" in aud_nom["flags"]
    assert "IEEE485_AGING_FACTOR_OMITTED" in aud_age["flags"]
    assert "IEEE485_COMPOUNDED_SEVERE_UNDERSIZING" in aud_naive["flags"]
    assert math.isclose(aud_naive["rel_error"], -0.51918, abs_tol=1e-3)
    tests_passed += 1

    # T8: Peukert's Law BM2 (lead-acid k=1.20 vs LiFePO4 k=1.04 at 0.5C and 1.0C) + k extraction
    p_la_50 = evaluate_peukert_discharge(100.0, 20.0, 50.0, 1.20)
    p_lfp_50 = evaluate_peukert_discharge(100.0, 20.0, 50.0, 1.04)
    p_la_100 = evaluate_peukert_discharge(100.0, 20.0, 100.0, 1.20)
    assert math.isclose(p_la_50.actual_time_h, 1.261915, abs_tol=1e-4)
    assert math.isclose(p_la_50.effective_capacity_ah, 63.095734, abs_tol=1e-4)
    assert math.isclose(p_la_50.linear_overprediction_pct, 58.489319, abs_tol=1e-3)
    assert math.isclose(p_lfp_50.actual_time_h, 1.823978, abs_tol=1e-4)
    assert math.isclose(p_la_100.actual_time_h, 0.549280, abs_tol=1e-4)
    assert math.isclose(p_la_100.linear_overprediction_pct, 82.056420, abs_tol=1e-3)
    k_ext = extract_peukert_exponent(100.0, 20.0, p_la_50.effective_capacity_ah, p_la_50.actual_time_h)
    assert math.isclose(k_ext, 1.20, abs_tol=1e-6)
    tests_passed += 1

    # T9: arXiv:2605.09702 TC1 — Bayesian One-Coin Log-Odds Fusion with anti-expert flip
    stats = [
        VerifierCalibrationStats("J1", 8, 10),  # w = ln(9/3) = +ln(3)
        VerifierCalibrationStats("J2", 5, 10),  # w = ln(6/6) = 0.0
        VerifierCalibrationStats("J3", 2, 10),  # w = ln(3/9) = -ln(3) (anti-expert)
    ]
    logit, prob, active, anti = fuse_verifiers_log_odds(stats, {"J1": 1, "J2": 1, "J3": 0})
    assert active == 3
    assert anti == ["J3"]
    assert math.isclose(logit, 2.0 * math.log(3.0), abs_tol=1e-9)
    assert math.isclose(prob, 0.90, abs_tol=1e-9)
    tests_passed += 1

    # T10: arXiv:2605.09702 TC2 — Calibrated Jury Theorem symmetry & exact bound
    c_vals, bound = calibrated_jury_error_bound([0.7, 0.3, 0.8])
    assert math.isclose(c_vals[0], c_vals[1], abs_tol=1e-12)
    assert math.isclose(c_vals[0], 0.087177, abs_tol=1e-5)
    assert math.isclose(c_vals[2], 0.223144, abs_tol=1e-5)
    assert math.isclose(bound, 0.336000, abs_tol=1e-5)
    tests_passed += 1

    # T11: arXiv:2605.09702 TC3 — Split Conformal Selective Abstention (empty, singleton, doubleton)
    assert split_conformal_abstain(0.90, q_hat=0.25) == ((1,), "ACCEPT")
    assert split_conformal_abstain(0.12, q_hat=0.25) == ((0,), "REJECT")
    assert split_conformal_abstain(0.60, q_hat=0.25) == ((), "ABSTAIN_ESCALATE")
    assert split_conformal_abstain(0.50, q_hat=0.55) == ((0, 1), "ABSTAIN_ESCALATE")
    tests_passed += 1

    # T12: End-to-end calibrated verifier panel with missing verifier & Beta calibration
    dec = evaluate_calibrated_verifier_panel(
        verifier_stats=stats,
        verdicts={"J1": 1, "J2": None, "J3": 0},
        q_hat=0.25,
        beta_params=(1.0, -1.0, 0.0),
    )
    assert dec.active_verifiers == 2
    assert dec.anti_expert_flips == ["J3"]
    assert math.isclose(dec.calibrated_prob, 0.90, abs_tol=1e-9)
    assert dec.action == "ACCEPT" and dec.prediction_set == (1,)
    tests_passed += 1

    return tests_passed, total_tests


if __name__ == "__main__":
    passed, total = run_selftests()
    print(f"wave175_rock_battery_calib_v10_162 selftests: {passed}/{total} PASS")
    assert passed == total
