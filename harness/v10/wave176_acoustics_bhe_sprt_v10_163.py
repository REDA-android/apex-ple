"""APEX-HERMES v10.163 (Wave 176) — Deterministic Engineering & Compute Governor Guards.

Pure Python 3 stdlib module implementing three verified non-Kaggle guards:
1. Architectural Acoustics & Sound Insulation Guard (ISO 3382 / ISO 12354 / ASTM E90 / ISO 3744):
   - Sabine, Norris-Eyring, and Millington-Sette RT60 with 4*m*V air absorption
   - Room constant R, Hopkins-Stryker-Beranek SPL, and critical distance r_c
   - Normal & field-incidence Mass Law, bending stiffness B, critical coincidence frequency f_c
   - Energy-weighted composite wall TL (catching arithmetic weak-link traps)
   - Logarithmic decibel addition and ISO 3744 background noise subtraction K1
2. Vertical Geothermal Borehole Heat Exchanger (BHE) Guard (ASHRAE / Philippe-Bernier 2010 / Remund / Hellstrom):
   - Exact pure-stdlib exponential integral E1(u) (power series + modified Lentz continued fraction)
   - Transient Infinite Line Source (ILS) response & Fo >= 5 Kelvin/log validity gate
   - Single U-tube borehole thermal resistance R_b = R_g + (R_p + R_conv)/2 (Hellstrom & Paul/Remund A/B/C)
   - Philippe-Bernier (2010) signed 3-pulse borefield sizing equation with sign-consistency guard
3. Wald-SPRT Sequential Consensus Compute Governor (arXiv:2605.19193, Morandi May 2026):
   - Beta log-likelihood ratio with eps-clipping, exact Wald boundaries (A, B),
     Method-of-Moments Beta calibration, hard R_max cap, and KL~0 failure-detection diagnostic
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. ARCHITECTURAL ACOUSTICS & SOUND INSULATION GUARD
# =============================================================================

@dataclass(frozen=True)
class RT60Result:
    sabine_s: float
    eyring_s: float
    surface_absorption_m2: float
    air_absorption_m2: float
    sabine_over_eyring_pct: float
    high_alpha_warning: bool


@dataclass(frozen=True)
class RoomSPLResult:
    room_constant_m2: float
    critical_distance_m: float
    direct_spl_db: float
    reverberant_spl_db: float
    total_spl_db: float


@dataclass(frozen=True)
class MassLawResult:
    tl_normal_db: float
    tl_field_db: float
    bending_stiffness_nm: float
    critical_freq_hz: float


@dataclass(frozen=True)
class CompositeTLResult:
    composite_tl_db: float
    naive_arithmetic_tl_db: float
    overestimate_db: float
    tau_composite: float


@dataclass(frozen=True)
class BackgroundSubtractionResult:
    delta_l_db: float
    k1_db: float
    source_spl_db: float
    iso3744_valid: bool


def evaluate_rt60(
    volume_m3: float,
    surface_area_m2: float,
    alpha_bar: float,
    air_m_inv_m: float = 0.0,
    c0_m_s: float = 343.0,
) -> RT60Result:
    """Sabine & Norris-Eyring RT60 [s] with optional air absorption 4*m*V."""
    if volume_m3 <= 0.0 or surface_area_m2 <= 0.0:
        raise ValueError("volume_m3 and surface_area_m2 must be > 0")
    if not (0.0 < alpha_bar < 1.0):
        raise ValueError("alpha_bar must be in (0, 1)")
    if air_m_inv_m < 0.0 or c0_m_s <= 0.0:
        raise ValueError("air_m_inv_m must be >= 0 and c0_m_s > 0")

    # Standard 0.161 constant at c0 = 343 m/s (24*ln(10)/c0 = 0.161114; standard uses 0.161 at 343 m/s)
    k_rt = 0.161 if abs(c0_m_s - 343.0) < 1e-6 else (24.0 * math.log(10.0) / c0_m_s)
    a_surf = surface_area_m2 * alpha_bar
    a_air = 4.0 * air_m_inv_m * volume_m3
    a_eyring = -surface_area_m2 * math.log(1.0 - alpha_bar)

    rt_sabine = (k_rt * volume_m3) / (a_surf + a_air)
    rt_eyring = (k_rt * volume_m3) / (a_eyring + a_air)
    over_pct = ((rt_sabine - rt_eyring) / rt_eyring) * 100.0

    return RT60Result(
        sabine_s=rt_sabine,
        eyring_s=rt_eyring,
        surface_absorption_m2=a_surf,
        air_absorption_m2=a_air,
        sabine_over_eyring_pct=over_pct,
        high_alpha_warning=(alpha_bar > 0.20),
    )


def evaluate_room_spl(
    lw_db: float,
    q_directivity: float,
    distance_m: float,
    surface_area_m2: float,
    alpha_bar: float,
) -> RoomSPLResult:
    """Room constant R, critical distance r_c, and Hopkins-Stryker-Beranek SPL."""
    if q_directivity <= 0.0 or distance_m <= 0.0 or surface_area_m2 <= 0.0:
        raise ValueError("q_directivity, distance_m, and surface_area_m2 must be > 0")
    if not (0.0 < alpha_bar < 1.0):
        raise ValueError("alpha_bar must be in (0, 1)")

    r_const = (surface_area_m2 * alpha_bar) / (1.0 - alpha_bar)
    r_crit = math.sqrt((q_directivity * r_const) / (16.0 * math.pi))
    dir_term = q_directivity / (4.0 * math.pi * distance_m * distance_m)
    rev_term = 4.0 / r_const

    direct_spl = lw_db + 10.0 * math.log10(dir_term)
    reverb_spl = lw_db + 10.0 * math.log10(rev_term)
    total_spl = lw_db + 10.0 * math.log10(dir_term + rev_term)

    return RoomSPLResult(
        room_constant_m2=r_const,
        critical_distance_m=r_crit,
        direct_spl_db=direct_spl,
        reverberant_spl_db=reverb_spl,
        total_spl_db=total_spl,
    )


def evaluate_mass_law_and_coincidence(
    mass_per_area_kg_m2: float,
    freq_hz: float,
    youngs_modulus_pa: float,
    thickness_m: float,
    poisson_ratio: float,
    c0_m_s: float = 343.0,
) -> MassLawResult:
    """Normal & field-incidence Mass Law TL [dB] and critical coincidence frequency f_c [Hz]."""
    if min(mass_per_area_kg_m2, freq_hz, youngs_modulus_pa, thickness_m, c0_m_s) <= 0.0:
        raise ValueError("Physical parameters must be > 0")
    if not (0.0 <= poisson_ratio < 0.5):
        raise ValueError("poisson_ratio must be in [0, 0.5)")

    tl_norm = 20.0 * math.log10(mass_per_area_kg_m2 * freq_hz) - 42.3
    tl_field = 20.0 * math.log10(mass_per_area_kg_m2 * freq_hz) - 47.3
    bending_b = (youngs_modulus_pa * (thickness_m ** 3)) / (12.0 * (1.0 - poisson_ratio ** 2))
    f_c = ((c0_m_s ** 2) / (2.0 * math.pi)) * math.sqrt(mass_per_area_kg_m2 / bending_b)

    return MassLawResult(
        tl_normal_db=tl_norm,
        tl_field_db=tl_field,
        bending_stiffness_nm=bending_b,
        critical_freq_hz=f_c,
    )


def evaluate_composite_tl(elements: Sequence[Tuple[float, float]]) -> CompositeTLResult:
    """Energy-weighted composite wall transmission loss for (area_m2, tl_db) pairs."""
    if not elements:
        raise ValueError("At least one partition element is required")
    s_tot = sum(area for area, _ in elements)
    if s_tot <= 0.0 or any(area < 0.0 for area, _ in elements):
        raise ValueError("Element areas must be non-negative with positive total")

    tau_comp = sum((area / s_tot) * (10.0 ** (-tl / 10.0)) for area, tl in elements)
    tl_comp = -10.0 * math.log10(tau_comp)
    tl_arith = sum((area / s_tot) * tl for area, tl in elements)

    return CompositeTLResult(
        composite_tl_db=tl_comp,
        naive_arithmetic_tl_db=tl_arith,
        overestimate_db=tl_arith - tl_comp,
        tau_composite=tau_comp,
    )


def decibel_add(levels_db: Sequence[float]) -> float:
    """Logarithmic addition of uncorrelated sound levels [dB]."""
    if not levels_db:
        raise ValueError("levels_db must be non-empty")
    return 10.0 * math.log10(sum(10.0 ** (lvl / 10.0) for lvl in levels_db))


def decibel_background_subtract(l_sb_db: float, l_b_db: float) -> BackgroundSubtractionResult:
    """ISO 3744 background noise subtraction L_s = L_{s+b} - K1."""
    delta_l = l_sb_db - l_b_db
    if delta_l <= 0.0:
        raise ValueError("Source+background level must strictly exceed background level")
    k1 = -10.0 * math.log10(1.0 - 10.0 ** (-delta_l / 10.0))
    return BackgroundSubtractionResult(
        delta_l_db=delta_l,
        k1_db=k1,
        source_spl_db=l_sb_db - k1,
        iso3744_valid=(delta_l >= 3.0),
    )


def audit_acoustics_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    abs_tol: float = 0.5,
    rel_tol: float = 0.03,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit an acoustics calculation and flag common silent LLM traps."""
    flags: List[str] = []
    abs_err = claimed_value - reference_value
    rel_err = abs_err / max(abs(reference_value), 1e-12)

    if extra_context:
        if "sabine_ref" in extra_context and abs(claimed_value - extra_context["sabine_ref"]) <= 0.05 * max(
            abs(extra_context["sabine_ref"]), 1e-6
        ):
            flags.append("SABINE_HIGH_ALPHA_OVERESTIMATE")
        if "no_air_ref" in extra_context and abs(claimed_value - extra_context["no_air_ref"]) <= 0.05 * max(
            abs(extra_context["no_air_ref"]), 1e-6
        ):
            flags.append("AIR_ABSORPTION_4MV_OMITTED")
        if "arithmetic_tl_ref" in extra_context and abs(claimed_value - extra_context["arithmetic_tl_ref"]) <= 0.8:
            flags.append("COMPOSITE_TL_ARITHMETIC_WEAK_LINK_TRAP")
        if "normal_tl_ref" in extra_context and abs(claimed_value - extra_context["normal_tl_ref"]) <= 0.8:
            flags.append("MASS_LAW_NORMAL_INSTEAD_OF_FIELD")
        if "arithmetic_db_sum" in extra_context and abs(claimed_value - extra_context["arithmetic_db_sum"]) <= 1.0:
            flags.append("DECIBEL_ARITHMETIC_ADDITION_TRAP")

    passed = (abs(abs_err) <= abs_tol) or (abs(rel_err) <= rel_tol)
    if not passed and not flags:
        flags.append(f"ACOUSTICS_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 2. VERTICAL GEOTHERMAL BOREHOLE HEAT EXCHANGER (BHE) GUARD
# =============================================================================

EULER_GAMMA = 0.5772156649015328606

REMUND_SHAPE_FACTORS: Dict[str, Tuple[float, float]] = {
    "A": (20.10, -0.9447),  # Pipes touching at center
    "B": (17.44, -0.6052),  # Average spacing
    "C": (21.91, -0.3796),  # Pipes against outer wall
}


def expint_e1(u: float) -> float:
    """Exact exponential integral E1(u) for u > 0 in pure Python 3 stdlib."""
    if u <= 0.0:
        raise ValueError("u must be > 0 for E1(u)")
    if u <= 1.0:
        # Power series: E1(u) = -gamma - ln(u) - sum_{k=1..inf} (-u)^k / (k * k!)
        total = -EULER_GAMMA - math.log(u)
        term = 1.0
        for k in range(1, 100):
            term *= -u / k
            delta = term / k
            total -= delta
            if abs(delta) < 1e-16 * max(abs(total), 1.0):
                break
        return total

    # Modified Lentz continued fraction for u > 1:
    # E1(u) = exp(-u) * [1 / (u + 1 - 1^2/(u + 3 - 2^2/(u + 5 - ...)))]
    tiny = 1e-30
    b = u + 1.0
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        a = -float(i * i)
        b += 2.0
        d = a * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + a / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-u) * h


@dataclass(frozen=True)
class ILSResponseResult:
    fourier_number: float
    u_arg: float
    e1_exact: float
    delta_t_exact_k: float
    delta_t_log_approx_k: float
    log_approx_rel_err_pct: float
    log_approx_valid: bool


@dataclass(frozen=True)
class BoreholeResistanceResult:
    r_conv_mk_w: float
    r_pipe_mk_w: float
    r_grout_mk_w: float
    r_b_mk_w: float
    r_b_missing_div2_mk_w: float
    method: str


@dataclass(frozen=True)
class BHELengthResult:
    total_length_m: float
    numerator_w_mk_w: float
    denominator_k: float
    mode: str  # "cooling" or "heating"


def evaluate_ils_response(
    q_linear_w_m: float,
    k_soil_w_mk: float,
    alpha_soil_m2_s: float,
    radius_m: float,
    time_s: float,
) -> ILSResponseResult:
    """Transient Infinite Line Source (ILS) ground thermal response."""
    if min(k_soil_w_mk, alpha_soil_m2_s, radius_m, time_s) <= 0.0:
        raise ValueError("k_soil, alpha_soil, radius, and time must be > 0")

    fo = (alpha_soil_m2_s * time_s) / (radius_m * radius_m)
    u = 1.0 / (4.0 * fo)
    e1_val = expint_e1(u)
    factor = q_linear_w_m / (4.0 * math.pi * k_soil_w_mk)
    dt_exact = factor * e1_val
    dt_log = factor * (-EULER_GAMMA - math.log(u))
    rel_err_pct = ((dt_log - dt_exact) / dt_exact) * 100.0 if abs(dt_exact) > 1e-12 else 0.0

    return ILSResponseResult(
        fourier_number=fo,
        u_arg=u,
        e1_exact=e1_val,
        delta_t_exact_k=dt_exact,
        delta_t_log_approx_k=dt_log,
        log_approx_rel_err_pct=rel_err_pct,
        log_approx_valid=(fo >= 5.0),
    )


def evaluate_borehole_resistance(
    r_b_m: float,
    r_pi_m: float,
    r_po_m: float,
    k_pipe_w_mk: float,
    k_grout_w_mk: float,
    h_conv_w_m2k: float,
    method: str = "hellstrom",
    shank_spacing_m: Optional[float] = None,
    k_soil_w_mk: Optional[float] = None,
    remund_config: str = "B",
) -> BoreholeResistanceResult:
    """Single U-tube borehole thermal resistance R_b = R_g + (R_p + R_conv)/2."""
    if min(r_b_m, r_pi_m, r_po_m, k_pipe_w_mk, k_grout_w_mk, h_conv_w_m2k) <= 0.0:
        raise ValueError("All geometric and thermal inputs must be > 0")
    if r_pi_m >= r_po_m or r_po_m >= r_b_m:
        raise ValueError("Must satisfy 0 < r_pi_m < r_po_m < r_b_m")

    r_conv = 1.0 / (2.0 * math.pi * r_pi_m * h_conv_w_m2k)
    r_pipe = math.log(r_po_m / r_pi_m) / (2.0 * math.pi * k_pipe_w_mk)

    method_low = method.lower()
    if method_low == "hellstrom":
        if shank_spacing_m is None or k_soil_w_mk is None:
            raise ValueError("Hellstrom method requires shank_spacing_m (L_U) and k_soil_w_mk")
        if shank_spacing_m <= 0.0 or (shank_spacing_m / 2.0) >= r_b_m:
            raise ValueError("Must satisfy 0 < shank_spacing_m/2 < r_b_m")
        sigma = (k_grout_w_mk - k_soil_w_mk) / (k_grout_w_mk + k_soil_w_mk)
        r_grout = (1.0 / (4.0 * math.pi * k_grout_w_mk)) * (
            math.log(r_b_m / r_po_m)
            + math.log(r_b_m / shank_spacing_m)
            + sigma * math.log((r_b_m ** 4) / ((r_b_m ** 4) - ((shank_spacing_m / 2.0) ** 4)))
        )
    elif method_low in ("remund", "paul"):
        cfg = remund_config.upper()
        if cfg not in REMUND_SHAPE_FACTORS:
            raise ValueError("remund_config must be 'A', 'B', or 'C'")
        beta0, beta1 = REMUND_SHAPE_FACTORS[cfg]
        d_ratio = (2.0 * r_b_m) / (2.0 * r_po_m)
        r_grout = 1.0 / (k_grout_w_mk * beta0 * (d_ratio ** beta1))
    else:
        raise ValueError("method must be 'hellstrom' or 'remund'")

    r_b = r_grout + 0.5 * (r_pipe + r_conv)
    r_b_no_div2 = r_grout + (r_pipe + r_conv)

    return BoreholeResistanceResult(
        r_conv_mk_w=r_conv,
        r_pipe_mk_w=r_pipe,
        r_grout_mk_w=r_grout,
        r_b_mk_w=r_b,
        r_b_missing_div2_mk_w=r_b_no_div2,
        method=method_low,
    )


def evaluate_bhe_3pulse_length(
    q_y_w: float,
    q_m_w: float,
    q_h_w: float,
    r_10y_mk_w: float,
    r_1m_mk_w: float,
    r_6h_mk_w: float,
    r_b_mk_w: float,
    t_g_c: float,
    t_m_c: float,
    t_p_c: float = 0.0,
) -> BHELengthResult:
    """Philippe-Bernier (2010) signed 3-pulse vertical borehole sizing equation.

    Sign convention: q > 0 cooling (heat rejection into ground, T_m > T_g, T_p >= 0);
    q < 0 heating (heat extraction from ground, T_m < T_g, T_p <= 0).
    """
    if abs(q_h_w) < 1e-12:
        raise ValueError("q_h_w must be non-zero")
    denom = t_m_c - (t_g_c + t_p_c)
    if abs(denom) < 1e-12:
        raise ValueError("Temperature driving potential T_m - (T_g + T_p) cannot be zero")

    num = q_h_w * r_b_mk_w + q_y_w * r_10y_mk_w + q_m_w * r_1m_mk_w + q_h_w * r_6h_mk_w
    length_m = num / denom
    if length_m <= 0.0:
        raise ValueError(
            "Non-positive borehole length: check cooling/heating sign convention between q and (T_m - T_g - T_p)"
        )

    mode = "cooling" if q_h_w > 0.0 else "heating"
    return BHELengthResult(
        total_length_m=length_m,
        numerator_w_mk_w=num,
        denominator_k=denom,
        mode=mode,
    )


def audit_bhe_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    rel_tol: float = 0.02,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit a geothermal BHE calculation and flag common silent LLM traps."""
    flags: List[str] = []
    rel_err = (claimed_value - reference_value) / max(abs(reference_value), 1e-12)

    if claimed_value < 0.0 and reference_value > 0.0:
        flags.append("BHE_DENOMINATOR_SIGN_FLIP")
    if extra_context:
        if "missing_div2_ref" in extra_context and abs(claimed_value - extra_context["missing_div2_ref"]) / max(
            abs(extra_context["missing_div2_ref"]), 1e-12
        ) < 0.03:
            flags.append("BHE_PARALLEL_LEGS_DIV2_OMITTED")
        if "no_annual_ref" in extra_context and abs(claimed_value - extra_context["no_annual_ref"]) / max(
            abs(extra_context["no_annual_ref"]), 1e-12
        ) < 0.03:
            flags.append("BHE_ANNUAL_IMBALANCE_OMITTED")
        if "log_approx_ref" in extra_context and abs(claimed_value - extra_context["log_approx_ref"]) / max(
            abs(extra_context["log_approx_ref"]), 1e-12
        ) < 0.05:
            flags.append("BHE_LOG_APPROX_LOW_FO_TRAP")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append(f"BHE_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 3. WALD-SPRT SEQUENTIAL CONSENSUS COMPUTE GOVERNOR (arXiv:2605.19193)
# =============================================================================

@dataclass(frozen=True)
class SPRTDecision:
    decision: str  # "consensus", "no-consensus", or "capped"
    rounds: int
    lambda_stat: float
    boundary_a: float
    boundary_b: float
    calibration_failure_diagnostic: bool


def log_beta_fn(alpha: float, beta: float) -> float:
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Beta parameters alpha and beta must be > 0")
    return math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)


def beta_llr(s: float, a0: float, b0: float, a1: float, b1: float, eps: float = 1e-6) -> float:
    """Per-round Beta log-likelihood ratio with eps-clipping (arXiv:2605.19193)."""
    s_clip = min(max(s, eps), 1.0 - eps)
    return (
        (log_beta_fn(a0, b0) - log_beta_fn(a1, b1))
        + (a1 - a0) * math.log(s_clip)
        + (b1 - b0) * math.log(1.0 - s_clip)
    )


def sprt_boundaries(alpha: float = 0.05, beta: float = 0.05) -> Tuple[float, float]:
    """Wald-SPRT decision boundaries A = ln((1-beta)/alpha), B = ln(beta/(1-alpha))."""
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
        raise ValueError("alpha and beta must be in (0, 1)")
    return math.log((1.0 - beta) / alpha), math.log(beta / (1.0 - alpha))


def fit_beta_mom(samples: Sequence[float]) -> Tuple[float, float]:
    """Method-of-Moments Beta(alpha, beta) calibration from disjoint calibration scores."""
    n = len(samples)
    if n < 2:
        raise ValueError("At least 2 calibration samples are required")
    mu = sum(samples) / n
    var = sum((x - mu) ** 2 for x in samples) / (n - 1)
    if not (0.0 < mu < 1.0) or var <= 0.0:
        raise ValueError("Calibration samples must have 0 < mean < 1 and positive variance")
    common = (mu * (1.0 - mu) / var) - 1.0
    if common <= 0.0:
        raise ValueError("Sample variance exceeds Beta ceiling mu*(1-mu)")
    return mu * common, (1.0 - mu) * common


def run_sequential_consensus(
    scores: Sequence[float],
    a0: float,
    b0: float,
    a1: float,
    b1: float,
    alpha: float = 0.05,
    beta: float = 0.05,
    r_max: int = 8,
    eps: float = 1e-6,
) -> SPRTDecision:
    """Wald-SPRT multi-agent debate / verifier compute governor (arXiv:2605.19193)."""
    if r_max < 1:
        raise ValueError("r_max must be >= 1")
    bound_a, bound_b = sprt_boundaries(alpha, beta)
    lam = 0.0
    for r, s in enumerate(scores[:r_max], start=1):
        lam += beta_llr(s, a0, b0, a1, b1, eps=eps)
        if lam >= bound_a:
            return SPRTDecision("consensus", r, lam, bound_a, bound_b, False)
        if lam <= bound_b:
            return SPRTDecision("no-consensus", r, lam, bound_a, bound_b, False)
    rounds_used = min(len(scores), r_max)
    return SPRTDecision(
        decision="capped",
        rounds=rounds_used,
        lambda_stat=lam,
        boundary_a=bound_a,
        boundary_b=bound_b,
        calibration_failure_diagnostic=(rounds_used == r_max),
    )


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def run_selftests() -> Tuple[int, int]:
    tests_passed = 0
    total_tests = 12

    # T1: Sabine vs Norris-Eyring high-alpha benchmark (V=144, S=180, alpha=0.50 -> +38.63%)
    rt1 = evaluate_rt60(volume_m3=144.0, surface_area_m2=180.0, alpha_bar=0.50)
    assert math.isclose(rt1.eyring_s, 0.1858, abs_tol=5e-4)
    assert math.isclose(rt1.sabine_s, 0.2576, abs_tol=5e-4)
    assert math.isclose(rt1.sabine_over_eyring_pct, 38.63, abs_tol=0.05)
    assert rt1.high_alpha_warning
    aud_rt = audit_acoustics_claim(rt1.sabine_s, rt1.eyring_s, "rt60_eyring", abs_tol=0.01, extra_context={"sabine_ref": rt1.sabine_s})
    assert "SABINE_HIGH_ALPHA_OVERESTIMATE" in aud_rt["flags"]
    tests_passed += 1

    # T2: Large auditorium 4 kHz air absorption 4*m*V benchmark (V=20000, S=4800, alpha=0.25, m=0.0121)
    rt_air = evaluate_rt60(volume_m3=20000.0, surface_area_m2=4800.0, alpha_bar=0.25, air_m_inv_m=0.0121)
    rt_noair = evaluate_rt60(volume_m3=20000.0, surface_area_m2=4800.0, alpha_bar=0.25, air_m_inv_m=0.0)
    assert math.isclose(rt_air.air_absorption_m2, 968.0, abs_tol=1e-6)
    assert math.isclose(rt_air.sabine_s, 1.4852, abs_tol=5e-4)
    assert math.isclose(rt_air.eyring_s, 1.3709, abs_tol=5e-4)
    aud_air = audit_acoustics_claim(rt_noair.eyring_s, rt_air.eyring_s, "rt60_4khz", abs_tol=0.05, extra_context={"no_air_ref": rt_noair.eyring_s})
    assert "AIR_ABSORPTION_4MV_OMITTED" in aud_air["flags"]
    tests_passed += 1

    # T3: Room constant R, critical distance r_c, and direct+reverberant SPL
    spl = evaluate_room_spl(lw_db=95.0, q_directivity=2.0, distance_m=10.0, surface_area_m2=600.0, alpha_bar=0.30)
    assert math.isclose(spl.room_constant_m2, 257.1429, abs_tol=1e-3)
    assert math.isclose(spl.critical_distance_m, 3.1987, abs_tol=1e-3)
    assert math.isclose(spl.total_spl_db, 77.34, abs_tol=0.02)
    assert math.isclose(spl.direct_spl_db, 67.02, abs_tol=0.02)
    tests_passed += 1

    # T4: Mass Law, critical coincidence frequency, composite wall weak-link trap, & ISO 3744 dB math
    ml = evaluate_mass_law_and_coincidence(480.0, 500.0, 30e9, 0.200, 0.20)
    assert math.isclose(ml.tl_normal_db, 65.30, abs_tol=0.02)
    assert math.isclose(ml.tl_field_db, 60.30, abs_tol=0.02)
    assert math.isclose(ml.critical_freq_hz, 89.88, abs_tol=0.05)
    comp = evaluate_composite_tl([(18.0, 50.0), (2.0, 25.0)])
    assert math.isclose(comp.composite_tl_db, 34.88, abs_tol=0.02)
    assert math.isclose(comp.naive_arithmetic_tl_db, 47.50, abs_tol=0.01)
    assert math.isclose(decibel_add([70.0, 70.0, 73.0]), 76.0155, abs_tol=1e-3)
    bg = decibel_background_subtract(72.0, 67.0)
    assert math.isclose(bg.k1_db, 1.6509, abs_tol=1e-3) and math.isclose(bg.source_spl_db, 70.3491, abs_tol=1e-3) and bg.iso3744_valid
    assert not decibel_background_subtract(69.0, 67.0).iso3744_valid
    tests_passed += 1

    # T5: Pure-stdlib Exponential Integral E1(u) accuracy across 5 orders of magnitude
    assert math.isclose(expint_e1(1e-6), 13.23829589306, rel_tol=1e-10)
    assert math.isclose(expint_e1(0.10), 1.822923958419, rel_tol=1e-10)
    assert math.isclose(expint_e1(1.0), 0.2193839343955, rel_tol=1e-10)
    assert math.isclose(expint_e1(5.0), 1.148295591275e-3, rel_tol=1e-10)
    assert math.isclose(expint_e1(20.0), 9.835525290650e-11, rel_tol=1e-9)
    tests_passed += 1

    # T6: Transient ILS Thermal Response Test & low-Fo log-approx failure gate
    ils_1h = evaluate_ils_response(50.0, 2.0, 0.086 / 86400.0, 0.060, 3600.0)
    ils_24h = evaluate_ils_response(50.0, 2.0, 0.086 / 86400.0, 0.060, 86400.0)
    assert not ils_1h.log_approx_valid and math.isclose(ils_1h.delta_t_exact_k, 2.0703, abs_tol=5e-4)
    assert math.isclose(ils_1h.log_approx_rel_err_pct, -22.70, abs_tol=0.1)
    assert ils_24h.log_approx_valid and math.isclose(ils_24h.delta_t_exact_k, 7.9437, abs_tol=5e-4)
    tests_passed += 1

    # T7: Borehole thermal resistance R_b — Hellstrom & Paul/Remund A/B/C (Philippe-Bernier BM1)
    rb_h = evaluate_borehole_resistance(0.060, 0.0137, 0.0167, 0.42, 1.50, 1000.0, method="hellstrom", shank_spacing_m=0.0511, k_soil_w_mk=2.0)
    rb_b = evaluate_borehole_resistance(0.060, 0.0137, 0.0167, 0.42, 1.50, 1000.0, method="remund", remund_config="B")
    assert math.isclose(rb_h.r_conv_mk_w, 0.01162, abs_tol=2e-4)
    assert math.isclose(rb_h.r_pipe_mk_w, 0.07504, abs_tol=2e-4)
    assert math.isclose(rb_h.r_grout_mk_w, 0.07611, abs_tol=2e-4)
    assert math.isclose(rb_h.r_b_mk_w, 0.11944, abs_tol=2e-4)
    assert math.isclose(rb_b.r_b_mk_w, 0.12622, abs_tol=2e-4)
    tests_passed += 1

    # T8: Philippe-Bernier (2010) 3-pulse cooling & heating benchmarks + silent trap audit
    bhe_cool = evaluate_bhe_3pulse_length(1500.0, 6000.0, 12000.0, 0.19084, 0.18021, 0.11446, rb_h.r_b_mk_w, 15.0, 42.581, 0.0)
    assert bhe_cool.mode == "cooling" and math.isclose(bhe_cool.total_length_m, 151.35, abs_tol=0.1)
    bhe_nodiv2 = evaluate_bhe_3pulse_length(1500.0, 6000.0, 12000.0, 0.19084, 0.18021, 0.11446, rb_h.r_b_missing_div2_mk_w, 15.0, 42.581, 0.0)
    aud_bhe = audit_bhe_claim(bhe_nodiv2.total_length_m, bhe_cool.total_length_m, "L_m", extra_context={"missing_div2_ref": bhe_nodiv2.total_length_m})
    assert "BHE_PARALLEL_LEGS_DIV2_OMITTED" in aud_bhe["flags"]
    bhe_heat = evaluate_bhe_3pulse_length(-1762.0, -100000.0, -392250.0, 0.16964, 0.16004, 0.10086, 0.10087, 12.41, 2.751, -0.2394)
    assert bhe_heat.mode == "heating" and math.isclose(bhe_heat.total_length_m, 10131.07, abs_tol=5.0)
    tests_passed += 1

    # T9: arXiv:2605.19193 TC1 — Wald-SPRT single-round consensus & no-consensus (MMLU planning)
    dec_hi = run_sequential_consensus([0.85], 3.5, 6.0, 6.0, 3.0)
    dec_lo = run_sequential_consensus([0.20], 3.5, 6.0, 6.0, 3.0)
    assert math.isclose(dec_hi.boundary_a, 2.944439, abs_tol=1e-5)
    assert dec_hi.decision == "consensus" and dec_hi.rounds == 1 and math.isclose(dec_hi.lambda_stat, 4.708159, abs_tol=1e-4)
    assert dec_lo.decision == "no-consensus" and dec_lo.rounds == 1 and math.isclose(dec_lo.lambda_stat, -3.931068, abs_tol=1e-4)
    tests_passed += 1

    # T10: arXiv:2605.19193 TC2 — Multi-round accumulation to no-consensus
    dec_multi = run_sequential_consensus([0.40, 0.35, 0.42, 0.38, 0.35], 3.5, 6.0, 6.0, 3.0)
    assert dec_multi.decision == "no-consensus" and dec_multi.rounds == 2
    assert math.isclose(dec_multi.lambda_stat, -3.244265, abs_tol=1e-4)
    tests_passed += 1

    # T11: arXiv:2605.19193 TC3 — eps-clipping at s=1.0 (GSM8K) & R_max=8 cap diagnostic (MMLU KL~0)
    dec_gsm = run_sequential_consensus([1.00], 13.21, 21.25, 0.55, 0.10, eps=1e-6)
    assert dec_gsm.decision == "consensus" and dec_gsm.rounds == 1 and math.isclose(dec_gsm.lambda_stat, 266.729623, abs_tol=1e-3)
    dec_cap = run_sequential_consensus([0.95] * 8, 2.65, 0.14, 1.26, 0.10, r_max=8, eps=1e-6)
    assert dec_cap.decision == "capped" and dec_cap.rounds == 8 and dec_cap.calibration_failure_diagnostic
    assert math.isclose(dec_cap.lambda_stat, -2.318258, abs_tol=1e-4)
    tests_passed += 1

    # T12: arXiv:2605.19193 Method-of-Moments Beta calibration verification
    a_hat, b_hat = fit_beta_mom([0.82, 0.91, 0.76, 0.88, 0.95, 0.79, 0.84, 0.90])
    assert math.isclose(a_hat, 24.2478, abs_tol=1e-3)
    assert math.isclose(b_hat, 4.0708, abs_tol=1e-3)
    tests_passed += 1

    return tests_passed, total_tests


if __name__ == "__main__":
    passed, total = run_selftests()
    print(f"wave176_acoustics_bhe_sprt_v10_163 selftests: {passed}/{total} PASS")
    assert passed == total
