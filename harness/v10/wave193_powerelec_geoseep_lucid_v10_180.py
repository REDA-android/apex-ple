"""
APEX-HERMES v10.180 (Wave 193) — Deterministic Verification Guards:
  1. Power Electronics: DC-DC Converters (Buck, Boost, Inverting Buck-Boost) CCM/DCM & Ripple (SI)
     - Erickson & Maksimovic (Fundamentals of Power Electronics 3rd ed.), Mohan/Undeland/Robbins,
       MIT OCW 6.334/6.622, Texas Instruments SLVA477 / SLVA372 / SLVA721, CSU ECE 562
     - Exact K = 2*L*f_s/R vs K_crit(D) with IEEE-754 boundary tolerance, exact CCM/DCM gain M,
       inductor ripple delta_iL_pp, capacitor ripple delta_vC_pp (CCM & DCM), and continuity proof
  2. Groundwater Hydraulics & Geotechnical Seepage / 1D Consolidation (SI)
     - USACE EM 1110-2-1901 / EM 1110-2-1913, USGS Circular 1224 / TWRI 3-B2 / OFR 90-183,
       Freeze & Cherry, MIT OCW 1.361 / 1.72, Todd & Mays, Das & Sobhan
     - Darcy flux vs seepage velocity, confined Thiem & unconfined Dupuit-Forchheimer wells,
       critical hydraulic gradient & piping FS, Terzaghi 1D consolidation Fourier series & inverse
  3. LUCID: Statistically Grounded Self-Correction for LLM Reasoning Evaluation (arXiv:2611.31595)
     - Marginal calibration gap, unsound-step F1_-, false-alarm rate (FAR), 2-stage Skip/Keep/Rollback
       gate, DSL doubly-robust pseudo-outcome Y_tilde, and logistic regression score moment.

Pure Python 3 standard library only (zero external dependencies).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


# ============================================================================
# PART 1: POWER ELECTRONICS — DC-DC CONVERTERS (CCM/DCM & RIPPLE, SI)
# ============================================================================
@dataclass(frozen=True)
class DcDcConverterResult:
    topology: str
    mode: str  # "CCM" or "DCM"
    k_param: float
    k_crit: float
    gain_m: float
    v_out_v: float  # Signed (negative for inverting buck-boost)
    i_out_a: float  # Magnitude |V_o| / R
    i_l_avg_a: float
    delta_il_pp_a: float
    i_l_peak_a: float
    d2_off_duty: float
    delta_vc_pp_v: float


def powerelec_dcdc_converter(
    topology: str,
    v_in_v: float,
    duty_d: float,
    inductance_h: float,
    capacitance_f: float,
    load_r_ohm: float,
    freq_sw_hz: float,
    boundary_tol: float = 1e-12,
) -> DcDcConverterResult:
    """Ideal lossless Buck, Boost, or Inverting Buck-Boost steady-state CCM/DCM guard."""
    if min(v_in_v, inductance_h, capacitance_f, load_r_ohm, freq_sw_hz) <= 0.0:
        raise ValueError("v_in_v, L, C, R, and f_s must all be strictly positive")
    if not (0.0 < duty_d < 1.0):
        raise ValueError(f"Duty cycle D must be in (0, 1), got {duty_d}")

    topo = topology.lower().replace("-", "_")
    k_param = (2.0 * inductance_h * freq_sw_hz) / load_r_ohm

    if topo == "buck":
        k_crit = 1.0 - duty_d
        is_ccm = k_param + boundary_tol >= k_crit
        mode = "CCM" if is_ccm else "DCM"
        if is_ccm:
            gain_m = duty_d
            v_mag = gain_m * v_in_v
            i_out = v_mag / load_r_ohm
            i_l_avg = i_out
            di_pp = ((v_in_v - v_mag) * duty_d) / (inductance_h * freq_sw_hz)
            i_l_pk = i_l_avg + 0.5 * di_pp
            d2 = 1.0 - duty_d
            dv_pp = di_pp / (8.0 * capacitance_f * freq_sw_hz)
        else:
            gain_m = 2.0 / (1.0 + math.sqrt(1.0 + (4.0 * k_param) / (duty_d * duty_d)))
            v_mag = gain_m * v_in_v
            i_out = v_mag / load_r_ohm
            di_pp = ((v_in_v - v_mag) * duty_d) / (inductance_h * freq_sw_hz)
            i_l_pk = di_pp
            d2 = duty_d * (1.0 - gain_m) / gain_m
            i_l_avg = 0.5 * i_l_pk * (duty_d + d2)
            dv_pp = (((i_l_pk - i_out) ** 2) / (2.0 * i_l_pk)) * (
                (duty_d + d2) / (capacitance_f * freq_sw_hz)
            )
        v_signed = v_mag

    elif topo == "boost":
        k_crit = duty_d * ((1.0 - duty_d) ** 2)
        is_ccm = k_param + boundary_tol >= k_crit
        mode = "CCM" if is_ccm else "DCM"
        di_pp = (v_in_v * duty_d) / (inductance_h * freq_sw_hz)
        if is_ccm:
            gain_m = 1.0 / (1.0 - duty_d)
            v_mag = gain_m * v_in_v
            i_out = v_mag / load_r_ohm
            i_l_avg = i_out / (1.0 - duty_d)
            i_l_pk = i_l_avg + 0.5 * di_pp
            d2 = 1.0 - duty_d
            dv_pp = (i_out * duty_d) / (capacitance_f * freq_sw_hz)
        else:
            gain_m = 0.5 * (1.0 + math.sqrt(1.0 + (4.0 * duty_d * duty_d) / k_param))
            v_mag = gain_m * v_in_v
            i_out = v_mag / load_r_ohm
            i_l_pk = di_pp
            d2 = duty_d / (gain_m - 1.0)
            i_l_avg = 0.5 * i_l_pk * (duty_d + d2)
            dv_pp = (((i_l_pk - i_out) ** 2) / (2.0 * i_l_pk)) * (
                d2 / (capacitance_f * freq_sw_hz)
            )
        v_signed = v_mag

    elif topo in ("buck_boost", "inverting_buck_boost"):
        topo = "inverting_buck_boost"
        k_crit = (1.0 - duty_d) ** 2
        is_ccm = k_param + boundary_tol >= k_crit
        mode = "CCM" if is_ccm else "DCM"
        di_pp = (v_in_v * duty_d) / (inductance_h * freq_sw_hz)
        if is_ccm:
            gain_m = duty_d / (1.0 - duty_d)
            v_mag = gain_m * v_in_v
            i_out = v_mag / load_r_ohm
            i_l_avg = i_out / (1.0 - duty_d)
            i_l_pk = i_l_avg + 0.5 * di_pp
            d2 = 1.0 - duty_d
            dv_pp = (i_out * duty_d) / (capacitance_f * freq_sw_hz)
        else:
            gain_m = duty_d / math.sqrt(k_param)
            v_mag = gain_m * v_in_v
            i_out = v_mag / load_r_ohm
            i_l_pk = di_pp
            d2 = math.sqrt(k_param)
            i_l_avg = 0.5 * i_l_pk * (duty_d + d2)
            dv_pp = (((i_l_pk - i_out) ** 2) / (2.0 * i_l_pk)) * (
                d2 / (capacitance_f * freq_sw_hz)
            )
        v_signed = -v_mag
    else:
        raise ValueError(f"Unsupported topology: {topology}")

    return DcDcConverterResult(
        topology=topo,
        mode=mode,
        k_param=k_param,
        k_crit=k_crit,
        gain_m=gain_m,
        v_out_v=v_signed,
        i_out_a=i_out,
        i_l_avg_a=i_l_avg,
        delta_il_pp_a=di_pp,
        i_l_peak_a=i_l_pk,
        d2_off_duty=d2,
        delta_vc_pp_v=dv_pp,
    )


# ============================================================================
# PART 2: GROUNDWATER HYDRAULICS & GEOTECHNICAL SEEPAGE / CONSOLIDATION (SI)
# ============================================================================
@dataclass(frozen=True)
class DarcySeepageResult:
    porosity_n: float
    darcy_flux_m_s: float
    discharge_q_m3_s: float
    seepage_velocity_m_s: float


def geo_darcy_seepage(
    k_m_s: float,
    hydraulic_gradient: float,
    area_m2: float,
    void_ratio_e: float,
) -> DarcySeepageResult:
    """Darcy discharge flux v_d, flow rate Q, and actual pore seepage velocity v_s = v_d / n."""
    if k_m_s <= 0.0 or hydraulic_gradient < 0.0 or area_m2 <= 0.0 or void_ratio_e <= 0.0:
        raise ValueError("Require k > 0, i >= 0, A > 0, void_ratio e > 0")
    n = void_ratio_e / (1.0 + void_ratio_e)
    v_d = k_m_s * hydraulic_gradient
    q = v_d * area_m2
    v_s = v_d / n
    return DarcySeepageResult(
        porosity_n=n,
        darcy_flux_m_s=v_d,
        discharge_q_m3_s=q,
        seepage_velocity_m_s=v_s,
    )


def geo_thiem_confined_well_q(
    k_m_s: float,
    thickness_b_m: float,
    r1_m: float,
    r2_m: float,
    h1_m: float,
    h2_m: float,
) -> float:
    """Steady-state confined aquifer well discharge Q [m^3/s] via Thiem equation."""
    if k_m_s <= 0.0 or thickness_b_m <= 0.0:
        raise ValueError("Require K > 0 and thickness b > 0")
    if not (0.0 < r1_m < r2_m):
        raise ValueError("Require 0 < r1 < r2")
    if h2_m <= h1_m:
        raise ValueError("Require h2 > h1 for pumping well")
    return (2.0 * math.pi * k_m_s * thickness_b_m * (h2_m - h1_m)) / math.log(r2_m / r1_m)


def geo_dupuit_unconfined_well_q(
    k_m_s: float,
    r1_m: float,
    r2_m: float,
    h1_m: float,
    h2_m: float,
) -> float:
    """Steady-state unconfined aquifer well discharge Q [m^3/s] via Dupuit-Forchheimer."""
    if k_m_s <= 0.0:
        raise ValueError("Require K > 0")
    if not (0.0 < r1_m < r2_m):
        raise ValueError("Require 0 < r1 < r2")
    if not (0.0 < h1_m < h2_m):
        raise ValueError("Require 0 < h1 < h2")
    return (math.pi * k_m_s * (h2_m * h2_m - h1_m * h1_m)) / math.log(r2_m / r1_m)


@dataclass(frozen=True)
class PipingSafetyResult:
    i_critical: float
    fs_piping: float
    status: str  # "UNSAFE", "WARNING", or "SAFE"


def geo_piping_safety(
    specific_gravity_gs: float,
    void_ratio_e: float,
    i_exit: float,
) -> PipingSafetyResult:
    """Critical hydraulic gradient i_c = (G_s - 1)/(1 + e) and piping safety factor."""
    if specific_gravity_gs <= 1.0 or void_ratio_e <= 0.0 or i_exit <= 0.0:
        raise ValueError("Require G_s > 1, void_ratio e > 0, i_exit > 0")
    ic = (specific_gravity_gs - 1.0) / (1.0 + void_ratio_e)
    fs = ic / i_exit
    if fs < 1.0:
        status = "UNSAFE"
    elif fs < 3.0:
        status = "WARNING"
    else:
        status = "SAFE"
    return PipingSafetyResult(i_critical=ic, fs_piping=fs, status=status)


def geo_terzaghi_u_from_tv(tv: float, n_terms: int = 200) -> float:
    """Exact Fourier series average degree of consolidation U(T_v) in [0, 1]."""
    if tv < 0.0:
        raise ValueError(f"Time factor T_v must be >= 0, got {tv}")
    if tv == 0.0:
        return 0.0
    s = 0.0
    for m in range(n_terms):
        big_m = 0.5 * math.pi * (2 * m + 1)
        term = (2.0 / (big_m * big_m)) * math.exp(-(big_m * big_m) * tv)
        s += term
        if term < 1e-16:
            break
    return max(0.0, min(1.0, 1.0 - s))


def geo_terzaghi_tv_from_u(u_target: float) -> float:
    """Monotonic bisection inverse T_v(U) for exact Terzaghi 1D consolidation."""
    if not (0.0 <= u_target < 1.0):
        raise ValueError(f"Require 0 <= U < 1, got {u_target}")
    if u_target == 0.0:
        return 0.0
    lo, hi = 0.0, 1.0
    while geo_terzaghi_u_from_tv(hi) < u_target:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if geo_terzaghi_u_from_tv(mid) < u_target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def geo_terzaghi_consolidation_time_s(
    layer_thickness_h_m: float,
    cv_m2_s: float,
    u_target: float,
    double_drainage: bool = True,
) -> Tuple[float, float, float]:
    """Return (H_dr [m], T_v, consolidation time t [s]) with double/single drainage guard."""
    if layer_thickness_h_m <= 0.0 or cv_m2_s <= 0.0:
        raise ValueError("Require layer thickness H > 0 and c_v > 0")
    h_dr = 0.5 * layer_thickness_h_m if double_drainage else layer_thickness_h_m
    tv = geo_terzaghi_tv_from_u(u_target)
    t_s = (tv * h_dr * h_dr) / cv_m2_s
    return h_dr, tv, t_s


# ============================================================================
# PART 3: LUCID — STATISTICALLY GROUNDED SELF-CORRECTION (arXiv:2611.31595)
# ============================================================================
@dataclass(frozen=True)
class LucidCalibrationMetrics:
    signed_gap: float
    abs_gap: float
    f1_unsound: float
    false_alarm_rate: float


def lucid_calibration_metrics(
    y_true: Sequence[int],
    y_hat: Sequence[int],
) -> LucidCalibrationMetrics:
    """Compute signed/absolute marginal calibration gap, unsound-step F1_-, and FAR."""
    n = len(y_true)
    if n == 0 or len(y_hat) != n:
        raise ValueError("y_true and y_hat must have the same non-zero length")
    signed_gap = sum(yh - yt for yt, yh in zip(y_true, y_hat)) / n
    tp_neg = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 0 and yh == 0)
    fp_neg = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 1 and yh == 0)
    fn_neg = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 0 and yh == 1)
    n_sound = sum(1 for yt in y_true if yt == 1)
    denom_f1 = 2 * tp_neg + fp_neg + fn_neg
    f1_neg = (2.0 * tp_neg / denom_f1) if denom_f1 > 0 else 0.0
    far = (fp_neg / n_sound) if n_sound > 0 else 0.0
    return LucidCalibrationMetrics(
        signed_gap=signed_gap,
        abs_gap=abs(signed_gap),
        f1_unsound=f1_neg,
        false_alarm_rate=far,
    )


def lucid_two_stage_gate(
    abs_gap_base: float,
    abs_gap_regraded: float,
    tau_skip: float = 0.02,
    eps_margin: float = 0.0,
) -> str:
    """LUCID 2-stage pre-/post-check gate: returns 'SKIP', 'KEEP', or 'ROLLBACK'."""
    if abs_gap_base < 0.0 or abs_gap_regraded < 0.0 or tau_skip < 0.0 or eps_margin < 0.0:
        raise ValueError("Gaps, tau_skip, and eps_margin must be >= 0")
    if abs_gap_base <= tau_skip:
        return "SKIP"
    if abs_gap_regraded < abs_gap_base - eps_margin:
        return "KEEP"
    return "ROLLBACK"


def lucid_dsl_pseudo_outcomes(
    mu_hat: Sequence[float],
    y_expert: Sequence[float],
    sampled_b: Sequence[int],
    inclusion_pi: Sequence[float],
) -> List[float]:
    """DSL doubly-robust pseudo-outcome: Y_tilde_i = mu_hat_i + (b_i / pi_i) * (Y_i - mu_hat_i)."""
    n = len(mu_hat)
    if not (n > 0 and len(y_expert) == n and len(sampled_b) == n and len(inclusion_pi) == n):
        raise ValueError("All sequences must have the same non-zero length")
    out: List[float] = []
    for mu, y, b, pi in zip(mu_hat, y_expert, sampled_b, inclusion_pi):
        if not (0.0 < pi <= 1.0):
            raise ValueError(f"Inclusion probability pi must be in (0, 1], got {pi}")
        out.append(mu + (b / pi) * (y - mu))
    return out


def lucid_logistic_score(
    x_vec: Sequence[float],
    theta: Sequence[float],
    y_tilde: float,
) -> List[float]:
    """DSL logistic regression score moment u(Y_tilde, X; theta) = X * (Y_tilde - sigma(X^T theta))."""
    if len(x_vec) == 0 or len(x_vec) != len(theta):
        raise ValueError("x_vec and theta must have the same non-zero length")
    z = sum(xi * ti for xi, ti in zip(x_vec, theta))
    sig = 1.0 / (1.0 + math.exp(-z))
    diff = y_tilde - sig
    return [xi * diff for xi in x_vec]


# ============================================================================
# DETERMINISTIC SELF-TESTS (12/12)
# ============================================================================
def _run_selftests() -> None:
    # 1. Buck CCM benchmark
    c1 = powerelec_dcdc_converter("buck", 12.0, 0.4, 47e-6, 22e-6, 5.0, 100e3)
    assert c1.mode == "CCM"
    assert math.isclose(c1.k_param, 1.88, abs_tol=1e-12)
    assert math.isclose(c1.v_out_v, 4.8, abs_tol=1e-12)
    assert math.isclose(c1.delta_il_pp_a, 0.612765957, abs_tol=1e-6)
    assert math.isclose(c1.delta_vc_pp_v, 0.034816248, abs_tol=1e-6)

    # 2. Buck DCM benchmark
    c2 = powerelec_dcdc_converter("buck", 12.0, 0.4, 10e-6, 22e-6, 20.0, 100e3)
    assert c2.mode == "DCM"
    assert math.isclose(c2.gain_m, 0.696662955, abs_tol=1e-6)
    assert math.isclose(c2.v_out_v, 8.35995546, abs_tol=1e-5)
    assert math.isclose(c2.delta_il_pp_a, 1.45601782, abs_tol=1e-5)
    assert math.isclose(c2.i_l_avg_a, c2.i_out_a, abs_tol=1e-12)

    # 3. Boost exact CCM/DCM boundary at D=1/3 (K_crit_max = 4/27) & IEEE-754 ULP guard
    d_boost = 1.0 / 3.0
    l_crit = (4.0 / 27.0) * 10.0 / (2.0 * 100e3)
    c3 = powerelec_dcdc_converter("boost", 12.0, d_boost, l_crit, 47e-6, 10.0, 100e3)
    assert c3.mode == "CCM"  # Boundary tolerance prevents 1-ULP false DCM flip
    assert math.isclose(c3.gain_m, 1.5, abs_tol=1e-12)
    assert math.isclose(c3.v_out_v, 18.0, abs_tol=1e-12)
    assert math.isclose(c3.delta_il_pp_a, 5.4, abs_tol=1e-12)
    assert math.isclose(c3.delta_vc_pp_v, 0.12765957, abs_tol=1e-6)

    # 4. Inverting Buck-Boost DCM benchmark + exact CCM/DCM continuity across topologies
    c4 = powerelec_dcdc_converter("inverting_buck_boost", 12.0, 0.4, 10e-6, 47e-6, 50.0, 100e3)
    assert c4.mode == "DCM"
    assert math.isclose(c4.gain_m, 2.0, abs_tol=1e-12)
    assert math.isclose(c4.v_out_v, -24.0, abs_tol=1e-12)
    assert math.isclose(c4.delta_vc_pp_v, 0.08272340, abs_tol=1e-6)
    # Continuity check at K = K_crit*(1 - 1e-9) vs K_crit*(1 + 1e-9)
    for topo in ("buck", "boost", "inverting_buck_boost"):
        kc = 0.6 if topo == "buck" else (0.4 * 0.36 if topo == "boost" else 0.36)
        l_lo = kc * (1.0 - 1e-8) * 10.0 / (2.0 * 100e3)
        l_hi = kc * (1.0 + 1e-8) * 10.0 / (2.0 * 100e3)
        r_lo = powerelec_dcdc_converter(topo, 12.0, 0.4, l_lo, 47e-6, 10.0, 100e3, boundary_tol=0.0)
        r_hi = powerelec_dcdc_converter(topo, 12.0, 0.4, l_hi, 47e-6, 10.0, 100e3, boundary_tol=0.0)
        assert r_lo.mode == "DCM" and r_hi.mode == "CCM"
        assert math.isclose(r_lo.gain_m, r_hi.gain_m, rel_tol=1e-6)

    # 5. Darcy flux & seepage velocity
    g5 = geo_darcy_seepage(2.5e-4, 0.04, 12.0, 0.65)
    assert math.isclose(g5.porosity_n, 0.3939393939, abs_tol=1e-9)
    assert math.isclose(g5.darcy_flux_m_s, 1.0e-5, abs_tol=1e-12)
    assert math.isclose(g5.discharge_q_m3_s, 1.2e-4, abs_tol=1e-12)
    assert math.isclose(g5.seepage_velocity_m_s, 2.53846154e-5, abs_tol=1e-11)

    # 6. Confined Thiem & unconfined Dupuit-Forchheimer wells
    q_thiem = geo_thiem_confined_well_q(1.5e-4, 15.0, 10.0, 100.0, 22.0, 25.0)
    q_dupuit = geo_dupuit_unconfined_well_q(1.5e-4, 10.0, 100.0, 22.0, 25.0)
    assert math.isclose(q_thiem, 1.84190808e-2, rel_tol=1e-7)
    assert math.isclose(q_dupuit, 2.88565599e-2, rel_tol=1e-7)
    assert math.isclose(q_dupuit / q_thiem, 47.0 / 30.0, rel_tol=1e-12)

    # 7. Critical hydraulic gradient & piping FS
    g7 = geo_piping_safety(2.68, 0.68, 0.40)
    assert math.isclose(g7.i_critical, 1.0, abs_tol=1e-12)
    assert math.isclose(g7.fs_piping, 2.5, abs_tol=1e-12)
    assert g7.status == "WARNING"
    assert geo_piping_safety(2.68, 0.68, 1.20).status == "UNSAFE"
    assert geo_piping_safety(2.68, 0.68, 0.25).status == "SAFE"

    # 8. Terzaghi 1D consolidation (double vs single drainage 4x trap)
    h_dr_d, tv50, t50 = geo_terzaghi_consolidation_time_s(6.0, 2.0e-7, 0.50, double_drainage=True)
    _, tv90, t90_double = geo_terzaghi_consolidation_time_s(6.0, 2.0e-7, 0.90, double_drainage=True)
    _, _, t90_single = geo_terzaghi_consolidation_time_s(6.0, 2.0e-7, 0.90, double_drainage=False)
    assert h_dr_d == 3.0
    assert math.isclose(tv50, 0.196731, abs_tol=1e-5)
    assert math.isclose(tv90, 0.848085, abs_tol=1e-5)
    assert math.isclose(t50 / 86400.0, 102.4639, abs_tol=1e-3)
    assert math.isclose(t90_double / 86400.0, 441.7112, abs_tol=1e-3)
    assert math.isclose(t90_single / t90_double, 4.0, abs_tol=1e-12)

    # 9. LUCID Test 1: Calibration gap, unsound F1_-, FAR & 2-stage Skip/Keep/Rollback gate
    y_true = [1] * 90 + [0] * 10
    y_base = [1] * 76 + [0] * 14 + [0] * 4 + [1] * 6  # TP_-=4, FP_-=14, FN_-=6
    y_1r = [1] * 85 + [0] * 5 + [0] * 4 + [1] * 6  # TP_-=4, FP_-=5, FN_-=6
    m_base = lucid_calibration_metrics(y_true, y_base)
    m_1r = lucid_calibration_metrics(y_true, y_1r)
    assert math.isclose(m_base.signed_gap, -0.08, abs_tol=1e-12)
    assert math.isclose(m_base.f1_unsound, 4.0 * 2 / 28.0, abs_tol=1e-12)
    assert math.isclose(m_base.false_alarm_rate, 14.0 / 90.0, abs_tol=1e-12)
    assert math.isclose(m_1r.abs_gap, 0.01, abs_tol=1e-12)
    assert math.isclose(m_1r.f1_unsound, 8.0 / 19.0, abs_tol=1e-12)
    assert lucid_two_stage_gate(m_base.abs_gap, m_1r.abs_gap, tau_skip=0.02) == "KEEP"
    assert lucid_two_stage_gate(m_base.abs_gap, m_base.abs_gap, tau_skip=0.02) == "ROLLBACK"
    assert lucid_two_stage_gate(m_1r.abs_gap, m_1r.abs_gap, tau_skip=0.02) == "SKIP"

    # 10. LUCID Test 2: DSL doubly-robust exact unbiasedness & 20x variance reduction
    mu_hat = [0.90, 0.80, 0.20, 0.10]
    y_exp = [1.0, 1.0, 0.0, 0.0]
    pis = [0.5, 0.5, 0.5, 0.5]
    dsl_means: List[float] = []
    ht_means: List[float] = []
    for mask in range(16):
        b = [(mask >> k) & 1 for k in range(4)]
        yt = lucid_dsl_pseudo_outcomes(mu_hat, y_exp, b, pis)
        dsl_means.append(sum(yt) / 4.0)
        ht_means.append(sum((bi / 0.5) * yi for bi, yi in zip(b, y_exp)) / 4.0)
    e_dsl = sum(dsl_means) / 16.0
    v_dsl = sum((x - e_dsl) ** 2 for x in dsl_means) / 16.0
    e_ht = sum(ht_means) / 16.0
    v_ht = sum((x - e_ht) ** 2 for x in ht_means) / 16.0
    assert math.isclose(e_dsl, 0.5, abs_tol=1e-12)
    assert math.isclose(e_ht, 0.5, abs_tol=1e-12)
    assert math.isclose(v_dsl, 0.00625, abs_tol=1e-12)
    assert math.isclose(v_ht, 0.125, abs_tol=1e-12)
    assert math.isclose(v_ht / v_dsl, 20.0, abs_tol=1e-12)

    # 11. LUCID Test 3: Logistic regression score moment
    u_vec = lucid_logistic_score([1.0, 0.5], [0.0, 0.0], 1.10)
    assert math.isclose(u_vec[0], 0.6, abs_tol=1e-12)
    assert math.isclose(u_vec[1], 0.3, abs_tol=1e-12)

    # 12. Domain validation guards
    for bad_call in (
        lambda: powerelec_dcdc_converter("buck", 12.0, 1.0, 10e-6, 10e-6, 5.0, 100e3),
        lambda: powerelec_dcdc_converter("cuk", 12.0, 0.5, 10e-6, 10e-6, 5.0, 100e3),
        lambda: geo_thiem_confined_well_q(1e-4, 10.0, 50.0, 10.0, 20.0, 25.0),
        lambda: geo_piping_safety(0.9, 0.5, 0.4),
        lambda: geo_terzaghi_tv_from_u(1.0),
        lambda: lucid_calibration_metrics([], []),
        lambda: lucid_dsl_pseudo_outcomes([0.5], [1.0], [1], [0.0]),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError was not raised")
        except ValueError:
            pass

    print("WAVE 193 (v10.180) POWERELEC + GEOSEEP + LUCID SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    _run_selftests()
