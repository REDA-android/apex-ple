"""
APEX-HERMES v10.187 (Wave 200):
Deterministic Verification Guards & Test-Time Scaling Module:
  1. Microwave Transmission Lines & Rectangular Waveguides (NIST CODATA 2022 / Steer / Pozar, SI)
  2. Geotechnical Deep Foundations (API RP 2GEO alpha-method & FHWA beta-method) & Boussinesq Vertical Stress (SI)
  3. Optimal Aggregation of LLM and PRM Signals — MAP, Logit WV, Linear WV & Logit-KDE (arXiv:2510.13918v2, ICLR 2026)

Pure Python 3 standard library. Zero external dependencies.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple


# =============================================================================
# 1. MICROWAVE TRANSMISSION LINES & RECTANGULAR WAVEGUIDES (SI)
# =============================================================================

C_LIGHT_M_S = 299_792_458.0
ETA0_CODATA_2022_OHM = 376.730313412


@dataclass(frozen=True)
class LosslessTxLineResult:
    gamma_load: complex
    gamma_mag: float
    gamma_phase_deg: float
    vswr: float
    return_loss_db: float
    mismatch_loss_db: float
    z_in_ohm: complex
    quarter_wave_guard_used: bool


def lossless_tx_line(
    z0_ohm: float,
    z_load_ohm: complex,
    length_over_lambda: float,
) -> LosslessTxLineResult:
    """
    Lossless transmission line reflection, VSWR, losses, and input impedance (SI).
      Gamma_L = (Z_L - Z_0) / (Z_L + Z_0)
      VSWR = (1 + |Gamma_L|) / (1 - |Gamma_L|)   (inf if |Gamma_L| == 1)
      RL_dB = -20*log10(|Gamma_L|)               (inf if |Gamma_L| == 0)
      ML_dB = -10*log10(1 - |Gamma_L|^2)         (inf if |Gamma_L| == 1)
      Z_in(l) = Z_0*(Z_L + j*Z_0*tan(bl))/(Z_0 + j*Z_L*tan(bl)),
      with exact quarter-wave guard |cos(bl)| < 1e-15 => Z_in = Z_0^2 / Z_L (or inf if Z_L == 0).
    """
    if z0_ohm <= 0.0:
        raise ValueError("Characteristic impedance z0_ohm must be strictly positive.")
    if z_load_ohm.real < -1e-12:
        raise ValueError("Passive load impedance must satisfy Re(Z_L) >= 0.")
    if length_over_lambda < 0.0:
        raise ValueError("Electrical length length_over_lambda must be non-negative.")

    z0 = complex(z0_ohm, 0.0)
    gamma_l = (z_load_ohm - z0) / (z_load_ohm + z0)
    gmag = abs(gamma_l)
    gphase_deg = math.degrees(cmath.phase(gamma_l))

    if gmag >= 1.0 - 1e-15:
        vswr = float("inf")
        mismatch_loss_db = float("inf")
    else:
        vswr = (1.0 + gmag) / (1.0 - gmag)
        mismatch_loss_db = -10.0 * math.log10(1.0 - gmag * gmag)

    if gmag <= 1e-15:
        return_loss_db = float("inf")
    else:
        return_loss_db = -20.0 * math.log10(gmag)

    beta_l = 2.0 * math.pi * length_over_lambda
    if abs(math.cos(beta_l)) < 1e-15:
        qw_guard = True
        if abs(z_load_ohm) <= 1e-15:
            z_in = complex(float("inf"), 0.0)
        else:
            z_in = (z0 * z0) / z_load_ohm
    else:
        qw_guard = False
        t = math.tan(beta_l)
        z_in = z0 * (z_load_ohm + 1j * z0 * t) / (z0 + 1j * z_load_ohm * t)

    return LosslessTxLineResult(
        gamma_load=gamma_l,
        gamma_mag=gmag,
        gamma_phase_deg=gphase_deg,
        vswr=vswr,
        return_loss_db=return_loss_db,
        mismatch_loss_db=mismatch_loss_db,
        z_in_ohm=z_in,
        quarter_wave_guard_used=qw_guard,
    )


def quarter_wave_transformer(z0_ohm: float, r_load_ohm: float) -> float:
    """Quarter-wave transformer characteristic impedance Z_q = sqrt(Z_0 * R_L)."""
    if z0_ohm <= 0.0 or r_load_ohm <= 0.0:
        raise ValueError("z0_ohm and r_load_ohm must be strictly positive.")
    return math.sqrt(z0_ohm * r_load_ohm)


@dataclass(frozen=True)
class RectangularWaveguideResult:
    mode: str
    f_c_mn_hz: float
    f_c10_hz: float
    f_c_2nd_hz: float
    propagating: bool
    single_mode: bool
    lambda_medium_m: float
    lambda_g_m: float
    beta_rad_m: float
    v_p_m_s: float
    v_g_m_s: float
    z_te_ohm: float


def rectangular_waveguide_te(
    a_m: float,
    b_m: float,
    freq_hz: float,
    eps_r: float = 1.0,
    m: int = 1,
    n: int = 0,
    eta0_ohm: float = ETA0_CODATA_2022_OHM,
) -> RectangularWaveguideResult:
    """
    Rectangular waveguide TE_mn analysis (a > b > 0, non-magnetic mu_r=1, eps_r >= 1, SI).
      f_c(m,n) = (c / (2*sqrt(eps_r))) * sqrt((m/a)^2 + (n/b)^2)
      Strict propagation guard: requires freq_hz > f_c(m,n) (raises ValueError if evanescent).
    """
    if not (a_m > b_m > 0.0):
        raise ValueError("Waveguide dimensions must satisfy a_m > b_m > 0.")
    if freq_hz <= 0.0 or eps_r < 1.0:
        raise ValueError("Require freq_hz > 0 and eps_r >= 1.0.")
    if m < 0 or n < 0 or (m == 0 and n == 0):
        raise ValueError("TE_mn mode indices must satisfy m >= 0, n >= 0, and (m, n) != (0, 0).")

    sqrt_eps = math.sqrt(eps_r)
    v_medium = C_LIGHT_M_S / sqrt_eps
    f_c_mn = (v_medium / 2.0) * math.sqrt((m / a_m) ** 2 + (n / b_m) ** 2)
    f_c10 = v_medium / (2.0 * a_m)
    f_c20 = v_medium / a_m
    f_c01 = v_medium / (2.0 * b_m)
    f_c_2nd = min(f_c20, f_c01)

    if freq_hz <= f_c_mn:
        raise ValueError(
            f"Evanescent/cutoff rejection for TE{m}{n}: "
            f"f={freq_hz/1e9:.6f} GHz <= f_c={f_c_mn/1e9:.6f} GHz."
        )

    s = math.sqrt(1.0 - (f_c_mn / freq_hz) ** 2)
    lam = v_medium / freq_hz
    lam_g = lam / s
    beta = (2.0 * math.pi) / lam_g
    v_p = v_medium / s
    v_g = v_medium * s
    z_te = (eta0_ohm / sqrt_eps) / s

    return RectangularWaveguideResult(
        mode=f"TE{m}{n}",
        f_c_mn_hz=f_c_mn,
        f_c10_hz=f_c10,
        f_c_2nd_hz=f_c_2nd,
        propagating=True,
        single_mode=(f_c10 < freq_hz < f_c_2nd),
        lambda_medium_m=lam,
        lambda_g_m=lam_g,
        beta_rad_m=beta,
        v_p_m_s=v_p,
        v_g_m_s=v_g,
        z_te_ohm=z_te,
    )


# =============================================================================
# 2. GEOTECHNICAL DEEP FOUNDATIONS (ALPHA/BETA PILES) & BOUSSINESQ STRESS (SI)
# =============================================================================

@dataclass(frozen=True)
class CohesivePileResult:
    psi: float
    alpha: float
    fs_kpa: float
    qb_kpa: float
    Qs_kn: float
    Qb_kn: float
    Qu_kn: float
    Qa_kn: float


def pile_capacity_alpha_cohesive(
    diameter_m: float,
    length_m: float,
    su_shaft_kpa: float,
    sigma_v_eff_shaft_kpa: float,
    su_base_kpa: float,
    nc: float = 9.0,
    fs: float = 2.5,
) -> CohesivePileResult:
    """
    API RP 2GEO alpha-method axial pile capacity in cohesive soil (SI: m, kPa, kN).
      psi = s_u / sigma'_v
      alpha = min(1.0, 0.5*psi^(-0.5)) if psi <= 1.0 else min(1.0, 0.5*psi^(-0.25))
      f_s = alpha * s_u; q_b = N_c * s_ub; Q_u = Q_s + Q_b; Q_a = Q_u / FS.
    """
    if diameter_m <= 0.0 or length_m <= 0.0 or sigma_v_eff_shaft_kpa <= 0.0 or fs <= 0.0:
        raise ValueError("diameter_m, length_m, sigma_v_eff_shaft_kpa, and fs must be strictly positive.")
    if su_shaft_kpa < 0.0 or su_base_kpa < 0.0 or nc < 0.0:
        raise ValueError("su_shaft_kpa, su_base_kpa, and nc must be non-negative.")

    psi = su_shaft_kpa / sigma_v_eff_shaft_kpa
    if su_shaft_kpa == 0.0:
        alpha = 1.0
        fs_kpa = 0.0
    elif psi <= 1.0:
        alpha = min(1.0, 0.5 * (psi ** -0.5))
        fs_kpa = alpha * su_shaft_kpa
    else:
        alpha = min(1.0, 0.5 * (psi ** -0.25))
        fs_kpa = alpha * su_shaft_kpa

    area_s = math.pi * diameter_m * length_m
    area_b = 0.25 * math.pi * (diameter_m ** 2)
    qb_kpa = nc * su_base_kpa
    qs_kn = fs_kpa * area_s
    qb_kn = qb_kpa * area_b
    qu_kn = qs_kn + qb_kn

    return CohesivePileResult(
        psi=psi,
        alpha=alpha,
        fs_kpa=fs_kpa,
        qb_kpa=qb_kpa,
        Qs_kn=qs_kn,
        Qb_kn=qb_kn,
        Qu_kn=qu_kn,
        Qa_kn=qu_kn / fs,
    )


@dataclass(frozen=True)
class SandPileResult:
    fs_kpa: float
    qb_kpa: float
    fs_capped: bool
    qb_capped: bool
    Qs_kn: float
    Qb_kn: float
    Qu_kn: float
    Qa_kn: float


def pile_capacity_beta_sand(
    diameter_m: float,
    length_m: float,
    beta: float,
    sigma_v_eff_shaft_kpa: float,
    nq: float,
    sigma_v_eff_base_kpa: float,
    fs_max_kpa: Optional[float] = None,
    qb_max_kpa: Optional[float] = None,
    fs: float = 2.5,
) -> SandPileResult:
    """
    Effective-stress beta-method axial pile capacity in cohesionless soil (SI: m, kPa, kN).
      f_s = min(beta * sigma'_v, f_s_max); q_b = min(N_q * sigma'_vb, q_b_max).
    """
    if diameter_m <= 0.0 or length_m <= 0.0 or fs <= 0.0:
        raise ValueError("diameter_m, length_m, and fs must be strictly positive.")
    if beta < 0.0 or sigma_v_eff_shaft_kpa < 0.0 or nq < 0.0 or sigma_v_eff_base_kpa < 0.0:
        raise ValueError("Soil parameters and effective stresses must be non-negative.")
    if (fs_max_kpa is not None and fs_max_kpa < 0.0) or (qb_max_kpa is not None and qb_max_kpa < 0.0):
        raise ValueError("Optional caps fs_max_kpa and qb_max_kpa must be non-negative.")

    fs_raw = beta * sigma_v_eff_shaft_kpa
    qb_raw = nq * sigma_v_eff_base_kpa
    fs_capped = fs_max_kpa is not None and fs_raw > fs_max_kpa
    qb_capped = qb_max_kpa is not None and qb_raw > qb_max_kpa
    fs_kpa = min(fs_raw, fs_max_kpa) if fs_max_kpa is not None else fs_raw
    qb_kpa = min(qb_raw, qb_max_kpa) if qb_max_kpa is not None else qb_raw

    area_s = math.pi * diameter_m * length_m
    area_b = 0.25 * math.pi * (diameter_m ** 2)
    qs_kn = fs_kpa * area_s
    qb_kn = qb_kpa * area_b
    qu_kn = qs_kn + qb_kn

    return SandPileResult(
        fs_kpa=fs_kpa,
        qb_kpa=qb_kpa,
        fs_capped=fs_capped,
        qb_capped=qb_capped,
        Qs_kn=qs_kn,
        Qb_kn=qb_kn,
        Qu_kn=qu_kn,
        Qa_kn=qu_kn / fs,
    )


def boussinesq_point_load(load_kn: float, depth_z_m: float, radius_r_m: float = 0.0) -> Tuple[float, float]:
    """
    Boussinesq elastic vertical stress increase under a surface point load (SI).
      I_B = (3 / (2*pi)) * (1 + (r/z)^2)^(-2.5),  Delta_sigma_z = I_B * P / z^2 (kPa).
    Returns (I_B, delta_sigma_z_kpa).
    """
    if depth_z_m <= 0.0:
        raise ValueError("depth_z_m must be strictly positive (singularity at z = 0).")
    if radius_r_m < 0.0 or load_kn < 0.0:
        raise ValueError("radius_r_m and load_kn must be non-negative.")
    i_b = (3.0 / (2.0 * math.pi)) * ((1.0 + (radius_r_m / depth_z_m) ** 2) ** -2.5)
    return i_b, i_b * load_kn / (depth_z_m ** 2)


def boussinesq_circular_footing(pressure_q_kpa: float, radius_r_m: float, depth_z_m: float) -> Tuple[float, float]:
    """
    Boussinesq centerline vertical stress increase under a flexible uniform circular footing (SI).
      I_c = 1 - (1 / (1 + (R/z)^2))^1.5,  Delta_sigma_z = q * I_c (kPa).
    Returns (I_c, delta_sigma_z_kpa).
    """
    if radius_r_m <= 0.0 or depth_z_m <= 0.0:
        raise ValueError("radius_r_m and depth_z_m must be strictly positive.")
    if pressure_q_kpa < 0.0:
        raise ValueError("pressure_q_kpa must be non-negative.")
    i_c = 1.0 - (1.0 / (1.0 + (radius_r_m / depth_z_m) ** 2)) ** 1.5
    return i_c, pressure_q_kpa * i_c


# =============================================================================
# 3. OPTIMAL AGGREGATION OF LLM & PRM SIGNALS (arXiv:2510.13918v2, ICLR 2026)
# =============================================================================

def _clamp_prob(p: float, eps: float = 1e-12) -> float:
    return min(1.0 - eps, max(eps, p))


def _logit(p: float, eps: float = 1e-12) -> float:
    pc = _clamp_prob(p, eps)
    return math.log(pc / (1.0 - pc))


@dataclass(frozen=True)
class MAPWeightResult:
    prm_term: float
    llm_term: float
    weight: float
    zero_crossing_lr: float


def map_optimal_weight(
    p_given_correct: float,
    p_given_wrong: float,
    q_llm: float,
    num_choices_m: int,
) -> MAPWeightResult:
    """
    Theorem 3.2 (Kuang et al., arXiv:2510.13918v2, ICLR 2026):
      w_i = ln(P(p_i | c=1) / P(p_i | c=0)) + ln(q_M * (m - 1) / (1 - q_M))
      Zero-crossing likelihood ratio: P1/P0* = (1 - q_M) / (q_M * (m - 1)).
    """
    if p_given_correct <= 0.0 or p_given_wrong <= 0.0:
        raise ValueError("Likelihood densities p_given_correct and p_given_wrong must be > 0.")
    if not (0.0 < q_llm < 1.0):
        raise ValueError("LLM reliability q_llm must lie in (0, 1).")
    if num_choices_m < 2:
        raise ValueError("num_choices_m must be >= 2.")

    prm_term = math.log(p_given_correct / p_given_wrong)
    llm_term = math.log((q_llm * (num_choices_m - 1)) / (1.0 - q_llm))
    zero_lr = (1.0 - q_llm) / (q_llm * (num_choices_m - 1))
    return MAPWeightResult(
        prm_term=prm_term,
        llm_term=llm_term,
        weight=prm_term + llm_term,
        zero_crossing_lr=zero_lr,
    )


def logit_weighted_voting(
    candidates: Sequence[Tuple[str, float]],
    threshold_b: float = 0.5,
    eps: float = 1e-12,
) -> Tuple[str, Dict[str, float]]:
    """
    Logit Weighted Voting (arXiv:2510.13918v2, Section 4.2):
      w_logit(p) = logit(p) - logit(b).
    Negative weights actively penalize repeated low-confidence answers.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty.")
    if not (0.0 < threshold_b < 1.0):
        raise ValueError("threshold_b must lie in (0, 1).")

    logit_b = _logit(threshold_b, eps)
    scores: Dict[str, float] = {}
    for ans, p in candidates:
        w = _logit(p, eps) - logit_b
        scores[ans] = scores.get(ans, 0.0) + w
    winner = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return winner, scores


def linear_weighted_voting(
    candidates: Sequence[Tuple[str, float]],
    threshold_b: float = 0.5,
) -> Tuple[str, Dict[str, float]]:
    """Linear Weighted Voting (arXiv:2510.13918v2, Section 4.2): w_linear(p) = p - b."""
    if not candidates:
        raise ValueError("candidates must be non-empty.")
    scores: Dict[str, float] = {}
    for ans, p in candidates:
        scores[ans] = scores.get(ans, 0.0) + (p - threshold_b)
    winner = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return winner, scores


def logit_kde_weight(
    p: float,
    d1_scores: Sequence[float],
    d0_scores: Sequence[float],
    bandwidth_h: float,
    q_hat: float,
    num_choices_m: int,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    """
    Non-parametric Logit-Space Gaussian KDE Weight (arXiv:2510.13918v2, Section 4.1):
      f_c(p) = (1 / (|D_c| * h)) * sum_{x in D_c} N((logit(p) - logit(x)) / h)
      w_KDE(p) = ln(f_1(p)) - ln(f_0(p)) + ln(q_hat * (m - 1) / (1 - q_hat)).
    Returns (f1, f0, w_kde).
    """
    if not d1_scores or not d0_scores:
        raise ValueError("d1_scores and d0_scores must be non-empty.")
    if bandwidth_h <= 0.0 or not (0.0 < q_hat < 1.0) or num_choices_m < 2:
        raise ValueError("Require bandwidth_h > 0, q_hat in (0, 1), and num_choices_m >= 2.")

    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    lp = _logit(p, eps)

    def _kde(samples: Sequence[float]) -> float:
        acc = 0.0
        for s in samples:
            z = (lp - _logit(s, eps)) / bandwidth_h
            acc += inv_sqrt_2pi * math.exp(-0.5 * z * z)
        return max(eps, acc / (len(samples) * bandwidth_h))

    f1 = _kde(d1_scores)
    f0 = _kde(d0_scores)
    llm_term = math.log((q_hat * (num_choices_m - 1)) / (1.0 - q_hat))
    return f1, f0, math.log(f1) - math.log(f0) + llm_term


def calibration_breakeven_queries(cal_size: int, compute_fraction: float) -> float:
    """Appendix C break-even query count: N_cal / (1 - compute_fraction)."""
    if cal_size <= 0 or not (0.0 <= compute_fraction < 1.0):
        raise ValueError("Require cal_size > 0 and 0 <= compute_fraction < 1.")
    return cal_size / (1.0 - compute_fraction)


# =============================================================================
# 12 DETERMINISTIC UNIT SELFTESTS
# =============================================================================

def _assert_close(actual: float, expected: float, rel_tol: float = 1e-6, abs_tol: float = 1e-9, label: str = "") -> None:
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def run_selftests() -> None:
    # T1: Lossless 50-ohm line with Z_L = 75 + j25 ohm at l = 0.125*lambda
    tx1 = lossless_tx_line(50.0, 75.0 + 25.0j, 0.125)
    assert not tx1.quarter_wave_guard_used
    _assert_close(tx1.gamma_mag, 1.0 / math.sqrt(13.0), rel_tol=1e-9, label="T1 |Gamma|")
    _assert_close(tx1.vswr, 1.7675918792, rel_tol=1e-8, label="T1 VSWR")
    _assert_close(tx1.return_loss_db, 11.1394335231, rel_tol=1e-8, label="T1 RL")
    _assert_close(tx1.mismatch_loss_db, 0.3476210626, rel_tol=1e-8, label="T1 ML")
    _assert_close(tx1.z_in_ohm.real, 60.0, abs_tol=1e-11, label="T1 Zin.real")
    _assert_close(tx1.z_in_ohm.imag, -30.0, abs_tol=1e-11, label="T1 Zin.imag")

    # T2: Quarter-wave transformer 50 -> 100 ohm + short-circuit singularity guard
    zq = quarter_wave_transformer(50.0, 100.0)
    _assert_close(zq, 50.0 * math.sqrt(2.0), rel_tol=1e-12, label="T2 Z_q")
    tx_qw = lossless_tx_line(zq, 100.0 + 0.0j, 0.25)
    assert tx_qw.quarter_wave_guard_used
    _assert_close(tx_qw.z_in_ohm.real, 50.0, abs_tol=1e-11, label="T2 Zin match")
    tx_sc = lossless_tx_line(50.0, 0.0 + 0.0j, 0.25)
    assert tx_sc.quarter_wave_guard_used and math.isinf(tx_sc.vswr) and math.isinf(tx_sc.z_in_ohm.real)

    # T3: WR-90 X-band waveguide (22.86 x 10.16 mm) at 10 GHz in air
    wg = rectangular_waveguide_te(22.86e-3, 10.16e-3, 10e9, eps_r=1.0, m=1, n=0)
    assert wg.propagating and wg.single_mode
    _assert_close(wg.f_c10_hz, 6.557140376e9, rel_tol=1e-7, label="T3 fc10")
    _assert_close(wg.lambda_g_m, 39.707119211e-3, rel_tol=1e-7, label="T3 lambda_g")
    _assert_close(wg.z_te_ohm, 498.974375969, rel_tol=1e-7, label="T3 Z_TE")
    _assert_close(wg.v_p_m_s * wg.v_g_m_s, C_LIGHT_M_S ** 2, rel_tol=1e-12, label="T3 vp*vg=c^2")

    # T4: WR-90 evanescent cutoff rejection at 6 GHz < f_c10
    wg_rejected = False
    try:
        rectangular_waveguide_te(22.86e-3, 10.16e-3, 6e9)
    except ValueError:
        wg_rejected = True
    assert wg_rejected, "T4 must reject f <= f_c10"

    # T5: API RP 2GEO cohesive alpha-method (psi <= 1, psi > 1, and cap psi <= 0.25)
    p1a = pile_capacity_alpha_cohesive(0.6, 20.0, 50.0, 100.0, 60.0, nc=9.0, fs=2.5)
    _assert_close(p1a.alpha, 0.70710678, rel_tol=1e-6, label="T5 alpha 1A")
    _assert_close(p1a.Qu_kn, 1485.546284, rel_tol=1e-6, label="T5 Qu 1A")
    _assert_close(p1a.Qa_kn, 594.218514, rel_tol=1e-6, label="T5 Qa 1A")
    p1b = pile_capacity_alpha_cohesive(0.6, 20.0, 160.0, 100.0, 160.0, nc=9.0, fs=2.5)
    _assert_close(p1b.alpha, 0.444570, rel_tol=1e-5, label="T5 alpha 1B")
    _assert_close(p1b.Qu_kn, 3088.732583, rel_tol=1e-6, label="T5 Qu 1B")
    p1c = pile_capacity_alpha_cohesive(0.6, 20.0, 20.0, 100.0, 20.0)
    _assert_close(p1c.alpha, 1.0, abs_tol=1e-12, label="T5 alpha cap")

    # T6: Cohesionless beta-method sand pile (uncapped vs both caps active)
    s2a = pile_capacity_beta_sand(0.5, 15.0, 0.37, 250.0, 40.0, 300.0, fs=2.5)
    assert not s2a.fs_capped and not s2a.qb_capped
    _assert_close(s2a.Qu_kn, 4535.674394, rel_tol=1e-6, label="T6 Qu uncapped")
    s2b = pile_capacity_beta_sand(0.5, 15.0, 0.37, 250.0, 40.0, 300.0, fs_max_kpa=81.0, qb_max_kpa=10000.0, fs=2.5)
    assert s2b.fs_capped and s2b.qb_capped
    _assert_close(s2b.Qu_kn, 3872.012946, rel_tol=1e-6, label="T6 Qu capped")
    _assert_close(s2b.Qa_kn, 1548.805178, rel_tol=1e-6, label="T6 Qa capped")

    # T7: Boussinesq point load at r=0 and r=z + z=0 singularity guard
    ib0, sz0 = boussinesq_point_load(1000.0, 4.0, 0.0)
    ibz, szz = boussinesq_point_load(1000.0, 4.0, 4.0)
    _assert_close(sz0, 29.841552, rel_tol=1e-6, label="T7 sz r=0")
    _assert_close(szz, 5.275291, rel_tol=1e-6, label="T7 sz r=z")
    _assert_close(ibz / ib0, 2.0 ** -2.5, rel_tol=1e-12, label="T7 ratio")
    z_err = False
    try:
        boussinesq_point_load(1000.0, 0.0, 0.0)
    except ValueError:
        z_err = True
    assert z_err, "T7 must reject z=0"

    # T8: Boussinesq uniform circular footing on centerline (R=2 m, q=200 kPa, z=4 m & 2 m)
    ic4, sc4 = boussinesq_circular_footing(200.0, 2.0, 4.0)
    ic2, sc2 = boussinesq_circular_footing(200.0, 2.0, 2.0)
    _assert_close(sc4, 56.891649, rel_tol=1e-6, label="T8 z=4")
    _assert_close(sc2, 129.289322, rel_tol=1e-6, label="T8 z=2")
    _assert_close(ic2, 1.0 - 2.0 ** -1.5, rel_tol=1e-12, label="T8 Ic(R=z)")

    # T9: Theorem 3.2 MAP Optimal Aggregation Weight & Zero-Crossing (arXiv:2510.13918v2)
    w_low = map_optimal_weight(0.05, 0.45, 0.40, 4)
    w_high = map_optimal_weight(0.50, 0.05, 0.40, 4)
    _assert_close(w_low.llm_term, math.log(2.0), rel_tol=1e-12, label="T9 LLM term")
    _assert_close(w_low.weight, -1.504077, rel_tol=1e-5, label="T9 w_low")
    _assert_close(w_high.weight, 2.995732, rel_tol=1e-5, label="T9 w_high")
    _assert_close(w_low.zero_crossing_lr, 0.5, abs_tol=1e-12, label="T9 zero-crossing LR")
    assert 3.0 * w_low.weight < w_high.weight

    # T10: Parametric Logit WV & Linear WV beat MV / Vanilla WV on noisy repeated wrong votes
    pool = [("wrong", 0.35)] * 4 + [("right", 0.85), ("alt", 0.50)]
    w_lin, sc_lin = linear_weighted_voting(pool, threshold_b=0.5)
    w_log, sc_log = logit_weighted_voting(pool, threshold_b=0.5)
    assert w_lin == "right" and w_log == "right"
    _assert_close(sc_lin["wrong"], -0.60, abs_tol=1e-12, label="T10 linear wrong")
    _assert_close(sc_log["wrong"], -2.476157, rel_tol=1e-5, label="T10 logit wrong")
    _assert_close(sc_log["right"], 1.734601, rel_tol=1e-5, label="T10 logit right")

    # T11: Non-parametric Logit-Space Gaussian KDE Weight exact symmetry
    d1 = [0.70, 0.80, 0.90]
    d0 = [0.10, 0.20, 0.30]
    _, _, wk_lo = logit_kde_weight(0.20, d1, d0, 1.0, 0.50, 2)
    _, _, wk_mid = logit_kde_weight(0.50, d1, d0, 1.0, 0.50, 2)
    _, _, wk_hi = logit_kde_weight(0.80, d1, d0, 1.0, 0.50, 2)
    _assert_close(wk_lo, -3.197816, rel_tol=1e-5, label="T11 w_kde 0.2")
    _assert_close(wk_mid, 0.0, abs_tol=1e-12, label="T11 w_kde 0.5")
    _assert_close(wk_hi, 3.197816, rel_tol=1e-5, label="T11 w_kde 0.8")

    # T12: Appendix C Calibration Break-Even Queries (MATH500 21.3% compute -> ~127 queries)
    be = calibration_breakeven_queries(100, 0.213)
    _assert_close(be, 127.064803, rel_tol=1e-5, label="T12 break-even")

    print("APEX-HERMES v10.187 (Wave 200) SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
