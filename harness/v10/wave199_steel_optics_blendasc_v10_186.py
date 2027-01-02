"""
APEX-HERMES v10.186 (Wave 199):
Deterministic Verification Guards & Test-Time Scaling Module:
  1. Structural Steel Column Buckling & Beam-Column Interaction (AISC 360-22 E3/H1 + Secant Formula, SI)
  2. Geometrical & Physical Optics (Snell/TIR/Brewster, Paraxial ABCD + Gullstrand, Rayleigh/Grating, SI)
  3. Optimal Self-Consistency & Hyperparameter-Free Blend-ASC (arXiv:2511.12309v2, ICML 2026)

Pure Python 3 standard library. Zero external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. STRUCTURAL STEEL COLUMN BUCKLING & BEAM-COLUMN INTERACTION (AISC 360-22, SI)
# =============================================================================

@dataclass(frozen=True)
class AISCE3Result:
    regime: str  # "inelastic" or "elastic"
    slenderness_limit: float
    Fe_pa: float
    fy_over_fe: float
    Fcr_pa: float
    Pn_n: float
    phi_Pn_n: float
    Pn_over_omega_n: float
    slenderness_warning: bool


def aisc_e3_column_buckling(
    E_pa: float,
    Fy_pa: float,
    Lc_over_r: float,
    Ag_m2: float,
    phi_c: float = 0.90,
    omega_c: float = 1.67,
) -> AISCE3Result:
    """
    AISC 360-22 Section E3 Flexural Buckling of Non-Slender Members (SI).
      Fe = pi^2 * E / (Lc/r)^2
      Limit: Lc/r <= 4.71 * sqrt(E / Fy)  (equivalently Fy/Fe <= 2.25)
      Inelastic (E3-2): Fcr = (0.658 ** (Fy / Fe)) * Fy
      Elastic   (E3-3): Fcr = 0.877 * Fe
      Pn = Fcr * Ag; LRFD = phi_c * Pn; ASD = Pn / omega_c.
    """
    if E_pa <= 0.0 or Fy_pa <= 0.0 or Lc_over_r <= 0.0 or Ag_m2 <= 0.0:
        raise ValueError("E_pa, Fy_pa, Lc_over_r, and Ag_m2 must be strictly positive.")
    if phi_c <= 0.0 or omega_c <= 0.0:
        raise ValueError("phi_c and omega_c must be strictly positive.")

    slenderness_limit = 4.71 * math.sqrt(E_pa / Fy_pa)
    Fe_pa = (math.pi ** 2) * E_pa / (Lc_over_r ** 2)
    fy_over_fe = Fy_pa / Fe_pa

    if Lc_over_r <= slenderness_limit:
        regime = "inelastic"
        Fcr_pa = (0.658 ** fy_over_fe) * Fy_pa
    else:
        regime = "elastic"
        Fcr_pa = 0.877 * Fe_pa

    Pn_n = Fcr_pa * Ag_m2
    return AISCE3Result(
        regime=regime,
        slenderness_limit=slenderness_limit,
        Fe_pa=Fe_pa,
        fy_over_fe=fy_over_fe,
        Fcr_pa=Fcr_pa,
        Pn_n=Pn_n,
        phi_Pn_n=phi_c * Pn_n,
        Pn_over_omega_n=Pn_n / omega_c,
        slenderness_warning=(Lc_over_r > 200.0),
    )


@dataclass(frozen=True)
class AISCH1Result:
    equation: str  # "H1-1a" or "H1-1b"
    axial_ratio: float
    bending_ratio_sum: float
    utilization: float
    passed: bool


def aisc_h1_beam_column_interaction(
    Pr_n: float,
    Pc_n: float,
    Mrx_nm: float,
    Mcx_nm: float,
    Mry_nm: float = 0.0,
    Mcy_nm: float = 1.0,
) -> AISCH1Result:
    """
    AISC 360-22 Section H1-1a / H1-1b Doubly Symmetric Beam-Column Interaction (SI).
      If Pr/Pc >= 0.2 (H1-1a): U = Pr/Pc + (8/9)*(Mrx/Mcx + Mry/Mcy) <= 1.0
      Else            (H1-1b): U = Pr/(2*Pc) + (Mrx/Mcx + Mry/Mcy)   <= 1.0
    """
    if Pc_n <= 0.0 or Mcx_nm <= 0.0 or Mcy_nm <= 0.0:
        raise ValueError("Available strengths Pc_n, Mcx_nm, Mcy_nm must be strictly positive.")
    if Pr_n < 0.0 or Mrx_nm < 0.0 or Mry_nm < 0.0:
        raise ValueError("Required strengths Pr_n, Mrx_nm, Mry_nm must be non-negative magnitudes.")

    axial_ratio = Pr_n / Pc_n
    bending_sum = (Mrx_nm / Mcx_nm) + (Mry_nm / Mcy_nm)

    if axial_ratio >= 0.2:
        eq = "H1-1a"
        u = axial_ratio + (8.0 / 9.0) * bending_sum
    else:
        eq = "H1-1b"
        u = (axial_ratio / 2.0) + bending_sum

    return AISCH1Result(
        equation=eq,
        axial_ratio=axial_ratio,
        bending_ratio_sum=bending_sum,
        utilization=u,
        passed=(u <= 1.0 + 1e-12),
    )


@dataclass(frozen=True)
class SecantColumnResult:
    Pcr_n: float
    load_ratio: float
    arg_rad: float
    sec_arg: float
    sigma_avg_pa: float
    sigma_max_pa: float
    y_max_m: float


def secant_eccentric_column(
    P_n: float,
    A_m2: float,
    E_pa: float,
    Le_m: float,
    r_m: float,
    e_m: float,
    c_m: float,
) -> SecantColumnResult:
    """
    Eccentrically loaded linear-elastic column Secant formula (SI).
      Pcr = pi^2 * E * A * r^2 / Le^2
      arg = (Le / (2*r)) * sqrt(P / (E * A)) < pi/2  (strict guard: P < Pcr)
      sigma_max = (P / A) * (1 + (e * c / r^2) * sec(arg))
      y_max = e * (sec(arg) - 1)
    """
    if P_n < 0.0 or e_m < 0.0 or c_m < 0.0:
        raise ValueError("P_n, e_m, and c_m must be non-negative.")
    if A_m2 <= 0.0 or E_pa <= 0.0 or Le_m <= 0.0 or r_m <= 0.0:
        raise ValueError("A_m2, E_pa, Le_m, and r_m must be strictly positive.")

    Pcr_n = (math.pi ** 2) * E_pa * A_m2 * (r_m ** 2) / (Le_m ** 2)
    arg_rad = (Le_m / (2.0 * r_m)) * math.sqrt(P_n / (E_pa * A_m2))

    if P_n >= Pcr_n or arg_rad >= (math.pi / 2.0):
        raise ValueError(
            f"Euler buckling singularity: arg={arg_rad:.6f} rad >= pi/2 "
            f"or P={P_n:.3e} N >= Pcr={Pcr_n:.3e} N."
        )

    sec_arg = 1.0 / math.cos(arg_rad)
    sigma_avg_pa = P_n / A_m2
    eccentricity_ratio = (e_m * c_m) / (r_m ** 2)
    sigma_max_pa = sigma_avg_pa * (1.0 + eccentricity_ratio * sec_arg)
    y_max_m = e_m * (sec_arg - 1.0)

    return SecantColumnResult(
        Pcr_n=Pcr_n,
        load_ratio=P_n / Pcr_n,
        arg_rad=arg_rad,
        sec_arg=sec_arg,
        sigma_avg_pa=sigma_avg_pa,
        sigma_max_pa=sigma_max_pa,
        y_max_m=y_max_m,
    )


# =============================================================================
# 2. GEOMETRICAL & PHYSICAL OPTICS (SI)
# =============================================================================

@dataclass(frozen=True)
class SnellBrewsterResult:
    tir: bool
    sin_theta2: float
    theta2_deg: Optional[float]
    theta2_rad: Optional[float]
    theta_c_deg: Optional[float]
    theta_c_rad: Optional[float]
    theta_b_deg: float
    theta_b_rad: float


def snell_tir_brewster(n1: float, n2: float, theta1_deg: float) -> SnellBrewsterResult:
    """
    Snell's law, Total Internal Reflection (TIR), critical angle, and Brewster's angle.
      n1 * sin(theta1) = n2 * sin(theta2)
      theta_c = arcsin(n2 / n1) if n2 < n1 else None
      theta_B = arctan(n2 / n1)
    """
    if n1 <= 0.0 or n2 <= 0.0:
        raise ValueError("Refractive indices n1 and n2 must be strictly positive.")
    if not (0.0 <= theta1_deg <= 90.0):
        raise ValueError("Incidence angle theta1_deg must lie in [0, 90] degrees.")

    theta1_rad = math.radians(theta1_deg)
    sin_theta2 = (n1 / n2) * math.sin(theta1_rad)

    theta_c_rad: Optional[float] = None
    theta_c_deg: Optional[float] = None
    if n2 < n1:
        theta_c_rad = math.asin(n2 / n1)
        theta_c_deg = math.degrees(theta_c_rad)

    theta_b_rad = math.atan(n2 / n1)
    theta_b_deg = math.degrees(theta_b_rad)

    if abs(sin_theta2) > 1.0:
        return SnellBrewsterResult(
            tir=True,
            sin_theta2=sin_theta2,
            theta2_deg=None,
            theta2_rad=None,
            theta_c_deg=theta_c_deg,
            theta_c_rad=theta_c_rad,
            theta_b_deg=theta_b_deg,
            theta_b_rad=theta_b_rad,
        )

    theta2_rad = math.asin(sin_theta2)
    return SnellBrewsterResult(
        tir=False,
        sin_theta2=sin_theta2,
        theta2_deg=math.degrees(theta2_rad),
        theta2_rad=theta2_rad,
        theta_c_deg=theta_c_deg,
        theta_c_rad=theta_c_rad,
        theta_b_deg=theta_b_deg,
        theta_b_rad=theta_b_rad,
    )


Matrix2x2 = Tuple[Tuple[float, float], Tuple[float, float]]


def _mat2_mul(m2: Matrix2x2, m1: Matrix2x2) -> Matrix2x2:
    return (
        (m2[0][0] * m1[0][0] + m2[0][1] * m1[1][0], m2[0][0] * m1[0][1] + m2[0][1] * m1[1][1]),
        (m2[1][0] * m1[0][0] + m2[1][1] * m1[1][0], m2[1][0] * m1[0][1] + m2[1][1] * m1[1][1]),
    )


def abcd_free_space(d_m: float) -> Matrix2x2:
    if d_m < 0.0:
        raise ValueError("Propagation distance d_m must be non-negative.")
    return ((1.0, d_m), (0.0, 1.0))


def abcd_thin_lens(f_m: float) -> Matrix2x2:
    if f_m == 0.0:
        raise ValueError("Focal length f_m cannot be zero.")
    return ((1.0, 0.0), (-1.0 / f_m, 1.0))


def abcd_cascade(elements_in_ray_order: Sequence[Matrix2x2]) -> Matrix2x2:
    """
    Multiply ABCD matrices right-to-left: M = M_k * ... * M_2 * M_1
    where elements_in_ray_order = [M_1, M_2, ..., M_k].
    """
    if not elements_in_ray_order:
        raise ValueError("elements_in_ray_order must be non-empty.")
    m: Matrix2x2 = ((1.0, 0.0), (0.0, 1.0))
    for elem in elements_in_ray_order:
        m = _mat2_mul(elem, m)
    return m


@dataclass(frozen=True)
class ABCDSystemResult:
    matrix: Matrix2x2
    det: float
    is_afocal: bool
    f_eff_m: Optional[float]
    bfl_m: Optional[float]
    ffl_m: Optional[float]
    gullstrand_f_eff_m: Optional[float]


def abcd_two_thin_lenses(f1_m: float, f2_m: float, d_m: float) -> ABCDSystemResult:
    """
    Paraxial ABCD analysis of two thin lenses (f1, f2) separated by distance d in air.
      M = M_lens(f2) * M_space(d) * M_lens(f1)
      det(M) = A*D - B*C = 1
      If C != 0: f_eff = -1/C, BFL = -A/C, FFL = -D/C
      Gullstrand cross-check: 1/f_eff = 1/f1 + 1/f2 - d/(f1*f2).
    """
    m = abcd_cascade([abcd_thin_lens(f1_m), abcd_free_space(d_m), abcd_thin_lens(f2_m)])
    A, B = m[0]
    C, D = m[1]
    det = A * D - B * C

    if abs(C) <= 1e-15:
        return ABCDSystemResult(
            matrix=m,
            det=det,
            is_afocal=True,
            f_eff_m=None,
            bfl_m=None,
            ffl_m=None,
            gullstrand_f_eff_m=None,
        )

    f_eff = -1.0 / C
    bfl = -A / C
    ffl = -D / C
    gullstrand_power = (1.0 / f1_m) + (1.0 / f2_m) - (d_m / (f1_m * f2_m))
    gullstrand_f_eff = 1.0 / gullstrand_power

    return ABCDSystemResult(
        matrix=m,
        det=det,
        is_afocal=False,
        f_eff_m=f_eff,
        bfl_m=bfl,
        ffl_m=ffl,
        gullstrand_f_eff_m=gullstrand_f_eff,
    )


@dataclass(frozen=True)
class RayleighResult:
    theta_rad: float
    theta_arcsec: float


def rayleigh_resolution(wavelength_m: float, aperture_diameter_m: float) -> RayleighResult:
    """
    Rayleigh circular-aperture angular resolution limit (SI):
      theta_R = 1.22 * lambda / D  (rad)
    """
    if wavelength_m <= 0.0 or aperture_diameter_m <= 0.0:
        raise ValueError("wavelength_m and aperture_diameter_m must be strictly positive.")
    theta_rad = 1.22 * wavelength_m / aperture_diameter_m
    theta_arcsec = theta_rad * (180.0 / math.pi) * 3600.0
    return RayleighResult(theta_rad=theta_rad, theta_arcsec=theta_arcsec)


@dataclass(frozen=True)
class GratingResult:
    pitch_d_m: float
    m_max: int
    sin_theta_m: float
    theta_m_deg: float
    theta_m_rad: float
    resolving_power: Optional[int]


def diffraction_grating(
    lines_per_mm: float,
    wavelength_m: float,
    order_m: int,
    num_grooves: Optional[int] = None,
) -> GratingResult:
    """
    Normal-incidence diffraction grating equation (SI):
      d = 1e-3 / lines_per_mm
      d * sin(theta_m) = m * lambda  (guard: |m * lambda / d| <= 1)
      m_max = floor(d / lambda)
      R = |m| * N  (if num_grooves N is provided).
    """
    if lines_per_mm <= 0.0 or wavelength_m <= 0.0:
        raise ValueError("lines_per_mm and wavelength_m must be strictly positive.")
    if num_grooves is not None and num_grooves <= 0:
        raise ValueError("num_grooves must be a positive integer if provided.")

    d_m = 1e-3 / lines_per_mm
    m_max = int(math.floor(d_m / wavelength_m))
    sin_theta = (order_m * wavelength_m) / d_m

    if abs(sin_theta) > 1.0:
        raise ValueError(
            f"Diffraction order m={order_m} is evanescent/impossible: "
            f"|m*lambda/d|={abs(sin_theta):.6f} > 1 (m_max={m_max})."
        )

    theta_rad = math.asin(sin_theta)
    resolving_power = (abs(order_m) * num_grooves) if num_grooves is not None else None
    return GratingResult(
        pitch_d_m=d_m,
        m_max=m_max,
        sin_theta_m=sin_theta,
        theta_m_deg=math.degrees(theta_rad),
        theta_m_rad=theta_rad,
        resolving_power=resolving_power,
    )


# =============================================================================
# 3. OPTIMAL SELF-CONSISTENCY & BLEND-ASC (arXiv:2511.12309v2, ICML 2026)
# =============================================================================

@dataclass(frozen=True)
class SCMarginResult:
    margin_m: float
    x_optimal: float
    x_huang_bound: float
    speedup_vs_huang: float
    x_ceil: int
    error_bound_at_ceil: float


def sc_margin_and_samples(p1: float, p2: float, delta: float) -> SCMarginResult:
    """
    Theorem 2 (Feng et al., arXiv:2511.12309v2, ICML 2026):
      margin m = (sqrt(p1) - sqrt(p2))^2
      x_optimal = ln(1/delta) / m
      Huang et al. bound: x_huang = 2 * ln(1/delta) / (p1 - p2)^2
      Error bound at x: exp(-m * x) <= delta.
    """
    if not (0.0 <= p2 < p1 <= 1.0) or (p1 + p2 > 1.0 + 1e-12):
        raise ValueError("Probabilities must satisfy 0 <= p2 < p1 <= 1 and p1 + p2 <= 1.")
    if not (0.0 < delta < 1.0):
        raise ValueError("Target error delta must lie in (0, 1).")

    m = (math.sqrt(p1) - math.sqrt(p2)) ** 2
    ln_inv_delta = math.log(1.0 / delta)
    x_opt = ln_inv_delta / m
    x_huang = (2.0 * ln_inv_delta) / ((p1 - p2) ** 2)
    x_ceil = int(math.ceil(x_opt))
    err_at_ceil = math.exp(-m * x_ceil)
    return SCMarginResult(
        margin_m=m,
        x_optimal=x_opt,
        x_huang_bound=x_huang,
        speedup_vs_huang=x_huang / x_opt,
        x_ceil=x_ceil,
        error_bound_at_ceil=err_at_ceil,
    )


@dataclass(frozen=True)
class FixedWaterfillingResult:
    lam: float
    alpha: float
    x_bar: float
    err_dataset: float
    product_x_err: float
    x_at_m: Optional[float]


def fixed_allocation_waterfilling(
    lam: float,
    alpha: float = 0.5,
    m_eval: Optional[float] = None,
) -> FixedWaterfillingResult:
    """
    Proposition 4.1 & Appendix C.3 (arXiv:2511.12309v2):
    Under power-law margin density p(m) = (1 - alpha) * m^(-alpha), alpha in (0, 1):
      x_m(lam) = (ln(m) - ln(lam)) / m  if m >= lam else 0
      x_bar(lam) = ((1-a)/a^2)*lam^(-a) - ((1-a)/a^2) + ((1-a)/a)*ln(lam)
      err(lam)   = (1/a)*lam^(1-a) - ((1-a)/a)*lam
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("Power-law exponent alpha must lie in (0, 1).")
    if not (0.0 < lam <= 1.0):
        raise ValueError("Water-filling threshold lam must lie in (0, 1].")

    x_bar = (
        ((1.0 - alpha) / (alpha ** 2)) * (lam ** (-alpha))
        - ((1.0 - alpha) / (alpha ** 2))
        + ((1.0 - alpha) / alpha) * math.log(lam)
    )
    err = (1.0 / alpha) * (lam ** (1.0 - alpha)) - ((1.0 - alpha) / alpha) * lam

    x_at_m: Optional[float] = None
    if m_eval is not None:
        if m_eval <= 0.0:
            raise ValueError("m_eval must be strictly positive.")
        x_at_m = (math.log(m_eval) - math.log(lam)) / m_eval if m_eval >= lam else 0.0

    return FixedWaterfillingResult(
        lam=lam,
        alpha=alpha,
        x_bar=x_bar,
        err_dataset=err,
        product_x_err=x_bar * err,
        x_at_m=x_at_m,
    )


def asc_beta_cdf_half(n1: int, n2: int) -> float:
    """
    Exact log-space stable ASC error score:
      int_0^(1/2) Beta(x; n1+1, n2+1) dx
      = 2^{-(n1+n2+1)} * sum_{j=n1+1}^{n1+n2+1} C(n1+n2+1, j)
    Larger value => lower confidence (higher error probability).
    """
    if n1 < 0 or n2 < 0:
        raise ValueError("Counts n1 and n2 must be non-negative integers.")
    total = n1 + n2 + 1
    log_denom = total * math.log(2.0)
    log_fact_total = math.lgamma(total + 1)
    prob = 0.0
    for j in range(n1 + 1, total + 1):
        log_term = (
            log_fact_total
            - math.lgamma(j + 1)
            - math.lgamma(total - j + 1)
            - log_denom
        )
        prob += math.exp(log_term)
    return min(1.0, max(0.0, prob))


def ppr_1v1_stat(n1: int, n2: int, K_hat: int) -> float:
    """
    PPR-1v1 martingale stopping statistic (arXiv:2511.12309v2, Section 4.2 & Appendix B):
      PPR_score(n1, n2, K) = (K_eff - 1) * Beta(1/2; n1+1, n2+1)
    with erratum fix K_eff = max(2, K_hat) so K_eff - 1 >= 1 even when K_hat == 1.
    """
    if n1 < 0 or n2 < 0:
        raise ValueError("Counts n1 and n2 must be non-negative integers.")
    if K_hat < 1:
        raise ValueError("Observed unique answer count K_hat must be >= 1.")
    K_eff = max(2, K_hat)
    log_beta_pdf_half = (
        math.lgamma(n1 + n2 + 2)
        - math.lgamma(n1 + 1)
        - math.lgamma(n2 + 1)
        - (n1 + n2) * math.log(2.0)
    )
    return (K_eff - 1) * math.exp(log_beta_pdf_half)


@dataclass(frozen=True)
class QuestionState:
    qid: str
    n1: int
    n2: int
    K_hat: int
    total_samples: int


@dataclass(frozen=True)
class BlendASCSelection:
    selected_qid: str
    weight_ppr: float
    asc_scores: Dict[str, float]
    ppr_scores: Dict[str, float]
    blended_ranks: Dict[str, float]
    excluded_by_cap: List[str]


def blend_asc_select(
    questions: Sequence[QuestionState],
    step_t: int,
    total_budget_T: int,
    cap_multiplier: float = 16.0,
) -> BlendASCSelection:
    """
    Hyperparameter-free Blend-ASC question selector (arXiv:2511.12309v2, Section 4.3):
      - Exclude questions exceeding runaway cap: total_samples > cap_multiplier * (t / |Q|)
        (if all would be excluded or t == 0, keep all).
      - Unseen / single-sample questions (total_samples < 2) get +inf uncertainty score.
      - Rank eligible questions descending by uncertainty (rank 0 = least confident).
      - Pick argmin_Q [ (1 - t/T) * rank_ASC(Q) + (t/T) * rank_PPR(Q) ].
    """
    if not questions:
        raise ValueError("questions sequence must be non-empty.")
    if total_budget_T <= 0 or not (0 <= step_t <= total_budget_T):
        raise ValueError("Require total_budget_T > 0 and 0 <= step_t <= total_budget_T.")

    n_q = len(questions)
    avg_samples = (step_t / n_q) if step_t > 0 else 0.0
    cap_limit = cap_multiplier * avg_samples if step_t > 0 else float("inf")

    excluded: List[str] = []
    eligible: List[QuestionState] = []
    for q in questions:
        if step_t > 0 and q.total_samples > cap_limit:
            excluded.append(q.qid)
        else:
            eligible.append(q)

    if not eligible:
        eligible = list(questions)
        excluded = []

    asc_scores: Dict[str, float] = {}
    ppr_scores: Dict[str, float] = {}
    for q in eligible:
        if q.total_samples < 2:
            asc_scores[q.qid] = float("inf")
            ppr_scores[q.qid] = float("inf")
        else:
            asc_scores[q.qid] = asc_beta_cdf_half(q.n1, q.n2)
            ppr_scores[q.qid] = ppr_1v1_stat(q.n1, q.n2, q.K_hat)

    # Descending order: highest uncertainty => rank 0
    asc_order = sorted(eligible, key=lambda q: (-asc_scores[q.qid], q.qid))
    ppr_order = sorted(eligible, key=lambda q: (-ppr_scores[q.qid], q.qid))
    asc_rank = {q.qid: idx for idx, q in enumerate(asc_order)}
    ppr_rank = {q.qid: idx for idx, q in enumerate(ppr_order)}

    w_ppr = step_t / total_budget_T
    w_asc = 1.0 - w_ppr

    blended_ranks: Dict[str, float] = {
        q.qid: (w_asc * asc_rank[q.qid]) + (w_ppr * ppr_rank[q.qid])
        for q in eligible
    }
    selected_qid = min(eligible, key=lambda q: (blended_ranks[q.qid], q.qid)).qid

    return BlendASCSelection(
        selected_qid=selected_qid,
        weight_ppr=w_ppr,
        asc_scores=asc_scores,
        ppr_scores=ppr_scores,
        blended_ranks=blended_ranks,
        excluded_by_cap=excluded,
    )


# =============================================================================
# 12 DETERMINISTIC UNIT SELFTESTS
# =============================================================================

def _assert_close(actual: float, expected: float, rel_tol: float = 1e-6, abs_tol: float = 1e-9, label: str = "") -> None:
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def run_selftests() -> None:
    # T1: AISC 360-22 E3 Inelastic Column (E=200 GPa, Fy=345 MPa, Lc/r=60, Ag=0.01 m^2)
    r1 = aisc_e3_column_buckling(200e9, 345e6, 60.0, 0.01)
    assert r1.regime == "inelastic" and not r1.slenderness_warning
    _assert_close(r1.slenderness_limit, 113.403474, rel_tol=1e-6, label="T1 limit")
    _assert_close(r1.Fe_pa, 548.311356e6, rel_tol=1e-6, label="T1 Fe")
    _assert_close(r1.Fcr_pa, 265.122142e6, rel_tol=1e-6, label="T1 Fcr")
    _assert_close(r1.phi_Pn_n, 2386.099280e3, rel_tol=1e-6, label="T1 LRFD")
    _assert_close(r1.Pn_over_omega_n, 1587.557738e3, rel_tol=1e-6, label="T1 ASD")

    # T2: AISC 360-22 E3 Elastic Column (Lc/r=140)
    r2 = aisc_e3_column_buckling(200e9, 345e6, 140.0, 0.01)
    assert r2.regime == "elastic" and r2.fy_over_fe > 2.25
    _assert_close(r2.Fe_pa, 100.710249e6, rel_tol=1e-6, label="T2 Fe")
    _assert_close(r2.Fcr_pa, 88.322888e6, rel_tol=1e-6, label="T2 Fcr")
    _assert_close(r2.phi_Pn_n, 794.905995e3, rel_tol=1e-6, label="T2 LRFD")
    _assert_close(r2.Pn_over_omega_n, 528.879571e3, rel_tol=1e-6, label="T2 ASD")

    # T3: AISC 360-22 H1-1a & H1-1b Interaction + Continuity at Pr/Pc=0.2
    h1a = aisc_h1_beam_column_interaction(1000e3, r1.phi_Pn_n, 120e3, 400e3, 45e3, 200e3)
    assert h1a.equation == "H1-1a" and h1a.passed
    _assert_close(h1a.utilization, 0.885761, rel_tol=1e-5, label="T3 H1-1a U")
    h1b = aisc_h1_beam_column_interaction(150e3, r1.phi_Pn_n, 200e3, 400e3, 70e3, 200e3)
    assert h1b.equation == "H1-1b" and h1b.passed
    _assert_close(h1b.utilization, 0.881432, rel_tol=1e-5, label="T3 H1-1b U")
    h_edge = aisc_h1_beam_column_interaction(200.0, 1000.0, 900.0, 1000.0)
    _assert_close(h_edge.utilization, 1.0, rel_tol=1e-12, label="T3 H1 continuity")

    # T4: Secant Eccentric Column Valid + Buckling Singularity Guard
    sec = secant_eccentric_column(500e3, 0.01, 200e9, 6.0, 0.05, 0.02, 0.10)
    _assert_close(sec.Pcr_n, 1370.778389e3, rel_tol=1e-6, label="T4 Pcr")
    _assert_close(sec.arg_rad, 0.948683, rel_tol=1e-5, label="T4 arg")
    _assert_close(sec.sigma_max_pa, 118.639643e6, rel_tol=1e-6, label="T4 sigma_max")
    raised = False
    try:
        secant_eccentric_column(1500e3, 0.01, 200e9, 6.0, 0.05, 0.02, 0.10)
    except ValueError:
        raised = True
    assert raised, "T4 must reject P >= Pcr"

    # T5: Snell's Law, Critical Angle, Brewster's Angle, and TIR Guard
    opt_ref = snell_tir_brewster(1.50, 1.00, 30.0)
    assert not opt_ref.tir
    _assert_close(opt_ref.theta_c_deg or 0.0, 41.810315, rel_tol=1e-6, label="T5 theta_c")
    _assert_close(opt_ref.theta_b_deg, 33.690068, rel_tol=1e-6, label="T5 theta_B")
    _assert_close(opt_ref.theta2_deg or 0.0, 48.590378, rel_tol=1e-6, label="T5 theta2")
    opt_tir = snell_tir_brewster(1.50, 1.00, 45.0)
    assert opt_tir.tir and opt_tir.theta2_deg is None and opt_tir.sin_theta2 > 1.0

    # T6: Paraxial ABCD Two-Thin-Lens System + Gullstrand + Afocal Guard
    sys2 = abcd_two_thin_lenses(0.100, 0.200, 0.050)
    assert not sys2.is_afocal
    _assert_close(sys2.det, 1.0, abs_tol=1e-12, label="T6 det")
    _assert_close(sys2.f_eff_m or 0.0, 0.080, abs_tol=1e-12, label="T6 f_eff")
    _assert_close(sys2.bfl_m or 0.0, 0.040, abs_tol=1e-12, label="T6 BFL")
    _assert_close(sys2.ffl_m or 0.0, 0.060, abs_tol=1e-12, label="T6 FFL")
    _assert_close((sys2.f_eff_m or 0.0) - (sys2.gullstrand_f_eff_m or 0.0), 0.0, abs_tol=1e-12, label="T6 Gullstrand")
    afocal = abcd_two_thin_lenses(0.100, 0.200, 0.300)
    assert afocal.is_afocal and afocal.f_eff_m is None

    # T7: Rayleigh Resolution Limit (D=0.10 m, lambda=550 nm)
    ray = rayleigh_resolution(550e-9, 0.10)
    _assert_close(ray.theta_rad, 6.71e-6, rel_tol=1e-9, label="T7 theta_R rad")
    _assert_close(ray.theta_arcsec, 1.384037, rel_tol=1e-5, label="T7 theta_R arcsec")

    # T8: Diffraction Grating (600 lines/mm, lambda=532 nm, m=1..3 valid, m=4 rejected)
    g1 = diffraction_grating(600.0, 532e-9, 1, num_grooves=5000)
    g3 = diffraction_grating(600.0, 532e-9, 3, num_grooves=5000)
    assert g1.m_max == 3 and g1.resolving_power == 5000 and g3.resolving_power == 15000
    _assert_close(g1.theta_m_deg, 18.614551, rel_tol=1e-6, label="T8 m=1")
    _assert_close(g3.theta_m_deg, 73.255695, rel_tol=1e-6, label="T8 m=3")
    g_raised = False
    try:
        diffraction_grating(600.0, 532e-9, 4)
    except ValueError:
        g_raised = True
    assert g_raised, "T8 must reject m=4 > m_max"

    # T9: Optimal Self-Consistency Theorem 2 Margin & Sample Complexity (arXiv:2511.12309v2)
    sc1 = sc_margin_and_samples(0.60, 0.25, 0.05)
    _assert_close(sc1.margin_m, 0.075403, rel_tol=1e-4, label="T9 margin")
    _assert_close(sc1.x_optimal, 39.7294, rel_tol=1e-4, label="T9 x_opt")
    assert sc1.x_ceil == 40 and sc1.error_bound_at_ceil <= 0.05 and sc1.speedup_vs_huang > 1.23

    # T10: Proposition 4.1 / Appendix C.3 Closed-Form Water-Filling (alpha=0.5)
    wf = fixed_allocation_waterfilling(0.01, alpha=0.5, m_eval=0.05)
    _assert_close(wf.x_bar, 13.3948, rel_tol=1e-4, label="T10 x_bar")
    _assert_close(wf.err_dataset, 0.190000, rel_tol=1e-6, label="T10 err")
    _assert_close(wf.x_at_m or 0.0, 32.1888, rel_tol=1e-4, label="T10 x(0.05)")

    # T11: ASC Beta CDF & PPR-1v1 Martingale Statistic + Symmetry + K=1 Erratum Guard
    _assert_close(asc_beta_cdf_half(0, 0), 0.5, abs_tol=1e-12, label="T11 sym 0,0")
    _assert_close(asc_beta_cdf_half(5, 5), 0.5, abs_tol=1e-12, label="T11 sym 5,5")
    _assert_close(asc_beta_cdf_half(10, 2), 0.01123047, rel_tol=1e-5, label="T11 ASC(10,2)")
    _assert_close(ppr_1v1_stat(10, 2, 4), 0.62841797, rel_tol=1e-5, label="T11 PPR(10,2,4)")
    _assert_close(ppr_1v1_stat(3, 0, 1), ppr_1v1_stat(3, 0, 2), abs_tol=1e-12, label="T11 K=1 guard")

    # T12: Blend-ASC Transition (ASC-dominated early -> PPR-dominated late + Runaway Cap)
    qs = [
        QuestionState("Q0_easy_early", 4, 0, 2, 4),
        QuestionState("Q1_tight_mid", 5, 4, 3, 9),
        QuestionState("Q2_noisy_hard", 3, 2, 5, 5),
        QuestionState("Q3_moderate", 6, 2, 2, 8),
    ]
    sel_early = blend_asc_select(qs, step_t=4, total_budget_T=40)
    sel_late = blend_asc_select(qs, step_t=36, total_budget_T=40)
    assert sel_early.selected_qid == "Q1_tight_mid", f"T12 early got {sel_early.selected_qid}"
    assert sel_late.selected_qid == "Q2_noisy_hard", f"T12 late got {sel_late.selected_qid}"
    # Runaway cap check: avg = 16/4 = 4, cap = 16*4 = 64; a question with 70 samples is excluded
    qs_cap = list(qs) + [QuestionState("Q4_runaway", 35, 35, 5, 70)]
    sel_cap = blend_asc_select(qs_cap, step_t=16, total_budget_T=40)
    assert "Q4_runaway" in sel_cap.excluded_by_cap and sel_cap.selected_qid != "Q4_runaway"

    print("APEX-HERMES v10.186 (Wave 199) SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
