"""APEX-HERMES v10.189 (Wave 202) — Deterministic Structural Concrete, Thick-Walled
Pressure Vessels & Discrete-Judge Best-of-N Allocation Guards.

Pure Python 3 standard-library module providing three verified deterministic guards:
1. Reinforced Concrete Flexure & One-Way Shear (ACI 318-19 / ACI 318-25, SI units:
   MPa, mm, N, kN, kN*m): Whitney stress block, beta_1, net tensile strain, tied
   phi transition, A_s,min, steel-yield guard, and one-way shear V_c/V_s with
   sqrt(f'c) <= 8.3 MPa cap (Section 22.5.3.1) and V_s <= V_s,max cap (Section 22.5.1.2).
2. Thick-Walled Pressure Vessels (Lame equations), Yield Criteria (von Mises &
   Tresca), and Shrink-Fit Interference Pressure (SI units: Pa/MPa, m).
3. Best-of-N Selection with Discrete Judges (Abdaljalil, Serpedin, Kurban,
   arXiv:2612.10757v1, Dec 2026): exact discrete selection E[Q_i_hat] (Eq. 1),
   ceiling & sufficient pool size (Eqs. 2-3), repeated judgment quadrature (Eq. 5),
   intermediate-level bound (Eq. 6), budgeted allocation G(m) (Eq. 7), and
   Appendix F label-free rubric calibration rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. ACI 318-19 / 318-25 Reinforced Concrete Flexure & One-Way Shear (SI)
# =============================================================================

ACI_ES_MPA = 200_000.0
ACI_EPS_CU = 0.003
ACI_SQRT_FC_SHEAR_CAP_MPA = 8.3


@dataclass(frozen=True)
class RCBeamFlexureResult:
    beta1: float
    a_mm: float
    c_mm: float
    eps_t: float
    eps_ty: float
    phi: float
    mn_knm: float
    phi_mn_knm: float
    as_min_mm2: float
    steel_yielded: bool
    meets_as_min: bool


@dataclass(frozen=True)
class RCBeamShearResult:
    sqrt_fc_eff_mpa: float
    vc_kn: float
    vs_kn: float
    vs_max_kn: float
    phi_vn_kn: float


def aci318_beta1(fc_mpa: float) -> float:
    """ACI 318-19/25 Table 22.2.2.4.3 Whitney stress block factor beta_1 (SI)."""
    if fc_mpa <= 0.0:
        raise ValueError("fc_mpa must be strictly positive")
    if fc_mpa <= 28.0:
        return 0.85
    return max(0.65, 0.85 - 0.05 * (fc_mpa - 28.0) / 7.0)


def aci318_singly_reinforced_flexure(
    b_mm: float,
    d_mm: float,
    fc_mpa: float,
    fy_mpa: float,
    as_mm2: float,
    bw_mm: float | None = None,
) -> RCBeamFlexureResult:
    """Evaluate singly-reinforced rectangular RC beam flexure per ACI 318-19/25 (SI).

    Units: b_mm, d_mm, bw_mm in mm; fc_mpa, fy_mpa in MPa; as_mm2 in mm^2.
    Returns moments in kN*m. Raises ValueError if inputs are non-positive or a > d.
    Flags steel_yielded=False if eps_t < eps_ty (Whitney closed form overstates a, Mn).
    """
    if b_mm <= 0.0 or d_mm <= 0.0 or fc_mpa <= 0.0 or fy_mpa <= 0.0 or as_mm2 <= 0.0:
        raise ValueError("b_mm, d_mm, fc_mpa, fy_mpa, and as_mm2 must be positive")
    bw = b_mm if bw_mm is None else bw_mm
    if bw <= 0.0:
        raise ValueError("bw_mm must be positive")

    beta1 = aci318_beta1(fc_mpa)
    a_mm = (as_mm2 * fy_mpa) / (0.85 * fc_mpa * b_mm)
    if a_mm > d_mm:
        raise ValueError(f"Compression block depth a={a_mm:.3f} mm exceeds effective depth d={d_mm:.3f} mm")

    c_mm = a_mm / beta1
    eps_t = ACI_EPS_CU * (d_mm - c_mm) / c_mm
    eps_ty = fy_mpa / ACI_ES_MPA
    steel_yielded = eps_t >= eps_ty

    # Tied / non-spiral section strength reduction factor phi (Table 21.2.2)
    if eps_t >= eps_ty + 0.003:
        phi = 0.90
    elif eps_t <= eps_ty:
        phi = 0.65
    else:
        phi = 0.65 + 0.25 * (eps_t - eps_ty) / 0.003

    mn_knm = as_mm2 * fy_mpa * (d_mm - 0.5 * a_mm) / 1.0e6
    phi_mn_knm = phi * mn_knm
    as_min_mm2 = max(0.25 * math.sqrt(fc_mpa), 1.4) * bw * d_mm / fy_mpa

    return RCBeamFlexureResult(
        beta1=beta1,
        a_mm=a_mm,
        c_mm=c_mm,
        eps_t=eps_t,
        eps_ty=eps_ty,
        phi=phi,
        mn_knm=mn_knm,
        phi_mn_knm=phi_mn_knm,
        as_min_mm2=as_min_mm2,
        steel_yielded=steel_yielded,
        meets_as_min=as_mm2 >= as_min_mm2,
    )


def aci318_one_way_shear(
    bw_mm: float,
    d_mm: float,
    fc_mpa: float,
    fyt_mpa: float,
    av_mm2: float,
    s_mm: float,
    lam: float = 1.0,
    phi_v: float = 0.75,
) -> RCBeamShearResult:
    """Evaluate ACI 318-19/25 one-way shear capacity (with A_v >= A_v,min, SI).

    Applies sqrt(f'c) <= 8.3 MPa cap (Section 22.5.3.1) and rejects V_s > V_s,max
    (Section 22.5.1.2, V_s,max = 0.66 * sqrt(f'c)_eff * b_w * d).
    """
    if bw_mm <= 0.0 or d_mm <= 0.0 or fc_mpa <= 0.0 or fyt_mpa <= 0.0 or s_mm <= 0.0:
        raise ValueError("Geometry, material strengths, and spacing s_mm must be positive")
    if av_mm2 < 0.0 or not (0.75 <= lam <= 1.0):
        raise ValueError("av_mm2 must be >= 0 and lam must lie in [0.75, 1.0]")

    sqrt_fc_eff = min(math.sqrt(fc_mpa), ACI_SQRT_FC_SHEAR_CAP_MPA)
    vc_kn = (0.17 * lam * sqrt_fc_eff * bw_mm * d_mm) / 1.0e3
    vs_kn = (av_mm2 * fyt_mpa * d_mm / s_mm) / 1.0e3
    vs_max_kn = (0.66 * sqrt_fc_eff * bw_mm * d_mm) / 1.0e3

    if vs_kn > vs_max_kn:
        raise ValueError(
            f"Shear reinforcement V_s={vs_kn:.4f} kN exceeds ACI 318 §22.5.1.2 cap "
            f"V_s,max={vs_max_kn:.4f} kN; enlarge cross-section"
        )

    phi_vn_kn = phi_v * (vc_kn + vs_kn)
    return RCBeamShearResult(
        sqrt_fc_eff_mpa=sqrt_fc_eff,
        vc_kn=vc_kn,
        vs_kn=vs_kn,
        vs_max_kn=vs_max_kn,
        phi_vn_kn=phi_vn_kn,
    )


# =============================================================================
# 2. Thick-Walled Pressure Vessels (Lame), Yield Criteria & Shrink-Fit (SI)
# =============================================================================

@dataclass(frozen=True)
class LameStressResult:
    r_m: float
    sigma_r_mpa: float
    sigma_theta_mpa: float
    sigma_z_mpa: float
    sigma_vm_mpa: float
    sigma_tresca_mpa: float
    sf_vm: float | None
    sf_tresca: float | None


def yield_criteria_3d(s1: float, s2: float, s3: float) -> Tuple[float, float]:
    """Return (von_mises, tresca) equivalent stresses for principal stresses (s1, s2, s3)."""
    d12 = s1 - s2
    d23 = s2 - s3
    d31 = s3 - s1
    sigma_vm = math.sqrt(0.5 * (d12 * d12 + d23 * d23 + d31 * d31))
    sigma_tresca = max(abs(d12), abs(d23), abs(d31))
    return sigma_vm, sigma_tresca


def lame_cylinder_stress(
    r_i_m: float,
    r_o_m: float,
    r_m: float,
    p_i_mpa: float,
    p_o_mpa: float = 0.0,
    closed_ends: bool = True,
    sy_mpa: float | None = None,
) -> LameStressResult:
    """Compute Lame principal stresses, von Mises & Tresca equivalents at radius r_m."""
    if not (0.0 < r_i_m < r_o_m):
        raise ValueError("Require 0 < r_i_m < r_o_m")
    if not (r_i_m - 1e-12 <= r_m <= r_o_m + 1e-12):
        raise ValueError("Evaluation radius r_m must lie within [r_i_m, r_o_m]")
    if p_i_mpa < 0.0 or p_o_mpa < 0.0:
        raise ValueError("Pressures p_i_mpa and p_o_mpa must be non-negative")
    if sy_mpa is not None and sy_mpa <= 0.0:
        raise ValueError("Yield strength sy_mpa must be positive")

    ri2 = r_i_m * r_i_m
    ro2 = r_o_m * r_o_m
    denom = ro2 - ri2
    a_coef = (p_i_mpa * ri2 - p_o_mpa * ro2) / denom
    b_coef = (p_i_mpa - p_o_mpa) * ri2 * ro2 / denom

    r2 = r_m * r_m
    sigma_r = a_coef - b_coef / r2
    sigma_theta = a_coef + b_coef / r2
    sigma_z = a_coef if closed_ends else 0.0

    sigma_vm, sigma_tresca = yield_criteria_3d(sigma_theta, sigma_r, sigma_z)
    sf_vm = (sy_mpa / sigma_vm) if (sy_mpa is not None and sigma_vm > 0.0) else None
    sf_tresca = (sy_mpa / sigma_tresca) if (sy_mpa is not None and sigma_tresca > 0.0) else None

    return LameStressResult(
        r_m=r_m,
        sigma_r_mpa=sigma_r,
        sigma_theta_mpa=sigma_theta,
        sigma_z_mpa=sigma_z,
        sigma_vm_mpa=sigma_vm,
        sigma_tresca_mpa=sigma_tresca,
        sf_vm=sf_vm,
        sf_tresca=sf_tresca,
    )


def shrink_fit_interface_pressure_mpa(
    e_mpa: float,
    delta_m: float,
    a_m: float,
    b_m: float,
    c_m: float,
) -> float:
    """Compute shrink-fit interface pressure (MPa) for identical-material shaft & hub.

    Geometry: 0 <= a_m < b_m < c_m (a_m = 0 for solid shaft); radial interference delta_m > 0.
    """
    if e_mpa <= 0.0 or delta_m <= 0.0:
        raise ValueError("Young's modulus e_mpa and radial interference delta_m must be positive")
    if not (0.0 <= a_m < b_m < c_m):
        raise ValueError("Require 0 <= a_m < b_m < c_m")

    a2, b2, c2 = a_m * a_m, b_m * b_m, c_m * c_m
    return (e_mpa * delta_m / (2.0 * (b_m ** 3))) * ((b2 - a2) * (c2 - b2) / (c2 - a2))


# =============================================================================
# 3. Best-of-N Selection with Discrete Judges (arXiv:2612.10757v1, Dec 2026)
# =============================================================================

def _std_norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _std_norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bon_exact_expected_quality(
    pmf: Sequence[float],
    cond_means: Sequence[float],
    n_candidates: int,
) -> float:
    """Theorem 1, Eq. (1): E[Q_{i_hat}] = sum_j (F_j^N - F_{j-1}^N) * mu_j."""
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1")
    if len(pmf) == 0 or len(pmf) != len(cond_means):
        raise ValueError("pmf and cond_means must be non-empty and of equal length")
    total = sum(pmf)
    if any(p < -1e-12 for p in pmf) or abs(total - 1.0) > 1e-6:
        raise ValueError(f"pmf must be non-negative and sum to 1 (got {total})")

    cdf_prev = 0.0
    expected = 0.0
    for p, mu in zip(pmf, cond_means):
        cdf_curr = min(1.0, max(0.0, cdf_prev + p))
        expected += (cdf_curr ** n_candidates - cdf_prev ** n_candidates) * mu
        cdf_prev = cdf_curr
    return expected


def bon_convergence_bound_and_n_suff(
    pmf: Sequence[float],
    cond_means: Sequence[float],
    n_candidates: int,
    eps: float = 0.05,
) -> Tuple[float, float, int]:
    """Corollary 2, Eqs. (2)-(3): (ceiling mu_M, gap_bound R*(1-q)^N, N_suff)."""
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    q = pmf[-1]
    if not (0.0 < q < 1.0):
        raise ValueError("Top-score probability q must lie strictly in (0, 1)")
    mu_top = cond_means[-1]
    r_span = max(cond_means) - min(cond_means)
    gap_bound = r_span * ((1.0 - q) ** n_candidates)
    n_suff = 1 if r_span <= eps else math.ceil(math.log(r_span / eps) / (-math.log(1.0 - q)))
    return mu_top, gap_bound, n_suff


def bon_gaussian_rubric_moments(
    thresholds: Sequence[float],
    rho: float = 0.3,
    alpha: float = 1.0,
    beta: float = 0.4,
    sigma: float = 1.5,
    n_grid: int = 801,
    z_lim: float = 8.0,
) -> Tuple[List[float], List[float]]:
    """Compute exact (pmf, cond_means) for K-level discrete judge under Section 6 Gaussian model.

    Latent Z ~ N(0, var_z) with var_z = alpha^2 + 2*alpha*beta*rho + beta^2,
    E[Q | Z = z] = ((alpha + beta*rho) / var_z) * z, and noisy score Z + eps (eps ~ N(0, sigma^2)).
    """
    if sigma <= 0.0 or n_grid < 51:
        raise ValueError("sigma must be positive and n_grid >= 51")
    for idx in range(len(thresholds) - 1):
        if thresholds[idx] >= thresholds[idx + 1]:
            raise ValueError("thresholds must be strictly increasing")

    var_z = alpha * alpha + 2.0 * alpha * beta * rho + beta * beta
    sd_z = math.sqrt(var_z)
    slope_q_given_z = (alpha + beta * rho) / var_z

    k_levels = len(thresholds) + 1
    pmf = [0.0] * k_levels
    num = [0.0] * k_levels

    dz = (2.0 * z_lim) / n_grid
    for g in range(n_grid):
        u = -z_lim + (g + 0.5) * dz
        w = _std_norm_pdf(u) * dz
        z = sd_z * u
        eq_z = slope_q_given_z * z

        prev_cdf = 0.0
        for j in range(k_levels):
            curr_cdf = 1.0 if j == k_levels - 1 else _std_norm_cdf((thresholds[j] - z) / sigma)
            pj = max(0.0, curr_cdf - prev_cdf)
            pmf[j] += w * pj
            num[j] += w * eq_z * pj
            prev_cdf = curr_cdf

    total_p = sum(pmf)
    pmf = [p / total_p for p in pmf]
    cond_means = [(num[j] / (pmf[j] * total_p)) if pmf[j] > 0.0 else 0.0 for j in range(k_levels)]
    return pmf, cond_means


def bon_repeated_top_level_moments(
    t_top: float,
    m_reps: int,
    rho: float = 0.3,
    alpha: float = 1.0,
    beta: float = 0.4,
    sigma: float = 1.5,
    n_grid: int = 801,
    z_lim: float = 8.0,
) -> Tuple[float, float]:
    """Proposition 4, Eq. (5): return (q(m), mu_M(m)) for m repeated binary checks at t_top."""
    if m_reps < 1 or sigma <= 0.0:
        raise ValueError("m_reps must be >= 1 and sigma > 0")
    var_z = alpha * alpha + 2.0 * alpha * beta * rho + beta * beta
    sd_z = math.sqrt(var_z)
    slope_q_given_z = (alpha + beta * rho) / var_z

    q_m = 0.0
    num_m = 0.0
    dz = (2.0 * z_lim) / n_grid
    for g in range(n_grid):
        u = -z_lim + (g + 0.5) * dz
        w = _std_norm_pdf(u) * dz
        z = sd_z * u
        p_z = 1.0 - _std_norm_cdf((t_top - z) / sigma)
        pm = p_z ** m_reps
        q_m += w * pm
        num_m += w * (slope_q_given_z * z) * pm

    if q_m <= 0.0:
        raise ValueError("Top-score probability underflowed to zero")
    return q_m, num_m / q_m


def bon_budgeted_binary_allocation(
    budget: int,
    m_options: Sequence[int],
    t_top: float = 1.2,
    rho: float = 0.3,
    alpha: float = 1.0,
    beta: float = 0.4,
    sigma: float = 1.5,
) -> Tuple[int, Dict[int, float]]:
    """Eq. (7) budgeted allocation G(m) for binary top-threshold judge with N = B / m.

    For binary judge passing all m checks: top bin has prob q(m) and mean mu_M(m);
    complementary bin has prob 1 - q(m) and mean -q(m)*mu_M(m)/(1 - q(m)) since E[Q] = 0.
    Returns (m_star, {m: G(m)}).
    """
    if budget < 1 or not m_options:
        raise ValueError("budget must be >= 1 and m_options non-empty")
    scores: Dict[int, float] = {}
    for m in m_options:
        if m < 1 or budget % m != 0:
            raise ValueError(f"m={m} must be a positive divisor of budget={budget}")
        n_cand = budget // m
        q_m, mu_top = bon_repeated_top_level_moments(t_top, m, rho, alpha, beta, sigma)
        mu_rest = (-q_m * mu_top) / (1.0 - q_m)
        scores[m] = bon_exact_expected_quality([1.0 - q_m, q_m], [mu_rest, mu_top], n_cand)
    best_m = max(scores, key=lambda k: scores[k])
    return best_m, scores


def bon_label_free_calibrate_rubrics(
    designs: Sequence[Tuple[str, int, Sequence[float]]],
    n_candidates: int,
) -> List[Tuple[str, int, float, int]]:
    """Appendix F label-free deterministic rubric calibration rule.

    Each design is (name, K_levels, survival_profile S_hat where S_hat[j] = P(S_bar >= s_j)).
    Computes j* = max{j : N * S_hat[j] >= 1} and ranks designs by minimizing S_hat[j*],
    breaking ties toward larger K_levels.
    Returns sorted list of (name, j_star, s_hat_j_star, K_levels).
    """
    if n_candidates < 1 or not designs:
        raise ValueError("n_candidates must be >= 1 and designs non-empty")
    ranked: List[Tuple[str, int, float, int]] = []
    for name, k_levels, surv in designs:
        if not surv or k_levels < 2:
            raise ValueError(f"Invalid design {name}: require non-empty survival and K >= 2")
        j_star = 0
        for j, s_val in enumerate(surv):
            if n_candidates * s_val >= 1.0 - 1e-12:
                j_star = j
        ranked.append((name, j_star, surv[j_star], k_levels))
    ranked.sort(key=lambda item: (item[2], -item[3], item[0]))
    return ranked


# =============================================================================
# Deterministic 12-Test Verification Suite
# =============================================================================

def _run_selftests() -> None:
    # 1. ACI 318 flexure: tension-controlled benchmark
    r1 = aci318_singly_reinforced_flexure(300.0, 500.0, 28.0, 420.0, 1500.0)
    assert math.isclose(r1.beta1, 0.85, abs_tol=1e-9)
    assert math.isclose(r1.a_mm, 88.2353, abs_tol=1e-3)
    assert math.isclose(r1.c_mm, 103.8062, abs_tol=1e-3)
    assert math.isclose(r1.eps_t, 0.011450, abs_tol=1e-5)
    assert math.isclose(r1.phi, 0.90, abs_tol=1e-9)
    assert math.isclose(r1.mn_knm, 287.2059, abs_tol=1e-3)
    assert math.isclose(r1.phi_mn_knm, 258.4853, abs_tol=1e-3)
    assert math.isclose(r1.as_min_mm2, 500.0, abs_tol=1e-6)
    assert r1.steel_yielded and r1.meets_as_min

    # 2. ACI 318 flexure: HSC + transition phi + unyielded guard + a > d guard
    r2 = aci318_singly_reinforced_flexure(300.0, 500.0, 49.0, 420.0, 4700.0)
    assert math.isclose(r2.beta1, 0.70, abs_tol=1e-9)
    assert math.isclose(r2.a_mm, 157.9832, abs_tol=1e-3)
    assert math.isclose(r2.c_mm, 225.6903, abs_tol=1e-3)
    assert math.isclose(r2.eps_t, 0.003646, abs_tol=1e-5)
    assert math.isclose(r2.phi, 0.7789, abs_tol=1e-3)
    assert math.isclose(r2.mn_knm, 831.0706, abs_tol=1e-3)
    assert math.isclose(r2.phi_mn_knm, 647.2846, abs_tol=1e-2)
    r2_unyielded = aci318_singly_reinforced_flexure(300.0, 500.0, 28.0, 420.0, 4500.0)
    assert not r2_unyielded.steel_yielded and math.isclose(r2_unyielded.phi, 0.65, abs_tol=1e-9)
    try:
        aci318_singly_reinforced_flexure(300.0, 500.0, 28.0, 420.0, 9000.0)
        raise AssertionError("Expected ValueError for a > d")
    except ValueError:
        pass

    # 3. ACI 318 one-way shear within cap + sqrt(f'c) <= 8.3 MPa cap
    sh1 = aci318_one_way_shear(300.0, 500.0, 28.0, 420.0, 150.0, 150.0, lam=1.0)
    assert math.isclose(sh1.vc_kn, 134.9333, abs_tol=1e-3)
    assert math.isclose(sh1.vs_kn, 210.0, abs_tol=1e-6)
    assert math.isclose(sh1.vs_max_kn, 523.8588, abs_tol=1e-3)
    assert math.isclose(sh1.phi_vn_kn, 258.7000, abs_tol=1e-3)
    sh_hsc = aci318_one_way_shear(300.0, 500.0, 100.0, 420.0, 150.0, 150.0)
    assert math.isclose(sh_hsc.sqrt_fc_eff_mpa, 8.3, abs_tol=1e-9)

    # 4. ACI 318 one-way shear exceeding Section 22.5.1.2 cap must raise ValueError
    try:
        aci318_one_way_shear(300.0, 500.0, 28.0, 420.0, 400.0, 100.0)
        raise AssertionError("Expected ValueError when V_s > V_s,max")
    except ValueError:
        pass

    # 5. Lame thick-walled cylinder: internal-only closed & open ends + exact 2/sqrt(3) ratio
    li = lame_cylinder_stress(0.10, 0.20, 0.10, 50.0, 0.0, closed_ends=True, sy_mpa=250.0)
    lo = lame_cylinder_stress(0.10, 0.20, 0.20, 50.0, 0.0, closed_ends=True, sy_mpa=250.0)
    li_open = lame_cylinder_stress(0.10, 0.20, 0.10, 50.0, 0.0, closed_ends=False, sy_mpa=250.0)
    assert math.isclose(li.sigma_r_mpa, -50.0, abs_tol=1e-9)
    assert math.isclose(li.sigma_theta_mpa, 83.333333, abs_tol=1e-5)
    assert math.isclose(li.sigma_z_mpa, 16.666667, abs_tol=1e-5)
    assert math.isclose(li.sigma_vm_mpa, 115.470054, abs_tol=1e-5)
    assert math.isclose(li.sigma_tresca_mpa, 133.333333, abs_tol=1e-5)
    assert math.isclose(li.sigma_tresca_mpa / li.sigma_vm_mpa, 2.0 / math.sqrt(3.0), abs_tol=1e-9)
    assert math.isclose(li.sf_vm or 0.0, 2.165064, abs_tol=1e-5)
    assert math.isclose(li.sf_tresca or 0.0, 1.875000, abs_tol=1e-5)
    assert math.isclose(lo.sigma_r_mpa, 0.0, abs_tol=1e-9)
    assert math.isclose(lo.sigma_theta_mpa, 33.333333, abs_tol=1e-5)
    assert math.isclose(lo.sigma_vm_mpa, 28.867513, abs_tol=1e-5)
    assert math.isclose(li_open.sigma_vm_mpa, 116.666667, abs_tol=1e-5)
    assert math.isclose(li_open.sf_vm or 0.0, 2.142857, abs_tol=1e-5)

    # 6. Lame combined internal & external pressure + radial/hoop sum invariant
    lc_i = lame_cylinder_stress(0.08, 0.14, 0.08, 80.0, 20.0, closed_ends=True)
    lc_m = lame_cylinder_stress(0.08, 0.14, 0.11, 80.0, 20.0, closed_ends=True)
    lc_o = lame_cylinder_stress(0.08, 0.14, 0.14, 80.0, 20.0, closed_ends=True)
    assert math.isclose(lc_i.sigma_r_mpa, -80.0, abs_tol=1e-9)
    assert math.isclose(lc_i.sigma_theta_mpa, 98.181818, abs_tol=1e-5)
    assert math.isclose(lc_o.sigma_r_mpa, -20.0, abs_tol=1e-9)
    assert math.isclose(lc_o.sigma_theta_mpa, 38.181818, abs_tol=1e-5)
    assert math.isclose(lc_i.sigma_r_mpa + lc_i.sigma_theta_mpa, 18.181818, abs_tol=1e-5)
    assert math.isclose(lc_m.sigma_r_mpa + lc_m.sigma_theta_mpa, 2.0 * lc_m.sigma_z_mpa, abs_tol=1e-9)

    # 7. Shrink-fit hollow & solid shaft + hub stresses at r=b + domain guards
    p_hollow = shrink_fit_interface_pressure_mpa(200_000.0, 50e-6, 0.025, 0.05, 0.10)
    p_solid = shrink_fit_interface_pressure_mpa(200_000.0, 50e-6, 0.0, 0.05, 0.10)
    assert math.isclose(p_hollow, 60.0, abs_tol=1e-6)
    assert math.isclose(p_solid, 75.0, abs_tol=1e-6)
    hub_i = lame_cylinder_stress(0.05, 0.10, 0.05, p_hollow, 0.0, closed_ends=False)
    assert math.isclose(hub_i.sigma_theta_mpa, 100.0, abs_tol=1e-6)
    assert math.isclose(hub_i.sigma_vm_mpa, 140.0, abs_tol=1e-6)
    try:
        shrink_fit_interface_pressure_mpa(200_000.0, 50e-6, 0.06, 0.05, 0.10)
        raise AssertionError("Expected ValueError for a >= b")
    except ValueError:
        pass

    # 8. arXiv:2612.10757v1 Eqs. (1)-(3): exact discrete BoN, ceiling, gap bound, N_suff
    pmf5, mu5 = bon_gaussian_rubric_moments((-1.2, -0.4, 0.4, 1.2))
    assert math.isclose(pmf5[-1], 0.264966, abs_tol=1e-5)
    assert math.isclose(mu5[-1], 0.724639, abs_tol=1e-5)
    eq_n1 = bon_exact_expected_quality(pmf5, mu5, 1)
    eq_n4 = bon_exact_expected_quality(pmf5, mu5, 4)
    eq_n16 = bon_exact_expected_quality(pmf5, mu5, 16)
    eq_n64 = bon_exact_expected_quality(pmf5, mu5, 64)
    assert math.isclose(eq_n1, 0.0, abs_tol=1e-6)
    assert math.isclose(eq_n4, 0.546102, abs_tol=1e-5)
    assert math.isclose(eq_n16, 0.721092, abs_tol=1e-5)
    assert math.isclose(eq_n64, 0.724639, abs_tol=1e-5)
    mu_top, gap_n4, n_suff = bon_convergence_bound_and_n_suff(pmf5, mu5, 4, eps=0.05)
    assert math.isclose(mu_top, 0.724639, abs_tol=1e-5)
    assert (mu_top - eq_n4) <= gap_n4 + 1e-12
    assert n_suff == 11

    # 9. arXiv:2612.10757v1 Prop. 4 Eq. (5): m=32 repeated judgments
    q1, m1 = bon_repeated_top_level_moments(1.2, 1)
    q32, m32 = bon_repeated_top_level_moments(1.2, 32)
    assert math.isclose(q32, 0.00072646, abs_tol=1e-6)
    assert math.isclose(m32, 2.940557, abs_tol=1e-4)
    assert math.isclose(q1 / q32, 364.74, abs_tol=0.5)

    # 10. arXiv:2612.10757v1 Cor. 5 Eq. (6): intermediate-level bound across Nq regimes
    for t_top in (1.2, 3.0, 4.5, 6.0):
        pmf_a, mu_a = bon_gaussian_rubric_moments((t_top,))
        t_grid_20 = [t_top - 0.5 * (18 - i) for i in range(19)]
        pmf_b, mu_b = bon_gaussian_rubric_moments(t_grid_20)
        val_a = bon_exact_expected_quality(pmf_a, mu_a, 256)
        val_b = bon_exact_expected_quality(pmf_b, mu_b, 256)
        r_a = max(mu_a) - min(mu_a)
        r_b = max(mu_b) - min(mu_b)
        q_top = pmf_a[-1]
        assert abs(val_a - val_b) <= (r_a + r_b) * ((1.0 - q_top) ** 256) + 1e-9
        if t_top == 6.0:
            assert val_b > val_a + 1.0  # Low-Nq regime: intermediate levels matter strongly

    # 11. arXiv:2612.10757v1 Eq. (7): budgeted allocation G(m) interior optimum at B=256
    best_m, g_scores = bon_budgeted_binary_allocation(256, (1, 2, 4, 8, 16, 32), t_top=1.2)
    assert best_m == 4
    assert math.isclose(g_scores[1], 0.724639, abs_tol=1e-4)
    assert math.isclose(g_scores[4], 1.463668, abs_tol=1e-4)
    assert math.isclose(g_scores[16], 0.108049, abs_tol=1e-4)
    assert g_scores[4] > g_scores[1] and g_scores[4] > g_scores[16]

    # 12. arXiv:2612.10757v1 Appendix F label-free calibration ranking + guard
    designs = [
        ("overstrict", 5, [1.0, 0.001, 0.0005, 0.0001, 0.0]),
        ("lenient_K5", 5, [1.0, 0.85, 0.65, 0.45, 0.25]),
        ("tuned_K5", 5, [1.0, 0.50, 0.20, 0.05, 0.005]),
        ("tuned_K20", 20, [1.0] + [0.9 - 0.045 * i for i in range(17)] + [0.005, 0.001]),
    ]
    ranked = bon_label_free_calibrate_rubrics(designs, n_candidates=256)
    assert [r[0] for r in ranked] == ["tuned_K20", "tuned_K5", "lenient_K5", "overstrict"]
    assert ranked[0][1] == 18 and math.isclose(ranked[0][2], 0.005, abs_tol=1e-12)
    try:
        bon_exact_expected_quality([0.5, 0.3], [0.0, 1.0], 4)
        raise AssertionError("Expected ValueError for unnormalized PMF")
    except ValueError:
        pass

    print("WAVE 202 (v10.189) CONCRETE + LAME + BON-DISCRETE-JUDGE SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    _run_selftests()
