"""APEX-HERMES v10.176 (Wave 189): Deterministic Verification Guards.

Modules included (pure Python 3 stdlib, zero external dependencies):
1. Geometric Optics, Photonics & Radiometry (SI):
   - Thin lens & lensmaker's equation (Cartesian sign convention, biconvex R2 < 0 guard, s_o = f infinity)
   - Snell's law, TIR critical angle (n1 > n2 guard), step-index fiber NA, acceptance angle & V-number (J0 root 2.4048255577)
   - Beer-Lambert optical attenuation (decadic A = eps*c*l vs Napierian alpha = ln(10)*eps*c guard)
   - Rayleigh angular resolution limit (rad & arcsec) & Wien's displacement / Stefan-Boltzmann laws
   References: NIST CODATA 2022 (b, sigma), Hecht 5e, Saleh & Teich 3e, MIT OCW 2.71, RP Photonics, LibreTexts.
2. Nuclear Physics & Radiation Shielding Fundamentals (SI):
   - Radioactive decay & activity (Bq vs exact 1 Ci = 3.7e10 Bq)
   - Two-nuclide Bateman decay chain with smooth L'Hopital limit guard when |lam2 - lam1|/lam1 <= 1e-8
   - Gamma shielding attenuation (HVL = ln(2)/mu, TVL = ln(10)/mu, ratio log2(10)) & inverse-square law
   - Six-factor formula (k_inf, k_eff) & exact reactivity rho = (k_eff - 1)/k_eff (pcm & dollars, vs k-1 trap)
   References: Lamarsh & Baratta, Knoll, NIST XCOM / XrayMassCoef, US NRC Glossary & H-201, MIT OCW 22.01 / 22.05.
3. GenV Generative Reward Model Verification & Gated Escalation (arXiv:2609.11085):
   - Reference-relative Verdict-Preserving-Unfaithfulness (VPU) indicator & Proposition 1 empirical AUROC
   - Single-forward-pass GenV continuous readout f_theta(x, s) from probabilities or logits (eps = 1e-9)
   - Best-of-N selection + gated escalation routing (best_score < tau_esc)
   Reference: Singh et al. (2026), "Beyond Solver Verdicts: Generative Reward Models for Autoformalization", arXiv:2609.11085.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

B_WIEN_SI: float = 2.897771955e-3      # Exact CODATA 2022 Wien constant [m*K]
SIGMA_SB_SI: float = 5.670374419e-8    # Exact CODATA 2022 Stefan-Boltzmann [W/(m^2*K^4)]
J0_FIRST_ZERO: float = 2.404825557696  # First positive root of Bessel J0 (single-mode cutoff)
LN10: float = math.log(10.0)
LN2: float = math.log(2.0)
BQ_PER_CI: float = 3.7e10              # Exact defined Curie-to-Becquerel factor
SEC_PER_JULIAN_YEAR: float = 365.25 * 86400.0


# =============================================================================
# 1. Geometric Optics, Photonics & Radiometry (SI)
# =============================================================================

def thin_lens_cartesian(
    n_lens: float,
    r1_m: float,
    r2_m: float,
    s_o_m: float,
    tol: float = 1e-12,
) -> Dict[str, float]:
    """Thin lens & lensmaker's equation in air under Cartesian sign convention."""
    if n_lens <= 0.0:
        raise ValueError("Refractive index n_lens must be > 0.")
    if abs(r1_m) <= tol or abs(r2_m) <= tol:
        raise ValueError("Radii of curvature r1_m and r2_m must be non-zero.")
    if s_o_m <= 0.0:
        raise ValueError("Object distance s_o_m must be > 0.")

    inv_f = (n_lens - 1.0) * (1.0 / r1_m - 1.0 / r2_m)
    if abs(inv_f) <= tol:
        f_m = math.inf
    else:
        f_m = 1.0 / inv_f

    inv_si = inv_f - (1.0 / s_o_m)
    if abs(inv_si) <= tol:
        s_i_m = math.inf
        mag = math.inf
    else:
        s_i_m = 1.0 / inv_si
        mag = -s_i_m / s_o_m

    return {
        "focal_length_m": f_m,
        "image_distance_m": s_i_m,
        "magnification": mag,
    }


def step_index_fiber_snell(
    n_core: float,
    n_clad: float,
    core_radius_a_m: float,
    wavelength_m: float,
    n_ambient: float = 1.0,
) -> Dict[str, object]:
    """Compute TIR critical angle, NA, acceptance half-angle, V-number, and single-mode cutoff."""
    if not (n_core > n_clad > 0.0):
        raise ValueError("Step-index guidance & TIR require n_core > n_clad > 0.")
    if core_radius_a_m <= 0.0 or wavelength_m <= 0.0 or n_ambient <= 0.0:
        raise ValueError("core_radius_a_m, wavelength_m, and n_ambient must be > 0.")

    theta_c_rad = math.asin(n_clad / n_core)
    na = math.sqrt(n_core ** 2 - n_clad ** 2)
    na_ratio = na / n_ambient
    theta_a_rad = math.pi / 2.0 if na_ratio >= 1.0 else math.asin(na_ratio)
    v_number = (2.0 * math.pi * core_radius_a_m / wavelength_m) * na
    cutoff_wavelength_m = (2.0 * math.pi * core_radius_a_m * na) / J0_FIRST_ZERO

    return {
        "theta_c_rad": theta_c_rad,
        "theta_c_deg": math.degrees(theta_c_rad),
        "numerical_aperture": na,
        "theta_a_rad": theta_a_rad,
        "theta_a_deg": math.degrees(theta_a_rad),
        "v_number": v_number,
        "is_single_mode": v_number < J0_FIRST_ZERO,
        "cutoff_wavelength_m": cutoff_wavelength_m,
    }


def beer_lambert_attenuation(
    eps_m2_mol: float,
    conc_mol_m3: float,
    path_l_m: float,
) -> Dict[str, float]:
    """Compute decadic absorbance A, transmittance 10^(-A), and Napierian alpha = ln(10)*eps*c."""
    if eps_m2_mol < 0.0 or conc_mol_m3 < 0.0 or path_l_m < 0.0:
        raise ValueError("eps_m2_mol, conc_mol_m3, and path_l_m must be >= 0.")

    absorbance = eps_m2_mol * conc_mol_m3 * path_l_m
    transmittance_dec = 10.0 ** (-absorbance)
    alpha_napierian_m_inv = LN10 * eps_m2_mol * conc_mol_m3
    transmittance_nap = math.exp(-alpha_napierian_m_inv * path_l_m)
    exp_minus_a_trap = math.exp(-absorbance)

    return {
        "absorbance_decadic": absorbance,
        "transmittance": transmittance_dec,
        "alpha_napierian_m_inv": alpha_napierian_m_inv,
        "transmittance_napierian_check": transmittance_nap,
        "exp_minus_a_trap": exp_minus_a_trap,
    }


def rayleigh_wien_radiometry(
    wavelength_m: float,
    aperture_d_m: float,
    temperature_k: float,
) -> Dict[str, float]:
    """Compute Rayleigh angular resolution (rad & arcsec), Wien lambda_max, and Stefan-Boltzmann M."""
    if wavelength_m <= 0.0 or aperture_d_m <= 0.0 or temperature_k <= 0.0:
        raise ValueError("wavelength_m, aperture_d_m, and temperature_k must be > 0.")

    theta_r_rad = 1.22 * wavelength_m / aperture_d_m
    theta_r_arcsec = math.degrees(theta_r_rad) * 3600.0
    lambda_max_m = B_WIEN_SI / temperature_k
    exitance_w_m2 = SIGMA_SB_SI * (temperature_k ** 4)

    return {
        "theta_r_rad": theta_r_rad,
        "theta_r_arcsec": theta_r_arcsec,
        "lambda_max_m": lambda_max_m,
        "exitance_w_m2": exitance_w_m2,
    }


# =============================================================================
# 2. Nuclear Physics & Radiation Shielding Fundamentals (SI)
# =============================================================================

def radioactive_decay_si(
    half_life_s: float,
    elapsed_t_s: float,
    a0_bq: Optional[float] = None,
    a0_ci: Optional[float] = None,
) -> Dict[str, float]:
    """Compute decay constant, nuclei count, and activity in Bq and Ci."""
    if half_life_s <= 0.0 or elapsed_t_s < 0.0:
        raise ValueError("half_life_s > 0 and elapsed_t_s >= 0 required.")
    if a0_bq is None and a0_ci is None:
        raise ValueError("Provide either a0_bq or a0_ci.")
    init_bq = a0_bq if a0_bq is not None else float(a0_ci) * BQ_PER_CI
    if init_bq < 0.0:
        raise ValueError("Initial activity must be >= 0.")

    lam = LN2 / half_life_s
    n0 = init_bq / lam
    decay_factor = math.exp(-lam * elapsed_t_s)
    n_t = n0 * decay_factor
    a_t_bq = init_bq * decay_factor

    return {
        "lambda_s_inv": lam,
        "n0_nuclei": n0,
        "n_t_nuclei": n_t,
        "a_t_bq": a_t_bq,
        "a_t_ci": a_t_bq / BQ_PER_CI,
    }


def bateman_two_nuclide(
    t_half_1_s: float,
    t_half_2_s: float,
    n1_0: float,
    t_s: float,
    n2_0: float = 0.0,
    rel_tol: float = 1e-8,
) -> Dict[str, float]:
    """Two-nuclide Bateman chain (1 -> 2 -> stable) with smooth L'Hopital limit guard."""
    if t_half_1_s <= 0.0 or t_half_2_s <= 0.0 or n1_0 < 0.0 or n2_0 < 0.0 or t_s < 0.0:
        raise ValueError("Half-lives > 0 and populations/time >= 0 required.")

    lam1 = LN2 / t_half_1_s
    lam2 = LN2 / t_half_2_s
    n1_t = n1_0 * math.exp(-lam1 * t_s)

    if abs(lam2 - lam1) / lam1 <= rel_tol:
        n2_t = (lam1 * n1_0 * t_s + n2_0) * math.exp(-lam1 * t_s)
        t_max_s = 1.0 / lam1
        used_lhopital = 1.0
    else:
        n2_t = (lam1 / (lam2 - lam1)) * n1_0 * (
            math.exp(-lam1 * t_s) - math.exp(-lam2 * t_s)
        ) + n2_0 * math.exp(-lam2 * t_s)
        t_max_s = math.log(lam2 / lam1) / (lam2 - lam1)
        used_lhopital = 0.0

    return {
        "lambda1_s_inv": lam1,
        "lambda2_s_inv": lam2,
        "n1_t": n1_t,
        "n2_t": n2_t,
        "a1_t_bq": lam1 * n1_t,
        "a2_t_bq": lam2 * n2_t,
        "t_max_s": t_max_s,
        "used_lhopital_limit": used_lhopital,
    }


def gamma_shielding_inverse_square(
    mu_over_rho_m2_kg: float,
    rho_kg_m3: float,
    thickness_x_m: float,
    buildup_b: float = 1.0,
    d1_rate: Optional[float] = None,
    r1_m: Optional[float] = None,
    r2_m: Optional[float] = None,
) -> Dict[str, float]:
    """Compute linear attenuation mu, HVL, TVL, attenuated fraction B*exp(-mu*x), and 1/r^2."""
    if mu_over_rho_m2_kg <= 0.0 or rho_kg_m3 <= 0.0 or thickness_x_m < 0.0 or buildup_b < 1.0:
        raise ValueError("mu_over_rho, rho > 0; thickness >= 0; buildup_b >= 1 required.")

    mu_m_inv = mu_over_rho_m2_kg * rho_kg_m3
    hvl_m = LN2 / mu_m_inv
    tvl_m = LN10 / mu_m_inv
    transmission = buildup_b * math.exp(-mu_m_inv * thickness_x_m)

    out: Dict[str, float] = {
        "mu_m_inv": mu_m_inv,
        "hvl_m": hvl_m,
        "tvl_m": tvl_m,
        "tvl_over_hvl": tvl_m / hvl_m,
        "transmission_ratio": transmission,
    }
    if d1_rate is not None and r1_m is not None and r2_m is not None:
        if r1_m <= 0.0 or r2_m <= 0.0 or d1_rate < 0.0:
            raise ValueError("r1_m > 0, r2_m > 0, and d1_rate >= 0 required.")
        out["d2_inverse_square"] = d1_rate * ((r1_m / r2_m) ** 2)
    return out


def six_factor_reactivity(
    eta: float,
    f_util: float,
    p_res: float,
    eps_fast: float,
    p_fnl: float,
    p_tnl: float,
    beta_eff: float = 0.0065,
) -> Dict[str, float]:
    """Compute six-factor k_inf, k_eff, exact reactivity (dimless, pcm, $) vs k-1 trap."""
    if min(eta, f_util, p_res, eps_fast, p_fnl, p_tnl, beta_eff) <= 0.0:
        raise ValueError("All six factors and beta_eff must be > 0.")

    k_inf = eta * f_util * p_res * eps_fast
    k_eff = k_inf * p_fnl * p_tnl
    rho_exact = (k_eff - 1.0) / k_eff
    rho_pcm = rho_exact * 1.0e5
    rho_dollars = rho_exact / beta_eff
    k_minus_1_trap = k_eff - 1.0

    return {
        "k_inf": k_inf,
        "k_eff": k_eff,
        "rho_exact": rho_exact,
        "rho_pcm": rho_pcm,
        "rho_dollars": rho_dollars,
        "k_minus_1_trap": k_minus_1_trap,
    }


# =============================================================================
# 3. GenV Generative Reward Model Verification & Gated Escalation (arXiv:2609.11085)
# =============================================================================

def genv_continuous_readout(
    probs_or_logits: Mapping[str, float],
    from_logits: bool = False,
    yes_tokens: Sequence[str] = ("Yes", "yes"),
    no_tokens: Sequence[str] = ("No", "no"),
    eps: float = 1e-9,
) -> float:
    """Compute GenV Eq. (4) continuous verification score f_theta(x, s) in [0, 1]."""
    if not probs_or_logits:
        raise ValueError("probs_or_logits cannot be empty.")

    if from_logits:
        max_l = max(probs_or_logits.values())
        exps = {k: math.exp(v - max_l) for k, v in probs_or_logits.items()}
        z = sum(exps.values())
        probs = {k: v / z for k, v in exps.items()}
    else:
        probs = dict(probs_or_logits)

    p_yes = sum(probs.get(tok, 0.0) for tok in yes_tokens)
    p_no = sum(probs.get(tok, 0.0) for tok in no_tokens)
    return p_yes / (p_yes + p_no + eps)


def genv_vpu_and_auroc(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    v_candidate: int = 1,
    v_ref: int = 1,
    is_equivalent: int = 0,
) -> Dict[str, float]:
    """Compute VPU indicator (Eq. 2) and empirical AUROC with half-credit ties (Proposition 1)."""
    if not pos_scores or not neg_scores:
        raise ValueError("pos_scores and neg_scores must be non-empty.")

    vpu_flag = 1.0 if (v_candidate == v_ref and is_equivalent == 0) else 0.0

    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for sp in pos_scores:
        for sn in neg_scores:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    auroc = wins / float(total)
    return {"vpu_flag": vpu_flag, "auroc": auroc}


def genv_best_of_n_route(
    candidates: Sequence[Tuple[str, float]],
    tau_esc: float = 0.70,
) -> Dict[str, object]:
    """Select Best-of-N candidate by GenV score and trigger gated escalation if best < tau_esc."""
    if not candidates:
        raise ValueError("candidates cannot be empty.")
    if not (0.0 < tau_esc < 1.0):
        raise ValueError("tau_esc must lie in (0, 1).")

    best_id, best_score = max(candidates, key=lambda item: float(item[1]))
    return {
        "selected": best_id,
        "best_score": float(best_score),
        "escalate": float(best_score) < tau_esc,
    }


# =============================================================================
# 12 Deterministic Selftests
# =============================================================================

def _run_selftests() -> None:
    # 1. Thin lens & lensmaker's equation (Cartesian biconvex R1 > 0, R2 < 0)
    lens = thin_lens_cartesian(n_lens=1.50, r1_m=0.10, r2_m=-0.15, s_o_m=0.30)
    assert math.isclose(lens["focal_length_m"], 0.12, rel_tol=1e-9)
    assert math.isclose(lens["image_distance_m"], 0.20, rel_tol=1e-9)
    assert math.isclose(lens["magnification"], -2.0 / 3.0, rel_tol=1e-9)

    # 2. Step-index optical fiber NA, TIR critical angle, V-number single-mode cutoff
    fib = step_index_fiber_snell(
        n_core=1.4682, n_clad=1.4628, core_radius_a_m=4.1e-6, wavelength_m=1550e-9, n_ambient=1.0
    )
    assert math.isclose(fib["theta_c_deg"], 85.084416, rel_tol=1e-5)
    assert math.isclose(fib["numerical_aperture"], 0.125807, rel_tol=1e-5)
    assert math.isclose(fib["v_number"], 2.090917, rel_tol=1e-5)
    assert fib["is_single_mode"] is True

    # 3. Beer-Lambert decadic vs Napierian guard (10^(-A) == exp(-alpha*l) != exp(-A))
    bl = beer_lambert_attenuation(eps_m2_mol=1500.0, conc_mol_m3=0.02, path_l_m=0.01)
    assert math.isclose(bl["absorbance_decadic"], 0.30, rel_tol=1e-9)
    assert math.isclose(bl["transmittance"], 0.5011872336, rel_tol=1e-7)
    assert math.isclose(bl["transmittance"], bl["transmittance_napierian_check"], abs_tol=1e-12)
    assert math.isclose(bl["exp_minus_a_trap"], 0.7408182207, rel_tol=1e-7)

    # 4. Rayleigh angular resolution & Wien / Stefan-Boltzmann radiometry
    rad = rayleigh_wien_radiometry(wavelength_m=550e-9, aperture_d_m=2.40, temperature_k=5778.0)
    assert math.isclose(rad["theta_r_rad"], 2.7958333333e-7, rel_tol=1e-7)
    assert math.isclose(rad["theta_r_arcsec"], 0.057668, rel_tol=1e-4)
    assert math.isclose(rad["lambda_max_m"], 5.0151816459e-7, rel_tol=1e-7)
    assert math.isclose(rad["exitance_w_m2"], 6.320070e7, rel_tol=1e-5)

    # 5. Radioactive decay & exact Curie-to-Becquerel conversion (Co-60)
    dec = radioactive_decay_si(
        half_life_s=5.2714 * SEC_PER_JULIAN_YEAR,
        elapsed_t_s=10.0 * SEC_PER_JULIAN_YEAR,
        a0_ci=1.0,
    )
    assert math.isclose(dec["lambda_s_inv"], 4.1667315563e-9, rel_tol=1e-6)
    assert math.isclose(dec["a_t_bq"], 9.9343399310e9, rel_tol=1e-6)
    assert math.isclose(dec["a_t_ci"], 0.2684956738, rel_tol=1e-6)

    # 6. Bateman two-nuclide chain (Mo-99 -> Tc-99m) & near-degenerate L'Hopital guard
    bat = bateman_two_nuclide(
        t_half_1_s=65.94 * 3600.0, t_half_2_s=6.0067 * 3600.0, n1_0=1e12, t_s=82235.044735
    )
    assert math.isclose(bat["t_max_s"], 82235.044735, rel_tol=1e-5)
    assert math.isclose(bat["a1_t_bq"], bat["a2_t_bq"], rel_tol=1e-6)
    bat_lim = bateman_two_nuclide(
        t_half_1_s=LN2 / 1e-4, t_half_2_s=LN2 / (1e-4 * (1.0 + 1e-10)), n1_0=1e12, t_s=1e4
    )
    assert bat_lim["used_lhopital_limit"] == 1.0
    assert math.isclose(bat_lim["n2_t"], 1e12 * math.exp(-1.0), rel_tol=1e-9)

    # 7. Gamma shielding (Lead 1 MeV NIST Z=82) & inverse-square law
    sh = gamma_shielding_inverse_square(
        mu_over_rho_m2_kg=0.007102, rho_kg_m3=11340.0, thickness_x_m=0.05, buildup_b=1.0,
        d1_rate=4.0e-3, r1_m=1.0, r2_m=2.5,
    )
    assert math.isclose(sh["mu_m_inv"], 80.536680, rel_tol=1e-6)
    assert math.isclose(sh["hvl_m"], 0.008607, rel_tol=1e-4)
    assert math.isclose(sh["tvl_over_hvl"], math.log2(10.0), rel_tol=1e-9)
    assert math.isclose(sh["transmission_ratio"], 0.017831, rel_tol=1e-4)
    assert math.isclose(sh["d2_inverse_square"], 6.4e-4, rel_tol=1e-9)

    # 8. Six-factor formula & exact reactivity rho = (k-1)/k (pcm & $)
    rx = six_factor_reactivity(
        eta=1.65, f_util=0.71, p_res=0.87, eps_fast=1.02, p_fnl=0.97, p_tnl=0.99, beta_eff=0.0065
    )
    assert math.isclose(rx["k_inf"], 1.03958910, rel_tol=1e-7)
    assert math.isclose(rx["k_eff"], 0.99831741, rel_tol=1e-6)
    assert math.isclose(rx["rho_pcm"], -168.5423, rel_tol=1e-4)
    assert math.isclose(rx["rho_dollars"], -0.259296, rel_tol=1e-4)

    # 9. GenV Test 1: continuous readout Eq. (4) from probs, zero-mass, and logits
    s_pos = genv_continuous_readout({"Yes": 0.90, "yes": 0.07, "No": 0.02, "no": 0.01})
    s_neg = genv_continuous_readout({"Yes": 0.04, "yes": 0.02, "No": 0.80, "no": 0.14})
    s_zero = genv_continuous_readout({"Maybe": 1.0})
    s_logit = genv_continuous_readout({"Yes": 3.0, "No": 0.0, "Other": 1.0}, from_logits=True)
    assert math.isclose(s_pos, 0.97, rel_tol=1e-7)
    assert math.isclose(s_neg, 0.06, rel_tol=1e-7)
    assert s_zero == 0.0
    assert math.isclose(s_logit, 0.9525741257, rel_tol=1e-6)

    # 10. GenV Test 2: VPU indicator Eq. (2) & Proposition 1 AUROC bound
    v1 = genv_vpu_and_auroc([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], v_candidate=1, v_ref=1, is_equivalent=0)
    v2 = genv_vpu_and_auroc([0.97, 0.91, 0.88], [0.06, 0.14, 0.22], v_candidate=0, v_ref=1, is_equivalent=0)
    assert v1["vpu_flag"] == 1.0 and math.isclose(v1["auroc"], 0.500, abs_tol=1e-12)
    assert v2["vpu_flag"] == 0.0 and math.isclose(v2["auroc"], 1.000, abs_tol=1e-12)

    # 11. GenV Test 3: Best-of-N selection + gated escalation routing
    r_ok = genv_best_of_n_route([("c1", 0.35), ("c2", 0.94), ("c3", 0.68)], tau_esc=0.70)
    r_vpu = genv_best_of_n_route([("v1", 0.12), ("v2", 0.58), ("v3", 0.41)], tau_esc=0.70)
    assert r_ok == {"selected": "c2", "best_score": 0.94, "escalate": False}
    assert r_vpu == {"selected": "v2", "best_score": 0.58, "escalate": True}

    # 12. Domain guard check: TIR critical angle requires n_core > n_clad
    raised = False
    try:
        step_index_fiber_snell(n_core=1.33, n_clad=1.50, core_radius_a_m=4e-6, wavelength_m=1550e-9)
    except ValueError:
        raised = True
    assert raised, "n_core <= n_clad must raise ValueError."

    print("WAVE 189 (v10.176) SELFTESTS PASSED: 12/12")


if __name__ == "__main__":
    _run_selftests()
