"""
APEX-HERMES v10.178 (Wave 191) — Deterministic Verification Guards:
  1. Applied Electromagnetics, RF Transmission Lines, Friis Link & Skin Depth (SI)
     - NIST CODATA 2022 (c0 = 299792458 m/s exact, mu0 = 1.25663706127e-6 N/A^2)
     - Pozar (Microwave Engineering 4th Ed.), Balanis (Antenna Theory 4th Ed.),
       MIT OCW 6.013, Engineering LibreTexts (Ellingson 10.14, Steer 4.2 & 7.4)
  2. Advanced Mechanics of Materials: Lamé Thick-Walled Cylinders, Euler vs. Johnson
     Column Buckling, and 2D Plane-Stress von Mises vs. Full-3D Tresca Yield Criteria (SI)
     - Shigley's Mechanical Engineering Design (Budynas & Nisbett), Air Force Stress Manual,
       Roark's Formulas, MechaniCalc, Engineering LibreTexts (Wierzbicki 11.8, Roylance 6.1)
  3. PRISM: Process Reward Model-Guided Inference (arXiv:2603.02479, Sharma et al., 2026)
     - Boltzmann/SMC particle weighting Eq. (1), ESS resampling gate Eq. (2),
       Metropolis-style local refinement acceptance Eq. (3), conflict arbitration clamp,
       clone capping, and PRM-Score Vote aggregation Eq. (4).

Pure Python 3 standard library only (zero external dependencies).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ============================================================================
# SI Physical Constants (NIST CODATA 2022)
# ============================================================================
C0_M_S: float = 299_792_458.0  # Exact speed of light in vacuum [m/s]
MU0_CODATA_2022: float = 1.25663706127e-6  # Vacuum magnetic permeability [N/A^2 == H/m]
MU0_CLASSICAL: float = 4.0 * math.pi * 1e-7  # Pre-2019 exact definition [H/m]


# ============================================================================
# PART 1: RF ELECTROMAGNETICS, TRANSMISSION LINES, FRIIS & SKIN DEPTH (SI)
# ============================================================================
@dataclass(frozen=True)
class TransmissionLineReflectionResult:
    gamma: complex
    gamma_mag: float
    gamma_phase_deg: float
    vswr: float
    return_loss_db: float
    mismatch_loss_db: float
    reflected_power_frac: float
    transmitted_power_frac: float
    passive_valid: bool


def rf_transmission_line_reflection(
    z_load: complex,
    z0: float = 50.0,
    tol: float = 1e-12,
) -> TransmissionLineReflectionResult:
    """Compute complex reflection coefficient Gamma, VSWR, Return Loss, and Mismatch Loss."""
    if z0 <= 0.0 or not math.isfinite(z0):
        raise ValueError(f"Characteristic impedance z0 must be finite and > 0, got {z0}")
    z_l = complex(z_load)
    if not (math.isfinite(z_l.real) and math.isfinite(z_l.imag)):
        raise ValueError(f"Load impedance z_load must be finite, got {z_l}")
    if z_l.real < -tol:
        raise ValueError(
            f"Passive load required: Re(z_load) >= 0, got Re(z_load)={z_l.real}"
        )
    denom = z_l + z0
    if abs(denom) == 0.0:
        raise ValueError("Singular impedance Z_L + Z_0 == 0")

    gamma = (z_l - z0) / denom
    mag = abs(gamma)
    if mag > 1.0 and mag <= 1.0 + tol:
        mag = 1.0
    passive_valid = mag <= 1.0 + tol
    phase_deg = math.degrees(cmath.phase(gamma))

    if mag >= 1.0:
        vswr = math.inf
        mismatch_loss_db = math.inf
    else:
        vswr = (1.0 + mag) / (1.0 - mag)
        mismatch_loss_db = -10.0 * math.log10(1.0 - mag * mag)

    if mag <= 0.0:
        return_loss_db = math.inf
    else:
        return_loss_db = -20.0 * math.log10(mag)

    reflected_frac = mag * mag
    transmitted_frac = max(0.0, 1.0 - reflected_frac)

    return TransmissionLineReflectionResult(
        gamma=gamma,
        gamma_mag=mag,
        gamma_phase_deg=phase_deg,
        vswr=vswr,
        return_loss_db=return_loss_db,
        mismatch_loss_db=mismatch_loss_db,
        reflected_power_frac=reflected_frac,
        transmitted_power_frac=transmitted_frac,
        passive_valid=passive_valid,
    )


@dataclass(frozen=True)
class QuarterWaveTransformerResult:
    z_quarter_ohm: float
    lambda0_m: float
    lambda_g_m: float
    length_m: float
    z_in_check_ohm: float


def rf_quarter_wave_transformer(
    z0: float,
    z_load_real: float,
    freq_hz: float,
    eps_r_eff: float = 1.0,
) -> QuarterWaveTransformerResult:
    """Design a lossless quarter-wave impedance transformer for real Z0, ZL > 0."""
    if z0 <= 0.0 or z_load_real <= 0.0:
        raise ValueError("z0 and z_load_real must be strictly positive real impedances")
    if freq_hz <= 0.0 or eps_r_eff <= 0.0:
        raise ValueError("freq_hz and eps_r_eff must be strictly positive")

    z_q = math.sqrt(z0 * z_load_real)
    lambda0 = C0_M_S / freq_hz
    lambda_g = lambda0 / math.sqrt(eps_r_eff)
    length_m = lambda_g / 4.0
    z_in_check = (z_q * z_q) / z_load_real

    return QuarterWaveTransformerResult(
        z_quarter_ohm=z_q,
        lambda0_m=lambda0,
        lambda_g_m=lambda_g,
        length_m=length_m,
        z_in_check_ohm=z_in_check,
    )


def dbm_to_watts(p_dbm: float) -> float:
    return 10.0 ** ((p_dbm - 30.0) / 10.0)


def watts_to_dbm(p_w: float) -> float:
    if p_w <= 0.0:
        raise ValueError(f"Power in watts must be > 0, got {p_w}")
    return 10.0 * math.log10(p_w / 1e-3)


def dbi_to_linear(g_dbi: float) -> float:
    return 10.0 ** (g_dbi / 10.0)


@dataclass(frozen=True)
class FriisLinkResult:
    wavelength_m: float
    fspl_linear: float
    fspl_db: float
    gt_linear: float
    gr_linear: float
    pr_watts: float
    pr_dbm: float
    budget_residual_db: float


def rf_friis_free_space(
    freq_hz: float,
    distance_m: float,
    pt_watts: float,
    gt_dbi: float,
    gr_dbi: float,
) -> FriisLinkResult:
    """Evaluate Friis free-space transmission equation with exact linear/dB cross-check."""
    if freq_hz <= 0.0 or distance_m <= 0.0 or pt_watts <= 0.0:
        raise ValueError("freq_hz, distance_m, and pt_watts must be strictly positive")

    wavelength = C0_M_S / freq_hz
    ratio = (4.0 * math.pi * distance_m) / wavelength
    fspl_lin = ratio * ratio
    fspl_db = 20.0 * math.log10(ratio)

    gt_lin = dbi_to_linear(gt_dbi)
    gr_lin = dbi_to_linear(gr_dbi)
    pr_w = pt_watts * gt_lin * gr_lin / fspl_lin
    pr_dbm = watts_to_dbm(pr_w)

    pt_dbm = watts_to_dbm(pt_watts)
    pr_dbm_budget = pt_dbm + gt_dbi + gr_dbi - fspl_db
    residual = abs(pr_dbm - pr_dbm_budget)

    return FriisLinkResult(
        wavelength_m=wavelength,
        fspl_linear=fspl_lin,
        fspl_db=fspl_db,
        gt_linear=gt_lin,
        gr_linear=gr_lin,
        pr_watts=pr_w,
        pr_dbm=pr_dbm,
        budget_residual_db=residual,
    )


@dataclass(frozen=True)
class SkinDepthResult:
    delta_m: float
    delta_um: float
    omega_rad_s: float
    naive_f_trap_delta_m: float
    trap_inflation_factor: float


def rf_skin_depth(
    freq_hz: float,
    conductivity_s_m: float,
    mu_r: float = 1.0,
    mu0: float = MU0_CODATA_2022,
) -> SkinDepthResult:
    """Compute good-conductor skin depth delta = sqrt(2 / (omega * mu * sigma))."""
    if freq_hz <= 0.0 or conductivity_s_m <= 0.0 or mu_r <= 0.0 or mu0 <= 0.0:
        raise ValueError("freq_hz, conductivity_s_m, mu_r, and mu0 must be > 0")

    omega = 2.0 * math.pi * freq_hz
    mu = mu0 * mu_r
    delta = math.sqrt(2.0 / (omega * mu * conductivity_s_m))
    # Classic LLM trap: plugging f instead of omega = 2*pi*f inflates delta by sqrt(2*pi)
    naive_trap = math.sqrt(2.0 / (freq_hz * mu * conductivity_s_m))

    return SkinDepthResult(
        delta_m=delta,
        delta_um=delta * 1e6,
        omega_rad_s=omega,
        naive_f_trap_delta_m=naive_trap,
        trap_inflation_factor=naive_trap / delta,
    )


# ============================================================================
# PART 2: MECHANICS OF MATERIALS — LAMÉ, BUCKLING, VON MISES & 3D TRESCA (SI)
# ============================================================================
@dataclass(frozen=True)
class LameCylinderResult:
    sigma_r_pa: float
    sigma_theta_pa: float
    sigma_z_closed_pa: float
    sigma_theta_thin_pa: float
    wall_ratio_t_over_ri: float
    thin_wall_valid: bool
    thin_wall_rel_error_at_ri: Optional[float]


def mech_lame_thick_cylinder(
    r_i: float,
    r_o: float,
    r: float,
    p_i: float,
    p_o: float = 0.0,
) -> LameCylinderResult:
    """Lamé equations for thick-walled cylinder with thin-wall assumption guard."""
    if not (0.0 < r_i < r_o):
        raise ValueError(f"Must satisfy 0 < r_i < r_o, got r_i={r_i}, r_o={r_o}")
    if not (r_i <= r <= r_o):
        raise ValueError(f"Radial coordinate r={r} outside [r_i={r_i}, r_o={r_o}]")
    if p_i < 0.0 or p_o < 0.0:
        raise ValueError("Pressures p_i and p_o must be >= 0")

    ri2 = r_i * r_i
    ro2 = r_o * r_o
    denom = ro2 - ri2
    a_const = (p_i * ri2 - p_o * ro2) / denom
    b_const = ((p_i - p_o) * ri2 * ro2) / denom

    sigma_r = a_const - b_const / (r * r)
    sigma_theta = a_const + b_const / (r * r)
    sigma_z_closed = a_const

    t = r_o - r_i
    wall_ratio = t / r_i
    thin_wall_valid = wall_ratio <= 0.1
    sigma_theta_thin = (p_i * r_i) / t

    sigma_theta_ri = a_const + b_const / ri2
    if abs(sigma_theta_ri) > 0.0:
        rel_err_ri: Optional[float] = (sigma_theta_thin - sigma_theta_ri) / sigma_theta_ri
    else:
        rel_err_ri = None

    return LameCylinderResult(
        sigma_r_pa=sigma_r,
        sigma_theta_pa=sigma_theta,
        sigma_z_closed_pa=sigma_z_closed,
        sigma_theta_thin_pa=sigma_theta_thin,
        wall_ratio_t_over_ri=wall_ratio,
        thin_wall_valid=thin_wall_valid,
        thin_wall_rel_error_at_ri=rel_err_ri,
    )


@dataclass(frozen=True)
class ColumnBucklingResult:
    r_gyration_m: float
    effective_length_m: float
    slenderness_sr: float
    transition_cc: float
    regime: str  # "EULER" or "JOHNSON"
    sigma_cr_pa: float
    p_cr_n: float
    naive_euler_sigma_pa: float
    naive_euler_exceeds_yield: bool


def mech_column_buckling(
    length_m: float,
    k_factor: float,
    area_m2: float,
    moment_of_inertia_m4: float,
    youngs_modulus_pa: float,
    yield_strength_pa: float,
) -> ColumnBucklingResult:
    """Euler vs. J. B. Johnson parabolic column buckling guard with C_c transition."""
    if (
        length_m <= 0.0
        or k_factor <= 0.0
        or area_m2 <= 0.0
        or moment_of_inertia_m4 <= 0.0
        or youngs_modulus_pa <= 0.0
        or yield_strength_pa <= 0.0
    ):
        raise ValueError("All geometric and material parameters must be > 0")

    r_g = math.sqrt(moment_of_inertia_m4 / area_m2)
    l_eff = k_factor * length_m
    sr = l_eff / r_g
    cc = math.sqrt((2.0 * math.pi * math.pi * youngs_modulus_pa) / yield_strength_pa)

    naive_euler = (math.pi * math.pi * youngs_modulus_pa) / (sr * sr)
    if sr >= cc:
        regime = "EULER"
        sigma_cr = naive_euler
    else:
        regime = "JOHNSON"
        sigma_cr = yield_strength_pa - (
            ((yield_strength_pa / (2.0 * math.pi)) ** 2) * (sr * sr) / youngs_modulus_pa
        )

    return ColumnBucklingResult(
        r_gyration_m=r_g,
        effective_length_m=l_eff,
        slenderness_sr=sr,
        transition_cc=cc,
        regime=regime,
        sigma_cr_pa=sigma_cr,
        p_cr_n=sigma_cr * area_m2,
        naive_euler_sigma_pa=naive_euler,
        naive_euler_exceeds_yield=naive_euler > yield_strength_pa,
    )


@dataclass(frozen=True)
class PlaneStressYieldResult:
    sigma_1_pa: float
    sigma_2_pa: float
    sigma_3_pa: float
    von_mises_pa: float
    tresca_3d_pa: float
    tau_max_3d_pa: float
    tau_max_inplane_trap_pa: float
    inplane_tresca_trap_triggered: bool
    inplane_underprediction_frac: float


def mech_plane_stress_yield(
    sigma_x: float,
    sigma_y: float,
    tau_xy: float,
) -> PlaneStressYieldResult:
    """2D plane-stress (sigma_z = 0) principal stresses, von Mises, and full-3D Tresca."""
    avg = 0.5 * (sigma_x + sigma_y)
    radius = math.hypot(0.5 * (sigma_x - sigma_y), tau_xy)
    s1 = avg + radius
    s2 = avg - radius
    s3 = 0.0

    vm = math.sqrt(
        sigma_x * sigma_x - sigma_x * sigma_y + sigma_y * sigma_y + 3.0 * tau_xy * tau_xy
    )
    tresca_3d = max(abs(s1 - s2), abs(s1 - s3), abs(s2 - s3))
    tau_max_3d = 0.5 * tresca_3d
    tau_max_inplane = 0.5 * abs(s1 - s2)

    trap_triggered = tau_max_3d > tau_max_inplane + 1e-12
    underpred = (
        (tau_max_3d - tau_max_inplane) / tau_max_3d if tau_max_3d > 0.0 else 0.0
    )

    return PlaneStressYieldResult(
        sigma_1_pa=s1,
        sigma_2_pa=s2,
        sigma_3_pa=s3,
        von_mises_pa=vm,
        tresca_3d_pa=tresca_3d,
        tau_max_3d_pa=tau_max_3d,
        tau_max_inplane_trap_pa=tau_max_inplane,
        inplane_tresca_trap_triggered=trap_triggered,
        inplane_underprediction_frac=underpred,
    )


# ============================================================================
# PART 3: PRISM — PROCESS REWARD MODEL-GUIDED INFERENCE (arXiv:2603.02479)
# ============================================================================
@dataclass(frozen=True)
class PrismSmcState:
    unnorm_weights: Tuple[float, ...]
    norm_weights: Tuple[float, ...]
    ess: float
    ess_threshold: float
    should_resample: bool
    max_clones: int


def prism_smc_weights_and_ess(
    scores: Sequence[float],
    t_smc: float = 0.8,
    alpha: float = 0.5,
    kappa: float = 0.3,
) -> PrismSmcState:
    """PRISM Eqs. (1)-(2) + clone cap kappa: Boltzmann/SMC weights & ESS resampling gate."""
    n = len(scores)
    if n == 0:
        raise ValueError("scores must be non-empty")
    if t_smc <= 0.0:
        raise ValueError(f"t_smc must be > 0, got {t_smc}")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if not (0.0 < kappa <= 1.0):
        raise ValueError(f"kappa must be in (0, 1], got {kappa}")
    for s in scores:
        if not (0.0 <= s <= 1.0):
            raise ValueError(f"PRM score must be in [0, 1], got {s}")

    inv_t = 1.0 / t_smc
    unnorm = tuple(s ** inv_t for s in scores)
    total = sum(unnorm)
    if total <= 0.0:
        norm = tuple(1.0 / n for _ in range(n))
    else:
        norm = tuple(w / total for w in unnorm)

    ess = 1.0 / sum(w * w for w in norm)
    threshold = alpha * n
    max_clones = max(1, math.floor(kappa * n))

    return PrismSmcState(
        unnorm_weights=unnorm,
        norm_weights=norm,
        ess=ess,
        ess_threshold=threshold,
        should_resample=ess < threshold,
        max_clones=max_clones,
    )


def prism_acceptance_prob(
    score_old: float,
    score_new: float,
    t_smc: float = 0.8,
) -> float:
    """PRISM Eq. (3): Metropolis-style local refinement acceptance probability."""
    if t_smc <= 0.0:
        raise ValueError(f"t_smc must be > 0, got {t_smc}")
    if not (0.0 <= score_old <= 1.0 and 0.0 <= score_new <= 1.0):
        raise ValueError("Scores must be in [0, 1]")
    if score_old == 0.0:
        return 1.0 if score_new > 0.0 else 0.0
    ratio = (score_new / score_old) ** (1.0 / t_smc)
    return min(1.0, ratio)


def prism_conflict_clamp(
    scores: Sequence[float],
    conflicting_indices: Iterable[int],
    clamp_ceiling: float = 0.3,
) -> List[float]:
    """PRISM conflict arbitration safeguard: clamp conflicting candidates to ceiling c."""
    if not (0.0 <= clamp_ceiling <= 1.0):
        raise ValueError(f"clamp_ceiling must be in [0, 1], got {clamp_ceiling}")
    conflict_set: Set[int] = set(conflicting_indices)
    out = list(scores)
    for idx in conflict_set:
        if 0 <= idx < len(out):
            out[idx] = min(out[idx], clamp_ceiling)
    return out


def prism_score_vote(
    answers: Sequence[str],
    scores: Sequence[float],
) -> Tuple[str, Dict[str, float]]:
    """PRISM Eq. (4): PRM-Score Vote S(a) = sum_{i: Ans(tau_i)=a} s(tau_i)."""
    if len(answers) != len(scores) or len(answers) == 0:
        raise ValueError("answers and scores must have the same non-zero length")
    totals: Dict[str, float] = {}
    for ans, sc in zip(answers, scores):
        totals[ans] = totals.get(ans, 0.0) + sc
    # Deterministic tie-break by score desc, then answer lexicographically
    winner = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return winner, totals


# ============================================================================
# DETERMINISTIC SELF-TESTS (12/12)
# ============================================================================
def _run_selftests() -> None:
    # 1. RF complex reactive load reflection & mismatch
    r1 = rf_transmission_line_reflection(75.0 + 50.0j, 50.0)
    assert math.isclose(r1.gamma.real, 0.3103448276, abs_tol=1e-9)
    assert math.isclose(r1.gamma.imag, 0.2758620690, abs_tol=1e-9)
    assert math.isclose(r1.gamma_mag, 0.4152273993, abs_tol=1e-9)
    assert math.isclose(r1.gamma_phase_deg, 41.633539, abs_tol=1e-5)
    assert math.isclose(r1.vswr, 2.42013288, abs_tol=1e-7)
    assert math.isclose(r1.return_loss_db, 7.63427994, abs_tol=1e-7)
    assert math.isclose(r1.mismatch_loss_db, 0.82186756, abs_tol=1e-7)
    assert math.isclose(r1.reflected_power_frac + r1.transmitted_power_frac, 1.0, abs_tol=1e-12)
    r1_match = rf_transmission_line_reflection(50.0 + 0.0j, 50.0)
    assert r1_match.vswr == 1.0 and math.isinf(r1_match.return_loss_db)
    r1_short = rf_transmission_line_reflection(0.0 + 0.0j, 50.0)
    assert math.isinf(r1_short.vswr) and math.isinf(r1_short.mismatch_loss_db)

    # 2. Quarter-wave impedance transformer
    r2 = rf_quarter_wave_transformer(50.0, 100.0, 2.4e9, eps_r_eff=3.0)
    assert math.isclose(r2.z_quarter_ohm, 70.71067812, abs_tol=1e-7)
    assert math.isclose(r2.lambda0_m, 0.1249135242, abs_tol=1e-9)
    assert math.isclose(r2.lambda_g_m, 0.0721188568, abs_tol=1e-9)
    assert math.isclose(r2.length_m, 0.0180297142, abs_tol=1e-9)
    assert math.isclose(r2.z_in_check_ohm, 50.0, abs_tol=1e-12)

    # 3. Friis free-space link & FSPL
    r3 = rf_friis_free_space(2.4e9, 100.0, 1.0, 6.0, 3.0)
    assert math.isclose(r3.fspl_db, 80.05200806, abs_tol=1e-7)
    assert math.isclose(r3.pr_watts, 7.8487264756e-8, rel_tol=1e-9)
    assert math.isclose(r3.pr_dbm, -41.05200806, abs_tol=1e-7)
    assert r3.budget_residual_db < 1e-12
    assert math.isclose(dbm_to_watts(30.0), 1.0, abs_tol=1e-12)

    # 4. Annealed copper skin depth (CODATA 2022 vs classical mu0 + f-vs-omega trap)
    r4_100m = rf_skin_depth(100e6, 5.8e7, mu_r=1.0, mu0=MU0_CLASSICAL)
    r4_1g_codata = rf_skin_depth(1e9, 5.8e7, mu_r=1.0, mu0=MU0_CODATA_2022)
    r4_24g = rf_skin_depth(2.4e9, 5.8e7, mu_r=1.0, mu0=MU0_CLASSICAL)
    assert math.isclose(r4_100m.delta_um, 6.60854931, abs_tol=1e-6)
    assert math.isclose(r4_1g_codata.delta_um, 2.08980679, abs_tol=1e-6)
    assert math.isclose(r4_24g.delta_um, 1.34896448, abs_tol=1e-6)
    assert math.isclose(r4_1g_codata.trap_inflation_factor, math.sqrt(2.0 * math.pi), abs_tol=1e-12)

    # 5. Lamé thick-walled cylinder (internal pressure, thin-wall invalid guard)
    r5_in = mech_lame_thick_cylinder(0.05, 0.10, 0.05, 50e6, 0.0)
    r5_out = mech_lame_thick_cylinder(0.05, 0.10, 0.10, 50e6, 0.0)
    assert math.isclose(r5_in.sigma_r_pa, -50e6, abs_tol=1e-6)
    assert math.isclose(r5_in.sigma_theta_pa, 83.333333333e6, rel_tol=1e-8)
    assert math.isclose(r5_out.sigma_r_pa, 0.0, abs_tol=1e-6)
    assert math.isclose(r5_out.sigma_theta_pa, 33.333333333e6, rel_tol=1e-8)
    assert not r5_in.thin_wall_valid and math.isclose(r5_in.wall_ratio_t_over_ri, 1.0, abs_tol=1e-12)
    assert r5_in.thin_wall_rel_error_at_ri is not None
    assert math.isclose(r5_in.thin_wall_rel_error_at_ri, -0.40, abs_tol=1e-12)

    # 6. Johnson inelastic column buckling (intermediate steel rod)
    d_rod = 0.05
    a_rod = math.pi * d_rod * d_rod / 4.0
    i_rod = math.pi * (d_rod ** 4) / 64.0
    r6 = mech_column_buckling(1.0, 0.7, a_rod, i_rod, 200e9, 250e6)
    assert r6.regime == "JOHNSON"
    assert math.isclose(r6.slenderness_sr, 56.0, abs_tol=1e-9)
    assert math.isclose(r6.transition_cc, 125.66370614, abs_tol=1e-6)
    assert math.isclose(r6.sigma_cr_pa, 225.176310e6, rel_tol=1e-6)
    assert math.isclose(r6.p_cr_n, 442.132651e3, rel_tol=1e-6)
    assert r6.naive_euler_exceeds_yield and r6.naive_euler_sigma_pa > 600e6

    # 7. Euler elastic column buckling + exact continuity at S_r == C_c
    r7 = mech_column_buckling(2.5, 1.0, a_rod, i_rod, 200e9, 250e6)
    assert r7.regime == "EULER"
    assert math.isclose(r7.slenderness_sr, 200.0, abs_tol=1e-9)
    assert math.isclose(r7.sigma_cr_pa, 49.348022e6, rel_tol=1e-6)
    assert math.isclose(r7.p_cr_n, 96.894615e3, rel_tol=1e-6)
    # Exact tangency at S_r == C_c: both give S_y / 2 = 125 MPa
    l_trans = r7.transition_cc * r7.r_gyration_m
    r7_lo = mech_column_buckling(l_trans * (1.0 - 1e-12), 1.0, a_rod, i_rod, 200e9, 250e6)
    r7_hi = mech_column_buckling(l_trans * (1.0 + 1e-12), 1.0, a_rod, i_rod, 200e9, 250e6)
    assert r7_lo.regime == "JOHNSON" and r7_hi.regime == "EULER"
    assert math.isclose(r7_lo.sigma_cr_pa, 125e6, rel_tol=1e-9)
    assert math.isclose(r7_hi.sigma_cr_pa, 125e6, rel_tol=1e-9)

    # 8. 2D plane-stress principal stresses, von Mises & 3D Tresca same-sign trap
    r8 = mech_plane_stress_yield(120e6, 100e6, 40e6)
    assert math.isclose(r8.sigma_1_pa, 151.231056e6, rel_tol=1e-6)
    assert math.isclose(r8.sigma_2_pa, 68.768944e6, rel_tol=1e-6)
    assert math.isclose(r8.von_mises_pa, 131.148770e6, rel_tol=1e-6)
    assert math.isclose(r8.tresca_3d_pa, 151.231056e6, rel_tol=1e-6)
    assert math.isclose(r8.tau_max_3d_pa, 75.615528e6, rel_tol=1e-6)
    assert r8.inplane_tresca_trap_triggered
    assert math.isclose(r8.inplane_underprediction_frac, 0.454736, abs_tol=1e-5)
    # Pure shear yield ratio check: von Mises = sqrt(3)*tau, Tresca = 2*tau
    r8_shear = mech_plane_stress_yield(0.0, 0.0, 100e6)
    assert math.isclose(r8_shear.von_mises_pa, math.sqrt(3.0) * 100e6, rel_tol=1e-12)
    assert math.isclose(r8_shear.tresca_3d_pa, 200e6, rel_tol=1e-12)

    # 9. PRISM Eqs. (1)-(2)-(4): minority-correct preservation & PRM-Score Vote
    p9 = prism_smc_weights_and_ess([0.9, 0.9, 0.35, 0.35, 0.35], t_smc=0.8, alpha=0.5)
    assert math.isclose(p9.ess, 3.738181, abs_tol=1e-5)
    assert not p9.should_resample
    win9, totals9 = prism_score_vote(["A", "A", "B", "B", "B"], [0.9, 0.9, 0.35, 0.35, 0.35])
    assert win9 == "A"
    assert math.isclose(totals9["A"], 1.8, abs_tol=1e-12)
    assert math.isclose(totals9["B"], 1.05, abs_tol=1e-12)

    # 10. PRISM Eq. (2) ESS collapse trigger & clone cap kappa=0.3
    p10 = prism_smc_weights_and_ess([0.95] + [0.05] * 9, t_smc=0.8, alpha=0.5, kappa=0.3)
    assert math.isclose(p10.norm_weights[0], 0.815074, abs_tol=1e-5)
    assert math.isclose(p10.ess, 1.496680, abs_tol=1e-5)
    assert p10.should_resample
    assert p10.max_clones == 3

    # 11. PRISM Eq. (3) proposal acceptance & conflict arbitration clamp
    assert math.isclose(prism_acceptance_prob(0.60, 0.85, t_smc=0.8), 1.0, abs_tol=1e-12)
    assert math.isclose(prism_acceptance_prob(0.80, 0.40, t_smc=0.8), 0.4204482076, abs_tol=1e-7)
    clamped = prism_conflict_clamp([0.90, 0.88, 0.40], {0, 1}, clamp_ceiling=0.3)
    assert clamped == [0.3, 0.3, 0.4]

    # 12. Domain validation guards
    for bad_call in (
        lambda: rf_transmission_line_reflection(-10.0 + 0.0j, 50.0),
        lambda: rf_transmission_line_reflection(50.0, -50.0),
        lambda: mech_lame_thick_cylinder(0.10, 0.05, 0.07, 10e6),
        lambda: mech_lame_thick_cylinder(0.05, 0.10, 0.12, 10e6),
        lambda: mech_column_buckling(0.0, 1.0, a_rod, i_rod, 200e9, 250e6),
        lambda: prism_smc_weights_and_ess([], t_smc=0.8),
        lambda: prism_smc_weights_and_ess([0.5], t_smc=0.0),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError was not raised")
        except ValueError:
            pass

    print("WAVE 191 (v10.178) RF + MECHANICS + PRISM SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    _run_selftests()
