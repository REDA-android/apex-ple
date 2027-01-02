"""APEX-HERMES v10.164 (Wave 177) — Deterministic Engineering & Weak-Supervision Verifier Guards.

Pure Python 3 stdlib module implementing three verified non-Kaggle guards:
1. Industrial Cyclone Separators & Dilute-Phase Pneumatic Conveying Guard:
   - Lapple (1951) effective turns N_e, cut diameter d_50, grade efficiency & overall mass efficiency
   - Shepherd & Lapple (1939) inlet velocity heads N_H & static pressure drop Delta P
   - Rizk (1973) horizontal pneumatic conveying saltation velocity (both explicit mu_s and m_dot_p forms)
2. Crane Runway Girders, EN 1993-1-5 Patch Loading & EN 1993-1-9 Fatigue Guard:
   - EN 1993-1-5 Section 6 Type (a) web patch loading resistance (k_F, F_cr, m_1, m_2, l_y, lambda_F, chi_F, F_Rd)
   - EN 1993-1-9:2005 & 2025 bilinear S-N fatigue curve (m=3 / m=5 / cutoff) and Palmgren-Miner cumulative damage
3. Weaver Weak-Supervision Multi-Verifier Aggregation Guard (arXiv:2506.18203v3, NeurIPS 2025):
   - Min-max normalization with zero-range guard
   - Marginal-based low-quality verifier pruning (Appendix B.3)
   - Pure-Python analytic gradient descent moment-matching for latent TPR/TNR recovery (w1, w0)
   - Numerically stable closed-form Bayes log-odds posterior aggregation
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. CYCLONE SEPARATORS & PNEUMATIC CONVEYING GUARD
# =============================================================================

@dataclass(frozen=True)
class CycloneResult:
    v_inlet_m_s: float
    n_effective_turns: float
    d50_m: float
    d50_um: float
    n_velocity_heads: float
    delta_p_pa: float
    p_gas_w: float
    eta_total: Optional[float]
    eta_at_mean_dp: Optional[float]
    grade_efficiencies: Tuple[float, ...]


@dataclass(frozen=True)
class RizkSaltationResult:
    delta: float
    chi: float
    v_salt_m_s: float
    froude_salt: float
    mu_s_effective: float
    v_salt_meter_unit_trap_m_s: float


def evaluate_lapple_cyclone(
    q_m3_s: float,
    rho_g_kg_m3: float,
    mu_g_pa_s: float,
    rho_p_kg_m3: float,
    h_m: float,
    w_m: float,
    d_e_m: float,
    l_b_m: float,
    l_c_m: float,
    k_vane: float = 16.0,
    psd_bins_um: Optional[Sequence[Tuple[float, float]]] = None,
) -> CycloneResult:
    """Lapple (1951) cut diameter & efficiency + Shepherd & Lapple (1939) pressure drop."""
    if min(q_m3_s, rho_g_kg_m3, mu_g_pa_s, rho_p_kg_m3, h_m, w_m, d_e_m, l_b_m, l_c_m, k_vane) <= 0.0:
        raise ValueError("All cyclone physical and geometric parameters must be > 0")
    if rho_p_kg_m3 <= rho_g_kg_m3:
        raise ValueError("Particle density must exceed gas density")

    v_i = q_m3_s / (h_m * w_m)
    n_e = (l_b_m + 0.5 * l_c_m) / h_m
    d50_m = math.sqrt((9.0 * mu_g_pa_s * w_m) / (2.0 * math.pi * n_e * v_i * (rho_p_kg_m3 - rho_g_kg_m3)))
    d50_um = d50_m * 1e6

    n_h = k_vane * (h_m * w_m) / (d_e_m * d_e_m)
    delta_p = 0.5 * rho_g_kg_m3 * (v_i ** 2) * n_h
    p_gas = delta_p * q_m3_s

    grade_etas: List[float] = []
    eta_tot: Optional[float] = None
    eta_mean: Optional[float] = None
    if psd_bins_um is not None:
        w_sum = sum(wt for _, wt in psd_bins_um)
        if abs(w_sum - 1.0) > 1e-4:
            raise ValueError(f"PSD mass fractions must sum to 1.0; got {w_sum}")
        eta_acc = 0.0
        dp_mean = 0.0
        for dp_um, wt in psd_bins_um:
            if dp_um <= 0.0 or wt < 0.0:
                raise ValueError("PSD bin diameter must be > 0 and weight >= 0")
            eta_j = 1.0 / (1.0 + (d50_um / dp_um) ** 2)
            grade_etas.append(eta_j)
            eta_acc += wt * eta_j
            dp_mean += wt * dp_um
        eta_tot = eta_acc
        eta_mean = 1.0 / (1.0 + (d50_um / dp_mean) ** 2)

    return CycloneResult(
        v_inlet_m_s=v_i,
        n_effective_turns=n_e,
        d50_m=d50_m,
        d50_um=d50_um,
        n_velocity_heads=n_h,
        delta_p_pa=delta_p,
        p_gas_w=p_gas,
        eta_total=eta_tot,
        eta_at_mean_dp=eta_mean,
        grade_efficiencies=tuple(grade_etas),
    )


def evaluate_rizk_saltation(
    d_p_mm: float,
    pipe_d_m: float,
    mu_s: Optional[float] = None,
    m_dot_p_kg_s: Optional[float] = None,
    rho_g_kg_m3: Optional[float] = None,
    g_m_s2: float = 9.81,
) -> RizkSaltationResult:
    """Rizk (1973) horizontal pneumatic conveying saltation velocity [m/s] (d_p in mm!)."""
    if d_p_mm <= 0.0 or pipe_d_m <= 0.0 or g_m_s2 <= 0.0:
        raise ValueError("d_p_mm, pipe_d_m, and g_m_s2 must be > 0")

    delta = 1.44 * d_p_mm + 1.96
    chi = 1.1 * d_p_mm + 2.5
    sqrt_gd = math.sqrt(g_m_s2 * pipe_d_m)

    # Compute the classic silent trap value if d_p were plugged in meters instead of mm
    d_p_m = d_p_mm * 1e-3
    delta_trap = 1.44 * d_p_m + 1.96
    chi_trap = 1.1 * d_p_m + 2.5

    if mu_s is not None:
        if mu_s <= 0.0:
            raise ValueError("mu_s must be > 0")
        v_salt = sqrt_gd * ((mu_s * (10.0 ** delta)) ** (1.0 / chi))
        v_trap = sqrt_gd * ((mu_s * (10.0 ** delta_trap)) ** (1.0 / chi_trap))
        mu_eff = mu_s
    elif m_dot_p_kg_s is not None and rho_g_kg_m3 is not None:
        if m_dot_p_kg_s <= 0.0 or rho_g_kg_m3 <= 0.0:
            raise ValueError("m_dot_p_kg_s and rho_g_kg_m3 must be > 0")
        area = 0.25 * math.pi * pipe_d_m * pipe_d_m
        flux = m_dot_p_kg_s / (rho_g_kg_m3 * area)
        v_salt = (flux * (10.0 ** delta) * ((g_m_s2 * pipe_d_m) ** (0.5 * chi))) ** (1.0 / (chi + 1.0))
        v_trap = (flux * (10.0 ** delta_trap) * ((g_m_s2 * pipe_d_m) ** (0.5 * chi_trap))) ** (1.0 / (chi_trap + 1.0))
        mu_eff = m_dot_p_kg_s / (rho_g_kg_m3 * area * v_salt)
    else:
        raise ValueError("Provide either mu_s or both (m_dot_p_kg_s, rho_g_kg_m3)")

    return RizkSaltationResult(
        delta=delta,
        chi=chi,
        v_salt_m_s=v_salt,
        froude_salt=v_salt / sqrt_gd,
        mu_s_effective=mu_eff,
        v_salt_meter_unit_trap_m_s=v_trap,
    )


def audit_cyclone_pneumatic_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    rel_tol: float = 0.02,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit a cyclone or pneumatic conveying claim and flag silent LLM traps."""
    flags: List[str] = []
    rel_err = (claimed_value - reference_value) / max(abs(reference_value), 1e-12)

    if extra_context:
        if "rizk_meter_trap" in extra_context and abs(claimed_value - extra_context["rizk_meter_trap"]) / max(
            abs(extra_context["rizk_meter_trap"]), 1e-12
        ) < 0.02:
            flags.append("RIZK_DP_METERS_INSTEAD_OF_MM_TRAP")
        if "eta_at_mean_dp" in extra_context and abs(claimed_value - extra_context["eta_at_mean_dp"]) < 0.02:
            flags.append("LAPPLE_JENSEN_MEAN_DP_TRAP")
        if "omitted_half_dp" in extra_context and abs(claimed_value - extra_context["omitted_half_dp"]) / max(
            abs(extra_context["omitted_half_dp"]), 1e-12
        ) < 0.03:
            flags.append("SHEPHERD_LAPPLE_OMITTED_HALF_FACTOR")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append(f"PROCESS_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 2. CRANE RUNWAY GIRDERS: EN 1993-1-5 PATCH LOADING & EN 1993-1-9 FATIGUE GUARD
# =============================================================================

@dataclass(frozen=True)
class PatchLoadingResult:
    k_f: float
    f_cr_kn: float
    m_1: float
    m_2: float
    l_y_mm: float
    f_y_kn: float
    lambda_f: float
    chi_f: float
    l_eff_mm: float
    f_rd_kn: float


@dataclass(frozen=True)
class FatigueMinerResult:
    delta_sigma_d_design_mpa: float
    delta_sigma_l_design_mpa: float
    block_cycles_nr: Tuple[float, ...]
    block_damages: Tuple[float, ...]
    total_damage: float
    passed: bool


def evaluate_en1993_patch_loading(
    h_w_mm: float,
    t_w_mm: float,
    b_f_mm: float,
    t_f_mm: float,
    s_s_mm: float,
    f_yw_mpa: float,
    f_yf_mpa: Optional[float] = None,
    a_mm: Optional[float] = None,
    e_mpa: float = 210000.0,
    gamma_m1: float = 1.0,
    force_m2_zero: bool = False,
) -> PatchLoadingResult:
    """EN 1993-1-5 Section 6 Type (a) web patch loading resistance."""
    if f_yf_mpa is None:
        f_yf_mpa = f_yw_mpa
    if min(h_w_mm, t_w_mm, b_f_mm, t_f_mm, f_yw_mpa, f_yf_mpa, e_mpa, gamma_m1) <= 0.0 or s_s_mm < 0.0:
        raise ValueError("Invalid geometric or material inputs for EN 1993-1-5 patch loading")

    s_s_eff = min(s_s_mm, h_w_mm)
    k_f = 6.0 if (a_mm is None or math.isinf(a_mm)) else (6.0 + 2.0 * ((h_w_mm / a_mm) ** 2))
    f_cr_n = 0.9 * k_f * e_mpa * (t_w_mm ** 3) / h_w_mm
    m_1 = (f_yf_mpa * b_f_mm) / (f_yw_mpa * t_w_mm)

    def _compute(use_m2: bool) -> Tuple[float, float, float, float]:
        m_2_val = 0.02 * ((h_w_mm / t_f_mm) ** 2) if use_m2 else 0.0
        l_y_val = s_s_eff + 2.0 * t_f_mm * (1.0 + math.sqrt(m_1 + m_2_val))
        if a_mm is not None and not math.isinf(a_mm):
            l_y_val = min(l_y_val, a_mm)
        f_y_val = f_yw_mpa * t_w_mm * l_y_val
        lam_val = math.sqrt(f_y_val / f_cr_n)
        return m_2_val, l_y_val, f_y_val, lam_val

    if force_m2_zero:
        m_2, l_y, f_y_n, lam_f = _compute(False)
    else:
        # Standard EN 1993-1-5 §6.5(1) procedure: evaluate with m_2 > 0 first; drop to m_2 = 0 if lambda_F <= 0.5
        m_2, l_y, f_y_n, lam_f = _compute(True)
        if lam_f <= 0.5:
            m_2, l_y, f_y_n, lam_f = _compute(False)

    chi_f = min(1.0, 0.5 / lam_f)
    l_eff = chi_f * l_y
    f_rd_n = (f_yw_mpa * l_eff * t_w_mm) / gamma_m1

    return PatchLoadingResult(
        k_f=k_f,
        f_cr_kn=f_cr_n / 1e3,
        m_1=m_1,
        m_2=m_2,
        l_y_mm=l_y,
        f_y_kn=f_y_n / 1e3,
        lambda_f=lam_f,
        chi_f=chi_f,
        l_eff_mm=l_eff,
        f_rd_kn=f_rd_n / 1e3,
    )


def evaluate_en1993_fatigue_miner(
    delta_sigma_c_mpa: float,
    load_blocks: Sequence[Tuple[float, float]],
    gamma_ff: float = 1.0,
    gamma_mf: float = 1.15,
    edition: str = "2005",
    constant_amplitude: bool = False,
) -> FatigueMinerResult:
    """EN 1993-1-9 bilinear S-N fatigue curve & Palmgren-Miner cumulative damage.

    load_blocks: sequence of (n_cycles, delta_sigma_i_mpa).
    edition='2025' applies N_D = 1e7 knee shift for welded detail categories < 71.
    """
    if delta_sigma_c_mpa <= 0.0 or gamma_ff <= 0.0 or gamma_mf <= 0.0:
        raise ValueError("delta_sigma_c_mpa, gamma_ff, and gamma_mf must be > 0")

    n_c = 2e6
    n_d = 1e7 if (edition == "2025" and delta_sigma_c_mpa < 71.0) else 5e6
    n_l = 1e8

    dsig_c_des = delta_sigma_c_mpa / gamma_mf
    dsig_d_des = dsig_c_des * ((n_c / n_d) ** (1.0 / 3.0))
    dsig_l_des = dsig_d_des * ((n_d / n_l) ** (1.0 / 5.0))

    n_r_list: List[float] = []
    d_list: List[float] = []
    for n_i, dsig_i in load_blocks:
        if n_i < 0.0 or dsig_i < 0.0:
            raise ValueError("Cycle count and stress range must be >= 0")
        s_des = gamma_ff * dsig_i
        if s_des >= dsig_d_des:
            n_r = n_c * ((dsig_c_des / s_des) ** 3)
        elif (not constant_amplitude) and (s_des >= dsig_l_des):
            n_r = n_d * ((dsig_d_des / s_des) ** 5)
        else:
            n_r = math.inf
        n_r_list.append(n_r)
        d_list.append(0.0 if math.isinf(n_r) else (n_i / n_r))

    total_d = sum(d_list)
    return FatigueMinerResult(
        delta_sigma_d_design_mpa=dsig_d_des,
        delta_sigma_l_design_mpa=dsig_l_des,
        block_cycles_nr=tuple(n_r_list),
        block_damages=tuple(d_list),
        total_damage=total_d,
        passed=(total_d <= 1.0),
    )


def audit_crane_fatigue_claim(
    claimed_value: float,
    reference_value: float,
    metric_name: str,
    rel_tol: float = 0.02,
    extra_context: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Audit EN 1993-1-5 patch loading or EN 1993-1-9 fatigue damage claims."""
    flags: List[str] = []
    rel_err = (claimed_value - reference_value) / max(abs(reference_value), 1e-12)

    if extra_context:
        if "unreduced_fy_kn" in extra_context and abs(claimed_value - extra_context["unreduced_fy_kn"]) / max(
            abs(extra_context["unreduced_fy_kn"]), 1e-12
        ) < 0.03:
            flags.append("EN1993_OMITTED_CHI_F_BUCKLING_REDUCTION")
        if "single_slope_m3_d" in extra_context and abs(claimed_value - extra_context["single_slope_m3_d"]) / max(
            abs(extra_context["single_slope_m3_d"]), 1e-12
        ) < 0.02:
            flags.append("EN1993_SINGLE_SLOPE_M3_BELOW_DSIGMA_D")
        if "dropped_cafl_d" in extra_context and abs(claimed_value - extra_context["dropped_cafl_d"]) / max(
            abs(extra_context["dropped_cafl_d"]), 1e-12
        ) < 0.02:
            flags.append("EN1993_DROPPED_VARIABLE_AMP_BELOW_CAFL")

    passed = abs(rel_err) <= rel_tol
    if not passed and not flags:
        flags.append(f"STRUCTURAL_FATIGUE_MISMATCH_{metric_name.upper()}")

    return {
        "metric": metric_name,
        "passed": passed,
        "claimed": claimed_value,
        "reference": reference_value,
        "rel_error": rel_err,
        "flags": flags,
    }


# =============================================================================
# 3. WEAVER WEAK-SUPERVISION VERIFIER AGGREGATION GUARD (arXiv:2506.18203v3)
# =============================================================================

def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def minmax_normalize(scores: Sequence[float]) -> List[float]:
    """Min-max normalization into [0, 1] with zero-range guard (Appendix B.3)."""
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    span = hi - lo
    if span <= 0.0:
        return [0.0 for _ in scores]
    return [(s - lo) / span for s in scores]


def prune_verifiers_by_marginal(pos_rates: Sequence[float], pi: float) -> List[int]:
    """Marginal-based low-quality verifier pruning (arXiv:2506.18203v3 Appendix B.3)."""
    kept: List[int] = []
    for idx, p_k in enumerate(pos_rates):
        if 0.20 <= pi <= 0.80:
            if 0.20 <= p_k <= 0.80:
                kept.append(idx)
        elif pi < 0.20:
            if p_k <= 0.80:
                kept.append(idx)
        else:
            if p_k >= 0.20:
                kept.append(idx)
    return kept


def fit_weaver_moment_matching(
    obs_pair_11: Sequence[Sequence[float]],
    obs_marginals_1: Sequence[float],
    pi: float,
    lr: float = 0.05,
    steps: int = 4000,
    init_val: float = 0.75,
) -> Tuple[List[float], List[float], float]:
    """Pure-Python analytic gradient descent for Weaver moment-matching (Eqs. 2-5, App B.1.1).

    Recovers per-verifier TPR w1[k] = P(S_k=1|Y=1) and TNR w0[k] = P(S_k=0|Y=0)
    from pairwise positive agreement probabilities P(S_i=1, S_j=1) and marginals P(S_i=1).
    """
    m = len(obs_marginals_1)
    if m < 3:
        raise ValueError("Moment-matching identifiability requires at least 3 verifiers")
    if not (0.0 < pi < 1.0):
        raise ValueError("Class prior pi must be in (0, 1)")

    # Build full 2m x 2m observed joint/marginal blocks from P(S_i=1, S_j=1) and P(S_i=1)
    w1 = [init_val] * m
    w0 = [init_val] * m

    def _mu_block(k: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        # Row 0 (S=0): [w0, 1 - w1]; Row 1 (S=1): [1 - w0, w1]
        return ((w0[k], 1.0 - w1[k]), (1.0 - w0[k], w1[k]))

    # Precompute observed 2x2 blocks O_{ij} for i != j and 2-vector marginals M_i
    obs_marg = [(1.0 - p, p) for p in obs_marginals_1]
    obs_blocks: List[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = []
    for i in range(m):
        row_blocks: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        pi_1 = obs_marginals_1[i]
        for j in range(m):
            if i == j:
                row_blocks.append(((0.0, 0.0), (0.0, 0.0)))
            else:
                pj_1 = obs_marginals_1[j]
                p11 = obs_pair_11[i][j]
                p10 = pi_1 - p11
                p01 = pj_1 - p11
                p00 = 1.0 - pi_1 - pj_1 + p11
                row_blocks.append(((p00, p01), (p10, p11)))
        obs_blocks.append(row_blocks)

    loss = 0.0
    for _ in range(steps):
        grad_w0 = [0.0] * m
        grad_w1 = [0.0] * m
        loss = 0.0

        # Marginal residuals: M_hat[i] = mu_i @ [1-pi, pi]
        for i in range(m):
            m0_hat = (1.0 - pi) * w0[i] + pi * (1.0 - w1[i])
            m1_hat = (1.0 - pi) * (1.0 - w0[i]) + pi * w1[i]
            r0 = m0_hat - obs_marg[i][0]
            r1 = m1_hat - obs_marg[i][1]
            loss += r0 * r0 + r1 * r1
            grad_w0[i] += 2.0 * (r0 * (1.0 - pi) - r1 * (1.0 - pi))
            grad_w1[i] += 2.0 * (-r0 * pi + r1 * pi)

        # Off-diagonal pairwise residuals: B_hat[i,j] = mu_i P mu_j^T
        mu = [_mu_block(k) for k in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                o_ij = obs_blocks[i][j]
                for a in (0, 1):
                    for b in (0, 1):
                        pred = (1.0 - pi) * mu[i][a][0] * mu[j][b][0] + pi * mu[i][a][1] * mu[j][b][1]
                        res = pred - o_ij[a][b]
                        loss += 2.0 * res * res  # symmetric (i,j) and (j,i)
                        # d(mu[k][a][0])/dw0[k] = +1 if a==0 else -1
                        s_a = 1.0 if a == 0 else -1.0
                        s_b = 1.0 if b == 0 else -1.0
                        # d(mu[k][a][1])/dw1[k] = -1 if a==0 else +1 (= -s_a)
                        grad_w0[i] += 4.0 * res * (1.0 - pi) * s_a * mu[j][b][0]
                        grad_w0[j] += 4.0 * res * (1.0 - pi) * mu[i][a][0] * s_b
                        grad_w1[i] += 4.0 * res * pi * (-s_a) * mu[j][b][1]
                        grad_w1[j] += 4.0 * res * pi * mu[i][a][1] * (-s_b)

        for k in range(m):
            w0[k] = min(max(w0[k] - lr * grad_w0[k], 1e-4), 1.0 - 1e-4)
            w1[k] = min(max(w1[k] - lr * grad_w1[k], 1e-4), 1.0 - 1e-4)

    return w1, w0, loss


def weaver_log_odds_posterior(
    votes: Sequence[int],
    w1: Sequence[float],
    w0: Sequence[float],
    pi: float,
    eps: float = 1e-6,
) -> float:
    """Closed-form Bayes log-odds posterior P(Y=1 | S=votes) (arXiv:2506.18203v3 Eq. 1)."""
    if not (len(votes) == len(w1) == len(w0)):
        raise ValueError("votes, w1, and w0 must have equal length")
    pi_c = min(max(pi, eps), 1.0 - eps)
    logit = math.log(pi_c / (1.0 - pi_c))
    for s_k, tpr, tnr in zip(votes, w1, w0):
        if s_k not in (0, 1):
            raise ValueError(f"Binary vote expected (0 or 1); got {s_k}")
        tpr_c = min(max(tpr, eps), 1.0 - eps)
        tnr_c = min(max(tnr, eps), 1.0 - eps)
        if s_k == 1:
            logit += math.log(tpr_c / (1.0 - tnr_c))
        else:
            logit += math.log((1.0 - tpr_c) / tnr_c)
    return _sigmoid(logit)


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def run_selftests() -> Tuple[int, int]:
    tests_passed = 0
    total_tests = 12

    # T1: Lapple (1951) standard cyclone + 5-bin PSD benchmark & Jensen mean-dp trap
    psd = [(2.5, 0.15), (7.5, 0.20), (15.0, 0.25), (30.0, 0.25), (60.0, 0.15)]
    cyc = evaluate_lapple_cyclone(
        q_m3_s=10000.0 / 3600.0,
        rho_g_kg_m3=1.059354,
        mu_g_pa_s=20.0e-6,
        rho_p_kg_m3=2000.0,
        h_m=0.56,
        w_m=0.28,
        d_e_m=0.56,
        l_b_m=2.24,
        l_c_m=2.24,
        k_vane=16.0,
        psd_bins_um=psd,
    )
    assert math.isclose(cyc.v_inlet_m_s, 17.715420, abs_tol=1e-4)
    assert math.isclose(cyc.n_effective_turns, 6.0, abs_tol=1e-9)
    assert math.isclose(cyc.d50_um, 6.144323, abs_tol=1e-3)
    assert math.isclose(cyc.delta_p_pa, 1329.855, abs_tol=0.05)
    assert cyc.eta_total is not None and math.isclose(cyc.eta_total, 0.743441, abs_tol=1e-4)
    assert cyc.eta_at_mean_dp is not None and math.isclose(cyc.eta_at_mean_dp, 0.928399, abs_tol=1e-4)
    aud_j = audit_cyclone_pneumatic_claim(cyc.eta_at_mean_dp, cyc.eta_total, "eta_total", extra_context={"eta_at_mean_dp": cyc.eta_at_mean_dp})
    assert "LAPPLE_JENSEN_MEAN_DP_TRAP" in aud_j["flags"]
    tests_passed += 1

    # T2: Stairmand (1951) high-efficiency cyclone benchmark + omitted 1/2 pressure-drop trap
    st = evaluate_lapple_cyclone(10000.0 / 3600.0, 1.059354, 20.0e-6, 2000.0, 0.625, 0.250, 0.625, 1.875, 3.125, k_vane=16.0)
    assert math.isclose(st.n_effective_turns, 5.5, abs_tol=1e-9)
    assert math.isclose(st.d50_um, 6.053357, abs_tol=1e-3)
    assert math.isclose(st.delta_p_pa, 1071.387, abs_tol=0.05)
    aud_dp = audit_cyclone_pneumatic_claim(2.0 * st.delta_p_pa, st.delta_p_pa, "delta_p_pa", extra_context={"omitted_half_dp": 2.0 * st.delta_p_pa})
    assert "SHEPHERD_LAPPLE_OMITTED_HALF_FACTOR" in aud_dp["flags"]
    tests_passed += 1

    # T3: Rizk (1973) saltation velocity (explicit mu_s) & mm-vs-m trap (-16.16% on coarse)
    rz_fine = evaluate_rizk_saltation(d_p_mm=0.150, pipe_d_m=0.100, mu_s=8.0)
    rz_coarse = evaluate_rizk_saltation(d_p_mm=2.000, pipe_d_m=0.100, mu_s=8.0)
    assert math.isclose(rz_fine.v_salt_m_s, 14.164960, abs_tol=1e-4)
    assert math.isclose(rz_coarse.v_salt_m_s, 16.510816, abs_tol=1e-4)
    aud_rz = audit_cyclone_pneumatic_claim(
        rz_coarse.v_salt_meter_unit_trap_m_s,
        rz_coarse.v_salt_m_s,
        "v_salt",
        extra_context={"rizk_meter_trap": rz_coarse.v_salt_meter_unit_trap_m_s},
    )
    assert "RIZK_DP_METERS_INSTEAD_OF_MM_TRAP" in aud_rz["flags"]
    assert math.isclose(aud_rz["rel_error"], -0.1616, abs_tol=1e-3)
    tests_passed += 1

    # T4: Rizk (1973) mass-flowrate implicit-to-explicit form & round-trip consistency
    rz_flow = evaluate_rizk_saltation(d_p_mm=0.150, pipe_d_m=0.100, m_dot_p_kg_s=1.50, rho_g_kg_m3=1.20)
    assert math.isclose(rz_flow.v_salt_m_s, 15.540499, abs_tol=1e-4)
    assert math.isclose(rz_flow.mu_s_effective, 10.241302, abs_tol=1e-4)
    rz_rt = evaluate_rizk_saltation(d_p_mm=0.150, pipe_d_m=0.100, mu_s=rz_flow.mu_s_effective)
    assert math.isclose(rz_rt.v_salt_m_s, rz_flow.v_salt_m_s, rel_tol=1e-9)
    tests_passed += 1

    # T5: EN 1993-1-5 Section 6 slender crane runway girder BM1B + omitted chi_F trap (+151.63%)
    pl_b = evaluate_en1993_patch_loading(1000.0, 10.0, 300.0, 20.0, 150.0, 355.0, a_mm=2000.0, gamma_m1=1.0)
    assert math.isclose(pl_b.k_f, 6.5, abs_tol=1e-9)
    assert math.isclose(pl_b.f_cr_kn, 1228.5, abs_tol=1e-3)
    assert math.isclose(pl_b.l_y_mm, 547.7709, abs_tol=1e-2)
    assert math.isclose(pl_b.lambda_f, 1.2581, abs_tol=1e-3)
    assert math.isclose(pl_b.chi_f, 0.3974, abs_tol=1e-3)
    assert math.isclose(pl_b.f_rd_kn, 772.8073, abs_tol=0.05)
    aud_pl = audit_crane_fatigue_claim(pl_b.f_y_kn, pl_b.f_rd_kn, "f_rd_kn", extra_context={"unreduced_fy_kn": pl_b.f_y_kn})
    assert "EN1993_OMITTED_CHI_F_BUCKLING_REDUCTION" in aud_pl["flags"]
    assert aud_pl["rel_error"] > 1.50
    tests_passed += 1

    # T6: EN 1993-1-5 BM1A bifurcation & BM1C stocky web m_2 = 0 branch
    pl_a = evaluate_en1993_patch_loading(332.0, 7.4, 171.5, 11.5, 30.5, 275.0, a_mm=None, gamma_m1=1.0)
    assert math.isclose(pl_a.f_rd_kn, 374.04, abs_tol=0.1)
    pl_c = evaluate_en1993_patch_loading(300.0, 10.0, 200.0, 15.0, 100.0, 235.0, a_mm=None, gamma_m1=1.0)
    assert pl_c.m_2 == 0.0 and pl_c.chi_f == 1.0 and math.isclose(pl_c.f_rd_kn, 620.79, abs_tol=0.1)
    tests_passed += 1

    # T7: EN 1993-1-9:2005 bilinear S-N fatigue & Palmgren-Miner BM2 (IDEA StatiCa verified)
    blocks = [(1500000.0, 60.0), (3000000.0, 50.0), (10000000.0, 20.0)]
    fat = evaluate_en1993_fatigue_miner(90.0, blocks, gamma_ff=1.0, gamma_mf=1.15, edition="2005")
    assert math.isclose(fat.block_damages[0], 0.337972, abs_tol=1e-4)
    assert math.isclose(fat.block_damages[1], 0.294111, abs_tol=1e-4)
    assert fat.block_damages[2] == 0.0
    assert math.isclose(fat.total_damage, 0.632083, abs_tol=1e-4) and fat.passed
    # Catch CAFL drop trap (-46.53%)
    fat_const = evaluate_en1993_fatigue_miner(90.0, blocks, gamma_ff=1.0, gamma_mf=1.15, constant_amplitude=True)
    aud_f = audit_crane_fatigue_claim(fat_const.total_damage, fat.total_damage, "damage_d", extra_context={"dropped_cafl_d": fat_const.total_damage})
    assert "EN1993_DROPPED_VARIABLE_AMP_BELOW_CAFL" in aud_f["flags"]
    tests_passed += 1

    # T8: EN 1993-1-9:2025 welded detail < 71 knee shift (Cat 50: N_D = 1e7 -> -20.6% dsigma_D)
    fat_2005 = evaluate_en1993_fatigue_miner(50.0, [(1e6, 30.0)], gamma_ff=1.0, gamma_mf=1.0, edition="2005")
    fat_2025 = evaluate_en1993_fatigue_miner(50.0, [(1e6, 30.0)], gamma_ff=1.0, gamma_mf=1.0, edition="2025")
    assert math.isclose(fat_2005.delta_sigma_d_design_mpa, 36.8403, abs_tol=1e-3)
    assert math.isclose(fat_2025.delta_sigma_d_design_mpa, 29.2402, abs_tol=1e-3)
    tests_passed += 1

    # T9: Weaver arXiv:2506.18203v3 TC1 — Moment-matching exact recovery & disagreement weighting
    pi_true = 0.40
    tw1 = [0.92, 0.80, 0.68, 0.55]
    tw0 = [0.90, 0.82, 0.70, 0.54]
    m_v = len(tw1)
    margs = [pi_true * tw1[i] + (1.0 - pi_true) * (1.0 - tw0[i]) for i in range(m_v)]
    pairs = [
        [
            0.0 if i == j else (pi_true * tw1[i] * tw1[j] + (1.0 - pi_true) * (1.0 - tw0[i]) * (1.0 - tw0[j]))
            for j in range(m_v)
        ]
        for i in range(m_v)
    ]
    ew1, ew0, final_loss = fit_weaver_moment_matching(pairs, margs, pi=pi_true, lr=0.05, steps=4000)
    assert final_loss < 1e-12
    assert max(abs(a - b) for a, b in zip(ew1, tw1)) < 1e-5
    assert max(abs(a - b) for a, b in zip(ew0, tw0)) < 1e-5
    assert math.isclose(weaver_log_odds_posterior([1, 0, 0, 0], ew1, ew0, pi_true), 0.3630, abs_tol=1e-3)
    assert math.isclose(weaver_log_odds_posterior([0, 1, 1, 1], ew1, ew0, pi_true), 0.4165, abs_tol=1e-3)
    tests_passed += 1

    # T10: Weaver TC2 — Marginal pruning regimes (balanced, low-prior, high-prior)
    rates = [0.05, 0.15, 0.50, 0.78, 0.92]
    assert prune_verifiers_by_marginal(rates, pi=0.50) == [2, 3]
    assert prune_verifiers_by_marginal(rates, pi=0.10) == [0, 1, 2, 3]
    assert prune_verifiers_by_marginal(rates, pi=0.90) == [2, 3, 4]
    tests_passed += 1

    # T11: Weaver TC2b — Min-max normalization edge cases (zero-range guard)
    assert minmax_normalize([3.5, 3.5, 3.5]) == [0.0, 0.0, 0.0]
    assert minmax_normalize([-2.0, 0.0, 6.0]) == [0.0, 0.25, 1.0]
    tests_passed += 1

    # T12: Weaver TC3 — 33-verifier log-odds numerical stability & boundary clamping
    p_yes = weaver_log_odds_posterior([1] * 33, [1.0] * 33, [0.99] * 33, pi=0.001, eps=1e-6)
    p_no = weaver_log_odds_posterior([0] * 33, [0.99] * 33, [1.0] * 33, pi=0.999, eps=1e-6)
    p_zero_pi = weaver_log_odds_posterior([1, 1, 1], [0.9, 0.9, 0.9], [0.9, 0.9, 0.9], pi=0.0, eps=1e-6)
    assert math.isclose(p_yes, 1.0, abs_tol=1e-12)
    assert 0.0 < p_no < 1e-60 and not math.isnan(p_no)
    assert math.isclose(p_zero_pi, 0.000728, abs_tol=1e-5)
    tests_passed += 1

    return tests_passed, total_tests


if __name__ == "__main__":
    passed, total = run_selftests()
    print(f"wave177_cyclone_crane_weaver_v10_164 selftests: {passed}/{total} PASS")
    assert passed == total
