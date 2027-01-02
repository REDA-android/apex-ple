"""
APEX-HERMES v10.188 (Wave 201):
Deterministic Verification Guards & Test-Time Scaling Module:
  1. Power Transformers (Efficiency, Optimal Load, Exact vs Approx VR) & Synchronous Generator Equal-Area Criterion (EAC)
  2. Chemical Process Separations: Fenske-Underwood-Molokanov/Gilliland Distillation & Dilute Gas Absorption (Kremser)
  3. Adaptive Test-Time Compute Allocation via Constrained Policy Optimization (arXiv:2604.14853v1, Zhai et al., 2026)

Pure Python 3 standard library. Zero external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


# =============================================================================
# 1. POWER TRANSFORMERS & SYNCHRONOUS GENERATOR EQUAL-AREA CRITERION (SI / PU)
# =============================================================================

@dataclass(frozen=True)
class TransformerEfficiencyResult:
    eta: float
    x_opt: float
    eta_max: float


def transformer_efficiency(
    s_va: float,
    p_fe_w: float,
    p_cu_w: float,
    load_fraction_x: float,
    cos_phi: float,
) -> TransformerEfficiencyResult:
    """
    Power transformer efficiency and maximum-efficiency load fraction (SI).
      eta(x) = (x*S*cos_phi) / (x*S*cos_phi + P_fe + x^2*P_cu)
      x_opt  = sqrt(P_fe / P_cu)  (independent of cos_phi).
    """
    if s_va <= 0.0 or load_fraction_x <= 0.0:
        raise ValueError("s_va and load_fraction_x must be strictly positive.")
    if p_fe_w < 0.0 or p_cu_w <= 0.0:
        raise ValueError("Require p_fe_w >= 0 and p_cu_w > 0.")
    if not (0.0 < cos_phi <= 1.0):
        raise ValueError("cos_phi must lie in (0, 1].")

    def _eta(x: float) -> float:
        p_out = x * s_va * cos_phi
        return p_out / (p_out + p_fe_w + (x * x) * p_cu_w)

    x_opt = math.sqrt(p_fe_w / p_cu_w)
    eta_max = _eta(x_opt) if x_opt > 0.0 else 1.0
    return TransformerEfficiencyResult(eta=_eta(load_fraction_x), x_opt=x_opt, eta_max=eta_max)


@dataclass(frozen=True)
class TransformerVRResult:
    v1_mag_pu: float
    v1_angle_deg: float
    vr_exact: float
    vr_approx: float
    diff_exact_minus_approx: float


def transformer_voltage_regulation(
    r_pu: float,
    x_pu: float,
    cos_phi: float,
    lagging: bool = True,
) -> TransformerVRResult:
    """
    Exact vs first-order approximate per-unit transformer voltage regulation at rated load.
      V2 = 1 + j0, I2 = cos_phi - j*sin_phi (lagging) or cos_phi + j*sin_phi (leading)
      V1 = V2 + I2 * (R_pu + j*X_pu)
      VR_exact = |V1| - 1;  VR_approx = R_pu*cos_phi +/- X_pu*sin_phi.
    """
    if r_pu < 0.0 or x_pu < 0.0:
        raise ValueError("r_pu and x_pu must be non-negative.")
    if not (0.0 < cos_phi <= 1.0):
        raise ValueError("cos_phi must lie in (0, 1].")

    sin_phi = math.sqrt(max(0.0, 1.0 - cos_phi * cos_phi))
    i2 = complex(cos_phi, -sin_phi if lagging else sin_phi)
    v1 = complex(1.0, 0.0) + i2 * complex(r_pu, x_pu)
    v1_mag = abs(v1)
    v1_ang_deg = math.degrees(math.atan2(v1.imag, v1.real))
    vr_exact = v1_mag - 1.0
    vr_approx = r_pu * cos_phi + (x_pu * sin_phi if lagging else -x_pu * sin_phi)

    return TransformerVRResult(
        v1_mag_pu=v1_mag,
        v1_angle_deg=v1_ang_deg,
        vr_exact=vr_exact,
        vr_approx=vr_approx,
        diff_exact_minus_approx=vr_exact - vr_approx,
    )


@dataclass(frozen=True)
class SynchronousEACResult:
    p_max1_pu: float
    delta_0_rad: float
    delta_0_deg: float
    delta_max_rad: float
    delta_max_deg: float
    cos_delta_cr: float
    delta_cr_rad: float
    delta_cr_deg: float
    area_a1: float
    area_a2: float
    t_cr_sec: Optional[float]


def synchronous_generator_eac(
    e_pu: float,
    v_pu: float,
    x_s_pu: float,
    p_m_pu: float,
    p_max2_pu: float,
    h_sec: Optional[float] = None,
    freq_hz: float = 60.0,
) -> SynchronousEACResult:
    """
    Cylindrical-rotor SMIB steady-state angle & Equal-Area Criterion (EAC)
    for a sudden bolted 3-phase fault (P_fault = 0) cleared to post-fault P_max2.
      P_max1 = E * V / X_s;  delta_0 = arcsin(P_m / P_max1)
      delta_max = pi - arcsin(P_m / P_max2)
      cos(delta_cr) = (P_m * (delta_max - delta_0) + P_max2 * cos(delta_max)) / P_max2
      Optional critical clearing time: t_cr = sqrt(4 * H * (delta_cr - delta_0) / (omega_s * P_m)).
    """
    if e_pu <= 0.0 or v_pu <= 0.0 or x_s_pu <= 0.0 or p_max2_pu <= 0.0:
        raise ValueError("e_pu, v_pu, x_s_pu, and p_max2_pu must be strictly positive.")
    if p_m_pu < 0.0:
        raise ValueError("Mechanical power p_m_pu must be non-negative.")

    p_max1 = (e_pu * v_pu) / x_s_pu
    if p_m_pu > p_max1:
        raise ValueError(f"Steady-state instability: P_m={p_m_pu:.4f} > P_max1={p_max1:.4f}.")
    if p_m_pu >= p_max2_pu:
        raise ValueError(f"Post-fault instability: P_m={p_m_pu:.4f} >= P_max2={p_max2_pu:.4f}.")

    delta_0 = math.asin(p_m_pu / p_max1)
    delta_max = math.pi - math.asin(p_m_pu / p_max2_pu)
    cos_dcr = (p_m_pu * (delta_max - delta_0) + p_max2_pu * math.cos(delta_max)) / p_max2_pu

    if not (-1.0 <= cos_dcr <= 1.0):
        raise ValueError(f"Unstable fault: cos(delta_cr)={cos_dcr:.6f} outside [-1, 1].")

    delta_cr = math.acos(cos_dcr)
    if delta_cr <= delta_0:
        raise ValueError(f"Unstable clearing angle: delta_cr={delta_cr:.6f} <= delta_0={delta_0:.6f}.")

    a1 = p_m_pu * (delta_cr - delta_0)
    a2 = p_max2_pu * (math.cos(delta_cr) - math.cos(delta_max)) - p_m_pu * (delta_max - delta_cr)

    t_cr: Optional[float] = None
    if h_sec is not None:
        if h_sec <= 0.0 or freq_hz <= 0.0 or p_m_pu <= 0.0:
            raise ValueError("h_sec, freq_hz, and p_m_pu must be > 0 to compute t_cr.")
        omega_s = 2.0 * math.pi * freq_hz
        t_cr = math.sqrt((4.0 * h_sec * (delta_cr - delta_0)) / (omega_s * p_m_pu))

    return SynchronousEACResult(
        p_max1_pu=p_max1,
        delta_0_rad=delta_0,
        delta_0_deg=math.degrees(delta_0),
        delta_max_rad=delta_max,
        delta_max_deg=math.degrees(delta_max),
        cos_delta_cr=cos_dcr,
        delta_cr_rad=delta_cr,
        delta_cr_deg=math.degrees(delta_cr),
        area_a1=a1,
        area_a2=a2,
        t_cr_sec=t_cr,
    )


# =============================================================================
# 2. DISTILLATION SHORTCUT (FUG) & DILUTE GAS ABSORPTION (KREMSER)
# =============================================================================

@dataclass(frozen=True)
class DistillationFUGResult:
    n_min: float
    r_min: float
    x_gilliland: float
    y_gilliland: float
    n_stages: float


def fenske_underwood_gilliland(
    alpha: float,
    z_f: float,
    x_d: float,
    x_b: float,
    reflux_r: float,
) -> DistillationFUGResult:
    """
    Binary distillation shortcut (q=1 saturated liquid feed, constant alpha > 1):
      - Fenske: N_min = ln((x_D/(1-x_D)) * ((1-x_B)/x_B)) / ln(alpha)
      - Underwood (q=1): R_min = (1/(alpha-1)) * (x_D/z_F - alpha*(1-x_D)/(1-z_F))
        Sharp guard: x_D > y*(z_F) = alpha*z_F / (1 + (alpha-1)*z_F) <=> R_min > 0.
      - Molokanov-Gilliland:
        X = (R - R_min)/(R + 1),
        Y = 1 - exp(((1 + 54.4*X)/(11 + 117.2*X)) * ((X - 1)/sqrt(X))),
        N = (N_min + Y)/(1 - Y).
    """
    if alpha <= 1.0:
        raise ValueError("Relative volatility alpha must be > 1.0.")
    if not (0.0 < x_b < z_f < x_d < 1.0):
        raise ValueError("Compositions must satisfy 0 < x_b < z_f < x_d < 1.")

    y_star_zf = (alpha * z_f) / (1.0 + (alpha - 1.0) * z_f)
    if x_d <= y_star_zf:
        raise ValueError(
            f"Non-positive R_min: x_d={x_d:.6f} must exceed y*(z_f)={y_star_zf:.6f}."
        )

    n_min = math.log((x_d / (1.0 - x_d)) * ((1.0 - x_b) / x_b)) / math.log(alpha)
    r_min = (1.0 / (alpha - 1.0)) * ((x_d / z_f) - alpha * ((1.0 - x_d) / (1.0 - z_f)))
    if reflux_r <= r_min:
        raise ValueError(f"Actual reflux R={reflux_r:.6f} must strictly exceed R_min={r_min:.6f}.")

    x_g = (reflux_r - r_min) / (reflux_r + 1.0)
    y_g = 1.0 - math.exp(((1.0 + 54.4 * x_g) / (11.0 + 117.2 * x_g)) * ((x_g - 1.0) / math.sqrt(x_g)))
    n_stages = (n_min + y_g) / (1.0 - y_g)

    return DistillationFUGResult(
        n_min=n_min,
        r_min=r_min,
        x_gilliland=x_g,
        y_gilliland=y_g,
        n_stages=n_stages,
    )


def kremser_absorption_stages(
    abs_factor_a: float,
    y_in: float,
    y_out: float,
) -> Tuple[float, float]:
    """
    Kremser equation for dilute countercurrent gas absorption (pure solvent x_0 = 0):
      If |A - 1| <= 1e-12: N = (y_in - y_out) / y_out
      Else:                N = ln((1 - 1/A)*(y_in/y_out) + 1/A) / ln(A)
      Guard for A < 1: log argument > 0 <=> fractional recovery < A.
    Returns (n_stages, fractional_recovery).
    """
    if abs_factor_a <= 0.0:
        raise ValueError("Absorption factor A must be strictly positive.")
    if not (0.0 < y_out < y_in):
        raise ValueError("Mole fractions must satisfy 0 < y_out < y_in.")

    recovery = (y_in - y_out) / y_in
    if abs(abs_factor_a - 1.0) <= 1e-12:
        return (y_in - y_out) / y_out, recovery

    arg = (1.0 - 1.0 / abs_factor_a) * (y_in / y_out) + (1.0 / abs_factor_a)
    if arg <= 0.0:
        raise ValueError(
            f"Thermodynamically impossible absorption for A={abs_factor_a:.4f} < 1: "
            f"recovery={recovery:.4f} >= A (log arg={arg:.6f} <= 0)."
        )
    return math.log(arg) / math.log(abs_factor_a), recovery


# =============================================================================
# 3. ADAPTIVE TEST-TIME COMPUTE VIA CONSTRAINED POLICY OPTIMIZATION
#    (arXiv:2604.14853v1 — Zhai et al., 2026)
# =============================================================================

def lagrangian_oracle_select(
    acc_row: Sequence[float],
    costs: Sequence[float],
    lam: float,
    tie_tol: float = 1e-12,
) -> int:
    """
    Eq. 5 + Theorem 1 deterministic tie-breaking (arXiv:2604.14853v1):
      b*(x; lam) = argmax_k [ Acc(x, b_k) - lam * C(b_k) ],
      breaking ties deterministically in favor of the cheaper budget.
    """
    if not acc_row or len(acc_row) != len(costs):
        raise ValueError("acc_row and costs must be non-empty and of equal length.")
    if lam < 0.0:
        raise ValueError("Dual variable lam must be non-negative.")

    best_idx = 0
    best_val = acc_row[0] - lam * costs[0]
    best_cost = costs[0]
    for k in range(1, len(acc_row)):
        val = acc_row[k] - lam * costs[k]
        if val > best_val + tie_tol or (abs(val - best_val) <= tie_tol and costs[k] < best_cost):
            best_idx = k
            best_val = val
            best_cost = costs[k]
    return best_idx


@dataclass(frozen=True)
class DualAllocationResult:
    lam_b: float
    alloc_indices: List[int]
    alloc_costs: List[float]
    avg_cost: float
    avg_acc: float
    dual_upper_bound_g: float
    discretization_gap: float


def solve_dual_budget_binary_search(
    acc_matrix: Sequence[Sequence[float]],
    costs: Sequence[float],
    target_budget_b: float,
    lam_hi: float = 2.0,
    iters: int = 80,
) -> DualAllocationResult:
    """
    Algorithm 1 & Proposition 1 (arXiv:2604.14853v1):
    Binary search on non-increasing step function C_bar(lam) to find smallest lam >= 0
    with C_bar(lam) <= target_budget_b, plus dual upper bound G(lam).
    """
    if not acc_matrix or not costs:
        raise ValueError("acc_matrix and costs must be non-empty.")
    if target_budget_b < min(costs):
        raise ValueError("target_budget_b cannot be below the minimum budget cost.")

    n = len(acc_matrix)

    def _eval(lam: float) -> Tuple[List[int], float, float, float]:
        idxs = [lagrangian_oracle_select(row, costs, lam) for row in acc_matrix]
        avg_c = sum(costs[k] for k in idxs) / n
        avg_a = sum(acc_matrix[i][idxs[i]] for i in range(n)) / n
        g_val = (sum(acc_matrix[i][idxs[i]] - lam * costs[idxs[i]] for i in range(n)) / n) + lam * target_budget_b
        return idxs, avg_c, avg_a, g_val

    # Check if lam = 0 already satisfies budget
    idxs0, c0, a0, g0 = _eval(0.0)
    if c0 <= target_budget_b:
        return DualAllocationResult(0.0, idxs0, [costs[k] for k in idxs0], c0, a0, g0, g0 - a0)

    lo = 0.0
    hi = lam_hi
    while _eval(hi)[1] > target_budget_b:
        hi *= 2.0

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _eval(mid)[1] > target_budget_b:
            lo = mid
        else:
            hi = mid

    idxs, avg_c, avg_a, g_val = _eval(hi)
    return DualAllocationResult(
        lam_b=hi,
        alloc_indices=idxs,
        alloc_costs=[costs[k] for k in idxs],
        avg_cost=avg_c,
        avg_acc=avg_a,
        dual_upper_bound_g=g_val,
        discretization_gap=g_val - avg_a,
    )


@dataclass(frozen=True)
class ImitationRegretResult:
    j_star: float
    j_hat: float
    regret_lam: float
    m_bar: float
    eps_err: float
    expected_m_err: float
    c_hat: float
    b_prime: float


def imitation_regret_and_recovery(
    acc_matrix: Sequence[Sequence[float]],
    costs: Sequence[float],
    target_budget_b: float,
    lam_b: float,
    pi_hat_indices: Sequence[int],
) -> ImitationRegretResult:
    """
    Theorems 2 & 3 (arXiv:2604.14853v1):
      Reg_lam(pi_hat) = J_lam(pi*) - J_lam(pi_hat) <= E[M_lam(x) * 1{pi_hat != pi*}] <= M_bar * eps
      Near-feasibility: E[C(pi_hat)] <= B + eps * (C_max - C_min) = B'.
    """
    n = len(acc_matrix)
    if len(pi_hat_indices) != n:
        raise ValueError("pi_hat_indices must match len(acc_matrix).")

    pi_star = [lagrangian_oracle_select(row, costs, lam_b) for row in acc_matrix]
    j_star = sum(acc_matrix[i][pi_star[i]] - lam_b * costs[pi_star[i]] for i in range(n)) / n
    j_hat = sum(acc_matrix[i][pi_hat_indices[i]] - lam_b * costs[pi_hat_indices[i]] for i in range(n)) / n

    m_vals: List[float] = []
    err_flags: List[float] = []
    for i in range(n):
        f_star = acc_matrix[i][pi_star[i]] - lam_b * costs[pi_star[i]]
        m_i = max(f_star - (acc_matrix[i][k] - lam_b * costs[k]) for k in range(len(costs)))
        m_vals.append(m_i)
        err_flags.append(1.0 if pi_hat_indices[i] != pi_star[i] else 0.0)

    m_bar = max(m_vals)
    eps_err = sum(err_flags) / n
    exp_m_err = sum(m_vals[i] * err_flags[i] for i in range(n)) / n
    c_hat = sum(costs[k] for k in pi_hat_indices) / n
    b_prime = target_budget_b + eps_err * (max(costs) - min(costs))

    return ImitationRegretResult(
        j_star=j_star,
        j_hat=j_hat,
        regret_lam=j_star - j_hat,
        m_bar=m_bar,
        eps_err=eps_err,
        expected_m_err=exp_m_err,
        c_hat=c_hat,
        b_prime=b_prime,
    )


# =============================================================================
# 12 DETERMINISTIC UNIT SELFTESTS
# =============================================================================

def _assert_close(actual: float, expected: float, rel_tol: float = 1e-6, abs_tol: float = 1e-9, label: str = "") -> None:
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def run_selftests() -> None:
    # T1: Power transformer efficiency & optimal load fraction
    tr = transformer_efficiency(100e3, 1000.0, 1600.0, 0.5, 0.8)
    _assert_close(tr.x_opt, math.sqrt(1000.0 / 1600.0), rel_tol=1e-12, label="T1 x_opt")
    _assert_close(tr.eta, 0.96618357, rel_tol=1e-6, label="T1 eta(0.5)")
    _assert_close(tr.eta_max, 0.96934657, rel_tol=1e-6, label="T1 eta_max")
    assert tr.eta_max > transformer_efficiency(100e3, 1000.0, 1600.0, 1.0, 0.8).eta

    # T2: Transformer exact vs approximate voltage regulation (0.8 lag & 0.8 lead)
    vr_lag = transformer_voltage_regulation(0.02, 0.06, 0.8, lagging=True)
    vr_lead = transformer_voltage_regulation(0.02, 0.06, 0.8, lagging=False)
    _assert_close(vr_lag.vr_exact, 0.05261579, rel_tol=1e-6, label="T2 VR lag exact")
    _assert_close(vr_lag.vr_approx, 0.052, abs_tol=1e-12, label="T2 VR lag approx")
    _assert_close(vr_lead.vr_exact, -0.01816498, rel_tol=1e-6, label="T2 VR lead exact")
    _assert_close(vr_lead.vr_approx, -0.020, abs_tol=1e-12, label="T2 VR lead approx")

    # T3: Synchronous generator SMIB & Equal-Area Criterion (A1 == A2 + CCT)
    eac = synchronous_generator_eac(1.25, 1.00, 0.80, 0.90, 1.20)
    _assert_close(eac.p_max1_pu, 1.5625, abs_tol=1e-12, label="T3 P_max1")
    _assert_close(eac.delta_0_deg, 35.169693, rel_tol=1e-6, label="T3 delta_0")
    _assert_close(eac.delta_max_deg, 131.409622, rel_tol=1e-6, label="T3 delta_max")
    _assert_close(eac.delta_cr_deg, 53.248906, rel_tol=1e-6, label="T3 delta_cr")
    _assert_close(eac.area_a1, eac.area_a2, abs_tol=1e-12, label="T3 A1==A2")

    # T4: Synchronous generator EAC instability rejection + Keentel CCT cross-check
    eac_k = synchronous_generator_eac(1.55, 1.0, 1.0, 0.90, 1.20, h_sec=4.0, freq_hz=60.0)
    _assert_close(eac_k.t_cr_sec or 0.0, 0.1219, rel_tol=1e-3, label="T4 t_cr")
    bad_eac = False
    try:
        synchronous_generator_eac(1.25, 1.00, 0.80, 1.30, 1.20)
    except ValueError:
        bad_eac = True
    assert bad_eac, "T4 must reject P_m >= P_max2"

    # T5: Binary distillation Fenske-Underwood-Molokanov/Gilliland (alpha=2.5)
    fug = fenske_underwood_gilliland(2.5, 0.50, 0.95, 0.05, reflux_r=1.3 * 1.1)
    _assert_close(fug.n_min, 6.426866, rel_tol=1e-6, label="T5 N_min")
    _assert_close(fug.r_min, 1.100000, rel_tol=1e-6, label="T5 R_min")
    _assert_close(fug.x_gilliland, 0.135802, rel_tol=1e-5, label="T5 X")
    _assert_close(fug.y_gilliland, 0.518468, rel_tol=1e-5, label="T5 Y")
    _assert_close(fug.n_stages, 14.423417, rel_tol=1e-6, label="T5 N")

    # T6: Underwood sharp guard x_D <= y*(z_F) rejection
    bad_xd = False
    try:
        fenske_underwood_gilliland(2.5, 0.50, 0.70, 0.05, reflux_r=1.0)
    except ValueError:
        bad_xd = True
    assert bad_xd, "T6 must reject x_D <= y*(z_F) where R_min <= 0"

    # T7: Kremser gas absorption (A=1.4 95% recovery & A=1.0 limit)
    n_k1, rec1 = kremser_absorption_stages(1.4, 0.02, 0.001)
    _assert_close(rec1, 0.95, abs_tol=1e-12, label="T7 rec")
    _assert_close(n_k1, 5.530181, rel_tol=1e-6, label="T7 N(A=1.4)")
    n_k2, _ = kremser_absorption_stages(1.0, 0.05, 0.005)
    _assert_close(n_k2, 9.0, abs_tol=1e-12, label="T7 N(A=1.0)")

    # T8: Kremser feasible vs impossible recovery guard for A=0.8 < 1
    n_k3, _ = kremser_absorption_stages(0.8, 0.05, 0.015)
    _assert_close(n_k3, 3.923343, rel_tol=1e-6, label="T8 feasible A<1")
    bad_kr = False
    try:
        kremser_absorption_stages(0.8, 0.05, 0.0075)  # 85% > A=0.80
    except ValueError:
        bad_kr = True
    assert bad_kr, "T8 must reject impossible recovery >= A for A < 1"

    # Shared fixture for T9-T12 (arXiv:2604.14853v1)
    costs = [1.0, 2.0, 4.0, 8.0, 16.0]
    acc_mat = [
        [0.95, 0.96, 0.96, 0.96, 0.96],
        [0.60, 0.72, 0.78, 0.80, 0.81],
        [0.30, 0.44, 0.60, 0.72, 0.76],
        [0.10, 0.18, 0.34, 0.58, 0.74],
    ]

    # T9: Pairwise crossover & cheaper-budget tie-breaking + monotonicity (Thm. 1)
    assert lagrangian_oracle_select(acc_mat[1], costs, 0.12 - 1e-6) == 1  # b=2
    assert lagrangian_oracle_select(acc_mat[1], costs, 0.12) == 0         # tie -> b=1
    assert lagrangian_oracle_select(acc_mat[1], costs, 0.12 + 1e-6) == 0  # b=1
    prev_c = float("inf")
    for step in range(201):
        lam = step * 0.001
        c_bar = sum(costs[lagrangian_oracle_select(r, costs, lam)] for r in acc_mat) / 4.0
        assert c_bar <= prev_c + 1e-12, "T9 C_bar(lam) must be non-increasing"
        prev_c = c_bar

    # T10: Dual binary search at B=4.0 (Alg. 1 + Prop. 1 discretization gap)
    res4 = solve_dual_budget_binary_search(acc_mat, costs, target_budget_b=4.0)
    assert res4.alloc_costs == [1.0, 2.0, 4.0, 8.0]
    _assert_close(res4.lam_b, 0.03, rel_tol=1e-4, label="T10 lam_B")
    _assert_close(res4.avg_cost, 3.75, abs_tol=1e-12, label="T10 avg_cost")
    _assert_close(res4.avg_acc, 0.7125, abs_tol=1e-12, label="T10 avg_acc")
    _assert_close(res4.dual_upper_bound_g, 0.7200, rel_tol=1e-4, label="T10 G(lam)")
    _assert_close(res4.discretization_gap, res4.lam_b * (4.0 - 3.75), abs_tol=1e-9, label="T10 gap")

    # T11: Dual binary search at B=2.0 & B=6.0
    res2 = solve_dual_budget_binary_search(acc_mat, costs, target_budget_b=2.0)
    res6 = solve_dual_budget_binary_search(acc_mat, costs, target_budget_b=6.0)
    assert res2.alloc_costs == [1.0, 2.0, 2.0, 1.0] and res6.alloc_costs == [1.0, 4.0, 8.0, 8.0]
    _assert_close(res2.avg_acc, 0.5525, abs_tol=1e-12, label="T11 acc B=2")
    _assert_close(res6.avg_acc, 0.7575, abs_tol=1e-12, label="T11 acc B=6")

    # T12: Imitation regret & primal recovery bounds (Theorems 2 & 3)
    reg = imitation_regret_and_recovery(acc_mat, costs, 4.0, 0.03, [0, 1, 2, 0])
    _assert_close(reg.regret_lam, 0.0675, abs_tol=1e-12, label="T12 regret")
    _assert_close(reg.m_bar, 0.44, abs_tol=1e-12, label="T12 M_bar")
    assert reg.regret_lam <= reg.expected_m_err + 1e-12 <= reg.m_bar * reg.eps_err + 1e-12
    assert reg.c_hat <= reg.b_prime + 1e-12

    print("APEX-HERMES v10.188 (Wave 201) SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
