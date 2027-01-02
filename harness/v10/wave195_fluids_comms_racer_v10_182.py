#!/usr/bin/env python3
"""
APEX-HERMES v10.182 — Wave 195 Deterministic Verification Guards
================================================================
Pure Python 3 stdlib deterministic verification guards for:
  1. Internal Pipe Flow (Darcy-Weisbach, Colebrook-White vs Haaland),
     Centrifugal Pump Affinity Laws, and Joukowsky Water Hammer (SI).
  2. Digital Communications (CODATA 2022 Thermal Noise, Shannon-Hartley
     Capacity, Eb/N0 Feasibility Bound) and Friis Cascaded Noise Figure (SI).
  3. RACER (arXiv:2605.10805, ICML 2026): Distributionally Robust
     Primal-Dual Cost-Efficient Routing for LLM-as-a-Judge / Verifiers.

Zero external dependencies. Strict domain validation on all physical inputs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Physical constants (exact SI / CODATA 2022)
G_STD: float = 9.80665        # Standard gravity [m/s^2]
K_B: float = 1.380649e-23     # Exact Boltzmann constant [J/K]
T_0: float = 290.0            # IEEE standard reference noise temperature [K]


# =============================================================================
# AXIS 1: INTERNAL PIPE FLOW, PUMP AFFINITY LAWS & JOUKOWSKY WATER HAMMER
# =============================================================================

def fluid_darcy_weisbach_colebrook(
    D: float,
    L: float,
    V: float,
    nu: float,
    eps: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> Dict[str, Any]:
    """Compute Darcy-Weisbach friction factor (Colebrook-White vs Haaland) and head loss (SI).

    Parameters:
        D: Pipe inner diameter [m] (> 0)
        L: Pipe length [m] (>= 0)
        V: Mean flow velocity [m/s] (>= 0)
        nu: Kinematic viscosity [m^2/s] (> 0)
        eps: Absolute wall roughness [m] (>= 0)
        tol: Fixed-point convergence tolerance on 1/sqrt(f) (> 0)
        max_iter: Maximum Colebrook-White iterations (>= 1)
    """
    if D <= 0.0:
        raise ValueError(f"Pipe diameter D must be > 0, got {D}")
    if L < 0.0:
        raise ValueError(f"Pipe length L must be >= 0, got {L}")
    if V < 0.0:
        raise ValueError(f"Flow velocity V must be >= 0, got {V}")
    if nu <= 0.0:
        raise ValueError(f"Kinematic viscosity nu must be > 0, got {nu}")
    if eps < 0.0:
        raise ValueError(f"Wall roughness eps must be >= 0, got {eps}")
    if tol <= 0.0 or max_iter < 1:
        raise ValueError("tol must be > 0 and max_iter >= 1")

    Re = V * D / nu
    rel_rough = eps / D
    warning: Optional[str] = None
    iterations = 0

    if Re == 0.0:
        return {
            "Re": 0.0,
            "rel_roughness": rel_rough,
            "regime": "stagnant",
            "f_haaland": 0.0,
            "f_colebrook": 0.0,
            "rel_diff_pct": 0.0,
            "h_f_haaland_m": 0.0,
            "h_f_colebrook_m": 0.0,
            "iterations": 0,
            "warning": None,
        }

    if Re < 2300.0:
        regime = "laminar"
        f_cw = 64.0 / Re
        f_haaland = f_cw
    else:
        regime = "transitional" if Re < 4000.0 else "turbulent"
        if regime == "transitional":
            warning = (
                f"Transitional flow regime (Re={Re:.1f} in [2300, 4000)): "
                "Darcy friction factor is physically uncertain."
            )
        inv_sqrt_h = -1.8 * math.log10(((rel_rough / 3.7) ** 1.11) + 6.9 / Re)
        if inv_sqrt_h <= 0.0:
            raise ValueError("Invalid Haaland seed: 1/sqrt(f) <= 0")
        f_haaland = 1.0 / (inv_sqrt_h * inv_sqrt_h)

        # Colebrook-White fixed-point iteration seeded by Haaland
        x = inv_sqrt_h
        for iterations in range(1, max_iter + 1):
            arg = rel_rough / 3.7 + 2.51 * x / Re
            x_next = -2.0 * math.log10(arg)
            if abs(x_next - x) < tol:
                x = x_next
                break
            x = x_next
        f_cw = 1.0 / (x * x)

    dyn_head = (V * V) / (2.0 * G_STD)
    h_f_haaland = f_haaland * (L / D) * dyn_head
    h_f_cw = f_cw * (L / D) * dyn_head
    rel_diff_pct = 100.0 * (f_haaland - f_cw) / f_cw

    return {
        "Re": Re,
        "rel_roughness": rel_rough,
        "regime": regime,
        "f_haaland": f_haaland,
        "f_colebrook": f_cw,
        "rel_diff_pct": rel_diff_pct,
        "h_f_haaland_m": h_f_haaland,
        "h_f_colebrook_m": h_f_cw,
        "iterations": iterations,
        "warning": warning,
    }


def fluid_pump_affinity(
    Q1: float,
    H1: float,
    P1: float,
    N1: float,
    N2: float,
    D1: float = 1.0,
    D2: Optional[float] = None,
) -> Dict[str, float]:
    """Centrifugal pump affinity laws for geometrically similar impellers (SI).

    Q2 / Q1 = (N2 / N1) * (D2 / D1)^3
    H2 / H1 = (N2 / N1)^2 * (D2 / D1)^2
    P2 / P1 = (N2 / N1)^3 * (D2 / D1)^5
    """
    if D2 is None:
        D2 = D1
    if N1 <= 0.0 or N2 <= 0.0:
        raise ValueError("Rotational speeds N1 and N2 must be > 0")
    if D1 <= 0.0 or D2 <= 0.0:
        raise ValueError("Impeller diameters D1 and D2 must be > 0")
    if Q1 < 0.0 or H1 < 0.0 or P1 < 0.0:
        raise ValueError("Baseline Q1, H1, P1 must be >= 0")

    nr = N2 / N1
    dr = D2 / D1
    Q2 = Q1 * nr * (dr ** 3)
    H2 = H1 * (nr ** 2) * (dr ** 2)
    P2 = P1 * (nr ** 3) * (dr ** 5)

    return {
        "speed_ratio": nr,
        "diameter_ratio": dr,
        "Q2": Q2,
        "H2": H2,
        "P2": P2,
    }


def fluid_joukowsky_water_hammer(
    rho: float,
    K: float,
    E: float,
    D: float,
    e: float,
    L: float,
    delta_V: float,
    t_c: float,
    c1: float = 1.0,
) -> Dict[str, Any]:
    """Compute water hammer wave speed, critical closure time, and Joukowsky surge (SI).

    a = sqrt((K / rho) / (1 + (K / E) * (D / e) * c1))
    T_crit = 2 * L / a
    Rapid closure (t_c <= T_crit): dP = rho * a * dV
    Slow closure (t_c > T_crit):   dP_linear = rho * a * dV * (T_crit / t_c)  (Michaud)
    """
    if rho <= 0.0 or K <= 0.0 or E <= 0.0:
        raise ValueError("rho, K, and E must be > 0")
    if D <= 0.0 or e <= 0.0 or L <= 0.0:
        raise ValueError("D, e, and L must be > 0")
    if delta_V < 0.0 or t_c <= 0.0 or c1 < 0.0:
        raise ValueError("delta_V >= 0, t_c > 0, and c1 >= 0 required")

    a_rigid = math.sqrt(K / rho)
    a = math.sqrt((K / rho) / (1.0 + (K / E) * (D / e) * c1))
    T_crit = 2.0 * L / a
    delta_P_max = rho * a * delta_V
    delta_H_max = a * delta_V / G_STD

    if t_c <= T_crit:
        closure_regime = "rapid"
        delta_P_eff = delta_P_max
        delta_H_eff = delta_H_max
    else:
        closure_regime = "slow"
        factor = T_crit / t_c
        delta_P_eff = delta_P_max * factor
        delta_H_eff = delta_H_max * factor

    return {
        "a_rigid_m_s": a_rigid,
        "a_m_s": a,
        "T_crit_s": T_crit,
        "closure_regime": closure_regime,
        "delta_P_max_Pa": delta_P_max,
        "delta_H_max_m": delta_H_max,
        "delta_P_eff_Pa": delta_P_eff,
        "delta_H_eff_m": delta_H_eff,
    }


# =============================================================================
# AXIS 2: DIGITAL COMMUNICATIONS (NOISE, SHANNON-HARTLEY, Eb/N0) & FRIIS NF
# =============================================================================

def comms_thermal_noise(B: float, T: float = T_0) -> Dict[str, float]:
    """Compute thermal noise PSD N0 = k_B * T and total noise power N = k_B * T * B (SI)."""
    if B <= 0.0 or T <= 0.0:
        raise ValueError("Bandwidth B and temperature T must be > 0")
    N0_W_Hz = K_B * T
    N0_dBm_Hz = 10.0 * math.log10(N0_W_Hz / 1e-3)
    N_W = N0_W_Hz * B
    N_dBm = 10.0 * math.log10(N_W / 1e-3)
    return {
        "N0_W_per_Hz": N0_W_Hz,
        "N0_dBm_per_Hz": N0_dBm_Hz,
        "N_W": N_W,
        "N_dBm": N_dBm,
    }


def comms_shannon_hartley(
    B: float,
    snr_db: Optional[float] = None,
    snr_lin: Optional[float] = None,
) -> Dict[str, float]:
    """Compute AWGN Shannon-Hartley capacity C = B * log2(1 + SNR), eta_cap, and Eb/N0_min."""
    if B <= 0.0:
        raise ValueError(f"Bandwidth B must be > 0, got {B}")
    if (snr_db is None) == (snr_lin is None):
        raise ValueError("Provide exactly one of snr_db or snr_lin")

    if snr_db is not None:
        snr_l = 10.0 ** (snr_db / 10.0)
        snr_d = float(snr_db)
    else:
        assert snr_lin is not None
        if snr_lin < 0.0:
            raise ValueError(f"Linear SNR must be >= 0, got {snr_lin}")
        snr_l = float(snr_lin)
        snr_d = 10.0 * math.log10(snr_l) if snr_l > 0.0 else float("-inf")

    C_bps = B * math.log2(1.0 + snr_l)
    eta_cap = C_bps / B
    if eta_cap > 0.0:
        ebn0_min_lin = (2.0 ** eta_cap - 1.0) / eta_cap
    else:
        ebn0_min_lin = math.log(2.0)
    ebn0_min_db = 10.0 * math.log10(ebn0_min_lin)

    return {
        "B_Hz": B,
        "snr_lin": snr_l,
        "snr_db": snr_d,
        "C_bps": C_bps,
        "eta_cap_bps_Hz": eta_cap,
        "ebn0_min_lin": ebn0_min_lin,
        "ebn0_min_db": ebn0_min_db,
    }


def comms_ebn0_feasibility(eta: float, ebn0_db: float) -> Dict[str, Any]:
    """Check whether (eta = R_b/B, Eb/N0) satisfies the Shannon AWGN bound (2^eta - 1) / eta."""
    if eta <= 0.0:
        raise ValueError(f"Spectral efficiency eta must be > 0, got {eta}")
    ebn0_lin = 10.0 ** (ebn0_db / 10.0)
    ebn0_min_lin = (2.0 ** eta - 1.0) / eta
    ebn0_min_db = 10.0 * math.log10(ebn0_min_lin)
    snr_lin = ebn0_lin * eta
    snr_db = 10.0 * math.log10(snr_lin)
    shannon_limit_db = 10.0 * math.log10(math.log(2.0))
    feasible = ebn0_lin >= ebn0_min_lin - 1e-12
    return {
        "eta": eta,
        "ebn0_db": ebn0_db,
        "ebn0_lin": ebn0_lin,
        "ebn0_min_lin": ebn0_min_lin,
        "ebn0_min_db": ebn0_min_db,
        "snr_lin": snr_lin,
        "snr_db": snr_db,
        "shannon_ultimate_limit_db": shannon_limit_db,
        "feasible": feasible,
        "margin_db": ebn0_db - ebn0_min_db,
    }


def comms_friis_noise_cascade(
    stages: Sequence[Tuple[float, float]],
    T0: float = T_0,
) -> Dict[str, Any]:
    """Compute Friis cascaded noise factor F_tot, NF_tot [dB], T_e [K], and total gain [dB].

    stages: sequence of (nf_db, gain_db) tuples in signal-chain order.
    """
    if not stages:
        raise ValueError("stages must be a non-empty sequence of (nf_db, gain_db)")
    if T0 <= 0.0:
        raise ValueError("Reference temperature T0 must be > 0")

    F_tot = 0.0
    cum_gain_lin = 1.0
    total_gain_db = 0.0
    contributions: List[float] = []

    for idx, (nf_db, gain_db) in enumerate(stages):
        if nf_db < 0.0:
            raise ValueError(f"Stage {idx} noise figure must be >= 0 dB, got {nf_db}")
        F_k = 10.0 ** (nf_db / 10.0)
        G_k = 10.0 ** (gain_db / 10.0)
        if idx == 0:
            contrib = F_k
        else:
            contrib = (F_k - 1.0) / cum_gain_lin
        F_tot += contrib
        contributions.append(contrib)
        cum_gain_lin *= G_k
        total_gain_db += gain_db

    NF_tot_db = 10.0 * math.log10(F_tot)
    Te_K = T0 * (F_tot - 1.0)

    return {
        "F_tot": F_tot,
        "NF_tot_db": NF_tot_db,
        "Te_K": Te_K,
        "G_tot_db": total_gain_db,
        "G_tot_lin": cum_gain_lin,
        "stage_F_contributions": contributions,
    }


# =============================================================================
# AXIS 3: RACER (arXiv:2605.10805, ICML 2026) — DRO PRIMAL-DUAL ROUTING
# =============================================================================

def _softmax_stable(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def racer_kl_worst_case_weights(
    rewards: Sequence[float],
    costs: Sequence[float],
    tau: float,
) -> Dict[str, Any]:
    """Compute RACER Theorem 1 KL worst-case distributions under_rho, over_rho, and w1, w2.

    under_rho(i) proportional to exp((r_bar - r_i) / tau)
    over_rho(i)  proportional to exp((c_i - c_bar) / tau)
    w1(i) = n * under_rho(i),  w2(i) = n * over_rho(i)
    """
    n = len(rewards)
    if n == 0 or len(costs) != n:
        raise ValueError("rewards and costs must be non-empty sequences of equal length")
    if tau <= 0.0:
        raise ValueError(f"KL temperature tau must be > 0, got {tau}")

    r_bar = sum(rewards) / n
    c_bar = sum(costs) / n
    under_rho = _softmax_stable([(r_bar - r) / tau for r in rewards])
    over_rho = _softmax_stable([(c - c_bar) / tau for c in costs])
    w1 = [n * p for p in under_rho]
    w2 = [n * p for p in over_rho]
    R_worst = sum(p * r for p, r in zip(under_rho, rewards))
    C_worst = sum(p * c for p, c in zip(over_rho, costs))

    return {
        "r_bar": r_bar,
        "c_bar": c_bar,
        "under_rho": under_rho,
        "over_rho": over_rho,
        "w1": w1,
        "w2": w2,
        "R_worst": R_worst,
        "C_worst": C_worst,
    }


def racer_primal_dual_step(
    items: Sequence[Tuple[float, float, float, float]],
    lam: float,
    beta: float,
    tau: float,
    C_budget: float,
    eta: float,
    pi_prev_1: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Execute one RACER closed-form primal-dual routing step over a batch of items.

    Each item is (r0, r1, c0, c1):
      - a=0: fast / cheap judge (reward r0, cost c0)
      - a=1: strong / reasoning judge (reward r1, cost c1)
    pi_prev_1: optional prior P(a=1|z_i) used to evaluate expected r_i, c_i for
      worst-case KL weights (defaults to uniform 0.5).
    """
    n = len(items)
    if n == 0:
        raise ValueError("items must be non-empty")
    if lam < 0.0:
        raise ValueError(f"Dual multiplier lam must be >= 0, got {lam}")
    if beta <= 0.0 or tau <= 0.0 or eta <= 0.0:
        raise ValueError("beta, tau, and eta must be > 0")
    if pi_prev_1 is None:
        p1_prev = [0.5] * n
    else:
        if len(pi_prev_1) != n:
            raise ValueError("pi_prev_1 length must match items")
        p1_prev = list(pi_prev_1)

    exp_r = [(1.0 - p) * it[0] + p * it[1] for p, it in zip(p1_prev, items)]
    exp_c = [(1.0 - p) * it[2] + p * it[3] for p, it in zip(p1_prev, items)]
    wc = racer_kl_worst_case_weights(exp_r, exp_c, tau)
    w1 = wc["w1"]
    w2 = wc["w2"]
    over_rho = wc["over_rho"]

    pi_next_1: List[float] = []
    for i, (r0, r1, c0, c1) in enumerate(items):
        logit0 = (w1[i] * r0 - lam * w2[i] * c0) / beta
        logit1 = (w1[i] * r1 - lam * w2[i] * c1) / beta
        probs = _softmax_stable([logit0, logit1])
        pi_next_1.append(probs[1])

    # Expected cost under worst-case distribution over_rho and updated policy pi_{t+1}
    expected_worst_cost = sum(
        over_rho[i] * ((1.0 - pi_next_1[i]) * items[i][2] + pi_next_1[i] * items[i][3])
        for i in range(n)
    )
    lam_next = max(0.0, lam + eta * (expected_worst_cost - C_budget - beta * lam))

    return {
        "pi_next_1": pi_next_1,
        "w1": w1,
        "w2": w2,
        "over_rho": over_rho,
        "expected_worst_cost": expected_worst_cost,
        "lam_next": lam_next,
    }


def racer_convergence_bound(
    M: float,
    K: float,
    beta: float,
    delta_lam0: float,
    t: int,
) -> Dict[str, float]:
    """Compute RACER Theorem 3 linear convergence upper bound on KL(pi_t || pi*).

    KL(pi_t || pi*) <= (M^2 * K^2 / (2 * beta^2)) * gamma^(2*t) * (lam_0 - lam*)^2
    where gamma = (M^2 * K^2) / (M^2 * K^2 + 2 * beta^2) < 1.
    """
    if M <= 0.0 or K <= 0.0 or beta <= 0.0:
        raise ValueError("M, K, and beta must be > 0")
    if t < 0:
        raise ValueError(f"Iteration t must be >= 0, got {t}")

    mk2 = (M * K) ** 2
    two_b2 = 2.0 * (beta ** 2)
    coeff = mk2 / two_b2
    gamma = mk2 / (mk2 + two_b2)
    kl_bound = coeff * (gamma ** (2 * t)) * (delta_lam0 ** 2)

    return {
        "coeff": coeff,
        "gamma": gamma,
        "kl_bound": kl_bound,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12)
# =============================================================================

def run_selftests() -> None:
    # 1. Turbulent steel pipe: Colebrook-White vs Haaland
    r1 = fluid_darcy_weisbach_colebrook(D=0.20, L=500.0, V=2.5, nu=1.004e-6, eps=0.045e-3)
    assert r1["regime"] == "turbulent" and r1["warning"] is None
    assert abs(r1["Re"] - 498007.968127) < 1e-3
    assert abs(r1["f_haaland"] - 0.0155235978) < 1e-9
    assert abs(r1["f_colebrook"] - 0.0156616538) < 1e-9
    assert abs(r1["h_f_haaland_m"] - 12.366925) < 1e-5
    assert abs(r1["h_f_colebrook_m"] - 12.476908) < 1e-5
    assert abs(r1["rel_diff_pct"] - (-0.881491)) < 1e-4

    # 2. Laminar oil pipe & transitional warning guard
    r2 = fluid_darcy_weisbach_colebrook(D=0.05, L=100.0, V=1.2, nu=1e-4, eps=0.0)
    assert r2["regime"] == "laminar" and abs(r2["Re"] - 600.0) < 1e-9
    assert abs(r2["f_colebrook"] - 64.0 / 600.0) < 1e-12
    assert abs(r2["h_f_colebrook_m"] - 15.662841) < 1e-5
    r2_tr = fluid_darcy_weisbach_colebrook(D=0.05, L=10.0, V=0.06, nu=1e-6, eps=0.0)
    assert r2_tr["regime"] == "transitional" and r2_tr["warning"] is not None

    # 3. Centrifugal pump affinity laws (speed-only & combined geometric)
    p3a = fluid_pump_affinity(Q1=0.08, H1=40.0, P1=42000.0, N1=1450.0, N2=1750.0)
    assert abs(p3a["Q2"] - 0.096551724) < 1e-6
    assert abs(p3a["H2"] - 58.263971) < 1e-5
    assert abs(p3a["P2"] - 73834.52) < 1e-2
    p3b = fluid_pump_affinity(
        Q1=0.08, H1=40.0, P1=42000.0, N1=1450.0, N2=1750.0, D1=0.30, D2=0.27
    )
    assert abs(p3b["Q2"] - 0.070386207) < 1e-6
    assert abs(p3b["H2"] - 47.193817) < 1e-5
    assert abs(p3b["P2"] - 43598.54) < 1e-2

    # 4. Joukowsky water hammer: rapid (unrestrained & anchored) vs slow closure
    w4_rapid = fluid_joukowsky_water_hammer(
        rho=998.2, K=2.18e9, E=2e11, D=0.50, e=0.008, L=1200.0, delta_V=2.0, t_c=1.5, c1=1.0
    )
    assert abs(w4_rapid["a_rigid_m_s"] - 1477.813) < 1e-2
    assert abs(w4_rapid["a_m_s"] - 1139.734) < 1e-2
    assert abs(w4_rapid["T_crit_s"] - 2.1058) < 1e-3
    assert w4_rapid["closure_regime"] == "rapid"
    assert abs(w4_rapid["delta_P_max_Pa"] - 2275364.0) < 5.0
    assert abs(w4_rapid["delta_H_max_m"] - 232.4409) < 1e-3

    w4_anch = fluid_joukowsky_water_hammer(
        rho=998.2, K=2.18e9, E=2e11, D=0.50, e=0.008, L=1200.0, delta_V=2.0, t_c=1.5, c1=0.91
    )
    assert abs(w4_anch["a_m_s"] - 1161.102) < 1e-2
    assert abs(w4_anch["delta_P_max_Pa"] - 2318023.8) < 5.0

    w4_slow = fluid_joukowsky_water_hammer(
        rho=998.2, K=2.18e9, E=2e11, D=0.50, e=0.008, L=1200.0, delta_V=2.0, t_c=5.0, c1=1.0
    )
    assert w4_slow["closure_regime"] == "slow"
    assert abs(w4_slow["delta_P_eff_Pa"] - 958272.0) < 5.0

    # 5. Thermal noise at T0 = 290 K (CODATA 2022 exact k_B)
    n5_1m = comms_thermal_noise(B=1e6, T=290.0)
    n5_20m = comms_thermal_noise(B=20e6, T=290.0)
    assert abs(n5_1m["N0_dBm_per_Hz"] - (-173.975187)) < 1e-5
    assert abs(n5_1m["N_dBm"] - (-113.975187)) < 1e-5
    assert abs(n5_20m["N_dBm"] - (-100.964887)) < 1e-5

    # 6. Shannon-Hartley AWGN capacity
    s6 = comms_shannon_hartley(B=10e6, snr_db=10.0)
    assert abs(s6["C_bps"] - 34594316.186373) < 1e-3
    assert abs(s6["eta_cap_bps_Hz"] - 3.459432) < 1e-5
    assert abs(s6["ebn0_min_db"] - 4.609952) < 1e-5

    # 7. Eb/N0 feasibility guard (infeasible vs feasible at eta = 2.0)
    e7_bad = comms_ebn0_feasibility(eta=2.0, ebn0_db=1.0)
    e7_ok = comms_ebn0_feasibility(eta=2.0, ebn0_db=2.0)
    assert abs(e7_bad["ebn0_min_lin"] - 1.5) < 1e-12
    assert abs(e7_bad["ebn0_min_db"] - 1.760913) < 1e-5
    assert e7_bad["feasible"] is False and abs(e7_bad["snr_db"] - 4.010300) < 1e-5
    assert e7_ok["feasible"] is True and abs(e7_ok["snr_db"] - 5.010300) < 1e-5
    assert abs(e7_ok["shannon_ultimate_limit_db"] - (-1.591745)) < 1e-5

    # 8. Friis 3-stage RF receiver noise cascade
    f8 = comms_friis_noise_cascade([(1.5, 20.0), (8.0, -6.0), (4.0, 30.0)], T0=290.0)
    assert abs(f8["F_tot"] - 1.525823) < 1e-5
    assert abs(f8["NF_tot_db"] - 1.835040) < 1e-5
    assert abs(f8["Te_K"] - 152.488543) < 1e-4
    assert abs(f8["G_tot_db"] - 44.0) < 1e-9

    # 9. RACER Theorem 1 KL worst-case weights
    wc9 = racer_kl_worst_case_weights(rewards=[1.0, 0.8, 0.4, 0.2], costs=[1.0, 2.0, 3.0, 5.0], tau=1.0)
    assert abs(wc9["R_worst"] - 0.502639) < 1e-5 and wc9["R_worst"] <= wc9["r_bar"]
    assert abs(wc9["C_worst"] - 4.590096) < 1e-5 and wc9["C_worst"] >= wc9["c_bar"]
    assert abs(sum(wc9["under_rho"]) - 1.0) < 1e-12
    assert abs(sum(wc9["over_rho"]) - 1.0) < 1e-12
    expected_w1 = [0.638054, 0.779321, 1.162610, 1.420015]
    expected_w2 = [0.060878, 0.165483, 0.449829, 3.323811]
    for a, b in zip(wc9["w1"], expected_w1):
        assert abs(a - b) < 1e-5
    for a, b in zip(wc9["w2"], expected_w2):
        assert abs(a - b) < 1e-5

    # 10. RACER primal-dual routing step & dual monotonicity
    batch10 = [
        (0.90, 0.85, 1.0, 4.0),
        (0.50, 0.95, 1.0, 4.0),
        (0.70, 0.90, 1.0, 3.0),
        (0.80, 0.82, 1.0, 5.0),
    ]
    step10 = racer_primal_dual_step(batch10, lam=0.25, beta=0.5, tau=1.0, C_budget=2.0, eta=0.2)
    # Check exact benchmark values
    assert abs(step10["pi_next_1"][0] - 0.181994) < 1e-5
    assert abs(step10["pi_next_1"][1] - 0.392009) < 1e-5
    assert abs(step10["pi_next_1"][2] - 0.457673) < 1e-5
    assert abs(step10["pi_next_1"][3] - 0.044788) < 1e-5
    assert abs(step10["expected_worst_cost"] - 1.604562) < 1e-5
    assert abs(step10["lam_next"] - 0.145912) < 1e-5

    # Higher dual price lam strictly suppresses expensive reasoning route a=1
    lo_lam = racer_primal_dual_step(batch10, lam=0.05, beta=0.5, tau=1.0, C_budget=2.0, eta=0.2)
    hi_lam = racer_primal_dual_step(batch10, lam=0.50, beta=0.5, tau=1.0, C_budget=2.0, eta=0.2)
    assert abs(lo_lam["pi_next_1"][1] - 0.665776) < 1e-5
    assert abs(hi_lam["pi_next_1"][1] - 0.136002) < 1e-5
    assert lo_lam["pi_next_1"][1] > hi_lam["pi_next_1"][1]

    # 11. RACER Theorem 3 linear convergence bound
    cb0 = racer_convergence_bound(M=5.0, K=2.0, beta=2.0, delta_lam0=1.5, t=0)
    cb10 = racer_convergence_bound(M=5.0, K=2.0, beta=2.0, delta_lam0=1.5, t=10)
    assert abs(cb0["coeff"] - 12.5) < 1e-12
    assert abs(cb0["gamma"] - 0.925925925926) < 1e-9
    assert abs(cb0["kl_bound"] - 28.125) < 1e-12
    assert abs(cb10["kl_bound"] - 6.03416833) < 1e-6

    # 12. Domain guards reject invalid physical & optimization inputs
    invalid_calls = [
        lambda: fluid_darcy_weisbach_colebrook(D=-0.1, L=10.0, V=1.0, nu=1e-6),
        lambda: fluid_pump_affinity(Q1=0.1, H1=10.0, P1=1000.0, N1=0.0, N2=1500.0),
        lambda: fluid_joukowsky_water_hammer(998.2, 2.18e9, 2e11, 0.5, 0.0, 100.0, 1.0, 1.0),
        lambda: comms_friis_noise_cascade([(-1.0, 10.0)]),
        lambda: comms_ebn0_feasibility(eta=0.0, ebn0_db=2.0),
        lambda: racer_kl_worst_case_weights([1.0], [1.0], tau=0.0),
    ]
    for fn in invalid_calls:
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError for invalid domain input"

    print("WAVE195_FLUIDS_COMMS_RACER_V10_182: 12/12 SELFTESTS PASSED")


if __name__ == "__main__":
    run_selftests()
