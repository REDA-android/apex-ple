#!/usr/bin/env python3
"""
APEX-HERMES v10.183 — Wave 196 Deterministic Verification Guards
================================================================
Pure Python 3 stdlib deterministic verification guards for:
  1. Compressible Gas Dynamics (SI): Isentropic flow & Area-Mach inversion
     (subsonic/supersonic), Normal Shock Rankine-Hugoniot & Rayleigh Pitot
     tube formula, and Choked C-D Nozzle maximum mass flow rate.
  2. Classical Control Systems (SI): Routh-Hurwitz stability array (with
     zero-in-first-column epsilon method & all-zero-row auxiliary polynomial),
     2nd-order underdamped step response metrics, and Open-Loop Frequency
     Response L(j*omega) Gain/Phase Margins with optional pure time delay.
  3. Conformal Thinking (arXiv:2602.03814, ICML 2026): Dual-threshold
     early-exit policy with dynamic sigmoid lower threshold, predictive/
     efficiency losses, and finite-sample Hoeffding UCB calibration (Alg. 1).

Zero external dependencies. Strict domain validation on all inputs.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# AXIS 1: COMPRESSIBLE GAS DYNAMICS (SI — CALORICALLY PERFECT GAS)
# =============================================================================

def gas_isentropic_flow(M: float, gamma: float = 1.4) -> Dict[str, float]:
    """Compute isentropic stagnation ratios T0/T, P0/P, rho0/rho, and A/A*(M)."""
    if gamma <= 1.0:
        raise ValueError(f"Specific heat ratio gamma must be > 1, got {gamma}")
    if M < 0.0:
        raise ValueError(f"Mach number M must be >= 0, got {M}")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    tau = 1.0 + 0.5 * gm1 * M * M
    T0_T = tau
    P0_P = tau ** (gamma / gm1)
    rho0_rho = tau ** (1.0 / gm1)
    if M == 0.0:
        A_Astar = float("inf")
    else:
        A_Astar = (1.0 / M) * ((2.0 / gp1) * tau) ** (gp1 / (2.0 * gm1))

    return {
        "M": M,
        "gamma": gamma,
        "T0_over_T": T0_T,
        "P0_over_P": P0_P,
        "rho0_over_rho": rho0_rho,
        "A_over_Astar": A_Astar,
    }


def gas_area_mach_invert(
    A_over_Astar: float,
    gamma: float = 1.4,
    tol: float = 1e-14,
) -> Dict[str, float]:
    """Invert A/A*(M) >= 1 to find both subsonic (0 < M <= 1) and supersonic (M >= 1) Mach numbers."""
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")
    if A_over_Astar < 1.0:
        raise ValueError(f"Area ratio A/A* must be >= 1, got {A_over_Astar}")
    if abs(A_over_Astar - 1.0) <= 1e-15:
        return {"M_subsonic": 1.0, "M_supersonic": 1.0}

    def f(M: float) -> float:
        return gas_isentropic_flow(M, gamma)["A_over_Astar"] - A_over_Astar

    # Subsonic branch: strictly decreasing on (0, 1)
    lo, hi = 1e-12, 1.0 - 1e-12
    while f(lo) < 0.0:
        lo *= 0.1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    M_sub = 0.5 * (lo + hi)

    # Supersonic branch: strictly increasing on (1, inf)
    lo_s, hi_s = 1.0 + 1e-12, 2.0
    while f(hi_s) < 0.0:
        hi_s *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo_s + hi_s)
        if f(mid) < 0.0:
            lo_s = mid
        else:
            hi_s = mid
        if hi_s - lo_s < tol:
            break
    M_sup = 0.5 * (lo_s + hi_s)

    return {"M_subsonic": M_sub, "M_supersonic": M_sup}


def gas_normal_shock(M1: float, gamma: float = 1.4) -> Dict[str, float]:
    """Compute Rankine-Hugoniot normal shock ratios and Rayleigh Pitot ratio P02/P1 (M1 > 1)."""
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")
    if M1 <= 1.0:
        raise ValueError(f"Upstream Mach M1 must be > 1 for a physical normal shock, got {M1}")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    M1_sq = M1 * M1

    M2_sq = (gm1 * M1_sq + 2.0) / (2.0 * gamma * M1_sq - gm1)
    M2 = math.sqrt(M2_sq)
    P2_P1 = (2.0 * gamma * M1_sq - gm1) / gp1
    rho2_rho1 = (gp1 * M1_sq) / (2.0 + gm1 * M1_sq)
    T2_T1 = P2_P1 / rho2_rho1
    P02_P01 = (
        ((gp1 * M1_sq) / (gm1 * M1_sq + 2.0)) ** (gamma / gm1)
        * (gp1 / (2.0 * gamma * M1_sq - gm1)) ** (1.0 / gm1)
    )
    delta_s_over_R = -math.log(P02_P01)

    # Rayleigh Pitot tube formula: P02 / P1
    P02_P1 = (
        (((gp1 * gp1 * M1_sq) / (4.0 * gamma * M1_sq - 2.0 * gm1)) ** (gamma / gm1))
        * ((1.0 - gamma + 2.0 * gamma * M1_sq) / gp1)
    )

    return {
        "M1": M1,
        "M2": M2,
        "P2_over_P1": P2_P1,
        "rho2_over_rho1": rho2_rho1,
        "T2_over_T1": T2_T1,
        "P02_over_P01": P02_P01,
        "delta_s_over_R": delta_s_over_R,
        "P02_over_P1_rayleigh": P02_P1,
    }


def gas_choked_nozzle_mdot(
    P0: float,
    T0: float,
    A_throat: float,
    gamma: float = 1.4,
    R: float = 287.05,
) -> Dict[str, float]:
    """Compute choked converging-diverging nozzle maximum mass flow rate m_dot_max (SI)."""
    if P0 <= 0.0 or T0 <= 0.0 or A_throat <= 0.0 or R <= 0.0:
        raise ValueError("P0, T0, A_throat, and R must be > 0")
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    crit = 2.0 / gp1
    T_star = T0 * crit
    P_star = P0 * (crit ** (gamma / gm1))
    rho_star = P_star / (R * T_star)
    a_star = math.sqrt(gamma * R * T_star)
    m_dot_max = (
        (A_throat * P0 / math.sqrt(T0))
        * math.sqrt(gamma / R)
        * (crit ** (gp1 / (2.0 * gm1)))
    )

    return {
        "m_dot_max_kg_s": m_dot_max,
        "T_star_K": T_star,
        "P_star_Pa": P_star,
        "rho_star_kg_m3": rho_star,
        "a_star_m_s": a_star,
    }


# =============================================================================
# AXIS 2: CLASSICAL CONTROL SYSTEMS STABILITY & FREQUENCY/TIME-DOMAIN GUARDS
# =============================================================================

def ctrl_routh_hurwitz(
    coeffs: Sequence[float],
    eps: float = 1e-9,
    zero_tol: float = 1e-12,
) -> Dict[str, Any]:
    """Construct exact Routh-Hurwitz array with epsilon and all-zero-row auxiliary polynomial guards.

    coeffs: [a_n, a_{n-1}, ..., a_0] for P(s) = a_n s^n + ... + a_0 (a_n != 0).
    """
    c = [float(x) for x in coeffs]
    while len(c) > 1 and abs(c[0]) <= zero_tol:
        c.pop(0)
    if len(c) < 2:
        raise ValueError("Polynomial must have degree >= 1 with non-zero leading coefficient")
    if c[0] < 0.0:
        c = [-x for x in c]

    n = len(c) - 1
    ncols = (n + 2) // 2

    def pad(row: List[float]) -> List[float]:
        return row + [0.0] * (ncols - len(row))

    rows: List[List[float]] = [pad(c[0::2]), pad(c[1::2])]
    events: List[str] = []
    has_all_zero_row = False
    has_zero_first_col = False

    for i in range(2, n + 1):
        prev2 = rows[i - 2]
        prev1 = rows[i - 1]
        pivot = prev1[0]
        if abs(pivot) <= zero_tol:
            pivot = eps
            has_zero_first_col = True
            events.append(f"s^{n - (i - 1)}: zero-in-first-col replaced by eps={eps}")

        new_row = [0.0] * ncols
        for j in range(ncols - 1):
            new_row[j] = (pivot * prev2[j + 1] - prev2[0] * prev1[j + 1]) / pivot

        if all(abs(v) <= zero_tol for v in new_row):
            # All-zero row: differentiate auxiliary polynomial formed by prev1 (degree d = n - (i - 1))
            has_all_zero_row = True
            aux_deg = n - (i - 1)
            for j in range(ncols):
                power = aux_deg - 2 * j
                if power > 0:
                    new_row[j] = prev1[j] * power
                else:
                    new_row[j] = 0.0
            events.append(f"s^{n - i}: all-zero-row replaced by auxiliary dA/ds (deg {aux_deg})")
        elif abs(new_row[0]) <= zero_tol and any(abs(v) > zero_tol for v in new_row[1:]):
            new_row[0] = eps
            has_zero_first_col = True
            events.append(f"s^{n - i}: zero-in-first-col replaced by eps={eps}")

        rows.append(new_row)

    first_col = [r[0] for r in rows]
    signs = [1 if v > zero_tol else (-1 if v < -zero_tol else 0) for v in first_col]
    nonzero_signs = [s for s in signs if s != 0]
    rhp_poles = sum(1 for a, b in zip(nonzero_signs, nonzero_signs[1:]) if a != b)

    zero_origin = abs(c[-1]) <= zero_tol
    strictly_stable = (rhp_poles == 0) and (not has_all_zero_row) and (not zero_origin) and (not has_zero_first_col)

    return {
        "degree": n,
        "first_column": first_col,
        "rhp_poles": rhp_poles,
        "strictly_stable": strictly_stable,
        "has_all_zero_row": has_all_zero_row,
        "has_zero_first_col": has_zero_first_col,
        "events": events,
    }


def ctrl_second_order_step(omega_n: float, zeta: float, K: float = 1.0) -> Dict[str, float]:
    """Compute exact 2nd-order underdamped step response metrics for 0 < zeta < 1, omega_n > 0."""
    if omega_n <= 0.0:
        raise ValueError(f"Natural frequency omega_n must be > 0, got {omega_n}")
    if not (0.0 < zeta < 1.0):
        raise ValueError(f"Underdamped damping ratio zeta must satisfy 0 < zeta < 1, got {zeta}")
    if K == 0.0:
        raise ValueError("DC gain K must be non-zero")

    sqrt_term = math.sqrt(1.0 - zeta * zeta)
    omega_d = omega_n * sqrt_term
    phi_rad = math.acos(zeta)
    t_p = math.pi / omega_d
    M_p_pct = 100.0 * math.exp(-math.pi * zeta / sqrt_term)
    y_max = K * (1.0 + M_p_pct / 100.0)
    t_s2 = 4.0 / (zeta * omega_n)
    t_s5 = 3.0 / (zeta * omega_n)

    return {
        "dc_gain": K,
        "omega_d_rad_s": omega_d,
        "phi_rad": phi_rad,
        "t_p_s": t_p,
        "M_p_pct": M_p_pct,
        "y_max": y_max,
        "t_s2_s": t_s2,
        "t_s5_s": t_s5,
    }


def ctrl_frequency_margins(
    K: float,
    zeros: Sequence[complex],
    poles: Sequence[complex],
    delay_tau: float = 0.0,
    w_min: float = 1e-4,
    w_max: float = 1e4,
    n_grid: int = 4000,
) -> Dict[str, Optional[float]]:
    """Compute open-loop gain/phase crossovers, GM (dB), PM (deg), and max extra delay tau_max.

    L(j*w) = K * prod(j*w - z_i) / prod(j*w - p_k) * exp(-j*w*delay_tau)
    Uses exact unwrapped phase across a log-spaced frequency sweep + bisection refinement.
    """
    if K <= 0.0:
        raise ValueError(f"Open-loop gain K must be > 0, got {K}")
    if delay_tau < 0.0:
        raise ValueError(f"Time delay delay_tau must be >= 0, got {delay_tau}")
    if w_min <= 0.0 or w_max <= w_min:
        raise ValueError("Require 0 < w_min < w_max")

    def eval_mag_phase(w: float) -> Tuple[float, float]:
        s = 1j * w
        mag = K
        phase = 0.0
        for z in zeros:
            d = s - z
            mag *= abs(d)
            phase += cmath.phase(d)
        for p in poles:
            d = s - p
            mag /= abs(d)
            phase -= cmath.phase(d)
        phase -= w * delay_tau
        return mag, phase

    log_lo = math.log10(w_min)
    log_hi = math.log10(w_max)
    ws = [10.0 ** (log_lo + (log_hi - log_lo) * i / (n_grid - 1)) for i in range(n_grid)]
    mags: List[float] = []
    phases: List[float] = []

    for w in ws:
        m, ph = eval_mag_phase(w)
        mags.append(m)
        phases.append(ph)

    # Unwrap phase continuity
    unwrapped = [phases[0]]
    for k in range(1, len(phases)):
        diff = phases[k] - phases[k - 1]
        while diff > math.pi:
            diff -= 2.0 * math.pi
        while diff < -math.pi:
            diff += 2.0 * math.pi
        unwrapped.append(unwrapped[-1] + diff)

    def bisect_root(fn, a: float, b: float) -> float:
        fa = fn(a)
        for _ in range(80):
            mid = 0.5 * (a + b)
            fm = fn(mid)
            if (fa <= 0.0 and fm <= 0.0) or (fa >= 0.0 and fm >= 0.0):
                a, fa = mid, fm
            else:
                b = mid
            if b - a < 1e-13 * max(1.0, b):
                break
        return 0.5 * (a + b)

    # Gain crossover: |L(jw)| = 1
    w_gc: Optional[float] = None
    pm_deg: Optional[float] = None
    phase_gc_deg: Optional[float] = None
    tau_max: Optional[float] = None
    for i in range(len(ws) - 1):
        if (mags[i] - 1.0) * (mags[i + 1] - 1.0) <= 0.0:
            w_gc = bisect_root(lambda w: eval_mag_phase(w)[0] - 1.0, ws[i], ws[i + 1])
            _, raw_ph = eval_mag_phase(w_gc)
            # Align raw_ph to nearest 2*pi branch of unwrapped[i]
            k_branch = round((unwrapped[i] - raw_ph) / (2.0 * math.pi))
            ph_gc = raw_ph + 2.0 * math.pi * k_branch
            phase_gc_deg = math.degrees(ph_gc)
            pm_deg = 180.0 + phase_gc_deg
            tau_max = math.radians(pm_deg) / w_gc
            break

    # Phase crossover: unwrapped phase = -pi
    w_pc: Optional[float] = None
    gm_lin: Optional[float] = None
    gm_db: Optional[float] = None
    for i in range(len(ws) - 1):
        if (unwrapped[i] + math.pi) * (unwrapped[i + 1] + math.pi) <= 0.0:
            branch_ref = unwrapped[i]

            def phase_err(w: float) -> float:
                _, rph = eval_mag_phase(w)
                kb = round((branch_ref - rph) / (2.0 * math.pi))
                return (rph + 2.0 * math.pi * kb) + math.pi

            w_pc = bisect_root(phase_err, ws[i], ws[i + 1])
            mag_pc, _ = eval_mag_phase(w_pc)
            gm_lin = 1.0 / mag_pc
            gm_db = -20.0 * math.log10(mag_pc)
            break

    return {
        "w_gc_rad_s": w_gc,
        "phase_gc_deg": phase_gc_deg,
        "PM_deg": pm_deg,
        "w_pc_rad_s": w_pc,
        "GM_lin": gm_lin,
        "GM_dB": gm_db,
        "tau_max_s": tau_max,
    }


# =============================================================================
# AXIS 3: CONFORMAL THINKING (arXiv:2602.03814, ICML 2026) — RISK CONTROL
# =============================================================================

def _scaled_sigmoid(z: float, l: float, u: float) -> float:
    if z >= 0.0:
        sig = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        sig = ez / (1.0 + ez)
    return (u - l) * sig + l


def ct_dynamic_lower_threshold(
    omega_t: float,
    B: float,
    c: float,
    s: float,
    l: float = 0.0,
    u: float = 0.85,
) -> float:
    """Conformal Thinking Eqs. (12)-(13): dynamic sigmoid lower exit threshold lambda_-(t)."""
    if B <= 0.0 or c <= 0.0:
        raise ValueError("Budget B and slope c must be > 0")
    if not (0.0 <= l < u < 1.0):
        raise ValueError("Bounds must satisfy 0 <= l < u < 1")
    return _scaled_sigmoid(c * (omega_t - s * B), l, u)


def ct_dual_threshold_exit(
    scores: Sequence[float],
    cum_tokens: Sequence[float],
    B: float,
    lam_plus: float,
    c: float,
    s: float,
    l: float = 0.0,
    u: Optional[float] = None,
) -> Dict[str, Any]:
    """Conformal Thinking Eq. (5): dual-threshold early-exit rule tau = min{t : s_t >= lam_+ or s_t <= lam_-(t)}."""
    if not scores or len(scores) != len(cum_tokens):
        raise ValueError("scores and cum_tokens must be non-empty sequences of equal length")
    if not (0.0 < lam_plus < 1.0):
        raise ValueError("lam_plus must be in (0, 1)")
    upper_bound = lam_plus if u is None else u

    lam_minus_schedule: List[float] = []
    for idx, (sc, tok) in enumerate(zip(scores, cum_tokens), start=1):
        lm = ct_dynamic_lower_threshold(tok, B, c, s, l, upper_bound)
        lam_minus_schedule.append(lm)
        if sc >= lam_plus:
            return {
                "tau": idx,
                "exit_type": "UPPER",
                "tokens_used": tok,
                "tokens_saved_pct": 100.0 * (B - tok) / B,
                "lam_minus_at_exit": lm,
                "lam_minus_schedule": lam_minus_schedule,
            }
        if sc <= lm:
            return {
                "tau": idx,
                "exit_type": "LOWER",
                "tokens_used": tok,
                "tokens_saved_pct": 100.0 * (B - tok) / B,
                "lam_minus_at_exit": lm,
                "lam_minus_schedule": lam_minus_schedule,
            }

    return {
        "tau": len(scores),
        "exit_type": "BUDGET_END",
        "tokens_used": cum_tokens[-1],
        "tokens_saved_pct": 100.0 * (B - cum_tokens[-1]) / B,
        "lam_minus_at_exit": lam_minus_schedule[-1],
        "lam_minus_schedule": lam_minus_schedule,
    }


def ct_losses_and_efficiency(
    correct_flags: Sequence[bool],
    t_exit: int,
    score_at_exit: float,
    lam_plus: float,
    lam_minus: float,
) -> Dict[str, float]:
    """Conformal Thinking Eqs. (8)-(11): l^+, l^-, J^+, J^- in [0, 1] (1-indexed t_exit)."""
    T = len(correct_flags)
    if T == 0 or not (1 <= t_exit <= T):
        raise ValueError("correct_flags must be non-empty and 1 <= t_exit <= T")

    is_correct_t = correct_flags[t_exit - 1]
    loss_plus = 1.0 if (score_at_exit >= lam_plus and not is_correct_t) else 0.0
    if score_at_exit <= lam_minus:
        future_correct = sum(1 for flag in correct_flags[t_exit - 1:] if flag)
        loss_minus = future_correct / (T - t_exit + 1)
    else:
        loss_minus = 0.0

    t_first_correct = next((i + 1 for i, f in enumerate(correct_flags) if f), T + 1)
    J_plus = max(0, t_exit - t_first_correct) / T if t_first_correct <= T else 0.0
    J_minus = sum(1 for f in correct_flags[:t_exit] if not f) / T

    return {
        "loss_plus": loss_plus,
        "loss_minus": loss_minus,
        "J_plus": J_plus,
        "J_minus": J_minus,
    }


def ct_hoeffding_ucb_select(
    candidates: Sequence[Tuple[str, float, float, float]],
    N: int,
    delta: float,
    epsilon: float,
    union_bound: bool = False,
) -> Dict[str, Any]:
    """Conformal Thinking Algorithm 1 & Eq. (24): Hoeffding UCB risk-controlled candidate selection.

    candidates: sequence of (signal_name, lam, emp_risk, emp_eff_loss_J).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if N <= 0 or not (0.0 < delta < 1.0) or not (0.0 < epsilon < 1.0):
        raise ValueError("N > 0, 0 < delta < 1, and 0 < epsilon < 1 required")

    delta_eff = delta / len(candidates) if union_bound else delta
    ucb_margin = math.sqrt(math.log(1.0 / delta_eff) / (2.0 * N))

    feasible: List[Dict[str, Any]] = []
    for sig, lam, r_hat, j_hat in candidates:
        r_ucb = r_hat + ucb_margin
        if r_ucb <= epsilon:
            feasible.append({
                "signal": sig,
                "lam": lam,
                "emp_risk": r_hat,
                "ucb_risk": r_ucb,
                "emp_J": j_hat,
            })

    best = min(feasible, key=lambda item: item["emp_J"]) if feasible else None
    return {
        "ucb_margin": ucb_margin,
        "feasible_count": len(feasible),
        "selected": best,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12)
# =============================================================================

def run_selftests() -> None:
    # 1. Air isentropic M=2.0 + Area-Mach subsonic & supersonic inversion
    g1 = gas_isentropic_flow(M=2.0, gamma=1.4)
    assert abs(g1["T0_over_T"] - 1.8) < 1e-12
    assert abs(g1["P0_over_P"] - 7.824449066867) < 1e-9
    assert abs(g1["rho0_over_rho"] - 4.346916148260) < 1e-9
    assert abs(g1["A_over_Astar"] - 1.6875) < 1e-12
    inv1 = gas_area_mach_invert(1.6875, gamma=1.4)
    assert abs(inv1["M_subsonic"] - 0.372244486203) < 1e-9
    assert abs(inv1["M_supersonic"] - 2.0) < 1e-9

    # 2. Air normal shock M1=2.5 + Rayleigh Pitot tube formula
    ns2 = gas_normal_shock(M1=2.5, gamma=1.4)
    assert abs(ns2["M2"] - 0.512989176043) < 1e-9
    assert abs(ns2["P2_over_P1"] - 7.125) < 1e-12
    assert abs(ns2["T2_over_T1"] - 2.1375) < 1e-12
    assert abs(ns2["rho2_over_rho1"] - (10.0 / 3.0)) < 1e-12
    assert abs(ns2["P02_over_P01"] - 0.499014812029) < 1e-9
    assert abs(ns2["delta_s_over_R"] - 0.695119500246) < 1e-9
    assert abs(ns2["P02_over_P1_rayleigh"] - 8.526135889904) < 1e-9

    # 3. Choked air nozzle & monatomic helium (gamma=5/3) cross-check
    cn3_air = gas_choked_nozzle_mdot(P0=500e3, T0=300.0, A_throat=0.002, gamma=1.4, R=287.05)
    assert abs(cn3_air["m_dot_max_kg_s"] - 2.333355315511) < 1e-9
    assert abs(cn3_air["T_star_K"] - 250.0) < 1e-9
    cn3_he = gas_choked_nozzle_mdot(P0=500e3, T0=300.0, A_throat=0.002, gamma=5.0 / 3.0, R=2077.1)
    assert abs(cn3_he["m_dot_max_kg_s"] - 0.919935908622) < 1e-9

    # 4. Routh-Hurwitz: stable 3rd-order, unstable MIT 2.004, marginal K=6 all-zero-row
    rh_ok = ctrl_routh_hurwitz([1, 3, 2, 1])
    assert rh_ok["strictly_stable"] is True and rh_ok["rhp_poles"] == 0
    rh_mit = ctrl_routh_hurwitz([1, 1, 2, 24])
    assert rh_mit["strictly_stable"] is False and rh_mit["rhp_poles"] == 2
    rh_marg = ctrl_routh_hurwitz([1, 3, 2, 6])
    assert rh_marg["strictly_stable"] is False and rh_marg["has_all_zero_row"] is True
    assert rh_marg["rhp_poles"] == 0

    # 5. Routh-Hurwitz: 4th-order zero-in-first-column (eps) & all-zero-row
    rh_eps = ctrl_routh_hurwitz([1, 1, 2, 2, 3])
    assert rh_eps["has_zero_first_col"] is True and rh_eps["rhp_poles"] == 2
    rh_azr = ctrl_routh_hurwitz([1, -6, 10, -6, 9])
    assert rh_azr["has_all_zero_row"] is True and rh_azr["rhp_poles"] == 2

    # 6. 2nd-order underdamped step response (omega_n=10, zeta=0.3, K=1)
    so6 = ctrl_second_order_step(omega_n=10.0, zeta=0.3, K=1.0)
    assert abs(so6["omega_d_rad_s"] - 9.539392) < 1e-5
    assert abs(so6["t_p_s"] - 0.329328) < 1e-5
    assert abs(so6["M_p_pct"] - 37.232610) < 1e-4
    assert abs(so6["t_s2_s"] - 1.333333) < 1e-5
    assert abs(so6["t_s5_s"] - 1.0) < 1e-9

    # 7. Open-loop frequency margins: L(s) = K / (s*(s+1)*(s+2)) at K=1, K=6, and tau=0.5s
    fm_k1 = ctrl_frequency_margins(K=1.0, zeros=[], poles=[0.0, -1.0, -2.0], delay_tau=0.0)
    assert fm_k1["w_gc_rad_s"] is not None and abs(fm_k1["w_gc_rad_s"] - 0.445748) < 1e-4
    assert fm_k1["PM_deg"] is not None and abs(fm_k1["PM_deg"] - 53.410786) < 1e-3
    assert fm_k1["w_pc_rad_s"] is not None and abs(fm_k1["w_pc_rad_s"] - math.sqrt(2.0)) < 1e-5
    assert fm_k1["GM_dB"] is not None and abs(fm_k1["GM_dB"] - 15.563025) < 1e-4
    assert fm_k1["tau_max_s"] is not None and abs(fm_k1["tau_max_s"] - 2.091303) < 1e-4

    fm_k6 = ctrl_frequency_margins(K=6.0, zeros=[], poles=[0.0, -1.0, -2.0], delay_tau=0.0)
    assert fm_k6["PM_deg"] is not None and abs(fm_k6["PM_deg"]) < 1e-3
    assert fm_k6["GM_dB"] is not None and abs(fm_k6["GM_dB"]) < 1e-3

    # 8. Pure time delay erodes PM & GM as predicted
    fm_del = ctrl_frequency_margins(K=1.0, zeros=[], poles=[0.0, -1.0, -2.0], delay_tau=0.5)
    assert fm_del["PM_deg"] is not None and abs(fm_del["PM_deg"] - 40.641048) < 1e-3
    assert fm_del["GM_dB"] is not None and abs(fm_del["GM_dB"] - 8.112237) < 1e-3

    # 9. Conformal Thinking dual-threshold early exit (solvable vs unsolvable)
    toks = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
    s_sol = [0.25, 0.42, 0.60, 0.78, 0.88, 0.91, 0.93, 0.95]
    s_uns = [0.22, 0.28, 0.31, 0.33, 0.30, 0.29, 0.27, 0.25]
    ex_sol = ct_dual_threshold_exit(s_sol, toks, B=4000.0, lam_plus=0.85, c=0.002, s=0.5, l=0.0, u=0.85)
    assert ex_sol["tau"] == 5 and ex_sol["exit_type"] == "UPPER"
    assert abs(ex_sol["tokens_saved_pct"] - 37.5) < 1e-9
    assert abs(ex_sol["lam_minus_at_exit"] - 0.621400) < 1e-5
    ex_uns = ct_dual_threshold_exit(s_uns, toks, B=4000.0, lam_plus=0.85, c=0.002, s=0.5, l=0.0, u=0.85)
    assert ex_uns["tau"] == 4 and ex_uns["exit_type"] == "LOWER"
    assert abs(ex_uns["tokens_saved_pct"] - 50.0) < 1e-9
    assert abs(ex_uns["lam_minus_at_exit"] - 0.425000) < 1e-5

    # 10. Conformal Thinking predictive & efficiency losses Eqs. (8)-(11)
    flags = [False, False, True, True, True, False, True, True]
    le_u_ok = ct_losses_and_efficiency(flags, t_exit=5, score_at_exit=0.88, lam_plus=0.85, lam_minus=0.425)
    assert le_u_ok["loss_plus"] == 0.0 and abs(le_u_ok["J_plus"] - 0.25) < 1e-12
    le_u_bad = ct_losses_and_efficiency(flags, t_exit=6, score_at_exit=0.88, lam_plus=0.85, lam_minus=0.425)
    assert le_u_bad["loss_plus"] == 1.0
    le_low = ct_losses_and_efficiency(flags, t_exit=4, score_at_exit=0.30, lam_plus=0.85, lam_minus=0.425)
    assert abs(le_low["loss_minus"] - 0.8) < 1e-12 and abs(le_low["J_minus"] - 0.25) < 1e-12

    # 11. Conformal Thinking Algorithm 1 Hoeffding UCB (single vs union bound)
    cands = [
        ("entropy", 0.70, 0.19, 0.10),
        ("entropy", 0.80, 0.11, 0.18),
        ("entropy", 0.90, 0.06, 0.31),
        ("margin", 0.65, 0.18, 0.12),
        ("margin", 0.75, 0.10, 0.14),
        ("margin", 0.85, 0.05, 0.25),
    ]
    sel_single = ct_hoeffding_ucb_select(cands, N=200, delta=0.05, epsilon=0.20, union_bound=False)
    assert abs(sel_single["ucb_margin"] - 0.086541) < 1e-5
    assert sel_single["selected"]["signal"] == "margin" and sel_single["selected"]["lam"] == 0.75
    sel_union = ct_hoeffding_ucb_select(cands, N=200, delta=0.05, epsilon=0.20, union_bound=True)
    assert abs(sel_union["ucb_margin"] - 0.109402) < 1e-5
    assert sel_union["selected"]["signal"] == "margin" and sel_union["selected"]["lam"] == 0.85

    # 12. Domain guards reject invalid physical & calibration inputs
    invalid_calls = [
        lambda: gas_isentropic_flow(M=-0.5, gamma=1.4),
        lambda: gas_area_mach_invert(0.95, gamma=1.4),
        lambda: gas_normal_shock(M1=0.8, gamma=1.4),
        lambda: ctrl_second_order_step(omega_n=10.0, zeta=1.0),
        lambda: ctrl_frequency_margins(K=-1.0, zeros=[], poles=[-1.0]),
        lambda: ct_hoeffding_ucb_select(cands, N=0, delta=0.05, epsilon=0.20),
    ]
    for fn in invalid_calls:
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError for invalid domain input"

    print("WAVE196_GASDYN_CONTROL_CONFORMAL_V10_183: 12/12 SELFTESTS PASSED")


if __name__ == "__main__":
    run_selftests()
