#!/usr/bin/env python3
"""
APEX-HERMES v10.185 — Wave 198 Deterministic Verification Guards
================================================================
Pure Python 3 stdlib deterministic verification guards for:
  1. Chemical Engineering VLE Thermodynamics & Reactor Sizing (SI):
     NIST Chemistry WebBook Antoine vapor pressure (with T-range guards),
     ideal binary Raoult's Law (bubble/dew/relative volatility), Rachford-Rice
     isothermal flash solver, Arrhenius kinetics, and 1st/2nd-order CSTR vs
     PFR isothermal liquid-phase reactor sizing.
  2. Materials Science & Crystallography (SI): Bragg's Law XRD & cubic d_hkl
     with SC/BCC/FCC systematic absence selection rules, Fick's 2nd Law 1D
     semi-infinite transient diffusion (math.erfc) + Arrhenius diffusivity,
     and Hall-Petch grain-size strengthening.
  3. CITE & W-CITE (arXiv:2605.05873): Anytime-valid, category-size-free
     e-process stopping for unweighted and confidence-weighted LLM
     self-consistency (log-sum-exp stabilized + 1D bisection).

Zero external dependencies. Strict domain validation on all inputs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Exact CODATA 2022 molar gas constant [J/(mol*K)]
R_GAS: float = 8.314462618

# Verified NIST Chemistry WebBook Antoine parameters (bar, K): (A, B, C, T_min_K, T_max_K)
NIST_ANTOINE_DB: Dict[str, Tuple[float, float, float, float, float]] = {
    "benzene_333_373": (4.72583, 1660.652, -1.461, 333.4, 373.5),
    "toluene_308_384": (4.07827, 1343.943, -53.773, 308.52, 384.66),
}


# =============================================================================
# AXIS 1: CHEMICAL ENGINEERING VLE THERMODYNAMICS & REACTOR SIZING (SI)
# =============================================================================

def chem_antoine_psat_bar(
    T_K: float,
    A: float,
    B: float,
    C: float,
    T_min_K: Optional[float] = None,
    T_max_K: Optional[float] = None,
) -> float:
    """Compute vapor pressure P_sat [bar] from NIST Antoine log10(P_bar) = A - B / (T_K + C)."""
    if T_K <= 0.0:
        raise ValueError(f"Temperature T_K must be > 0 K, got {T_K}")
    if T_min_K is not None and T_K < T_min_K:
        raise ValueError(f"T_K={T_K} below Antoine valid range [{T_min_K}, {T_max_K}]")
    if T_max_K is not None and T_K > T_max_K:
        raise ValueError(f"T_K={T_K} above Antoine valid range [{T_min_K}, {T_max_K}]")
    denom = T_K + C
    if denom <= 0.0:
        raise ValueError(f"Invalid Antoine denominator T_K + C = {denom} <= 0")
    return 10.0 ** (A - B / denom)


def chem_raoult_binary_vle(
    P1_sat: float,
    P2_sat: float,
    x1: Optional[float] = None,
    y1: Optional[float] = None,
) -> Dict[str, Any]:
    """Ideal binary Raoult's Law VLE: bubble point (given x1), dew point (given y1), alpha_12."""
    if P1_sat <= 0.0 or P2_sat <= 0.0:
        raise ValueError("Saturation pressures P1_sat and P2_sat must be > 0")
    out: Dict[str, Any] = {"alpha_12": P1_sat / P2_sat}
    if x1 is not None:
        if not (0.0 <= x1 <= 1.0):
            raise ValueError(f"Liquid mole fraction x1 must be in [0, 1], got {x1}")
        P_bub = x1 * P1_sat + (1.0 - x1) * P2_sat
        y1_bub = (x1 * P1_sat) / P_bub
        out.update({"P_bub": P_bub, "y1_bub": y1_bub, "y2_bub": 1.0 - y1_bub})
    if y1 is not None:
        if not (0.0 <= y1 <= 1.0):
            raise ValueError(f"Vapor mole fraction y1 must be in [0, 1], got {y1}")
        P_dew = 1.0 / (y1 / P1_sat + (1.0 - y1) / P2_sat)
        x1_dew = (y1 * P_dew) / P1_sat
        out.update({"P_dew": P_dew, "x1_dew": x1_dew, "x2_dew": 1.0 - x1_dew})
    return out


def chem_rachford_rice_flash(
    z: Sequence[float],
    K: Sequence[float],
    tol: float = 1e-13,
) -> Dict[str, Any]:
    """Solve isothermal Rachford-Rice flash equation for vapor fraction beta = V/F in [0, 1]."""
    if not z or len(z) != len(K):
        raise ValueError("z and K must be non-empty sequences of equal length")
    if any(zi < 0.0 for zi in z) or abs(sum(z) - 1.0) > 1e-9:
        raise ValueError("Feed mole fractions z must be >= 0 and sum to 1")
    if any(ki <= 0.0 for ki in K):
        raise ValueError("Equilibrium K-values must all be > 0")

    def rr(beta: float) -> float:
        return sum(zi * (ki - 1.0) / (1.0 + beta * (ki - 1.0)) for zi, ki in zip(z, K))

    f0 = rr(0.0)
    f1 = rr(1.0)
    if f0 <= 0.0:
        return {"regime": "subcooled_liquid", "beta": 0.0, "x": list(z), "y": [ki * zi for ki, zi in zip(K, z)]}
    if f1 >= 0.0:
        return {"regime": "superheated_vapor", "beta": 1.0, "x": [zi / ki for ki, zi in zip(K, z)], "y": list(z)}

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if rr(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    beta = 0.5 * (lo + hi)
    x = [zi / (1.0 + beta * (ki - 1.0)) for zi, ki in zip(z, K)]
    y = [ki * xi for ki, xi in zip(K, x)]
    return {"regime": "two_phase", "beta": beta, "x": x, "y": y, "residual": rr(beta)}


def chem_arrhenius_k(A: float, Ea_J_mol: float, T_K: float) -> float:
    """Arrhenius rate constant k(T) = A * exp(-Ea / (R * T)) using CODATA 2022 exact R."""
    if A <= 0.0 or Ea_J_mol < 0.0 or T_K <= 0.0:
        raise ValueError("Require A > 0, Ea >= 0, and T_K > 0")
    return A * math.exp(-Ea_J_mol / (R_GAS * T_K))


def chem_reactor_cstr_vs_pfr(
    order: int,
    v0_m3_s: float,
    k: float,
    X: float,
    CA0_mol_m3: Optional[float] = None,
) -> Dict[str, float]:
    """Isothermal constant-density 1st- or 2nd-order CSTR vs PFR reactor volume sizing (SI)."""
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if v0_m3_s <= 0.0 or k <= 0.0 or not (0.0 <= X < 1.0):
        raise ValueError("Require v0 > 0, k > 0, and 0 <= X < 1")

    if order == 1:
        V_cstr = (v0_m3_s / k) * (X / (1.0 - X))
        V_pfr = (v0_m3_s / k) * (-math.log(1.0 - X))
    else:
        if CA0_mol_m3 is None or CA0_mol_m3 <= 0.0:
            raise ValueError("2nd-order sizing requires CA0_mol_m3 > 0")
        V_cstr = (v0_m3_s / (k * CA0_mol_m3)) * (X / ((1.0 - X) ** 2))
        V_pfr = (v0_m3_s / (k * CA0_mol_m3)) * (X / (1.0 - X))

    ratio = (V_cstr / V_pfr) if V_pfr > 0.0 else 1.0
    return {"V_cstr_m3": V_cstr, "V_pfr_m3": V_pfr, "volume_ratio": ratio}


# =============================================================================
# AXIS 2: MATERIALS SCIENCE & CRYSTALLOGRAPHY (SI)
# =============================================================================

def mat_bragg_cubic_xrd(
    a_m: float,
    h: int,
    k: int,
    l: int,
    wavelength_m: float,
    lattice: str = "SC",
    n: int = 1,
) -> Dict[str, Any]:
    """Bragg's Law XRD angle & cubic d_hkl with SC/BCC/FCC systematic absence selection rules."""
    if a_m <= 0.0 or wavelength_m <= 0.0 or n < 1:
        raise ValueError("Require a_m > 0, wavelength_m > 0, n >= 1")
    hkl_sq = h * h + k * k + l * l
    if hkl_sq == 0:
        raise ValueError("Miller indices (h, k, l) cannot all be zero")

    lat = lattice.upper()
    if lat == "SC":
        allowed = True
    elif lat == "BCC":
        allowed = ((h + k + l) % 2) == 0
    elif lat == "FCC":
        parities = {abs(h) % 2, abs(k) % 2, abs(l) % 2}
        allowed = len(parities) == 1
    else:
        raise ValueError(f"Unsupported cubic lattice '{lattice}' (use SC, BCC, or FCC)")

    d_hkl = a_m / math.sqrt(hkl_sq)
    sin_theta = (n * wavelength_m) / (2.0 * d_hkl)
    if sin_theta > 1.0:
        raise ValueError(f"No Bragg diffraction: sin(theta) = {sin_theta:.6f} > 1")
    theta_deg = math.degrees(math.asin(sin_theta))
    return {
        "lattice": lat,
        "allowed": allowed,
        "d_hkl_m": d_hkl,
        "sin_theta": sin_theta,
        "theta_deg": theta_deg,
        "two_theta_deg": 2.0 * theta_deg,
    }


def mat_fick_diffusion_erfc(
    x_m: float,
    t_s: float,
    D0_m2_s: float,
    Qd_J_mol: float,
    T_K: float,
    C0: float,
    Cs: float,
) -> Dict[str, float]:
    """Fick's 2nd Law 1D semi-infinite transient diffusion with Arrhenius diffusivity D(T)."""
    if x_m < 0.0 or t_s <= 0.0 or D0_m2_s <= 0.0 or Qd_J_mol < 0.0 or T_K <= 0.0:
        raise ValueError("Require x >= 0, t > 0, D0 > 0, Qd >= 0, T_K > 0")
    D = D0_m2_s * math.exp(-Qd_J_mol / (R_GAS * T_K))
    diff_len = math.sqrt(D * t_s)
    z = x_m / (2.0 * diff_len)
    erfc_z = math.erfc(z)
    C_xt = C0 + (Cs - C0) * erfc_z
    return {
        "D_m2_s": D,
        "sqrt_Dt_m": diff_len,
        "z": z,
        "erfc_z": erfc_z,
        "C_xt": C_xt,
    }


def mat_hall_petch(sigma0_Pa: float, ky_Pa_sqrt_m: float, d_m: float) -> Dict[str, Any]:
    """Hall-Petch grain-size strengthening sigma_y = sigma_0 + k_y * d^(-1/2) (SI)."""
    if d_m <= 0.0 or sigma0_Pa < 0.0 or ky_Pa_sqrt_m < 0.0:
        raise ValueError("Require d_m > 0, sigma0_Pa >= 0, ky_Pa_sqrt_m >= 0")
    delta_sigma = ky_Pa_sqrt_m / math.sqrt(d_m)
    sigma_y = sigma0_Pa + delta_sigma
    warning = (
        "Grain size d < 100 nm: inverse Hall-Petch softening regime may apply."
        if d_m < 1e-7
        else None
    )
    return {
        "sigma_y_Pa": sigma_y,
        "delta_sigma_Pa": delta_sigma,
        "warning": warning,
    }


# =============================================================================
# AXIS 3: CITE & W-CITE (arXiv:2605.05873) — ANYTIME-VALID SELF-CONSISTENCY
# =============================================================================

def _logsumexp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def cite_unseen_upper_bound(t: int, eps: float, tol: float = 1e-13) -> float:
    """CITE Def. 3.5: Unseen probability upper bound U_t = min{u in (0,1] : (1-u)^t / u <= eps/3}."""
    if t < 1 or not (0.0 < eps < 1.0):
        raise ValueError("Require t >= 1 and 0 < eps < 1")
    target = math.log(eps / 3.0)
    lo, hi = 1e-15, 1.0 - 1e-15
    if t * math.log(1.0 - lo) - math.log(lo) <= target:
        return lo
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t * math.log(1.0 - mid) - math.log(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def cite_pairwise_e_process(
    n_r: int,
    n_a: int,
    lam_grid: Sequence[float],
    weights: Optional[Sequence[float]] = None,
) -> float:
    """CITE Def. 3.1: Pairwise mixture e-process E_t^(r,a) in log-sum-exp space."""
    if n_r < 0 or n_a < 0 or not lam_grid:
        raise ValueError("Require n_r >= 0, n_a >= 0, and non-empty lam_grid")
    ws = [1.0 / len(lam_grid)] * len(lam_grid) if weights is None else list(weights)
    terms: List[float] = []
    for lam, w in zip(lam_grid, ws):
        if not (0.0 < lam < 1.0) or w <= 0.0:
            raise ValueError("Require 0 < lam < 1 and w > 0")
        terms.append(math.log(w) + n_r * math.log(1.0 + lam) + n_a * math.log(1.0 - lam))
    return math.exp(_logsumexp(terms))


def cite_lower_conf_bound(
    n_r: int,
    t: int,
    eps: float,
    lam_r_grid: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    tol: float = 1e-12,
) -> float:
    """CITE Def. 3.3: Time-uniform lower confidence bound L_t(r) via 1D bisection on M_t(q) >= 3/eps."""
    if t < 1 or n_r < 0 or n_r > t or not (0.0 < eps < 1.0) or not lam_r_grid:
        raise ValueError("Invalid parameters for cite_lower_conf_bound")
    if n_r == 0:
        return 0.0
    ws = [1.0 / len(lam_r_grid)] * len(lam_r_grid) if weights is None else list(weights)
    log_thresh = math.log(3.0 / eps)

    def log_M(q: float) -> float:
        terms = []
        for lam, v in zip(lam_r_grid, ws):
            if lam * q < 1.0:
                terms.append(
                    math.log(v)
                    + n_r * math.log(1.0 + lam * (1.0 - q))
                    + (t - n_r) * math.log(1.0 - lam * q)
                )
        return _logsumexp(terms) if terms else float("-inf")

    p_hat = n_r / t
    if log_M(1e-15) < log_thresh:
        return 0.0
    lo, hi = 1e-15, p_hat
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if log_M(mid) >= log_thresh:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def cite_evaluate_stream(
    stream: Sequence[str],
    target_r: str,
    eps: float = 0.05,
    lam_pw: Sequence[float] = (0.05, 0.1, 0.2, 0.4),
    lam_r: Sequence[float] = (0.05, 0.1, 0.2, 0.4, 0.8),
) -> Dict[str, Any]:
    """Run CITE Algorithm 1 sequentially on stream to find exact anytime-valid stopping time tau."""
    counts: Dict[str, int] = {}
    thresh = 3.0 / eps
    for t, x in enumerate(stream, start=1):
        counts[x] = counts.get(x, 0) + 1
        n_r = counts.get(target_r, 0)
        competitors = [cnt for a, cnt in counts.items() if a != target_r]
        if not competitors:
            E_t = float("inf")
            pw_ok = True
        else:
            E_t = cite_pairwise_e_process(n_r, max(competitors), lam_pw)
            pw_ok = E_t >= thresh
        L_t = cite_lower_conf_bound(n_r, t, eps, lam_r)
        U_t = cite_unseen_upper_bound(t, eps)
        if pw_ok and L_t > U_t:
            return {"stopped": True, "tau": t, "E_t": E_t, "L_t": L_t, "U_t": U_t, "counts": counts}
    return {"stopped": False, "tau": None, "E_t": E_t, "L_t": L_t, "U_t": U_t, "counts": counts}


def wcite_evaluate(
    observations: Sequence[Tuple[str, float]],
    target_r: str,
    eps: float = 0.05,
    lam_pw: Sequence[float] = (0.05, 0.1, 0.2, 0.4),
    lam_r: Sequence[float] = (0.05, 0.1, 0.2, 0.4, 0.8),
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """W-CITE (§5.1): Confidence-weighted all-competitors e-process and lower bound."""
    t = len(observations)
    if t == 0:
        raise ValueError("observations must be non-empty")
    for _, w in observations:
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"Confidence weight W_i must be in [0, 1], got {w}")

    competitors = sorted({x for x, _ in observations if x != target_r})
    w_pw = 1.0 / len(lam_pw)
    pairwise_e: Dict[str, float] = {}
    for a in competitors:
        terms = []
        for lam in lam_pw:
            s_log = math.log(w_pw)
            for x, wi in observations:
                diff = (1.0 if x == target_r else 0.0) - (1.0 if x == a else 0.0)
                s_log += math.log(1.0 + lam * wi * diff)
            terms.append(s_log)
        pairwise_e[a] = math.exp(_logsumexp(terms))

    min_E = min(pairwise_e.values()) if pairwise_e else float("inf")

    # Weighted lower bound L_tilde(r)
    mu_hat = sum(wi for x, wi in observations if x == target_r) / t
    v_r = 1.0 / len(lam_r)
    log_thresh = math.log(3.0 / eps)

    def log_M_tilde(q: float) -> float:
        terms = []
        for lam in lam_r:
            if lam * q < 1.0:
                s_log = math.log(v_r)
                for x, wi in observations:
                    val = (wi if x == target_r else 0.0) - q
                    s_log += math.log(1.0 + lam * val)
                terms.append(s_log)
        return _logsumexp(terms) if terms else float("-inf")

    if mu_hat == 0.0 or log_M_tilde(1e-15) < log_thresh:
        L_tilde = 0.0
    else:
        lo, hi = 1e-15, mu_hat
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if log_M_tilde(mid) >= log_thresh:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        L_tilde = lo

    U_t = cite_unseen_upper_bound(t, eps)
    return {
        "pairwise_E": pairwise_e,
        "min_E": min_E,
        "L_tilde": L_tilde,
        "U_t": U_t,
        "certified": (min_E >= 3.0 / eps) and (L_tilde > U_t),
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12)
# =============================================================================

def run_selftests() -> None:
    # 1. NIST Antoine + Benzene-Toluene Ideal VLE at 363.15 K
    P1 = chem_antoine_psat_bar(363.15, *NIST_ANTOINE_DB["benzene_333_373"])
    P2 = chem_antoine_psat_bar(363.15, *NIST_ANTOINE_DB["toluene_308_384"])
    assert abs(P1 - 1.362853) < 1e-5
    assert abs(P2 - 0.542300) < 1e-5
    vle = chem_raoult_binary_vle(P1, P2, x1=0.40, y1=0.60)
    assert abs(vle["alpha_12"] - 2.513096) < 1e-5
    assert abs(vle["P_bub"] - 0.870521) < 1e-5
    assert abs(vle["y1_bub"] - 0.626224) < 1e-5
    assert abs(vle["P_dew"] - 0.849003) < 1e-5

    # 2. Rachford-Rice isothermal flash at P = 0.90 bar, z = [0.5, 0.5]
    rr2 = chem_rachford_rice_flash([0.50, 0.50], [P1 / 0.90, P2 / 0.90])
    assert rr2["regime"] == "two_phase"
    assert abs(rr2["beta"] - 0.28580779) < 1e-6
    assert abs(rr2["x"][0] - 0.43592529) < 1e-6
    assert abs(rr2["y"][0] - 0.66011342) < 1e-6

    # 3. Arrhenius kinetics k(T) ratio (300 K vs 350 K)
    k300 = chem_arrhenius_k(1e10, 75000.0, 300.0)
    k350 = chem_arrhenius_k(1e10, 75000.0, 350.0)
    assert abs(k300 - 8.741681e-4) < 1e-9
    assert abs(k350 / k300 - 73.364580) < 1e-5

    # 4. 1st-order & 2nd-order CSTR vs PFR reactor sizing at X = 0.80
    r1 = chem_reactor_cstr_vs_pfr(order=1, v0_m3_s=0.05, k=0.10, X=0.80)
    r2 = chem_reactor_cstr_vs_pfr(order=2, v0_m3_s=0.05, k=0.05, X=0.80, CA0_mol_m3=2.0)
    assert abs(r1["V_cstr_m3"] - 2.0) < 1e-12
    assert abs(r1["V_pfr_m3"] - 0.804719) < 1e-5
    assert abs(r2["V_cstr_m3"] - 10.0) < 1e-12
    assert abs(r2["V_pfr_m3"] - 2.0) < 1e-12 and abs(r2["volume_ratio"] - 5.0) < 1e-12

    # 5. Bragg XRD: FCC Copper (111), (200) allowed & (100) forbidden
    cu111 = mat_bragg_cubic_xrd(3.615e-10, 1, 1, 1, 1.5406e-10, "FCC")
    cu200 = mat_bragg_cubic_xrd(3.615e-10, 2, 0, 0, 1.5406e-10, "FCC")
    cu100 = mat_bragg_cubic_xrd(3.615e-10, 1, 0, 0, 1.5406e-10, "FCC")
    assert cu111["allowed"] is True and abs(cu111["two_theta_deg"] - 43.3169) < 1e-3
    assert cu200["allowed"] is True and abs(cu200["two_theta_deg"] - 50.4493) < 1e-3
    assert cu100["allowed"] is False

    # 6. Bragg XRD: BCC Iron (110) allowed & (100) forbidden
    fe110 = mat_bragg_cubic_xrd(2.866e-10, 1, 1, 0, 1.5406e-10, "BCC")
    fe100 = mat_bragg_cubic_xrd(2.866e-10, 1, 0, 0, 1.5406e-10, "BCC")
    assert fe110["allowed"] is True and abs(fe110["two_theta_deg"] - 44.6798) < 1e-3
    assert fe100["allowed"] is False

    # 7. Fick 2nd Law carburization of gamma-Fe (erfc)
    fk = mat_fick_diffusion_erfc(0.5e-3, 14400.0, 2.3e-5, 148000.0, 1200.15, 0.20, 1.00)
    assert abs(fk["D_m2_s"] - 8.325044e-12) < 1e-17
    assert abs(fk["erfc_z"] - 0.307193) < 1e-5
    assert abs(fk["C_xt"] - 0.445754) < 1e-4

    # 8. Hall-Petch mild steel grain refinement (50 um vs 10 um)
    hp50 = mat_hall_petch(70e6, 0.74e6, 50e-6)
    hp10 = mat_hall_petch(70e6, 0.74e6, 10e-6)
    assert abs(hp50["sigma_y_Pa"] - 174_651_803.62) < 1.0 and hp50["warning"] is None
    assert abs(hp10["sigma_y_Pa"] - 304_008_546.85) < 1.0

    # 9. CITE Def. 3.5 unseen upper bound U_t
    assert abs(cite_unseen_upper_bound(10, 0.05) - 0.39489222) < 1e-6
    assert abs(cite_unseen_upper_bound(50, 0.05) - 0.11728267) < 1e-6
    assert abs(cite_unseen_upper_bound(100, 0.05) - 0.06587368) < 1e-6
    assert abs(cite_unseen_upper_bound(500, 0.05) - 0.01628908) < 1e-6

    # 10. CITE Algorithm 1 exact stopping time tau = 49
    stream = ["a" if (k % 4 == 3) else ("b" if (k % 16 == 8) else "r") for k in range(1, 80)]
    res10 = cite_evaluate_stream(stream, target_r="r", eps=0.05)
    assert res10["stopped"] is True and res10["tau"] == 49
    assert abs(res10["E_t"] - 61.5649) < 1e-3
    assert abs(res10["L_t"] - 0.455131) < 1e-5
    assert abs(res10["U_t"] - 0.119231) < 1e-5

    # 11. W-CITE all-competitors threat check (§5.1)
    obs11 = [("r", 0.90)] * 12 + [("a", 0.20)] * 3 + [("b", 0.95)] * 2
    wc11 = wcite_evaluate(obs11, target_r="r", eps=0.05)
    assert abs(wc11["pairwise_E"]["a"] - 10.479271) < 1e-4
    assert abs(wc11["pairwise_E"]["b"] - 6.003511) < 1e-4
    assert wc11["pairwise_E"]["b"] < wc11["pairwise_E"]["a"]  # lower count 'b' is stronger weighted threat
    assert abs(wc11["L_tilde"] - 0.093398) < 1e-5
    assert wc11["certified"] is False

    # 12. Domain guards reject out-of-range & unphysical inputs
    invalid_calls = [
        lambda: chem_antoine_psat_bar(300.0, *NIST_ANTOINE_DB["benzene_333_373"]),
        lambda: chem_reactor_cstr_vs_pfr(order=1, v0_m3_s=0.05, k=0.1, X=1.0),
        lambda: mat_bragg_cubic_xrd(3.615e-10, 5, 0, 0, 1.5406e-10, "FCC"),
        lambda: mat_hall_petch(70e6, 0.74e6, 0.0),
        lambda: cite_unseen_upper_bound(0, 0.05),
        lambda: wcite_evaluate([("r", 1.5)], target_r="r"),
    ]
    for fn in invalid_calls:
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError for invalid domain input"

    print("WAVE198_CHEM_MAT_CITE_V10_185: 12/12 SELFTESTS PASSED")


if __name__ == "__main__":
    run_selftests()
