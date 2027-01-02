#!/usr/bin/env python3
"""
APEX-HERMES v10.184 — Wave 197 Deterministic Verification Guards
================================================================
Pure Python 3 stdlib deterministic verification guards for:
  1. Orbital Mechanics & Rocket Propulsion (SI): Vis-viva, Keplerian period,
     coplanar Hohmann transfer, inclination plane change (pure & combined),
     and multi-stage Tsiolkovsky rocket equation (WGS84 / CODATA 2022).
  2. Signal Processing & Filter Design (SI): Nyquist-Shannon aliasing fold &
     DFT resolution, analog Butterworth & Chebyshev Type I minimum order and
     cutoff bounds, and Bilinear Transform frequency pre-warping.
  3. Budgeted Self-Consistency Marginal-Gain Policy (arXiv:2612.10487):
     Challenger set S(z) & 3-feature prefix representation phi(z), closed-form
     4x4 ridge gain estimator (Eq. 20), Empirical-Bayes token cost forecast
     (Eq. 10), greedy admission/selection (Eqs. 11-12), and Prop. 4/5 bounds.

Zero external dependencies. Strict domain validation on all inputs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Standard SI physical constants
MU_EARTH: float = 3.986004418e14   # Earth GM (WGS84) [m^3/s^2]
R_EARTH: float = 6_378_137.0       # Earth equatorial radius (WGS84) [m]
G0: float = 9.80665                # Exact CODATA 2022 standard gravity [m/s^2]


# =============================================================================
# AXIS 1: ORBITAL MECHANICS & ROCKET PROPULSION (SI)
# =============================================================================

def orbital_kepler_state(
    r: float,
    a: Optional[float] = None,
    mu: float = MU_EARTH,
) -> Dict[str, Optional[float]]:
    """Compute vis-viva velocity, circular/escape speed, orbital period, and specific energy (SI)."""
    if mu <= 0.0 or r <= 0.0:
        raise ValueError("Gravitational parameter mu and radius r must be > 0")
    if a is None:
        a = r
    if a == 0.0:
        raise ValueError("Semi-major axis a cannot be 0 (use float('inf') for parabolic)")

    radicand = (2.0 / r) - (0.0 if math.isinf(a) else (1.0 / a))
    if radicand < -1e-12:
        raise ValueError(f"Unphysical orbit geometry: 2/r - 1/a = {radicand} < 0")
    v = math.sqrt(max(0.0, mu * radicand))
    v_circ = math.sqrt(mu / r)
    v_esc = math.sqrt(2.0 * mu / r)
    eps = 0.0 if math.isinf(a) else -mu / (2.0 * a)
    period_s = (2.0 * math.pi * math.sqrt((a ** 3) / mu)) if (a > 0.0 and not math.isinf(a)) else None

    return {
        "r_m": r,
        "a_m": a,
        "v_m_s": v,
        "v_circ_m_s": v_circ,
        "v_esc_m_s": v_esc,
        "period_s": period_s,
        "specific_energy_J_kg": eps,
    }


def orbital_hohmann_transfer(
    r1: float,
    r2: float,
    mu: float = MU_EARTH,
) -> Dict[str, float]:
    """Compute coplanar bi-impulsive Hohmann transfer between circular orbits r1 and r2 (SI)."""
    if mu <= 0.0 or r1 <= 0.0 or r2 <= 0.0:
        raise ValueError("mu, r1, and r2 must be > 0")

    a_t = 0.5 * (r1 + r2)
    e_t = abs(r2 - r1) / (r1 + r2)
    v_c1 = math.sqrt(mu / r1)
    v_c2 = math.sqrt(mu / r2)
    v_t1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t))
    v_t2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_t))
    dv1 = v_t1 - v_c1
    dv2 = v_c2 - v_t2
    dv_total = abs(dv1) + abs(dv2)
    t_H = math.pi * math.sqrt((a_t ** 3) / mu)

    return {
        "a_t_m": a_t,
        "e_t": e_t,
        "v_c1_m_s": v_c1,
        "v_c2_m_s": v_c2,
        "v_t1_m_s": v_t1,
        "v_t2_m_s": v_t2,
        "dv1_m_s": dv1,
        "dv2_m_s": dv2,
        "dv_total_m_s": dv_total,
        "t_transfer_s": t_H,
    }


def orbital_plane_change(
    v: float,
    delta_i_deg: float,
    v_after: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Compute pure inclination plane-change burn 2*v*sin(|di|/2) and optional combined burn."""
    if v < 0.0:
        raise ValueError(f"Velocity v must be >= 0, got {v}")
    di_rad = math.radians(abs(delta_i_deg))
    dv_pure = 2.0 * v * math.sin(0.5 * di_rad)

    dv_combined: Optional[float] = None
    if v_after is not None:
        if v_after < 0.0:
            raise ValueError(f"v_after must be >= 0, got {v_after}")
        dv_combined = math.sqrt(max(0.0, v * v + v_after * v_after - 2.0 * v * v_after * math.cos(di_rad)))

    return {
        "delta_i_deg": abs(delta_i_deg),
        "dv_pure_m_s": dv_pure,
        "dv_combined_m_s": dv_combined,
    }


def rocket_tsiolkovsky_multistage(
    stages: Sequence[Tuple[float, float, float]],
    g0: float = G0,
) -> Dict[str, Any]:
    """Compute single- or multi-stage ideal Tsiolkovsky delta-v (SI).

    stages: sequence of (Isp_s, m0_kg, mf_kg) tuples.
    """
    if not stages:
        raise ValueError("stages must be non-empty")
    if g0 <= 0.0:
        raise ValueError("Standard gravity g0 must be > 0")

    stage_results: List[Dict[str, float]] = []
    dv_total = 0.0
    for idx, (isp, m0, mf) in enumerate(stages):
        if isp <= 0.0 or mf <= 0.0 or m0 < mf:
            raise ValueError(
                f"Stage {idx}: require Isp > 0, mf > 0, and m0 >= mf (got {isp}, {m0}, {mf})"
            )
        v_e = isp * g0
        mr = m0 / mf
        prop_frac = (m0 - mf) / m0
        dv = v_e * math.log(mr)
        dv_total += dv
        stage_results.append({
            "v_e_m_s": v_e,
            "mass_ratio": mr,
            "propellant_mass_fraction": prop_frac,
            "dv_m_s": dv,
        })

    return {
        "stages": stage_results,
        "dv_total_m_s": dv_total,
    }


# =============================================================================
# AXIS 2: SIGNAL PROCESSING & FILTER DESIGN (SI)
# =============================================================================

def dsp_nyquist_aliasing(f0: float, fs: float, N_fft: int = 1024) -> Dict[str, float]:
    """Compute Nyquist frequency, exact aliased frequency in [0, fs/2], and DFT bin resolution."""
    if fs <= 0.0:
        raise ValueError(f"Sampling rate fs must be > 0, got {fs}")
    if N_fft < 1:
        raise ValueError(f"DFT size N_fft must be >= 1, got {N_fft}")

    f_nyq = 0.5 * fs
    f_alias = abs(f0 - fs * round(f0 / fs))
    df = fs / N_fft
    return {
        "f_nyq_Hz": f_nyq,
        "f_alias_Hz": f_alias,
        "df_Hz": df,
    }


def dsp_butterworth_order(
    fp: float,
    fs: float,
    Ap_db: float,
    As_db: float,
) -> Dict[str, float]:
    """Compute minimum analog low-pass Butterworth order N and -3 dB cutoff bounds [wc_min, wc_max]."""
    if not (0.0 < fp < fs):
        raise ValueError("Require 0 < fp < fs")
    if not (0.0 < Ap_db < As_db):
        raise ValueError("Require 0 < Ap_db < As_db")

    wp = 2.0 * math.pi * fp
    ws = 2.0 * math.pi * fs
    eps_p_sq = (10.0 ** (Ap_db / 10.0)) - 1.0
    eps_s_sq = (10.0 ** (As_db / 10.0)) - 1.0

    n_exact = math.log10(eps_s_sq / eps_p_sq) / (2.0 * math.log10(ws / wp))
    N = int(math.ceil(n_exact))
    wc_min = wp / (eps_p_sq ** (1.0 / (2.0 * N)))
    wc_max = ws / (eps_s_sq ** (1.0 / (2.0 * N)))

    return {
        "N_exact": n_exact,
        "N": N,
        "wc_min_rad_s": wc_min,
        "wc_max_rad_s": wc_max,
        "fc_min_Hz": wc_min / (2.0 * math.pi),
        "fc_max_Hz": wc_max / (2.0 * math.pi),
    }


def dsp_chebyshev1_order(
    fp: float,
    fs: float,
    Ap_db: float,
    As_db: float,
) -> Dict[str, float]:
    """Compute minimum analog low-pass Chebyshev Type I order N, ripple eps, and actual As_db."""
    if not (0.0 < fp < fs):
        raise ValueError("Require 0 < fp < fs")
    if not (0.0 < Ap_db < As_db):
        raise ValueError("Require 0 < Ap_db < As_db")

    eps_p_sq = (10.0 ** (Ap_db / 10.0)) - 1.0
    eps_s_sq = (10.0 ** (As_db / 10.0)) - 1.0
    eps = math.sqrt(eps_p_sq)
    ratio = math.sqrt(eps_s_sq / eps_p_sq)
    n_exact = math.acosh(ratio) / math.acosh(fs / fp)
    N = int(math.ceil(n_exact))
    T_N_stop = math.cosh(N * math.acosh(fs / fp))
    As_actual = 10.0 * math.log10(1.0 + (eps ** 2) * (T_N_stop ** 2))

    return {
        "eps": eps,
        "N_exact": n_exact,
        "N": N,
        "As_actual_db": As_actual,
    }


def dsp_bilinear_prewarp(f_d: float, f_s: float) -> Dict[str, float]:
    """Bilinear transform frequency pre-warping Omega_a = 2*f_s*tan(pi*f_d/f_s) and inverse."""
    if f_s <= 0.0:
        raise ValueError(f"Sampling rate f_s must be > 0, got {f_s}")
    if not (0.0 <= f_d < 0.5 * f_s):
        raise ValueError(f"Digital frequency f_d must satisfy 0 <= f_d < f_s/2, got {f_d}")

    omega_d_T = 2.0 * math.pi * f_d / f_s
    Omega_a = 2.0 * f_s * math.tan(0.5 * omega_d_T)
    f_a_equiv = Omega_a / (2.0 * math.pi)
    f_d_inv = (f_s / math.pi) * math.atan(Omega_a / (2.0 * f_s))
    warp_ratio = (f_a_equiv / f_d) if f_d > 0.0 else 1.0

    return {
        "omega_d_T_rad": omega_d_T,
        "Omega_a_rad_s": Omega_a,
        "f_a_equiv_Hz": f_a_equiv,
        "warp_ratio": warp_ratio,
        "f_d_inv_Hz": f_d_inv,
    }


# =============================================================================
# AXIS 3: MARGINAL-GAIN POLICY FOR BUDGETED SELF-CONSISTENCY (arXiv:2612.10487)
# =============================================================================

def mg_challenger_and_features(prefix: Sequence[Optional[str]]) -> Dict[str, Any]:
    """Compute majority leader v(z), challenger set S(z) (Eq. 2), and 3-feature phi(z) (Eq. 7)."""
    n = len(prefix)
    if n == 0:
        raise ValueError("prefix must be non-empty")

    counts: Dict[str, int] = {}
    first_arrival: Dict[str, int] = {}
    for idx, ans in enumerate(prefix):
        if ans is None:
            continue
        counts[ans] = counts.get(ans, 0) + 1
        if ans not in first_arrival:
            first_arrival[ans] = idx

    if not counts:
        return {
            "leader": None,
            "challengers": set(),
            "phi": [n / 32.0, 0.0, 0.0],
        }

    # Leader: highest count, tie-broken by smallest first arrival index
    ranked = sorted(counts.keys(), key=lambda k: (-counts[k], first_arrival[k]))
    leader = ranked[0]
    c1 = counts[leader]
    c2 = counts[ranked[1]] if len(ranked) > 1 else 0
    t_a = first_arrival[leader]

    challengers: Set[str] = set()
    for j in ranked[1:]:
        cj = counts[j]
        tj = first_arrival[j]
        if (cj == c1 and tj > t_a) or (cj == c1 - 1 and tj < t_a):
            challengers.add(j)

    latest_matches = 1.0 if (prefix[-1] == leader) else 0.0
    phi = [n / 32.0, (c1 - c2) / n, latest_matches]

    return {
        "leader": leader,
        "challengers": challengers,
        "phi": phi,
    }


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Pure Python Gaussian elimination with partial pivoting for small dense systems."""
    m = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-15:
            raise ValueError("Singular matrix in ridge normal equations")
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, m + 1):
            M[col][j] /= diag
        for r in range(m):
            if r != col:
                factor = M[r][col]
                for j in range(col, m + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][m] for i in range(m)]


def mg_fit_ridge_gain(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    lam: float = 10.0,
) -> List[float]:
    """Closed-form 4x4 ridge predictor Eq. (20): (X^T X + diag(0, lam, lam, lam))^-1 X^T y."""
    if not features or len(features) != len(targets):
        raise ValueError("features and targets must be non-empty and equal length")
    if lam < 0.0:
        raise ValueError("Ridge penalty lam must be >= 0")

    d = 4
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    for phi, y in zip(features, targets):
        if len(phi) != 3:
            raise ValueError("Each feature vector phi(z) must have length 3")
        row = [1.0, float(phi[0]), float(phi[1]), float(phi[2])]
        for i in range(d):
            Xty[i] += row[i] * y
            for j in range(d):
                XtX[i][j] += row[i] * row[j]

    for i in range(1, d):
        XtX[i][i] += lam

    return _solve_linear_system(XtX, Xty)


def mg_predict_gain(phi: Sequence[float], theta: Sequence[float]) -> float:
    return theta[0] + theta[1] * phi[0] + theta[2] * phi[1] + theta[3] * phi[2]


def mg_cost_forecast(
    p_bar: float,
    l_bar: float,
    n: int,
    mu: float,
    prior_weight: float = 8.0,
) -> float:
    """Empirical-Bayes running token-cost forecast Eq. (10)."""
    if n < 0 or prior_weight < 0.0 or (n + prior_weight) <= 0.0:
        raise ValueError("Require n >= 0, prior_weight >= 0, n + prior_weight > 0")
    return max(1.0, p_bar + (n * l_bar + prior_weight * mu) / (n + prior_weight))


def mg_select_next_question(
    questions: Sequence[Dict[str, Any]],
    theta: Sequence[float],
    budget: float,
    mu: float,
) -> Dict[str, Any]:
    """Forecast-based admission F(s) and greedy ratio selection Eqs. (11)-(12)."""
    if budget < 0.0:
        raise ValueError("Remaining budget must be >= 0")

    eligible: List[Dict[str, Any]] = []
    for idx, q in enumerate(questions):
        n = int(q["n"])
        m_cap = int(q["cap"])
        c_hat = mg_cost_forecast(q["p_bar"], q["l_bar"], n, mu)
        if n < m_cap and c_hat <= budget:
            g_hat = mg_predict_gain(q["phi"], theta)
            eligible.append({
                "index": idx,
                "pred_gain": g_hat,
                "cost_hat": c_hat,
                "ratio": g_hat / c_hat,
            })

    if not eligible:
        return {"eligible_indices": [], "selected": None}

    # Greedy argmax over ratio, tie-broken by smallest question index
    best = max(eligible, key=lambda item: (item["ratio"], -item["index"]))
    return {
        "eligible_indices": [e["index"] for e in eligible],
        "selected": best,
    }


def mg_error_bounds(
    eps_g: float,
    rho: float,
    C_min: float,
    Q: int,
    E_tau: float,
) -> Dict[str, float]:
    """Propositions 4 & 5 theoretical error bounds (Eqs. 21-22)."""
    if eps_g < 0.0 or not (0.0 <= rho < 1.0) or C_min <= 0.0 or Q <= 0 or E_tau < 0.0:
        raise ValueError("Invalid error bound parameters")
    prop4_acc_err = eps_g * E_tau / Q
    prop5_step_gap = 2.0 * (eps_g + rho) / ((1.0 - rho) * C_min)
    return {
        "prop4_acc_error_bound": prop4_acc_err,
        "prop5_step_ratio_gap_bound": prop5_step_gap,
    }


# =============================================================================
# DETERMINISTIC SELFTEST SUITE (12/12)
# =============================================================================

def run_selftests() -> None:
    # 1. LEO 400 km circular orbit
    r_leo = R_EARTH + 400_000.0
    st1 = orbital_kepler_state(r=r_leo)
    assert abs(st1["v_circ_m_s"] - 7668.558175) < 1e-4
    assert abs(st1["v_esc_m_s"] - 10844.978976) < 1e-4
    assert abs(st1["period_s"] - 5553.624271) < 1e-4
    assert abs(st1["specific_energy_J_kg"] - (-29_403_392.245)) < 1e-2

    # 2. Coplanar Hohmann transfer LEO 400 km -> GEO 35,786 km
    r_geo = R_EARTH + 35_786_000.0
    h2 = orbital_hohmann_transfer(r_leo, r_geo)
    assert abs(h2["a_t_m"] - 24_471_137.0) < 1e-6
    assert abs(h2["dv1_m_s"] - 2397.472517) < 1e-4
    assert abs(h2["dv2_m_s"] - 1456.486700) < 1e-4
    assert abs(h2["dv_total_m_s"] - 3853.959216) < 1e-4
    assert abs(h2["t_transfer_s"] - 19048.562510) < 1e-4

    # 3. 28.5 deg inclination change at GEO (pure vs combined apogee burn)
    pc3 = orbital_plane_change(v=h2["v_c2_m_s"], delta_i_deg=28.5, v_after=h2["v_t2_m_s"])
    assert abs(pc3["dv_pure_m_s"] - 1513.676002) < 1e-4
    assert pc3["dv_combined_m_s"] is not None
    assert abs(pc3["dv_combined_m_s"] - 1824.062867) < 1e-4

    # 4. 2-stage rocket Tsiolkovsky delta-v
    rk4 = rocket_tsiolkovsky_multistage([
        (300.0, 500_000.0, 100_000.0),
        (350.0, 75_000.0, 15_000.0),
    ])
    assert abs(rk4["stages"][0]["dv_m_s"] - 4734.958291) < 1e-4
    assert abs(rk4["stages"][1]["dv_m_s"] - 5524.118006) < 1e-4
    assert abs(rk4["dv_total_m_s"] - 10259.076298) < 1e-4

    # 5. Nyquist-Shannon aliasing fold & DFT resolution
    al1 = dsp_nyquist_aliasing(f0=700.0, fs=1000.0, N_fft=1000)
    al2 = dsp_nyquist_aliasing(f0=1200.0, fs=1000.0, N_fft=512)
    al3 = dsp_nyquist_aliasing(f0=2500.0, fs=1000.0, N_fft=1000)
    assert abs(al1["f_alias_Hz"] - 300.0) < 1e-9 and abs(al1["df_Hz"] - 1.0) < 1e-9
    assert abs(al2["f_alias_Hz"] - 200.0) < 1e-9 and abs(al2["df_Hz"] - 1.953125) < 1e-9
    assert abs(al3["f_alias_Hz"] - 500.0) < 1e-9

    # 6. Analog Butterworth vs Chebyshev Type I order for identical specs
    bw6 = dsp_butterworth_order(fp=1000.0, fs=2000.0, Ap_db=1.0, As_db=40.0)
    ch6 = dsp_chebyshev1_order(fp=1000.0, fs=2000.0, Ap_db=1.0, As_db=40.0)
    assert bw6["N"] == 8 and abs(bw6["wc_min_rad_s"] - 6836.856289) < 1e-4
    assert abs(bw6["wc_max_rad_s"] - 7066.633673) < 1e-4
    assert ch6["N"] == 5 and ch6["N"] < bw6["N"]
    assert abs(ch6["eps"] - 0.50884714) < 1e-6
    assert abs(ch6["As_actual_db"] - 45.306046) < 1e-4

    # 7. Bilinear transform frequency pre-warping & inverse
    bl7 = dsp_bilinear_prewarp(f_d=2000.0, f_s=10000.0)
    assert abs(bl7["Omega_a_rad_s"] - 14530.850560) < 1e-4
    assert abs(bl7["f_a_equiv_Hz"] - 2312.656694) < 1e-4
    assert abs(bl7["f_d_inv_Hz"] - 2000.0) < 1e-9

    # 8. Marginal-Gain challenger set S(z) & 3-feature phi(z)
    c_unim = mg_challenger_and_features(["A", "A", "A", "A"])
    assert c_unim["leader"] == "A" and c_unim["challengers"] == set() and c_unim["phi"] == [0.125, 1.0, 1.0]
    c_tie = mg_challenger_and_features(["A", "A", "B", "B"])
    assert c_tie["leader"] == "A" and c_tie["challengers"] == {"B"} and c_tie["phi"] == [0.125, 0.0, 0.0]
    c_32_b = mg_challenger_and_features(["B", "A", "A", "B", "A"])
    assert c_32_b["leader"] == "A" and c_32_b["challengers"] == {"B"}
    c_32_a = mg_challenger_and_features(["A", "A", "A", "B", "B"])
    assert c_32_a["leader"] == "A" and c_32_a["challengers"] == set()
    c_none = mg_challenger_and_features([None, None, None, None])
    assert c_none["leader"] is None and c_none["challengers"] == set()

    # 9. Closed-form 4x4 ridge gain estimator Eq. (20) & normal-equation residual
    train_phi = [
        [0.125, 0.0, 0.0],
        [0.125, 0.5, 1.0],
        [0.125, 1.0, 1.0],
        [0.1875, 0.0, 0.0],
        [0.1875, 0.3333333333, 1.0],
        [0.25, 0.0, 1.0],
        [0.25, 0.5, 0.0],
        [0.25, 0.75, 1.0],
    ]
    train_y = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0]
    theta9 = mg_fit_ridge_gain(train_phi, train_y, lam=10.0)
    assert len(theta9) == 4
    # Verify exact normal equations (X^T X + diag(0, 10, 10, 10)) theta = X^T y
    for j in range(4):
        lhs = sum(
            (1.0 if j == 0 else p[j - 1]) * mg_predict_gain(p, theta9)
            for p in train_phi
        ) + (0.0 if j == 0 else 10.0 * theta9[j])
        rhs = sum((1.0 if j == 0 else p[j - 1]) * y for p, y in zip(train_phi, train_y))
        assert abs(lhs - rhs) < 1e-12

    # 10. Empirical-Bayes cost forecast Eq. (10) & greedy admission/selection Eqs. (11)-(12)
    theta_bench = [0.15171434, -0.0029086, -0.03130052, -0.03947787]
    qs = [
        {"n": 4, "cap": 16, "p_bar": 150.0, "l_bar": 300.0, "phi": [4 / 32.0, 0.0, 0.0]},
        {"n": 4, "cap": 16, "p_bar": 150.0, "l_bar": 900.0, "phi": [4 / 32.0, 0.0, 0.0]},
        {"n": 6, "cap": 16, "p_bar": 150.0, "l_bar": 200.0, "phi": [6 / 32.0, 1.0, 1.0]},
    ]
    sel10 = mg_select_next_question(qs, theta_bench, budget=600.0, mu=400.0)
    assert sel10["eligible_indices"] == [0, 2]
    assert sel10["selected"]["index"] == 0
    assert abs(sel10["selected"]["cost_hat"] - (150.0 + (4 * 300.0 + 8 * 400.0) / 12.0)) < 1e-9
    assert abs(sel10["selected"]["ratio"] - 0.00029294) < 1e-6

    # 11. Propositions 4 & 5 theoretical error bounds (Eqs. 21-22)
    b11 = mg_error_bounds(eps_g=0.05, rho=0.10, C_min=500.0, Q=200, E_tau=800.0)
    assert abs(b11["prop4_acc_error_bound"] - 0.20) < 1e-12
    assert abs(b11["prop5_step_ratio_gap_bound"] - (2.0 * 0.15 / (0.9 * 500.0))) < 1e-12

    # 12. Domain guards reject invalid orbital, DSP & marginal-gain inputs
    invalid_calls = [
        lambda: orbital_kepler_state(r=-1.0),
        lambda: rocket_tsiolkovsky_multistage([(300.0, 100.0, 200.0)]),
        lambda: dsp_butterworth_order(fp=2000.0, fs=1000.0, Ap_db=1.0, As_db=40.0),
        lambda: dsp_bilinear_prewarp(f_d=5000.0, f_s=10000.0),
        lambda: mg_challenger_and_features([]),
        lambda: mg_error_bounds(eps_g=0.05, rho=1.0, C_min=500.0, Q=10, E_tau=10.0),
    ]
    for fn in invalid_calls:
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError for invalid domain input"

    print("WAVE197_ORBITAL_DSP_MARGINAL_V10_184: 12/12 SELFTESTS PASSED")


if __name__ == "__main__":
    run_selftests()
