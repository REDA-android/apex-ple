"""
APEX-HERMES v10.179 (Wave 192) — Deterministic Verification Guards:
  1. Structural Dynamics & Mechanical Vibrations (SI)
     - SDOF damped free vibration (wn, fn, cc, zeta, wd, exact log decrement & inverse)
     - Harmonic Dynamic Magnification Factor M(beta, zeta) with exact peak shift beta_max
       and zeta >= 1/sqrt(2) monotonic guard
     - Vibration isolation transmissibility Tr(beta, zeta) with exact beta=sqrt(2) crossover
     - Euler-Bernoulli uniform beam fundamental frequency (pinned-pinned & cantilever) +
       Dunkerley lower-bound frequency combination
     - References: MIT OCW 2.003J, Engineering LibreTexts (Hallauer 9.5/10.2, Cal Poly 06/09),
       UofA Vibrations (Dunkerley), Rao / Chopra / Thomson
  2. ASHRAE Fundamentals Ch. 1 Psychrometrics & Moist Air Thermodynamics (SI)
     - Hyland-Wexler (1983) saturation vapor pressure over liquid (0..200 C) & ice (-100..0 C)
       in Pa + IAPWS-95 (Wagner & Pruss 2002) liquid cross-check
     - Humidity ratio W, degree of saturation mu vs RH phi, moist air enthalpy h [kJ/kg_da],
       specific volume v [m^3/kg_da], density rho_ma, and monotonic-bisection dew/frost point
       handling the 0.0644 Pa ice/liquid jump at 0 C with strict t_dp <= t_db guard
  3. BMA-GAI: Test-Time Scaling via Budgeted Multi-Attribute Verification (arXiv:2609.34322)
     - Anytime-valid certification lower bound L_{q,m}, dual-interval [ell, u] allocation,
       heterogeneous attribute cost proxy H_q^-, H_q^+, P_t dominance arm selection Eq. (6),
       affordability filter M_t, and sparse exploration fallback.

Pure Python 3 standard library only (zero external dependencies).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# ============================================================================
# PART 1: STRUCTURAL DYNAMICS & MECHANICAL VIBRATIONS (SI)
# ============================================================================
CANTILEVER_LAMBDA_1: float = 1.875104068711961  # First root of cos(l)*cosh(l) + 1 = 0


@dataclass(frozen=True)
class SdofFreeVibrationResult:
    omega_n_rad_s: float
    freq_n_hz: float
    c_critical_n_s_m: float
    zeta: float
    regime: str  # "UNDAMPED", "UNDERDAMPED", "CRITICALLY_DAMPED", "OVERDAMPED"
    omega_d_rad_s: Optional[float]
    period_d_s: Optional[float]
    log_decrement_exact: Optional[float]
    log_decrement_small_approx: Optional[float]


def vib_sdof_free(mass_kg: float, stiffness_n_m: float, damping_n_s_m: float) -> SdofFreeVibrationResult:
    """Compute SDOF damped free-vibration parameters with exact logarithmic decrement."""
    if mass_kg <= 0.0 or stiffness_n_m <= 0.0 or damping_n_s_m < 0.0:
        raise ValueError("Require mass_kg > 0, stiffness_n_m > 0, damping_n_s_m >= 0")

    wn = math.sqrt(stiffness_n_m / mass_kg)
    fn = wn / (2.0 * math.pi)
    cc = 2.0 * math.sqrt(stiffness_n_m * mass_kg)
    zeta = damping_n_s_m / cc

    if zeta == 0.0:
        regime = "UNDAMPED"
        wd: Optional[float] = wn
        td: Optional[float] = 2.0 * math.pi / wn
        delta_ex: Optional[float] = 0.0
        delta_app: Optional[float] = 0.0
    elif zeta < 1.0:
        regime = "UNDERDAMPED"
        s = math.sqrt(1.0 - zeta * zeta)
        wd = wn * s
        td = 2.0 * math.pi / wd
        delta_ex = (2.0 * math.pi * zeta) / s
        delta_app = 2.0 * math.pi * zeta
    elif math.isclose(zeta, 1.0, abs_tol=1e-12):
        regime = "CRITICALLY_DAMPED"
        wd = None
        td = None
        delta_ex = None
        delta_app = None
    else:
        regime = "OVERDAMPED"
        wd = None
        td = None
        delta_ex = None
        delta_app = None

    return SdofFreeVibrationResult(
        omega_n_rad_s=wn,
        freq_n_hz=fn,
        c_critical_n_s_m=cc,
        zeta=zeta,
        regime=regime,
        omega_d_rad_s=wd,
        period_d_s=td,
        log_decrement_exact=delta_ex,
        log_decrement_small_approx=delta_app,
    )


def vib_zeta_from_log_decrement(delta: float) -> float:
    """Exact inverse: zeta = delta / sqrt(4*pi^2 + delta^2)."""
    if delta < 0.0:
        raise ValueError(f"Logarithmic decrement delta must be >= 0, got {delta}")
    return delta / math.sqrt(4.0 * math.pi * math.pi + delta * delta)


@dataclass(frozen=True)
class HarmonicResponseResult:
    beta: float
    zeta: float
    magnification_m: float
    transmissibility_tr: float
    beta_peak: float
    m_peak: float
    in_isolation_region: bool
    damping_worsens_isolation: bool


def vib_harmonic_response(beta: float, zeta: float) -> HarmonicResponseResult:
    """Harmonic Dynamic Magnification Factor M(beta, zeta) and Transmissibility Tr(beta, zeta)."""
    if beta < 0.0 or zeta < 0.0:
        raise ValueError("Require beta >= 0 and zeta >= 0")

    denom = math.hypot(1.0 - beta * beta, 2.0 * zeta * beta)
    if denom == 0.0:
        m_val = math.inf
        tr_val = math.inf
    else:
        m_val = 1.0 / denom
        tr_val = math.hypot(1.0, 2.0 * zeta * beta) / denom

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if zeta == 0.0:
        beta_peak = 1.0
        m_peak = math.inf
    elif zeta < inv_sqrt2:
        beta_peak = math.sqrt(1.0 - 2.0 * zeta * zeta)
        m_peak = 1.0 / (2.0 * zeta * math.sqrt(1.0 - zeta * zeta))
    else:
        beta_peak = 0.0
        m_peak = 1.0

    in_iso = beta > math.sqrt(2.0)
    return HarmonicResponseResult(
        beta=beta,
        zeta=zeta,
        magnification_m=m_val,
        transmissibility_tr=tr_val,
        beta_peak=beta_peak,
        m_peak=m_peak,
        in_isolation_region=in_iso,
        damping_worsens_isolation=in_iso,
    )


def vib_euler_bernoulli_beam_omega1(
    youngs_modulus_pa: float,
    moment_of_inertia_m4: float,
    density_kg_m3: float,
    area_m2: float,
    length_m: float,
    boundary: str = "cantilever",
) -> Tuple[float, float]:
    """Uniform Euler-Bernoulli beam fundamental natural frequency (omega_1 [rad/s], f_1 [Hz])."""
    if min(youngs_modulus_pa, moment_of_inertia_m4, density_kg_m3, area_m2, length_m) <= 0.0:
        raise ValueError("All beam physical parameters must be > 0")
    b = boundary.lower()
    if b in ("simply_supported", "pinned_pinned"):
        lam1 = math.pi
    elif b in ("cantilever", "fixed_free"):
        lam1 = CANTILEVER_LAMBDA_1
    else:
        raise ValueError(f"Unsupported boundary condition: {boundary}")

    omega1 = (lam1 * lam1) * math.sqrt(
        (youngs_modulus_pa * moment_of_inertia_m4) / (density_kg_m3 * area_m2 * (length_m ** 4))
    )
    return omega1, omega1 / (2.0 * math.pi)


def vib_dunkerley_lower_bound(subsystem_omegas: Sequence[float]) -> float:
    """Dunkerley's lower-bound estimate: omega_sys = (sum(1/omega_i^2))^(-1/2)."""
    if not subsystem_omegas:
        raise ValueError("subsystem_omegas must be non-empty")
    inv_sq = 0.0
    for w in subsystem_omegas:
        if w <= 0.0:
            raise ValueError(f"Each subsystem omega must be > 0, got {w}")
        inv_sq += 1.0 / (w * w)
    return 1.0 / math.sqrt(inv_sq)


# ============================================================================
# PART 2: ASHRAE FUNDAMENTALS CH. 1 PSYCHROMETRICS (SI)
# ============================================================================
# Hyland & Wexler (1983) / ASHRAE Fundamentals Ch. 1 constants in Pa
_HW_ICE = (
    -5.6745359e3,
    6.3925247e0,
    -9.6778430e-3,
    6.2215701e-7,
    2.0747825e-9,
    -9.4840240e-13,
    4.1635019e0,
)
_HW_LIQ = (
    -5.8002206e3,
    1.3914993e0,
    -4.8640239e-2,
    4.1764768e-5,
    -1.4452093e-8,
    6.5459673e0,
)


def psychro_pws_pa(t_c: float) -> float:
    """ASHRAE Hyland-Wexler (1983) saturation vapor pressure p_ws [Pa] for -100 <= t_c <= 200."""
    if not (-100.0 <= t_c <= 200.0):
        raise ValueError(f"Temperature t_c={t_c} outside valid [-100, 200] C range")
    tk = t_c + 273.15
    if t_c < 0.0:
        c1, c2, c3, c4, c5, c6, c7 = _HW_ICE
        ln_p = (
            c1 / tk
            + c2
            + c3 * tk
            + c4 * tk * tk
            + c5 * (tk ** 3)
            + c6 * (tk ** 4)
            + c7 * math.log(tk)
        )
    else:
        c8, c9, c10, c11, c12, c13 = _HW_LIQ
        ln_p = (
            c8 / tk
            + c9
            + c10 * tk
            + c11 * tk * tk
            + c12 * (tk ** 3)
            + c13 * math.log(tk)
        )
    return math.exp(ln_p)


def psychro_pws_iapws95_pa(t_c: float) -> float:
    """IAPWS-95 (Wagner & Pruss 2002) liquid saturation vapor pressure [Pa] for 0.01..373.946 C."""
    tk = t_c + 273.15
    tc = 647.096
    pc = 22.064e6
    if not (273.16 - 1e-9 <= tk <= tc):
        raise ValueError(f"IAPWS-95 requires 273.16 <= T <= 647.096 K, got {tk}")
    nu = 1.0 - tk / tc
    rhs = (tc / tk) * (
        -7.85951783 * nu
        + 1.84408259 * (nu ** 1.5)
        - 11.7866497 * (nu ** 3.0)
        + 22.6807411 * (nu ** 3.5)
        - 15.9618719 * (nu ** 4.0)
        + 1.80122502 * (nu ** 7.5)
    )
    return pc * math.exp(rhs)


def psychro_dew_point_c(pw_pa: float, t_db_c: float) -> float:
    """Monotonic bisection for dew/frost point t_dp [C] handling the 0 C ice/liquid jump."""
    pws_db = psychro_pws_pa(t_db_c)
    if pw_pa <= 0.0 or pw_pa > pws_db * (1.0 + 1e-12):
        raise ValueError(f"Require 0 < pw_pa <= pws(t_db), got pw={pw_pa}, pws={pws_db}")
    pw_clamped = min(pw_pa, pws_db)
    if math.isclose(pw_clamped, pws_db, rel_tol=1e-12):
        return t_db_c

    pws_ice_0 = psychro_pws_pa(-1e-12)
    pws_liq_0 = psychro_pws_pa(0.0)
    if pws_ice_0 <= pw_clamped <= pws_liq_0:
        return min(0.0, t_db_c)

    if pw_clamped > pws_liq_0:
        lo, hi = 0.0, t_db_c
    else:
        lo, hi = -100.0, min(t_db_c, -1e-12)

    if pw_clamped < psychro_pws_pa(lo):
        raise ValueError("pw_pa below -100 C frost-point domain")

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if psychro_pws_pa(mid) < pw_clamped:
            lo = mid
        else:
            hi = mid
        if abs(hi - lo) < 1e-11:
            break
    t_dp = 0.5 * (lo + hi)
    return min(t_dp, t_db_c)


@dataclass(frozen=True)
class MoistAirStateResult:
    t_db_c: float
    rh_frac: float
    p_kpa: float
    pws_pa: float
    pw_pa: float
    humidity_ratio_w: float
    degree_of_saturation_mu: float
    enthalpy_kj_kgda: float
    specific_volume_m3_kgda: float
    moist_density_kg_m3: float
    dew_point_c: Optional[float]


def psychro_moist_air_state(t_db_c: float, rh_frac: float, p_kpa: float = 101.325) -> MoistAirStateResult:
    """Compute ASHRAE Fundamentals Ch. 1 moist air state in SI units."""
    if p_kpa <= 0.0:
        raise ValueError(f"Pressure p_kpa must be > 0, got {p_kpa}")
    if not (0.0 <= rh_frac <= 1.0):
        raise ValueError(f"Relative humidity rh_frac must be in [0, 1], got {rh_frac}")

    p_pa = p_kpa * 1000.0
    pws = psychro_pws_pa(t_db_c)
    pw = rh_frac * pws
    if pw >= p_pa:
        raise ValueError(f"Partial vapor pressure pw={pw} Pa >= total pressure {p_pa} Pa")

    w = 0.621945 * pw / (p_pa - pw)
    ws = 0.621945 * pws / (p_pa - pws) if pws < p_pa else math.inf
    mu = w / ws if math.isfinite(ws) and ws > 0.0 else 0.0
    h = 1.006 * t_db_c + w * (2501.0 + 1.86 * t_db_c)
    v = (0.287042 * (t_db_c + 273.15) * (1.0 + 1.607858 * w)) / p_kpa
    rho_ma = (1.0 + w) / v
    t_dp: Optional[float] = psychro_dew_point_c(pw, t_db_c) if pw > 0.0 else None

    return MoistAirStateResult(
        t_db_c=t_db_c,
        rh_frac=rh_frac,
        p_kpa=p_kpa,
        pws_pa=pws,
        pw_pa=pw,
        humidity_ratio_w=w,
        degree_of_saturation_mu=mu,
        enthalpy_kj_kgda=h,
        specific_volume_m3_kgda=v,
        moist_density_kg_m3=rho_ma,
        dew_point_c=t_dp,
    )


# ============================================================================
# PART 3: BMA-GAI — BUDGETED MULTI-ATTRIBUTE VERIFICATION (arXiv:2609.34322)
# ============================================================================
@dataclass(frozen=True)
class BmaGaiDecision:
    q_next: Optional[int]
    m_next: Optional[int]
    p_t_set: Tuple[int, ...]
    affordable_attrs: Tuple[int, ...]
    certified_arms: Tuple[int, ...]
    h_minus: Tuple[float, ...]
    h_plus: Tuple[float, ...]
    used_sparse_fallback: bool


def bmagai_cert_lower_bound(
    mean: float,
    n_samples: int,
    num_arms: int,
    num_attrs: int,
    delta: float = 0.05,
    sigma: float = 0.5,
) -> float:
    """Anytime-valid union-bounded Hoeffding lower confidence bound L_{q,m}(t)."""
    if n_samples <= 0:
        return 0.0
    radius = sigma * math.sqrt(
        (2.0 * math.log((2.0 * num_arms * num_attrs * n_samples * (n_samples + 1)) / delta))
        / n_samples
    )
    return max(0.0, mean - radius)


def bmagai_alloc_bounds(
    mean: float,
    n_samples: int,
    c_alloc: float = 1.0,
    sigma: float = 0.5,
) -> Tuple[float, float]:
    """Dual allocation interval [ell_{q,m}, u_{q,m}] (separate from certification rule)."""
    if n_samples <= 0:
        return 0.0, 1.0
    radius = sigma * math.sqrt(
        (2.0 * c_alloc * math.log(max(math.e, float(n_samples + 1)))) / n_samples
    )
    return max(0.0, mean - radius), min(1.0, mean + radius)


def _cost_proxy(cost_m: float, gap: float, sigma: float = 0.5) -> float:
    if gap <= 0.0:
        return math.inf
    return (2.0 * sigma * sigma * cost_m) / (gap * gap)


def bmagai_select_next(
    counts: Sequence[Sequence[int]],
    sums: Sequence[Sequence[float]],
    thresholds: Sequence[float],
    costs: Sequence[float],
    budget_total: float,
    budget_spent: float,
    active_arms: Optional[Sequence[int]] = None,
    delta: float = 0.05,
    sigma: float = 0.5,
    c_alloc: float = 1.0,
) -> BmaGaiDecision:
    """One decision step of BMA-GAI (arXiv:2609.34322): certification, P_t arm & attribute selection."""
    q_count = len(counts)
    m_count = len(thresholds)
    if q_count == 0 or m_count == 0:
        raise ValueError("Require at least 1 arm and 1 attribute")
    if len(sums) != q_count or len(costs) != m_count:
        raise ValueError("Dimension mismatch in counts, sums, thresholds, or costs")
    if not (0.0 < delta < 1.0) or sigma <= 0.0:
        raise ValueError("Require 0 < delta < 1 and sigma > 0")
    if any(c <= 0.0 for c in costs):
        raise ValueError("All attribute costs must be > 0")

    active = list(range(q_count)) if active_arms is None else list(active_arms)
    affordable = tuple(m for m in range(m_count) if budget_spent + costs[m] <= budget_total + 1e-12)

    l_cert: List[List[float]] = [[0.0] * m_count for _ in range(q_count)]
    ell_mat: List[List[float]] = [[0.0] * m_count for _ in range(q_count)]
    u_mat: List[List[float]] = [[1.0] * m_count for _ in range(q_count)]
    h_minus_all: List[float] = [math.inf] * q_count
    h_plus_all: List[float] = [math.inf] * q_count

    certified: List[int] = []
    remaining_active: List[int] = []

    for q in active:
        is_cert = True
        hm = 0.0
        hp = 0.0
        for m in range(m_count):
            n_qm = counts[q][m]
            mean_qm = (sums[q][m] / n_qm) if n_qm > 0 else 0.0
            l_val = bmagai_cert_lower_bound(mean_qm, n_qm, q_count, m_count, delta, sigma)
            ell_val, u_val = bmagai_alloc_bounds(mean_qm, n_qm, c_alloc, sigma)
            l_cert[q][m] = l_val
            ell_mat[q][m] = ell_val
            u_mat[q][m] = u_val
            if l_val < thresholds[m]:
                is_cert = False
            hm += _cost_proxy(costs[m], u_val - thresholds[m], sigma)
            hp += _cost_proxy(costs[m], ell_val - thresholds[m], sigma)
        h_minus_all[q] = hm
        h_plus_all[q] = hp
        if is_cert:
            certified.append(q)
        else:
            remaining_active.append(q)

    if not remaining_active or not affordable:
        return BmaGaiDecision(
            q_next=None,
            m_next=None,
            p_t_set=(),
            affordable_attrs=affordable,
            certified_arms=tuple(certified),
            h_minus=tuple(h_minus_all),
            h_plus=tuple(h_plus_all),
            used_sparse_fallback=False,
        )

    min_h_plus = min(h_plus_all[q] for q in remaining_active)
    if math.isfinite(min_h_plus):
        p_t = tuple(q for q in remaining_active if h_minus_all[q] <= min_h_plus + 1e-12)
        if p_t:
            q_pick = min(p_t)
            unresolved_aff = [m for m in affordable if l_cert[q_pick][m] < thresholds[m]]
            if unresolved_aff:
                m_pick = max(
                    unresolved_aff,
                    key=lambda m: (
                        _cost_proxy(costs[m], max(1e-9, u_mat[q_pick][m] - thresholds[m]), sigma)
                        / max(1, counts[q_pick][m]),
                        -m,
                    ),
                )
                return BmaGaiDecision(
                    q_next=q_pick,
                    m_next=m_pick,
                    p_t_set=p_t,
                    affordable_attrs=affordable,
                    certified_arms=tuple(certified),
                    h_minus=tuple(h_minus_all),
                    h_plus=tuple(h_plus_all),
                    used_sparse_fallback=False,
                )

    # Sparse exploration fallback: least-sampled affordable pair (q, m)
    best_pair = min(
        ((counts[q][m], q, m) for q in remaining_active for m in affordable),
        key=lambda t: (t[0], t[1], t[2]),
    )
    return BmaGaiDecision(
        q_next=best_pair[1],
        m_next=best_pair[2],
        p_t_set=(),
        affordable_attrs=affordable,
        certified_arms=tuple(certified),
        h_minus=tuple(h_minus_all),
        h_plus=tuple(h_plus_all),
        used_sparse_fallback=True,
    )


# ============================================================================
# DETERMINISTIC SELF-TESTS (12/12)
# ============================================================================
def _run_selftests() -> None:
    # 1. SDOF damped free vibration & exact inverse log decrement
    v1 = vib_sdof_free(10.0, 4000.0, 120.0)
    assert math.isclose(v1.omega_n_rad_s, 20.0, abs_tol=1e-12)
    assert math.isclose(v1.freq_n_hz, 3.183098861838, abs_tol=1e-9)
    assert math.isclose(v1.zeta, 0.3, abs_tol=1e-12)
    assert v1.regime == "UNDERDAMPED"
    assert v1.omega_d_rad_s is not None and math.isclose(v1.omega_d_rad_s, 19.078784028339, abs_tol=1e-9)
    assert v1.log_decrement_exact is not None and math.isclose(v1.log_decrement_exact, 1.975970365149, abs_tol=1e-9)
    assert math.isclose(vib_zeta_from_log_decrement(v1.log_decrement_exact), 0.3, abs_tol=1e-12)

    # 2. Harmonic forced response: exact peak shift beta_max & zeta >= 1/sqrt(2) monotonic guard
    v2 = vib_harmonic_response(1.0 / math.sqrt(2.0), 0.5)
    assert math.isclose(v2.beta_peak, 1.0 / math.sqrt(2.0), abs_tol=1e-12)
    assert math.isclose(v2.m_peak, 2.0 / math.sqrt(3.0), abs_tol=1e-12)
    assert math.isclose(v2.magnification_m, v2.m_peak, abs_tol=1e-12)
    v2_high = vib_harmonic_response(1.0, 0.8)
    assert v2_high.beta_peak == 0.0 and v2_high.m_peak == 1.0
    assert math.isclose(v2_high.magnification_m, 0.625, abs_tol=1e-12)

    # 3. Vibration isolation transmissibility crossover at sqrt(2) & higher-zeta penalty
    for z in (0.0, 0.1, 0.3, 0.5):
        vc = vib_harmonic_response(math.sqrt(2.0), z)
        assert math.isclose(vc.transmissibility_tr, 1.0, abs_tol=1e-12)
    t_01 = vib_harmonic_response(2.0, 0.1)
    t_03 = vib_harmonic_response(2.0, 0.3)
    t_05 = vib_harmonic_response(2.0, 0.5)
    assert t_01.in_isolation_region and t_01.damping_worsens_isolation
    assert math.isclose(t_01.transmissibility_tr, 0.355861707107, abs_tol=1e-9)
    assert math.isclose(t_03.transmissibility_tr, 0.483442318272, abs_tol=1e-9)
    assert math.isclose(t_05.transmissibility_tr, 0.620173672946, abs_tol=1e-9)
    assert t_01.transmissibility_tr < t_03.transmissibility_tr < t_05.transmissibility_tr

    # 4. Euler-Bernoulli uniform beam + Dunkerley lower bound
    w_ss, f_ss = vib_euler_bernoulli_beam_omega1(2e11, 1e-6, 7850.0, 2e-3, 2.0, "simply_supported")
    w_cant, f_cant = vib_euler_bernoulli_beam_omega1(2e11, 1e-6, 7850.0, 2e-3, 2.0, "cantilever")
    assert math.isclose(w_ss, 278.486999310621, abs_tol=1e-7)
    assert math.isclose(w_cant, 99.210110341085, abs_tol=1e-7)
    w_tip = math.sqrt((3.0 * 2e11 * 1e-6 / (2.0 ** 3)) / 50.0)
    w_dunk = vib_dunkerley_lower_bound([w_cant, w_tip])
    assert math.isclose(w_dunk, 36.078159417808, abs_tol=1e-7)
    assert w_dunk < 36.138030308721  # Strict lower bound vs exact transcendental root

    # 5. ASHRAE Hyland-Wexler vs IAPWS-95 cross-check across 0.01..100 C
    for t_chk in (0.01, 20.0, 25.0, 40.0, 100.0):
        hw = psychro_pws_pa(t_chk)
        iap = psychro_pws_iapws95_pa(t_chk)
        assert abs(hw - iap) / iap < 3e-4

    # 6. Psychrometric Benchmark B1 (Sea-level 25 C, 50% RH) & B2 (High-altitude 84 kPa)
    b1 = psychro_moist_air_state(25.0, 0.50, 101.325)
    assert math.isclose(b1.pws_pa, 3169.2165, abs_tol=1e-3)
    assert math.isclose(b1.humidity_ratio_w, 0.0098810, abs_tol=1e-6)
    assert math.isclose(b1.degree_of_saturation_mu, 0.492056, abs_tol=1e-5)
    assert math.isclose(b1.enthalpy_kj_kgda, 50.3220, abs_tol=1e-3)
    assert math.isclose(b1.specific_volume_m3_kgda, 0.858043, abs_tol=1e-5)
    assert b1.dew_point_c is not None and math.isclose(b1.dew_point_c, 13.8640, abs_tol=1e-3)
    assert b1.dew_point_c <= b1.t_db_c

    b2 = psychro_moist_air_state(25.0, 0.50, 84.0)
    assert math.isclose(b2.humidity_ratio_w, 0.0119582, abs_tol=1e-6)
    assert math.isclose(b2.enthalpy_kj_kgda, 55.6135, abs_tol=1e-3)
    assert math.isclose(b2.specific_volume_m3_kgda, 1.038417, abs_tol=1e-5)

    # 7. Psychrometric Benchmark B3 (Hot-humid 40 C, 80% RH) & B4 (Sub-freezing -10 C, 75% RH)
    b3 = psychro_moist_air_state(40.0, 0.80, 101.325)
    assert math.isclose(b3.humidity_ratio_w, 0.0385009, abs_tol=1e-6)
    assert math.isclose(b3.enthalpy_kj_kgda, 139.3951, abs_tol=1e-3)
    assert b3.dew_point_c is not None and math.isclose(b3.dew_point_c, 35.8775, abs_tol=1e-3)

    b4 = psychro_moist_air_state(-10.0, 0.75, 101.325)
    assert math.isclose(b4.pws_pa, 259.9029, abs_tol=1e-3)
    assert math.isclose(b4.humidity_ratio_w, 0.0011988, abs_tol=1e-6)
    assert math.isclose(b4.enthalpy_kj_kgda, -7.0841, abs_tol=1e-3)
    assert b4.dew_point_c is not None and math.isclose(b4.dew_point_c, -13.2008, abs_tol=1e-3)
    assert b4.dew_point_c <= b4.t_db_c

    # 8. Psychrometric 0 C discontinuity & saturation boundary guard
    b_sat = psychro_moist_air_state(20.0, 1.0, 101.325)
    assert b_sat.dew_point_c == 20.0
    t_gap = psychro_dew_point_c(611.18, 5.0)  # Inside the 0.0644 Pa ice/liquid gap at 0 C
    assert t_gap == 0.0

    # 9. BMA-GAI Test 1: Exact bounds & P_t dominance
    d9 = bmagai_select_next(
        counts=[[250, 250], [250, 250], [250, 250]],
        sums=[[225.0, 235.0], [100.0, 237.5], [157.5, 182.5]],
        thresholds=[0.60, 0.70],
        costs=[1.0, 4.0],
        budget_total=1000.0,
        budget_spent=0.0,
        delta=0.05,
    )
    assert d9.certified_arms == (0,)  # Arm 0 L=[0.7182, 0.7582] >= [0.60, 0.70]
    assert math.isinf(d9.h_minus[1]) and math.isinf(d9.h_plus[1])
    assert math.isclose(d9.h_minus[0], 25.3472, abs_tol=1e-2)
    assert math.isclose(d9.h_plus[0], 123.106, abs_tol=1e-1)
    assert d9.h_minus[2] > d9.h_plus[0]

    # 10. BMA-GAI Test 2: Uncertified dominance P_t=[0], q_next=0, m_next=1 (higher threshold)
    d10 = bmagai_select_next(
        counts=[[250, 250], [250, 250], [250, 250]],
        sums=[[225.0, 235.0], [100.0, 237.5], [157.5, 182.5]],
        thresholds=[0.60, 0.76],  # Arm 0 attr 1 L=0.7582 < 0.76 -> active & dominates P_t=(0,)
        costs=[1.0, 4.0],
        budget_total=1000.0,
        budget_spent=0.0,
        delta=0.05,
    )
    assert d10.p_t_set == (0,)
    assert d10.q_next == 0 and d10.m_next == 1
    assert not d10.used_sparse_fallback

    # 11. BMA-GAI Test 3: Hard budget affordability filter & sparse fallback
    d11 = bmagai_select_next(
        counts=[[2, 1], [1, 1]],
        sums=[[1.8, 0.9], [0.9, 0.9]],
        thresholds=[0.60, 0.60],
        costs=[1.0, 4.0],
        budget_total=50.0,
        budget_spent=48.0,
        delta=0.05,
    )
    assert d11.affordable_attrs == (0,)
    assert d11.used_sparse_fallback
    assert d11.q_next == 1 and d11.m_next == 0

    # 12. Domain validation guards
    for bad_call in (
        lambda: vib_sdof_free(0.0, 100.0, 1.0),
        lambda: vib_harmonic_response(-0.5, 0.1),
        lambda: vib_dunkerley_lower_bound([]),
        lambda: psychro_pws_pa(250.0),
        lambda: psychro_moist_air_state(25.0, 1.2, 101.325),
        lambda: bmagai_select_next([], [], [0.5], [1.0], 10.0, 0.0),
        lambda: bmagai_select_next([[1]], [[0.5]], [0.5], [-1.0], 10.0, 0.0),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError was not raised")
        except ValueError:
            pass

    print("WAVE 192 (v10.179) VIB + PSYCHRO + BMA-GAI SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    _run_selftests()
