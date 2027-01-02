"""APEX-HERMES v10.177 (Wave 190): Deterministic Verification Guards.

Modules included (pure Python 3 stdlib, zero external dependencies):
1. Compressible Aerodynamics & Propulsion (SI):
   - Isentropic ideal-gas flow (T0/T, p0/p, rho0/rho, acoustic speed a = sqrt(gamma*R*T))
   - Rankine-Hugoniot normal shock (strict supersonic M1 > 1 guard, p02/p01 < 1, T02/T01 == 1 check)
   - de Laval converging-diverging nozzle (A/A*, bracketed subsonic & supersonic roots, choked mdot/A*)
   - Tsiolkovsky rocket equation (exact g0 = 9.80665 m/s^2, ln vs log10 and missing-g0 trap guards)
   References: NASA Glenn Beginner's Guide, NIST CODATA g_n, Anderson 4e, Sutton & Biblarz 10e, MIT OCW 16.100/16.512.
2. Reliability Engineering & Queueing Theory (SI / Industrial):
   - Repairable availability (explicit MTTF vs MTBF=MTTF+MTTR guard against double-counting MTTR)
   - 2-parameter Weibull reliability R(t), CDF F(t), hazard h(t), and exact MTTF = eta*Gamma(1 + 1/beta)
   - System reliability: series, parallel, and k-out-of-n identical components (sum i=k..n guard)
   - Markovian queueing M/M/c (Erlang-C) with strict stability guard rho = lam/(c*mu) < 1 & M/M/1 reduction
   References: NIST/SEMATECH e-Handbook Ch. 8, O'Connor & Kleyner 6e, Ross 13e, Kleinrock Vol. I, MIT OCW 6.262.
3. SELFDOUBT Hedge-to-Verify Ratio & Two-Tier Cascade (arXiv:2604.06389):
   - Longest-match-first word-boundary regex hedge/verify counting & HVR(T) = h(T) / (v(T) + 1)
   - Additive batch z-score fusion s_SD(T) = z(-HVR) + z(V) & two-tier cascade (with Gemini Tier-1 bypass option)
   Reference: Pandey, Raghu, Pandey (2026), "SELFDOUBT: Uncertainty Quantification for Reasoning LLMs via the
   Hedge-to-Verify Ratio", arXiv:2604.06389.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

G0_SI: float = 9.80665  # Exact CODATA 2022 standard acceleration of gravity [m/s^2]

DEFAULT_HEDGE_MARKERS: Tuple[str, ...] = (
    "maybe", "perhaps", "not sure", "i think", "might be",
)
DEFAULT_VERIFY_MARKERS: Tuple[str, ...] = (
    "double-check", "let me verify", "confirmed", "checks out",
)


# =============================================================================
# 1. Compressible Aerodynamics & Propulsion (SI)
# =============================================================================

def isentropic_flow_si(
    mach: float,
    t_static_k: float,
    gamma: float = 1.4,
    r_spec_j_kg_k: float = 287.05,
) -> Dict[str, float]:
    """Compute calorically perfect isentropic ratios and acoustic/flow speed in SI."""
    if mach < 0.0 or t_static_k <= 0.0 or gamma <= 1.0 or r_spec_j_kg_k <= 0.0:
        raise ValueError("Require mach >= 0, t_static_k > 0, gamma > 1, r_spec > 0.")

    tau = 1.0 + 0.5 * (gamma - 1.0) * (mach ** 2)
    p0_over_p = tau ** (gamma / (gamma - 1.0))
    rho0_over_rho = tau ** (1.0 / (gamma - 1.0))
    a_m_s = math.sqrt(gamma * r_spec_j_kg_k * t_static_k)
    v_m_s = mach * a_m_s

    return {
        "t0_over_t": tau,
        "t_over_t0": 1.0 / tau,
        "p0_over_p": p0_over_p,
        "p_over_p0": 1.0 / p0_over_p,
        "rho0_over_rho": rho0_over_rho,
        "rho_over_rho0": 1.0 / rho0_over_rho,
        "a_m_s": a_m_s,
        "v_m_s": v_m_s,
        "t0_k": t_static_k * tau,
    }


def normal_shock_rankine_hugoniot(
    m1: float,
    gamma: float = 1.4,
) -> Dict[str, float]:
    """Compute Rankine-Hugoniot normal shock jump ratios with strict M1 > 1 guard."""
    if gamma <= 1.0:
        raise ValueError("gamma must be > 1.")
    if m1 <= 1.0:
        raise ValueError(f"Normal shock requires supersonic upstream flow (M1 > 1), got M1={m1}.")

    m1_sq = m1 ** 2
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0

    m2 = math.sqrt((1.0 + 0.5 * gm1 * m1_sq) / (gamma * m1_sq - 0.5 * gm1))
    p2_over_p1 = 1.0 + (2.0 * gamma / gp1) * (m1_sq - 1.0)
    rho2_over_rho1 = (gp1 * m1_sq) / (2.0 + gm1 * m1_sq)
    t2_over_t1 = p2_over_p1 / rho2_over_rho1
    p02_over_p01 = (
        (rho2_over_rho1 ** (gamma / gm1))
        * ((gp1 / (2.0 * gamma * m1_sq - gm1)) ** (1.0 / gm1))
    )
    t02_over_t01_check = t2_over_t1 * (
        (1.0 + 0.5 * gm1 * (m2 ** 2)) / (1.0 + 0.5 * gm1 * m1_sq)
    )

    return {
        "m2": m2,
        "p2_over_p1": p2_over_p1,
        "rho2_over_rho1": rho2_over_rho1,
        "t2_over_t1": t2_over_t1,
        "p02_over_p01": p02_over_p01,
        "t02_over_t01_check": t02_over_t01_check,
    }


def de_laval_nozzle_si(
    mach: float,
    p0_pa: float,
    t0_k: float,
    gamma: float = 1.4,
    r_spec_j_kg_k: float = 287.05,
) -> Dict[str, float]:
    """Compute de Laval area-Mach ratio, both bracketed Mach roots, and choked mass flux."""
    if mach <= 0.0 or p0_pa <= 0.0 or t0_k <= 0.0 or gamma <= 1.0 or r_spec_j_kg_k <= 0.0:
        raise ValueError("Require mach, p0_pa, t0_k, r_spec > 0 and gamma > 1.")

    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    exp_am = gp1 / (2.0 * gm1)

    def _area_ratio(m_val: float) -> float:
        return (1.0 / m_val) * ((2.0 / gp1) * (1.0 + 0.5 * gm1 * (m_val ** 2))) ** exp_am

    a_over_astar = _area_ratio(mach)
    mdot_max_over_astar = (
        (p0_pa / math.sqrt(t0_k))
        * math.sqrt(gamma / r_spec_j_kg_k)
        * ((2.0 / gp1) ** exp_am)
    )

    # Bracketed bisection for subsonic root on (0, 1) and supersonic root on (1, hi)
    if abs(a_over_astar - 1.0) <= 1e-14:
        m_sub, m_sup = 1.0, 1.0
    else:
        lo_s, hi_s = 1e-9, 1.0
        for _ in range(100):
            mid = 0.5 * (lo_s + hi_s)
            if _area_ratio(mid) > a_over_astar:
                lo_s = mid
            else:
                hi_s = mid
        m_sub = 0.5 * (lo_s + hi_s)

        lo_u, hi_u = 1.0, max(2.0, mach * 2.0)
        while _area_ratio(hi_u) < a_over_astar:
            hi_u *= 2.0
        for _ in range(100):
            mid = 0.5 * (lo_u + hi_u)
            if _area_ratio(mid) < a_over_astar:
                lo_u = mid
            else:
                hi_u = mid
        m_sup = 0.5 * (lo_u + hi_u)

    return {
        "a_over_astar": a_over_astar,
        "m_subsonic": m_sub,
        "m_supersonic": m_sup,
        "mdot_max_over_astar_kg_s_m2": mdot_max_over_astar,
    }


def tsiolkovsky_rocket_si(
    isp_s: float,
    m0_kg: float,
    mf_kg: float,
    g0_m_s2: float = G0_SI,
) -> Dict[str, float]:
    """Compute ideal rocket exhaust velocity and delta-v with exact g0 and ln guards."""
    if isp_s <= 0.0 or g0_m_s2 <= 0.0:
        raise ValueError("isp_s and g0_m_s2 must be > 0.")
    if not (m0_kg > mf_kg > 0.0):
        raise ValueError("Require m0_kg > mf_kg > 0.")

    mass_ratio = m0_kg / mf_kg
    v_e = isp_s * g0_m_s2
    delta_v = v_e * math.log(mass_ratio)
    log10_trap_dv = v_e * math.log10(mass_ratio)
    missing_g0_trap_dv = isp_s * math.log(mass_ratio)

    return {
        "mass_ratio": mass_ratio,
        "v_e_m_s": v_e,
        "delta_v_m_s": delta_v,
        "log10_trap_dv_m_s": log10_trap_dv,
        "missing_g0_trap_dv_m_s": missing_g0_trap_dv,
    }


# =============================================================================
# 2. Reliability Engineering & Queueing Theory (SI / Industrial)
# =============================================================================

def repairable_availability(
    uptime_h: float,
    mttr_h: float,
    uptime_is_mttf: bool = True,
) -> Dict[str, float]:
    """Compute inherent availability with explicit MTTF vs MTBF=MTTF+MTTR disambiguation."""
    if uptime_h <= 0.0 or mttr_h < 0.0:
        raise ValueError("uptime_h > 0 and mttr_h >= 0 required.")

    if uptime_is_mttf:
        mttf = uptime_h
        mtbf = mttf + mttr_h
        avail = mttf / mtbf
        double_count_trap = mtbf / (mtbf + mttr_h)
    else:
        # Caller explicitly treats MTBF as mean operating uptime excluding repair
        mttf = uptime_h
        mtbf = uptime_h + mttr_h
        avail = uptime_h / (uptime_h + mttr_h)
        double_count_trap = mtbf / (mtbf + mttr_h)

    return {
        "mttf_h": mttf,
        "mtbf_h": mtbf,
        "availability": avail,
        "double_count_trap_avail": double_count_trap,
    }


def weibull_reliability(
    eta: float,
    beta: float,
    t: float,
) -> Dict[str, float]:
    """Compute 2-parameter Weibull survival R(t), CDF F(t), hazard h(t), and exact MTTF."""
    if eta <= 0.0 or beta <= 0.0 or t < 0.0:
        raise ValueError("Require eta > 0, beta > 0, and t >= 0.")

    r_t = math.exp(-((t / eta) ** beta))
    f_t = 1.0 - r_t
    if t == 0.0:
        if beta > 1.0:
            h_t = 0.0
        elif beta == 1.0:
            h_t = 1.0 / eta
        else:
            h_t = math.inf
    else:
        h_t = (beta / eta) * ((t / eta) ** (beta - 1.0))
    mttf = eta * math.gamma(1.0 + 1.0 / beta)

    return {
        "r_t": r_t,
        "f_t": f_t,
        "h_t": h_t,
        "mttf": mttf,
    }


def system_reliability(
    component_reliabilities: Sequence[float],
    k_of_n: Optional[Tuple[int, int, float]] = None,
) -> Dict[str, float]:
    """Compute series, parallel, and optional k-out-of-n identical system reliability."""
    if not component_reliabilities:
        raise ValueError("component_reliabilities cannot be empty.")
    for r in component_reliabilities:
        if not (0.0 <= r <= 1.0):
            raise ValueError(f"Component reliability must lie in [0, 1], got {r}.")

    r_series = math.prod(component_reliabilities)
    r_parallel = 1.0 - math.prod(1.0 - r for r in component_reliabilities)
    out: Dict[str, float] = {
        "r_series": r_series,
        "r_parallel": r_parallel,
    }

    if k_of_n is not None:
        k, n, r_id = k_of_n
        if not (1 <= k <= n) or not (0.0 <= r_id <= 1.0):
            raise ValueError("Require 1 <= k <= n and 0 <= r_id <= 1 for k-out-of-n.")
        r_kn = sum(
            math.comb(n, i) * (r_id ** i) * ((1.0 - r_id) ** (n - i))
            for i in range(k, n + 1)
        )
        single_term_trap = math.comb(n, k) * (r_id ** k) * ((1.0 - r_id) ** (n - k))
        out["r_k_of_n"] = r_kn
        out["single_term_trap"] = single_term_trap
    return out


def queue_mmc_erlang_c(
    lam: float,
    mu: float,
    c_servers: int = 1,
) -> Dict[str, float]:
    """Compute M/M/c (Erlang-C) queueing metrics with strict stability guard rho < 1."""
    if lam <= 0.0 or mu <= 0.0 or c_servers < 1:
        raise ValueError("Require lam > 0, mu > 0, and integer c_servers >= 1.")

    a = lam / mu
    rho = lam / (c_servers * mu)
    if rho >= 1.0:
        raise ValueError(f"Unstable M/M/c queue: utilization rho={rho:.6f} >= 1.0.")

    sum_terms = sum((a ** n) / math.factorial(n) for n in range(c_servers))
    tail_term = (a ** c_servers) / (math.factorial(c_servers) * (1.0 - rho))
    p0 = 1.0 / (sum_terms + tail_term)
    p_wait = tail_term * p0
    l_q = p_wait * (rho / (1.0 - rho))
    w_q = l_q / lam
    w = w_q + (1.0 / mu)
    l_sys = lam * w

    return {
        "offered_load_a": a,
        "utilization_rho": rho,
        "p0": p0,
        "p_wait": p_wait,
        "l_q": l_q,
        "l_sys": l_sys,
        "w_q": w_q,
        "w_sys": w,
    }


# =============================================================================
# 3. SELFDOUBT: Hedge-to-Verify Ratio & Two-Tier Cascade (arXiv:2604.06389)
# =============================================================================

def selfdoubt_hvr(
    trace_text: str,
    hedge_markers: Sequence[str] = DEFAULT_HEDGE_MARKERS,
    verify_markers: Sequence[str] = DEFAULT_VERIFY_MARKERS,
) -> Dict[str, float]:
    """Count non-overlapping longest-match-first hedge & verify markers and compute HVR."""
    def _compile(markers: Sequence[str]) -> Optional[re.Pattern[str]]:
        unique = sorted(set(markers), key=len, reverse=True)
        if not unique:
            return None
        return re.compile("|".join(r"\b" + re.escape(m) + r"\b" for m in unique), flags=re.IGNORECASE)

    h_pat = _compile(hedge_markers)
    v_pat = _compile(verify_markers)
    h_count = len(h_pat.findall(trace_text)) if h_pat else 0
    v_count = len(v_pat.findall(trace_text)) if v_pat else 0
    hvr_val = h_count / float(v_count + 1)

    return {
        "h_count": float(h_count),
        "v_count": float(v_count),
        "hvr": hvr_val,
    }


def selfdoubt_batch_cascade(
    hvrs: Sequence[float],
    verb_confs: Sequence[float],
    tau_sd: float = 0.0,
    enable_tier1_zero_hedge: bool = True,
) -> Dict[str, object]:
    """Compute additive z-score fusion s_SD = z(-HVR) + z(V) and two-tier cascade decisions."""
    n = len(hvrs)
    if n == 0 or len(verb_confs) != n:
        raise ValueError("hvrs and verb_confs must be non-empty sequences of equal length.")

    def _z(vals: Sequence[float]) -> Tuple[List[float], float, float]:
        mu = sum(vals) / float(n)
        sigma = math.sqrt(sum((x - mu) ** 2 for x in vals) / float(n))
        if sigma == 0.0:
            return [0.0] * n, mu, sigma
        return [(x - mu) / sigma for x in vals], mu, sigma

    neg_hvrs = [-float(x) for x in hvrs]
    z_h, mu_nh, sig_nh = _z(neg_hvrs)
    z_v, mu_v, sig_v = _z([float(x) for x in verb_confs])
    s_sd = [zh + zv for zh, zv in zip(z_h, z_v)]

    decisions: List[str] = []
    for h_val, score in zip(hvrs, s_sd):
        if enable_tier1_zero_hedge and h_val == 0.0:
            decisions.append("TIER1_ACCEPT")
        elif score >= tau_sd:
            decisions.append("TIER2_ACCEPT")
        else:
            decisions.append("DEFER_VERIFY")

    return {
        "mu_neg_hvr": mu_nh,
        "sigma_neg_hvr": sig_nh,
        "mu_verb": mu_v,
        "sigma_verb": sig_v,
        "s_sd": s_sd,
        "decisions": decisions,
    }


# =============================================================================
# 12 Deterministic Selftests
# =============================================================================

def _run_selftests() -> None:
    # 1. Isentropic ideal-gas flow (NASA Glenn M=2.0 benchmark)
    iso = isentropic_flow_si(mach=2.0, t_static_k=216.65)
    assert math.isclose(iso["t0_over_t"], 1.8, rel_tol=1e-9)
    assert math.isclose(iso["p0_over_p"], 7.8244490669, rel_tol=1e-7)
    assert math.isclose(iso["rho0_over_rho"], 4.3469161483, rel_tol=1e-7)
    assert math.isclose(iso["a_m_s"], 295.06801843, rel_tol=1e-6)

    # 2. Rankine-Hugoniot normal shock (M1=2.0) & supersonic guard
    shk = normal_shock_rankine_hugoniot(m1=2.0, gamma=1.4)
    assert math.isclose(shk["m2"], 1.0 / math.sqrt(3.0), rel_tol=1e-9)
    assert math.isclose(shk["p2_over_p1"], 4.5, rel_tol=1e-9)
    assert math.isclose(shk["rho2_over_rho1"], 8.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(shk["p02_over_p01"], 0.7208738615, rel_tol=1e-7)
    assert math.isclose(shk["t02_over_t01_check"], 1.0, abs_tol=1e-12)
    raised = False
    try:
        normal_shock_rankine_hugoniot(m1=0.8)
    except ValueError:
        raised = True
    assert raised, "Normal shock must reject M1 <= 1.0."

    # 3. de Laval nozzle area-Mach, dual bracketed roots, choked mass flux
    noz = de_laval_nozzle_si(mach=2.0, p0_pa=1.0e6, t0_k=300.0)
    assert math.isclose(noz["a_over_astar"], 1.6875, rel_tol=1e-9)
    assert math.isclose(noz["m_subsonic"], 0.3722444862, rel_tol=1e-6)
    assert math.isclose(noz["m_supersonic"], 2.0, rel_tol=1e-9)
    assert math.isclose(noz["mdot_max_over_astar_kg_s_m2"], 2333.35531551, rel_tol=1e-6)

    # 4. Tsiolkovsky rocket equation (exact g0 & log10 trap contrast)
    rkt = tsiolkovsky_rocket_si(isp_s=311.0, m0_kg=100000.0, mf_kg=20000.0)
    assert math.isclose(rkt["v_e_m_s"], 3049.86815, rel_tol=1e-9)
    assert math.isclose(rkt["delta_v_m_s"], 4908.57342854, rel_tol=1e-7)
    assert math.isclose(rkt["delta_v_m_s"] / rkt["log10_trap_dv_m_s"], math.log(10.0), rel_tol=1e-9)

    # 5. Repairable availability (MTTF=480 h, MTTR=20 h -> A=0.96 vs double-count trap)
    av = repairable_availability(uptime_h=480.0, mttr_h=20.0, uptime_is_mttf=True)
    assert math.isclose(av["mtbf_h"], 500.0, rel_tol=1e-9)
    assert math.isclose(av["availability"], 0.96, rel_tol=1e-9)
    assert math.isclose(av["double_count_trap_avail"], 500.0 / 520.0, rel_tol=1e-9)

    # 6. 2-parameter Weibull reliability & exact Gamma MTTF
    wb = weibull_reliability(eta=1000.0, beta=2.5, t=600.0)
    assert math.isclose(wb["r_t"], 0.7566497601, rel_tol=1e-7)
    assert math.isclose(wb["h_t"], 0.0011618950, rel_tol=1e-6)
    assert math.isclose(wb["mttf"], 887.263818, rel_tol=1e-6)

    # 7. System reliability: series, parallel, 2-out-of-3 identical
    sr = system_reliability([0.95, 0.90, 0.98], k_of_n=(2, 3, 0.90))
    assert math.isclose(sr["r_series"], 0.8379, rel_tol=1e-9)
    assert math.isclose(sr["r_parallel"], 0.9999, rel_tol=1e-9)
    assert math.isclose(sr["r_k_of_n"], 0.972, rel_tol=1e-9)
    assert math.isclose(sr["single_term_trap"], 0.243, rel_tol=1e-9)

    # 8. M/M/3 Erlang-C & M/M/1 exact reduction + instability guard (rho >= 1)
    q3 = queue_mmc_erlang_c(lam=10.0, mu=4.0, c_servers=3)
    assert math.isclose(q3["utilization_rho"], 10.0 / 12.0, rel_tol=1e-9)
    assert math.isclose(q3["p0"], 0.0449438202, rel_tol=1e-6)
    assert math.isclose(q3["p_wait"], 0.7022471910, rel_tol=1e-6)
    assert math.isclose(q3["l_q"], 3.5112359551, rel_tol=1e-6)
    assert math.isclose(q3["l_sys"], q3["l_q"] + q3["offered_load_a"], abs_tol=1e-12)
    q1 = queue_mmc_erlang_c(lam=3.0, mu=4.0, c_servers=1)
    assert math.isclose(q1["p_wait"], 0.75, rel_tol=1e-9)
    assert math.isclose(q1["l_sys"], 3.0, rel_tol=1e-9)
    assert math.isclose(q1["w_sys"], 1.0, rel_tol=1e-9)
    q_unstable = False
    try:
        queue_mmc_erlang_c(lam=12.0, mu=4.0, c_servers=3)
    except ValueError:
        q_unstable = True
    assert q_unstable, "M/M/c must reject rho >= 1.0."

    # 9. SELFDOUBT Test 1: zero-hedge trace -> HVR == 0.0
    sd1 = selfdoubt_hvr("Compute 12 * 12 = 144. Let me verify: 12 * 10 + 12 * 2 = 144. Confirmed.")
    assert sd1["h_count"] == 0.0 and sd1["v_count"] == 2.0 and sd1["hvr"] == 0.0

    # 10. SELFDOUBT Test 2: resolved vs unresolved hedge ratio
    sd2r = selfdoubt_hvr("Maybe the sign is negative, not sure. Let me verify: (-3)*(-4)=12. Double-check: confirmed.")
    sd2u = selfdoubt_hvr("Maybe the sign is negative, perhaps 12, not sure, I think it might be wrong.")
    assert math.isclose(sd2r["hvr"], 0.5, rel_tol=1e-9)
    assert math.isclose(sd2u["hvr"], 5.0, rel_tol=1e-9)

    # 11. SELFDOUBT Test 3: batch z-score fusion & two-tier cascade
    cas = selfdoubt_batch_cascade([0.0, 0.5, 5.0], [0.95, 0.80, 0.55], tau_sd=0.0)
    s_vals = cas["s_sd"]
    assert math.isclose(s_vals[0], 1.926542, rel_tol=1e-5)
    assert math.isclose(s_vals[1], 0.795030, rel_tol=1e-5)
    assert math.isclose(s_vals[2], -2.721572, rel_tol=1e-5)
    assert math.isclose(sum(s_vals), 0.0, abs_tol=1e-12)
    assert cas["decisions"] == ["TIER1_ACCEPT", "TIER2_ACCEPT", "DEFER_VERIFY"]

    # 12. SELFDOUBT Gemini-family Tier-1 bypass mode (routes via Tier-2 score only)
    cas_gem = selfdoubt_batch_cascade(
        [0.0, 0.5, 5.0], [0.95, 0.80, 0.55], tau_sd=1.0, enable_tier1_zero_hedge=False
    )
    assert cas_gem["decisions"] == ["TIER2_ACCEPT", "DEFER_VERIFY", "DEFER_VERIFY"]

    print("WAVE 190 (v10.177) SELFTESTS PASSED: 12/12")


if __name__ == "__main__":
    _run_selftests()
