"""
APEX-HERMES v10.160 (Wave 173) — Deterministic Physics & Anytime-Valid Scaling Guards
Pure Python 3 stdlib (zero external dependencies).

Domains covered:
1. Wastewater Treatment — Activated Sludge & Secondary Clarifier Guard
   (Metcalf & Eddy 5th Ed. / EPA / DWA — SI units)
   - HRT = V / Q, Y_obs = Y / (1 + k_d * SRT), P_x = Y_obs * Q * (S0 - S) / 1000
   - F/M = (Q * S0) / (V * X_MLVSS), VOL = (Q * S0) / (1000 * V)
   - SRT = (V * X) / (Q_w * X_r + Q_e * X_e)
   - R_O = Q*(S0 - S)/(1000 * f_BOD) - 1.42 * P_x + 4.57 * Q * NO_x / 1000
   - Clarifier: SOR = Q / A_s (influent Q only!), SLR = (Q + Q_r) * X_MLSS / (1000 * A_s),
     SVI = SV30 * 1000 / X_MLSS.

2. Lightning Protection (IEC 62305-3) & Substation Grounding Safety (IEEE Std 80-2013)
   - IEC 62305-3 LPL I-IV rolling sphere radii (20, 30, 45, 60 m), mesh sizes (5, 10, 15, 20 m),
     sag depth p = r - sqrt(r^2 - (d/2)^2), protected height h_p = h_rod - p,
     d_max = 2 * sqrt(2*r*h_rod - h_rod^2).
   - IEEE Std 80-2013: C_s (Eq. 27), E_step50/70 (Eqs. 29-30), E_touch50/70 (Eqs. 32-33),
     Sverak R_g (Eq. 57, with 0.25 <= h <= 2.5 m applicability check).

3. Sequential Anytime-Valid Inference-Time Alignment (e-RWSC)
   (Singh & Chowdhury, IIT Kanpur, arXiv:2611.26413v1, Nov 2026)
   - Reward-weighted self-consistency cluster masses S_n(x, a) with sigma=0 guard.
   - Lazy per-answer betting e-process E_n^(a) with predictable plug-in Kelly bets,
     summable rank weights pi_j = 1 / (j*(j+1)), and Ville stopping rule pi_J(a) * E_n^(a) >= 1/alpha.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. WASTEWATER TREATMENT — ACTIVATED SLUDGE & SECONDARY CLARIFIER GUARD
# =============================================================================

@dataclass(frozen=True)
class ActivatedSludgeResult:
    hrt_days: float
    hrt_hours: float
    y_obs: float
    px_kg_vss_d: float
    mlvss_mg_l: float
    mlss_mg_l: float
    fm_ratio: float
    vol_kg_bod_m3_d: float
    bod_l_kg_d: float
    biomass_o2_credit_kg_d: float
    carbonaceous_o2_kg_d: float
    nitrification_o2_kg_d: float
    total_o2_demand_kg_d: float
    srt_check_days: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


def evaluate_activated_sludge_si(
    q_m3_d: float,
    s0_mg_l: float,
    s_mg_l: float,
    v_m3: float,
    srt_days: float,
    y_yield: float = 0.60,
    kd_per_d: float = 0.06,
    f_bod: float = 0.68,
    vss_tss_ratio: float = 0.80,
    nox_mg_l: float = 0.0,
    nitrif_o2_factor: float = 4.57,
    qw_m3_d: Optional[float] = None,
    xr_vss_mg_l: Optional[float] = None,
    xe_vss_mg_l: Optional[float] = None,
) -> ActivatedSludgeResult:
    """Metcalf & Eddy SI activated sludge biological reactor evaluation."""
    warnings: List[str] = []
    if q_m3_d <= 0.0 or v_m3 <= 0.0 or srt_days <= 0.0:
        raise ValueError("q_m3_d, v_m3, and srt_days must be > 0")
    if s0_mg_l < s_mg_l or s_mg_l < 0.0:
        raise ValueError("Require s0_mg_l >= s_mg_l >= 0")
    if not (0.0 < f_bod <= 1.0) or not (0.0 < vss_tss_ratio <= 1.0):
        raise ValueError("f_bod and vss_tss_ratio must be in (0, 1]")

    hrt_days = v_m3 / q_m3_d
    hrt_hours = hrt_days * 24.0
    y_obs = y_yield / (1.0 + kd_per_d * srt_days)
    bod5_removed_kg_d = (q_m3_d * (s0_mg_l - s_mg_l)) / 1000.0
    px_kg_vss_d = y_obs * bod5_removed_kg_d

    # Self-consistent MLVSS from SRT = (V * X) / (P_x * 1000)
    mlvss_mg_l = (px_kg_vss_d * srt_days * 1000.0) / v_m3
    mlss_mg_l = mlvss_mg_l / vss_tss_ratio

    fm_ratio = (q_m3_d * s0_mg_l) / (v_m3 * mlvss_mg_l) if mlvss_mg_l > 0.0 else float("inf")
    vol_kg_bod_m3_d = (q_m3_d * s0_mg_l) / (1000.0 * v_m3)

    bod_l_kg_d = bod5_removed_kg_d / f_bod
    biomass_credit = 1.42 * px_kg_vss_d
    carb_o2 = bod_l_kg_d - biomass_credit
    nitrif_o2 = (nitrif_o2_factor * q_m3_d * max(0.0, nox_mg_l)) / 1000.0
    total_o2 = carb_o2 + nitrif_o2

    srt_check: Optional[float] = None
    if qw_m3_d is not None and xr_vss_mg_l is not None and xe_vss_mg_l is not None:
        qe_m3_d = q_m3_d - qw_m3_d
        denom = qw_m3_d * xr_vss_mg_l + qe_m3_d * xe_vss_mg_l
        if denom > 0.0:
            srt_check = (v_m3 * mlvss_mg_l) / denom

    if carb_o2 < 0.0:
        warnings.append("NEGATIVE_CARBONACEOUS_O2: check f_bod vs Y_obs.")

    return ActivatedSludgeResult(
        hrt_days=hrt_days,
        hrt_hours=hrt_hours,
        y_obs=y_obs,
        px_kg_vss_d=px_kg_vss_d,
        mlvss_mg_l=mlvss_mg_l,
        mlss_mg_l=mlss_mg_l,
        fm_ratio=fm_ratio,
        vol_kg_bod_m3_d=vol_kg_bod_m3_d,
        bod_l_kg_d=bod_l_kg_d,
        biomass_o2_credit_kg_d=biomass_credit,
        carbonaceous_o2_kg_d=carb_o2,
        nitrification_o2_kg_d=nitrif_o2,
        total_o2_demand_kg_d=total_o2,
        srt_check_days=srt_check,
        warnings=warnings,
    )


@dataclass(frozen=True)
class SecondaryClarifierResult:
    area_total_m2: float
    sor_m_d: float
    slr_kg_m2_d: float
    svi_ml_g: float
    hrt_hours: Optional[float]
    wor_m3_m_d: Optional[float]
    warnings: List[str] = field(default_factory=list)


def evaluate_secondary_clarifier_si(
    q_m3_d: float,
    ras_ratio: float,
    mlss_mg_l: float,
    area_total_m2: float,
    sv30_ml_l: float,
    swd_m: Optional[float] = None,
    weir_length_total_m: Optional[float] = None,
) -> SecondaryClarifierResult:
    """Hazen ideal settling secondary clarifier evaluation (SI)."""
    warnings: List[str] = []
    if q_m3_d <= 0.0 or area_total_m2 <= 0.0 or mlss_mg_l <= 0.0:
        raise ValueError("q_m3_d, area_total_m2, and mlss_mg_l must be > 0")
    if ras_ratio < 0.0 or sv30_ml_l < 0.0:
        raise ValueError("ras_ratio and sv30_ml_l must be >= 0")

    qr_m3_d = ras_ratio * q_m3_d
    # SOR uses influent Q ONLY (not Q + Q_r)
    sor_m_d = q_m3_d / area_total_m2
    # SLR MUST include recycle flow Q_r
    slr_kg_m2_d = ((q_m3_d + qr_m3_d) * mlss_mg_l) / (1000.0 * area_total_m2)
    svi_ml_g = (sv30_ml_l * 1000.0) / mlss_mg_l

    hrt_h = ((area_total_m2 * swd_m) / q_m3_d) * 24.0 if swd_m is not None else None
    wor = (q_m3_d / weir_length_total_m) if weir_length_total_m is not None and weir_length_total_m > 0.0 else None

    if svi_ml_g > 150.0:
        warnings.append(f"BULKING_SLUDGE_RISK: SVI={svi_ml_g:.1f} mL/g > 150 mL/g.")

    return SecondaryClarifierResult(
        area_total_m2=area_total_m2,
        sor_m_d=sor_m_d,
        slr_kg_m2_d=slr_kg_m2_d,
        svi_ml_g=svi_ml_g,
        hrt_hours=hrt_h,
        wor_m3_m_d=wor,
        warnings=warnings,
    )


def audit_clarifier_claim(
    claimed_sor_m_d: float,
    claimed_slr_kg_m2_d: float,
    ras_ratio: float,
    truth: SecondaryClarifierResult,
    tol_rel: float = 0.02,
) -> Dict[str, Any]:
    """Catch classic LLM clarifier traps: Q+Qr in SOR (+R) or omitting Qr in SLR (-R/(1+R))."""
    flags: List[str] = []

    def _rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-12)

    if _rel(claimed_sor_m_d, truth.sor_m_d) > tol_rel:
        if ras_ratio > 0.0 and _rel(claimed_sor_m_d, truth.sor_m_d * (1.0 + ras_ratio)) < 0.02:
            flags.append("TRAP_SOR_USED_Q_PLUS_QR")
        else:
            flags.append("SOR_MISMATCH")

    if _rel(claimed_slr_kg_m2_d, truth.slr_kg_m2_d) > tol_rel:
        if ras_ratio > 0.0 and _rel(claimed_slr_kg_m2_d, truth.slr_kg_m2_d / (1.0 + ras_ratio)) < 0.02:
            flags.append("TRAP_SLR_OMITTED_QR")
        else:
            flags.append("SLR_MISMATCH")

    return {"pass": len(flags) == 0, "flags": flags}


# =============================================================================
# 2. LIGHTNING PROTECTION (IEC 62305-3) & SUBSTATION GROUNDING (IEEE STD 80)
# =============================================================================

IEC62305_LPL_TABLE: Dict[str, Tuple[float, float]] = {
    "I": (20.0, 5.0),
    "II": (30.0, 10.0),
    "III": (45.0, 15.0),
    "IV": (60.0, 20.0),
}


@dataclass(frozen=True)
class RollingSphereResult:
    lpl: str
    radius_r_m: float
    mesh_size_m: float
    sag_p_m: float
    protected_height_hp_m: float
    d_max_m: float
    valid_geometry: bool
    warnings: List[str] = field(default_factory=list)


def evaluate_iec62305_rolling_sphere_si(
    lpl: str,
    h_rod_m: float,
    spacing_d_m: float,
) -> RollingSphereResult:
    """IEC 62305-3 rolling sphere sag & protected height between two equal-height rods."""
    key = lpl.strip().upper()
    if key not in IEC62305_LPL_TABLE:
        raise ValueError(f"Unsupported LPL '{lpl}'; expected one of I, II, III, IV")
    if h_rod_m <= 0.0 or spacing_d_m < 0.0:
        raise ValueError("h_rod_m must be > 0 and spacing_d_m >= 0")

    r_m, mesh_m = IEC62305_LPL_TABLE[key]
    warnings: List[str] = []
    valid = True

    if h_rod_m > r_m:
        valid = False
        warnings.append(f"ROD_EXCEEDS_SPHERE_RADIUS: h_rod={h_rod_m:.2f} m > r={r_m:.2f} m.")
    if spacing_d_m > 2.0 * r_m:
        valid = False
        warnings.append(f"SPACING_EXCEEDS_2R: d={spacing_d_m:.2f} m > 2r={2.0*r_m:.2f} m.")
        sag_p = r_m
    else:
        sag_p = r_m - math.sqrt(max(0.0, r_m * r_m - (spacing_d_m / 2.0) ** 2))

    hp = h_rod_m - sag_p
    if hp < 0.0:
        valid = False
        warnings.append(f"SPHERE_PENETRATES_REFERENCE_PLANE: h_p={hp:.4f} m < 0.")

    d_max = 2.0 * math.sqrt(max(0.0, 2.0 * r_m * min(h_rod_m, r_m) - min(h_rod_m, r_m) ** 2))

    return RollingSphereResult(
        lpl=key,
        radius_r_m=r_m,
        mesh_size_m=mesh_m,
        sag_p_m=sag_p,
        protected_height_hp_m=hp,
        d_max_m=d_max,
        valid_geometry=valid,
        warnings=warnings,
    )


@dataclass(frozen=True)
class Ieee80GroundingResult:
    cs: float
    e_step50_v: float
    e_step70_v: float
    e_touch50_v: float
    e_touch70_v: float
    sverak_rg_ohm: float
    warnings: List[str] = field(default_factory=list)


def evaluate_ieee80_grounding_si(
    rho_ohm_m: float,
    rho_s_ohm_m: float,
    h_s_m: float,
    t_s_sec: float,
    grid_area_m2: float,
    total_length_lt_m: float,
    burial_depth_h_m: float,
) -> Ieee80GroundingResult:
    """IEEE Std 80-2013 Eqs. 27, 29-33, and 57 (Sverak grid resistance)."""
    if min(rho_ohm_m, rho_s_ohm_m, t_s_sec, grid_area_m2, total_length_lt_m) <= 0.0:
        raise ValueError("Resistivities, t_s, area, and L_T must be > 0")
    if h_s_m < 0.0 or burial_depth_h_m < 0.0:
        raise ValueError("h_s_m and burial_depth_h_m must be >= 0")

    warnings: List[str] = []
    if not (0.25 <= burial_depth_h_m <= 2.5):
        warnings.append(
            f"SVERAK_DEPTH_OUT_OF_RANGE: h={burial_depth_h_m:.2f} m outside [0.25, 2.5] m."
        )

    # Eq. 27: Surface layer derating factor C_s
    cs = 1.0 - (0.09 * (1.0 - rho_ohm_m / rho_s_ohm_m)) / (2.0 * h_s_m + 0.09)
    inv_sqrt_ts = 1.0 / math.sqrt(t_s_sec)

    # Eqs. 29-33
    e_step50 = (1000.0 + 6.0 * cs * rho_s_ohm_m) * 0.116 * inv_sqrt_ts
    e_step70 = (1000.0 + 6.0 * cs * rho_s_ohm_m) * 0.157 * inv_sqrt_ts
    e_touch50 = (1000.0 + 1.5 * cs * rho_s_ohm_m) * 0.116 * inv_sqrt_ts
    e_touch70 = (1000.0 + 1.5 * cs * rho_s_ohm_m) * 0.157 * inv_sqrt_ts

    # Eq. 57: Sverak R_g
    depth_term = 1.0 + 1.0 / (1.0 + burial_depth_h_m * math.sqrt(20.0 / grid_area_m2))
    rg = rho_ohm_m * (1.0 / total_length_lt_m + (1.0 / math.sqrt(20.0 * grid_area_m2)) * depth_term)

    return Ieee80GroundingResult(
        cs=cs,
        e_step50_v=e_step50,
        e_step70_v=e_step70,
        e_touch50_v=e_touch50,
        e_touch70_v=e_touch70,
        sverak_rg_ohm=rg,
        warnings=warnings,
    )


def audit_ieee80_touch_claim(
    claimed_e_touch50_v: float,
    rho_s_ohm_m: float,
    t_s_sec: float,
    truth: Ieee80GroundingResult,
    tol_rel: float = 0.02,
) -> Dict[str, Any]:
    """Detect silent IEEE 80 touch-voltage traps (1.5/6.0 swap, omitted C_s, 70kg constant, /t_s)."""
    flags: List[str] = []

    def _rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-12)

    if _rel(claimed_e_touch50_v, truth.e_touch50_v) > tol_rel:
        no_cs = (1000.0 + 1.5 * rho_s_ohm_m) * 0.116 / math.sqrt(t_s_sec)
        div_ts = (1000.0 + 1.5 * truth.cs * rho_s_ohm_m) * 0.116 / t_s_sec
        if _rel(claimed_e_touch50_v, truth.e_step50_v) < 0.02:
            flags.append("TRAP_SWAPPED_1P5_AND_6P0_TOUCH_VS_STEP")
        elif _rel(claimed_e_touch50_v, no_cs) < 0.02:
            flags.append("TRAP_OMITTED_CS_SURFACE_DERATING")
        elif _rel(claimed_e_touch50_v, truth.e_touch70_v) < 0.02:
            flags.append("TRAP_USED_70KG_INSTEAD_OF_50KG")
        elif _rel(claimed_e_touch50_v, div_ts) < 0.02:
            flags.append("TRAP_DIVIDED_BY_TS_INSTEAD_OF_SQRT_TS")
        else:
            flags.append("E_TOUCH50_MISMATCH")

    return {"pass": len(flags) == 0, "flags": flags}


# =============================================================================
# 3. SEQUENTIAL ANYTIME-VALID INFERENCE-TIME ALIGNMENT (e-RWSC, arXiv:2611.26413)
# =============================================================================

@dataclass(frozen=True)
class ERwscResult:
    status: str  # "CERTIFIED" or "FALLBACK_UNCERTAIN"
    stop_n: int
    answer: str
    best_trajectory: Tuple[str, float, str]
    pi_e_score: float


def rwsc_masses(
    pool: Sequence[Tuple[str, float, str]],
    tau: float = 1.0,
) -> Dict[str, float]:
    """Reward-Weighted Self-Consistency (RWSC) cluster masses S_n(x, a) — Eq. (1)."""
    if not pool:
        return {}
    if tau <= 0.0:
        raise ValueError("tau must be > 0")
    rewards = [r for _, r, _ in pool]
    mu = sum(rewards) / len(rewards)
    var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
    sigma = math.sqrt(var)
    r_bars = [0.0] * len(rewards) if sigma == 0.0 else [(r - mu) / sigma for r in rewards]
    max_z = max(rb / tau for rb in r_bars)
    exps = [math.exp(rb / tau - max_z) for rb in r_bars]
    denom = sum(exps)
    masses: Dict[str, float] = {}
    for (ans, _, _), e in zip(pool, exps):
        masses[ans] = masses.get(ans, 0.0) + e / denom
    return masses


def run_e_rwsc(
    stream: Sequence[Tuple[str, float, str]],
    alpha: float = 0.10,
    p_dag: float = 0.50,
    c: float = 0.80,
    m: float = 4.0,
    tau: float = 1.0,
    n_max: int = 24,
) -> ERwscResult:
    """
    Algorithm 2 (e-RWSC) from Singh & Chowdhury (arXiv:2611.26413v1).
    Anytime-valid sequential stopping with Type-I dominance error <= alpha.
    """
    if not stream:
        raise ValueError("stream must be non-empty")
    if not (0.0 < alpha < 1.0) or not (0.0 < p_dag < 1.0):
        raise ValueError("alpha and p_dag must be in (0, 1)")

    active: List[str] = []
    active_set = set()
    j_rank: Dict[str, int] = {}
    sigma_a: Dict[str, int] = {}
    e_proc: Dict[str, float] = {}
    z_cnt: Dict[str, float] = {}
    pool: List[Tuple[str, float, str]] = []
    s_prev: Dict[str, float] = {}

    threshold = 1.0 / alpha
    limit = min(n_max, len(stream))

    for n in range(1, limit + 1):
        # Predictable plug-in Kelly bets computed strictly BEFORE observing y_n
        lam: Dict[str, float] = {}
        for a in active:
            th_hat = (z_cnt[a] + m * s_prev.get(a, 0.0)) / ((n - 1 - sigma_a[a]) + m)
            raw_bet = (th_hat - p_dag) / (p_dag * (1.0 - p_dag))
            lam[a] = max(0.0, min(c / p_dag, raw_bet))

        ans_n, rew_n, traj_id = stream[n - 1]
        pool.append((ans_n, rew_n, traj_id))
        s_n = rwsc_masses(pool, tau=tau)

        for a in active:
            x_i = 1.0 if ans_n == a else 0.0
            e_proc[a] *= 1.0 + lam[a] * (x_i - p_dag)
            z_cnt[a] += x_i

        if ans_n not in active_set:
            active_set.add(ans_n)
            active.append(ans_n)
            j_rank[ans_n] = len(active)
            sigma_a[ans_n] = n
            e_proc[ans_n] = 1.0
            z_cnt[ans_n] = 0.0

        certified: List[Tuple[float, str]] = []
        for a in active:
            pi_j = 1.0 / (j_rank[a] * (j_rank[a] + 1))
            score = pi_j * e_proc[a]
            if score >= threshold:
                certified.append((score, a))

        s_prev = s_n
        if certified:
            best_score, a_star = max(certified, key=lambda item: item[0])
            y_star = max((item for item in pool if item[0] == a_star), key=lambda x: x[1])
            return ERwscResult(
                status="CERTIFIED",
                stop_n=n,
                answer=a_star,
                best_trajectory=y_star,
                pi_e_score=best_score,
            )

    a_star = max(s_prev.items(), key=lambda kv: kv[1])[0]
    y_star = max((item for item in pool if item[0] == a_star), key=lambda x: x[1])
    max_pi_e = max(
        (1.0 / (j_rank[a] * (j_rank[a] + 1))) * e_proc[a] for a in active
    )
    return ERwscResult(
        status="FALLBACK_UNCERTAIN",
        stop_n=limit,
        answer=a_star,
        best_trajectory=y_star,
        pi_e_score=max_pi_e,
    )


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # T1: Activated Sludge BM1 (CMAS with nitrification)
    as1 = evaluate_activated_sludge_si(
        q_m3_d=10000.0, s0_mg_l=220.0, s_mg_l=10.0, v_m3=2000.0, srt_days=10.0,
        y_yield=0.60, kd_per_d=0.06, f_bod=0.68, vss_tss_ratio=0.80, nox_mg_l=25.0,
        qw_m3_d=86.04505632, xr_vss_mg_l=8000.0, xe_vss_mg_l=10.0
    )
    assert _approx(as1.hrt_hours, 4.8000, 1e-4)
    assert _approx(as1.y_obs, 0.3750, 1e-5)
    assert _approx(as1.px_kg_vss_d, 787.5000, 1e-3)
    assert _approx(as1.mlvss_mg_l, 3937.5000, 1e-2)
    assert _approx(as1.fm_ratio, 0.279365, 1e-4)
    assert _approx(as1.vol_kg_bod_m3_d, 1.1000, 1e-4)
    assert _approx(as1.total_o2_demand_kg_d, 3112.4853, 1e-2)
    assert as1.srt_check_days is not None and _approx(as1.srt_check_days, 10.0000, 1e-3)

    # T2: Secondary Clarifier BM2 (2 circular tanks D=18 m, RAS=0.60)
    area_2 = 2.0 * math.pi * (18.0 ** 2) / 4.0  # 508.9380 m2
    weir_2 = 2.0 * math.pi * 18.0
    cl1 = evaluate_secondary_clarifier_si(
        q_m3_d=10000.0, ras_ratio=0.60, mlss_mg_l=3000.0,
        area_total_m2=area_2, sv30_ml_l=330.0, swd_m=4.0, weir_length_total_m=weir_2
    )
    assert _approx(cl1.sor_m_d, 19.6488, 1e-3)
    assert _approx(cl1.slr_kg_m2_d, 94.3140, 1e-3)
    assert _approx(cl1.svi_ml_g, 110.0000, 1e-3)
    assert cl1.hrt_hours is not None and _approx(cl1.hrt_hours, 4.8858, 1e-3)
    assert cl1.wor_m3_m_d is not None and _approx(cl1.wor_m3_m_d, 88.4194, 1e-3)

    # T3: Clarifier silent trap audit (Q+Qr in SOR & omitted Qr in SLR)
    cl_bad = audit_clarifier_claim(
        claimed_sor_m_d=cl1.sor_m_d * 1.60,
        claimed_slr_kg_m2_d=cl1.slr_kg_m2_d / 1.60,
        ras_ratio=0.60,
        truth=cl1,
    )
    assert not cl_bad["pass"]
    assert "TRAP_SOR_USED_Q_PLUS_QR" in cl_bad["flags"]
    assert "TRAP_SLR_OMITTED_QR" in cl_bad["flags"]

    # T4: IEC 62305-3 Rolling Sphere BM1 (LPL II r=30 m, h_rod=12 m, d=24 m)
    rs1 = evaluate_iec62305_rolling_sphere_si(lpl="II", h_rod_m=12.0, spacing_d_m=24.0)
    assert rs1.valid_geometry and rs1.radius_r_m == 30.0 and rs1.mesh_size_m == 10.0
    assert _approx(rs1.sag_p_m, 2.504546, 1e-5)
    assert _approx(rs1.protected_height_hp_m, 9.495454, 1e-5)
    assert _approx(rs1.d_max_m, 48.0000, 1e-4)

    # T5: IEC 62305-3 LPL I exact 3-4-5 right triangle (r=20, d=24 -> d/2=12 -> sqrt(400-144)=16 -> p=4.0)
    rs_lpl1 = evaluate_iec62305_rolling_sphere_si(lpl="I", h_rod_m=12.0, spacing_d_m=24.0)
    assert rs_lpl1.valid_geometry and _approx(rs_lpl1.sag_p_m, 4.0000, 1e-6)
    assert _approx(rs_lpl1.protected_height_hp_m, 8.0000, 1e-6)

    # T6: IEC 62305-3 invalid penetration (spacing > d_max -> h_p < 0)
    rs_bad = evaluate_iec62305_rolling_sphere_si(lpl="II", h_rod_m=12.0, spacing_d_m=52.0)
    assert not rs_bad.valid_geometry and rs_bad.protected_height_hp_m < 0.0

    # T7: IEEE Std 80-2013 BM2 (C_s=0.70, E_touch50=680.8024 V, E_step50=2231.0633 V, Sverak R_g=1.059524 ohm)
    g1 = evaluate_ieee80_grounding_si(
        rho_ohm_m=100.0, rho_s_ohm_m=3000.0, h_s_m=0.10, t_s_sec=0.50,
        grid_area_m2=2000.0, total_length_lt_m=1200.0, burial_depth_h_m=0.50
    )
    assert _approx(g1.cs, 0.700000, 1e-6)
    assert _approx(g1.e_step50_v, 2231.063316, 1e-3)
    assert _approx(g1.e_step70_v, 3019.628798, 1e-3)
    assert _approx(g1.e_touch50_v, 680.802409, 1e-3)
    assert _approx(g1.e_touch70_v, 921.430847, 1e-3)
    assert _approx(g1.sverak_rg_ohm, 1.059524, 1e-5)
    assert len(g1.warnings) == 0

    # T8: IEEE Std 80 silent trap audit (swapped 1.5/6.0 & omitted C_s)
    a_swap = audit_ieee80_touch_claim(g1.e_step50_v, 3000.0, 0.50, g1)
    assert not a_swap["pass"] and "TRAP_SWAPPED_1P5_AND_6P0_TOUCH_VS_STEP" in a_swap["flags"]
    a_nocs = audit_ieee80_touch_claim(902.2683, 3000.0, 0.50, g1)
    assert not a_nocs["pass"] and "TRAP_OMITTED_CS_SURFACE_DERATING" in a_nocs["flags"]

    # T9: IEEE Std 80 Sverak burial-depth range warning (h=3.0 m > 2.5 m)
    g_deep = evaluate_ieee80_grounding_si(
        rho_ohm_m=100.0, rho_s_ohm_m=3000.0, h_s_m=0.10, t_s_sec=0.50,
        grid_area_m2=2000.0, total_length_lt_m=1200.0, burial_depth_h_m=3.0
    )
    assert any("SVERAK_DEPTH_OUT_OF_RANGE" in w for w in g_deep.warnings)

    # T10: e-RWSC TC1 — Unanimous easy prompt (sigma=0 guard, certifies at n=7 with pi*E=17.006112)
    stream_easy = [("A", 0.9, f"t{i}") for i in range(1, 25)]
    res1 = run_e_rwsc(stream_easy, alpha=0.10, p_dag=0.50, c=0.80, m=4.0, tau=1.0, n_max=24)
    assert res1.status == "CERTIFIED" and res1.stop_n == 7 and res1.answer == "A"
    assert _approx(res1.pi_e_score, 17.006112, 1e-4)

    # T11: e-RWSC TC2 — Leader shift (B first, A dominates -> certifies at n=14, best_traj=t5)
    stream_shift = [
        ("B", 0.20, "t1"), ("A", 0.95, "t2"), ("A", 0.92, "t3"), ("B", 0.30, "t4"),
        ("A", 0.96, "t5"), ("A", 0.91, "t6"), ("A", 0.94, "t7"), ("A", 0.93, "t8"),
        ("A", 0.90, "t9"), ("A", 0.95, "t10"), ("A", 0.92, "t11"), ("A", 0.94, "t12"),
        ("A", 0.93, "t13"), ("A", 0.91, "t14"), ("A", 0.92, "t15"),
    ]
    res2 = run_e_rwsc(stream_shift, alpha=0.10, p_dag=0.50, c=0.80, m=4.0, tau=1.0, n_max=24)
    assert res2.status == "CERTIFIED" and res2.stop_n == 14 and res2.answer == "A"
    assert res2.best_trajectory == ("A", 0.96, "t5")
    assert _approx(res2.pi_e_score, 14.134351, 1e-4)

    # T12: e-RWSC TC3 — Divided 50/50 hard prompt (falls back at n=12, no false certification)
    stream_split = [
        ("A", 0.60, f"t{i}") if i % 2 == 1 else ("B", 0.55, f"t{i}")
        for i in range(1, 13)
    ]
    res3 = run_e_rwsc(stream_split, alpha=0.10, p_dag=0.50, c=0.80, m=4.0, tau=1.0, n_max=12)
    assert res3.status == "FALLBACK_UNCERTAIN" and res3.stop_n == 12 and res3.answer == "A"
    assert _approx(res3.pi_e_score, 0.166667, 1e-4)

    print("WAVE173_V10_160_SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
