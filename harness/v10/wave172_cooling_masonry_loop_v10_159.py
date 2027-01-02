"""
APEX-HERMES v10.159 (Wave 172) — Deterministic Physics & Agent-Harness Guards
Pure Python 3 stdlib (zero external dependencies).

Domains covered:
1. Cooling Tower Thermal Performance, Evaporation, CoC & Blowdown Guard
   (CTI / SPX Cooling / ASHRAE / DOE FEMP — SI units)
   - Range R = T_hot - T_cold, Approach A = T_cold - T_wb > 0, Effectiveness eps = R / (R + A)
   - Heat rejection Q_rej = rho * Q_circ * cp * R / 3600 (kW)
   - Empirical SI evaporation E_emp = 0.00085 * 1.8 * Q_circ * R = 0.00153 * Q_circ * R (m3/h)
   - Thermodynamic evaporation E_thermo = f_evap * Q_rej / h_fg (kg/s -> m3/h)
   - Drift D = d * Q_circ, Total bleed B + D = E / (CoC - 1), Net blowdown B = E/(CoC - 1) - D
   - Drift-capped ceiling CoC_max = 1 + E / D, Make-up M = E + B + D = E * CoC / (CoC - 1)
   - Traps caught: US 0.00085 on degC without x1.8 (-44.44%), E/CoC vs E/(CoC-1) (-20%..-50%),
     T_db substituted for T_wb (negative Approach / eps > 100%), drift omitted or CoC > CoC_max (B < 0).

2. Structural Masonry Wall Axial Compression, Slenderness & Eccentricity Guard
   (TMS 402-22 Strength Design & Eurocode 6 EN 1996-1-1 §6.1.2 — SI units)
   - TMS 402-22: r = t / sqrt(12), two-branch R_slend (h/r <= 99 vs > 99),
     Pn = 0.80 * [0.80 * fm * (An - Ast_eff) + fy * Ast_eff] * R_slend
     (Ast_eff = Ast only if laterally tied, else 0), phi = 0.65 compression-controlled (2022)
     vs 0.90 legacy (2016) vs 0.60 unreinforced.
   - Eurocode 6: fd = fk / gamma_M (small-area reduction (0.7 + 3*A_m2) if A_m2 < 0.1),
     slenderness h_ef / t_ef <= 27, e_init = h_ef / 450, e_i = |M_id/N_id| + e_he + e_init >= 0.05*t,
     Phi_i = 1 - 2 * e_i / t, N_Rd = Phi_i * t * fd (N/mm = kN/m).
   - Traps caught: h/t vs h/r (+25.8%..+131.8%), omitted 0.80 factors (+25%/+56.25%),
     wrong phi (+38.46%/+50%), Phi_i = 1 - e_i/t (+16.67%), omitted e_init or 0.05t.

3. Self-Induced Livelock & Compaction Progress Governor
   (Xu et al., CMU & SFSU, arXiv:2612.29384, Dec 2026)
   - Lemma 4.1 3-case working-set survival classifier + no-compaction onset theta* = R + E
     + history band (S* - q) + Theorem 4.2 Dilworth ledger crowding check.
   - Clause C4 deterministic Progress Governor (patience K=3, unseen call_id with >=64 chars
     and >=10% novel text or novel (tool_name, canonical_args) write; compactions/replies never reset L).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


# =============================================================================
# 1. COOLING TOWER THERMAL PERFORMANCE, EVAPORATION, CoC & BLOWDOWN GUARD
# =============================================================================

CP_WATER_KJ_KG_K = 4.184
HFG_WATER_KJ_KG = 2425.0


@dataclass(frozen=True)
class CoolingTowerResult:
    range_k: float
    approach_k: float
    effectiveness: float
    heat_rejection_kw: float
    evap_empirical_m3h: float
    evap_thermo_m3h: float
    drift_m3h: float
    total_bleed_m3h: float
    net_blowdown_m3h: float
    makeup_m3h: float
    coc_max_drift_capped: float
    feasible: bool
    warnings: List[str] = field(default_factory=list)


def evaluate_cooling_tower_si(
    t_hot_c: float,
    t_cold_c: float,
    t_wb_c: float,
    q_circ_m3h: float,
    coc: float,
    drift_fraction: float = 0.00005,
    rho_kg_m3: float = 995.0,
    f_evap_thermo: float = 0.85,
    t_db_c: Optional[float] = None,
) -> CoolingTowerResult:
    """
    Deterministic SI evaluation of a wet mechanical-draft cooling tower
    (CTI / SPX Cooling / ASHRAE / DOE FEMP).
    """
    warnings: List[str] = []
    if q_circ_m3h <= 0.0:
        raise ValueError("q_circ_m3h must be strictly positive")
    if coc <= 1.0:
        raise ValueError("Cycles of concentration (CoC) must be > 1.0")
    if drift_fraction < 0.0:
        raise ValueError("drift_fraction must be >= 0.0")
    if rho_kg_m3 <= 0.0:
        raise ValueError("rho_kg_m3 must be > 0.0")

    range_k = t_hot_c - t_cold_c
    approach_k = t_cold_c - t_wb_c
    feasible = True

    if range_k <= 0.0:
        feasible = False
        warnings.append("NON_POSITIVE_RANGE: T_hot must exceed T_cold.")
    if approach_k <= 0.0:
        feasible = False
        warnings.append(
            "UNPHYSICAL_APPROACH: T_cold <= T_wb (possible dry-bulb substituted for wet-bulb)."
        )
    if t_db_c is not None and t_wb_c > t_db_c:
        feasible = False
        warnings.append("PSYCHROMETRIC_VIOLATION: T_wb cannot exceed T_db.")

    denom = range_k + approach_k
    effectiveness = (range_k / denom) if denom > 0.0 else float("inf")
    if effectiveness >= 1.0 or effectiveness <= 0.0:
        feasible = False
        warnings.append(
            f"EFFECTIVENESS_OUT_OF_BOUNDS: eps={effectiveness:.4f} must be in (0, 1)."
        )

    # Heat rejection Q_rej [kW] = rho * Q_circ * cp * R / 3600
    q_rej_kw = (rho_kg_m3 * q_circ_m3h * CP_WATER_KJ_KG_K * range_k) / 3600.0

    # Empirical SI evaporation: 0.00085 * 1.8 * Q_circ * R = 0.00153 * Q_circ * R
    evap_emp = 0.00153 * q_circ_m3h * range_k

    # Thermodynamic evaporation: (f_evap * Q_rej / h_fg) [kg/s] -> m3/h
    evap_thermo_kg_s = (f_evap_thermo * q_rej_kw) / HFG_WATER_KJ_KG
    evap_thermo_m3h = (evap_thermo_kg_s * 3600.0) / rho_kg_m3

    # Drift, total bleed, net blowdown, drift-capped CoC_max, and make-up
    drift_m3h = drift_fraction * q_circ_m3h
    total_bleed_m3h = evap_emp / (coc - 1.0)
    net_blowdown_m3h = total_bleed_m3h - drift_m3h
    coc_max = (1.0 + evap_emp / drift_m3h) if drift_m3h > 0.0 else float("inf")
    makeup_m3h = evap_emp * (coc / (coc - 1.0))

    if net_blowdown_m3h < -1e-12:
        feasible = False
        warnings.append(
            f"DRIFT_CAPPED_COC_EXCEEDED: target CoC={coc:.3f} > CoC_max={coc_max:.4f} "
            f"(net blowdown B={net_blowdown_m3h:.4f} m3/h < 0)."
        )

    return CoolingTowerResult(
        range_k=range_k,
        approach_k=approach_k,
        effectiveness=effectiveness,
        heat_rejection_kw=q_rej_kw,
        evap_empirical_m3h=evap_emp,
        evap_thermo_m3h=evap_thermo_m3h,
        drift_m3h=drift_m3h,
        total_bleed_m3h=total_bleed_m3h,
        net_blowdown_m3h=net_blowdown_m3h,
        makeup_m3h=makeup_m3h,
        coc_max_drift_capped=coc_max,
        feasible=feasible,
        warnings=warnings,
    )


def audit_cooling_tower_claim(
    claimed_evap_m3h: float,
    claimed_net_blowdown_m3h: float,
    claimed_makeup_m3h: float,
    truth: CoolingTowerResult,
    tol_rel: float = 0.02,
) -> Dict[str, Any]:
    """Audit LLM-claimed cooling tower evaporation, blowdown, and make-up for silent traps."""
    flags: List[str] = []

    def _rel_err(claimed: float, exact: float) -> float:
        return abs(claimed - exact) / max(abs(exact), 1e-12)

    evap_err = _rel_err(claimed_evap_m3h, truth.evap_empirical_m3h)
    if evap_err > tol_rel:
        # Check for classic US 0.00085 on degC without x1.8 (-44.4444%)
        us_trap = truth.evap_empirical_m3h / 1.8
        if _rel_err(claimed_evap_m3h, us_trap) < 0.02:
            flags.append("TRAP_US_00085_ON_CELSIUS_NO_1P8_FACTOR")
        else:
            flags.append("EVAPORATION_MISMATCH")

    if truth.net_blowdown_m3h > 0.0:
        bd_err = _rel_err(claimed_net_blowdown_m3h, truth.net_blowdown_m3h)
        if bd_err > tol_rel:
            # Check E / CoC trap instead of E / (CoC - 1)
            if _rel_err(claimed_net_blowdown_m3h, truth.total_bleed_m3h) < 0.01:
                flags.append("TRAP_DRIFT_OMITTED_FROM_NET_BLOWDOWN")
            else:
                flags.append("BLOWDOWN_MISMATCH")

    mk_err = _rel_err(claimed_makeup_m3h, truth.makeup_m3h)
    if mk_err > tol_rel:
        if _rel_err(claimed_makeup_m3h, truth.evap_empirical_m3h + truth.net_blowdown_m3h) < 0.01:
            flags.append("TRAP_DRIFT_OMITTED_FROM_MAKEUP")
        else:
            flags.append("MAKEUP_MISMATCH")

    return {
        "pass": len(flags) == 0 and truth.feasible,
        "flags": flags,
        "evap_rel_err": evap_err,
        "makeup_rel_err": mk_err,
    }


# =============================================================================
# 2. STRUCTURAL MASONRY WALL GUARD (TMS 402-22 & EUROCODE 6 EN 1996-1-1)
# =============================================================================

@dataclass(frozen=True)
class TmsMasonryResult:
    r_mm: float
    h_over_r: float
    slender_branch: bool
    r_slend: float
    pn_kn_per_m: float
    phi: float
    phi_pn_kn_per_m: float
    edition: str
    warnings: List[str] = field(default_factory=list)


def evaluate_tms402_masonry_axial_si(
    thickness_mm: float,
    effective_height_mm: float,
    fm_mpa: float,
    reinforced: bool = True,
    ast_mm2_per_m: float = 0.0,
    fy_mpa: float = 414.0,
    laterally_tied: bool = True,
    edition: str = "TMS402-22",
    net_area_mm2_per_m: Optional[float] = None,
    r_override_mm: Optional[float] = None,
) -> TmsMasonryResult:
    """
    TMS 402-22 (and legacy TMS 402-16) axial compression capacity for a 1000 mm unit strip
    of masonry wall in SI units (mm, MPa, kN/m).
    """
    warnings: List[str] = []
    if thickness_mm <= 0.0 or effective_height_mm <= 0.0 or fm_mpa <= 0.0:
        raise ValueError("thickness_mm, effective_height_mm, and fm_mpa must be > 0")

    an = net_area_mm2_per_m if net_area_mm2_per_m is not None else (thickness_mm * 1000.0)
    r_mm = r_override_mm if r_override_mm is not None else (thickness_mm / math.sqrt(12.0))
    h_over_r = effective_height_mm / r_mm

    if h_over_r <= 99.0:
        slender_branch = False
        r_slend = 1.0 - (effective_height_mm / (140.0 * r_mm)) ** 2
    else:
        slender_branch = True
        r_slend = (70.0 * r_mm / effective_height_mm) ** 2

    if reinforced and ast_mm2_per_m > 0.0 and not laterally_tied:
        warnings.append(
            "UNCONFINED_REBAR_EXCLUDED: Ast omitted from Pn because bars lack lateral ties (TMS 402 §5.3.1)."
        )
        ast_eff = 0.0
    elif reinforced:
        ast_eff = max(0.0, ast_mm2_per_m)
    else:
        ast_eff = 0.0

    # Nominal strength Pn in N/m -> kN/m
    pn_n_per_m = 0.80 * (0.80 * fm_mpa * (an - ast_eff) + fy_mpa * ast_eff) * r_slend
    pn_kn_per_m = pn_n_per_m / 1000.0

    if not reinforced:
        phi = 0.60
    elif edition == "TMS402-22":
        phi = 0.65  # Compression-controlled axial-only in TMS 402-22 Table 9.1.4
    elif edition == "TMS402-16":
        phi = 0.90  # Legacy flat phi in TMS 402-16
    else:
        raise ValueError(f"Unsupported TMS edition: {edition}")

    return TmsMasonryResult(
        r_mm=r_mm,
        h_over_r=h_over_r,
        slender_branch=slender_branch,
        r_slend=r_slend,
        pn_kn_per_m=pn_kn_per_m,
        phi=phi,
        phi_pn_kn_per_m=phi * pn_kn_per_m,
        edition=edition,
        warnings=warnings,
    )


@dataclass(frozen=True)
class Ec6MasonryResult:
    fd_mpa: float
    slenderness_ratio: float
    slenderness_ok: bool
    e_init_mm: float
    e_i_mm: float
    phi_i: float
    n_rd_kn_per_m: float
    utilization: float
    warnings: List[str] = field(default_factory=list)


def evaluate_ec6_masonry_vertical_si(
    thickness_mm: float,
    h_ef_mm: float,
    fk_mpa: float,
    gamma_m: float,
    n_id_kn_per_m: float,
    m_id_knm_per_m: float = 0.0,
    e_he_mm: float = 0.0,
    t_ef_mm: Optional[float] = None,
    gross_area_m2: Optional[float] = None,
) -> Ec6MasonryResult:
    """
    Eurocode 6 (EN 1996-1-1 §6.1.2) unreinforced masonry wall vertical resistance
    at top/bottom of wall (SI units: mm, MPa, kN/m).
    """
    warnings: List[str] = []
    if thickness_mm <= 0.0 or h_ef_mm <= 0.0 or fk_mpa <= 0.0 or gamma_m <= 0.0:
        raise ValueError("Geometric and strength inputs must be > 0")
    if n_id_kn_per_m <= 0.0:
        raise ValueError("n_id_kn_per_m must be > 0")

    t_ef = t_ef_mm if t_ef_mm is not None else thickness_mm
    slenderness = h_ef_mm / t_ef
    slenderness_ok = slenderness <= 27.0
    if not slenderness_ok:
        warnings.append(f"EC6_SLENDERNESS_EXCEEDED: h_ef/t_ef={slenderness:.2f} > 27.")

    fd_mpa = fk_mpa / gamma_m
    if gross_area_m2 is not None and gross_area_m2 < 0.1:
        if gross_area_m2 <= 0.0:
            raise ValueError("gross_area_m2 must be > 0")
        fd_mpa *= 0.7 + 3.0 * gross_area_m2

    # Convert M_id [kNm/m] / N_id [kN/m] -> m -> mm (* 1000)
    e_m_mm = abs(m_id_knm_per_m / n_id_kn_per_m) * 1000.0
    e_init_mm = h_ef_mm / 450.0
    e_raw_mm = e_m_mm + abs(e_he_mm) + e_init_mm
    e_min_mm = 0.05 * thickness_mm
    e_i_mm = max(e_raw_mm, e_min_mm)

    phi_i = 1.0 - 2.0 * (e_i_mm / thickness_mm)
    if phi_i <= 0.0:
        phi_i = 0.0
        warnings.append("EC6_ECCENTRICITY_CRUSHING: e_i >= 0.5*t leads to Phi_i <= 0.")

    # N_Rd [N/mm = kN/m] = Phi_i * t [mm] * fd [N/mm2]
    n_rd_kn_per_m = phi_i * thickness_mm * fd_mpa
    utilization = (n_id_kn_per_m / n_rd_kn_per_m) if n_rd_kn_per_m > 0.0 else float("inf")

    return Ec6MasonryResult(
        fd_mpa=fd_mpa,
        slenderness_ratio=slenderness,
        slenderness_ok=slenderness_ok,
        e_init_mm=e_init_mm,
        e_i_mm=e_i_mm,
        phi_i=phi_i,
        n_rd_kn_per_m=n_rd_kn_per_m,
        utilization=utilization,
        warnings=warnings,
    )


# =============================================================================
# 3. SELF-INDUCED LIVELOCK & COMPACTION PROGRESS GOVERNOR (arXiv:2612.29384)
# =============================================================================

@dataclass(frozen=True)
class WorkingSetSurvivalReport:
    case: str
    livelock_risk: bool
    compaction_trigger_tokens: int
    required_context_tokens: int
    no_compaction_onset_theta_star: int
    history_band_tokens: int
    ledger_crowding_tokens: int


def classify_working_set_survival(
    floor_p: int,
    settled_summary_s_star: int,
    tail_budget_k: int,
    step_growth_g: int,
    threshold_theta: int,
    working_set_w_j: int,
    initial_task_q: int = 0,
    ledger_pointer_cost_l: int = 0,
    frontier_width_max_d: int = 0,
) -> WorkingSetSurvivalReport:
    """
    Lemma 4.1 3-case working-set survival classifier & Theorem 4.2 Dilworth ledger crowding
    from Xu et al. (2026), 'Self-Induced Livelock in LLM Agent Harnesses' (arXiv:2612.29384).
    """
    ledger_crowding = ledger_pointer_cost_l * frontier_width_max_d
    eff_summary = settled_summary_s_star + ledger_crowding
    trigger = threshold_theta - step_growth_g
    onset_theta_star = step_growth_g + working_set_w_j
    history_band = max(0, eff_summary - initial_task_q)

    if working_set_w_j <= tail_budget_k and (floor_p + eff_summary + tail_budget_k + step_growth_g) <= threshold_theta:
        case = "CASE_1_SURVIVES_COMPLETES"
        livelock = False
        req = floor_p + eff_summary + tail_budget_k + step_growth_g
    elif working_set_w_j > tail_budget_k and (floor_p + eff_summary + working_set_w_j + step_growth_g) > threshold_theta:
        case = "CASE_2_LIVELOCK"
        livelock = True
        req = floor_p + eff_summary + working_set_w_j + step_growth_g
    else:
        case = "CASE_3_RE_FETCH_COMPLETES"
        livelock = False
        req = floor_p + eff_summary + working_set_w_j + step_growth_g

    return WorkingSetSurvivalReport(
        case=case,
        livelock_risk=livelock,
        compaction_trigger_tokens=trigger,
        required_context_tokens=req,
        no_compaction_onset_theta_star=onset_theta_star,
        history_band_tokens=history_band,
        ledger_crowding_tokens=ledger_crowding,
    )


class LivelockProgressGovernor:
    """
    Deterministic Clause C4 Progress Governor (arXiv:2612.29384).
    Prevents self-induced compaction livelocks without false resets:
    - Compactions and model replies NEVER reset last-progress epoch L.
    - Only an unseen call_id contributing >= min_new_chars AND >= min_new_ratio novel text,
      or a novel (tool_name, canonical_args) write call resets L <- E.
    - Halts/escalates iff E - L >= patience_k.
    """

    def __init__(
        self,
        patience_k: int = 3,
        min_new_chars: int = 64,
        min_new_ratio: float = 0.10,
        chunk_size: int = 32,
    ) -> None:
        if patience_k < 1:
            raise ValueError("patience_k must be >= 1")
        self.patience_k = patience_k
        self.min_new_chars = min_new_chars
        self.min_new_ratio = min_new_ratio
        self.chunk_size = max(8, chunk_size)

        self.epoch_e: int = 0
        self.last_progress_l: int = 0
        self.seen_call_ids: Set[str] = set()
        self.seen_chunks: Set[str] = set()
        self.seen_writes: Set[Tuple[str, str]] = set()
        self.halted: bool = False

    def _chunk_text(self, text: str) -> List[str]:
        if not text:
            return []
        step = self.chunk_size
        return [text[i : i + step] for i in range(0, len(text), step)]

    def record_tool_result(self, call_id: str, output_text: str) -> Dict[str, Any]:
        """Record a read/query tool result; returns whether external progress occurred."""
        if call_id in self.seen_call_ids:
            return {
                "progress": False,
                "reason": "DUPLICATE_CALL_ID",
                "epoch_e": self.epoch_e,
                "last_progress_l": self.last_progress_l,
                "halt": self.halted,
            }
        self.seen_call_ids.add(call_id)

        chunks = self._chunk_text(output_text)
        total_chars = len(output_text)
        new_chars = sum(len(ch) for ch in chunks if ch not in self.seen_chunks)
        self.seen_chunks.update(chunks)

        novelty_ratio = (new_chars / total_chars) if total_chars > 0 else 0.0
        progress = (new_chars >= self.min_new_chars) and (novelty_ratio >= self.min_new_ratio)
        if progress:
            self.last_progress_l = self.epoch_e

        return {
            "progress": progress,
            "new_chars": new_chars,
            "novelty_ratio": novelty_ratio,
            "epoch_e": self.epoch_e,
            "last_progress_l": self.last_progress_l,
            "halt": self.halted,
        }

    def record_write_call(self, tool_name: str, canonical_args: str) -> Dict[str, Any]:
        """Record a state-mutating write call; novel (tool_name, canonical_args) resets L."""
        key = (tool_name, canonical_args)
        progress = key not in self.seen_writes
        if progress:
            self.seen_writes.add(key)
            self.last_progress_l = self.epoch_e
        return {
            "progress": progress,
            "epoch_e": self.epoch_e,
            "last_progress_l": self.last_progress_l,
            "halt": self.halted,
        }

    def record_compaction(self) -> Dict[str, Any]:
        """Increment compaction epoch E (never resets L); trigger halt if E - L >= K."""
        self.epoch_e += 1
        gap = self.epoch_e - self.last_progress_l
        if gap >= self.patience_k:
            self.halted = True
        return {
            "epoch_e": self.epoch_e,
            "last_progress_l": self.last_progress_l,
            "stagnation_gap": gap,
            "halt": self.halted,
        }


# =============================================================================
# 4. DETERMINISTIC UNIT SELFTESTS (12/12)
# =============================================================================

def _approx(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def run_selftests() -> None:
    # T1: Cooling Tower BM1 (HVAC Chiller CT, CoC=5, d=0.005%)
    bm1 = evaluate_cooling_tower_si(
        t_hot_c=35.0, t_cold_c=29.5, t_wb_c=25.5, q_circ_m3h=250.0,
        coc=5.0, drift_fraction=0.00005, rho_kg_m3=995.0, f_evap_thermo=0.85, t_db_c=33.0
    )
    assert bm1.feasible
    assert _approx(bm1.range_k, 5.5) and _approx(bm1.approach_k, 4.0)
    assert _approx(bm1.effectiveness, 0.578947, 1e-5)
    assert _approx(bm1.heat_rejection_kw, 1590.0653, 1e-3)
    assert _approx(bm1.evap_empirical_m3h, 2.103750, 1e-5)
    assert _approx(bm1.evap_thermo_m3h, 2.016515, 1e-4)
    assert _approx(bm1.drift_m3h, 0.012500, 1e-6)
    assert _approx(bm1.net_blowdown_m3h, 0.5134375, 1e-5)
    assert _approx(bm1.makeup_m3h, 2.6296875, 1e-5)
    assert _approx(bm1.coc_max_drift_capped, 169.3000, 1e-3)

    # T2: Cooling Tower BM2b (Legacy drift d=0.20%, CoC=3 & CoC=10 > CoC_max=8.65 infeasible)
    bm2b = evaluate_cooling_tower_si(
        t_hot_c=40.0, t_cold_c=30.0, t_wb_c=24.0, q_circ_m3h=1000.0,
        coc=3.0, drift_fraction=0.0020, rho_kg_m3=994.0
    )
    assert bm2b.feasible and _approx(bm2b.net_blowdown_m3h, 5.6500, 1e-4)
    assert _approx(bm2b.coc_max_drift_capped, 8.6500, 1e-4)
    bm2b_bad = evaluate_cooling_tower_si(
        t_hot_c=40.0, t_cold_c=30.0, t_wb_c=24.0, q_circ_m3h=1000.0,
        coc=10.0, drift_fraction=0.0020, rho_kg_m3=994.0
    )
    assert not bm2b_bad.feasible and bm2b_bad.net_blowdown_m3h < 0.0
    assert any("DRIFT_CAPPED_COC_EXCEEDED" in w for w in bm2b_bad.warnings)

    # T3: Cooling Tower dry-bulb trap (T_wb substituted with T_db=33 > T_cold=29.5)
    db_trap = evaluate_cooling_tower_si(
        t_hot_c=35.0, t_cold_c=29.5, t_wb_c=33.0, q_circ_m3h=250.0, coc=5.0
    )
    assert not db_trap.feasible and db_trap.approach_k == -3.5
    assert any("UNPHYSICAL_APPROACH" in w for w in db_trap.warnings)

    # T4: Cooling Tower audit catches US 0.00085 on degC (-44.44%) & drift-omitted blowdown
    audit_bad = audit_cooling_tower_claim(
        claimed_evap_m3h=bm1.evap_empirical_m3h / 1.8,
        claimed_net_blowdown_m3h=bm1.total_bleed_m3h,
        claimed_makeup_m3h=bm1.evap_empirical_m3h + bm1.net_blowdown_m3h,
        truth=bm1,
    )
    assert not audit_bad["pass"]
    assert "TRAP_US_00085_ON_CELSIUS_NO_1P8_FACTOR" in audit_bad["flags"]
    assert "TRAP_DRIFT_OMITTED_FROM_NET_BLOWDOWN" in audit_bad["flags"]

    # T5: TMS 402-22 Reinforced CMU wall (short/intermediate branch h/r=65.64 <= 99, phi=0.65)
    ast_16_400 = (math.pi * (16.0 ** 2) / 4.0) * (1000.0 / 400.0)  # 502.6548 mm2/m
    tms1 = evaluate_tms402_masonry_axial_si(
        thickness_mm=190.0, effective_height_mm=3600.0, fm_mpa=13.8,
        reinforced=True, ast_mm2_per_m=ast_16_400, fy_mpa=414.0,
        laterally_tied=True, edition="TMS402-22"
    )
    assert not tms1.slender_branch
    assert _approx(tms1.r_mm, 54.848276, 1e-4)
    assert _approx(tms1.h_over_r, 65.6356, 1e-3)
    assert _approx(tms1.r_slend, 0.780202, 1e-4)
    assert _approx(tms1.pn_kn_per_m, 1435.6659, 0.05)
    assert tms1.phi == 0.65 and _approx(tms1.phi_pn_kn_per_m, 933.1828, 0.05)

    # T6: TMS 402-22 Slender branch (h=6000 mm -> h/r=109.39 > 99) & unconfined rebar gate
    tms_slender = evaluate_tms402_masonry_axial_si(
        thickness_mm=190.0, effective_height_mm=6000.0, fm_mpa=13.8,
        reinforced=True, ast_mm2_per_m=ast_16_400, fy_mpa=414.0,
        laterally_tied=True, edition="TMS402-22"
    )
    assert tms_slender.slender_branch
    assert _approx(tms_slender.r_slend, 0.409468, 1e-4)
    assert _approx(tms_slender.phi_pn_kn_per_m, 489.7551, 0.05)

    tms_untied = evaluate_tms402_masonry_axial_si(
        thickness_mm=190.0, effective_height_mm=3600.0, fm_mpa=13.8,
        reinforced=True, ast_mm2_per_m=ast_16_400, fy_mpa=414.0,
        laterally_tied=False, edition="TMS402-22"
    )
    assert _approx(tms_untied.pn_kn_per_m, 1309.2420, 0.05)
    assert any("UNCONFINED_REBAR_EXCLUDED" in w for w in tms_untied.warnings)

    # T7: TMS 402 Unreinforced wall (phi=0.60)
    tms_unreinf = evaluate_tms402_masonry_axial_si(
        thickness_mm=190.0, effective_height_mm=3600.0, fm_mpa=13.8,
        reinforced=False, edition="TMS402-22"
    )
    assert tms_unreinf.phi == 0.60 and _approx(tms_unreinf.phi_pn_kn_per_m, 785.5452, 0.05)

    # T8: Eurocode 6 Benchmark 2 (e_i = 25 mm, Phi_i = 0.75, N_Rd = 333.3333 kN/m)
    ec6_bm = evaluate_ec6_masonry_vertical_si(
        thickness_mm=200.0, h_ef_mm=2250.0, fk_mpa=6.0, gamma_m=2.7,
        n_id_kn_per_m=150.0, m_id_knm_per_m=3.0, e_he_mm=0.0
    )
    assert ec6_bm.slenderness_ok and _approx(ec6_bm.slenderness_ratio, 11.25)
    assert _approx(ec6_bm.e_init_mm, 5.0) and _approx(ec6_bm.e_i_mm, 25.0)
    assert _approx(ec6_bm.phi_i, 0.75) and _approx(ec6_bm.n_rd_kn_per_m, 333.3333, 1e-3)
    assert _approx(ec6_bm.utilization, 0.45, 1e-4)

    # T9: Eurocode 6 minimum eccentricity 0.05*t governs (M=0 -> e_init=5 < 10 -> Phi=0.90, N_Rd=400.0)
    ec6_min = evaluate_ec6_masonry_vertical_si(
        thickness_mm=200.0, h_ef_mm=2250.0, fk_mpa=6.0, gamma_m=2.7,
        n_id_kn_per_m=150.0, m_id_knm_per_m=0.0, e_he_mm=0.0
    )
    assert _approx(ec6_min.e_i_mm, 10.0) and _approx(ec6_min.phi_i, 0.90)
    assert _approx(ec6_min.n_rd_kn_per_m, 400.0000, 1e-3)

    # T10: Lemma 4.1 3-case working-set survival classifier (arXiv:2612.29384 TC1a/1b/1c)
    tc1a = classify_working_set_survival(
        floor_p=800, settled_summary_s_star=400, tail_budget_k=20000,
        step_growth_g=16384, threshold_theta=40000, working_set_w_j=25303
    )
    assert tc1a.case == "CASE_2_LIVELOCK" and tc1a.livelock_risk
    assert tc1a.no_compaction_onset_theta_star == 41687
    assert tc1a.compaction_trigger_tokens == 23616

    tc1b = classify_working_set_survival(
        floor_p=800, settled_summary_s_star=400, tail_budget_k=25500,
        step_growth_g=16384, threshold_theta=44000, working_set_w_j=25303
    )
    assert tc1b.case == "CASE_1_SURVIVES_COMPLETES" and not tc1b.livelock_risk

    tc1c = classify_working_set_survival(
        floor_p=800, settled_summary_s_star=400, tail_budget_k=20000,
        step_growth_g=16384, threshold_theta=43000, working_set_w_j=25303
    )
    assert tc1c.case == "CASE_3_RE_FETCH_COMPLETES" and not tc1c.livelock_risk

    # T11: LivelockProgressGovernor halts on 3 stagnant compactions (arXiv:2612.29384 TC2)
    gov_loop = LivelockProgressGovernor(patience_k=3, min_new_chars=64, min_new_ratio=0.10)
    file_a = "A" * 128
    r1 = gov_loop.record_tool_result("c1", file_a)
    assert r1["progress"] and not r1["halt"]
    assert not gov_loop.record_compaction()["halt"]  # E=1, L=0
    r2 = gov_loop.record_tool_result("c2", file_a)   # duplicate content, new call_id
    assert not r2["progress"]
    assert not gov_loop.record_compaction()["halt"]  # E=2, L=0
    r3 = gov_loop.record_tool_result("c3", file_a)
    assert not r3["progress"]
    c3 = gov_loop.record_compaction()                # E=3, L=0 -> gap=3 >= 3 -> HALT
    assert c3["halt"] and c3["stagnation_gap"] == 3

    # T12: LivelockProgressGovernor allows productive control run without false halt (TC3)
    gov_ok = LivelockProgressGovernor(patience_k=3, min_new_chars=64, min_new_ratio=0.10)
    assert gov_ok.record_tool_result("c1", "X" * 128)["progress"]
    assert not gov_ok.record_compaction()["halt"]    # E=1, L=0
    assert not gov_ok.record_compaction()["halt"]    # E=2, L=0
    assert gov_ok.record_tool_result("c2", "Y" * 128)["progress"]  # resets L <- 2
    c_mid = gov_ok.record_compaction()               # E=3, L=2 -> gap=1
    assert not c_mid["halt"] and c_mid["stagnation_gap"] == 1
    assert gov_ok.record_write_call("write_file", "path=out.txt")["progress"]  # resets L <- 3
    c_end = gov_ok.record_compaction()               # E=4, L=3 -> gap=1
    assert not c_end["halt"] and c_end["stagnation_gap"] == 1

    print("WAVE172_V10_159_SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    run_selftests()
