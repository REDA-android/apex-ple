"""
APEX-HERMES v10.181 (Wave 194) — Deterministic Verification Guards:
  1. Advanced Heat Transfer: Heat Exchangers (LMTD & epsilon-NTU) and Extended Surface Fins (SI)
     - Lienhard & Lienhard (A Heat Transfer Textbook 6th ed.), Bergman/Incropera/DeWitt,
       Cengel & Ghajar, MIT OCW 2.51, Workforce LibreTexts 1.5, NPTEL Fins
     - LMTD with L'Hopital midpoint guard (avoiding 0/0 NaN & float64 cancellation),
       epsilon-NTU for counter-flow (L'Hopital C_r=1 guard), parallel-flow, phase-change (C_r=0),
       exact energy balance verifier, and adiabatic-tip fin efficiency vs effectiveness guard
  2. Three-Phase AC Power Factor Correction & Three-Phase Induction Motor Equivalent Circuit (SI)
     - IEEE Std 112-2017, MIT OCW 6.685 / 6.061, Engineering LibreTexts 9.4 (Fiore),
       Fitzgerald/Kingsley/Umans, Chapman 5th ed.
     - Balanced 3-phase PF correction (Delta vs Y C_Y = 3*C_Delta) and induction motor Thevenin
       reduction (P_ag, P_rcl, P_conv, tau_ind = P_ag/omega_sync = P_conv/omega_m, s_max, tau_max)
  3. Certified Self-Consistency — Martingale Majority Certificate (MMC, arXiv:2510.17472)
     - Anytime-valid sequential product-martingale e-processes (e_run, e_oth) in log-space,
       Ville's inequality + union-bound certification gate >= 2/eps, and label-free empirical SNR.

Pure Python 3 standard library only (zero external dependencies).
"""

from __future__ import annotations

import cmath
import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


# ============================================================================
# PART 1: HEAT EXCHANGERS (LMTD & EPSILON-NTU) AND EXTENDED SURFACE FINS (SI)
# ============================================================================
def ht_lmtd(dt1: float, dt2: float, rel_tol: float = 1e-8) -> float:
    """Log Mean Temperature Difference with L'Hopital midpoint guard against 0/0 cancellation."""
    if dt1 <= 0.0 or dt2 <= 0.0:
        raise ValueError(f"LMTD requires dt1 > 0 and dt2 > 0, got dt1={dt1}, dt2={dt2}")
    if abs(dt1 - dt2) / max(dt1, dt2) < rel_tol:
        return 0.5 * (dt1 + dt2)
    return (dt1 - dt2) / math.log(dt1 / dt2)


@dataclass(frozen=True)
class HeatExchangerResult:
    flow_type: str
    c_min_w_k: float
    c_max_w_k: float
    c_r: float
    ntu: float
    effectiveness: float
    q_watts: float
    t_hot_out: float
    t_cold_out: float
    dt_lm: float
    temp_cross: bool
    energy_balance_residual_w: float


def ht_heat_exchanger_ntu(
    flow_type: str,
    ua_w_k: float,
    c_hot_w_k: float,
    c_cold_w_k: float,
    t_hot_in: float,
    t_cold_in: float,
) -> HeatExchangerResult:
    """Solve heat exchanger via epsilon-NTU with exact LMTD & energy-balance cross-check."""
    if ua_w_k <= 0.0 or c_hot_w_k <= 0.0 or c_cold_w_k <= 0.0:
        raise ValueError("Require UA > 0, C_h > 0, and C_c > 0")
    if t_hot_in <= t_cold_in:
        raise ValueError("Require T_hot_in > T_cold_in")

    ftype = flow_type.lower().replace("-", "_")
    c_min = min(c_hot_w_k, c_cold_w_k)
    c_max = max(c_hot_w_k, c_cold_w_k)
    c_r = 0.0 if ftype == "phase_change" else (c_min / c_max)
    ntu = ua_w_k / c_min

    if ftype == "counter_flow":
        if abs(1.0 - c_r) < 1e-9:
            eps = ntu / (1.0 + ntu)
        else:
            exp_term = math.exp(-ntu * (1.0 - c_r))
            eps = (1.0 - exp_term) / (1.0 - c_r * exp_term)
    elif ftype == "parallel_flow":
        eps = (1.0 - math.exp(-ntu * (1.0 + c_r))) / (1.0 + c_r)
    elif ftype == "phase_change":
        eps = 1.0 - math.exp(-ntu)
    else:
        raise ValueError(f"Unsupported flow_type: {flow_type}")

    q_max = c_min * (t_hot_in - t_cold_in)
    q = eps * q_max
    t_hot_out = t_hot_in - q / c_hot_w_k
    t_cold_out = t_cold_in + q / c_cold_w_k

    if ftype == "parallel_flow":
        dt1 = t_hot_in - t_cold_in
        dt2 = t_hot_out - t_cold_out
    else:
        dt1 = t_hot_in - t_cold_out
        dt2 = t_hot_out - t_cold_in

    dt_lm = ht_lmtd(dt1, dt2)
    q_lmtd = ua_w_k * dt_lm
    residual = max(
        abs(q - q_lmtd),
        abs(q - c_hot_w_k * (t_hot_in - t_hot_out)),
        abs(q - c_cold_w_k * (t_cold_out - t_cold_in)),
    )

    return HeatExchangerResult(
        flow_type=ftype,
        c_min_w_k=c_min,
        c_max_w_k=c_max,
        c_r=c_r,
        ntu=ntu,
        effectiveness=eps,
        q_watts=q,
        t_hot_out=t_hot_out,
        t_cold_out=t_cold_out,
        dt_lm=dt_lm,
        temp_cross=t_cold_out > t_hot_out,
        energy_balance_residual_w=residual,
    )


@dataclass(frozen=True)
class AdiabaticFinResult:
    m_inv_m: float
    ml_dimless: float
    m_cap_w: float
    q_fin_w: float
    efficiency_eta_f: float
    effectiveness_eps_f: float
    fin_justified: bool


def ht_adiabatic_fin(
    h_w_m2k: float,
    perimeter_m: float,
    k_w_mk: float,
    area_c_m2: float,
    length_m: float,
    theta_b_k: float,
) -> AdiabaticFinResult:
    """Uniform cross-section straight/pin fin with adiabatic tip."""
    if min(h_w_m2k, perimeter_m, k_w_mk, area_c_m2, length_m) <= 0.0:
        raise ValueError("Require h, P, k, A_c, and L > 0")
    if theta_b_k <= 0.0:
        raise ValueError("Require base excess temperature theta_b > 0")

    m = math.sqrt((h_w_m2k * perimeter_m) / (k_w_mk * area_c_m2))
    ml = m * length_m
    m_cap = math.sqrt(h_w_m2k * perimeter_m * k_w_mk * area_c_m2) * theta_b_k
    th = math.tanh(ml)
    q_fin = m_cap * th
    eta_f = th / ml
    eps_f = math.sqrt((k_w_mk * perimeter_m) / (h_w_m2k * area_c_m2)) * th

    return AdiabaticFinResult(
        m_inv_m=m,
        ml_dimless=ml,
        m_cap_w=m_cap,
        q_fin_w=q_fin,
        efficiency_eta_f=eta_f,
        effectiveness_eps_f=eps_f,
        fin_justified=eps_f >= 2.0,
    )


# ============================================================================
# PART 2: THREE-PHASE AC POWER FACTOR CORRECTION & INDUCTION MOTOR (SI)
# ============================================================================
@dataclass(frozen=True)
class ThreePhasePfResult:
    omega_rad_s: float
    s1_va: float
    s2_va: float
    i_line_1_a: float
    i_line_2_a: float
    q1_var: float
    q2_var: float
    delta_qc_var: float
    c_delta_f: float
    c_wye_f: float


def elec_3phase_pf_correction(
    v_ll_v: float,
    freq_hz: float,
    power_w: float,
    pf_initial: float,
    pf_target: float,
) -> ThreePhasePfResult:
    """Balanced three-phase lagging power-factor correction (Delta vs Wye capacitance)."""
    if v_ll_v <= 0.0 or freq_hz <= 0.0 or power_w <= 0.0:
        raise ValueError("Require V_LL > 0, freq_hz > 0, power_w > 0")
    if not (0.0 < pf_initial < pf_target <= 1.0):
        raise ValueError("Require 0 < pf_initial < pf_target <= 1.0")

    omega = 2.0 * math.pi * freq_hz
    s1 = power_w / pf_initial
    s2 = power_w / pf_target
    sqrt3 = math.sqrt(3.0)
    i1 = s1 / (sqrt3 * v_ll_v)
    i2 = s2 / (sqrt3 * v_ll_v)
    q1 = power_w * math.tan(math.acos(pf_initial))
    q2 = power_w * math.tan(math.acos(pf_target))
    dqc = q1 - q2
    c_delta = dqc / (3.0 * omega * v_ll_v * v_ll_v)
    c_wye = 3.0 * c_delta

    return ThreePhasePfResult(
        omega_rad_s=omega,
        s1_va=s1,
        s2_va=s2,
        i_line_1_a=i1,
        i_line_2_a=i2,
        q1_var=q1,
        q2_var=q2,
        delta_qc_var=dqc,
        c_delta_f=c_delta,
        c_wye_f=c_wye,
    )


@dataclass(frozen=True)
class InductionMotorResult:
    n_sync_rpm: float
    omega_sync_rad_s: float
    omega_m_rad_s: float
    slip: float
    v_phase_v: float
    v_th_mag_v: float
    v_th_angle_deg: float
    r_th_ohm: float
    x_th_ohm: float
    i_rotor_a: float
    p_airgap_w: float
    p_rotor_cu_w: float
    p_conv_w: float
    tau_ind_nm: float
    s_max: float
    tau_max_nm: float


def elec_induction_motor_thevenin(
    v_ll_v: float,
    freq_hz: float,
    poles: int,
    r1_ohm: float,
    x1_ohm: float,
    xm_ohm: float,
    r2_ohm: float,
    x2_ohm: float,
    slip: float,
) -> InductionMotorResult:
    """IEEE Std 112 per-phase Y-connected 3-phase induction motor Thevenin reduction."""
    if v_ll_v <= 0.0 or freq_hz <= 0.0 or poles < 2 or poles % 2 != 0:
        raise ValueError("Require V_LL > 0, freq_hz > 0, even poles >= 2")
    if min(r1_ohm, x1_ohm, xm_ohm, r2_ohm, x2_ohm) < 0.0 or r2_ohm <= 0.0 or xm_ohm <= 0.0:
        raise ValueError("Require non-negative impedances with R2 > 0 and Xm > 0")
    if not (0.0 < slip <= 1.0):
        raise ValueError(f"Motoring slip must be in (0, 1], got {slip}")

    n_sync = (120.0 * freq_hz) / poles
    omega_sync = (4.0 * math.pi * freq_hz) / poles
    omega_m = omega_sync * (1.0 - slip)
    v_phi = v_ll_v / math.sqrt(3.0)

    z1 = complex(r1_ohm, x1_ohm)
    zm = complex(0.0, xm_ohm)
    v_th = v_phi * zm / (z1 + zm)
    z_th = (z1 * zm) / (z1 + zm)
    r_th, x_th = z_th.real, z_th.imag
    v_th_mag = abs(v_th)

    i2 = v_th_mag / math.hypot(r_th + r2_ohm / slip, x_th + x2_ohm)
    p_ag = 3.0 * i2 * i2 * (r2_ohm / slip)
    p_rcl = slip * p_ag
    p_conv = (1.0 - slip) * p_ag
    tau_ind = p_ag / omega_sync

    denom_sqrt = math.hypot(r_th, x_th + x2_ohm)
    s_max = r2_ohm / denom_sqrt
    tau_max = (3.0 * v_th_mag * v_th_mag) / (2.0 * omega_sync * (r_th + denom_sqrt))

    return InductionMotorResult(
        n_sync_rpm=n_sync,
        omega_sync_rad_s=omega_sync,
        omega_m_rad_s=omega_m,
        slip=slip,
        v_phase_v=v_phi,
        v_th_mag_v=v_th_mag,
        v_th_angle_deg=math.degrees(cmath.phase(v_th)),
        r_th_ohm=r_th,
        x_th_ohm=x_th,
        i_rotor_a=i2,
        p_airgap_w=p_ag,
        p_rotor_cu_w=p_rcl,
        p_conv_w=p_conv,
        tau_ind_nm=tau_ind,
        s_max=s_max,
        tau_max_nm=tau_max,
    )


# ============================================================================
# PART 3: CERTIFIED SELF-CONSISTENCY — MMC (arXiv:2510.17472)
# ============================================================================
@dataclass(frozen=True)
class MmcResult:
    certified: bool
    stop_n: int
    answer: str
    e_run: float
    e_oth: float
    snr: float
    counts_sfo: Tuple[int, int, int]


def _top_two(counter: Counter) -> Tuple[Optional[str], Optional[str]]:
    if not counter:
        return None, None
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    leader = ranked[0][0]
    runner = ranked[1][0] if len(ranked) > 1 else None
    return leader, runner


def mmc_certified_self_consistency(
    stream: Sequence[str],
    eps: float = 0.05,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    theta_min: float = 0.501,
    theta_max: float = 0.99,
) -> MmcResult:
    """Martingale Majority Certificate (arXiv:2510.17472, App. B.2) in log-space."""
    if not stream:
        raise ValueError("stream must be non-empty")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"Failure probability eps must be in (0, 1), got {eps}")
    if not (0.5 < theta_min < theta_max <= 1.0):
        raise ValueError("Require 0.5 < theta_min < theta_max <= 1.0")

    log_thresh = math.log(2.0 / eps)
    counts: Counter = Counter()
    s = f = o = 0
    log_e_run = 0.0
    log_e_oth = 0.0
    certified = False
    stop_n = len(stream)

    for idx, x_n in enumerate(stream, start=1):
        leader_prev, runner_prev = _top_two(counts)
        if leader_prev is not None:
            theta_n = min(
                theta_max,
                max(theta_min, (s + alpha_prior) / (s + f + alpha_prior + beta_prior)),
            )
            lam_n = min(
                theta_max,
                max(theta_min, (s + alpha_prior) / (s + o + alpha_prior + beta_prior)),
            )
            if x_n == leader_prev:
                s += 1
                log_e_run += math.log(2.0 * theta_n)
                log_e_oth += math.log(2.0 * lam_n)
            elif runner_prev is not None and x_n == runner_prev:
                f += 1
                log_e_run += math.log(2.0 * (1.0 - theta_n))
            else:
                o += 1
                log_e_oth += math.log(2.0 * (1.0 - lam_n))

        counts[x_n] += 1
        if min(log_e_run, log_e_oth) >= log_thresh:
            certified = True
            stop_n = idx
            break

    leader, runner = _top_two(counts)
    assert leader is not None
    n1 = counts[leader]
    n2 = counts[runner] if runner is not None else 0
    num = (n1 - n2) ** 2
    den = stop_n * (n1 + n2) - num
    if num == 0:
        snr = 0.0
    elif den <= 0:
        snr = math.inf
    else:
        snr = num / den

    return MmcResult(
        certified=certified,
        stop_n=stop_n,
        answer=leader,
        e_run=math.exp(log_e_run),
        e_oth=math.exp(log_e_oth),
        snr=snr,
        counts_sfo=(s, f, o),
    )


# ============================================================================
# DETERMINISTIC SELF-TESTS (12/12)
# ============================================================================
def _run_selftests() -> None:
    # 1. Balanced counter-flow heat exchanger (C_r = 1 L'Hopital guard)
    h1 = ht_heat_exchanger_ntu("counter_flow", 6000.0, 4000.0, 4000.0, 120.0, 20.0)
    assert math.isclose(h1.c_r, 1.0, abs_tol=1e-12)
    assert math.isclose(h1.ntu, 1.5, abs_tol=1e-12)
    assert math.isclose(h1.effectiveness, 0.6, abs_tol=1e-12)
    assert math.isclose(h1.q_watts, 240000.0, abs_tol=1e-9)
    assert math.isclose(h1.dt_lm, 40.0, abs_tol=1e-12)
    assert h1.temp_cross and h1.energy_balance_residual_w < 1e-9

    # 2. Unbalanced counter-flow vs parallel-flow (strict upper bound 1/(1+C_r))
    h2 = ht_heat_exchanger_ntu("counter_flow", 6000.0, 3000.0, 6000.0, 120.0, 20.0)
    h3 = ht_heat_exchanger_ntu("parallel_flow", 6000.0, 3000.0, 6000.0, 120.0, 20.0)
    assert math.isclose(h2.effectiveness, 0.774600326439, abs_tol=1e-9)
    assert math.isclose(h2.q_watts, 232380.097932, abs_tol=1e-4)
    assert h2.temp_cross and h2.energy_balance_residual_w < 1e-8
    assert math.isclose(h3.effectiveness, 0.633475287755, abs_tol=1e-9)
    assert h3.effectiveness < 1.0 / (1.0 + h3.c_r)
    assert not h3.temp_cross and h3.energy_balance_residual_w < 1e-8

    # 3. Phase-change heat exchanger (C_r = 0) & LMTD near-equality stability
    h_pc = ht_heat_exchanger_ntu("phase_change", 6000.0, 1e12, 3000.0, 100.0, 20.0)
    assert math.isclose(h_pc.effectiveness, 1.0 - math.exp(-2.0), abs_tol=1e-12)
    assert math.isclose(ht_lmtd(40.0, 40.0 * (1.0 - 1e-12)), 40.0, rel_tol=1e-11)

    # 4. Adiabatic-tip pin fin efficiency vs effectiveness
    d_pin = 0.005
    f4 = ht_adiabatic_fin(40.0, math.pi * d_pin, 200.0, math.pi * d_pin * d_pin / 4.0, 0.05, 60.0)
    assert math.isclose(f4.m_inv_m, 12.6491106407, abs_tol=1e-7)
    assert math.isclose(f4.q_fin_w, 1.6682380857, abs_tol=1e-7)
    assert math.isclose(f4.efficiency_eta_f, 0.8850277920, abs_tol=1e-7)
    assert math.isclose(f4.effectiveness_eps_f, 35.4011116791, abs_tol=1e-6)
    assert f4.fin_justified

    # 5. Three-phase PF correction (50 Hz & 60 Hz, exact C_Y = 3*C_Delta)
    e5 = elec_3phase_pf_correction(400.0, 50.0, 100e3, 0.75, 0.95)
    assert math.isclose(e5.delta_qc_var, 55323.29985, abs_tol=1e-2)
    assert math.isclose(e5.c_delta_f, 3.668740266e-4, rel_tol=1e-7)
    assert math.isclose(e5.c_wye_f / e5.c_delta_f, 3.0, abs_tol=1e-12)
    e6 = elec_3phase_pf_correction(480.0, 60.0, 250e3, 0.70, 0.92)
    assert math.isclose(e6.delta_qc_var, 148551.4613, abs_tol=1e-1)
    assert math.isclose(e6.c_delta_f, 5.700882370e-4, rel_tol=1e-7)

    # 6. Three-phase induction motor (60 Hz, 4-pole, 460 V) + exact torque identity
    m6 = elec_induction_motor_thevenin(460.0, 60.0, 4, 0.641, 1.106, 26.3, 0.332, 0.464, 0.03)
    assert math.isclose(m6.n_sync_rpm, 1800.0, abs_tol=1e-12)
    assert math.isclose(m6.v_th_mag_v, 254.7936159, abs_tol=1e-5)
    assert math.isclose(m6.i_rotor_a, 21.67012377, abs_tol=1e-5)
    assert math.isclose(m6.p_airgap_w, 15590.52957, abs_tol=1e-2)
    assert math.isclose(m6.tau_ind_nm, 82.71032824, abs_tol=1e-5)
    assert math.isclose(m6.tau_ind_nm, m6.p_conv_w / m6.omega_m_rad_s, rel_tol=1e-12)
    assert math.isclose(m6.s_max, 0.2014115345, abs_tol=1e-7)
    assert math.isclose(m6.tau_max_nm, 230.8017132, abs_tol=1e-4)

    # 7. Three-phase induction motor (50 Hz, 6-pole, 400 V) + tau_ind(s_max) == tau_max
    m7 = elec_induction_motor_thevenin(400.0, 50.0, 6, 0.42, 0.85, 22.0, 0.25, 0.60, 0.04)
    assert math.isclose(m7.p_airgap_w, 20096.4906, abs_tol=1e-2)
    assert math.isclose(m7.tau_ind_nm, 191.9073491, abs_tol=1e-4)
    assert math.isclose(m7.tau_max_nm, 379.1958998, abs_tol=1e-4)
    m7_peak = elec_induction_motor_thevenin(400.0, 50.0, 6, 0.42, 0.85, 22.0, 0.25, 0.60, m7.s_max)
    assert math.isclose(m7_peak.tau_ind_nm, m7.tau_max_nm, rel_tol=1e-12)

    # 8. Induction motor trap check: V_LL instead of V_phi inflates torque by exact 3x
    m_trap = elec_induction_motor_thevenin(460.0 * math.sqrt(3.0), 60.0, 4, 0.641, 1.106, 26.3, 0.332, 0.464, 0.03)
    assert math.isclose(m_trap.tau_ind_nm / m6.tau_ind_nm, 3.0, rel_tol=1e-12)

    # 9. MMC Test 1: Easy unanimous stream certifies early at n=10 (84.4% savings vs 64)
    r9 = mmc_certified_self_consistency(["A"] * 64, eps=0.05)
    assert r9.certified and r9.stop_n == 10 and r9.answer == "A"
    assert math.isclose(r9.e_run, 51.3024, abs_tol=1e-3)
    assert math.isclose(r9.e_oth, 51.3024, abs_tol=1e-3)
    assert math.isinf(r9.snr) and r9.counts_sfo == (9, 0, 0)

    # 10. MMC Test 2: Contested 50-50 stream refuses certification
    r10 = mmc_certified_self_consistency(["A", "B"] * 16, eps=0.05)
    assert not r10.certified and r10.stop_n == 32
    assert r10.e_run < 40.0 and r10.snr == 0.0

    # 11. MMC Test 3: Dispersed tail mass (e_run >= 40 yet e_oth < 40 blocks premature stop)
    tail_stream = ["A", "B"] + ["A"] * 9 + ["C", "D", "E", "F", "G", "H", "I", "J", "K"]
    r11 = mmc_certified_self_consistency(tail_stream, eps=0.05)
    assert not r11.certified and r11.stop_n == 20 and r11.answer == "A"
    assert r11.e_run >= 40.0 and r11.e_oth < 40.0

    # 12. Domain validation guards
    for bad_call in (
        lambda: ht_lmtd(-5.0, 10.0),
        lambda: ht_heat_exchanger_ntu("counter_flow", 100.0, 100.0, 100.0, 50.0, 60.0),
        lambda: elec_3phase_pf_correction(400.0, 50.0, 100e3, 0.95, 0.80),
        lambda: elec_induction_motor_thevenin(400.0, 50.0, 3, 0.4, 0.8, 20.0, 0.2, 0.6, 0.04),
        lambda: elec_induction_motor_thevenin(400.0, 50.0, 4, 0.4, 0.8, 20.0, 0.2, 0.6, 0.0),
        lambda: mmc_certified_self_consistency([], eps=0.05),
        lambda: mmc_certified_self_consistency(["A"], eps=1.5),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError was not raised")
        except ValueError:
            pass

    print("WAVE 194 (v10.181) HEATEX + 3PHASE + MMC SELFTESTS: 12/12 PASS")


if __name__ == "__main__":
    _run_selftests()
