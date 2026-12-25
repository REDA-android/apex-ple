# Copyright 2026 Mohamed Reda Elkrouchni
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-Token Offline Physical Engineering Toolbox for APEX-HERMES v8.0.

Injected into `/tmp/_apex_toolbox.py` inside every Harbor task container so
the agent can run deterministic geometry coverage, 3D MEP clearance/clash,
3-phase electrical voltage drop, Darcy-Weisbach hydraulics, and IFC4 audits
without re-deriving boilerplate or risking arithmetic/unit errors.
"""

from __future__ import annotations

import math
import pathlib
import re
from typing import Any


def check_rect_coverage(
    boundary: tuple[float, float, float, float],
    rects: list[tuple[float, float, float, float]],
    tol: float = 1e-4,
) -> dict[str, Any]:
  """Verify that 2D rectangles (x1, y1, x2, y2) cover `boundary` with zero overlap/gap.

  Uses Shapely if available, otherwise exact coordinate-compression grid integration.
  """
  bx1, by1, bx2, by2 = boundary
  target_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
  xs = sorted({bx1, bx2} | {x for r in rects for x in (r[0], r[2])})
  ys = sorted({by1, by2} | {y for r in rects for y in (r[1], r[3])})

  covered = 0.0
  overlap = 0.0
  out_of_bounds = 0.0
  for i in range(len(xs) - 1):
    cx = 0.5 * (xs[i] + xs[i + 1])
    dx = xs[i + 1] - xs[i]
    if dx <= 0:
      continue
    in_bx = bx1 <= cx <= bx2
    for j in range(len(ys) - 1):
      cy = 0.5 * (ys[j] + ys[j + 1])
      dy = ys[j + 1] - ys[j]
      if dy <= 0:
        continue
      cell_area = dx * dy
      hits = sum(1 for (x1, y1, x2, y2) in rects if x1 <= cx <= x2 and y1 <= cy <= y2)
      in_b = in_bx and (by1 <= cy <= by2)
      if in_b:
        if hits >= 1:
          covered += cell_area
        if hits > 1:
          overlap += cell_area * (hits - 1)
      elif hits >= 1:
        out_of_bounds += cell_area

  gap = max(0.0, target_area - covered)
  return {
      "ok": gap <= tol and overlap <= tol and out_of_bounds <= tol,
      "target_area": target_area,
      "covered_area": covered,
      "gap_area": gap,
      "overlap_area": overlap,
      "out_of_bounds_area": out_of_bounds,
  }


def check_3d_clearance(
    boxes_a: list[tuple[str, float, float, float, float, float, float]],
    boxes_b: list[tuple[str, float, float, float, float, float, float]],
    min_clearance: float = 0.0,
) -> dict[str, Any]:
  """Check 3D AABB clashes & minimum clearances between two sets of elements.

  Each box is `(label, xmin, ymin, zmin, xmax, ymax, zmax)`.
  """
  violations: list[dict[str, Any]] = []
  for la, ax1, ay1, az1, ax2, ay2, az2 in boxes_a:
    for lb, bx1, by1, bz1, bx2, by2, bz2 in boxes_b:
      dx = max(0.0, bx1 - ax2, ax1 - bx2)
      dy = max(0.0, by1 - ay2, ay1 - by2)
      dz = max(0.0, bz1 - az2, az1 - bz2)
      dist = math.sqrt(dx * dx + dy * dy + dz * dz)
      if dist < min_clearance - 1e-9 or (min_clearance == 0.0 and dist == 0.0):
        violations.append({"a": la, "b": lb, "distance": round(dist, 6), "required": min_clearance})
  return {
      "ok": len(violations) == 0,
      "violation_count": len(violations),
      "violations": violations[:50],
  }


def voltage_drop_3ph(
    current_a: float,
    length_m: float,
    r_ohm_per_km: float,
    x_ohm_per_km: float,
    power_factor: float,
    v_ll: float,
    parallel_sets: int = 1,
) -> dict[str, float]:
  """Exact IEEE 3-phase line-to-line voltage drop calculation."""
  pf = max(0.0, min(1.0, power_factor))
  sin_phi = math.sqrt(max(0.0, 1.0 - pf * pf))
  km = length_m / 1000.0
  vd = (math.sqrt(3.0) * current_a * km * (r_ohm_per_km * pf + x_ohm_per_km * sin_phi)) / max(1, parallel_sets)
  pct = (vd / v_ll) * 100.0 if v_ll > 0 else 0.0
  return {"vd_volts": vd, "vd_percent": pct, "v_receiving": v_ll - vd}


def darcy_weisbach_dp(
    flow_m3s: float,
    diameter_m: float,
    length_m: float,
    roughness_m: float = 4.5e-5,
    rho_kg_m3: float = 998.2,
    mu_pa_s: float = 1.002e-3,
    k_minor: float = 0.0,
) -> dict[str, float]:
  """Exact Darcy-Weisbach pressure drop (Swamee-Jain turbulent / 64/Re laminar)."""
  area = 0.25 * math.pi * diameter_m * diameter_m
  vel = flow_m3s / area if area > 0 else 0.0
  re_num = (rho_kg_m3 * vel * diameter_m) / mu_pa_s if mu_pa_s > 0 else 0.0
  if re_num <= 0:
    f = 0.0
  elif re_num < 2300.0:
    f = 64.0 / re_num
  else:
    term = (roughness_m / (3.7 * diameter_m)) + (5.74 / (re_num ** 0.9))
    f = 0.25 / (math.log10(term) ** 2)
  dyn_p = 0.5 * rho_kg_m3 * vel * vel
  dp_pa = (f * (length_m / diameter_m) + k_minor) * dyn_p
  head_m = dp_pa / (rho_kg_m3 * 9.80665)
  return {"velocity_ms": vel, "reynolds": re_num, "friction_f": f, "dp_pa": dp_pa, "head_m": head_m}


def audit_ifc_inventory(ifc_path: str | pathlib.Path) -> dict[str, Any]:
  """Fast stdlib IFC4 entity inventory and GlobalId uniqueness check."""
  text = pathlib.Path(ifc_path).read_text(encoding="utf-8", errors="ignore")
  counts: dict[str, int] = {}
  for m in re.finditer(r"=\s*(IFC[A-Z0-9_]+)\s*\(", text):
    ent = m.group(1)
    counts[ent] = counts.get(ent, 0) + 1
  guids = re.findall(r"=\s*IFC[A-Z0-9_]+\(\s*'([0-9A-Za-z_$]{22})'", text)
  dups = len(guids) - len(set(guids))
  top = sorted(counts.items(), key=lambda kv: -kv[1])[:25]
  return {
      "total_entities": sum(counts.values()),
      "guid_count": len(guids),
      "duplicate_guids": dups,
      "ok": dups == 0,
      "top_entities": dict(top),
  }


def route_mep_3d_grid(
    obstacles_aabb: list[tuple[float, float, float, float, float, float]],
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    clearance: float = 0.0,
    step: float = 0.5,
    bend_penalty: float = 2.0,
    margin: float = 2.0,
    max_nodes: int = 200000,
) -> dict[str, Any]:
  """Exact 6-direction orthogonal 3D A* MEP router with bend penalty & obstacle inflation.

  Each obstacle is `(xmin, ymin, zmin, xmax, ymax, zmax)`.
  Returns collision-free polyline waypoints, total length, and bend count.
  """
  import heapq

  if step <= 0:
    return {"ok": False, "error": "step must be > 0", "waypoints": []}

  inflated = [
      (x1 - clearance, y1 - clearance, z1 - clearance, x2 + clearance, y2 + clearance, z2 + clearance)
      for (x1, y1, z1, x2, y2, z2) in obstacles_aabb
  ]
  all_xs = [start[0], goal[0]] + [v for b in inflated for v in (b[0], b[3])]
  all_ys = [start[1], goal[1]] + [v for b in inflated for v in (b[1], b[4])]
  all_zs = [start[2], goal[2]] + [v for b in inflated for v in (b[2], b[5])]
  min_x, max_x = min(all_xs) - margin, max(all_xs) + margin
  min_y, max_y = min(all_ys) - margin, max(all_ys) + margin
  min_z, max_z = min(all_zs) - margin, max(all_zs) + margin

  def to_idx(pt: tuple[float, float, float]) -> tuple[int, int, int]:
    return (
        int(round((pt[0] - min_x) / step)),
        int(round((pt[1] - min_y) / step)),
        int(round((pt[2] - min_z) / step)),
    )

  def to_pt(idx: tuple[int, int, int]) -> tuple[float, float, float]:
    return (round(min_x + idx[0] * step, 4), round(min_y + idx[1] * step, 4), round(min_z + idx[2] * step, 4))

  def blocked(idx: tuple[int, int, int]) -> bool:
    x, y, z = to_pt(idx)
    if x < min_x or x > max_x or y < min_y or y > max_y or z < min_z or z > max_z:
      return True
    for (x1, y1, z1, x2, y2, z2) in inflated:
      if x1 <= x <= x2 and y1 <= y <= y2 and z1 <= z <= z2:
        return True
    return False

  s_idx = to_idx(start)
  g_idx = to_idx(goal)
  dirs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

  def h(i: tuple[int, int, int]) -> float:
    return (abs(i[0] - g_idx[0]) + abs(i[1] - g_idx[1]) + abs(i[2] - g_idx[2])) * step

  pq: list[tuple[float, float, tuple[int, int, int], int]] = [(h(s_idx), 0.0, s_idx, -1)]
  best: dict[tuple[tuple[int, int, int], int], float] = {(s_idx, -1): 0.0}
  parent: dict[tuple[tuple[int, int, int], int], tuple[tuple[int, int, int], int]] = {}
  visited = 0

  while pq and visited < max_nodes:
    _, g_cost, cur, pdir = heapq.heappop(pq)
    visited += 1
    if cur == g_idx:
      raw_path: list[tuple[int, int, int]] = []
      state: tuple[tuple[int, int, int], int] | None = (cur, pdir)
      while state is not None:
        raw_path.append(state[0])
        state = parent.get(state)
      raw_path.reverse()
      # Compress collinear points into clean corner waypoints
      pts = [to_pt(i) for i in raw_path]
      waypoints = [pts[0]]
      for k in range(1, len(pts) - 1):
        d1 = (pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2])
        d2 = (pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1], pts[k + 1][2] - pts[k][2])
        if d1 != d2:
          waypoints.append(pts[k])
      if len(pts) > 1:
        waypoints.append(pts[-1])
      length = sum(
          abs(waypoints[i + 1][0] - waypoints[i][0])
          + abs(waypoints[i + 1][1] - waypoints[i][1])
          + abs(waypoints[i + 1][2] - waypoints[i][2])
          for i in range(len(waypoints) - 1)
      )
      return {
          "ok": True,
          "waypoints": waypoints,
          "length": round(length, 4),
          "bends": max(0, len(waypoints) - 2),
          "visited": visited,
      }
    if g_cost > best.get((cur, pdir), math.inf):
      continue
    for d_id, (dx, dy, dz) in enumerate(dirs):
      nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
      if nxt != g_idx and blocked(nxt):
        continue
      turn = bend_penalty if (pdir != -1 and d_id != pdir) else 0.0
      ng = g_cost + step + turn
      st = (nxt, d_id)
      if ng < best.get(st, math.inf):
        best[st] = ng
        parent[st] = (cur, pdir)
        heapq.heappush(pq, (ng + h(nxt), ng, nxt, d_id))

  return {"ok": False, "error": "no path found within max_nodes", "visited": visited, "waypoints": []}


def cut_fill_balance(elevations: list[float], cell_area: float = 1.0) -> dict[str, float]:
  """Solve exact balanced pad elevation where Cut Volume == Fill Volume."""
  if not elevations:
    return {"pad_elevation": 0.0, "cut_volume": 0.0, "fill_volume": 0.0}
  lo, hi = min(elevations), max(elevations)
  for _ in range(60):
    mid = 0.5 * (lo + hi)
    cut = sum(max(0.0, z - mid) for z in elevations) * cell_area
    fill = sum(max(0.0, mid - z) for z in elevations) * cell_area
    if cut > fill:
      lo = mid
    else:
      hi = mid
  pad = 0.5 * (lo + hi)
  cut = sum(max(0.0, z - pad) for z in elevations) * cell_area
  fill = sum(max(0.0, pad - z) for z in elevations) * cell_area
  return {"pad_elevation": pad, "cut_volume": cut, "fill_volume": fill}


def verify_conservation_balance(
    inputs: float,
    outputs: float,
    losses: float = 0.0,
    tol_frac: float = 0.005,
    label: str = "balance",
) -> dict[str, Any]:
  """Black-box conservation check (mass, energy, Kirchhoff power: in == out + losses)."""
  denom = max(abs(inputs), abs(outputs + losses), 1e-12)
  rel_err = abs(inputs - (outputs + losses)) / denom
  return {
      "label": label,
      "ok": rel_err <= tol_frac,
      "inputs": inputs,
      "outputs_plus_losses": outputs + losses,
      "relative_error": rel_err,
      "tolerance": tol_frac,
  }


def mc_sensitivity_check(
    params: dict[str, float],
    is_valid_fn: Any,
    rel_jitter: float = 0.01,
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
  """Deterministic ±1% perturbation check to detect fragile knife-edge G=1 designs."""
  import random
  rng = random.Random(seed)
  if n_trials <= 0:
    return {"ok": True, "pass_rate": 1.0, "passed": 0, "trials": 0}
  passed = 0
  for _ in range(n_trials):
    perturbed = {
        k: v * (1.0 + rng.uniform(-rel_jitter, rel_jitter))
        for k, v in params.items()
    }
    if is_valid_fn(perturbed):
      passed += 1
  rate = passed / n_trials
  return {
      "ok": rate >= 0.95,
      "pass_rate": round(rate, 4),
      "passed": passed,
      "trials": n_trials,
      "rel_jitter": rel_jitter,
  }


def solve_milp_exact(
    costs: list[float],
    a_ub: list[list[float]],
    b_ub: list[float],
    bounds: list[tuple[float, float]],
    integrality: list[int] | None = None,
) -> dict[str, Any]:
  """Exact HiGHS MILP wrapper (uses scipy.optimize.milp when available)."""
  try:
    import numpy as np
    from scipy.optimize import LinearConstraint, Bounds, milp
    c = np.asarray(costs, dtype=float)
    A = np.asarray(a_ub, dtype=float)
    bu = np.asarray(b_ub, dtype=float)
    lb = np.asarray([b[0] for b in bounds], dtype=float)
    ub = np.asarray([b[1] for b in bounds], dtype=float)
    integ = np.asarray(integrality if integrality is not None else [1] * len(costs), dtype=int)
    res = milp(c=c, constraints=LinearConstraint(A, -np.inf, bu), bounds=Bounds(lb, ub), integrality=integ)
    return {
        "ok": bool(res.success),
        "obj": float(res.fun) if res.success else None,
        "x": [float(v) for v in res.x] if res.success else [],
        "status": str(res.message),
    }
  except Exception as exc:
    return {"ok": False, "obj": None, "x": [], "status": f"milp unavailable: {exc}"}

