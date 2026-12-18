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
