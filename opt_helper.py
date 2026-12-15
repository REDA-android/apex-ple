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

"""Zero-Dependency Evolutionary & Grid Optimizer Helper for APEX-HERMES v6.1.

Inspired by AlphaEvolve, FunSearch, and MoMoA Researcher's standardized
Optimizer + append-only Research Logger: evaluates discrete/zoned engineering
candidates against strict hard-gate feasibility (G=1) first, then minimizes
cost/weight (or maximizes objective O') while logging every trial to
`/tmp/memory/EXP_LOG.md`.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import random
from typing import Any, Callable

EXP_LOG_DEFAULT = pathlib.Path("/tmp/memory/EXP_LOG.md")


def _append_log(log_path: pathlib.Path, line: str) -> None:
  log_path.parent.mkdir(parents=True, exist_ok=True)
  if not log_path.exists():
    log_path.write_text("# APEX-HERMES Experiment Log (Append-Only)\n\n", encoding="utf-8")
  with log_path.open("a", encoding="utf-8") as fh:
    fh.write(line.rstrip() + "\n")


def grid_search(
    space: dict[str, list[Any]],
    eval_fn: Callable[[dict[str, Any]], tuple[bool, float, str]],
    *,
    minimize: bool = True,
    max_evals: int = 500,
    log_path: str | pathlib.Path = EXP_LOG_DEFAULT,
) -> dict[str, Any]:
  """Evaluates Cartesian combinations (bounded by `max_evals`) for G=1 & O'."""
  keys = list(space.keys())
  combos = itertools.product(*(space[k] for k in keys))
  best_feasible: dict[str, Any] | None = None
  best_obj: float | None = None
  evaluated = 0
  feasible_count = 0
  lp = pathlib.Path(log_path)

  for vals in combos:
    if evaluated >= max_evals:
      break
    cand = dict(zip(keys, vals))
    ok, obj, note = eval_fn(cand)
    evaluated += 1
    if ok:
      feasible_count += 1
      better = (
          best_obj is None
          or (obj < best_obj if minimize else obj > best_obj)
      )
      if better:
        best_obj = obj
        best_feasible = {"params": cand, "obj": obj, "note": note}
        _append_log(lp, f"- [GRID BEST G=1] obj={obj:.6g} params={json.dumps(cand)} | {note}")

  _append_log(lp, f"- [GRID SUMMARY] evaluated={evaluated} feasible={feasible_count} best={best_feasible}")
  return {
      "evaluated": evaluated,
      "feasible_count": feasible_count,
      "best": best_feasible,
  }


def evolve_discrete(
    init_candidates: list[dict[str, Any]],
    space: dict[str, list[Any]],
    eval_fn: Callable[[dict[str, Any]], tuple[bool, float, str]],
    *,
    minimize: bool = True,
    generations: int = 30,
    pop_size: int = 16,
    seed: int = 42,
    log_path: str | pathlib.Path = EXP_LOG_DEFAULT,
) -> dict[str, Any]:
  """AlphaEvolve/FunSearch-style discrete evolutionary search preserving G=1."""
  rng = random.Random(seed)
  keys = list(space.keys())
  lp = pathlib.Path(log_path)
  seen: dict[str, tuple[bool, float, str, dict[str, Any]]] = {}

  def _eval_cached(c: dict[str, Any]) -> tuple[bool, float, str]:
    key = json.dumps(c, sort_keys=True)
    if key not in seen:
      ok, obj, note = eval_fn(c)
      seen[key] = (ok, float(obj), note, dict(c))
    ok, obj, note, _ = seen[key]
    return ok, obj, note

  pop = [dict(c) for c in init_candidates]
  while len(pop) < pop_size:
    pop.append({k: rng.choice(space[k]) for k in keys})

  best_feasible: dict[str, Any] | None = None
  best_obj: float | None = None

  for gen in range(generations):
    scored: list[tuple[bool, float, dict[str, Any], str]] = []
    for c in pop:
      ok, obj, note = _eval_cached(c)
      scored.append((ok, obj, c, note))
      if ok:
        better = best_obj is None or (obj < best_obj if minimize else obj > best_obj)
        if better:
          best_obj = obj
          best_feasible = {"params": dict(c), "obj": obj, "note": note, "gen": gen}
          _append_log(lp, f"- [EVOLVE gen={gen} G=1] obj={obj:.6g} params={json.dumps(c)} | {note}")

    scored.sort(key=lambda x: (0 if x[0] else 1, x[1] if minimize else -x[1]))
    elites = [s[2] for s in scored[: max(2, pop_size // 4)]]
    next_pop = [dict(e) for e in elites]
    while len(next_pop) < pop_size:
      parent = dict(rng.choice(elites))
      n_mut = rng.randint(1, max(1, len(keys) // 2))
      for k in rng.sample(keys, n_mut):
        parent[k] = rng.choice(space[k])
      next_pop.append(parent)
    pop = next_pop

  _append_log(lp, f"- [EVOLVE SUMMARY] unique_evals={len(seen)} best={best_feasible}")
  return {
      "unique_evals": len(seen),
      "best": best_feasible,
  }
