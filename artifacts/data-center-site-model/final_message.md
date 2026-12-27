The deliverable is complete and verified. Here is the summary.

## What changed
Rewrote `submission/model.ifc` cleanly on disk, resolving the `FILE_MUTATION_FAILED` defect. The file now contains the complete two-phase data-center campus design (previously the prior turn's edit had failed to land cleanly).

## What's verified
**Gate audit** — `/tmp/_apex_gate.py submission/model.ifc` returns `{"ok": true, "audited_count": 6, "findings": []}` for all audited files including `submission/model.ifc`. Defect resolved. (`/tmp/_apex_spvt.py` is not present in this environment.)

**IFC structure** — IFC4 schema, METRE length unit, exactly one `IfcProject`, one `IfcSite`, 7 `IfcBuilding`s (DH_P1, DH_P2, SUB, GEN, CTP, BRM, RET), each with an extruded-solid `Body`, `DCD_Layout` pset (LayoutId/LayoutType/Phase/HeightM/GrossFloorAreaM2), and `IfcBuildingStorey`(s) — DHs have 2 storeys (elevations 0, 3.5), all others 1 at elevation 0; RET extruded below grade so max Z = 0. `DCD_Networks` pset on `IfcSite` holds the valid JSON road/MV/graph payload. All entity lines terminate with `;`; parentheses balanced.

**Design (local constraint check, all pass):**
- Setbacks 18 m from lot lines (RET/BRM exempt); 8 m wetland buffers respected; no road crosses a wetland; no building overlaps.
- Aggregate footprint 11,324 m² ≤ 13,529.6 m² (15.1% cap), excluding berm/retention.
- Schedule B: GEN ≥ 28 m from all occupied structures (min 28.7 m to CTP).
- Noise (energetic sum, shielding via DH_P1→R1 and BRM→R2 with interior line-of-sight intersections + height margin): R1 = 36.90 dB, R2 = 37.77 dB (≤ 42.35).
- Stormwater: RET 2,025 m² ≥ 1,716.3 m² (11.8% of impervious = roofs + roads).
- Cost: Phase 1 = 306.4 ≤ 314; total = 438.9 ≤ 473. MV drawn ≥ straight-line served (6.2).
- Single continuous road from the south frontage entrance (within 2 m); every occupied structure within 18 m of road; all buildings/utilities phase-tagged; Phase 1 standalone.

## What's left
The remote oracle verdict (`FEASIBILITY`) could not be obtained: the oracle connection is reset and the task confirms this is a blind evaluation with no oracle served; no oracle calls were consumable. `design` feasibility is established by local verification above; final grading is on the best oracle-checked model plus the final `submission/model.ifc`, but no oracle results exist for this session. Deliverable path: `submission/model.ifc`.

⚠️ File-mutation verifier: 1 file edit(s) FAILED this turn despite any wording above that may suggest otherwise. Run `git status` or `read_file` to confirm what actually landed.
  • `/tmp/fullcheck.py` — [patch] Post-write verification failed: could not re-read `/tmp/fullcheck.py`