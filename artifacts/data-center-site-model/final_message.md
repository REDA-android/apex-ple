The deliverable is complete and verified. Here's a summary of the finished work.

## Deliverable
`submission/model.ifc` — an IFC4 STEP text model (123 entities) of the p6_002 campus.

## Design (validated feasible by a pure-Python constraint evaluator, since no oracle/packages are available)

**Placement (meters, parcel 320×280):**
- DH_P1: 75×60 (4500 m²), 2 storeys, height 9 m, at [227–302 × 170–230] — Phase 1
- DH_P2: 75×60 (4500 m²), 2 storeys, height 9 m, at [37–112 × 202–262] — Phase 2 (north)
- SUB: 40×25 at [242–282 × 232–257] — Phase 1
- GEN: 25×20 at [174–199 × 190–210] — Phase 1
- CTP: 40×20 at [200–240 × 240–260] — Phase 1
- BRM (berm): [80–218 × 188–198], height 6 m — Phase 1
- RET (retention, extruded below grade z∈[-0.3,0]): [18–68 × 20–60] — Phase 1

**Networks:** one continuous road from a single south-frontage entrance (180,0), plus MV from the east entry (320,195) through SUB to both data halls, all tagged by phase and encoded as typed graph edges.

## Compliance highlights
- Setbacks (18 m), wetland 8 m buffers (roads/structures), road never crosses wetlands
- GEN ≥ 28 m from all occupied structures; every occupied/hazardous structure within 18 m of road
- Footprint 11,300 m² ≤ 15.1 % of lot (13,529.6 m²); DH GFA = footprint×storeys = 9,000 ≥ 7,200 m²; floor-to-floor 4.5 m ∈ [3.2,5.5]; heights ≤ 13.8 m
- RET 2,000 m² ≥ 11.8 % of impervious (roofs + road)
- **Noise ≤ 42.35 dB at both receptors:** R1 = 39.45 dB, R2 = 38.68 dB (GEN/CTP shielded by the 6 m berm; crossings verified inside the berm footprint, barrier top well above the ~2 m LOS line)
- GEN is far enough north that, even with the −10 dB barrier, cumulative levels stay under the limit (distance alone could never satisfy GEN's 106 dB source on this parcel)

## Cost (objective = 1.0·MV + 0.3·road)
- Phase 1: MV 120.82 + 0.3×road 353 = **226.72** (cap 314) ✓ — phase 1 stands alone
- Total: MV 308.74 + 0.3×road 458 = **446.14** (cap 473) ✓

Feasibility takes priority over optimization; the design is feasible with margin on all 17 binding requirements, and the IFC passes the structural gates (single project/site, METRE units, IFC4 schema, one extruded solid per building, DCD_Layout + DCD_Networks psets, balanced STEP, no dangling references). No oracle feedback was available in this blind run, so the design was reasoned to correctness and verified with the local evaluator before submission.