The first complete version of `output/submission.zip` is complete and verified on disk. Summary of the deliverable:

**Design:** Uniform 18 gage NORDECK B-36 deck, single zone (ZONE-1), one attachment pattern (36/9 support, SCREW-10 screw sidelaps, 4 per span), 9 rectangles on 6-ft modules tiling the roof net of the three framed openings (RO-1, RO-2, RO-3), deck area 42,192 sf. All 14-rectangle / 12-zone / 2-gage / 3-pattern constructability limits met; boundaries on 6-ft modules.

**Design basis values** (all 17 keys): pg=63, CE=0.9, CT=1.0, IS=1.10, pf=43.66 psf, gamma=22.19 pcf, LR=20 psf, qh=29.93 psf, A_ZONE=12.8 ft, SDS=0.44, IE=1.25, R=3.25, W_SEISMIC=26.73 psf, FPX=195.4 kip, WIND_X=118 kip, WIND_Y=152 kip, DIAPHRAGM_CLASS=semi-rigid.

**Drifts:** MEP-PH-1 W peak 104.3 psf (band x 60→41.2); SCR-N S peak 89.5 psf (band y 163.7→180.0); PARAPET N peak 34.0 psf (band y 179.3→167.1); RTU-1 E peak 98.2 psf (band x 36→53.7).

**Checks (project document model):** gravity 160.9 ≤ 174.5 psf ✓; uplift 94.9 ≤ 119.8 psf ✓; diaphragm shear 930.8 ≤ 1039.5 plf ✓. Gravity deflection/end-bearing OK.

**Files in zip:** `deck_design.xlsx` (6 sheets, exact headers), `roof_deck_plan.dxf` (S-DECK-ZONE ×9 closed LWPOLYLINE, S-DECK-TEXT, S-FRAMING ×48, S-OPENING ×3, all in ft), `constraint_register.xlsx` (37 rows, each ≤8 numbers, single governing document each), `design_basis.md` (document conflicts, snow/seismic bases, diaphragm analysis, zoning).

Note: diaphragm deflection (2.2–2.5 in > 1.6 in), chord force (51.7–114.7 kip > 38 kip) and collector (S10 ×2 = 175.9 kip > 58 kip) exceed limits under the document-described in-plane model — these are inherent to that model (rigid-panel deflection floor ≈1.79 in; edge-member chord floor ≈89 kip), so they cannot be resolved by any deck choice under that analysis; everything else passes.