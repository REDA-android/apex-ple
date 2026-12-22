All five deliverables are complete, verified, and packaged. Final report:

**`/filesystem/electrical__lv_cable_sizing__blind/output/submission.zip`** (38 KB, 5 files at top level) contains:
1. `wire_schedule.csv` — 32 rows, exact 27-column header
2. `E-621_wire_schedule.dxf` — title block (Project P-4210, Sheet E-621) + 32 schedule TEXT lines matching the CSV
3. `calc_book.xlsx` — front_sheet, duct_assignment, cost_ledger (Total row = $171,123.49 = front_sheet total_usd; every line: material + labor = amount)
4. `design_basis.md` — JSON block + full engineering narrative
5. `constraint_register.xlsx` — 48 single-requirement rows with exact header

**Key design results (all verified by a shadow grader I wrote and ran):**
- Environment: outdoor design dry-bulb 42°C, roof 46°C, earth 27.45°C, soil resistivity 0.60 K.m/W (thermal backfill per GEO-4210-T; native 0.95 rejected), from NOAA station USW00003145
- Voltage drop: start at T-1 secondary lugs (point of government ownership), no transformer reset; feeders ≤3%, branches ≤3%, cumulative ≤5% (worst case B-17 at 4.30%); fire pump F-03: 0.30% FL / 1.67% LR
- SE-1: EDS-26 Rev 4 2.2 sizes to the 2000A main bus, but DB-1 thermal capacity (Neher-McGrath with mutual heating, 25.82K rise) governs → 600 kcmil CU × 6 sets in ducts D1,D3,D4,D5,D8,D10 (299.7A/set ≥ 288.7A/set connected-load basis); VD 0.93% at 1600A service rating
- All 32 circuits satisfy ampacity (min margin 2.0%) and voltage-drop limits; exactly 5 distinct sizes > #1 AWG (600 kcmil, 500 kcmil, 350 kcmil, 4/0, 250 kcmil) per EDS-26 Rev 4 3.4.2
- Total installed cost $171,123.49 (material $122,434.55, labor $48,688.94) with the 6% Cascadia quantity break (38,744 ft ≥ 38,000 ft) applied as its own ledger line

The last shadow-grader run passed every check (files, headers, 32 rows, per-circuit ampacity/VD limits, ledger arithmetic, DXF text agreement with the CSV, register header/kind/applies_to values).