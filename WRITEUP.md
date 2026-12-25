# APEX-HERMES v10.0: Deterministic Verification, Offline Physics Solvers & Pareto Controls on PLE

**GitHub Repository:** `https://github.com/REDA-android/apex-ple`  
**Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`, `APEX_ENABLE_REDTEAM: "1"`)  
**Commit SHA:** *(paste `git rev-parse HEAD` of latest `main` release into Kaggle submission field)*

---

## Headline Finding
In long-horizon physical engineering tasks (50–200+ drawings, CAD/BIM models, and spreadsheets), **LLM agents fail primarily on hard gates (`G = 0`, 70.4% of baseline PLE failures)** due to superseded drawing revisions, missing or uncached deliverables, broken edits, context bloat, and unoptimized first-pass designs (`O' ≈ 0`). **APEX-HERMES v10.0** wraps pinned `hermes-agent v0.22.2` with zero-token pre-indexing (`revgraph`, `deep_scan`, `DELIVERABLE_CONTRACT`, `MICRO_SKILL`), an offline physics and optimization suite (`eng_toolbox.py`, `opt_helper.py`, `ortools`/`pint`/`shapely`/`CoolProp`/`fluids`/`pandapower`/`duckdb`/`pymupdf`/`ezdxf`/`trimesh`/`sympy`/AISC CSV), a multi-root `.zip`-aware gatekeeper with LibreOffice Excel auto-heal, stream-repetition recovery, Pareto compaction controls, and a Gate-Triggered Amnesic Red-Team verifier with transactional rollback.

On the **29 public dev tasks** (all **29/29** directories exported on disk using free `nvidia/nemotron-3.5-super-vl-120b-a12b` for Stage 1 verification, with zero hand-edits to `artifacts/manifest.json`), **APEX-HERMES** achieves **`0.8462` peak** (`pre-application-capacity-response`), **`0.1883` mean across the 25 manifest-recorded tasks** (`21/25` non-zero, median `0.1451`), and **`0.1623` across all 29 tasks** (counting the 4 disk-only tasks missing from `manifest.json` as `0`) — clearing the `0.138` Stage 1 threshold even before moving from open-weight 120B dev runs to `google-cloud/gemini-4-neon` in Stage 2.

---

## 1. System Architecture
**APEX-HERMES v10.0** (`serve.py`, `gate_verifier.py`, `eng_toolbox.py`, `opt_helper.py`, `task_env/__init__.py`) executes inside Harbor (`taskbridge.py`) in four deterministic stages:

1. **Zero-Token Pre-Indexing & Contract Injection (`_preindex_and_init_gate`)**: Before Turn 1, snapshots workspace and `/app/output/` mtimes (`_build_snap_py`), injects `/tmp/_apex_gate.py`, `/tmp/_apex_toolbox.py`, and `/tmp/_apex_opt_helper.py`, compiles `/tmp/memory/SINGLE_SOURCE_OF_TRUTH.md` (`AHJ_Letter > Addendum > RFI_Response > Field_Directive > IFC > Bid > Permit > Preliminary`), indexes `.xlsx` sheets & row-1 headers, `.csv` headers, `.dxf` layers, and `.ifc` entities into `/tmp/memory/WORKSPACE_MAP.md`, and writes `/tmp/memory/DELIVERABLE_CONTRACT.md` plus one compact discipline checklist (`/tmp/memory/MICRO_SKILL.md`: `MEP_ROUTING`, `STRUCTURAL`, `ELECTRICAL`, `CIVIL_SITE`, or `GENERAL`) directly **inside the task container**.
2. **Test-First Execution & Offline Solvers (`serve.py`, `eng_toolbox.py`, `opt_helper.py`)**: Enforces a Test-First `/tmp/shadow_grader.py` check, delegates numerical physics/geometry to CPU tools (`route_mep_3d_grid`, `cut_fill_balance`, `check_rect_coverage`, `check_3d_clearance`, `voltage_drop_3ph`, `darcy_weisbach_dp`, `audit_ifc_inventory`, `verify_conservation_balance`, `mc_sensitivity_check`, `solve_milp_exact`), and runs `halton_optimize` (van der Corput QMC with `margin >= 0.005`), FunSearch-style `evolve_priority_fn`, `grid_search`, and `evolve_discrete` logged to `/tmp/memory/EXP_LOG.md`.
3. **Multi-Root Recursive Gatekeeper, Auto-Heal & Recovery (`_run_gate_and_spvt`)**: Audits workspace, `/app/output/`, and deliverable `.zip` members for formula errors (`#REF!`/`#DIV/0!`/`#VALUE!`/`#N/A`), uncached `.xlsx` formulas (`XLSX_UNCACHED_FORMULA`, auto-healed via headless LibreOffice at 0 LLM tokens), XML `NaN`/`Inf`, template sheet mismatches, `TBD`/`TODO` leaks, corrupt `.dxf`/`.pdf`/`.docx`, duplicate IFC4 `GlobalId`s, `MISSING_REQUIRED_DELIVERABLE`, and `FILE_MUTATION_FAILED`. Catches stream aborts (`"repetition detected"` / `"partial response was discarded"`) via a dedicated `rep_recover` pass and splits hard daily quota (`RPD`) from transient `RPM` rate limits (`65s/120s/180s` backoff).
4. **Transactional Abs-Path Checkpoint & Gate-Triggered Amnesic Red-Team**: Saves verified deliverables—including absolute `/app/output/...` paths hashed into `__abs__/<sha1>_<name>`—to `/tmp/_apex_checkpoint` before launching a zero-history PE Red-Team pass on rubric/narrative deliverables (`memo`, `reply`, `review`, `specification`, `.docx`, `.md`), preserving non-shrinking `final_message.md` detail and rolling back on any gate regression.

![APEX-HERMES v10.0 Architecture](figures/figure1_architecture.png)

---

## 2. Dev-Set Results & Forensic Bug Fixes

### Verified `artifacts/manifest.json` Results (`nvidia/nemotron-3.5-super-vl-120b-a12b` dev export)
| Slice | Recorded / Total | Recorded Mean | All-Task Mean | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| **Overall** | **25 / 29** | **0.1883** | **0.1623** | Peak `0.8462`; median `0.1451`; `21/25` non-zero (4 disk-only missing from manifest) |
| Structural | 4 / 4 | 0.1422 | 0.1422 | `eor-review-corrections` `0.1718`; `seismic` `0.1597`; `wind` `0.1444`; `roof-deck` `0.0929` |
| Mechanical | 7 / 7 | 0.1738 | 0.1738 | `fire-test-validation-memo` `0.3654`; `fire-solve-convergence` `0.3643`; 2 MEP zeros |
| Electrical | 7 / 9 | 0.2394 | 0.1862 | `pre-application-capacity-response` **`0.8462`**; `solar-witness-test-package` `0.3134` |
| Civil | 7 / 9 | 0.1779 | 0.1384 | `fill-compaction-acceptance` `0.3148`; `frame-extension-method` `0.3067`; `foundation-strategy` `0.2938` |
| `rubric` / `checks-judge` / `checks` | 10 / 3 / 12 | 0.2723 / 0.1779 / 0.1209 | 0.1945 / 0.1779 / 0.1209 | Rubric tasks lead; deterministic `checks` tasks expose contract & geometry gaps |

### Six Real Production Bugs Caught & Fixed in v10.0
1. **Inline Container Script `SyntaxError`s (`serve.py`, v7.0–v9.2)**: `snap_py` and `gate_py` placed `;` immediately before `if`/`for` statements, silently returning `baseline_json = None` and disabling the gatekeeper, checkpoints, and Red-Team inside containers. Fixed via newline-delimited `_build_snap_py`, `_build_gate_py`, and `_build_heal_py` now **compile- and runtime-tested** in `python3 apex.py check`.
2. **Missing `import sys` (`serve.py`, v9.0–v9.2)**: `_preindex_and_init_gate` hit `NameError: name 'sys' is not defined` before writing `DELIVERABLE_CONTRACT.md` and `MICRO_SKILL.md` into the task container. Fixed and verified.
3. **Absolute-Path Checkpoint Bug (`gate_verifier.py`)**: `dst / "files" / "/app/output/..."` resolved to the source path itself, never backing up `/app/output/` deliverables. Fixed with `__abs__/<sha1_12>_<name>` slot mapping in `manifest.json`.
4. **Auto-Heal `KeyError: 'file'` (`serve.py`)**: `APEX_XLSX_AUTOHEAL` read `f["file"]` instead of `f.get("path", f.get("file", ""))`. Standardized finding keys on `"path"` and resolved relative paths against `session.workdir`.
5. **Stream-Repetition & Silent-Mutation Failures (Real Dev Zeros)**: `data-hall-mep-routing-offset` (`0.0000`) hit `"Response Stopped — Repetition Detected"`, now recovered by `_is_repetition_abort` + `rep_recover`; `data-hall-mep-routing` (`0.0000`) hit `"File-mutation verifier: 1 file edit(s) FAILED"`, now caught by `FILE_MUTATION_FAILED` plus widening the `stdout` firewall from 4 KB to 12 KB so normal Python scripts aren't truncated mid-file.
6. **Stale Cross-Pass `final_message` Leak (`serve.py`)**: Earlier pass error text could bleed into a later pass emitting empty text; `_run_hermes_pass` now snapshots `prev_final` per pass, and Red-Team ignores repetition-aborted outputs.

Earlier CI telemetry also validated the gatekeeper on live runs: `49426393644` caught `CORRUPT_DXF` inside `submission.zip`, `49655067100` caught `PLACEHOLDER_LEAK: 'TBD'` inside `submission.zip!constraint_register.xlsx`, and `49388819547` achieved `98.9%` input cache hits (`42.3M / 42.8M`).

![Task Score Distribution and Measured CI Runs](figures/figure2_pareto.png)

![Dev-Set Score Breakdown by Discipline and Grading Mode](figures/figure3_breakdown.png)

---

## 3. Engineering Reasoning: Mirroring a Licensed PE Workflow
A licensed engineer working through a 60-file package: (1) establishes the governing revision first and quarantines superseded drawings, (2) builds a design-basis and deliverable checklist, (3) satisfies code safety gates (`G = 1`) via validated solvers before optimizing cost (`O'`), (4) verifies Excel/CAD/IFC outputs and conservation balances, and (5) runs an independent peer check before stamping. **APEX-HERMES v10.0** enforces this exact workflow programmatically so stronger Stage 2 reasoning (`gemini-4-neon`) compounds with zero-token verification instead of wasting turns on preventable formatting or revision mistakes.

---

## 4. Pareto Efficiency, Scaling & Reproducibility
- **Context Compaction & Firewall**: Lowering `compression.threshold` from `0.85` to `0.50` caps quadratic history growth on 200–500 turn runs while preserving `94.3%–98.9%` implicit prefix caching. The 12 KB `stdout` firewall (`task_env/__init__.py`) blocks raw CSV/IFC/DXF dumps while keeping typical 100–200 line scripts readable intact.
- **Conditional Amnesic Red-Team**: Skipping redundant Red-Team passes on clean pure-calculation deliverables cuts Stage 2 inference cost while keeping adversarial PE review active on rubric/narrative tasks (`memo`, `review`, `specification`, `.docx`, `.md`) or when forced via `APEX_FORCE_REDTEAM=1`.
- **Zero-Token CPU Solvers**: `ortools`, `scipy.optimize.milp`, `halton_optimize`, `evolve_priority_fn`, `route_mep_3d_grid`, `cut_fill_balance`, and LibreOffice recalculation execute locally on container CPU at `$0.00` token cost.
- **Transparent Compliance**: Stage 1 `artifacts/` (**29/29** directories; **25/29** recorded in `manifest.json`) were exported on free-tier `nvidia/nemotron-3.5-super-vl-120b-a12b` without modifying `manifest.json` (4 earlier disk-only folders lost their manifest entries during parallel `-X ours` rebases). `submission.yaml` targets `google-cloud/gemini-4-neon` (`APEX_ENABLE_REDTEAM: "1"`) for Stage 2. All modules, container script builders, and secret scans pass `python3 apex.py check`.
