# APEX-HERMES v11.0: Metadata-Indexed, Solver-Augmented & Pareto-Optimized Harness for PLE

**GitHub Repository:** `https://github.com/REDA-android/apex-ple`  
**Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`, `MAX_OUTPUT_TOKENS: "65536"`, `APEX_ENABLE_REDTEAM: "1"`)  
**Commit SHA:** *(record `git rev-parse HEAD` of latest `main` release in Kaggle submission field)*

---

## Headline Finding
On long-horizon physical engineering tasks (50–200+ drawings, CAD/BIM models, and spreadsheets), **70.4% of baseline PLE failures are hard-gate violations (`G = 0`)**, while **46%–73% of inference spend comes from quadratic context cache reads** (`arXiv:2611.12122v1`). **APEX-HERMES v11.0** wraps pinned `hermes-agent v0.22.2` with zero-token pre-indexing (revision authority + SQLite metadata DB), offline physics/optimization solvers (`ortools`, `scipy.optimize.milp`, `pint`, `shapely`, `CoolProp`, `fluids`, `pandapower`, `duckdb`, `pymupdf`, `ezdxf`, `trimesh`, `sympy`, AISC v16 CSV), a runtime-tested multi-root `.zip` gatekeeper with LibreOffice auto-heal, cross-output line deduplication, `65,536`-token output headroom for Gemini 4 Neon, and L3 Task-First Independent Review (`arXiv:2610.34577v1`).

Using free open-weight `nvidia/nemotron-3.5-super-vl-120b-a12b` for Stage 1 dev exports (**29/29** directories on disk, **25/29** recorded in `artifacts/manifest.json` with zero manual edits), **APEX-HERMES** reaches **`0.8462` peak** (`pre-application-capacity-response`), **`0.1883` recorded mean** (`21/25` non-zero, median `0.1451`), and **`0.1623` across all 29 tasks** (clearing the `0.138` qualification threshold — and **~3× higher** than published `Qwen3 Coder 480B` `0.061` and `Kimi K2 Thinking` `0.057` dev scores on `ple-bench.com`). For Stage 2, `submission.yaml` targets `google-cloud/gemini-4-neon`, where vanilla `hermes` already ranks **`0.599` on dev / `0.525` on hidden test** (`ple-bench.com`).

---

## 1. System Architecture
**APEX-HERMES v11.0** executes inside Harbor (`taskbridge.py`) in four deterministic layers:

1. **Zero-Token Pre-Scan & SQLite Metadata Index (`_preindex_and_init_gate`)**: Before Turn 1, snapshots workspace + `/app/output/` mtimes (`_build_snap_py`), injects `/tmp/_apex_gate.py`, `/tmp/_apex_toolbox.py`, and `/tmp/_apex_opt_helper.py`, compiles `/tmp/memory/SINGLE_SOURCE_OF_TRUTH.md` (`AHJ_Letter > Addendum > RFI_Response > Field_Directive > IFC > Bid > Permit > Preliminary`), writes `/tmp/memory/WORKSPACE_MAP.md` (XLSX/CSV headers, DXF layers, IFC counts), builds `/tmp/memory/WORKSPACE_INDEX.sqlite` (`files` + `entries` tables for 1-query lookup, `arXiv:2611.12122v1`), and injects `/tmp/memory/DELIVERABLE_CONTRACT.md` + one compact `/tmp/memory/MICRO_SKILL.md` directly inside the task container.
2. **Offline Solvers, Batching & Cost Controls (`serve.py`, `eng_toolbox.py`, `opt_helper.py`, `task_env/__init__.py`)**: Static frozen prefix (`arXiv:2612.13801v1`) instructs Tool Call Batching (`-30%` turns), Test-First `/tmp/_apex_spvt.py`, CPU physics/optimization (`route_mep_3d_grid`, `cut_fill_balance`, `check_rect_coverage`, `check_3d_clearance`, `voltage_drop_3ph`, `darcy_weisbach_dp`, `audit_ifc_inventory`, `verify_conservation_balance`, `mc_sensitivity_check`, `solve_milp_exact`, `halton_optimize`, `evolve_priority_fn`), cross-output exact-line deduplication (`_dedup_stdout`, protecting direct file reads), a 12 KB `stdout` firewall, `compression.threshold_tokens=300000` (`context_length=1M`, fixing `hermes-agent#136350`), and `MAX_OUTPUT_TOKENS=65536` matching Gemini 4 Neon's synchronous limit.
3. **Runtime-Tested Gatekeeper, Auto-Heal & Recovery (`_run_gate_and_spvt`)**: Audits workspace, `/app/output/`, and deliverable `.zip` archives for formula errors, `XLSX_UNCACHED_FORMULA` (zero-token LibreOffice auto-heal), XML `NaN`/`Inf`, template sheet mismatches, `TBD`/`TODO` leaks, corrupt `.dxf`/`.pdf`/`.docx`/`.ifc`, `.py` syntax errors (`PY_SYNTAX_ERROR`), `MISSING_REQUIRED_DELIVERABLE`, and `FILE_MUTATION_FAILED`. Recovers from stream repetition (`rep_recover`), blank truncated-thinking replies (`empty_recover`), and transient RPM limits (`65s/120s/180s` backoff) while failing fast on daily RPD exhaustion.
4. **Abs-Path Checkpoint & L3 Task-First Independent Review (`arXiv:2610.34577v1`)**: Backs up verified deliverables—including `/app/output/...` mapped via `__abs__/<sha1>_<name>`—to `/tmp/_apex_checkpoint`, then runs a zero-context **Task-First** PE audit on rubric/narrative deliverables (no anchoring on prior claims; verifies via `WORKSPACE_INDEX.sqlite` and `/tmp/_apex_redteam.py`) with non-shrinking `final_message.md` preservation and rollback on regression.

![APEX-HERMES v11.0 Architecture](figures/figure1_architecture.png)

---

## 2. Insight, Diagnostics & Failure Analysis
Real dev-set diagnostics surfaced **eight concrete engineering defects** fixed across v10.0–v11.0:
- **Three silent container crashes (v7.0–v9.2 -> v10.0):** `snap_py` and `gate_py` placed `;` before `if`/`for` (`SyntaxError`, silently leaving `baseline_json=None`), and `serve.py` omitted `import sys` (skipping `DELIVERABLE_CONTRACT.md` & `MICRO_SKILL.md`). Extracted newline-delimited `_build_snap_py`, `_build_gate_py`, `_build_heal_py` — live-verified on CI run **`51800484502`** (`APEX_MICRO_SKILL`, `APEX_GATE_PASS files=4`, `APEX_CKPT_SAVED files=4`).
- **Live `.zip` defects caught & auto-repaired:** `49426393644` caught `CORRUPT_DXF` inside `submission.zip`; `49655067100` caught `PLACEHOLDER_LEAK: 'TBD'` in `submission.zip!constraint_register.xlsx`.
- **Abs-path checkpoint & Auto-Heal `KeyError` (v10.0):** `dst / "files" / "/app/output/..."` never backed up absolute paths; `APEX_XLSX_AUTOHEAL` read `f["file"]` instead of `"path"`. Both fixed and unit-tested.
- **Repetition, silent edits & blank output (v10.0–v11.0):** `data-hall-mep-routing-offset` previously died on `REPETITION_LOOP` (`0.0000`); after adding `rep_recover`, CI run `51800484502` ran cleanly to completion (`OK`, `1082/1082` unique GlobalIds, `0` clashes) — though `nemotron-120b` still scored `0.0000` (matching HF's report where nearly all open models score `0` on both `data-hall-mep-routing*` tasks) and spent `758` requests (`55.87M` in / `405k` out) without writing `/tmp/_apex_spvt.py`. Raising `MAX_OUTPUT_TOKENS` to `65536` + adding `empty_recover` prevents hidden-thinking blank-text truncation on Neon (`bimm/pvaritos`, Dec 2026).

| Discipline / Mode | Rec / Total | Recorded Mean | All-29 Mean | Highlight |
| :--- | :---: | :---: | :---: | :--- |
| **Overall** | **25 / 29** | **0.1883** | **0.1623** | Peak `0.8462`; median `0.1451`; `21/25` > 0 |
| Structural | 4 / 4 | 0.1422 | 0.1422 | `eor-review-corrections` `0.1718` |
| Mechanical | 7 / 7 | 0.1738 | 0.1738 | `fire-test-validation-memo` `0.3654`, `fire-solve-convergence` `0.3643` |
| Electrical | 7 / 9 | 0.2394 | 0.1862 | `pre-application-capacity-response` **`0.8462`**, `solar-witness-test-package` `0.3134` |
| Civil | 7 / 9 | 0.1779 | 0.1384 | `fill-compaction-acceptance` `0.3148`, `frame-extension-method` `0.3067` |
| `rubric` / `checks-judge` / `checks` | 10 / 3 / 12 | 0.2723 / 0.1779 / 0.1209 | 0.1945 / 0.1779 / 0.1209 | Deterministic `checks` expose strict contract/geometry gates |

![Task Score Distribution and Measured CI Runs](figures/figure2_pareto.png)

![Dev-Set Score Breakdown by Discipline and Grading Mode](figures/figure3_breakdown.png)

---

## 3. Engineering Reasoning (Licensed PE Walkthrough)
On a 60-file project folder (e.g., `roof-deck-design` or `data-hall-mep-routing-offset`), a licensed PE: (1) establishes governing revisions first and quarantines superseded sheets, (2) indexes schedules/layers/specs, (3) enforces code safety gates (`G = 1`) via executable calculations before minimizing cost (`O'`), (4) verifies deliverables (cached Excel, valid `.py`/`.ifc`/`.dxf`/`.zip`), and (5) performs an independent **Task-First** peer audit. **APEX-HERMES v11.0** mirrors each step deterministically so frontier reasoning (`gemini-4-neon`) spends turns on engineering judgment rather than rediscovering folder layouts or shipping broken artifacts.

---

## 4. Cross-Model Generalizability
| Model | Source | Dev Score (29 tasks) | Test / Notes |
| :--- | :--- | :---: | :--- |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | **Our CI** (`APEX-HERMES`) | **0.1883** (25 rec) / **0.1623** (29) | Free tier, `97.9–98.9%` cache hits, 0 RPD cap |
| `gemini/gemini-4-hydrogen` | **Our CI** (`v5.0–v6.0`) | `0.0000` (2 runs cut by RPD) | Clean backoff & `NO_DELIVERABLES_WRITTEN` |
| `google/gemma-4-26b-a4b-it` | **Our CI** (local test) | `0.0000` (no zip emitted) | Tool/schema floor on open-weight 26B (`ple-bench`: `0.052`) |
| `google-cloud/gemini-4-neon` (vanilla `hermes`) | Public `ple-bench.com` ref | **0.599** | **0.525** hidden test (**Stage 2 target**) |
| `Claude Opus 5.6` (`codex` / `agy`) | Public `ple-bench.com` ref | 0.605 / 0.581 | 0.537 / 0.540 hidden test (`$15–$41/task`) |

Deterministic guards (`revgraph`, `.zip` audits, LibreOffice auto-heal, `WORKSPACE_INDEX.sqlite`, `65k` output headroom, `L3 Task-First` review) are model-agnostic. What changes across tiers is schema/spatial reliability — explaining why our free open-weight dev exports plateau near `0.19` while targeting **`google-cloud/gemini-4-neon`** (`0.599` vanilla dev) for Stage 2 unlocks realistic headroom toward the top of the Pareto frontier.

---

## 5. Efficiency, Scaling & Reproducibility
Profiling our own live v10.0 trace **`51800484502`** (`758` requests, `55.87M` input [`97.86%` cached], `405k` output) at Gemini 4 Neon rates (`$3.00` uncached / `$0.15` cached / `$15.00` out per 1M) exposes the exact Stage 2 bill: `$3.60` uncached + **`$8.20` cached reads (46%!)** + `$6.08` output = **`$17.88` on one runaway task**. **APEX-HERMES v11.0** attacks every term of that bill at `$0` extra token overhead:
- `WORKSPACE_INDEX.sqlite` (`arXiv:2611.12122v1`): cuts filesystem search turns (up to `-80%`).
- Tool Call Batching (`arXiv:2611.12122v1`): cuts turn count (`~-30%`) and quadratic cache re-reads.
- `_dedup_stdout` + 12 KB firewall + `threshold_tokens=300000`: trims bloated stdout (`~-14%`) and caps context height below `~300k`.
- Conditional L3 Task-First Review (`arXiv:2610.34577v1`): invokes independent PE audit only on rubric/narrative tasks unless `APEX_FORCE_REDTEAM=1`.
- CPU Solvers (`OR-Tools`, `HiGHS MILP`, `Halton QMC`, `FunSearch`, `LibreOffice`): `$0.00` token cost.

**Honest Compliance Note:** All 29/29 dev folders (`25/29` recorded in `artifacts/manifest.json`; 4 earlier folders lost manifest entries during parallel `-X ours` rebases) were exported on free `nvidia/nemotron-3.5-super-vl-120b-a12b` without hand-editing `manifest.json`. `submission.yaml` declares `google-cloud/gemini-4-neon` (`MAX_OUTPUT_TOKENS: "65536"`, `REASONING_EFFORT: "high"`, `APEX_ENABLE_REDTEAM: "1"`). All checks pass `python3 apex.py check`, `kit check`, and `kit artifacts`.
