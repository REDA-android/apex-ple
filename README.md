# APEX-HERMES v10.0 — Deterministic Engineering Agent Harness for PLE

**APEX-HERMES v10.0** is an autonomous engineering agent harness built on [`hermes-agent v0.22.2`](https://github.com/NousResearch/hermes-agent) and Harbor (`taskbridge.py`) for **Google — Agent Harness on Physical-Engineering's Last Exam (PLE)**.

- **Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`, `APEX_ENABLE_REDTEAM: "1"`)
- **Stage 1 Technical Report:** [`WRITEUP.md`](WRITEUP.md)

---

## Why APEX-HERMES v10.0

Across PLE's 85 real-world structural, mechanical, electrical, and civil engineering tasks, scoring follows `s = 0.4 * p + 0.6 * G * O'`, and **70.4% of baseline failures are hard-gate violations (`G = 0`)**. **APEX-HERMES v10.0** combines deterministic zero-token guardrails, offline physics/optimization solvers, and Pareto cost controls around `hermes-agent`:

1. **Zero-Token Pre-Indexing (`gate_verifier.py`)**: Before Turn 1, compiles `/tmp/memory/SINGLE_SOURCE_OF_TRUTH.md` (`AHJ_Letter > Addendum > RFI_Response > Field_Directive > IFC > Bid > Permit > Preliminary`), `/tmp/memory/WORKSPACE_MAP.md` (`.xlsx` sheet names & row-1 headers, `.csv` headers, `.dxf` layers, `.ifc` entity counts), `/tmp/memory/DELIVERABLE_CONTRACT.md` (enforced required outputs), and one compact discipline checklist (`/tmp/memory/MICRO_SKILL.md`).
2. **Offline Physics, Geometry & Solver Toolbox (`eng_toolbox.py` + `opt_helper.py`)**: Ships stdlib + scientific packages (`ortools`, `pint`, `shapely`, `duckdb`, `pymupdf`, `CoolProp`, `fluids`, `pandapower`, `ezdxf`, `trimesh`, `sympy`, AISC shapes CSV) plus `route_mep_3d_grid`, `cut_fill_balance`, `check_rect_coverage`, `check_3d_clearance`, `voltage_drop_3ph`, `darcy_weisbach_dp`, `audit_ifc_inventory`, `verify_conservation_balance`, `mc_sensitivity_check`, `solve_milp_exact`, `halton_optimize`, `evolve_priority_fn`, `grid_search`, and `evolve_discrete`.
3. **Container-Verified Multi-Root Zero-Token Gatekeeper (`serve.py`, `gate_verifier.py`)**: Audits workspace, `/app/output/`, and deliverable `.zip` archives for `#REF!`/`#DIV/0!`/`#VALUE!`/`#N/A`, `XLSX_UNCACHED_FORMULA` (zero-token LibreOffice auto-heal), `XLSX_NAN_INF`, `XLSX_TEMPLATE_SHEET_MISMATCH`, `PLACEHOLDER_LEAK`, `DUP_IFC_GUID`, `CORRUPT_DXF`, `MISSING_REQUIRED_DELIVERABLE`, and `FILE_MUTATION_FAILED`. Includes stream-repetition recovery (`APEX_REPETITION_RECOVER`), RPD-vs-RPM rate-limit handling, and end-to-end tested container script builders (`_build_snap_py`, `_build_gate_py`, `_build_heal_py`).
4. **Pareto Cost Controls & Gate-Triggered Amnesic Red-Team**: Lowers compaction threshold to `0.50`, caps oversized bash dumps with a 12 KB `stdout` firewall (`task_env/__init__.py`), saves transactional checkpoints supporting absolute `/app/output/` paths, and runs a fresh zero-history PE Red-Team pass on rubric/narrative deliverables with non-shrinking `final_message.md` preservation and rollback on regression.

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `submission.yaml` | Harbor manifest installing pinned `hermes-agent v0.22.2`, scientific Python solvers, AISC CSV, `thinking_patch.py`, and targeting `google-cloud/gemini-4-neon` |
| `serve.py` | WebSocket harness entrypoint (`APEX-HERMES v10.0` protocol, `_build_snap_py`/`_build_gate_py`/`_build_heal_py`, `rep_recover`, `APEX_XLSX_AUTOHEAL`, RPD/RPM backoff, Gate-Triggered Red-Team, abs-path checkpoints) |
| `gate_verifier.py` | Stdlib-only deterministic verifier (`revgraph`, `deep_scan`, `extract_deliverable_contract`, `extract_required_outputs`, `check_contract_deliverables`, `detect_discipline_skill`, recursive `.zip` audits, abs-path checkpoint save/restore) |
| `eng_toolbox.py` | Offline engineering toolbox (`route_mep_3d_grid`, `cut_fill_balance`, `check_rect_coverage`, `check_3d_clearance`, `voltage_drop_3ph`, `darcy_weisbach_dp`, `audit_ifc_inventory`, `verify_conservation_balance`, `mc_sensitivity_check`, `solve_milp_exact`) |
| `opt_helper.py` | Stdlib-only `grid_search`, `evolve_discrete`, `halton_optimize`, and FunSearch-style `evolve_priority_fn` logged to `/tmp/memory/EXP_LOG.md` |
| `task_env/__init__.py` | Harbor terminal plugin with 12 KB `stdout` firewall preserving normal script reads |
| `thinking_patch.py` | Install-time patch preserving signed thinking blocks across custom endpoints |
| `apex.py` | Unified CLI (`status`, `diag`, `check`, `doctor`, `audit`, `agent`, `run`, `submit`) |
| `.github/workflows/run_ple.yml` & `run_ple_parallel.yml` | Manual `workflow_dispatch` dev runners with HTTP 429 poison guard and automatic `google-cloud/gemini-4-neon` restoration |
| `WRITEUP.md` & `figures/` | Stage 1 Kaggle report (<2,000 words) and 3 generated diagnostic figures |

---

## Quickstart

```bash
# 1. Compile all modules, run full v10.0 self-tests (incl. snap_py/gate_py runtime), check secrets
python3 apex.py check

# 2. Print the 29-task diagnostic table (scores + failure flags)
python3 apex.py diag

# 3. Inspect installed CLIs and provider keys
python3 apex.py doctor

# 4. Audit any local deliverable folder
python3 apex.py audit /path/to/workspace

# 5. Run a manual CI validation job
gh workflow run run_ple_parallel.yml -f provider_mode=nvidia_test -f shard_name=check-v10 -f tasks=data-hall-mep-routing-offset
```

---

## Compliance & Dev Export Transparency

- Zero API keys/tokens committed (CI uses GitHub Repository Secrets).
- Zero access to hidden/private dev or test graders or reference solutions.
- `artifacts/` contains **29/29** task directories (**25/29** recorded in `artifacts/manifest.json`, recorded mean **`0.1883`**, peak **`0.8462`**, 29-task mean **`0.1623`** > `0.138` threshold), generated using free `nvidia/nemotron-3.5-super-vl-120b-a12b` for Stage 1 dev verification. `submission.yaml` targets `google-cloud/gemini-4-neon` with `APEX_ENABLE_REDTEAM: "1"` for Stage 2.
