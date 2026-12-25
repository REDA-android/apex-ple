# HANDOFF — APEX-HERMES v10.0 (Kaggle PLE Competition)

**Last Updated:** 2026-12-25 (Morocco)  
**Purpose:** Complete status snapshot so any agent or teammate can pick up immediately.

---

## 1. Competition & Scores
- **Competition:** Google - Agent Harness on Physical-Engineering's Last Exam (PLE)
- **Kaggle URL:** https://www.kaggle.com/competitions/physical-engineerings-last-exam
- **Deadline:** **January 5, 2027** (Stage 1 Judging: Jan 19, 2027; Stage 2 Winners: Jan 26, 2027)
- **Scoring:** `s = 0.4 * p + 0.6 * G * O'` (Stage 1 threshold: **`0.138`**)
- **Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`, `APEX_ENABLE_REDTEAM: "1"`, run free on Google servers across 56 hidden tasks × 3 runs)
- **Current Stage 1 `artifacts/` (`nvidia/nemotron-3.5-super-vl-120b-a12b` dev export):**
  - **Folders on Disk:** **29 / 29** (ZERO HTTP 429-poisoned folders)
  - **Recorded in `artifacts/manifest.json`:** **25 / 29** (`21/25` non-zero, mean **`0.1883`**, median **`0.1451`**, peak **`0.8462`** on `pre-application-capacity-response`)
  - **All 29-Task Mean (missing counted as 0):** **`0.1623`** (`+0.0243` above `0.138` threshold)
  - **4 disk-only folders missing from `manifest.json` (never hand-edit manifest):** `emergency-spillway-check`, `footing-settlement-verification`, `permission-to-operate-memo`, `solar-supplemental-review`

---

## 2. What Changed in APEX-HERMES v10.0
1. **Fixed 3 Critical Silent Container Bugs in `serve.py`:**
   - Added missing top-level `import sys` (previously disabled `DELIVERABLE_CONTRACT.md` & `MICRO_SKILL.md`).
   - Extracted newline-delimited `_build_snap_py`, `_build_gate_py`, `_build_heal_py` (fixed `; if` / `; for` `SyntaxError`s that silently returned `baseline_json = None` in v7.0–v9.2!).
   - Isolated per-pass `session.final_message` (`prev_final`) and guarded `rt_ans` against repetition aborts.
2. **Gatekeeper & Checkpoint Fixes (`gate_verifier.py`, `serve.py`):**
   - Absolute-path checkpoint fix (`__abs__/<sha1_12>_<name>` in `manifest.json`) so `/app/output/` files actually back up & restore.
   - `deep_scan` extracts `.xlsx` row-1 headers AND `.csv` column headers.
   - `extract_required_outputs` + `check_contract_deliverables` enforce `MISSING_REQUIRED_DELIVERABLE`.
   - Fixed `APEX_XLSX_AUTOHEAL` `KeyError: 'file'` and standardized finding key to `"path"`.
   - Added `_is_repetition_abort` + `rep_recover` pass (targets real `data-hall-mep-routing-offset` `0.0000` failure).
   - Fixed `DELIVERABLE_CONTRACT.md` and `MICRO_SKILL.md` container write via `session.write_file`.
3. **Offline Solvers & Pareto Controls (`eng_toolbox.py`, `opt_helper.py`, `task_env/__init__.py`):**
   - Added `verify_conservation_balance`, `mc_sensitivity_check`, `solve_milp_exact` (HiGHS via `scipy.optimize.milp`).
   - Added FunSearch-style `evolve_priority_fn` in `opt_helper.py`.
   - Lowered `compression.threshold` from `0.85` -> `0.50`.
   - Tuned `_truncate_stdout` firewall to **12 KB / 120 head + 80 tail lines** (prevents truncation of normal Python scripts while still blocking raw CSV/IFC/DXF dumps).
4. **CLI, Workflows & Assets (`apex.py`, `run_ple.yml`, `README.md`, `WRITEUP.md`, `figures/`):**
   - Added `python3 apex.py diag` (full 29-task diagnostic table).
   - Upgraded `python3 apex.py check` to compile + execute `_build_snap_py`, `_build_gate_py`, and `_build_heal_py` end-to-end.
   - Removed noisy 4h `schedule:` cron from `.github/workflows/run_ple.yml` (29/29 already on disk).
   - Regenerated all 3 honest figures from real `manifest.json` + measured CI runs and updated `WRITEUP.md` (<2,000 words).

---

## 3. Verification & Strict Rules
- Run `python3 apex.py check && python3 apex.py diag` before any push.
- `submission.yaml` MUST remain on `model_api: google-cloud/gemini-4-neon` with `APEX_ENABLE_REDTEAM: "1"`.
- NEVER commit API keys/tokens; NEVER hand-edit `artifacts/manifest.json`; NEVER inspect hidden graders.
- Optional before Jan 5, 2027: run `run_ple_parallel.yml` sequentially on the 4 disk-only tasks missing from `manifest.json` (`solar-supplemental-review`, `permission-to-operate-memo`, `footing-settlement-verification`, `emergency-spillway-check`) to push `manifest.json` from `25/29` to `29/29`, and verify `uv run python -m kit check` + `kit artifacts` with `google-research/ple`.
