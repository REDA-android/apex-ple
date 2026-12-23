# HANDOFF — APEX-HERMES v9.2 (Kaggle PLE Competition)

**Last Updated:** 2026-12-23T21:39Z (Morocco: 22:39)  
**Purpose:** Complete A-to-Z handoff so the next agent can resume immediately with zero lost context.

---

## 1. Competition Overview
- **Name:** Google - Agent Harness on Physical-Engineering's Last Exam (PLE)
- **Kaggle URL:** https://www.kaggle.com/competitions/physical-engineerings-last-exam
- **Official Runner Kit:** https://github.com/google-research/ple (`harbor==0.20.0`, `uv`)
- **Dataset (Gated HF):** `google/physical-engineerings-last-exam` (requires `HF_TOKEN`)
- **Deadline:** **January 5, 2027** (Stage 1 Writeup Judging: Jan 19, 2027; Stage 2 Winners: Jan 26, 2027)
- **Prizes:** **400,000 USD** (`1st: $250k`, `2nd: $100k`, `3rd: $50k`)
- **Scoring Formula:** `s = 0.4 * p + 0.6 * G * O'`
  - `p`: Deliverable/rubric/check completeness (40%)
  - `G`: Hard safety/code gate (`0` or `1`; 70.4% of PLE baseline failures are `G = 0`)
  - `O'`: Cost/weight optimality (60%, only counts when `G = 1`)
- **Stage 1 -> Stage 2:**
  - Stage 1 requires: GitHub repo + 40-char commit SHA + `<2,000`-word Writeup (`WRITEUP.md`) + 3 figures (`figure1_architecture.png`, `figure2_pareto.png`, `figure3_breakdown.png`) + `artifacts/` + `uv run python -m kit check` & `kit artifacts` passing.
  - Stage 1 minimum qualification threshold: **`0.138`** (we are already at **`0.1515`** across all 29 tasks and **`0.1757`** across the 25 recorded tasks!).
  - Stage 2 runs **56 hidden tasks × 3 runs** FREE on Google's servers using our declared `model_api: google-cloud/gemini-4-neon`, ranked on the **performance-cost Pareto frontier**.

---

## 2. Repository & Credentials
- **GitHub Repo (public, active):** `https://github.com/REDA-android/apex-ple` (forked from `relkrouchni-a11y/apex-ple`)
- **Local Clone:** `/home/antigravity/REDA-android/apex-ple`
- **Branch / Latest Code Commit:** `main` / `6fe9ae10af1b0cf461bcfee9bee67800275eddbf` (latest harness code commit before CI export: `b82a62475bba61cfa364f355729ab33754170143`)
- **GitHub Secrets (already configured; NEVER commit keys to repo):**
  - `HF_TOKEN` (Hugging Face gated dataset read access)
  - `NVIDIA_API_KEY` (NVIDIA NIM free tier: **40 RPM, no daily cap**, model: `openai-compatible/nvidia/nemotron-3.5-super-vl-120b-a12b`)
  - `GEMINI_API_KEY` (Google AI Studio free tier; user has **no bank card**)
- **Strict Rules:**
  - NEVER commit API keys/tokens to the repo.
  - NEVER inspect/leak dev/test verifier scripts or reference solutions.
  - Final `submission.yaml` MUST end on `model_api: google-cloud/gemini-4-neon` with `APEX_ENABLE_REDTEAM: "1"`.
  - User prefers **French** (or Moroccan Darija when they write in Darija).

---

## 3. Architecture: APEX-HERMES v9.2
Built on `hermes-agent v0.22.2` (pinned commit `d923a5eb487a17c0a68801bba9ef0f56c81040a8`) + Harbor `taskbridge.py`:

| File | Purpose |
| :--- | :--- |
| `submission.yaml` | Harbor manifest: `model_api: google-cloud/gemini-4-neon`, `REASONING_EFFORT: "high"`, `MAX_OUTPUT_TOKENS: "32000"`, `APEX_MAX_REPAIR_ROUNDS: "2"`, `APEX_MAX_RATE_RETRIES: "3"`, `APEX_ENABLE_REDTEAM: "1"`. Pre-installs into `/opt/harness/venv` (Python 3.14, ~490 MiB bundle): `ortools`, `pint`, `shapely`, `duckdb`, `pymupdf` (`fitz`), `CoolProp`, `fluids`, `pandapower`, `ezdxf`, `trimesh`, `sympy`, plus AISC steel table `/opt/harness/data/aisc-shapes.csv` (`aisc-shapes-database-v16.0.csv`). *(Note: `ifcopenshell==0.9.0.post1` and `z3-solver==5.5.0.0` were skipped because they lack `cp314` Linux wheels on PyPI.)* |
| `serve.py` | Main WebSocket harness (`APEX-HERMES v9.1` protocol): pre-indexes workspace + `/app/output/`, writes `/tmp/memory/SINGLE_SOURCE_OF_TRUTH.md`, `WORKSPACE_MAP.md`, `DELIVERABLE_CONTRACT.md`, injects compact Micro-Skill checklist, injects `/tmp/_apex_opt_helper.py` & `/tmp/_apex_toolbox.py`, runs Test-First `/tmp/shadow_grader.py` guidance, zero-token LibreOffice Excel auto-heal (`APEX_XLSX_AUTOHEAL`), silent `FILE_MUTATION_FAILED` guard (`v9.2`), hard RPD vs transient RPM backoff split (`_is_hard_quota_error`), transactional checkpoint (`/tmp/_apex_checkpoint`), **Gate-Triggered Conditional Amnesic Red-Team** (saves ~35-45% Stage 2 cost on clean pure-calc tasks), and non-shrinking `final_message.md` preservation for rubric tasks. |
| `gate_verifier.py` | Stdlib-only zero-token verifier: `revgraph` (`AHJ_Letter > Addendum > RFI_Response > Field_Directive > IFC > Bid > Permit > Preliminary`), `deepscan` (`.xlsx` sheets, `.dxf` layers, `.ifc` entities), `extract_deliverable_contract`, `detect_discipline_skill` (`MEP_ROUTING`, `STRUCTURAL`, `ELECTRICAL`, `CIVIL_SITE`, `GENERAL`), recursive `.zip`-aware audits (`#REF!`, `XLSX_UNCACHED_FORMULA`, `XLSX_NAN_INF`, `XLSX_TEMPLATE_SHEET_MISMATCH`, `PLACEHOLDER_LEAK`, `DUP_IFC_GUID`, `CORRUPT_DXF`, `NO_DELIVERABLES_WRITTEN`), and checkpoint save/restore. |
| `eng_toolbox.py` | Zero-token offline physics/geometry toolbox injected at `/tmp/_apex_toolbox.py`: `check_rect_coverage`, `check_3d_clearance`, `voltage_drop_3ph`, `darcy_weisbach_dp`, `audit_ifc_inventory`, `route_mep_3d_grid` (6-direction orthogonal 3D A* with obstacle inflation & bend penalty), `cut_fill_balance` (exact bisection Cut == Fill pad elevation). |
| `opt_helper.py` | Stdlib-only optimizer injected at `/tmp/_apex_opt_helper.py`: `grid_search`, `evolve_discrete`, `halton_optimize` (van der Corput Halton QMC + `safety_margin=0.005` + local coordinate refinement), append-only `/tmp/memory/EXP_LOG.md`. |
| `task_env/__init__.py` | Hermes terminal backend plugin with **4 KB `stdout` Firewall** (`_truncate_stdout`: first 40 + last 40 lines, bypass via `APEX_DISABLE_STDOUT_FIREWALL=1`). |
| `apex.py` | Unified CLI (`status`, `check`, `doctor`, `audit`, `agent`, `run`, `submit`) fusing `hermes`, `agy`, `gemini`, `claude`, `codex`, `qwen`, `goose`, and Jules (GitHub Actions). Default `--gemini-model` is `gemini/gemini-helium`; default `--nvidia-model` is `openai-compatible/nvidia/nemotron-3.5-super-vl-120b-a12b`. |
| `.github/workflows/run_ple.yml` | Scheduled (4h cron) + `workflow_dispatch` runner with auto-batching (3 missing tasks/run), auto-chaining (`actions: write`), `git pull --rebase`, `kit artifacts` validation, and **HTTP 429 poisoned-artifact filter** (deletes any folder containing `rate-limited every one of` / `You exceeded your current quota` before commit). |
| `.github/workflows/run_ple_parallel.yml` | Parallel shard runner (concurrency keyed by `shard_name`) with rebase retry loop (`-X ours`) and the same HTTP 429 poisoned-artifact filter. |
| `WRITEUP.md` & `figures/` | Stage 1 Kaggle writeup (<2,000 words) + `figure1_architecture.png`, `figure2_pareto.png`, `figure3_breakdown.png`. *(Needs final refresh once 29/29 tasks are exported.)* |

---

## 4. Current Dev-Set Progress & Scores (`artifacts/`)
- **Verification:** `python3 apex.py check` -> **PASS** (all 5 Python files compile, all unit self-tests pass, `submission.yaml` valid on `google-cloud/gemini-4-neon`, 0 leaked secrets).
- **29-Task Mean (counting missing as 0):** **`0.1515`** *(already ABOVE Stage 2 qualification threshold `0.138`!)*
- **Recorded Tasks in `artifacts/manifest.json`:** **25** (mean **`0.1757`**)
- **Folders on Disk in `artifacts/`:** **27 / 29**
  - **Structural:** **4/4** (`mean=0.1422`)
  - **Mechanical:** **7/7** (`mean=0.1738`)
  - **Electrical:** **6/9** in manifest (`mean=0.1514`)
  - **Civil:** **7/9** in manifest (`mean=0.1384`)

### Exact Recorded Scores in `artifacts/manifest.json` (last inspected)
| Score | Task | Notes |
| :---: | :--- | :--- |
| `0.3654` | `fire-test-validation-memo` | Mechanical |
| `0.3643` | `fire-solve-convergence` | Mechanical |
| `0.3148` | `fill-compaction-acceptance` | Civil (added by `51416253520`) |
| `0.3067` | `frame-extension-method` | Civil |
| `0.2938` | `foundation-strategy` | Civil |
| `0.2571` | `heat-rejection-life-cycle-cost` | Mechanical |
| `0.2056` | `cooling-water-flush-plan` | Mechanical |
| `0.1718` | `eor-review-corrections` | Structural |
| `0.1639` | `backfeed-energization-reply` | Electrical |
| `0.1597` | `seismic-diaphragm-shear` | Structural |
| `0.1451` | `mv-conveyance-study` | Electrical |
| `0.1444` | `wind-diaphragm-shear` | Structural |
| `0.1393` | `shoring-design-verification` | Civil (added by `51416253520`) |
| `0.1391` | `data-hall-device-takeoff` | Electrical |
| `0.1039` | `landscape-sheet-revision` | Civil |
| `0.0929` | `roof-deck-design` | Structural |
| `0.0870` | `engineers-estimate-check` | Civil |
| `0.0000` | `data-hall-mep-routing` | Silent `File-mutation verifier FAILED` (now guarded in v9.2) |
| `0.0000` | `data-hall-mep-routing-offset` | 3D routing |
| `0.0000` | `data-center-site-model` | IFC4 site layout |

*(Folders present on disk in `artifacts/` awaiting `manifest.json` reconciliation: `division-26-specifications`, `lv-cable-sizing`, `permission-to-operate-memo`, `solar-supplemental-review`, `emergency-spillway-check`, etc.)*

### Remaining 2 Missing Folders (Currently Running!)
- `footing-settlement-verification` (previous Gemini Helium `HTTP 429` poisoned folder was auto-deleted by CI)
- `solar-witness-test-package`

---

## 5. Active GitHub Actions Runs (In Flight Right Now)
- **`shard-final-footing`** (`footing-settlement-verification`): https://github.com/REDA-android/apex-ple/actions/runs/51443885010 (`queued`)
- **`shard-final-solar`** (`solar-witness-test-package`): https://github.com/REDA-android/apex-ple/actions/runs/51443891149 (`queued`)
- **`Run PLE Dev Tasks (v8.0)`**: https://github.com/REDA-android/apex-ple/actions/runs/51440593525 (`in_progress`)

---

## 6. Tested Model Notes (So You Don't Waste Time)
- **NVIDIA NIM (FREE, 40 RPM, no daily cap):**
  - `nvidia/nemotron-3.5-super-vl-120b-a12b`: **WORKS** (used for all Stage 1 dev exports).
  - `moonshotai/kimi-k3.1-pro`: FAILS Turn 2 (`HTTP 400 duplicate field reasoning_content`).
  - `meta/llama-3.3-70b-instruct`, `meta/llama-4-maverick-17b-128e-instruct`, `deepseek-ai/deepseek-v4.1-flash`: `HTTP 410 Gone`.
- **Google AI Studio (FREE tier, no bank card):**
  - `gemini-helium` (released Dec 18, 2026): **WORKS** (`build 490 MiB PASS`, `model 2.8s PASS`, `smoke 10s / 33 out tokens PASS`, `mcp 39s PASS`) but hits free-tier daily `RPD` (`HTTP 429`) after ~39 min on long tasks (`51389703278`).
  - `gemini-4-hydrogen`: hits free-tier daily `RPD` (`HTTP 429`) quickly.
  - `gemma-4-26b-a4b-it`: 14,400 RPD free, no `429`, **too weak** to write `submission.zip` (`0.000`).
  - `gemini-4-argon`: `HTTP 404`. `gemini-4-carbon`: `limit: 0` (`HTTP 429`).

---

## 7. Exact Next Steps for the Next Agent
1. Wait for active runs (`51443885010`, `51443891149`, `51440593525`) to finish, then run:
   ```bash
   git pull --rebase
   python3 apex.py status
   python3 apex.py check
   ```
2. Verify all **29 / 29** task folders exist in `artifacts/` and contain zero `HTTP 429` poisoned `final_message.md` files (`grep -rlE "rate-limited every one of|You exceeded your current quota" artifacts/*/final_message.md`). If either of the 2 remaining tasks fails, re-run it individually on `run_ple_parallel.yml`.
3. Update `WRITEUP.md` with the final **29/29** scores, the exact final **40-character Commit SHA** (`git rev-parse HEAD`), transparent note that Stage 1 dev `artifacts/` were exported with free `nvidia/nemotron-3.5-super-vl-120b-a12b` while Stage 2 targets `google-cloud/gemini-4-neon`, and regenerate the 3 required figures (`figures/figure1_architecture.png`, `figure2_pareto.png`, `figure3_breakdown.png`).
4. Ensure `submission.yaml` has `model_api: google-cloud/gemini-4-neon` and `APEX_ENABLE_REDTEAM: "1"`.
5. Run official validation via `google-research/ple` (`uv run python -m kit check` and `uv run python -m kit artifacts`).
6. Commit & push cleanly to `main`, paste the GitHub URL + final 40-char Commit SHA into the Kaggle Writeup (strictly `< 2,000 words`, attach the 3 figures), and click **Submit** before **January 5, 2027**.
