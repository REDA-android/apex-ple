# APEX-HERMES v7.0 — Deterministic Engineering Agent Harness for PLE

**APEX-HERMES v7.0** is an autonomous engineering agent harness built on [`hermes-agent v0.22.2`](https://github.com/NousResearch/hermes-agent) and Harbor (`taskbridge.py`) for the **Google — Agent Harness on Physical-Engineering's Last Exam (PLE)** competition.

- **Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`)
- **Stage 1 Technical Report:** [`WRITEUP.md`](WRITEUP.md)

---

## Why APEX-HERMES v7.0

Across PLE's 85 real-world structural, mechanical, electrical, and civil engineering tasks, **70.4% of baseline failures are hard-gate violations (`G = 0`)** caused by computing on superseded drawing revisions, shipping uncached or broken `.xlsx`/`.dxf`/`.zip` deliverables, or stopping at an unoptimized baseline (`O' = 0`).

**APEX-HERMES v7.0** adds four deterministic, zero-token guardrails around the LLM:

1. **Zero-Token Revision Authority Graph (`gate_verifier.py revgraph`)**: Before Turn 1, scans all project files and compiles `/tmp/memory/SINGLE_SOURCE_OF_TRUTH.md` ordered by `AHJ_Letter > Addendum > RFI_Response > Field_Directive > IFC > Bid > Permit > Preliminary`, explicitly banning `SUPERSEDED` sibling revisions.
2. **Decoupled Strategy & Evolutionary `O'` Optimization (`opt_helper.py`)**: Compares Uniform vs. Zoned/Piecewise strategies in `/tmp/memory/DASHBOARD.md` and runs stdlib-only `grid_search` / `evolve_discrete` (logged to `/tmp/memory/EXP_LOG.md`) to minimize cost/weight while preserving `G = 1`.
3. **Multi-Root Recursive Zero-Token Gatekeeper (`gate_verifier.py`)**: Audits modified deliverables across both the workspace and `/app/output/`—including members inside `submission.zip`—for Excel formula errors (`#REF!`, `#DIV/0!`, `#VALUE!`, `#N/A`), uncached `.xlsx` formulas (`XLSX_UNCACHED_FORMULA`), XML `NaN`/`Inf` (`XLSX_NAN_INF`), template sheet mismatches (`XLSX_TEMPLATE_SHEET_MISMATCH`), `TBD`/`TODO` leaks, `0`-byte files, corrupt `.dxf`/`.pdf`/`.docx`, and duplicate IFC4 `GlobalId`s (`DUP_IFC_GUID`). Triggers up to 2 targeted repair passes.
4. **Transactional Checkpoint & Adversarial Amnesic Red-Team (`serve.py`)**: Saves a clean snapshot (`/tmp/_apex_checkpoint`) before running a fresh, zero-history PE audit pass that verifies units, code limits, and cost optimality—with automatic rollback on gate regression and non-shrinking `final_message.md` preservation for rubric tasks.

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `submission.yaml` | Harbor manifest: installs `hermes-agent v0.22.2` (pinned commit), applies `thinking_patch.py`, configures `google-cloud/gemini-4-neon` |
| `serve.py` | WebSocket harness entrypoint: pre-indexes workspace + `/app/output/`, runs Hermes + backoff, executes Gatekeeper repair loops & Amnesic Red-Team |
| `gate_verifier.py` | Stdlib-only deterministic verifier: `revgraph`, recursive `.zip`/`.xlsx`/`.docx`/`.pdf`/`.ifc`/`.dxf`/`.json`/`.csv` checks, template parity & checkpoints |
| `opt_helper.py` | Stdlib-only `grid_search` and `evolve_discrete` optimizer with append-only `EXP_LOG.md` |
| `apex.py` | Unified low-cost CLI fusing **Hermes + Agy + Jules (CI) + Claude Code + Codex** (`status`, `check`, `doctor`, `audit`, `agent`, `run`, `submit`) |
| `taskbridge.py` | Harbor WebSocket serve protocol & local HTTP relay |
| `task_env/` | Hermes terminal backend plugin routing commands and MCP calls to the task container |
| `thinking_patch.py` | Install-time patch preserving signed thinking blocks across custom endpoints |
| `.github/workflows/run_ple.yml` | GitHub Actions workflow for `nvidia_test` (`--no-export`) and `gemini_official` (`artifacts/` export) |
| `WRITEUP.md` & `figures/` | Stage 1 Kaggle writeup and architecture/diagnostic figures |

---

## Quickstart (Verification & Unified CLI)

```bash
# 1. Verify syntax, unit self-tests, submission.yaml rules, and zero leaked secrets
python3 apex.py check

# 2. Check installed CLIs (hermes, agy, claude, codex, gh, uv, docker) and provider keys
python3 apex.py doctor

# 3. Audit any local deliverable folder with the zero-token gatekeeper
python3 apex.py audit /path/to/workspace

# 4. Check 29-task coverage & recent Jules CI runs
python3 apex.py status

# 5. Dispatch a dev run on GitHub Actions (free-tier NVIDIA NIM or official Gemini)
python3 apex.py run --mode nvidia_test --tasks roof-deck-design
python3 apex.py run --mode gemini_official --batch-size 1 --watch
```

---

## Compliance

- No API keys or credentials are stored in the repository (all CI keys use GitHub Repository Secrets).
- No dev/test verifier scripts or reference solutions are accessed or included.
- `submission.yaml` targets `google-cloud/gemini-4-neon` with `APEX_ENABLE_REDTEAM: "1"`.
