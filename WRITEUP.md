# APEX-HERMES v6.0: Revision-Authority Graphs, Recursive Deliverable Gates & Amnesic Red-Team Verification on PLE

**GitHub Repository:** `https://github.com/REDA-android/apex-ple`  
**Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`)  
**Commit SHA:** *(record latest 40-char `HEAD` SHA after final `artifacts/` export)*  

---

## Headline Finding
In long-horizon physical engineering tasks (50–200+ drawings, CAD/BIM models, and spreadsheets over up to 6 hours), **language models rarely fail from lack of domain formulas—they fail because they compute on superseded revisions, lose governing constraints across 100k+ token histories, ship broken `.xlsx`/`.dxf`/`.zip` deliverables, or stop at an unoptimized baseline (`O' = 0`).** **APEX-HERMES v6.0** wraps `hermes-agent v0.22.2` with four deterministic guardrails—a **Zero-Token Revision Authority Graph**, **Lightweight `/tmp/memory` Grounding**, a **Recursive `.zip`-Aware Zero-Token Gatekeeper**, and an **Amnesic Red-Team Verifier with Transactional Rollback**—eliminating silent deliverable defects before final submission.

---

## 1. System Architecture
**APEX-HERMES v6.0** ([serve.py](file:///home/antigravity/REDA-android/apex-ple/serve.py), [gate_verifier.py](file:///home/antigravity/REDA-android/apex-ple/gate_verifier.py)) runs inside the Harbor WebSocket container (`taskbridge.py`) and enforces a strict 4-stage pipeline:

1. **Zero-Token Revision Authority Graph (`gate_verifier.py revgraph`)**: Before Hermes Turn 1, snapshots all workspace mtimes and compiles `/tmp/memory/SINGLE_SOURCE_OF_TRUTH.md`, ranking files by `AHJ_Letter > Addendum > RFI_Response > Field_Directive > IFC > Bid > Permit > Preliminary` and explicitly flagging `SUPERSEDED` sibling revisions (`RevA` vs `RevC`, `Rev1` vs `Rev2`).
2. **Hermes Agent + APEX v6.0 Protocol (`serve.py`)**: Executes all physics/code checks in Python (`scipy`, `ifcopenshell`, `ezdxf`, `openpyxl`, `pymupdf`), renders PDF plans via `pdftoppm`, pins governing units/clauses in `/tmp/memory/DASHBOARD.md`, and pursues zoned/parametric `O'` optimization after achieving hard-gate compliance (`G = 1`). Includes a `65s / 120s / 180s` exponential backoff-and-resume guard for transient HTTP `429`/`503` API spikes.
3. **Recursive Zero-Token Gatekeeper (`gate_verifier.py` + `/tmp/_apex_spvt.py`)**: Audits every created/modified file—**including members inside `submission.zip`**—for `#REF!`/`#DIV/0!`/`#VALUE!`/`#N/A`, `NaN`/`Inf`, `TBD`/`TODO` leaks, `0`-byte files, corrupt `.dxf`/`.pdf`/`.docx`, duplicate IFC4 `GlobalId`s (`DUP_IFC_GUID`), and `NO_DELIVERABLES_WRITTEN`. Triggers up to 2 targeted Hermes repair passes.
4. **Transactional Checkpoint & Amnesic Red-Team Verifier**: Saves a verified snapshot to `/tmp/_apex_checkpoint` before launching a **zero-history** PE audit pass (`redteam`) that independently checks unit homogeneity (`kW`/`kVA`, `psi`/`kPa`, `ft`/`m`), code limits, and cost optimality—with automatic rollback if any gate regresses.

![APEX-HERMES v6.0 Architecture](figures/figure1_architecture.png)

---

## 2. Insight, Diagnostics & Failure Analysis
Across our GitHub Actions evaluations on `google/physical-engineerings-last-exam`, our telemetry surfaced four concrete failure modes and verified our gatekeeper's interventions:

| Run ID | Model | Harness | Task | Score | Requests | Runtime | Key Diagnostic |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `49388819547` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | APEX-HERMES v5.1 | `roof-deck-design` | **0.1976** | 351 | 53.5 min | Clean pass (`42.8M` in, `98.9%` cached) |
| `49426393644` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | APEX-HERMES v6.0 | `roof-deck-design` | **0.1429** | 399 | 152.1 min | Gate caught `CORRUPT_DXF` inside `submission.zip`, auto-repaired in round 2; Red-Team rebuilt incomplete roof zones |
| `49312675423` | `gemini/gemini-4-hydrogen` | APEX-HERMES v5.0 | `roof-deck-design` | 0.0000 | 47 | 21.8 min | Stopped on Turn 47 by AI Studio free-tier `HTTP 429` |
| `49560123399` | `gemini/gemini-4-hydrogen` | APEX-HERMES v6.0 | `wind-diaphragm-shear` | 0.0000 | 239 | 16.0 min | Backoff (`65s/120s/180s`) & `NO_DELIVERABLES_WRITTEN` triggered cleanly after free-tier daily RPD exhaustion |

### Key Takeaways
- **Why v6.0's `.zip` Gate Matters:** In run `49426393644`, the main pass exited believing `submission.zip` was valid, yet `gate_verifier.py` detected `CORRUPT_DXF (DXF missing SECTION or EOF)` **inside** `submission.zip!roof_deck_plan.dxf` and forced an immediate repair (`APEX_GATE_PASS stage=main round=2`).
- **Why Amnesic Red-Team Matters:** On `roof-deck-design`, the Red-Team pass caught that the main pass had left part of the roof undecked and mismatched Nordeck B-36 catalogue shear capacities, rebuilding a full 7-rectangle, 2-gage zoned design with 51 verified constraint rows.
- **Why `google-cloud/gemini-4-neon` is Targeted for Stage 2:** Open-weight 120B models (`nemotron-3.5-super`) still miss strict schema/layer naming details on `checks` tasks (`0.14–0.20`), whereas `gemini-4-neon` pairs strong spatial/schema fidelity with our deterministic v6.0 guardrails.

![Score vs Runtime Frontier](figures/figure2_pareto.png)

![Dev-Set Breakdown](figures/figure3_breakdown.png)

---

## 3. Engineering Reasoning: Harness vs. Licensed PE Workflow
A licensed structural or MEP engineer on a 60-file package:
1. Establishes the **governing revision** first (Transmittal / Addendum / AHJ letter) and marks older drawings superseded.
2. Maintains a **design-basis sheet** tracking units, load combinations, and governing clauses.
3. Solves **hard safety/code gates** first (`G = 1`), then optimizes member/zone schedules for cost (`O'`).
4. Runs an **independent peer check** on deliverables before stamping.

**APEX-HERMES v6.0** mirrors this exact workflow: `revgraph` builds `SINGLE_SOURCE_OF_TRUTH.md`, `DASHBOARD.md` tracks units/constraints, Python/SciPy executes all calculations, `gate_verifier.py` audits `.zip`/`.xlsx`/`.ifc`/`.dxf` deterministically, and the Amnesic Red-Team acts as the independent peer checker with rollback safety.

---

## 4. Efficiency, Scaling & Reproducibility
- **Prompt Caching:** Hermes's linear tool history achieved **94.3%–98.9% input token cache hit rates** (`42.3M / 42.8M` in `49388819547`; `58.9M / 62.4M` in `49426393644`), keeping per-task inference cost bounded even over 350–400 turns.
- **Zero-Token Guardrails:** Pre-indexing (`revgraph`), deliverable auditing (`gate_verifier.py`), and transactional checkpointing consume **0 LLM tokens**.
- **29-Task Dev Export:** `.github/workflows/run_ple.yml` supports batched `--trials 1 --attempts 1` execution with `enable_redteam=0` for quota-constrained dev runs and automatically restores `model_api: google-cloud/gemini-4-neon` and `APEX_ENABLE_REDTEAM: "1"` in `submission.yaml`.
