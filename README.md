# APEX-HERMES v11.0 — Metadata-Indexed, Solver-Augmented & Pareto-Optimized Harness for PLE

**APEX-HERMES v11.0** is an autonomous engineering agent harness built on pinned [`hermes-agent v0.22.2`](https://github.com/NousResearch/hermes-agent) and Harbor (`taskbridge.py`) for **Google — Agent Harness on Physical-Engineering's Last Exam (PLE)**.

- **Target Stage 2 Model:** `google-cloud/gemini-4-neon` (`REASONING_EFFORT: "high"`, `MAX_OUTPUT_TOKENS: "65536"`, `APEX_ENABLE_REDTEAM: "1"`)
- **Stage 1 Technical Report:** [`WRITEUP.md`](WRITEUP.md)

---

## Key Upgrades in v11.0 (Research-Grounded)

1. **Gemini 4 Neon 65K Output Cap & Blank-Output Recovery (`submission.yaml`, `serve.py`)**: Raised `MAX_OUTPUT_TOKENS` to `"65536"` (official Neon synchronous cap) and added `empty_recover` so hidden thinking never leaves an empty final turn.
2. **Metadata-Assisted SQLite Search (`gate_verifier.py metadb`)**: Pre-indexes all project files, authority tiers, `.xlsx` sheets/row-1 headers, `.csv` columns, `.dxf` layers, `.ifc` entity counts, headings, and `.py` symbols into `/tmp/memory/WORKSPACE_INDEX.sqlite` (`arXiv:2611.12122v1`).
3. **Cross-Output Exact-Line Dedup & 12 KB Firewall (`task_env/__init__.py`)**: Collapses repeated long log/table boilerplate across turns (`0` LLM tokens, `0` cache invalidation) while skipping direct source reads (`cat`/`sed -n`/`head`/`tail`/`nl`).
4. **Static Prefix Freeze & Tool Call Batching (`serve.py`)**: Keeps `APEX_PROTOCOL` byte-static (`arXiv:2612.13801v1`), pins `context_length: 1_048_576` + `threshold_tokens: 300000` (`hermes-agent#136350`), and upgrades Red-Team to **L3 Task-First Independent Review** (`arXiv:2610.34577v1`).
5. **Python Deliverable Syntax Audit (`gate_verifier.py check_py_syntax`)**: Zero-token `ast.parse` audit on `.py` deliverables (including inside `.zip` archives).

## Core Commands

```bash
python3 apex.py check    # Compile, run full v11.0 suite (+ snap_py/gate_py runtime), secret scan
python3 apex.py diag     # 29-task diagnostic table (scores + failure flags)
python3 apex.py status   # Coverage & CI summary
python3 apex.py audit /path/to/workspace
```

## Compliance & Transparency

- Zero API keys/tokens in repo; zero access to hidden graders or reference solutions.
- `artifacts/` holds **29/29** task directories (**25/29** recorded in `artifacts/manifest.json`, mean **`0.1883`**, peak **`0.8462`**, 29-task mean **`0.1623`** > `0.138`), generated on free `nvidia/nemotron-3.5-super-vl-120b-a12b`. `submission.yaml` targets `google-cloud/gemini-4-neon` for Stage 2.
