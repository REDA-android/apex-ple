#!/usr/bin/env python3
"""APEX Unified CLI — Fuses Hermes (execution), Agy (planning/memory), and Jules (async CI).

Zero-stress single-command orchestrator for REDA-android/apex-ple:
  python3 apex.py status                 # Repo, 29-task coverage & recent CI runs
  python3 apex.py check                  # Pre-flight rules, secrets & submission.yaml check
  python3 apex.py run                    # Auto-pick next missing tasks & dispatch CI
  python3 apex.py submit                 # Print ready-to-paste Kaggle Stage 1 values + SHA
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

REPO_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_GH_REPO = "REDA-android/apex-ple"
WORKFLOW_FILE = "run_ple.yml"

DEV_TASKS_29 = [
    # Structural (4)
    "roof-deck-design",
    "wind-diaphragm-shear",
    "seismic-diaphragm-shear",
    "eor-review-corrections",
    # Mechanical (7)
    "data-hall-mep-routing",
    "data-hall-mep-routing-offset",
    "heat-rejection-life-cycle-cost",
    "cooling-water-flush-plan",
    "fire-test-validation-memo",
    "fire-solve-convergence",
    "les-mesh-resolution",
    # Electrical (9)
    "lv-cable-sizing",
    "mv-conveyance-study",
    "data-hall-device-takeoff",
    "division-26-specifications",
    "solar-supplemental-review",
    "solar-witness-test-package",
    "pre-application-capacity-response",
    "permission-to-operate-memo",
    "backfeed-energization-reply",
    # Civil (9)
    "data-center-site-model",
    "frame-extension-method",
    "foundation-strategy",
    "landscape-sheet-revision",
    "engineers-estimate-check",
    "footing-settlement-verification",
    "fill-compaction-acceptance",
    "shoring-design-verification",
    "emergency-spillway-check",
]


def _run(cmd: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
  return subprocess.run(cmd, cwd=REPO_DIR, text=True, capture_output=True, check=check)


def _load_manifest() -> dict[str, Any]:
  mf = REPO_DIR / "artifacts" / "manifest.json"
  if not mf.is_file():
    return {}
  try:
    return json.loads(mf.read_text(encoding="utf-8"))
  except Exception:
    return {}


def _completed_tasks(manifest: dict[str, Any]) -> set[str]:
  done: set[str] = set()
  for tid, info in manifest.get("tasks", {}).items():
    files = info.get("files") or {}
    reward = float(info.get("reward", 0.0) or 0.0)
    if files or reward > 0:
      done.add(tid)
  return done


def _head_sha() -> str:
  r = _run(["git", "rev-parse", "HEAD"])
  return r.stdout.strip() if r.returncode == 0 else "unknown"


def _gh_repo() -> str:
  r = _run(["git", "remote", "get-url", "origin"])
  m = re.search(r"github\.com[:/]([^/]+/[^/.]+)", r.stdout.strip())
  return m.group(1) if m else DEFAULT_GH_REPO


def cmd_status(_args: argparse.Namespace) -> int:
  manifest = _load_manifest()
  done = _completed_tasks(manifest)
  missing = [t for t in DEV_TASKS_29 if t not in done]
  scores = [float((manifest.get("tasks", {}).get(t) or {}).get("reward", 0.0) or 0.0) for t in DEV_TASKS_29]
  mean_29 = sum(scores) / len(DEV_TASKS_29)

  print(f"APEX-HERMES Unified CLI | Repo: {_gh_repo()} | HEAD: {_head_sha()}")
  print(f"Artifacts Coverage: {len(done)}/{len(DEV_TASKS_29)} tasks | 29-Task Mean: {mean_29:.4f}")
  if missing:
    print(f"Next missing tasks ({len(missing)}): {', '.join(missing[:6])}" + (" ..." if len(missing) > 6 else ""))
  else:
    print("All 29 dev tasks are covered in artifacts/manifest.json!")

  runs = _run([
      "gh", "run", "list", "-R", _gh_repo(), "--limit", "5",
      "--json", "databaseId,status,conclusion,createdAt,url",
  ])
  if runs.returncode == 0 and runs.stdout.strip():
    print("\nRecent GitHub Actions (Jules cloud worker):")
    for row in json.loads(runs.stdout):
      state = row.get("conclusion") or row.get("status")
      print(f"  - {row['databaseId']} | {state:11s} | {row['createdAt']} | {row['url']}")
  return 0


def cmd_check(_args: argparse.Namespace) -> int:
  ok = True
  for py in ("serve.py", "gate_verifier.py", "opt_helper.py", "apex.py"):
    p = REPO_DIR / py
    if p.is_file():
      r = _run([sys.executable, "-m", "py_compile", str(p)])
      if r.returncode != 0:
        print(f"[FAIL] py_compile {py}: {r.stderr.strip()}")
        ok = False
      else:
        print(f"[PASS] py_compile {py}")

  sub = (REPO_DIR / "submission.yaml").read_text(encoding="utf-8")
  if "model_api: google-cloud/gemini-4-neon" in sub:
    print("[PASS] submission.yaml model_api = google-cloud/gemini-4-neon")
  else:
    print("[FAIL] submission.yaml must end on model_api: google-cloud/gemini-4-neon")
    ok = False

  if 'APEX_ENABLE_REDTEAM: "1"' in sub:
    print('[PASS] submission.yaml APEX_ENABLE_REDTEAM = "1"')
  else:
    print('[WARN] submission.yaml APEX_ENABLE_REDTEAM is not "1"')

  secret_re = re.compile(r"(hf_[A-Za-z0-9]{20,}|nvapi-[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{20,}|AQ\.[A-Za-z0-9_-]{20,})")
  leaked = []
  for f in REPO_DIR.rglob("*"):
    if not f.is_file() or ".git" in f.parts or f.suffix in (".png", ".jpg", ".zip"):
      continue
    if secret_re.search(f.read_text(encoding="utf-8", errors="ignore")):
      leaked.append(str(f.relative_to(REPO_DIR)))
  if leaked:
    print(f"[FAIL] Possible secret in files: {leaked}")
    ok = False
  else:
    print("[PASS] Zero API keys in repository")

  done = _completed_tasks(_load_manifest())
  if not done:
    print("[WARN] artifacts/ has 0 usable tasks (run `python3 apex.py run` to export dev tasks)")
  else:
    print(f"[PASS] artifacts/ has {len(done)}/29 usable tasks")

  return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
  repo = _gh_repo()
  if args.tasks == "auto":
    done = _completed_tasks(_load_manifest())
    missing = [t for t in DEV_TASKS_29 if t not in done]
    if not missing:
      print("All 29 dev tasks are already in artifacts/manifest.json!")
      return 0
    selected = missing[: args.batch_size]
  else:
    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]

  task_str = ",".join(selected)
  cmd = [
      "gh", "workflow", "run", WORKFLOW_FILE,
      "-R", repo, "--ref", "main",
      "-f", f"provider_mode={args.mode}",
      "-f", f"tasks={task_str}",
      "-f", f"attempts={args.attempts}",
      "-f", f"enable_redteam={args.redteam}",
  ]
  if args.mode == "gemini_official":
    cmd += ["-f", f"gemini_model={args.gemini_model}"]
  else:
    cmd += ["-f", f"nvidia_model={args.nvidia_model}"]

  print(f"Dispatching Jules CI ({args.mode}) on: {task_str}")
  r = _run(cmd)
  if r.returncode != 0:
    print(r.stderr.strip() or r.stdout.strip())
    return r.returncode
  print(r.stdout.strip())

  if args.watch:
    time.sleep(5)
    latest = _run(["gh", "run", "list", "-R", repo, "--limit", "1", "--json", "databaseId", "--jq", ".[0].databaseId"])
    run_id = latest.stdout.strip()
    if run_id:
      print(f"Watching run {run_id} ...")
      subprocess.run(["gh", "run", "watch", run_id, "-R", repo, "--interval", "30"], cwd=REPO_DIR)
      if args.mode == "gemini_official":
        _run(["git", "pull", "--rebase"])
        print(f"Synced repo. Current HEAD: {_head_sha()}")
  return 0


def cmd_submit(_args: argparse.Namespace) -> int:
  done = _completed_tasks(_load_manifest())
  print("=== KAGGLE STAGE 1 SUBMISSION CARD ===")
  print("Title:          APEX-HERMES v6.1: Revision-Aware & Verifier-Gated Agent for PLE")
  print("Subtitle:       Zero-token revision-authority graphs, evolutionary O' search, recursive ZIP/deliverable gates & adversarial Red-Team verification.")
  print(f"GitHub URL:     https://github.com/{_gh_repo()}")
  print(f"Commit SHA:     {_head_sha()}")
  print("Writeup Body:   WRITEUP.md")
  print("Gallery Images: figures/figure1_architecture.png, figures/figure2_pareto.png, figures/figure3_breakdown.png")
  print(f"Readiness:      {len(done)}/29 dev tasks exported in artifacts/")
  if not done:
    print("\n[ACTION REQUIRED] Run `python3 apex.py run --mode gemini_official --batch-size 1` after daily quota reset before clicking Submit on Kaggle.")
  return 0


def main() -> int:
  ap = argparse.ArgumentParser(description="APEX Unified CLI (Hermes + Agy + Jules)")
  sub = ap.add_subparsers(dest="cmd", required=True)

  p_status = sub.add_parser("status", help="Show 29-task coverage, HEAD SHA, and recent CI runs")
  p_status.set_defaults(func=cmd_status)

  p_check = sub.add_parser("check", help="Run zero-token pre-flight checks on harness & rules")
  p_check.set_defaults(func=cmd_check)

  p_run = sub.add_parser("run", help="Dispatch next missing dev tasks (or custom list) to GitHub Actions")
  p_run.add_argument("--mode", choices=["gemini_official", "nvidia_test"], default="gemini_official")
  p_run.add_argument("--tasks", default="auto", help="'auto' for next missing tasks, or comma-separated IDs")
  p_run.add_argument("--batch-size", type=int, default=1, help="Number of auto-selected tasks per run")
  p_run.add_argument("--attempts", type=int, default=1)
  p_run.add_argument("--redteam", choices=["0", "1"], default="0")
  p_run.add_argument("--gemini-model", default="gemini/gemini-4-hydrogen")
  p_run.add_argument("--nvidia-model", default="openai-compatible/nvidia/nemotron-3.5-super-vl-120b-a12b")
  p_run.add_argument("--watch", action="store_true", help="Watch CI run and auto-pull artifacts when done")
  p_run.set_defaults(func=cmd_run)

  p_sub = sub.add_parser("submit", help="Print ready-to-paste Kaggle Writeup fields and Commit SHA")
  p_sub.set_defaults(func=cmd_submit)

  args = ap.parse_args()
  return args.func(args)


if __name__ == "__main__":
  raise SystemExit(main())
