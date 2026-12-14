# Copyright 2026 Mohamed Reda Elkrouchni
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-Token Deterministic Pre-Finish Gate Suite for APEX-PLE v3.0.

Stdlib-only verifier module that audits deliverable integrity, Excel formula
errors, NaN/Inf/broken-numeric leaks, unresolved placeholders, IFC4 structural
entity completeness, document revision authority hierarchy, and PLE Eq. (1)
hard-gate scoring without consuming LLM tokens.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import io
import json
import math
import pathlib
import re
import zipfile
from typing import Any

AUTHORITY_RANK: dict[str, int] = {
    "Preliminary": 10,
    "Permit": 20,
    "Bid": 30,
    "IFC": 40,
    "Field_Directive": 50,
    "RFI_Response": 60,
    "Addendum": 70,
    "AHJ_Letter": 80,
}

EXCEL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
PLACEHOLDER_RE = re.compile(
    r"\b(?:TBD|TODO|FIXME|PLACEHOLDER)\b|\[INSERT\b|<placeholder>",
    re.IGNORECASE,
)
BAD_NUM_RE = re.compile(r"(?:^|[^A-Za-z0-9_])(?:NaN|nan|-?inf|Infinity)(?:[^A-Za-z0-9_]|$)")
STRAY_PATTERNS = ("~$", ".DS_Store", ".bak", ".swp", "__pycache__")


@dataclass(frozen=True)
class GateFinding:
  severity: str
  path: str
  code: str
  detail: str


@dataclass(frozen=True)
class ClauseSpec:
  doc_id: str
  authority: str
  revision_date: str
  value: Any
  topic: str = "default"


def resolve_authority(clauses: list[ClauseSpec]) -> ClauseSpec:
  if not clauses:
    raise ValueError("clauses must be non-empty")
  return max(
      clauses,
      key=lambda c: (AUTHORITY_RANK.get(c.authority, 0), c.revision_date),
  )


def check_xlsx(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    with zipfile.ZipFile(path, "r") as zf:
      names = set(zf.namelist())
      if "xl/workbook.xml" not in names:
        return [GateFinding("CRITICAL", str(path), "XLSX_CORRUPT", "Missing xl/workbook.xml")]
      for member in sorted(names):
        if member.startswith("xl/worksheets/sheet") or member == "xl/sharedStrings.xml":
          raw = zf.read(member).decode("utf-8", "replace")
          for err in EXCEL_ERRORS:
            if err in raw:
              findings.append(GateFinding(
                  "CRITICAL", str(path), "XLSX_FORMULA_ERROR",
                  f"Excel error {err!r} in {member}",
              ))
          m = PLACEHOLDER_RE.search(raw)
          if m:
            findings.append(GateFinding(
                "MAJOR", str(path), "PLACEHOLDER_LEAK",
                f"Placeholder {m.group(0)!r} in {member}",
            ))
  except (zipfile.BadZipFile, OSError) as exc:
    findings.append(GateFinding("CRITICAL", str(path), "XLSX_CORRUPT", str(exc)))
  return findings


def check_docx(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    with zipfile.ZipFile(path, "r") as zf:
      if "word/document.xml" not in zf.namelist():
        return [GateFinding("CRITICAL", str(path), "DOCX_CORRUPT", "Missing word/document.xml")]
      txt = re.sub(r"<[^>]+>", " ", zf.read("word/document.xml").decode("utf-8", "replace"))
      if len(txt.strip()) < 20:
        findings.append(GateFinding("CRITICAL", str(path), "DOCX_EMPTY", "Document body text is nearly empty"))
      m = PLACEHOLDER_RE.search(txt)
      if m:
        findings.append(GateFinding("MAJOR", str(path), "PLACEHOLDER_LEAK", f"Found {m.group(0)!r}"))
  except (zipfile.BadZipFile, OSError) as exc:
    findings.append(GateFinding("CRITICAL", str(path), "DOCX_CORRUPT", str(exc)))
  return findings


def check_pdf(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    data = path.read_bytes()
    if not data.startswith(b"%PDF-"):
      findings.append(GateFinding("CRITICAL", str(path), "PDF_CORRUPT", "Missing %PDF- header"))
    if b"%%EOF" not in data[-2048:]:
      findings.append(GateFinding("CRITICAL", str(path), "PDF_TRUNCATED", "Missing %%EOF trailer"))
  except OSError as exc:
    findings.append(GateFinding("CRITICAL", str(path), "PDF_UNREADABLE", str(exc)))
  return findings


def check_ifc(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    data = path.read_bytes()
    head = data[:512].decode("ascii", "ignore")
    tail = data[-256:].decode("ascii", "ignore")
    if "ISO-10303-21;" not in head:
      findings.append(GateFinding("CRITICAL", str(path), "IFC_HEADER", "Missing ISO-10303-21; header"))
    if "END-ISO-10303-21;" not in tail:
      findings.append(GateFinding("CRITICAL", str(path), "IFC_TRUNCATED", "Missing END-ISO-10303-21; trailer"))
    text = data.decode("utf-8", "ignore")
    if "IFCPROJECT(" not in text.upper():
      findings.append(GateFinding("CRITICAL", str(path), "IFC_NO_PROJECT", "Missing IFCPROJECT entity in IFC model"))
    guids = re.findall(r"#[0-9]+\s*=\s*IFC[A-Z0-9_]+\(\s*'([0-9A-Za-z_$]{22})'", text)
    if guids and len(guids) != len(set(guids)):
      findings.append(GateFinding("CRITICAL", str(path), "DUP_IFC_GUID", f"Duplicate IFC GlobalIds detected ({len(guids)-len(set(guids))} dupes)"))
    if "DATA;" not in text or text.count("#") < 10:
      findings.append(GateFinding("MAJOR", str(path), "IFC_SPARSE", "IFC DATA section appears empty or incomplete"))
  except OSError as exc:
    findings.append(GateFinding("CRITICAL", str(path), "IFC_UNREADABLE", str(exc)))
  return findings


def _scan_json_nums(obj: Any, loc: str = "$") -> list[str]:
  bad: list[str] = []
  if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
    bad.append(f"{loc}={obj}")
  elif isinstance(obj, dict):
    for k, v in obj.items():
      bad.extend(_scan_json_nums(v, f"{loc}.{k}"))
      if len(bad) >= 5:
        break
  elif isinstance(obj, list):
    for i, v in enumerate(obj[:2000]):
      bad.extend(_scan_json_nums(v, f"{loc}[{i}]"))
      if len(bad) >= 5:
        break
  return bad


def check_json(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    text = path.read_text(encoding="utf-8")
    obj = json.loads(text)
    if obj in (None, {}, []):
      findings.append(GateFinding("MAJOR", str(path), "JSON_EMPTY", "JSON root object is empty"))
    bad_nums = _scan_json_nums(obj)
    if bad_nums:
      findings.append(GateFinding("CRITICAL", str(path), "JSON_NAN_INF", f"Non-finite numeric values: {', '.join(bad_nums)}"))
    m = PLACEHOLDER_RE.search(text)
    if m:
      findings.append(GateFinding("MAJOR", str(path), "PLACEHOLDER_LEAK", f"Found {m.group(0)!r}"))
  except (ValueError, OSError) as exc:
    findings.append(GateFinding("CRITICAL", str(path), "JSON_INVALID", str(exc)))
  return findings


def check_csv(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
      findings.append(GateFinding("MAJOR", str(path), "CSV_TOO_SHORT", f"Only {len(rows)} row(s)"))
    for r_idx, row in enumerate(rows[:5000], start=1):
      joined = " ".join(row)
      for err in EXCEL_ERRORS:
        if err in joined:
          findings.append(GateFinding("CRITICAL", str(path), "CSV_ERROR_TOKEN", f"Row {r_idx}: {err}"))
          break
      for cell in row:
        if cell.strip().lower() in ("nan", "inf", "-inf", "infinity"):
          findings.append(GateFinding("CRITICAL", str(path), "CSV_NAN_INF", f"Row {r_idx} has {cell!r}"))
          break
      m = PLACEHOLDER_RE.search(joined)
      if m:
        findings.append(GateFinding("MAJOR", str(path), "PLACEHOLDER_LEAK", f"Row {r_idx}: {m.group(0)}"))
        break
  except OSError as exc:
    findings.append(GateFinding("CRITICAL", str(path), "CSV_UNREADABLE", str(exc)))
  return findings


def check_text(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
      return [GateFinding("CRITICAL", str(path), "TEXT_EMPTY", "File is empty")]
    m = PLACEHOLDER_RE.search(text)
    if m:
      findings.append(GateFinding("MAJOR", str(path), "PLACEHOLDER_LEAK", f"Found {m.group(0)!r}"))
  except OSError as exc:
    findings.append(GateFinding("CRITICAL", str(path), "TEXT_UNREADABLE", str(exc)))
  return findings


def snapshot_mtimes(workdir: str | pathlib.Path) -> dict[str, float]:
  root = pathlib.Path(workdir)
  snap: dict[str, float] = {}
  if not root.exists():
    return snap
  for p in root.rglob("*"):
    if not p.is_file():
      continue
    rel = str(p.relative_to(root))
    if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
      continue
    snap[rel] = p.stat().st_mtime
  return snap


def audit_workspace(
    workdir: str | pathlib.Path,
    baseline_mtimes: dict[str, float] | None = None,
) -> dict[str, Any]:
  root = pathlib.Path(workdir)
  findings: list[GateFinding] = []
  audited: list[str] = []
  if not root.exists():
    return {
        "ok": False,
        "audited_count": 0,
        "audited": [],
        "findings": [asdict(GateFinding("CRITICAL", str(root), "NO_WORKDIR", "Workdir missing"))],
    }
  for p in sorted(root.rglob("*")):
    if not p.is_file():
      continue
    rel = str(p.relative_to(root))
    if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
      continue
    if baseline_mtimes is not None and rel in baseline_mtimes:
      if abs(baseline_mtimes[rel] - p.stat().st_mtime) < 1e-3:
        continue
    if any(pat in p.name for pat in STRAY_PATTERNS):
      findings.append(GateFinding("WARN", rel, "STRAY_FILE", "Temporary/lock file in workspace"))
      continue
    audited.append(rel)
    if p.stat().st_size == 0:
      findings.append(GateFinding("CRITICAL", rel, "EMPTY_FILE", "0-byte deliverable file"))
      continue
    ext = p.suffix.lower()
    if ext == ".xlsx":
      findings.extend(check_xlsx(p))
    elif ext == ".docx":
      findings.extend(check_docx(p))
    elif ext == ".pdf":
      findings.extend(check_pdf(p))
    elif ext == ".ifc":
      findings.extend(check_ifc(p))
    elif ext == ".dxf":
      findings.extend(check_dxf(p))
    elif ext == ".json":
      findings.extend(check_json(p))
    elif ext == ".csv":
      findings.extend(check_csv(p))
    elif ext in (".md", ".txt", ".yaml", ".yml"):
      findings.extend(check_text(p))

  crit = [f for f in findings if f.severity in ("CRITICAL", "MAJOR")]
  return {
      "ok": len(crit) == 0,
      "audited_count": len(audited),
      "audited": audited[:100],
      "findings": [asdict(f) for f in findings[:50]],
  }


def ple_eq1_score(p_frac: float, hard_gates_ok: bool, o_prime: float) -> float:
  p = max(0.0, min(1.0, p_frac))
  o = max(0.0, min(1.0, o_prime))
  g = 1.0 if hard_gates_ok else 0.0
  return 0.4 * p + 0.6 * g * o



def check_dxf(path: pathlib.Path) -> list[GateFinding]:
  findings: list[GateFinding] = []
  try:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if "SECTION" not in text or "EOF" not in text:
      findings.append(GateFinding("CRITICAL", str(path), "CORRUPT_DXF", "DXF missing SECTION or EOF"))
  except Exception as exc:
    findings.append(GateFinding("CRITICAL", str(path), "UNREADABLE_DXF", f"{exc}"))
  return findings

if __name__ == "__main__":
  import sys
  mode = sys.argv[1] if len(sys.argv) > 1 else "audit"
  target = sys.argv[2] if len(sys.argv) > 2 else "."
  if mode == "snapshot":
    print(json.dumps(snapshot_mtimes(target)))
  else:
    base = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    print(json.dumps(audit_workspace(target, base)))
