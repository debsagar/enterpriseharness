"""Temporally pure, role-scoped observable lake reader, uniform sandbox exporter,
citation provenance verifier, and leak auditor for EnterpriseHarness.

Guarantees:
- Reads ONLY ``observable/lake/manifests/{as_of}.json`` and ``observable/lake/delta/*.parquet``
  via DuckDB (never reads ``private/`` or ``trace.jsonl``).
- Enforces uniform 43-file directory structure with 0-byte stub JSONLs across all 9 app folders
  so directory listings (``rg --files``) never leak role-blindness.
- Writes opaque ``README.md`` headers with zero family names, record counts, or hints.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

DEFAULT_RUN_DIR = Path("/data/runs/2026-12-08/live-180d-codex")

STANDARD_APP_DIRS: tuple[str, ...] = (
    "erp",
    "mes",
    "qms",
    "plm",
    "mail",
    "matrix",
    "calendar",
    "tickets",
    "master",
)

STANDARD_APP_ENTITIES: dict[str, tuple[str, ...]] = {
    "calendar": ("Calendar Event",),
    "erp": (
        "BOM",
        "Bank Transaction",
        "Batch",
        "Customer",
        "Delivery Note",
        "Employee",
        "GL Entry",
        "Item",
        "Journal Entry",
        "Payment Entry",
        "Purchase Invoice",
        "Purchase Order",
        "Purchase Receipt",
        "Sales Invoice",
        "Sales Order",
        "Serial and Batch Bundle",
        "Stock Entry",
        "Stock Ledger Entry",
        "Supplier",
        "Supplier Quotation",
        "ToDo",
        "Warehouse",
        "Work Order",
    ),
    "mail": ("Mail Message",),
    "master": ("Directory Account",),
    "matrix": ("Matrix Message",),
    "mes": (
        "MES BOM",
        "MES Manufacturing Order",
        "mrp.production",
        "mrp.workcenter.productivity",
        "stock.move",
    ),
    "plm": ("InvenTree BOM", "InvenTree Publication"),
    "qms": (
        "Non Conformance",
        "Norvale Dispatch Lease",
        "Norvale QMS Disposition",
        "QMS Sample Reference",
        "Quality Action",
        "Quality Inspection",
        "Quality Inspection Workflow",
    ),
    "tickets": ("Gitea Comment", "Gitea Issue"),
}

ALL_STANDARD_ENTITIES: set[str] = {ent for ents in STANDARD_APP_ENTITIES.values() for ent in ents}

ROLE_EMAILS: dict[str, set[str]] = {
    "BUYER": {"priya.nair@norvale.test", "hannah.lindner@norvale.test", "buyer@norvale.test"},
    "SC_MGR": {"vikram.desai@norvale.test", "scm_mgr@norvale.test"},
    "PLANNER": {"wei.chen@norvale.test", "planner@norvale.test"},
    "QA_MGR": {"aisha.bello@norvale.test", "qa@norvale.test"},
    "PROC_ENG": {"marco.ruiz@norvale.test", "proc_eng@norvale.test"},
    "PLANT_MGR": {"tomas.lindqvist@norvale.test", "plant_mgr@norvale.test"},
    "SALES": {"emma.clarke@norvale.test", "lucas.meyer@norvale.test", "sales@norvale.test"},
    "CFO": {"claire.moreau@norvale.test", "finance@norvale.test"},
}

ROLE_ALLOWED_ENTITIES: dict[str, set[str]] = {
    "CFO": {
        "Sales Invoice",
        "Purchase Invoice",
        "Payment Entry",
        "Bank Transaction",
        "GL Entry",
        "Journal Entry",
        "Sales Order",
        "Purchase Order",
        "Customer",
        "Supplier",
        "Item",
        "Employee",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "SALES": {
        "Sales Order",
        "Customer",
        "Delivery Note",
        "Sales Invoice",
        "Item",
        "Directory Account",
        "Calendar Event",
    },
    "BUYER": {
        "Purchase Order",
        "Supplier",
        "Supplier Quotation",
        "Purchase Receipt",
        "Item",
        "Stock Ledger Entry",
        "Stock Entry",
        "Batch",
        "Warehouse",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "SC_MGR": {
        "Purchase Order",
        "Supplier",
        "Supplier Quotation",
        "Purchase Receipt",
        "Sales Order",
        "Delivery Note",
        "Item",
        "Stock Ledger Entry",
        "Stock Entry",
        "Batch",
        "Warehouse",
        "Work Order",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "PLANNER": {
        "Work Order",
        "MES Manufacturing Order",
        "mrp.production",
        "mrp.workcenter.productivity",
        "stock.move",
        "MES BOM",
        "BOM",
        "Item",
        "Stock Ledger Entry",
        "Stock Entry",
        "Batch",
        "Serial and Batch Bundle",
        "Warehouse",
        "Sales Order",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "QA_MGR": {
        "Non Conformance",
        "Quality Inspection",
        "Quality Inspection Workflow",
        "Quality Action",
        "QMS Sample Reference",
        "Norvale QMS Disposition",
        "Norvale Dispatch Lease",
        "Batch",
        "Serial and Batch Bundle",
        "Item",
        "Work Order",
        "Delivery Note",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "PROC_ENG": {
        "InvenTree Publication",
        "InvenTree BOM",
        "BOM",
        "MES BOM",
        "Item",
        "Non Conformance",
        "Quality Inspection",
        "Quality Action",
        "MES Manufacturing Order",
        "Work Order",
        "Gitea Issue",
        "Gitea Comment",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "PLANT_MGR": {
        "Work Order",
        "MES Manufacturing Order",
        "mrp.production",
        "mrp.workcenter.productivity",
        "stock.move",
        "Non Conformance",
        "Quality Inspection",
        "Quality Action",
        "Norvale QMS Disposition",
        "Gitea Issue",
        "Gitea Comment",
        "Item",
        "Batch",
        "Warehouse",
        "Employee",
        "ToDo",
        "Directory Account",
        "Calendar Event",
    },
    "ALL": set(ALL_STANDARD_ENTITIES),
}

FORBIDDEN_LEAK_TERMS: tuple[str, ...] = (
    "approve",
    "reject",
    "chase",
    "await",
    "unans",
    "ctrl",
    "blind",
    "flip",
    "Purchase Order",
    "Stock Entry",
    "Non Conformance",
    "Quality Inspection",
    "Delivery Note",
    "Sales Invoice",
    "Purchase Receipt",
    "Stock Ledger Entry",
    "Rule:",
)

_SINGLE_WORD_LEAK_TERMS: tuple[str, ...] = (
    "approve",
    "reject",
    "chase",
    "await",
    "unans",
    "ctrl",
    "blind",
    "flip",
)

_PHRASE_LEAK_TERMS: tuple[str, ...] = (
    "Purchase Order",
    "Stock Entry",
    "Non Conformance",
    "Quality Inspection",
    "Delivery Note",
    "Sales Invoice",
    "Purchase Receipt",
    "Stock Ledger Entry",
    "Rule:",
)


def safe_entity_filename(entity: str) -> str:
    """Convert an entity name to a canonical JSONL filename."""
    return entity.replace(" ", "_").replace("/", "_") + ".jsonl"


@dataclass(frozen=True)
class ObservableRecord:
    source: str
    source_kind: str
    entity: str
    native_id: str
    content_hash: str
    business_date: str
    payload: dict[str, Any]

    @property
    def canonical_id(self) -> str:
        return f"{self.entity}/{self.native_id}"


def classify_source(source_name: str) -> str:
    for suffix in ("erp", "qms", "plm", "mail", "matrix", "calendar", "tickets", "master"):
        if source_name.endswith(f"-{suffix}"):
            return suffix
    if "mes" in source_name.lower():
        return "mes"
    return "other"


def _record_visible_to_role(rec: ObservableRecord, role: str) -> bool:
    if role == "ALL":
        return True
    if role not in ROLE_ALLOWED_ENTITIES:
        raise ValueError(f"Unknown role {role!r}; expected one of {sorted(ROLE_ALLOWED_ENTITIES)}")
    emails = ROLE_EMAILS.get(role, set())
    if rec.source_kind == "mail":
        sender = str(rec.payload.get("sender", "")).lower()
        recipients = str(rec.payload.get("recipients", "")).lower()
        return any(e in sender or e in recipients for e in emails)
    if rec.source_kind == "matrix":
        if role in {"SALES", "BUYER", "CFO"}:
            body = str(rec.payload.get("body", "")).lower()
            if role == "SALES":
                return "sal-ord" in body or "customer" in body
            if role == "BUYER":
                return "pur-ord" in body or "supplier" in body
            return "invoice" in body or "payment" in body or "acc-" in body
        return True
    return rec.entity in ROLE_ALLOWED_ENTITIES[role]


class ObservableLakeView:
    """Read-only observable lake snapshot loader and uniform sandbox exporter."""

    def __init__(self, run_dir: Path | str = DEFAULT_RUN_DIR) -> None:
        self.run_dir = Path(run_dir)
        self.lake_dir = self.run_dir / "observable" / "lake"
        self.manifests_dir = self.lake_dir / "manifests"
        self.delta_glob = str(self.lake_dir / "delta" / "*.parquet")
        self._con = duckdb.connect()
        self._cache: dict[str, list[ObservableRecord]] = {}

    def available_dates(self) -> list[str]:
        return sorted(p.stem for p in self.manifests_dir.glob("*.json"))

    def load_snapshot(self, as_of: str, role: str = "ALL") -> list[ObservableRecord]:
        if role not in ROLE_ALLOWED_ENTITIES:
            raise ValueError(f"Unknown role {role!r}; expected one of {sorted(ROLE_ALLOWED_ENTITIES)}")
        if as_of not in self._cache:
            manifest_path = self.manifests_dir / f"{as_of}.json"
            if not manifest_path.exists():
                raise FileNotFoundError(f"No manifest for {as_of}: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            wanted: dict[tuple[str, str, str], str] = {}
            for src, entities in manifest["sources"].items():
                for ent, info in entities.items():
                    for nid, chash in info.get("records", {}).items():
                        wanted[(src, ent, str(nid))] = chash

            rows = self._con.execute(
                f"""
                SELECT source, entity, native_id, content_hash, business_date, payload
                FROM read_parquet('{self.delta_glob}')
                WHERE business_date <= ?
                """,
                [as_of],
            ).fetchall()

            pinned: dict[tuple[str, str, str], ObservableRecord] = {}
            for src, ent, nid, chash, bdate, payload_str in rows:
                key = (src, ent, str(nid))
                if wanted.get(key) == chash and key not in pinned:
                    pinned[key] = ObservableRecord(
                        source=src,
                        source_kind=classify_source(src),
                        entity=ent,
                        native_id=str(nid),
                        content_hash=chash,
                        business_date=str(bdate),
                        payload=json.loads(payload_str),
                    )
            self._cache[as_of] = list(pinned.values())

        if role == "ALL":
            return list(self._cache[as_of])
        return [r for r in self._cache[as_of] if _record_visible_to_role(r, role)]

    def export_sandbox(
        self,
        sandbox_dir: Path | str,
        as_of: str,
        role: str = "ALL",
        *,
        task_id: str | None = None,
    ) -> dict[str, int]:
        """Materialize a uniform, opaque observable-only workspace for a task."""
        sandbox_path = Path(sandbox_dir)
        if sandbox_path.exists():
            shutil.rmtree(sandbox_path)
        sandbox_path.mkdir(parents=True, exist_ok=True)

        recs = self.load_snapshot(as_of=as_of, role=role)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in recs:
            grouped[(rec.source_kind, rec.entity)].append(
                {
                    "canonical_id": rec.canonical_id,
                    "source": rec.source_kind,
                    "entity": rec.entity,
                    "native_id": rec.native_id,
                    "business_date": rec.business_date,
                    "payload": rec.payload,
                }
            )

        counts: dict[str, int] = {}

        # Always create all 9 top-level app folders and all 43 standard entity JSONL files
        # (0-byte stubs when 0 rows are visible) to prevent missing-file giveaways.
        for src_kind in STANDARD_APP_DIRS:
            out_dir = sandbox_path / src_kind
            out_dir.mkdir(parents=True, exist_ok=True)
            for ent in STANDARD_APP_ENTITIES.get(src_kind, ()):
                rows = grouped.pop((src_kind, ent), [])
                rows.sort(key=lambda x: (x["business_date"], x["native_id"]))
                filename = safe_entity_filename(ent)
                out_file = out_dir / filename
                if rows:
                    out_file.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
                else:
                    out_file.write_text("", encoding="utf-8")
                counts[f"{src_kind}/{filename}"] = len(rows)

        # Write any non-standard entities present in the snapshot.
        for (src_kind, ent), rows in sorted(grouped.items()):
            rows.sort(key=lambda x: (x["business_date"], x["native_id"]))
            out_dir = sandbox_path / src_kind
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = safe_entity_filename(ent)
            out_file = out_dir / filename
            out_file.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            counts[f"{src_kind}/{filename}"] = len(rows)

        opaque_id = task_id or sandbox_path.name
        readme = (
            f"Task ID: {opaque_id}\n"
            f"Role: {role}\n"
            f"Cutoff Date: {as_of}\n\n"
            "Workspace layout:\n"
            "- Subdirectories (`erp/`, `mes/`, `qms/`, `plm/`, `mail/`, `matrix/`, "
            "`calendar/`, `tickets/`, `master/`) hold newline-delimited JSON (`.jsonl`) files.\n"
            "- Each non-empty line is a JSON object with keys `canonical_id`, `source`, "
            "`entity`, `native_id`, `business_date`, and `payload`.\n"
            "- Files with zero visible entries for this role and cutoff are present as empty files.\n"
        )
        (sandbox_path / "README.md").write_text(readme, encoding="utf-8")
        return counts


def verify_citations(citations: list[str], sandbox_dir: Path | str) -> dict[str, Any]:
    """Verify agent citations against canonical_id and native_id in non-empty sandbox JSONLs."""
    sandbox_path = Path(sandbox_dir)
    id_to_file: dict[str, str] = {}

    for jsonl_file in sorted(sandbox_path.rglob("*.jsonl")):
        if jsonl_file.stat().st_size == 0:
            continue
        rel_path = jsonl_file.relative_to(sandbox_path).as_posix()
        with jsonl_file.open(encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                canonical_id = record.get("canonical_id")
                native_id = record.get("native_id")
                if canonical_id is not None:
                    id_to_file[str(canonical_id)] = rel_path
                if native_id is not None:
                    id_to_file.setdefault(str(native_id), rel_path)

    valid: list[str] = []
    invalid: list[str] = []
    matched_files: dict[str, str] = {}

    for raw_citation in citations:
        citation = str(raw_citation).strip()
        if citation and citation in id_to_file:
            valid.append(citation)
            matched_files[citation] = id_to_file[citation]
        else:
            invalid.append(citation)

    total = len(citations)
    precision = (len(valid) / total) if total > 0 else 0.0
    return {
        "total": total,
        "valid_count": len(valid),
        "invalid_count": len(invalid),
        "valid": valid,
        "invalid": invalid,
        "precision": precision,
        "all_valid": len(invalid) == 0,
        "matched_files": matched_files,
    }


def _find_leaks_in_text(text: str, *, strict_substring: bool = False) -> list[str]:
    found: list[str] = []
    lowered = text.lower()
    for term in _PHRASE_LEAK_TERMS:
        if term.lower() in lowered:
            found.append(term)
    for term in _SINGLE_WORD_LEAK_TERMS:
        if strict_substring:
            if term.lower() in lowered:
                found.append(term)
        else:
            if re.search(rf"(?i)(?<![a-z]){re.escape(term)}", text):
                found.append(term)
    return found


def leak_audit(tasks: list[dict[str, Any]], sandboxes_root: Path | str) -> list[str]:
    """Audit task IDs, prompt text, and sandbox README.md files for forbidden leak terms.

    Returns a list of violation descriptions (empty list means audit passed).
    """
    root = Path(sandboxes_root)
    violations: list[str] = []
    audited_readmes: set[Path] = set()

    for idx, task in enumerate(tasks):
        task_id = str(task.get("task_id", f"<task-{idx}>"))

        for term in _find_leaks_in_text(task_id, strict_substring=True):
            violations.append(f"task_id {task_id!r} leaks forbidden term {term!r}")

        for field_name in ("prompt", "question", "instructions"):
            text = task.get(field_name)
            if isinstance(text, str) and text:
                for term in _find_leaks_in_text(text, strict_substring=False):
                    violations.append(f"{task_id}.{field_name} leaks forbidden term {term!r}")

        readme_path = root / task_id / "README.md"
        if readme_path.exists():
            audited_readmes.add(readme_path.resolve())
            readme_text = readme_path.read_text(encoding="utf-8")
            for term in _find_leaks_in_text(readme_text, strict_substring=False):
                violations.append(f"{readme_path} leaks forbidden term {term!r}")

    if root.exists():
        for readme_path in sorted(root.glob("*/README.md")):
            resolved = readme_path.resolve()
            if resolved in audited_readmes:
                continue
            readme_text = readme_path.read_text(encoding="utf-8")
            for term in _find_leaks_in_text(readme_text, strict_substring=False):
                violations.append(f"{readme_path} leaks forbidden term {term!r}")

    return violations
