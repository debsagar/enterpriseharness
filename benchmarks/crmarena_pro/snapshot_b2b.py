"""Snapshot the live Salesforce CRMArena-Pro B2B evaluation org locally.

Downloads ``b2b_schema.json`` and ``tasks_b2b.json`` from Hugging Face,
queries all 27 Salesforce objects read-only using credentials supplied via
environment variables (``SF_B2B_USERNAME``, ``SF_B2B_PASSWORD``,
``SF_B2B_TOKEN``), and saves:
- ``<out_dir>/raw/{b2b_schema.json,tasks_b2b.json}``
- ``<out_dir>/snapshot/crm/<Object>.jsonl`` (OCEL 2.0 KG compatible)
- ``<out_dir>/snapshot/crmarena_b2b.sqlite`` (read-only indexed SQLite DB)
- ``benchmarks/crmarena_pro/tasks_b2b_stratified_44.json`` (2 tasks x 22 types)

Usage:
    SF_B2B_USERNAME=... SF_B2B_PASSWORD=... SF_B2B_TOKEN=... \
      uv run --with simple-salesforce python3 benchmarks/crmarena_pro/snapshot_b2b.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from simple_salesforce import Salesforce

HF_BASE = "https://huggingface.co/datasets/Salesforce/CRMArenaPro/resolve/main"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "external_benchmarks/crmarena_pro"
REPO_BENCH_DIR = Path(__file__).resolve().parent

_DATE_FIELD_ORDER = (
    "CreatedDate",
    "MessageDate",
    "ActivityDate",
    "LastModifiedDate",
    "SystemModstamp",
)

_INDEX_CANDIDATES = (
    "Id",
    "AccountId",
    "ContactId",
    "CaseId",
    "LeadId",
    "OpportunityId",
    "WhoId",
    "WhatId",
    "OwnerId",
    "ParentId",
    "Product2Id",
    "QuoteId",
    "OrderId",
    "RelatedRecordId",
    "RelatedToId",
    "Pricebook2Id",
    "PricebookEntryId",
    "ContractId",
)


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest)
    return dest


def _extract_date_str(rec: dict[str, Any]) -> str:
    for k in _DATE_FIELD_ORDER:
        v = rec.get(k)
        if isinstance(v, str) and len(v) >= 10 and v[4] == "-" and v[7] == "-":
            return v[:10]
    return "2025-01-01"


def _sql_value(val: Any) -> str | int | float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float, str)):
        return val
    return json.dumps(val, ensure_ascii=False)


def _sqlite_col_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "TEXT"
    if all(isinstance(v, bool) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "REAL"
    return "TEXT"


def _query_object_records(
    sf: Salesforce, obj_name: str, schema_fields: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    # Always try describe first to guarantee valid queryable scalar/reference fields
    sf_obj = getattr(sf, obj_name)
    try:
        desc = sf_obj.describe()
        queryable = {
            f["name"]
            for f in desc.get("fields", [])
            if f.get("type") not in ("address", "location", "base64")
        }
    except Exception:
        queryable = set(schema_fields)

    fields = [f for f in schema_fields if f in queryable]
    if "Id" in queryable and "Id" not in fields:
        fields.insert(0, "Id")
    # Ensure common timestamp/FK fields are captured even if omitted from b2b_schema.json
    for extra in (*_DATE_FIELD_ORDER, *_INDEX_CANDIDATES, "Name", "Subject", "Title", "Status"):
        if extra in queryable and extra not in fields:
            fields.append(extra)
    # Deduplicate preserving order
    fields = list(dict.fromkeys(fields))

    if not fields:
        fields = ["Id"]

    soql = f"SELECT {', '.join(fields)} FROM {obj_name}"
    try:
        res = sf.query_all(soql)
    except Exception:
        # Fallback: query schema fields only with describe intersection
        fallback_fields = [f for f in schema_fields if f in queryable] or ["Id"]
        fallback_fields = list(dict.fromkeys(fallback_fields))
        fields = fallback_fields
        res = sf.query_all(f"SELECT {', '.join(fields)} FROM {obj_name}")

    records: list[dict[str, Any]] = []
    for raw in res.get("records", []):
        cleaned = {k: v for k, v in raw.items() if k != "attributes"}
        records.append(cleaned)
    return records, fields


def _build_stratified_44(
    tasks_path: Path, out_path: Path, *, seed: int = 42, per_type: int = 2
) -> list[dict[str, Any]]:
    all_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in all_tasks:
        by_type[str(t["task"])].append(t)

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for task_type in sorted(by_type.keys()):
        pool = sorted(by_type[task_type], key=lambda x: int(x.get("idx", 0)))
        picks = rng.sample(pool, min(per_type, len(pool)))
        picks.sort(key=lambda x: int(x.get("idx", 0)))
        for p in picks:
            sampled.append(p)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sampled, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sampled


def main() -> None:
    ap = argparse.ArgumentParser(description="Snapshot live CRMArena-Pro B2B Salesforce org locally.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-type", type=int, default=2)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    raw_dir = out_dir / "raw"
    snap_dir = out_dir / "snapshot"
    crm_jsonl_dir = snap_dir / "crm"
    sqlite_path = snap_dir / "crmarena_b2b.sqlite"
    crm_jsonl_dir.mkdir(parents=True, exist_ok=True)

    schema_path = _download_if_missing(f"{HF_BASE}/b2b_schema.json", raw_dir / "b2b_schema.json")
    tasks_path = _download_if_missing(f"{HF_BASE}/tasks_b2b.json", raw_dir / "tasks_b2b.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    username = os.environ.get("SF_B2B_USERNAME", "").strip()
    password = os.environ.get("SF_B2B_PASSWORD", "").strip()
    token = os.environ.get("SF_B2B_TOKEN", "").strip()
    if not (username and password and token):
        raise RuntimeError("Missing SF_B2B_USERNAME / SF_B2B_PASSWORD / SF_B2B_TOKEN env vars.")

    sf = Salesforce(username=username, password=password, security_token=token)

    tmp_sqlite = sqlite_path.with_suffix(".sqlite.tmp")
    if tmp_sqlite.exists():
        tmp_sqlite.unlink()

    conn = sqlite3.connect(str(tmp_sqlite))
    cur = conn.cursor()

    total_rows = 0
    summary_counts: dict[str, int] = {}

    for entry in schema:
        obj_name = str(entry["object"])
        schema_fields = list((entry.get("fields") or {}).keys())
        records, fields = _query_object_records(sf, obj_name, schema_fields)
        summary_counts[obj_name] = len(records)
        total_rows += len(records)

        # 1. Write OCEL-compatible JSONL
        jsonl_path = crm_jsonl_dir / f"{obj_name}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for idx, rec in enumerate(records):
                rec_id = str(rec.get("Id") or f"{obj_name}:{idx}")
                out_rec = {
                    "canonical_id": f"{obj_name}/{rec_id}",
                    "native_id": rec_id,
                    "business_date": _extract_date_str(rec),
                    "payload": rec,
                }
                fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

        # 2. Write SQLite table
        cols = list(dict.fromkeys([*fields, *(k for r in records[:50] for k in r.keys())]))
        if not cols:
            cols = ["Id"]
        col_defs = []
        for col in cols:
            sample_vals = [r.get(col) for r in records[:200]]
            ctype = _sqlite_col_type(sample_vals)
            col_defs.append(f'"{col}" {ctype}')
        cur.execute(f'CREATE TABLE "{obj_name}" ({", ".join(col_defs)})')

        if records:
            placeholders = ", ".join("?" for _ in cols)
            col_list = ", ".join(f'"{c}"' for c in cols)
            rows_to_insert = [tuple(_sql_value(r.get(c)) for c in cols) for r in records]
            cur.executemany(
                f'INSERT INTO "{obj_name}" ({col_list}) VALUES ({placeholders})',
                rows_to_insert,
            )

        for idx_col in _INDEX_CANDIDATES:
            if idx_col in cols:
                cur.execute(f'CREATE INDEX "idx_{obj_name}_{idx_col}" ON "{obj_name}" ("{idx_col}")')

        print(f"  {obj_name:32s} {len(records):6d} rows ({len(cols):2d} cols)")

    conn.commit()
    conn.close()
    tmp_sqlite.replace(sqlite_path)

    manifest = {
        "total_objects": len(summary_counts),
        "total_rows": total_rows,
        "sqlite_path": str(sqlite_path),
        "jsonl_dir": str(crm_jsonl_dir),
        "counts": summary_counts,
    }
    (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 3. Build deterministic stratified 44-task B2B split (committed in repo)
    strat_path = REPO_BENCH_DIR / "tasks_b2b_stratified_44.json"
    sampled = _build_stratified_44(tasks_path, strat_path, seed=args.seed, per_type=args.per_type)
    print(f"\nSnapshot complete: {total_rows} rows across {len(summary_counts)} objects.")
    print(f"SQLite size: {sqlite_path.stat().st_size / 1e6:.2f} MB")
    print(
        f"Saved {len(sampled)} stratified tasks across {len({t['task'] for t in sampled})} task types -> {strat_path}"
    )


if __name__ == "__main__":
    main()
