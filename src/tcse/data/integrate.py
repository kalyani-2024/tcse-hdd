"""Data integration to a common schema (report Sections III and IV-C1).

Output per dataset: ``<interim>/<dataset>.parquet`` with one row per
(drive, day) of the selected drive models, sorted by (serial, date):

    serial, model, date, fail_date, smart_<id>_raw, smart_<id>_normalized

for every attribute id in ``cfg.attributes`` (all-NULL when a dataset does not
report it; the cleaning step drops such columns). Values are 32-bit floats.
``fail_date`` is the drive's failure day, NULL if it never fails in the period.

Backblaze: DuckDB scans the daily CSVs (union_by_name, values TRY_CAST), keeps
the configured models and de-duplicates (serial, date). Failure day = first
day with failure = 1.
SMART-Z: the long-format parameter log is filtered to the selected drives and
attribute ids and pivoted month by month to one row per drive-day, then joined
to the drive model (base log) and the offline list. Failure day = lastlogtime
in offline_hdsmart.csv. Models: the ``n_models`` most populous of
``disk_type`` by drive count (SAS drives report SCSI ids, not ATA SMART ids).

Pooling rule (report Section III-A): if either model has fewer than
``pooling.min_failed_train_drives`` failed drives in the training split, the
models form one pooled subset with drive-model indicator features.
"""
from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

from tcse.data import download
from tcse.utils import DataMissingError, get_logger, load_json, log_event, p, save_json, smart_col

log = get_logger()


def interim_path(cfg: dict, dataset: str) -> Path:
    return p(cfg, "interim") / f"{dataset}.parquet"


def drives_summary_path(cfg: dict, dataset: str) -> Path:
    return p(cfg, "interim") / f"{dataset}_summary.json"


def _sql_list(xs) -> str:
    return ", ".join("'" + str(x).replace("'", "''") + "'" for x in xs)


def _value_cols(cfg) -> list[str]:
    return [smart_col(a, k) for a in cfg["attributes"] for k in ("raw", "normalized")]


# ------------------------------------------------------------------ summary + pooling
def _summarise(cfg, con, dataset: str, models: list[str]) -> dict:
    src = interim_path(cfg, dataset).as_posix()
    rows = con.execute(f"""
        SELECT model, count(DISTINCT serial) AS drives,
               count(DISTINCT CASE WHEN fail_date IS NOT NULL THEN serial END) AS failures,
               count(*) AS drive_days, min(date)::VARCHAR AS start, max(date)::VARCHAR AS "end"
        FROM read_parquet('{src}') GROUP BY model ORDER BY model""").fetchall()
    per = {r[0]: {"drives": int(r[1]), "failures": int(r[2]), "drive_days": int(r[3]),
                  "start": r[4], "end": r[5]} for r in rows}
    frac = cfg["split"]["train"]
    # failed drives per model that the stratified 70/15/15 drive split puts in training
    train_failed = {m: int(math.ceil(frac * v["failures"])) for m, v in per.items()}
    pooled = min(train_failed.values()) < cfg["pooling"]["min_failed_train_drives"]
    return {"dataset": dataset, "raw_rows": int(sum(v["drive_days"] for v in per.values())),
            "models": per, "selected_models": models, "train_failed_drives": train_failed, "pooled": pooled}


def _finish(cfg, con, dataset: str, models: list[str]) -> dict:
    summ = _summarise(cfg, con, dataset, models)
    exp = cfg[dataset].get("expected") or {}
    tol = cfg.get("mismatch_tolerance", cfg[dataset].get("mismatch_tolerance", 0.25))
    for m, e in exp.items():
        got = summ["models"].get(m)
        if got is None:
            log.warning("expected model %s not found", m)
            continue
        for k in ("drives", "failures"):
            if abs(got[k] - e[k]) > tol * e[k]:
                log.warning("%s %s: %d differs from the report's %d by more than %.0f%%", m, k, got[k], e[k], 100 * tol)
    save_json(summ, drives_summary_path(cfg, dataset))
    log_event(cfg, "integrate", dataset=dataset,
              summary={k: summ[k] for k in ("dataset", "raw_rows", "models", "train_failed_drives", "pooled")})
    log.info("%s integrated: %s", dataset, summ)
    return summ


def subsets(cfg: dict, dataset: str) -> list[dict]:
    """Modelling subsets of a dataset: one pooled subset (name = dataset) or one per model."""
    path = drives_summary_path(cfg, dataset)
    if not path.exists():
        raise DataMissingError(f"{path} missing; run --stage integrate --dataset {dataset}")
    summ = load_json(path)
    models = sorted(summ["models"])
    if summ["pooled"]:
        return [{"name": dataset, "dataset": dataset, "models": models}]
    short = cfg[dataset].get("short_names") or {}
    return [{"name": f"{dataset}_{short.get(m) or re.sub(r'[^a-z0-9]+', '_', m.lower()).strip('_')}",
             "dataset": dataset, "models": [m]} for m in models]


# ------------------------------------------------------------------ Backblaze
def integrate_backblaze(cfg: dict, con) -> dict:
    download.verify_raw(cfg, "backblaze")
    files = download.backblaze_csvs(cfg)
    c = cfg["backblaze"]
    models = list(c["models"])
    out = interim_path(cfg, "backblaze")
    out.parent.mkdir(parents=True, exist_ok=True)
    vals = ",\n".join(f"TRY_CAST({v} AS FLOAT) AS {v}" for v in _value_cols(cfg))
    log.info("backblaze: scanning %d daily files", len(files))
    # One daily file at a time keeps memory bounded (all 181 at once exceeds a
    # 2 GB DuckDB limit). union_by_name: a column missing from a file reads as NULL.
    con.execute("DROP TABLE IF EXISTS bb")
    for i, f in enumerate(files):
        sel = f"""
            SELECT serial_number AS serial, model, TRY_CAST(date AS DATE) AS date,
                   coalesce(TRY_CAST(failure AS INTEGER), 0) AS failure,
                   {vals}
            FROM read_csv(['{f.as_posix()}'], union_by_name=true, all_varchar=true, header=true)
            WHERE model IN ({_sql_list(models)})
              AND TRY_CAST(date AS DATE) BETWEEN DATE '{c['period_start']}' AND DATE '{c['period_end']}'"""
        con.execute(("CREATE TEMP TABLE bb AS " if i == 0 else "INSERT INTO bb ") + sel)
        if (i + 1) % 30 == 0:
            log.info("  %d / %d files", i + 1, len(files))
    n_sel = con.execute("SELECT count(*) FROM bb").fetchone()[0]
    con.execute("""
        CREATE OR REPLACE TEMP TABLE bb_fail AS
        SELECT serial, min(date) AS fail_date FROM bb WHERE failure = 1 GROUP BY serial
    """)
    con.execute(f"""
        COPY (
            SELECT b.serial, b.model, b.date, f.fail_date, {', '.join('b.' + v for v in _value_cols(cfg))}
            FROM (SELECT * FROM bb
                  QUALIFY row_number() OVER (PARTITION BY serial, date ORDER BY failure DESC, model) = 1) b
            LEFT JOIN bb_fail f USING (serial)
            ORDER BY b.serial, b.date
        ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n_out = con.execute(f"SELECT count(*) FROM read_parquet('{out.as_posix()}')").fetchone()[0]
    log.info("backblaze: %d rows of the selected models, %d after de-duplication", n_sel, n_out)
    con.execute("DROP TABLE bb; DROP TABLE bb_fail")
    return _finish(cfg, con, "backblaze", sorted(models))


# ------------------------------------------------------------------ SMART-Z
def _ymd(expr: str) -> str:
    """YYYYMMDD stored as float/int/string -> DATE."""
    return f"strptime(CAST(CAST(TRY_CAST({expr} AS DOUBLE) AS BIGINT) AS VARCHAR), '%Y%m%d')::DATE"


def smartz_models(cfg: dict, con) -> list[str]:
    c = cfg["smartz"]
    if c.get("models"):
        return list(c["models"])
    base = (p(cfg, "raw_smartz") / c["files"]["base"]["name"]).as_posix()
    rows = con.execute(f"""
        SELECT Model, count(DISTINCT keyHDid) AS n FROM read_csv('{base}', header=true, all_varchar=true)
        WHERE Type = '{c['disk_type']}' GROUP BY Model ORDER BY n DESC, Model LIMIT {int(c['n_models'])}
    """).fetchall()
    log.info("smartz: most populous %s models: %s", c["disk_type"], rows)
    return [r[0] for r in rows]


def integrate_smartz(cfg: dict, con) -> dict:
    download.verify_raw(cfg, "smartz")
    c = cfg["smartz"]
    raw = p(cfg, "raw_smartz")
    base = (raw / c["files"]["base"]["name"]).as_posix()
    offline = (raw / c["files"]["offline"]["name"]).as_posix()
    models = smartz_models(cfg, con)
    out = interim_path(cfg, "smartz")
    out.parent.mkdir(parents=True, exist_ok=True)
    start, end = c["period_start"], c["period_end"]

    # drive -> model for the selected models (base log)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE sz_drives AS
        SELECT keyHDid AS serial, min(Model) AS model
        FROM read_csv('{base}', header=true, all_varchar=true)
        WHERE Type = '{c['disk_type']}' AND Model IN ({_sql_list(models)})
        GROUP BY keyHDid
    """)
    # failure day per drive (offline list); a drive listed twice takes its first offline day
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE sz_fail AS
        SELECT hdid AS serial, min({_ymd('lastlogtime')}) AS fail_date
        FROM read_csv('{offline}', header=true, all_varchar=true)
        GROUP BY hdid
    """)
    attrs = cfg["attributes"]
    sid = "TRY_CAST(l.SMART_ID AS INTEGER)"
    piv = ",\n".join(
        f"max(CASE WHEN {sid} = {a} THEN TRY_CAST(l.rawvalue AS DOUBLE) END)::FLOAT AS {smart_col(a, 'raw')},\n"
        f"max(CASE WHEN {sid} = {a} THEN TRY_CAST(l.value AS DOUBLE) END)::FLOAT AS {smart_col(a, 'normalized')}"
        for a in attrs)
    parts_dir = p(cfg, "interim") / "smartz_parts"
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True)
    files = sorted(download.smartz_param_dir(cfg).glob("*.csv"))
    if not files:
        raise DataMissingError("SMART-Z parameter files missing; run --stage download --dataset smartz")
    for i, f in enumerate(files):
        log.info("smartz: pivoting %s (%d/%d)", f.name, i + 1, len(files))
        con.execute(f"""
            COPY (
                SELECT l.keyHDid AS serial, {_ymd('l.keyScanTime')} AS date,
                       {piv}
                FROM read_csv('{f.as_posix()}', header=true, all_varchar=true) l
                SEMI JOIN sz_drives d ON l.keyHDid = d.serial
                WHERE {sid} IN ({', '.join(map(str, attrs))})
                GROUP BY ALL
            ) TO '{(parts_dir / f'part{i:02d}.parquet').as_posix()}' (FORMAT parquet)
        """)
    vals = ", ".join(f"p.{v}" for v in _value_cols(cfg))
    con.execute(f"""
        COPY (
            SELECT p.serial, d.model, p.date, f.fail_date, {vals}
            FROM read_parquet('{parts_dir.as_posix()}/*.parquet') p
            JOIN sz_drives d USING (serial)
            LEFT JOIN sz_fail f USING (serial)
            WHERE p.date BETWEEN DATE '{start}' AND DATE '{end}'
            ORDER BY p.serial, p.date
        ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    con.execute("DROP TABLE sz_drives; DROP TABLE sz_fail")
    shutil.rmtree(parts_dir, ignore_errors=True)
    return _finish(cfg, con, "smartz", sorted(models))
