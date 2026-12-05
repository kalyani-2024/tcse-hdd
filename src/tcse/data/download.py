"""Download and verify the raw datasets (report Section III).

Backblaze Drive Stats: quarterly zips of daily CSVs from Backblaze's public B2
bucket, extracted to ``paths.raw_backblaze``.
SMART-Z (doi:10.17605/OSF.IO/24Y6G, CC BY 4.0): three files from OSF; the
parameter-log zip is extracted to ``log_hdsmart_param/``.

Downloads resume after an interruption (HTTP Range) and every file is checked
against its expected size. Nothing is ever substituted: if a host cannot be
reached, DataMissingError says what to download and where to put it.
"""
from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from tcse.utils import DataMissingError, get_logger, p

log = get_logger()

CHUNK = 1 << 20
# Pin the OSF file revision: a plain osf.io/download/<id>/ link can serve an
# older revision. The base log's revision 2 (IPs anonymised, 1,388,712,411
# bytes) is the one the config's size refers to.
OSF_FILE = "https://osf.io/download/{fid}/?revision={version}"
OSF_VERSIONS = {"us5mb": 2, "6w5hv": 1, "6d42n": 1}


def _remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except OSError:
        return None


def _fetch(url: str, dest: Path, size: int | None) -> None:
    """Stream url to dest, resuming a partial .part file; check the final size."""
    if dest.exists() and (size is None or dest.stat().st_size == size):
        log.info("present: %s", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    log.info("downloading %s (%s bytes, resuming at %d)", dest.name, size, have)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            if have and r.status != 206:          # server ignored the range: restart
                have = 0
            with open(part, "ab" if have else "wb") as fh:
                done, step = have, 0
                while True:
                    buf = r.read(CHUNK)
                    if not buf:
                        break
                    fh.write(buf)
                    done += len(buf)
                    step += len(buf)
                    if step >= 200 * CHUNK:
                        step = 0
                        log.info("  %s: %.0f / %s MB", dest.name, done / CHUNK,
                                 f"{size / CHUNK:.0f}" if size else "?")
    except OSError as e:
        raise DataMissingError(
            f"could not download {url}: {e}\nDownload it manually to {dest} and run again "
            f"(a partial file {part.name} is resumed automatically).") from e
    got = part.stat().st_size
    if size is not None and got != size:
        raise DataMissingError(f"{dest.name}: got {got} bytes, expected {size}. Run again to resume.")
    part.replace(dest)


# ------------------------------------------------------------------ Backblaze
def _bb_zips(cfg) -> list[tuple[str, Path]]:
    c = cfg["backblaze"]
    raw = p(cfg, "raw_backblaze")
    return [(f"{c['base_url']}/data_{q}.zip", raw / f"data_{q}.zip") for q in c["quarters"]]


def download_backblaze(cfg) -> None:
    for url, dest in _bb_zips(cfg):
        if _extracted_dir(dest).exists():
            log.info("already extracted: %s", dest.name)
            continue
        _fetch(url, dest, _remote_size(url))


def _extracted_dir(zip_path: Path) -> Path:
    return zip_path.with_suffix("")


def extract_backblaze(cfg) -> None:
    """Extract each quarter's daily CSVs to raw_backblaze/data_<quarter>/."""
    for _, z in _bb_zips(cfg):
        out = _extracted_dir(z)
        if (out / ".complete").exists():
            continue
        if not z.exists():
            raise DataMissingError(f"{z} missing; run --stage download")
        log.info("extracting %s", z.name)
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                name = Path(m.filename).name
                if m.is_dir() or not name.endswith(".csv") or "__MACOSX" in m.filename or name.startswith("._"):
                    continue
                with zf.open(m) as src, open(tmp / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
        shutil.rmtree(out, ignore_errors=True)
        tmp.replace(out)
        (out / ".complete").touch()
        log.info("  %s: %d daily files", out.name, len(list(out.glob("*.csv"))))


def backblaze_csvs(cfg) -> list[Path]:
    files = []
    for _, z in _bb_zips(cfg):
        files += sorted(_extracted_dir(z).glob("*.csv"))
    return files


# ------------------------------------------------------------------ SMART-Z
def smartz_param_dir(cfg) -> Path:
    return p(cfg, "raw_smartz") / "log_hdsmart_param"


def download_smartz(cfg) -> None:
    c = cfg["smartz"]
    raw = p(cfg, "raw_smartz")
    for f in c["files"].values():
        url = OSF_FILE.format(node=c["osf_node"], fid=f["osf_id"], version=OSF_VERSIONS.get(f["osf_id"], 1))
        _fetch(url, raw / f["name"], f["size"])
    extract_smartz(cfg)


def extract_smartz(cfg) -> None:
    out = smartz_param_dir(cfg)
    if (out / ".complete").exists():
        return
    z = p(cfg, "raw_smartz") / cfg["smartz"]["files"]["param_zip"]["name"]
    if not z.exists():
        raise DataMissingError(f"{z} missing; run --stage download")
    log.info("extracting %s (about 15 GB)", z.name)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            name = Path(m.filename).name
            if m.is_dir() or not name.endswith(".csv") or "__MACOSX" in m.filename or name.startswith("._"):
                continue
            with zf.open(m) as src, open(tmp / name, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
    shutil.rmtree(out, ignore_errors=True)
    tmp.replace(out)
    (out / ".complete").touch()
    log.info("  %d monthly parameter files", len(list(out.glob("*.csv"))))


# ------------------------------------------------------------------ verify
def verify_raw(cfg, dataset: str) -> None:
    """Raise DataMissingError (with instructions) unless the raw files are in place."""
    if dataset == "backblaze":
        missing = [z.name for _, z in _bb_zips(cfg) if not (_extracted_dir(z) / ".complete").exists()]
        if missing:
            raise DataMissingError(
                f"Backblaze data not extracted: {missing}.\nRun `python scripts/run_pipeline.py --stage download "
                f"--dataset backblaze`, or download them from {cfg['backblaze']['base_url']}/ into "
                f"{p(cfg, 'raw_backblaze')} and run it again to extract.")
        return
    raw = p(cfg, "raw_smartz")
    files = cfg["smartz"]["files"]
    bad = []
    for key in ("base", "offline"):
        f = raw / files[key]["name"]
        if not f.exists() or f.stat().st_size != files[key]["size"]:
            bad.append(files[key]["name"])
    if not (smartz_param_dir(cfg) / ".complete").exists():
        bad.append(files["param_zip"]["name"] + " (extracted)")
    if bad:
        raise DataMissingError(
            f"SMART-Z files missing or wrong size: {bad}.\nRun `python scripts/run_pipeline.py --stage download "
            f"--dataset smartz`, or download them from https://osf.io/{cfg['smartz']['osf_node']}/ into {raw}.")
