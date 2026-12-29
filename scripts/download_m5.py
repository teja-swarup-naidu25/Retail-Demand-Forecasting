"""Download the M5 dataset archive from Zenodo and extract its CSV files.

The original Kaggle competition dataset is subject to competition rules. This
project uses the Zenodo-hosted archive (DOI 10.5281/zenodo.12636070); check the
record's current licence/terms before redistribution or commercial reuse.
"""
from __future__ import annotations
import hashlib
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://zenodo.org/records/12636070/files/m5-forecasting-accuracy.zip?download=1"
EXPECTED_MD5 = "86f57416a314197f40a17cc6fc60cbb4"
ARCHIVE = RAW / "m5-forecasting-accuracy.zip"
COMMON_REQUIRED = {"calendar.csv", "sell_prices.csv"}
SALES_OPTIONS = {"sales_train_evaluation.csv", "sales_train_validation.csv"}


def download() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in RAW.iterdir()}
    if COMMON_REQUIRED.issubset(existing) and existing.intersection(SALES_OPTIONS):
        print("M5 CSV files already exist in data/raw/. Nothing to download.")
        return RAW
    print("Downloading the M5 archive from Zenodo (~48 MB compressed)...")
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0 RetailDemandForecasting/1.0"})
    digest = hashlib.md5()
    try:
        with urlopen(request, timeout=90) as response, ARCHIVE.open("wb") as out:
            total = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
                print(f"\rDownloaded {total / (1024 * 1024):.1f} MB", end="", flush=True)
    except Exception:
        ARCHIVE.unlink(missing_ok=True)
        raise
    print()
    md5 = digest.hexdigest()
    if md5 != EXPECTED_MD5:
        ARCHIVE.unlink(missing_ok=True)
        raise RuntimeError(f"Archive checksum mismatch: expected {EXPECTED_MD5}, received {md5}")
    print("Checksum verified. Extracting...")
    with zipfile.ZipFile(ARCHIVE) as zf:
        names = {Path(n).name for n in zf.namelist() if not n.endswith("/")}
        missing = COMMON_REQUIRED - names
        if missing or not names.intersection(SALES_OPTIONS):
            raise RuntimeError(f"Archive is missing required files: {sorted(missing)}; sales file options found: {sorted(names.intersection(SALES_OPTIONS))}")
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            name = Path(member).name
            if name in COMMON_REQUIRED or name in SALES_OPTIONS:
                target = RAW / name
                import shutil
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
    ARCHIVE.unlink(missing_ok=True)
    print("Ready:", ", ".join(sorted(p.name for p in RAW.glob("*.csv"))))
    return RAW


if __name__ == "__main__":
    try:
        download()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print("You can also download the archive manually from the Zenodo record linked in README.md.", file=sys.stderr)
        raise SystemExit(1)
