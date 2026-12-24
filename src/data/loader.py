"""Raw dataset loading, hashing, manual upload persistence, and one-click UCI download."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

import pandas as pd

from config import RAW_DATA_DIR, UCI_DOWNLOAD_ZIP_URL
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024       # Matches .streamlit/config.toml maxUploadSize = 200 MB
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024     # Safety cap for UCI ZIP download
MAX_EXTRACTED_BYTES = 250 * 1024 * 1024    # Zip-bomb guard on extracted workbook


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_filename(filename: str) -> str:
    """Strip directory traversal characters and keep a clean filesystem filename."""
    name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name).strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Uploaded filename is empty or invalid.")
    return cleaned


def _write_bytes_atomic(target: Path, data: bytes) -> None:
    """Write bytes via a unique temp file in target.parent and atomically replace target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(data)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_uploaded_file(uploaded_name: str, data: bytes, dest_dir: Path = RAW_DATA_DIR) -> Path:
    """Persist an uploaded CSV/Excel file safely into the immutable raw directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_filename(uploaded_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Please upload a CSV (.csv) or Excel (.xlsx) file."
        )
    if not data:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Uploaded file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )
    target = dest_dir / safe_name
    _write_bytes_atomic(target, data)
    logger.info("Saved uploaded raw file: %s (%d bytes)", target.name, len(data))
    return target


def list_raw_files(raw_dir: Path = RAW_DATA_DIR) -> list[Path]:
    """List supported raw dataset files available in data/raw/, sorted newest first."""
    if not raw_dir.exists():
        return []
    files = [
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith("~$")
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def download_uci_dataset(
    dest_dir: Path = RAW_DATA_DIR,
    url: str = UCI_DOWNLOAD_ZIP_URL,
    timeout: int = 90,
) -> Path:
    """Download and extract the official UCI Online Retail (ID 352) dataset archive.

    Raises RuntimeError with an actionable message if network access is unavailable.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading UCI Online Retail archive from %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "RetailIntelligencePlatform/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_length_hdr = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
            if content_length_hdr:
                try:
                    if int(content_length_hdr) > MAX_DOWNLOAD_BYTES:
                        raise RuntimeError("Remote archive exceeds the expected safety size limit.")
                except ValueError:
                    pass
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Downloaded archive exceeded the expected safety size limit.")
                chunks.append(chunk)
            payload = b"".join(chunks)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"UCI server returned HTTP {exc.code} ({exc.reason}). "
            "Please download 'Online Retail.xlsx' manually from the UCI repository and upload it below."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Could not download the UCI Online Retail dataset automatically ({exc}). "
            "Please download 'Online Retail.xlsx' manually from the UCI repository and upload it below."
        ) from exc

    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            candidates = [
                name
                for name in zf.namelist()
                if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS and not name.startswith("__MACOSX")
            ]
            if not candidates:
                raise RuntimeError("Downloaded archive did not contain a CSV or XLSX dataset file.")
            # Prefer a file explicitly named Online Retail if multiple files exist
            preferred = [c for c in candidates if "online retail" in Path(c).name.lower()]
            member = preferred[0] if preferred else candidates[0]
            info = zf.getinfo(member)
            if info.file_size > MAX_EXTRACTED_BYTES:
                raise RuntimeError(
                    f"Extracted dataset '{Path(member).name}' exceeds the safety size limit."
                )
            safe_name = _sanitize_filename(Path(member).name)
            target = dest_dir / safe_name
            with zf.open(member) as src:
                extracted = src.read(MAX_EXTRACTED_BYTES + 1)
                if len(extracted) > MAX_EXTRACTED_BYTES:
                    raise RuntimeError("Extracted dataset stream exceeded the safety size limit.")
            _write_bytes_atomic(target, extracted)
    except zipfile.BadZipFile as exc:
        raise RuntimeError("Downloaded file is not a valid ZIP archive.") from exc
    except (EOFError, OSError, zlib.error) as exc:
        raise RuntimeError(f"Failed while extracting the downloaded ZIP archive ({exc}).") from exc

    logger.info("Extracted UCI dataset to %s (%d bytes)", target, target.stat().st_size)
    return target


def load_raw_dataframe(file_path: Path) -> pd.DataFrame:
    """Load a raw CSV or Excel file while preserving InvoiceNo/StockCode/CustomerID as strings.

    Does not modify the source file on disk.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = file_path.suffix.lower()
    str_cols = {
        "InvoiceNo": str,
        "StockCode": str,
        "Description": str,
        "CustomerID": str,
        "Country": str,
    }

    if ext == ".csv":
        last_err: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "latin1", "cp1252"):
            try:
                logger.info("Reading CSV '%s' with encoding=%s", file_path.name, encoding)
                df = pd.read_csv(file_path, dtype=str_cols, encoding=encoding, low_memory=False)
                df.columns = [str(c).strip() for c in df.columns]
                logger.info("Loaded %d rows x %d columns from %s", len(df), len(df.columns), file_path.name)
                return df
            except UnicodeDecodeError as exc:
                last_err = exc
                continue
        raise ValueError(f"Failed to decode CSV '{file_path.name}' with standard encodings.") from last_err

    if ext == ".xlsx":
        logger.info("Reading Excel '%s' via openpyxl (this may take 30-60s for 541k rows)...", file_path.name)
        df = pd.read_excel(file_path, engine="openpyxl", dtype=str_cols)
        df.columns = [str(c).strip() for c in df.columns]
        logger.info("Loaded %d rows x %d columns from %s", len(df), len(df.columns), file_path.name)
        return df

    raise ValueError(
        f"Unsupported file format '{ext}'. Expected one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
    )
