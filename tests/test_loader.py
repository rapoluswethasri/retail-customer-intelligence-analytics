"""Unit tests for raw data loading, upload persistence, UCI download, and file immutability."""

from __future__ import annotations

import io
import urllib.error
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.data import loader
from src.data.cleaner import clean_retail_dataframe
from src.data.validator import validate_raw_dataframe


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


class _FakeHTTPResponse:
    """Minimal context-manager mock mimicking urllib HTTP response streams."""

    def __init__(self, chunks: list[bytes | Exception], headers: dict[str, str] | None = None) -> None:
        self._chunks = list(chunks)
        self.headers = headers or {}

    def read(self, _size: int = -1) -> bytes:
        if not self._chunks:
            return b""
        item = self._chunks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def test_save_uploaded_file_and_sha256_and_list(tmp_path: Path) -> None:
    payload = b"InvoiceNo,StockCode\n536365,85123A\n"
    dest = tmp_path / "nested" / "raw"
    saved = loader.save_uploaded_file("../evil/sample_retail.csv", payload, dest_dir=dest)
    assert saved.exists()
    assert saved.parent == dest
    assert saved.name == "sample_retail.csv"
    assert saved.read_bytes() == payload
    assert len(loader.compute_file_sha256(saved)) == 64

    # Temporary lock files and .tmp files must be ignored by list_raw_files
    (dest / "~$Online Retail.xlsx").write_bytes(b"lock")
    (dest / ".partial.tmp").write_bytes(b"tmp")
    assert loader.list_raw_files(dest) == [saved]


@pytest.mark.parametrize(
    "filename, data, match",
    [
        ("empty.csv", b"", "empty"),
        ("notes.txt", b"hello", "Unsupported"),
        ("legacy.xls", b"binary", "Unsupported"),
        ("data.json", b"{}", "Unsupported"),
    ],
)
def test_save_uploaded_file_rejects_empty_and_unsupported(
    tmp_path: Path, filename: str, data: bytes, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        loader.save_uploaded_file(filename, data, dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_save_uploaded_file_rejects_oversized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(ValueError, match="limit"):
        loader.save_uploaded_file("big.csv", b"x" * 11, dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_creates_missing_parent_dir(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "dir" / "out.csv"
    loader._write_bytes_atomic(target, b"a,b\n1,2\n")
    assert target.exists()
    assert target.read_bytes() == b"a,b\n1,2\n"


def test_atomic_write_cleans_temp_file_and_preserves_existing_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "existing.csv"
    target.write_bytes(b"original-content")

    def _boom(_src: Path | str, _dst: Path | str) -> None:
        raise OSError("Simulated replace failure")

    monkeypatch.setattr(loader.os, "replace", _boom)
    with pytest.raises(OSError, match="Simulated replace failure"):
        loader._write_bytes_atomic(target, b"new-content")

    assert target.read_bytes() == b"original-content"
    assert [p.name for p in tmp_path.iterdir()] == ["existing.csv"]


def test_download_uci_dataset_success_prefers_online_retail_and_creates_dir(tmp_path: Path) -> None:
    csv_bytes = b"InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country\n"
    archive = _make_zip_bytes(
        {
            "__MACOSX/._Online Retail.xlsx": b"junk",
            "other.csv": b"wrong",
            "Online Retail/Online Retail.csv": csv_bytes,
        }
    )
    dest = tmp_path / "auto_created_raw"
    fake_resp = _FakeHTTPResponse([archive])
    with patch("src.data.loader.urllib.request.urlopen", return_value=fake_resp):
        result = loader.download_uci_dataset(dest_dir=dest)

    assert dest.exists()
    assert result.name == "Online Retail.csv"
    assert result.read_bytes() == csv_bytes
    assert [p.name for p in dest.iterdir()] == ["Online Retail.csv"]


def test_download_uci_dataset_rejects_oversized_content_length_and_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader, "MAX_DOWNLOAD_BYTES", 50)
    resp_hdr = _FakeHTTPResponse([b"x" * 10], headers={"Content-Length": "100"})
    with patch("src.data.loader.urllib.request.urlopen", return_value=resp_hdr):
        with pytest.raises(RuntimeError, match="safety size limit"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []

    resp_stream = _FakeHTTPResponse([b"x" * 30, b"y" * 30])
    with patch("src.data.loader.urllib.request.urlopen", return_value=resp_stream):
        with pytest.raises(RuntimeError, match="safety size limit"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_uci_dataset_rejects_oversized_extracted_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _make_zip_bytes({"Online Retail.csv": b"A" * 200})
    monkeypatch.setattr(loader, "MAX_EXTRACTED_BYTES", 50)
    with patch("src.data.loader.urllib.request.urlopen", return_value=_FakeHTTPResponse([archive])):
        with pytest.raises(RuntimeError, match="safety size limit"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_uci_dataset_rejects_invalid_and_empty_zip(tmp_path: Path) -> None:
    with patch("src.data.loader.urllib.request.urlopen", return_value=_FakeHTTPResponse([b"not a zip"])):
        with pytest.raises(RuntimeError, match="not a valid ZIP"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []

    empty_archive = _make_zip_bytes({"README.txt": b"no dataset here"})
    with patch("src.data.loader.urllib.request.urlopen", return_value=_FakeHTTPResponse([empty_archive])):
        with pytest.raises(RuntimeError, match="did not contain"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_uci_dataset_handles_network_http_and_interrupted_streams(tmp_path: Path) -> None:
    http_err = urllib.error.HTTPError("https://example.com", 503, "Service Unavailable", None, None)
    with patch("src.data.loader.urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(RuntimeError, match="HTTP 503"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []

    url_err = urllib.error.URLError("DNS lookup failed")
    with patch("src.data.loader.urllib.request.urlopen", side_effect=url_err):
        with pytest.raises(RuntimeError, match="manually"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []

    # Interrupted mid-stream download must leave zero partial or temp files
    interrupted = _FakeHTTPResponse([b"PK\x03\x04partial", TimeoutError("Connection reset")])
    with patch("src.data.loader.urllib.request.urlopen", return_value=interrupted):
        with pytest.raises(RuntimeError, match="manually"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_uci_dataset_handles_corrupt_zip_extraction_without_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _make_zip_bytes({"Online Retail.csv": b"InvoiceNo\n536365\n"})

    class _CorruptMember:
        def read(self, _n: int = -1) -> bytes:
            raise zlib.error("Error -3 while decompressing data")

        def __enter__(self) -> _CorruptMember:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    monkeypatch.setattr(zipfile.ZipFile, "open", lambda _self, _member: _CorruptMember())
    with patch("src.data.loader.urllib.request.urlopen", return_value=_FakeHTTPResponse([archive])):
        with pytest.raises(RuntimeError, match="extracting"):
            loader.download_uci_dataset(dest_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_raw_dataframe_csv_latin1_and_xlsx_preserves_strings(tmp_path: Path) -> None:
    # Latin-1 encoded CSV with accented character and leading-zero-like string ID
    csv_path = tmp_path / "latin.csv"
    csv_content = (
        "InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country\n"
        "C536365,00123A,CAFÉ MUG,1,2011-11-01 08:00:00,4.50,17850,France\n"
    )
    csv_path.write_bytes(csv_content.encode("latin1"))
    csv_df = loader.load_raw_dataframe(csv_path)
    assert csv_df.loc[0, "InvoiceNo"] == "C536365"
    assert csv_df.loc[0, "StockCode"] == "00123A"
    assert csv_df.loc[0, "Description"] == "CAFÉ MUG"
    assert csv_df.loc[0, "CustomerID"] == "17850"

    # XLSX round-trip
    xlsx_path = tmp_path / "sample.xlsx"
    pd.DataFrame(
        {
            "InvoiceNo": ["536365"],
            "StockCode": ["85123A"],
            "Description": ["LANTERN"],
            "Quantity": [2],
            "InvoiceDate": [pd.Timestamp("2011-11-02 10:00:00")],
            "UnitPrice": [3.5],
            "CustomerID": ["13047"],
            "Country": ["United Kingdom"],
        }
    ).to_excel(xlsx_path, index=False, engine="openpyxl")
    xlsx_df = loader.load_raw_dataframe(xlsx_path)
    assert str(xlsx_df.loc[0, "InvoiceNo"]) == "536365"
    assert str(xlsx_df.loc[0, "CustomerID"]) == "13047"


def test_raw_file_remains_unmodified_after_load_validate_clean(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    raw_bytes = sample_raw_retail_df.to_csv(index=False).encode("utf-8")
    raw_path = loader.save_uploaded_file("raw_retail.csv", raw_bytes, dest_dir=tmp_path)
    hash_before = loader.compute_file_sha256(raw_path)

    loaded_df = loader.load_raw_dataframe(raw_path)
    report = validate_raw_dataframe(loaded_df)
    assert report.is_valid
    cleaned = clean_retail_dataframe(loaded_df)
    assert cleaned.summary.raw_row_count == len(sample_raw_retail_df)

    hash_after = loader.compute_file_sha256(raw_path)
    assert hash_after == hash_before
    assert raw_path.read_bytes() == raw_bytes
