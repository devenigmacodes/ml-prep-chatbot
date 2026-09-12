"""
Handles ingestion of raw, messy, arbitrary tabular data into a pandas DataFrame.
Supports CSV, TSV, JSON (records or nested-flattened), and Excel.
"""
import io
import json
from typing import Union

import pandas as pd


class UnsupportedFileError(Exception):
    pass


def load_dataframe(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    name = filename.lower()

    if name.endswith(".csv"):
        return _read_csv_robust(raw_bytes)

    if name.endswith(".tsv"):
        return _read_csv_robust(raw_bytes, sep="\t")

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw_bytes))

    if name.endswith(".json"):
        return _load_json(raw_bytes)

    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw_bytes))

    raise UnsupportedFileError(
        f"Unsupported file type for '{filename}'. Supported: .csv, .tsv, .xlsx, .xls, .json, .parquet"
    )


def _read_csv_robust(raw_bytes: bytes, sep: str = ",") -> pd.DataFrame:
    """
    Real-world CSVs are messy: inconsistent encodings, stray BOMs, mixed
    delimiters. Try a sequence of fallbacks rather than failing outright.
    """
    encodings = ["utf-8-sig", "utf-8", "latin-1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(
                io.BytesIO(raw_bytes),
                sep=sep,
                encoding=enc,
                engine="python",
                on_bad_lines="warn",
            )
        except Exception as e:
            last_err = e
            continue
    raise ValueError(f"Could not parse CSV with any known encoding: {last_err}")


def _load_json(raw_bytes: bytes) -> pd.DataFrame:
    data = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(data, list):
        return pd.json_normalize(data)
    if isinstance(data, dict):
        # Could be {"records": [...]}-style or a single nested object.
        for key in ("data", "records", "rows", "items"):
            if key in data and isinstance(data[key], list):
                return pd.json_normalize(data[key])
        return pd.json_normalize([data])
    raise ValueError("JSON root must be a list of records or an object containing one.")
