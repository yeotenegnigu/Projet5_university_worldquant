
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_json(path):
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    with p.open("rt", encoding="utf-8") as f:
        return json.load(f)


def extract_records(payload):
    if not isinstance(payload, dict):
        raise TypeError("La charge utile JSON doit être un dict.")
    if "data" in payload:
        return payload["data"]
    if "observations" in payload:
        return payload["observations"]
    raise KeyError(f"Clés trouvées : {list(payload.keys())}")


def records_to_frame(records):
    has_nested = any(
        isinstance(v, (dict, list)) for r in records for v in r.values()
    )
    if has_nested:
        return pd.json_normalize(records)
    return pd.DataFrame.from_records(records)


def normalize_columns(columns):
    out = []
    for c in columns:
        c = str(c).strip().lower().replace(" ", "_").replace("-", "_")
        c = "".join(ch for ch in c if ch.isalnum() or ch == "_")
        while "__" in c:
            c = c.replace("__", "_")
        out.append(c)
    return out


def clean_financials(df):
    df2 = df.copy()
    df2.columns = normalize_columns([str(c) for c in df2.columns])
    for col in df2.columns:
        df2[col] = pd.to_numeric(df2[col], errors="coerce")
    return df2


def wrangle(path):
    return clean_financials(records_to_frame(extract_records(load_json(path))))
