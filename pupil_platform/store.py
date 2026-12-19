"""Session registry: one SQLite file (``<data>/platform.db``) listing every analysed session.

The files in ``<data>/outputs/<session>/`` stay the source of truth; the
registry is an index for the dashboard and for longitudinal queries, and can
be rebuilt from the output folders at any time (``pupil-platform reindex``).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    name TEXT PRIMARY KEY,
    animal TEXT, date TEXT, experimenter TEXT,
    state TEXT, eyes TEXT, started TEXT, finished TEXT,
    platform_version TEXT, input_folder TEXT, output_folder TEXT,
    settings TEXT, summary TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS eye_results (
    session TEXT, eye TEXT, measure TEXT, value REAL,
    PRIMARY KEY (session, eye, measure)
);
"""


def connect(db: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db))
    con.executescript(SCHEMA)
    return con


def record(db: str | Path, manifest: dict[str, Any], output_folder: Path) -> None:
    meta = manifest.get("meta", {})
    with connect(db) as con:
        con.execute("""INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            manifest["session"], meta.get("animal"), str(meta.get("date") or ""), meta.get("experimenter"),
            manifest.get("state"), ",".join(manifest.get("eyes", {}).keys()), manifest.get("started"),
            manifest.get("finished"), manifest.get("platform_version"), manifest.get("input_folder"),
            str(output_folder), json.dumps(manifest.get("settings")),
            json.dumps({e: v.get("summary") for e, v in manifest.get("eyes", {}).items()}), manifest.get("error")))
        con.execute("DELETE FROM eye_results WHERE session = ?", (manifest["session"],))
        for eye, v in manifest.get("eyes", {}).items():
            for k, val in (v.get("summary") or {}).items():
                if isinstance(val, (int, float)) and val is not None:
                    con.execute("INSERT INTO eye_results VALUES (?,?,?,?)", (manifest["session"], eye, k, float(val)))


def reindex(db: str | Path, outputs: str | Path) -> int:
    n = 0
    for m in sorted(Path(outputs).glob("*/manifest.json")):
        record(db, json.loads(m.read_text()), m.parent)
        n += 1
    return n


def list_sessions(db: str | Path):
    import pandas as pd

    with connect(db) as con:
        return pd.read_sql_query("SELECT name, animal, date, state, eyes, finished, platform_version FROM sessions "
                                 "ORDER BY date DESC, name", con)
