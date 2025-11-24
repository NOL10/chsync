# backend/utils/history.py
import sqlite3, json
from datetime import datetime
from typing import Optional, List

DB_PATH = "chronosync.db"

def save_history(username: str, file_type: str, summary: dict,
                 file_paths: Optional[List[str]] = None,
                 tags: Optional[List[str]] = None):
    """
    Persist analysis result to history table.
    - summary: dict (will be JSON-dumped)
    - file_paths: optional list of file paths (e.g. generated hypnogram)
    - tags: optional labels, e.g. ['tinysleepnet_v2', 'inferred']
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    created_at = datetime.utcnow().isoformat()
    c.execute("""
        INSERT INTO history (username, file_type, summary_json, file_paths, tags, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        username,
        file_type,
        json.dumps(summary),
        json.dumps(file_paths or []),
        json.dumps(tags or []),
        created_at
    ))
    conn.commit()
    conn.close()
    return {"username": username, "file_type": file_type, "created_at": created_at}
