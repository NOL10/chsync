DROP TABLE IF EXISTS history;

CREATE TABLE history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    file_type TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    file_paths TEXT,
    tags TEXT,
    created_at TEXT NOT NULL
);
