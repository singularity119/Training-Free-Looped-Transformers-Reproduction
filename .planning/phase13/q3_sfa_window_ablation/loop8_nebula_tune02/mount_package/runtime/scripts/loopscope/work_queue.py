"""One shared, attempt-local queue on the single eight-GPU node."""
import sqlite3
import tempfile
from pathlib import Path


class WorkQueue:
    def __init__(self, attempt):
        path = Path(tempfile.gettempdir()) / f"q3-loop-{attempt}.sqlite"
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS counts (name TEXT PRIMARY KEY, value INTEGER NOT NULL)")

    def increment(self, key):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO counts VALUES (?,0)", (key,))
            self.db.execute("UPDATE counts SET value=value+1 WHERE name=?", (key,))
            return self.db.execute("SELECT value FROM counts WHERE name=?", (key,)).fetchone()[0]

    def claim(self, total):
        index = self.increment("next") - 1
        return index if index < total else None
