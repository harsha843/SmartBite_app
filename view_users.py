"""Read-only database diagnostics; never print user records."""
import sqlite3
from pathlib import Path

if __name__ == "__main__":
    path = Path("nutrition_app.db").resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
        print("Registered users:", conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
