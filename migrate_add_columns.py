# migrate_add_columns.py
import os, sqlite3

DB_FILE = os.environ.get("DB_FILE", "predictions.db")  # adjust if you use another name
if not os.path.exists(DB_FILE):
    raise SystemExit(f"DB file not found: {DB_FILE} (run from the folder where the DB lives)")

con = sqlite3.connect(DB_FILE)
cur = con.cursor()

cur.execute("PRAGMA table_info(predictions)")
cols = [row[1] for row in cur.fetchall()]
print("Existing columns:", cols)

changed = False

# add created_at if missing
if "created_at" not in cols:
    print("Adding column: created_at")
    cur.execute("ALTER TABLE predictions ADD COLUMN created_at TEXT DEFAULT (datetime('now'))")
    changed = True

# add score if missing
if "score" not in cols:
    print("Adding column: score")
    cur.execute("ALTER TABLE predictions ADD COLUMN score REAL")
    changed = True

con.commit()
con.close()
print("Migration done." if changed else "No changes needed.")
