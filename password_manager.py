import sqlite3
import bcrypt
import os


USER_DOCS = os.path.join(os.environ['USERPROFILE'], 'Documents')
BASE_DIR = os.path.join(USER_DOCS, "Smart_Attendance_Manager")
DB_DIR = os.path.join(BASE_DIR, "database")
DB = os.path.join(DB_DIR, "face_db.db")
if not os.path.exists(DB_DIR):
    os.makedirs(DB_DIR)

def setup_password(password):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS admin(
        id INTEGER PRIMARY KEY,
        password TEXT
    )
    """)

    hashed = bcrypt.hashpw(
        password.encode(),
        bcrypt.gensalt()
    ).decode()

    cur.execute("DELETE FROM admin")

    cur.execute(
        "INSERT INTO admin(password) VALUES(?)",
        (hashed,)
    )

    conn.commit()
    conn.close()

def verify_password(password):
    conn = sqlite3.connect(DB)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS admin(
        id INTEGER PRIMARY KEY,
        password TEXT
    )
    """)

    cur.execute("SELECT password FROM admin")
    row = cur.fetchone()
    conn.close()

    if row is None:
        return False

    return bcrypt.checkpw(
        password.encode(),
        row[0].encode()
    )