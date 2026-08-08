import os
import shutil
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, "database", "face_db.db")
dataset_path = os.path.join(BASE_DIR, "dataset")
model_path = os.path.join(BASE_DIR, "face_model.pkl")
unknown_path = os.path.join(BASE_DIR, "unknown")

print("Resetting System...")

# 1. Safely Clear Database & Reset IDs
if os.path.exists(db_path):
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("DELETE FROM users")
        cur.execute("DELETE FROM attendance")
        cur.execute("DELETE FROM admin")
        cur.execute("DELETE FROM sqlite_sequence") # This sets all IDs back to 1
        conn.commit()
        conn.close()
        print("[-] Database cleared and IDs reset to 1.")
    except Exception as e:
        print(f"[!] Error clearing database: {e}")
else:
    print("[!] Database not found.")

# 2. Clear Dataset
if os.path.exists(dataset_path):
    shutil.rmtree(dataset_path)
    os.makedirs(dataset_path)
    print("[-] Dataset cleared.")

# 3. Clear Model
if os.path.exists(model_path):
    os.remove(model_path)
    print("[-] Face model deleted.")

# 4. Clear Unknown faces
if os.path.exists(unknown_path):
    shutil.rmtree(unknown_path)
    os.makedirs(unknown_path)
    print("[-] Unknown faces cleared.")

print("\neverything cleared")