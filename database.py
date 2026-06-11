"""
database.py — SQLite database for persons, face embeddings, and alert history.

Schema:
  persons(id, name, email, embedding BLOB, created_at)
  alert_log(id, person_id, person_name, email, dwell_seconds, timestamp)
"""

import sqlite3
import numpy as np
import pickle
from datetime import datetime
from typing import Optional, List, Dict, Any
from config import Config


class DatabaseManager:
    def __init__(self, db_path: Optional[str] = None):
        cfg = Config()
        self.db_path = db_path or cfg.DB_PATH
        self._init_db()# Create the tables if they don't exist yet

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS persons (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    name        TEXT    NOT NULL,
                    email       TEXT    NOT NULL UNIQUE,
                    embedding   BLOB    NOT NULL,
                    created_at  TEXT    DEFAULT (datetime('now','localtime'))
                );

                CREATE TABLE IF NOT EXISTS alert_log (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id    INTEGER,
                    person_name  TEXT    NOT NULL,
                    email        TEXT    NOT NULL,
                    dwell_seconds INTEGER NOT NULL,
                    timestamp    TEXT    DEFAULT (datetime('now','localtime')),
                    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_persons_email ON persons(email);
            """)

    # ── Persons CRUD ──────────────────────────────────────────────────────────

    def register_person(self, name: str, email: str, embedding: np.ndarray) -> int:
        """
        Insert or update a person with their face embedding.
        FIX: was calling embedding_to_blob() twice — now uses a single blob.
        """
        # Serialize ONCE — do NOT call embedding_to_blob again in the INSERT
        blob = pickle.dumps(embedding.astype(np.float32))

        with self._get_conn() as conn:
            existing = conn.execute(
                "SELECT id FROM persons WHERE email = ?", (email,)
            ).fetchone()

            if existing:
                conn.execute(
                    "UPDATE persons SET name=?, embedding=? WHERE email=?",
                    (name, blob, email),          # ← blob, not embedding_to_blob(embedding)
                )
                return int(existing["id"])
            else:
                cur = conn.execute(
                    "INSERT INTO persons (name, email, embedding) VALUES (?, ?, ?)",
                    (name, email, blob),           # ← blob, not embedding_to_blob(embedding)
                )
                return int(cur.lastrowid)

    def get_all_persons(self) -> List[Dict]:
        """Return all registered persons (without embedding blob) for display."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, name, email, created_at FROM persons ORDER BY id"
            ).fetchall()

        result = []
        for r in rows:
            d = dict(r)
            # Safe decode: only call .decode() on actual bytes; skip blobs gracefully
            for field in ("name", "email", "created_at"):
                val = d.get(field)
                if isinstance(val, bytes):
                    try:
                        d[field] = val.decode("utf-8")
                    except (UnicodeDecodeError, AttributeError):
                        # Binary blob ended up in a text column → mark it so UI can flag it
                        d[field] = f"<CORRUPTED:{field}>"
                elif val is None:
                    d[field] = ""
                else:
                    d[field] = str(val)
            result.append(d)
        return result

    def get_person_count(self) -> int:
        with self._get_conn() as conn:
            result = conn.execute("SELECT COUNT(*) as c FROM persons").fetchone()
        return int(result["c"])

    def delete_person(self, person_id: int):
        with self._get_conn() as conn:
            conn.execute("DELETE FROM persons WHERE id=?", (person_id,))

    def get_all_embeddings(self) -> List[Dict]:
        """Return all persons WITH their decoded numpy embeddings."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, name, email, embedding FROM persons"
            ).fetchall()

        result = []
        for row in rows:
            emb_raw = row["embedding"]
            if not isinstance(emb_raw, bytes):
                continue  # skip rows with no blob
            try:
                emb = pickle.loads(emb_raw)
                if not isinstance(emb, np.ndarray):
                    continue
                name_val = row["name"]
                email_val = row["email"]
                result.append({
                    "id":        int(row["id"]),
                    "name":      name_val.decode("utf-8") if isinstance(name_val, bytes) else str(name_val),
                    "email":     email_val.decode("utf-8") if isinstance(email_val, bytes) else str(email_val),
                    "embedding": emb.astype(np.float32),
                })
            except Exception:
                continue  # skip any unpicklable / corrupted row
        return result

    def find_matching_person(
        self, query_embedding: np.ndarray, threshold: float = 0.55
    ) -> Optional[Dict]:
        """
        Find best matching person using cosine similarity.
        Returns person dict (id, name, email, similarity) or None.
        """
        persons = self.get_all_embeddings()
        if not persons:
            return None

        query_norm = _normalize(query_embedding)
        best_score = -1.0
        best_person = None

        for person in persons:
            score = float(np.dot(query_norm, _normalize(person["embedding"])))
            if score > best_score:
                best_score = score
                best_person = person

        if best_score >= threshold and best_person is not None:
            return {
                "id":         int(best_person["id"]),
                "name":       str(best_person["name"]),
                "email":      str(best_person["email"]),
                "similarity": round(float(best_score), 4),
            }
        return None # No one scored high enough → return None → shown as UNKNOWN
# Live face embedding:  [0.12, -0.34, 0.89, ...]  512 numbers
#                               ↓ compare
# guru's embedding:     [0.11, -0.32, 0.91, ...]  512 numbers
#                               ↓ dot product
# Score = 0.72  ←  above threshold 0.35  →  MATCH: guru ✅

# stranger's embedding: [0.89,  0.45, -0.23, ...] 512 numbers
# Score = 0.21  ←  below threshold 0.35  →  NO MATCH ❌
    # ── Alert Log ──────────────────────────────────────────────────────────────

    def log_alert(
        self,
        person_name: str,
        email: str,
        dwell_seconds: int,
        person_id: Optional[int] = None,
    ):
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO alert_log (person_id, person_name, email, dwell_seconds) VALUES (?,?,?,?)",
                (person_id, person_name, email, dwell_seconds),
            )

    def get_alert_history(self, limit: int = 50) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM alert_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> Dict:
        with self._get_conn() as conn:
            p = conn.execute("SELECT COUNT(*) as c FROM persons").fetchone()["c"]
            a = conn.execute("SELECT COUNT(*) as c FROM alert_log").fetchone()["c"]
        return {"total_persons": int(p), "total_alerts": int(a)}


# ── Helpers ────────────────────────────────────────────────────────────────────

def embedding_to_blob(embedding: np.ndarray) -> bytes:
    """Utility — serialize a numpy embedding to bytes."""
    return pickle.dumps(embedding.astype(np.float32))


def _normalize(v: np.ndarray) -> np.ndarray:
    """L2 normalize a vector."""
    norm = np.linalg.norm(v)
    return v if norm < 1e-10 else v / norm
