"""
Translation history with SQLite storage.
Persistent, searchable, exportable.
"""

import os
import sqlite3
import threading
from datetime import datetime

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.db")


class History:
    """Thread-safe SQLite translation history."""

    _lock = threading.Lock()

    @classmethod
    def _connect(cls):
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        conn.execute("""
            CREATE TABLE IF NOT EXISTS translations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                engine TEXT NOT NULL,
                char_count INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp ON translations(timestamp DESC)
        """)
        conn.commit()
        return conn

    @classmethod
    def add(cls, source_text: str, translated_text: str,
            source_lang: str, target_lang: str, engine: str):
        with cls._lock:
            conn = cls._connect()
            try:
                conn.execute(
                    """INSERT INTO translations
                       (timestamp, source_text, translated_text, source_lang, target_lang, engine, char_count)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        source_text,
                        translated_text,
                        source_lang,
                        target_lang,
                        engine,
                        len(source_text),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    @classmethod
    def search(cls, query: str = "", limit: int = 50, offset: int = 0) -> list:
        with cls._lock:
            conn = cls._connect()
            try:
                if query:
                    rows = conn.execute(
                        """SELECT * FROM translations
                           WHERE source_text LIKE ? OR translated_text LIKE ?
                           ORDER BY timestamp DESC LIMIT ? OFFSET ?""",
                        (f"%{query}%", f"%{query}%", limit, offset),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM translations ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                        (limit, offset),
                    ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    @classmethod
    def get_recent(cls, limit: int = 20) -> list:
        return cls.search("", limit)

    @classmethod
    def get_stats(cls) -> dict:
        with cls._lock:
            conn = cls._connect()
            try:
                row = conn.execute(
                    """SELECT
                         COUNT(*) as total,
                         COALESCE(SUM(char_count), 0) as total_chars
                       FROM translations"""
                ).fetchone()
                engines = conn.execute(
                    """SELECT engine, COUNT(*) as cnt
                       FROM translations GROUP BY engine ORDER BY cnt DESC"""
                ).fetchall()
                return {
                    "total_translations": row["total"],
                    "total_characters": row["total_chars"],
                    "engines": {r["engine"]: r["cnt"] for r in engines},
                }
            finally:
                conn.close()

    @classmethod
    def export_txt(cls, filepath: str, limit: int = 0):
        entries = cls.search("", limit=limit if limit > 0 else 999999)
        with open(filepath, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(f"[{e['timestamp']}] ({e['engine']}) {e['source_lang']}->{e['target_lang']}\n")
                f.write(f"  Source: {e['source_text']}\n")
                f.write(f"  Translation: {e['translated_text']}\n")
                f.write("-" * 60 + "\n")

    @classmethod
    def export_csv(cls, filepath: str, limit: int = 0):
        import csv
        entries = cls.search("", limit=limit if limit > 0 else 999999)
        with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Source Lang", "Target Lang", "Engine", "Source", "Translation"])
            for e in entries:
                writer.writerow([
                    e["timestamp"], e["source_lang"], e["target_lang"],
                    e["engine"], e["source_text"], e["translated_text"],
                ])

    @classmethod
    def clear_all(cls):
        with cls._lock:
            conn = cls._connect()
            try:
                conn.execute("DELETE FROM translations")
                conn.commit()
            finally:
                conn.close()

    @classmethod
    def delete_one(cls, entry_id: int):
        with cls._lock:
            conn = cls._connect()
            try:
                conn.execute("DELETE FROM translations WHERE id = ?", (entry_id,))
                conn.commit()
            finally:
                conn.close()
