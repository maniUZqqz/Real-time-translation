"""
Database models and manager for the web application.
Users, translations, plans, API keys.
"""

import hashlib
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "translator.db")
_lock = threading.Lock()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            daily_char_limit INTEGER NOT NULL DEFAULT 5000,
            monthly_char_limit INTEGER NOT NULL DEFAULT 100000,
            engines TEXT NOT NULL DEFAULT 'google',
            voice_enabled INTEGER NOT NULL DEFAULT 1,
            price_monthly REAL NOT NULL DEFAULT 0,
            is_active INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            display_name TEXT NOT NULL DEFAULT '',
            plan_id INTEGER NOT NULL DEFAULT 1,
            api_key TEXT UNIQUE,
            is_admin INTEGER NOT NULL DEFAULT 0,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            last_login TEXT,
            FOREIGN KEY (plan_id) REFERENCES plans(id)
        );

        CREATE TABLE IF NOT EXISTS translations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            source_text TEXT NOT NULL,
            translated_text TEXT NOT NULL,
            source_lang TEXT NOT NULL,
            target_lang TEXT NOT NULL,
            engine TEXT NOT NULL,
            char_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS usage_daily (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            chars_used INTEGER NOT NULL DEFAULT 0,
            translation_count INTEGER NOT NULL DEFAULT 0,
            UNIQUE(user_id, date),
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS glossary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            term TEXT NOT NULL,
            translation TEXT NOT NULL,
            source_lang TEXT DEFAULT '',
            target_lang TEXT DEFAULT '',
            UNIQUE(user_id, term),
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE INDEX IF NOT EXISTS idx_translations_user ON translations(user_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_usage_user_date ON usage_daily(user_id, date);
    """)

    # Seed default plans
    existing = conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0]
    if existing == 0:
        conn.executescript("""
            INSERT INTO plans (name, display_name, daily_char_limit, monthly_char_limit, engines, voice_enabled, price_monthly)
            VALUES
                ('free', 'Free', 5000, 100000, 'google', 1, 0),
                ('pro', 'Pro', 50000, 1000000, 'google,local_ai,api_ai', 1, 9.99),
                ('enterprise', 'Enterprise', 500000, 10000000, 'google,local_ai,api_ai', 1, 49.99);
        """)

    # Seed admin user if none exists
    admin = conn.execute("SELECT COUNT(*) FROM users WHERE is_admin=1").fetchone()[0]
    if admin == 0:
        salt = secrets.token_hex(16)
        pw_hash = _hash_password("admin123", salt)
        api_key = "trpro_" + secrets.token_hex(24)
        conn.execute(
            """INSERT INTO users (username, email, password_hash, salt, display_name, plan_id, api_key, is_admin, created_at)
               VALUES (?, ?, ?, ?, ?, 3, ?, 1, ?)""",
            ("admin", "admin@translator.local", pw_hash, salt, "Administrator", api_key, datetime.now().isoformat())
        )

    conn.commit()
    conn.close()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100000).hex()


# ═══════════════════════════════════════
#  User Operations
# ═══════════════════════════════════════

def create_user(username: str, email: str, password: str, display_name: str = "") -> dict:
    with _lock:
        conn = get_db()
        try:
            salt = secrets.token_hex(16)
            pw_hash = _hash_password(password, salt)
            api_key = "trpro_" + secrets.token_hex(24)
            display = display_name or username

            conn.execute(
                """INSERT INTO users (username, email, password_hash, salt, display_name, plan_id, api_key, created_at)
                   VALUES (?, ?, ?, ?, ?, 1, ?, ?)""",
                (username, email, pw_hash, salt, display, api_key, datetime.now().isoformat())
            )
            conn.commit()
            user = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            return dict(user)
        except sqlite3.IntegrityError as e:
            if "username" in str(e):
                raise ValueError("Username already exists")
            elif "email" in str(e):
                raise ValueError("Email already exists")
            raise
        finally:
            conn.close()


def authenticate(username: str, password: str) -> dict | None:
    conn = get_db()
    try:
        user = conn.execute("SELECT * FROM users WHERE username=? AND is_active=1", (username,)).fetchone()
        if not user:
            return None
        pw_hash = _hash_password(password, user["salt"])
        if pw_hash != user["password_hash"]:
            return None
        conn.execute("UPDATE users SET last_login=? WHERE id=?", (datetime.now().isoformat(), user["id"]))
        conn.commit()
        return dict(user)
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> dict | None:
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_user_by_api_key(api_key: str) -> dict | None:
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM users WHERE api_key=? AND is_active=1", (api_key,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_all_users() -> list:
    conn = get_db()
    try:
        rows = conn.execute("""
            SELECT u.*, p.display_name as plan_name
            FROM users u JOIN plans p ON u.plan_id = p.id
            ORDER BY u.created_at DESC
        """).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_user_plan(user_id: int, plan_id: int):
    with _lock:
        conn = get_db()
        try:
            conn.execute("UPDATE users SET plan_id=? WHERE id=?", (plan_id, user_id))
            conn.commit()
        finally:
            conn.close()


def toggle_user_active(user_id: int):
    with _lock:
        conn = get_db()
        try:
            conn.execute("UPDATE users SET is_active = CASE WHEN is_active=1 THEN 0 ELSE 1 END WHERE id=?", (user_id,))
            conn.commit()
        finally:
            conn.close()


def regenerate_api_key(user_id: int) -> str:
    with _lock:
        conn = get_db()
        try:
            new_key = "trpro_" + secrets.token_hex(24)
            conn.execute("UPDATE users SET api_key=? WHERE id=?", (new_key, user_id))
            conn.commit()
            return new_key
        finally:
            conn.close()


# ═══════════════════════════════════════
#  Translation & Usage
# ═══════════════════════════════════════

def save_translation(user_id: int, source_text: str, translated_text: str,
                     source_lang: str, target_lang: str, engine: str):
    with _lock:
        conn = get_db()
        try:
            char_count = len(source_text)
            now = datetime.now()
            conn.execute(
                """INSERT INTO translations (user_id, source_text, translated_text, source_lang, target_lang, engine, char_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, source_text, translated_text, source_lang, target_lang, engine, char_count, now.isoformat())
            )
            today = now.strftime("%Y-%m-%d")
            conn.execute(
                """INSERT INTO usage_daily (user_id, date, chars_used, translation_count)
                   VALUES (?, ?, ?, 1)
                   ON CONFLICT(user_id, date)
                   DO UPDATE SET chars_used = chars_used + ?, translation_count = translation_count + 1""",
                (user_id, today, char_count, char_count)
            )
            conn.commit()
        finally:
            conn.close()


def get_user_usage(user_id: int) -> dict:
    conn = get_db()
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        month_start = datetime.now().strftime("%Y-%m-01")

        daily = conn.execute(
            "SELECT COALESCE(SUM(chars_used),0) as chars, COALESCE(SUM(translation_count),0) as count FROM usage_daily WHERE user_id=? AND date=?",
            (user_id, today)
        ).fetchone()

        monthly = conn.execute(
            "SELECT COALESCE(SUM(chars_used),0) as chars, COALESCE(SUM(translation_count),0) as count FROM usage_daily WHERE user_id=? AND date>=?",
            (user_id, month_start)
        ).fetchone()

        total = conn.execute(
            "SELECT COUNT(*) as count, COALESCE(SUM(char_count),0) as chars FROM translations WHERE user_id=?",
            (user_id,)
        ).fetchone()

        return {
            "daily_chars": daily["chars"],
            "daily_count": daily["count"],
            "monthly_chars": monthly["chars"],
            "monthly_count": monthly["count"],
            "total_chars": total["chars"],
            "total_count": total["count"],
        }
    finally:
        conn.close()


def check_usage_limit(user_id: int) -> tuple[bool, str]:
    """Check if user is within their plan limits. Returns (allowed, message)."""
    conn = get_db()
    try:
        user = conn.execute(
            "SELECT u.*, p.daily_char_limit, p.monthly_char_limit, p.engines FROM users u JOIN plans p ON u.plan_id=p.id WHERE u.id=?",
            (user_id,)
        ).fetchone()

        if not user:
            return False, "User not found"

        usage = get_user_usage(user_id)

        if usage["daily_chars"] >= user["daily_char_limit"]:
            return False, f"Daily limit reached ({user['daily_char_limit']:,} chars)"

        if usage["monthly_chars"] >= user["monthly_char_limit"]:
            return False, f"Monthly limit reached ({user['monthly_char_limit']:,} chars)"

        return True, "OK"
    finally:
        conn.close()


def get_user_translations(user_id: int, query: str = "", limit: int = 50, offset: int = 0) -> list:
    conn = get_db()
    try:
        if query:
            rows = conn.execute(
                """SELECT * FROM translations WHERE user_id=? AND (source_text LIKE ? OR translated_text LIKE ?)
                   ORDER BY created_at DESC LIMIT ? OFFSET ?""",
                (user_id, f"%{query}%", f"%{query}%", limit, offset)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM translations WHERE user_id=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (user_id, limit, offset)
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ═══════════════════════════════════════
#  Plans
# ═══════════════════════════════════════

def get_all_plans() -> list:
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM plans WHERE is_active=1 ORDER BY price_monthly").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_plan(plan_id: int) -> dict | None:
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ═══════════════════════════════════════
#  Glossary
# ═══════════════════════════════════════

def get_user_glossary(user_id: int) -> list:
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM glossary WHERE user_id=? ORDER BY term", (user_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def add_glossary_entry(user_id: int, term: str, translation: str):
    with _lock:
        conn = get_db()
        try:
            conn.execute(
                """INSERT INTO glossary (user_id, term, translation) VALUES (?, ?, ?)
                   ON CONFLICT(user_id, term) DO UPDATE SET translation=?""",
                (user_id, term.lower(), translation, translation)
            )
            conn.commit()
        finally:
            conn.close()


def delete_glossary_entry(user_id: int, entry_id: int):
    with _lock:
        conn = get_db()
        try:
            conn.execute("DELETE FROM glossary WHERE id=? AND user_id=?", (entry_id, user_id))
            conn.commit()
        finally:
            conn.close()


# ═══════════════════════════════════════
#  Admin Stats
# ═══════════════════════════════════════

def get_admin_stats() -> dict:
    conn = get_db()
    try:
        users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        active = conn.execute("SELECT COUNT(*) FROM users WHERE is_active=1").fetchone()[0]
        total_trans = conn.execute("SELECT COUNT(*) FROM translations").fetchone()[0]
        total_chars = conn.execute("SELECT COALESCE(SUM(char_count),0) FROM translations").fetchone()[0]
        today = datetime.now().strftime("%Y-%m-%d")
        today_trans = conn.execute(
            "SELECT COALESCE(SUM(translation_count),0) FROM usage_daily WHERE date=?", (today,)
        ).fetchone()[0]
        today_chars = conn.execute(
            "SELECT COALESCE(SUM(chars_used),0) FROM usage_daily WHERE date=?", (today,)
        ).fetchone()[0]

        engines = conn.execute(
            "SELECT engine, COUNT(*) as cnt FROM translations GROUP BY engine ORDER BY cnt DESC"
        ).fetchall()

        return {
            "total_users": users,
            "active_users": active,
            "total_translations": total_trans,
            "total_characters": total_chars,
            "today_translations": today_trans,
            "today_characters": today_chars,
            "engines": {r["engine"]: r["cnt"] for r in engines},
        }
    finally:
        conn.close()
