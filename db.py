import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


BASE_DIR = Path("/home/coconut/fastapi-orchestrator")
DB_FILE = BASE_DIR / "orchestrator.db"


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_conn():
    conn = sqlite3.connect(DB_FILE, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL")

        conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY,
            time TEXT NOT NULL,
            source TEXT NOT NULL,
            message TEXT NOT NULL,
            response TEXT DEFAULT '',
            success INTEGER DEFAULT 0,
            error TEXT DEFAULT '',
            duration_seconds REAL DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS task_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            step_index INTEGER NOT NULL,
            tool TEXT NOT NULL,
            action TEXT NOT NULL,
            result TEXT DEFAULT '',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS traces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            time TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            input_json TEXT DEFAULT '{}',
            output_json TEXT DEFAULT '{}',
            status TEXT DEFAULT 'success',
            duration_seconds REAL DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS system_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT NOT NULL,
            level TEXT NOT NULL,
            event_type TEXT NOT NULL,
            message TEXT NOT NULL,
            data_json TEXT DEFAULT '{}'
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """)

        conn.commit()


def create_task(task_id: str, source: str, message: str):
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO tasks
            (task_id, time, source, message, response, success, error, duration_seconds)
            VALUES (?, ?, ?, ?, '', 0, '', 0)
            """,
            (task_id, now_str(), source, message),
        )
        conn.commit()


def finish_task(task_id: str, response: str, success: bool, error: str, duration_seconds: float):
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE tasks
            SET response = ?, success = ?, error = ?, duration_seconds = ?
            WHERE task_id = ?
            """,
            (response, 1 if success else 0, error or "", duration_seconds, task_id),
        )
        conn.commit()


def add_task_step(task_id: str, step_index: int, tool: str, action: str, result: str):
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO task_steps
            (task_id, step_index, tool, action, result)
            VALUES (?, ?, ?, ?, ?)
            """,
            (task_id, step_index, tool, action, result),
        )
        conn.commit()


def add_trace(
    task_id: str,
    seq: int,
    actor: str,
    action: str,
    input_data: Optional[dict[str, Any]] = None,
    output_data: Optional[dict[str, Any]] = None,
    status: str = "success",
    duration_seconds: float = 0,
):
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO traces
            (task_id, seq, time, actor, action, input_json, output_json, status, duration_seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_id,
                seq,
                now_str(),
                actor,
                action,
                json.dumps(input_data or {}, ensure_ascii=False),
                json.dumps(output_data or {}, ensure_ascii=False),
                status,
                duration_seconds or 0,
            ),
        )
        conn.commit()


def list_tasks(limit: int = 50):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT task_id, time, source, message, response, success, error, duration_seconds
            FROM tasks
            ORDER BY time DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(r) for r in rows]


def get_task(task_id: str) -> Optional[dict]:
    with get_conn() as conn:
        task = conn.execute(
            """
            SELECT task_id, time, source, message, response, success, error, duration_seconds
            FROM tasks
            WHERE task_id = ?
            """,
            (task_id,),
        ).fetchone()

        if not task:
            return None

        steps = conn.execute(
            """
            SELECT step_index, tool, action, result, created_at
            FROM task_steps
            WHERE task_id = ?
            ORDER BY step_index ASC
            """,
            (task_id,),
        ).fetchall()

        traces = conn.execute(
            """
            SELECT id, seq, time, actor, action, input_json, output_json, status, duration_seconds
            FROM traces
            WHERE task_id = ?
            ORDER BY seq ASC, id ASC
            """,
            (task_id,),
        ).fetchall()

    data = dict(task)
    data["steps"] = [dict(s) for s in steps]
    data["traces"] = []

    for r in traces:
        item = dict(r)

        try:
            item["input"] = json.loads(item.pop("input_json") or "{}")
        except Exception:
            item["input"] = {}

        try:
            item["output"] = json.loads(item.pop("output_json") or "{}")
        except Exception:
            item["output"] = {}

        data["traces"].append(item)

    return data


def list_recent_traces(limit: int = 200):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, task_id, seq, time, actor, action, input_json, output_json, status, duration_seconds
            FROM traces
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    traces = []

    for r in rows:
        item = dict(r)

        try:
            item["input"] = json.loads(item.pop("input_json") or "{}")
        except Exception:
            item["input"] = {}

        try:
            item["output"] = json.loads(item.pop("output_json") or "{}")
        except Exception:
            item["output"] = {}

        traces.append(item)

    return traces


def count_tasks() -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()
    return int(row["c"])


def log_event(event_type: str, message: str, level: str = "INFO", data: Optional[dict[str, Any]] = None):
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO system_events
            (time, level, event_type, message, data_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now_str(), level, event_type, message, json.dumps(data or {}, ensure_ascii=False)),
        )
        conn.commit()


def list_events(limit: int = 100):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, time, level, event_type, message, data_json
            FROM system_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    events = []

    for r in rows:
        item = dict(r)
        try:
            item["data"] = json.loads(item.pop("data_json") or "{}")
        except Exception:
            item["data"] = {}
        events.append(item)

    return events


def set_setting(key: str, value: str):
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (key, value, now_str()),
        )
        conn.commit()


def list_settings():
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT key, value, updated_at
            FROM settings
            ORDER BY key ASC
            """
        ).fetchall()

    return [dict(r) for r in rows]
