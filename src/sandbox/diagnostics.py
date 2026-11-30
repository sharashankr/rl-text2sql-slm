import shutil
import sqlite3
import tempfile
import time
from pathlib import Path


def _normalize_sql_list(sql: str | list[str] | None) -> list[str]:
    if sql is None:
        return []
    if isinstance(sql, list):
        return [stmt.strip() for stmt in sql if isinstance(stmt, str) and stmt.strip()]
    if isinstance(sql, str) and sql.strip():
        return [sql.strip()]
    return []


def install_sqlite_timeout(conn: sqlite3.Connection, timeout_sec: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_sec

    def _progress() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress, 10000)


def run_and_diagnose(
    db_path: str | Path,
    sql: str | list[str] | None,
    preprocess_sql: str | list[str] | None = None,
    max_rows: int = 500,
    timeout_sec: float = 8.0,
) -> dict:
    db_file = Path(db_path)
    stmts = _normalize_sql_list(sql)
    if not stmts:
        return {
            "executed": False,
            "error": "Empty SQL candidate",
            "row_count": 0,
            "warnings": ["empty_sql"],
        }

    setup_stmts = _normalize_sql_list(preprocess_sql)

    with tempfile.NamedTemporaryFile(suffix=".sqlite") as tmp:
        shutil.copy2(db_file, tmp.name)
        conn = sqlite3.connect(tmp.name)
        install_sqlite_timeout(conn, timeout_sec=timeout_sec)
        try:
            for prep in setup_stmts:
                conn.executescript(prep)

            last_cur = None
            for stmt in stmts:
                last_cur = conn.execute(stmt)

            is_select = last_cur is not None and last_cur.description is not None
            rows = last_cur.fetchmany(max_rows + 1) if is_select else []
            truncated = len(rows) > max_rows
            if truncated:
                rows = rows[:max_rows]

            warnings: list[str] = []
            if is_select:
                if len(rows) == 0:
                    warnings.append("empty_result")
                if truncated:
                    warnings.append("row_explosion")
                hashable_rows = [tuple(repr(v) for v in r) for r in rows]
                if len(hashable_rows) != len(set(hashable_rows)):
                    warnings.append("duplicate_rows")

            return {
                "executed": True,
                "error": None,
                "row_count": len(rows),
                "truncated": truncated,
                "warnings": warnings,
            }
        except Exception as exc:
            return {
                "executed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "row_count": 0,
                "warnings": ["execution_error"],
            }
        finally:
            conn.close()
