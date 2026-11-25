import shutil
import sqlite3
import tempfile
from pathlib import Path


def run_and_diagnose(
    db_path: str | Path,
    sql: str,
    preprocess_sql: list[str] | None = None,
    max_rows: int = 500,
) -> dict:
    db_file = Path(db_path)
    if not sql or not sql.strip():
        return {
            "executed": False,
            "error": "Empty SQL candidate",
            "row_count": 0,
            "warnings": ["empty_sql"],
        }

    with tempfile.NamedTemporaryFile(suffix=".sqlite") as tmp:
        shutil.copy2(db_file, tmp.name)
        conn = sqlite3.connect(tmp.name)
        try:
            for stmt in preprocess_sql or []:
                if stmt.strip():
                    conn.executescript(stmt)
            cur = conn.execute(sql)
            is_select = cur.description is not None
            rows = cur.fetchmany(max_rows + 1) if is_select else []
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
