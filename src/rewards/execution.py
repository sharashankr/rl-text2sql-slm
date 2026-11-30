"""Binary result equivalence for BIRD-CRITIC single-query retrieval tasks."""

import shutil
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import sqlparse
from sqlparse import tokens


@dataclass
class Result:
    rows: list[tuple]
    columns: int


@dataclass
class Reference:
    result: Result
    ordered: bool


def _query_authorizer(action, first, second, database, trigger):
    if action in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second not in {
        "load_extension", "readfile", "writefile", "fts3_tokenizer",
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _query(path: Path, sql: str, setup: list[str], timeout: float, max_rows: int) -> Result:
    deadline = time.monotonic() + timeout
    with TemporaryDirectory(prefix="bird-critic-") as temp:
        db = path.resolve(strict=True)
        if setup:
            snapshot = Path(temp) / "task.sqlite"
            shutil.copyfile(db, snapshot)
            db = snapshot
        uri = db.as_uri() + ("?mode=rw" if setup else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as conn:
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            for statement in setup:
                conn.executescript(statement)
            conn.execute("PRAGMA query_only = ON")
            conn.set_authorizer(_query_authorizer)
            cursor = conn.execute(sql)
            if cursor.description is None:
                raise ValueError("Expected a result set")
            rows = cursor.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                raise ValueError("Result exceeded the row budget")
            return Result(rows, len(cursor.description))


class ExecutionReward:
    def __init__(self, timeout: float = 15.0, max_rows: int = 100_000):
        self.timeout = timeout
        self.max_rows = max_rows

    def query(self, record: dict, sql: str) -> Result:
        return _query(Path(record["db_path"]), sql, record.get("preprocess_sql") or [],
                      self.timeout, self.max_rows)

    def reference(self, record: dict) -> tuple[Reference | None, str | None]:
        sql = record["sol_sql"]
        if record["category"] != "Query" or not record["is_read_only"] or len(sql) != 1:
            return None, "Outside single-query retrieval subset"
        try:
            result = self.query(record, sql[0])
        except (sqlite3.Error, ValueError) as exc:
            return None, f"Gold execution failed: {exc}"
        ordered = any(
            token.ttype in tokens.Keyword and token.normalized.split() == ["ORDER", "BY"]
            for token in sqlparse.parse(sql[0])[0].tokens
        )
        return Reference(result, ordered), None

    def score(self, record: dict, sql: str, gold: Reference) -> tuple[int, str | None]:
        if not sql.strip():
            return 0, "Empty SQL"
        try:
            result = self.query(record, sql)
        except (sqlite3.Error, ValueError) as exc:
            return 0, str(exc)
        if result.columns != gold.result.columns:
            return 0, None
        if gold.ordered:
            return int(result.rows == gold.result.rows), None
        return int(Counter(result.rows) == Counter(gold.result.rows)), None
