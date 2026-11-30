import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.rewards.execution import ExecutionReward


class ExecutionRewardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "test.sqlite"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.executescript("CREATE TABLE t (value); INSERT INTO t VALUES (1), (1), (2);")
        self.record = {"db_path": path, "category": "Query", "is_read_only": True}

    def score(self, gold_sql, candidate, *, max_rows=100):
        scorer = ExecutionReward(max_rows=max_rows)
        record = {**self.record, "sol_sql": [gold_sql]}
        gold, error = scorer.reference(record)
        self.assertIsNone(error)
        return scorer.score(record, candidate, gold)[0]

    def test_unordered_comparison_preserves_duplicates(self):
        self.assertEqual(self.score("SELECT value FROM t", "SELECT value FROM t ORDER BY value DESC"), 1)
        self.assertEqual(self.score("SELECT value FROM t", "SELECT DISTINCT value FROM t"), 0)

    def test_ordered_comparison_distinguishes_row_order(self):
        self.assertEqual(self.score("SELECT value FROM t ORDER\nBY value", "SELECT value FROM t ORDER BY value DESC"), 0)

    def test_extra_rows_fail_instead_of_comparing_a_matching_prefix(self):
        self.assertEqual(self.score("SELECT value FROM t LIMIT 2", "SELECT value FROM t", max_rows=2), 0)

    def test_empty_results_have_a_column_count(self):
        self.assertEqual(self.score("SELECT value FROM t WHERE 0", "SELECT value, value FROM t WHERE 0"), 0)

    def test_candidate_must_return_query_rows(self):
        for candidate in ("", "SELECT bad_column FROM t", "DELETE FROM t RETURNING value"):
            with self.subTest(candidate=candidate):
                self.assertEqual(self.score("SELECT value FROM t", candidate), 0)
