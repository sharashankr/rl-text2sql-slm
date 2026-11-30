"""Join BIRD-CRITIC SQLite labels onto the existing database-disjoint split."""

import argparse
import json
from pathlib import Path

MODEL = "data/models/Qwen2.5-Coder-1.5B-Instruct"
DATA = Path("data/processed/bird_critic")
SPLITS = ("train", "val", "test")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index_rows(path: Path, key: str) -> dict:
    rows = read_jsonl(path)
    index = {row[key]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key} in {path}")
    return index


def prepare(source: Path, public: Path, solutions: Path, output: Path) -> None:
    raw = index_rows(public, "instance_id")
    gold = index_rows(solutions, "instance_id")
    if raw.keys() != gold.keys():
        raise ValueError("Public and gold task IDs differ")

    visited = set()
    databases = set()
    splits = {}
    for split in SPLITS:
        records = index_rows(source / f"bird_critic_{split}.jsonl", "task_id")
        groups = {row["db_id"] for row in records.values()}
        if not records or visited.intersection(records) or databases.intersection(groups):
            raise ValueError(f"Empty or overlapping split: {split}")
        visited.update(records)
        databases.update(groups)
        splits[split] = []
        for task_id, row in records.items():
            if row["db_id"] != raw[task_id]["db_id"] or not Path(row["db_path"]).is_file():
                raise ValueError(f"Database mismatch or missing file for {task_id}")
            label = gold[task_id]
            if not label["sol_sql"] or not label["test_cases"]:
                raise ValueError(f"Missing reference for {task_id}")
            splits[split].append({
                **row,
                "buggy_sql": raw[task_id]["issue_sql"],
                "sqlite_exec_feedback": row["sqlite_exec_feedback"][:2000],
                "category": raw[task_id]["category"],
                "sol_sql": label["sol_sql"],
                "test_cases": label["test_cases"],
            })
        print(f"{split}: {len(records)} tasks across {len(groups)} databases")
    if visited != raw.keys():
        raise ValueError("Splits must cover every public task exactly once")

    output.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        target = output / f"{split}.jsonl"
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed"))
    parser.add_argument("--public", type=Path, default=Path("data/raw/bird_critic_hf/sqlite-00000-of-00001.jsonl"))
    parser.add_argument("--solutions", type=Path, default=Path("data/raw/bird_critic_sqlite_sol/sqlite_sol.jsonl"))
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    prepare(args.source, args.public, args.solutions, args.output)
