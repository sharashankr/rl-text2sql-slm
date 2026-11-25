import argparse
import json
import re
import shutil
import sqlite3
import tempfile
import time
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.sandbox.diagnostics import run_and_diagnose


def extract_sql(text: str) -> str:
    fenced = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced[-1].strip()
    return text.strip()


def build_repair_prompt(record: dict) -> list[dict[str, str]]:
    system_msg = (
        "You are a SQLite debugging assistant. Given a database schema, a user problem description, "
        "a broken SQL query, and execution feedback, output a corrected SQLite query inside ```sql ... ```."
    )
    user_msg = (
        f"Database: {record['db_id']}\n"
        f"Schema:\n{record['schema_ddl'][:6000]}\n\n"
        f"User Issue:\n{record['human_issue']}\n\n"
        f"Broken SQL:\n{record['buggy_sql']}\n\n"
        f"SQLite Feedback:\n{record['sqlite_exec_feedback']}\n\n"
        "Provide the corrected SQLite query."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(repr(v) for v in row) for row in rows]


def check_exact_execution(
    db_path: str | Path,
    pred_sql: str,
    sol_sql: str,
    preprocess_sql: list[str] | None = None,
    max_rows: int = 2000,
) -> bool:
    def _run(sql: str) -> tuple[bool, list[tuple]]:
        with tempfile.NamedTemporaryFile(suffix=".sqlite") as tmp:
            shutil.copy2(db_path, tmp.name)
            conn = sqlite3.connect(tmp.name)
            try:
                for stmt in preprocess_sql or []:
                    if stmt.strip():
                        conn.executescript(stmt)
                cur = conn.execute(sql)
                if cur.description is None:
                    conn.commit()
                    tables = [
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                        ).fetchall()
                    ]
                    snapshot = []
                    for tbl in tables:
                        tbl_rows = conn.execute(f'SELECT * FROM "{tbl}" LIMIT {max_rows}').fetchall()
                        snapshot.append((tbl, tuple(sorted(normalize_rows(tbl_rows)))))
                    return True, snapshot
                rows = cur.fetchmany(max_rows)
                return True, normalize_rows(rows)
            except Exception:
                return False, []
            finally:
                conn.close()

    ok_pred, res_pred = _run(pred_sql)
    if not ok_pred:
        return False
    ok_gold, res_gold = _run(sol_sql)
    if not ok_gold:
        return False
    if res_pred == res_gold:
        return True
    return Counter(res_pred) == Counter(res_gold)


def evaluate_stage0(
    input_jsonl: Path,
    output_json: Path,
    model_name: str,
    max_samples: int | None = None,
    max_new_tokens: int = 256,
) -> None:
    device = select_device()
    dtype = torch.float16 if device.type in {"cuda", "mps"} else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()

    records = [
        json.loads(line)
        for line in input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_samples is not None:
        records = records[:max_samples]

    results = []
    warning_counts = Counter()
    executed_count = 0
    clean_exec_count = 0
    gt_available_count = 0
    exact_match_count = 0
    t0 = time.time()

    for idx, rec in enumerate(records):
        messages = build_repair_prompt(rec)
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
        raw_response = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        pred_sql = extract_sql(raw_response)

        diag = run_and_diagnose(
            db_path=rec["db_path"],
            sql=pred_sql,
            preprocess_sql=rec.get("preprocess_sql"),
        )
        if diag["executed"]:
            executed_count += 1
            if not diag["warnings"]:
                clean_exec_count += 1
        for w in diag["warnings"]:
            warning_counts[w] += 1

        sol_sql = (rec.get("sol_sql") or "").strip()
        ex_match: bool | None = None
        if sol_sql:
            gt_available_count += 1
            ex_match = check_exact_execution(
                db_path=rec["db_path"],
                pred_sql=pred_sql,
                sol_sql=sol_sql,
                preprocess_sql=rec.get("preprocess_sql"),
            )
            if ex_match:
                exact_match_count += 1

        results.append(
            {
                "task_id": rec["task_id"],
                "db_id": rec["db_id"],
                "pred_sql": pred_sql,
                "diag": diag,
                "exact_match": ex_match,
            }
        )
        if (idx + 1) % 10 == 0 or (idx + 1) == len(records):
            print(
                f"[{idx + 1}/{len(records)}] executed={executed_count}, "
                f"clean={clean_exec_count}, ex={exact_match_count}/{gt_available_count}"
            )

    elapsed = round(time.time() - t0, 2)
    total = max(len(results), 1)
    summary = {
        "stage": "stage0_no_sft",
        "model_name": model_name,
        "device": str(device),
        "num_tasks": len(results),
        "elapsed_sec": elapsed,
        "execution_validity_rate": round(executed_count / total, 4),
        "clean_execution_rate": round(clean_exec_count / total, 4),
        "gt_evaluated_tasks": gt_available_count,
        "exact_execution_accuracy": (
            round(exact_match_count / gt_available_count, 4) if gt_available_count > 0 else None
        ),
        "warning_counts": dict(warning_counts),
        "results": results,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Summary:", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/bird_critic_val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/eval_stage0_no_sft.json"))
    parser.add_argument("--model", type=str, default="data/models/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--max-samples", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    evaluate_stage0(args.input, args.output, args.model, args.max_samples, args.max_new_tokens)
