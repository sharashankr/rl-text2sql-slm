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
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.sandbox.diagnostics import run_and_diagnose


def install_sqlite_timeout(conn: sqlite3.Connection, timeout_sec: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_sec

    def _progress() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress, 10000)


def extract_sql(text: str) -> str:
    fenced = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced[-1].strip()
    return text.strip()


def _stringify_sql(sql_val: str | list[str] | None) -> str:
    if sql_val is None:
        return ""
    if isinstance(sql_val, list):
        return "\n".join(str(s).strip() for s in sql_val if str(s).strip())
    return str(sql_val).strip()


def _format_buggy_feedback(record: dict) -> str:
    if record.get("sqlite_exec_feedback"):
        return str(record["sqlite_exec_feedback"])
    buggy_str = _stringify_sql(record.get("buggy_sql"))
    if not record.get("db_path") or not buggy_str:
        return "No SQLite execution feedback available."
    diag = run_and_diagnose(
        db_path=record["db_path"],
        sql=record["buggy_sql"],
        preprocess_sql=record.get("preprocess_sql"),
    )
    if not diag["executed"]:
        return diag["error"] or "Execution failed."
    warnings_str = ", ".join(diag["warnings"]) if diag["warnings"] else "none"
    return (
        f"Execution succeeded with {diag['row_count']} row(s) returned "
        f"(truncated={diag['truncated']}, warnings={warnings_str})."
    )


def build_repair_prompt(record: dict) -> list[dict[str, str]]:
    system_msg = (
        "You are a SQLite debugging assistant. Given a database schema, a user problem description, "
        "a broken SQL query, and execution feedback, output a corrected SQLite query inside ```sql ... ```."
    )
    buggy_str = _stringify_sql(record.get("buggy_sql"))
    feedback = _format_buggy_feedback(record)
    user_msg = (
        f"Database: {record['db_id']}\n"
        f"Schema:\n{record['schema_ddl'][:6000]}\n\n"
        f"User Issue:\n{record['human_issue']}\n\n"
        f"Broken SQL:\n{buggy_str}\n\n"
        f"SQLite Feedback:\n{feedback}\n\n"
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


_GOLD_CACHE: dict[str, tuple[bool, object]] = {}


def check_exact_execution(
    db_path: str | Path,
    pred_sql: str,
    sol_sql: str | list[str],
    preprocess_sql: list[str] | None = None,
    max_rows: int = 2000,
    timeout_sec: float = 8.0,
    cache_key: str | None = None,
) -> bool:
    def _run(sql: str | list[str]) -> tuple[bool, object]:
        with tempfile.NamedTemporaryFile(suffix=".sqlite") as tmp:
            shutil.copy2(db_path, tmp.name)
            conn = sqlite3.connect(tmp.name)
            install_sqlite_timeout(conn, timeout_sec=timeout_sec)
            try:
                for stmt in preprocess_sql or []:
                    if stmt.strip():
                        conn.executescript(stmt)
                stmts = sql if isinstance(sql, list) else [sql]
                cur = None
                for stmt in stmts:
                    if isinstance(stmt, str) and stmt.strip():
                        cur = conn.execute(stmt)
                if cur is None:
                    return False, []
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
    if cache_key and cache_key in _GOLD_CACHE:
        ok_gold, res_gold = _GOLD_CACHE[cache_key]
    else:
        ok_gold, res_gold = _run(sol_sql)
        if cache_key:
            _GOLD_CACHE[cache_key] = (ok_gold, res_gold)
    if not ok_gold:
        return False
    if res_pred == res_gold:
        return True
    if isinstance(res_pred, list) and isinstance(res_gold, list):
        return Counter(res_pred) == Counter(res_gold)
    return False

import re as _re

def extract_sql_candidate(text: str) -> str:
    if not text:
        return ""
    fenced_sql = _re.findall(r"```(?:sql|sqlite)\s*(.*?)\s*```", text, flags=_re.IGNORECASE | _re.DOTALL)
    if fenced_sql:
        return fenced_sql[-1].strip()
    fenced_any = _re.findall(r"```\s*(.*?)\s*```", text, flags=_re.DOTALL)
    if fenced_any:
        return fenced_any[-1].strip()
    cleaned = _re.sub(r"^\s*```(?:sql|sqlite)?\s*\n?", "", text.strip(), flags=_re.IGNORECASE)
    cleaned = _re.sub(r"\n?\s*```\s*$", "", cleaned)
    return cleaned.strip()



def _write_eval_report(
    out_path: Path,
    stage: str,
    model_name: str,
    device: str,
    elapsed_sec: float,
    rows: list[dict],
) -> dict:
    total = len(rows)
    executed = sum(1 for r in rows if r.get("executed"))
    clean = sum(1 for r in rows if r.get("executed") and not r.get("warnings"))
    gt_rows = [r for r in rows if r.get("ex_match") is not None]
    ex_hits = sum(1 for r in gt_rows if r.get("ex_match") is True)
    warning_counts: dict[str, int] = {}
    for r in rows:
        for w in r.get("warnings") or []:
            warning_counts[w] = warning_counts.get(w, 0) + 1

    summary = {
        "stage": stage,
        "model_name": model_name,
        "device": str(device),
        "num_tasks": total,
        "elapsed_sec": round(elapsed_sec, 2),
        "execution_validity_rate": round(executed / total, 4) if total else 0.0,
        "clean_execution_rate": round(clean / total, 4) if total else 0.0,
        "gt_evaluated_tasks": len(gt_rows),
        "exact_execution_accuracy": round(ex_hits / len(gt_rows), 4) if gt_rows else None,
        "warning_counts": dict(sorted(warning_counts.items())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def evaluate_stage0(
    input_path: Path,
    output_path: Path,
    model_name: str,
    max_samples: int,
    max_new_tokens: int,
    resume: bool = False,
    adapter_path: Path | None = None,
) -> dict:
    start_time = time.time()
    records: list[dict] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
            if max_samples > 0 and len(records) >= max_samples:
                break

    existing_by_id: dict[str, dict] = {}
    prior_elapsed = 0.0
    if resume and output_path.exists():
        try:
            saved = json.loads(output_path.read_text(encoding="utf-8"))
            for item in saved.get("results", []):
                tid = item.get("task_id")
                if tid is not None:
                    existing_by_id[str(tid)] = item
            prior_elapsed = float(saved.get("summary", {}).get("elapsed_sec") or 0.0)
        except Exception:
            existing_by_id = {}
            prior_elapsed = 0.0

    device = select_device()
    dtype = torch.float16 if device == "mps" else (torch.bfloat16 if device == "cuda" else torch.float32)

    tok_source = str(adapter_path) if adapter_path else model_name
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    results: list[dict] = []
    gt_available_count = 0

    for idx, rec in enumerate(records, start=1):
        tid = str(rec.get("task_id", idx))
        if resume and tid in existing_by_id:
            row_out = existing_by_id[tid]
            results.append(row_out)
            if row_out.get("ex_match") is not None:
                gt_available_count += 1
            continue

        messages = build_repair_prompt(rec)
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_ids = outputs[0][input_len:]
        raw_response = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred_sql = extract_sql_candidate(raw_response)

        diag = run_and_diagnose(
            db_path=rec["db_path"],
            sql=pred_sql,
            preprocess_sql=rec.get("preprocess_sql"),
        )

        sol_sql = _stringify_sql(rec.get("sol_sql"))
        ex_match: bool | None = None
        if sol_sql:
            gt_available_count += 1
            ex_match = check_exact_execution(
                db_path=rec["db_path"],
                pred_sql=pred_sql,
                sol_sql=rec.get("sol_sql"),
                preprocess_sql=rec.get("preprocess_sql"),
                cache_key=f"{rec.get('db_id')}:{tid}",
            )
        if device.type == "mps":
            torch.mps.empty_cache()

        row_out = {
            "task_id": rec.get("task_id", idx),
            "db_id": rec.get("db_id"),
            "pred_sql": pred_sql,
            "raw_response": raw_response,
            "executed": diag["executed"],
            "row_count": diag["row_count"],
            "warnings": diag["warnings"],
            "error": diag["error"],
            "ex_match": ex_match,
        }
        results.append(row_out)

        if idx % 1 == 0 or idx == len(records):
            exec_so_far = sum(1 for r in results if r.get("executed"))
            clean_so_far = sum(1 for r in results if r.get("executed") and not r.get("warnings"))
            ex_so_far = sum(1 for r in results if r.get("ex_match") is True)
            gt_so_far = sum(1 for r in results if r.get("ex_match") is not None)
            ex_str = f"{ex_so_far}/{gt_so_far}" if gt_so_far else "N/A"
            print(f"[{idx}/{len(records)}] executed={exec_so_far}, clean={clean_so_far}, ex={ex_str}")
            _write_eval_report(
                out_path=output_path,
                stage="stage0_no_sft",
                model_name=model_name,
                device=str(device),
                elapsed_sec=prior_elapsed + (time.time() - start_time),
                rows=results,
            )

    summary = _write_eval_report(
        out_path=output_path,
        stage="stage0_no_sft",
        model_name=model_name,
        device=str(device),
        elapsed_sec=prior_elapsed + (time.time() - start_time),
        rows=results,
    )
    print("Summary:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/bird_critic_val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/eval_stage0_no_sft.json"))
    parser.add_argument("--model", type=str, default="data/models/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--max-samples", type=int, default=25)
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON if present")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    evaluate_stage0(args.input, args.output, args.model, args.max_samples, args.max_new_tokens, args.resume, args.adapter)
