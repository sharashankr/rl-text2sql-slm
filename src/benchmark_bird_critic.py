"""Generate BIRD-CRITIC repairs and score single-query retrieval by execution."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evaluate import build_repair_prompt, extract_sql_candidate, select_device
from src.prepare_bird_critic import DATA, MODEL, read_jsonl
from src.rewards.execution import ExecutionReward


def main() -> None:
    started_at = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = select_device()
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        dtype = torch.float16

    records = read_jsonl(args.input)
    if args.max_samples:
        records = records[:args.max_samples]
    config = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "model": args.model,
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "adapter_sha256": (
            hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
            if args.adapter else None
        ),
        "max_new_tokens": args.max_new_tokens,
        "task_count": len(records),
        "device": device.type,
        "dtype": str(dtype),
        "metric": "single_query_retrieval_execution_accuracy",
    }
    results = []
    prior_recorded_seconds = 0.0
    if args.output.exists():
        if not args.resume:
            parser.error("Output already exists. Use --resume or choose a new output path.")
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        results = saved["results"]
        if saved["config"] != config or [r["task_id"] for r in results] != [
            r["task_id"] for r in records[:len(results)]
        ]:
            parser.error("Saved results do not match the current run settings.")
        if len(results) == len(records):
            print(saved["summary"], flush=True)
            return
        prior_recorded_seconds = saved["summary"].get("recorded_run_seconds", 0.0)

    def save_report() -> None:
        scored = [row for row in results if row["reward"] is not None]
        hits = sum(row["reward"] for row in scored)
        summary = {
            "generated": len(results),
            "planned": len(records),
            "scored": len(scored),
            "correct": hits,
            "execution_accuracy": hits / len(scored) if scored else None,
            "recorded_run_seconds": round(prior_recorded_seconds + perf_counter() - started_at, 3),
            "timed_tasks": sum("elapsed_seconds" in row for row in results),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(
            {"config": config, "summary": summary, "results": results},
            ensure_ascii=False, indent=2,
        ) + "\n", encoding="utf-8")
        temporary.replace(args.output)
        print(summary, flush=True)

    if len(results) == len(records):
        save_report()
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device).eval()
    scorer = ExecutionReward()
    for record in records[len(results):]:
        task_started_at = perf_counter()
        inputs = tokenizer.apply_chat_template(
            build_repair_prompt(record), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                use_cache=True,
            )
        completion = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        sql = extract_sql_candidate(completion)
        reference, excluded = scorer.reference(record)
        reward, error = scorer.score(record, sql, reference) if reference else (None, None)
        results.append({
            "task_id": record["task_id"],
            "db_id": record["db_id"],
            "category": record["category"],
            "pred_sql": sql,
            "completion": completion,
            "reward": reward,
            "execution_error": error,
            "excluded_reason": excluded,
            "elapsed_seconds": round(perf_counter() - task_started_at, 3),
        })
        save_report()


if __name__ == "__main__":
    main()
