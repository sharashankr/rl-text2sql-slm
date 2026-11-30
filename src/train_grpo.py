"""Continue from an SFT LoRA adapter with a binary SQL execution reward."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.prepare_bird_critic import DATA, MODEL, read_jsonl


def main() -> None:
    started_at = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=DATA / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=DATA / "val.jsonl")
    parser.add_argument("--output", type=Path, default=Path("outputs/bird_critic/grpo"))
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--eval-steps", type=int, default=25,
                        help="Optimizer steps between validation and checkpoint saves")
    args = parser.parse_args()
    if min(args.max_steps, args.max_completion_length, args.eval_steps) < 1:
        parser.error("Step counts and maximum completion length must be positive.")
    checkpoint_interval = min(args.eval_steps, args.max_steps)

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from src.evaluate import build_repair_prompt, extract_sql_candidate
    from src.rewards.execution import ExecutionReward

    train = read_jsonl(args.train_file)
    validation = read_jsonl(args.val_file)
    if {r["db_id"] for r in train}.intersection(r["db_id"] for r in validation):
        parser.error("Training and validation must use different databases.")

    scorer = ExecutionReward()
    references = {}

    def examples(rows: list[dict]) -> Dataset:
        items = []
        for record in rows:
            reference, _ = scorer.reference(record)
            if reference is None:
                continue
            task_id = record["task_id"]
            references[task_id] = record, reference
            items.append({"task_id": task_id, "prompt": build_repair_prompt(record)})
        if not items:
            raise ValueError("No tasks qualify for result-based reward in this split.")
        print(f"Execution reward enabled on {len(items)}/{len(rows)} tasks", flush=True)
        return Dataset.from_list(items)

    train_dataset = examples(train)
    eval_dataset = examples(validation)

    def binary_execution_reward(completions, task_id, **kwargs):
        rewards = []
        for completion, identifier in zip(completions, task_id, strict=True):
            record, gold = references[identifier]
            sql = extract_sql_candidate(completion[0]["content"])
            reward, _ = scorer.score(record, sql, gold)
            rewards.append(float(reward))
        return rewards

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if bf16 else torch.float32,
    )
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)

    config = GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.max_steps,
        learning_rate=5e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=2,
        num_generations=4,
        num_generations_eval=2,
        max_completion_length=args.max_completion_length,
        temperature=0.8,
        beta=0.0,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=checkpoint_interval,
        save_steps=checkpoint_interval,
        load_best_model_at_end=True,
        metric_for_best_model="reward",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=1,
        report_to="none",
        seed=42,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=binary_execution_reward,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=config,
    )
    training = trainer.train()
    trainer.save_model(str(args.output / "best"))
    tokenizer.save_pretrained(args.output / "best")
    elapsed = round(perf_counter() - started_at, 3)
    (args.output / "run_metrics.json").write_text(
        json.dumps({**training.metrics, "wall_seconds": elapsed}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"GRPO wall time: {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
