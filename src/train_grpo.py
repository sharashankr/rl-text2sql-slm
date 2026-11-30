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
    parser.add_argument("--save-steps", type=int,
                        help="Additionally save a training checkpoint every N optimizer steps")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    if min(args.max_steps, args.max_completion_length, args.eval_steps) < 1:
        parser.error("Step counts and maximum completion length must be positive.")
    if args.save_steps is not None and args.save_steps < 1:
        parser.error("--save-steps must be positive.")
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / "trainer_state.json").is_file():
        parser.error("--resume-from-checkpoint requires a saved training checkpoint directory.")
    checkpoint_interval = min(args.eval_steps, args.max_steps)

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from src.evaluate import build_repair_prompt, extract_sql_candidate
    from src.rewards.execution import ExecutionReward

    train = read_jsonl(args.train_file)
    validation = read_jsonl(args.val_file)
    if {r["db_id"] for r in train}.intersection(r["db_id"] for r in validation):
        parser.error("Training and validation must use different databases.")

    scorer = ExecutionReward()
    references = {}

    def examples(rows: list[dict], split: str) -> Dataset:
        items = []
        print(f"Checking execution references for {len(rows)} {split} tasks", flush=True)
        for index, record in enumerate(rows, start=1):
            reference, _ = scorer.reference(record)
            if reference is not None:
                task_id = record["task_id"]
                references[task_id] = record, reference
                items.append({"task_id": task_id, "prompt": build_repair_prompt(record)})
            if index % 25 == 0 or index == len(rows):
                print(f"[{split} references {index}/{len(rows)}] {len(items)} eligible", flush=True)
        if not items:
            raise ValueError(f"No {split} tasks qualify for result-based reward.")
        return Dataset.from_list(items)

    train_dataset = examples(train, "training")
    eval_dataset = examples(validation, "validation")

    def binary_execution_reward(completions, task_id, trainer_state, **kwargs):
        rewards = []
        show_progress = trainer_state.is_world_process_zero
        if show_progress:
            print(f"Generated {len(completions)} candidates. Scoring SQL now.", flush=True)
        for index, (completion, identifier) in enumerate(zip(completions, task_id, strict=True), start=1):
            score_started_at = perf_counter()
            record, gold = references[identifier]
            sql = extract_sql_candidate(completion[0]["content"])
            reward, _ = scorer.score(record, sql, gold)
            rewards.append(float(reward))
            if show_progress:
                print(f"[candidate {index}/{len(completions)}] task={identifier} "
                      f"reward={reward} score_time={perf_counter() - score_started_at:.2f}s",
                      flush=True)
        return rewards

    class ProgressCallback(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                print(f"[GRPO step {state.global_step + 1}/{state.max_steps}] Generating candidates",
                      flush=True)

        def on_step_end(self, training_args, state, control, **kwargs):
            if training_args.device.type == "mps":
                torch.mps.empty_cache()
            if args.save_steps and state.global_step % args.save_steps == 0:
                control.should_save = True
            if state.is_world_process_zero and control.should_evaluate:
                print(f"[GRPO step {state.global_step}/{state.max_steps}] "
                      f"Starting validation on {len(eval_dataset)} prompts", flush=True)

        def on_save(self, training_args, state, control, **kwargs):
            if state.is_world_process_zero:
                print(f"Saved training checkpoint at step {state.global_step}", flush=True)

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            # TRL adds reward to the logged metrics, but checkpoint selection reads
            # the metrics returned by evaluation.
            last_log = state.log_history[-1]
            if last_log.get("step") == state.global_step and "eval_reward" in last_log:
                metrics.setdefault("eval_reward", last_log["eval_reward"])

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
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
    dtype = torch.bfloat16 if bf16 else torch.float32
    if config.device.type == "mps":
        dtype = torch.float16
        config.dataloader_pin_memory = False
    print(f"Loading base model ({dtype}) and SFT adapter from {args.adapter} on {config.device}",
          flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=binary_execution_reward,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=config,
        callbacks=[ProgressCallback()],
    )
    training = trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
    )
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
