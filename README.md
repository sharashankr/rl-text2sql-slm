# RL for Text-to-SQL with Small Language Models (Sep 2026 – Mar 2027)

Self-correcting Text-to-SQL system on a 1.5B-parameter model (`Qwen2.5-Coder-1.5B`) that generates a SQL query, repairs it from SQLite execution results and automated logic diagnostics (empty results, duplicate rows, join/cardinality anomalies), and selects the strongest candidate via execution feedback.

## Scope & Targets
- **Benchmarks:** Spider (~70% target) and BIRD (~50% target)
- **RL & Memory:** The GRPO optimization target is roughly 4.2 GB of peak CUDA VRAM on a 16 GB T4. The current pipeline uses LoRA, gradient checkpointing, and gradient accumulation. QLoRA and chunked computation are planned for the T4 optimization pass. The target has yet to be measured.

## BIRD-CRITIC SQLite in VS Code

Open this repository in VS Code and run the commands from its integrated terminal. Select the Python environment you want to use and install the dependencies for this workflow.

```bash
python -m pip install torch transformers peft accelerate datasets sqlparse "trl==0.29.0"
```

The commands use the local Qwen2.5-Coder-1.5B-Instruct weights and the existing BIRD-CRITIC files under `data/`. Preparation joins labels by task ID, checks database separation, and writes 353 training, 70 validation, and 77 test examples to `data/processed/bird_critic/`.

```bash
# 1. Prepare the existing split and attach the official references.
time python -m src.prepare_bird_critic

# 2. Run the base model on the held-out test set.
python -m src.benchmark_bird_critic --output outputs/bird_critic/zero_shot.json --resume

# 3. Train LoRA on BIRD-CRITIC and select by validation loss.
python -m src.train_sft --val-file data/processed/bird_critic/val.jsonl

# 4. Run the SFT adapter on the same test set.
python -m src.benchmark_bird_critic --adapter outputs/bird_critic/sft/best \
  --output outputs/bird_critic/post_sft.json --resume

# 5. Continue the SFT adapter with GRPO and select by validation reward.
python -m src.train_grpo --adapter outputs/bird_critic/sft/best

# 6. Run the GRPO adapter on the same test set.
python -m src.benchmark_bird_critic --adapter outputs/bird_critic/grpo/best \
  --output outputs/bird_critic/post_grpo.json --resume
```

For a quick local generation check, use a separate report so the full run has its own resume state.

```bash
python -m src.benchmark_bird_critic --max-samples 3 --max-new-tokens 64 \
  --output outputs/bird_critic/smoke.json --resume
```

Each full report contains 77 predictions and gives a numerator and denominator for local execution accuracy on single-statement retrieval tasks with an executable reference. Management and personalization tasks have predictions and a null score under this metric. The BIRD-CRITIC leaderboard uses task-specific checks for those cases. The local score is intended to compare the three experiments on the identical retrieval subset. Check that the scored task IDs agree across reports before comparing the scores.

GRPO applies the same result comparison on the eligible training and validation tasks. A correct result gets 1. A mismatch, malformed query, empty SQL, or timeout gets 0. Duplicate rows count, and a top-level `ORDER BY` in the reference makes row order part of the comparison. TRL logs `frac_reward_zero_std` to show how often every completion in a group gets the same reward.

For a shorter GRPO pilot, train for 20 updates with four candidates per prompt, cap completions at 384 tokens, and evaluate once on the full eligible validation split.

```bash
python -m src.train_grpo --adapter outputs/bird_critic/sft/best \
  --max-steps 20 --max-completion-length 384 --eval-steps 20 \
  --output outputs/bird_critic/grpo_pilot
```

For a 100-step run, `--eval-steps 50` evaluates and saves at steps 50 and 100. The completion cap applies during GRPO training and validation. Use validation reward and completion clipping to decide whether to extend the pilot. Evaluate the selected adapter with the usual test benchmark settings.

Benchmark reports save `elapsed_seconds` for each new task and `recorded_run_seconds` in the summary. Resume adds time recorded in earlier checkpoints and preserves results from older reports. Use `timed_tasks` to check timing coverage. Interrupted work since the previous checkpoint is outside the recorded total. SFT and GRPO write their wall time to `run_metrics.json` in their output directories after completing.
