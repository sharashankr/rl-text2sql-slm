# RL for Text-to-SQL with Small Language Models (Sep 2026 – Mar 2027)

Self-correcting Text-to-SQL system on a 1.5B-parameter model (`Qwen2.5-Coder-1.5B`) that generates a SQL query, repairs it from SQLite execution results and automated logic diagnostics (empty results, duplicate rows, join/cardinality anomalies), and selects the strongest candidate via execution feedback.

## Scope & Targets
- **Benchmarks:** Spider (~70% target) and BIRD (~50% target)
- **RL & Memory:** Group Relative Policy Optimization (GRPO) with QLoRA, gradient checkpointing, and chunked computation (~4.2 GB target VRAM footprint on a 16 GB T4)
