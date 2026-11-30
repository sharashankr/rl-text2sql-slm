import argparse
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.evaluate import _stringify_sql, build_repair_prompt, select_device
from src.prepare_bird_critic import DATA, MODEL


def _parse_sol_sql(sol_raw: object) -> str:
    if sol_raw is None:
        return ""
    if isinstance(sol_raw, str):
        try:
            parsed = json.loads(sol_raw)
        except json.JSONDecodeError:
            parsed = sol_raw
    else:
        parsed = sol_raw
    if isinstance(parsed, list):
        return "\n".join(
            statement if statement.endswith(";") else f"{statement}\n;"
            for statement in (str(item).strip() for item in parsed)
            if statement
        )
    return _stringify_sql(parsed)


class SqlRepairSftDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        tokenizer,
        max_total_len: int = 2048,
        max_samples: int = 0,
    ) -> None:
        self.examples: list[dict[str, list[int]]] = []
        self.skipped_too_long = 0
        self.skipped_empty_target = 0

        eos_id = tokenizer.eos_token_id
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                target_sql = _parse_sol_sql(rec.get("sol_sql"))
                if not target_sql:
                    self.skipped_empty_target += 1
                    continue

                msgs = build_repair_prompt(rec)
                prompt_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                completion_text = f"```sql\n{target_sql}\n```"
                if eos_id is not None and not completion_text.endswith(tokenizer.eos_token or ""):
                    completion_text = f"{completion_text}{tokenizer.eos_token}"

                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                completion_ids = tokenizer.encode(completion_text, add_special_tokens=False)
                total_len = len(prompt_ids) + len(completion_ids)

                if total_len > max_total_len:
                    self.skipped_too_long += 1
                    continue

                input_ids = prompt_ids + completion_ids
                labels = ([-100] * len(prompt_ids)) + completion_ids
                self.examples.append({"input_ids": input_ids, "labels": labels})

                if max_samples > 0 and len(self.examples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.examples[idx]


def make_collate_fn(pad_token_id: int):
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return _collate


def save_checkpoint(
    model,
    tokenizer,
    out_dir: Path,
    step: int,
    epoch: float,
    avg_loss: float,
    tag: str | None = None,
) -> Path:
    ckpt_dir = out_dir / (tag if tag else f"checkpoint-step-{step}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    meta = {
        "global_step": step,
        "epoch": round(epoch, 4),
        "avg_loss": round(avg_loss, 6),
    }
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt_dir


def sft_loss(model, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    inputs = {key: value.to(device) for key, value in batch.items()}
    if model.config.model_type == "qwen2" and batch["labels"].shape[0] == 1:
        # Keep the logit that predicts the first completion token and all later logits.
        # The prompt still participates in attention, and its labels remain masked.
        first_target = int((batch["labels"][0] != -100).nonzero()[0].item())
        start = max(first_target - 1, 0)
        labels = inputs.pop("labels")[:, start:]
        return model(**inputs, labels=labels, logits_to_keep=labels.shape[1]).loss
    return model(**inputs).loss


def main() -> None:
    started_at = time.perf_counter()
    parser = argparse.ArgumentParser(description="Stage 1 LoRA SFT for SQLite repair.")
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--train-file", type=Path, default=DATA / "train.jsonl")
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--init-adapter", type=Path,
                        help="Start from an existing LoRA adapter with a fresh optimizer and schedule")
    parser.add_argument("--output-dir", default="outputs/bird_critic/sft")
    parser.add_argument("--max-total-len", type=int, default=4096)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=216)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = select_device()
    dtype = torch.float16 if device.type in {"cuda", "mps"} else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = SqlRepairSftDataset(
        jsonl_path=args.train_file,
        tokenizer=tokenizer,
        max_total_len=args.max_total_len,
        max_samples=args.max_samples,
    )
    if len(dataset) == 0:
        raise RuntimeError("No training examples loaded after filtering.")

    n_per_epoch = len(dataset)
    total_micro_steps = n_per_epoch * args.epochs
    steps_per_epoch = max(1, math.ceil(n_per_epoch / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    print(
        f"Loaded {n_per_epoch} SFT examples ({total_micro_steps} total micro-steps, "
        f"~{total_steps} opt steps | skipped_too_long={dataset.skipped_too_long}, "
        f"skipped_empty={dataset.skipped_empty_target} | device={device.type}, dtype={dtype})",
        flush=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )
    val_loader = None
    if args.val_file:
        val_data = SqlRepairSftDataset(args.val_file, tokenizer, args.max_total_len)
        if not val_data:
            raise ValueError("No validation examples loaded after filtering")
        print(f"Loaded {len(val_data)} validation examples, skipped {val_data.skipped_too_long} over length")
        val_loader = DataLoader(val_data, batch_size=1, collate_fn=make_collate_fn(tokenizer.pad_token_id))

    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f"Loaded adapter {args.init_adapter} with a fresh optimizer and schedule", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    log_loss_sum = 0.0
    log_loss_count = 0
    hb_loss_sum = 0.0
    hb_loss_count = 0
    t0 = time.monotonic()
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_idx, batch in enumerate(loader, start=1):
            micro_step += 1
            seq_len = int(batch["input_ids"].shape[1])
            raw_loss = sft_loss(model, batch, device)
            group_start = (batch_idx - 1) // args.grad_accum * args.grad_accum
            group_size = min(args.grad_accum, n_per_epoch - group_start)
            loss = raw_loss / group_size
            loss.backward()

            raw_val = float(raw_loss.detach().item())
            running_loss += raw_val
            log_loss_sum += raw_val
            log_loss_count += 1
            hb_loss_sum += raw_val
            hb_loss_count += 1

            if args.progress_every > 0 and (micro_step % args.progress_every == 0 or micro_step == 1):
                elapsed = time.monotonic() - t0
                sec_per_micro = elapsed / micro_step
                rem_sec = (total_micro_steps - micro_step) * sec_per_micro
                hb_loss = hb_loss_sum / max(1, hb_loss_count)
                pct = 100.0 * micro_step / total_micro_steps
                print(
                    f"[progress {pct:5.1f}%] ep={epoch}/{args.epochs} "
                    f"row={batch_idx}/{n_per_epoch} micro={micro_step}/{total_micro_steps} "
                    f"opt={global_step}/{total_steps} seq={seq_len} loss={hb_loss:.4f} "
                    f"{sec_per_micro:.2f}s/ex eta={rem_sec/3600:.2f}h",
                    flush=True,
                )
                hb_loss_sum = 0.0
                hb_loss_count = 0

            if batch_idx % args.grad_accum == 0 or batch_idx == n_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if device.type == "mps":
                    torch.mps.empty_cache()

                if global_step % args.log_steps == 0:
                    avg_log_loss = log_loss_sum / max(1, log_loss_count)
                    elapsed = time.monotonic() - t0
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"=== OPT STEP {global_step}/{total_steps} (ep {epoch}/{args.epochs}) === "
                        f"loss={avg_log_loss:.4f} lr={cur_lr:.2e} elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                    log_loss_sum = 0.0
                    log_loss_count = 0

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    avg_overall = running_loss / max(1, micro_step)
                    ckpt_path = save_checkpoint(
                        model,
                        tokenizer,
                        out_dir,
                        step=global_step,
                        epoch=epoch - 1 + batch_idx / n_per_epoch,
                        avg_loss=avg_overall,
                    )
                    print(f"Saved checkpoint: {ckpt_path}", flush=True)

        avg_overall = running_loss / max(1, micro_step)
        final_ckpt = save_checkpoint(
            model,
            tokenizer,
            out_dir,
            step=global_step,
            epoch=float(epoch),
            avg_loss=avg_overall,
            tag=f"checkpoint-epoch-{epoch}",
        )
        print(f"End of epoch {epoch} | avg_loss={avg_overall:.4f} | saved={final_ckpt}", flush=True)
        if val_loader is not None:
            val_started = time.monotonic()
            val_loss_sum = 0.0
            print(f"Validating epoch {epoch} on {len(val_loader)} examples", flush=True)
            model.eval()
            with torch.no_grad():
                for val_idx, batch in enumerate(val_loader, start=1):
                    val_loss_sum += float(sft_loss(model, batch, device).item())
                    if val_idx % 10 == 0 or val_idx == len(val_loader):
                        print(f"[validation {val_idx}/{len(val_loader)}] "
                              f"elapsed={time.monotonic() - val_started:.1f}s", flush=True)
            val_loss = val_loss_sum / len(val_loader)
            print(f"Validation loss: {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                best_path = save_checkpoint(
                    model, tokenizer, out_dir, global_step, float(epoch), avg_overall, tag="best",
                )
                print(f"Best validation checkpoint: {best_path}", flush=True)

    elapsed = round(time.perf_counter() - started_at, 3)
    (out_dir / "run_metrics.json").write_text(
        json.dumps({"wall_seconds": elapsed}, indent=2) + "\n", encoding="utf-8",
    )
    print(f"SFT wall time: {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
