"""Supervised Behavioral Cloning warm-start script."""

import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

from src.logger import RunLogger, add_logging_args, create_logger
from src.model import DecisionActorCritic, get_amp_dtype


class BCDataset(Dataset):
    """Dataset of (prompt, action) pairs for Behavioral Cloning."""

    def __init__(self, records: List[Dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        rec = self.records[idx]
        return rec["prompt"], int(rec["action"])


def load_jsonl(path: str) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def make_collate_fn(model: DecisionActorCritic):
    def collate(batch: List[Tuple[str, int]]):
        prompts, actions = zip(*batch)
        encoded = model.tokenizer(
            list(prompts),
            padding=True,
            truncation=True,
            max_length=model.max_length,
            return_tensors="pt",
        )
        labels = torch.tensor(actions, dtype=torch.long)
        return encoded["input_ids"], encoded["attention_mask"], labels

    return collate


def evaluate(
    model: DecisionActorCritic,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(input_ids, attention_mask)
                loss = criterion(logits.float(), labels)

            total_loss += float(loss.item()) * labels.size(0)
            preds = torch.argmax(logits, dim=-1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_bc(
    cfg: dict,
    epochs: int,
    batch_size: int,
    lr: float,
    data_path: str,
    out_dir: str,
    logger: RunLogger | None = None,
) -> None:
    seed = cfg.get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(device)
    use_amp = device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16

    records = load_jsonl(data_path)
    if not records:
        raise ValueError(f"No records found in {data_path}")

    random.shuffle(records)
    val_split = cfg.get("bc_val_split", 0.1)
    val_size = max(1, int(len(records) * val_split)) if len(records) > 1 else 0
    val_records = records[:val_size]
    train_records = records[val_size:] if val_size < len(records) else records

    model = DecisionActorCritic(
        model_name=cfg["model_name"],
        lora_r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg.get("lora_dropout", 0.05),
        max_length=cfg["max_length"],
    ).to(device)

    collate_fn = make_collate_fn(model)
    train_loader = DataLoader(
        BCDataset(train_records), batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        BCDataset(val_records), batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(input_ids, attention_mask)
                loss = criterion(logits.float(), labels)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

            running_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)

        train_loss = running_loss / max(total_samples, 1)
        val_loss, val_acc = evaluate(model, val_loader, device, amp_dtype)
        vram_gb = (
            torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        )
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | peak_vram={vram_gb:.3f} GB"
        )
        if logger is not None:
            logger.log_metrics(
                {
                    "bc/train_loss": train_loss,
                    "bc/val_loss": val_loss,
                    "bc/val_acc": val_acc,
                    "system/peak_vram_gb": vram_gb,
                },
                step=epoch,
            )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            model.save_checkpoint(out_dir)

    print(f"BC training complete. Best val_acc={best_val_acc:.4f}. Saved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavioral Cloning warm-start training.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    add_logging_args(parser)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger = create_logger("bc", cfg, args)
    try:
        train_bc(
            cfg=cfg,
            epochs=args.epochs if args.epochs is not None else cfg.get("bc_epochs", 3),
            batch_size=args.batch_size if args.batch_size is not None else cfg.get("bc_batch_size", 32),
            lr=args.lr if args.lr is not None else cfg.get("bc_lr", 3e-4),
            data_path=args.data if args.data is not None else cfg.get("bc_dataset_path", "data/bc_dataset.jsonl"),
            out_dir=args.out if args.out is not None else cfg.get("bc_checkpoint_dir", "checkpoints/bc_best"),
            logger=logger,
        )
    finally:
        logger.close()


if __name__ == "__main__":
    main()
