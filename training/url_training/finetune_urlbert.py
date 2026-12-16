"""Milestone 1D-1: Fine-tune CrabInHoney/urlbert-tiny-v4-phishing-classifier on domain-disjoint Train/Val."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL_ID = "CrabInHoney/urlbert-tiny-v4-phishing-classifier"
DATA_DIR = Path("datasets/processed/url")
SAVE_DIR = Path("models/url/urlbert_tiny_finetuned")
LOG_PATH = Path("evaluation/reports/m1_urlbert_finetune_log.json")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 3
BATCH_SIZE = 256
LR = 5e-5
WEIGHT_DECAY = 0.01


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_split(urls: list[str], labels: np.ndarray, tokenizer, max_len: int) -> TensorDataset:
    enc = tokenizer(
        urls,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return TensorDataset(
        enc["input_ids"].to(torch.int32),
        enc["attention_mask"].to(torch.int8),
        torch.tensor(labels, dtype=torch.long),
    )


@torch.no_grad()
def eval_loader(model, loader: DataLoader, device: torch.device, use_amp: bool) -> dict[str, float]:
    model.eval()
    probs_list, y_list = [], []
    for input_ids, attn_mask, labels in loader:
        input_ids = input_ids.to(device, dtype=torch.long, non_blocking=True)
        attn_mask = attn_mask.to(device, dtype=torch.long, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs_list.append(probs)
        y_list.append(labels.numpy())
    probs_all = np.concatenate(probs_list)
    y_all = np.concatenate(y_list)
    preds = (probs_all >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_all, preds)), 4),
        "f1": round(float(f1_score(y_all, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_all, probs_all)), 4),
        "pr_auc": round(float(average_precision_score(y_all, probs_all)), 4),
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    dev_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"Fine-tuning {MODEL_ID} on {device} ({dev_name}) | FP16={use_amp}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device)
    model.config.id2label = {0: "legitimate", 1: "phishing"}
    model.config.label2id = {"legitimate": 0, "phishing": 1}
    max_len = int(getattr(model.config, "max_position_embeddings", 64))
    print(f"Max token length: {max_len}")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    t0 = time.perf_counter()
    train_ds = tokenize_split(train_df["url"].astype(str).tolist(), train_df["label"].to_numpy(np.int64), tokenizer, max_len)
    val_ds = tokenize_split(val_df["url"].astype(str).tolist(), val_df["label"].to_numpy(np.int64), tokenizer, max_len)
    print(f"Tokenized Train ({len(train_ds)}) & Val ({len(val_ds)}) in {time.perf_counter() - t0:.1f}s")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, pin_memory=use_amp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = torch.nn.CrossEntropyLoss()

    best_f1 = -1.0
    history = []
    train_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for input_ids, attn_mask, labels in train_loader:
            input_ids = input_ids.to(device, dtype=torch.long, non_blocking=True)
            attn_mask = attn_mask.to(device, dtype=torch.long, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = round(running_loss / len(train_loader), 5)
        val_metrics = eval_loader(model, val_loader, device, use_amp)
        ep_sec = round(time.perf_counter() - ep_t0, 1)
        row = {"epoch": epoch, "train_loss": avg_loss, "epoch_seconds": ep_sec, "val": val_metrics}
        history.append(row)
        print(
            f"Epoch {epoch}/{EPOCHS} ({ep_sec}s) | loss={avg_loss:.5f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['f1']:.4f} | val_pr_auc={val_metrics['pr_auc']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            print(f"  -> Saved new best checkpoint to {SAVE_DIR} (val_f1={best_f1:.4f})")

    total_sec = round(time.perf_counter() - train_start, 1)
    log_payload = {
        "model_id": MODEL_ID,
        "device": dev_name,
        "fp16": use_amp,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "max_len": max_len,
        "total_train_seconds": total_sec,
        "best_val_f1": best_f1,
        "history": history,
    }
    LOG_PATH.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    print(f"\nFine-tuning complete in {total_sec}s. Log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
