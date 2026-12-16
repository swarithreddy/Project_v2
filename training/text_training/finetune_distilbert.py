"""Milestone 2C-1: Fine-tune specialized (cybersectony) vs. general (distilbert-base-uncased) on RTX 3050 FP16."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

DATA_DIR = Path("datasets/processed/text")
MODELS_ROOT = Path("models/text")
LOG_PATH = Path("evaluation/reports/m2_text_finetune_log.json")

CANDIDATES = [
    ("cybersectony_finetuned", "cybersectony/phishing-email-detection-distilbert_v2.4.1"),
    ("distilbert_general_finetuned", "distilbert-base-uncased"),
]

SEED = 42
EPOCHS = 3
MAX_LEN = 256
BATCH_SIZE = 16
LR = 2e-5
WEIGHT_DECAY = 0.01


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_split(texts: list[str], labels: np.ndarray, tokenizer) -> TensorDataset:
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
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


def train_one(
    run_name: str,
    model_id: str,
    train_texts: list[str],
    y_tr: np.ndarray,
    val_texts: list[str],
    y_va: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(SEED)
    use_amp = device.type == "cuda"
    save_dir = MODELS_ROOT / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Fine-tuning {run_name} ({model_id}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=2,
        ignore_mismatched_sizes=True,
    ).to(device)
    model.config.id2label = {0: "legitimate", 1: "phishing"}
    model.config.label2id = {"legitimate": 0, "phishing": 1}

    train_ds = tokenize_split(train_texts, y_tr, tokenizer)
    val_ds = tokenize_split(val_texts, y_va, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, pin_memory=use_amp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = torch.nn.CrossEntropyLoss()

    best_f1 = -1.0
    history = []
    t_start = time.perf_counter()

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
        val_m = eval_loader(model, val_loader, device, use_amp)
        ep_sec = round(time.perf_counter() - ep_t0, 1)
        history.append({"epoch": epoch, "train_loss": avg_loss, "epoch_seconds": ep_sec, "val": val_m})
        print(
            f"  Epoch {epoch}/{EPOCHS} ({ep_sec}s) | loss={avg_loss:.5f} | "
            f"val_acc={val_m['accuracy']:.4f} | val_f1={val_m['f1']:.4f} | val_pr_auc={val_m['pr_auc']:.4f}"
        )

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"    -> Saved best checkpoint to {save_dir} (val_f1={best_f1:.4f})")

    total_sec = round(time.perf_counter() - t_start, 1)
    del model, optimizer, scheduler, scaler, train_loader, val_loader, train_ds, val_ds
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "save_dir": str(save_dir),
        "total_train_seconds": total_sec,
        "best_val_f1": best_f1,
        "history": history,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({dev_name}) | max_len={MAX_LEN} | batch_size={BATCH_SIZE}")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    train_texts = train_df["text"].fillna("").tolist()
    y_tr = train_df["label"].to_numpy(np.int64)
    val_texts = val_df["text"].fillna("").tolist()
    y_va = val_df["label"].to_numpy(np.int64)

    runs = {}
    for run_name, model_id in CANDIDATES:
        runs[run_name] = train_one(run_name, model_id, train_texts, y_tr, val_texts, y_va, device)

    payload = {
        "device": dev_name,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LR,
        "runs": runs,
    }
    LOG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Brain 1 fine-tuning log to {LOG_PATH}")


if __name__ == "__main__":
    main()
