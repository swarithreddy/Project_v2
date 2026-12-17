"""Milestone 3D-1: Fine-tune microsoft/codebert-base on security-pruned HTML (RTX 3050 4GB VRAM safe)."""

from __future__ import annotations

import gc
import json
import time
from tqdm import tqdm
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from shared.preprocessing.html_features import prune_html_for_transformer

MODEL_ID = "microsoft/codebert-base"
DATA_DIR = Path("datasets/processed/web")
SAVE_DIR = Path("models/html/codebert_finetuned")
LOG_PATH = Path("evaluation/reports/m3_codebert_finetune_log.json")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 3
MAX_LEN = 256
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-5
WEIGHT_DECAY = 0.01


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_split(pruned_htmls: list[str], labels: np.ndarray, tokenizer) -> TensorDataset:
    enc = tokenizer(
        pruned_htmls,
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


def main() -> None:
    set_seed(SEED)
    assert torch.cuda.is_available(), 'CUDA unavailable!'
    device = torch.device('cuda')
    use_amp = device.type == "cuda"
    dev_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"Fine-tuning {MODEL_ID} on {device} ({dev_name}) | FP16={use_amp} | max_len={MAX_LEN} | bs={BATCH_SIZE}x{GRAD_ACCUM}")

    train_df = pd.read_parquet(DATA_DIR / "train.parquet", columns=["full_html", "label"])
    val_df = pd.read_parquet(DATA_DIR / "val.parquet", columns=["full_html", "label"])

    t0 = time.perf_counter()
    tr_raw = train_df["full_html"].astype(str).tolist()
    va_raw = val_df["full_html"].astype(str).tolist()
    tr_pruned = [prune_html_for_transformer(h[:150000]) for h in tqdm(tr_raw, desc="Pruning Train HTML")]
    va_pruned = [prune_html_for_transformer(h[:150000]) for h in tqdm(va_raw, desc="Pruning Val HTML")]

    raw_has_form = sum(1 for h in va_raw if "<form" in h.lower())
    pruned_has_form = sum(1 for h in va_pruned if "<form" in h.lower())
    form_retention = round(pruned_has_form / max(raw_has_form, 1), 4)
    med_pruned = float(np.median([len(h) for h in va_pruned]))
    print(
        f"Pruned Train ({len(tr_pruned)}) & Val ({len(va_pruned)}) in {time.perf_counter() - t0:.1f}s | "
        f"median_pruned_chars={med_pruned:.0f} | <form> retention={form_retention:.4f}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2)
    model.config.id2label = {0: "legitimate", 1: "phishing"}
    model.config.label2id = {"legitimate": 0, "phishing": 1}
    if use_amp:
        model.gradient_checkpointing_enable()
    model = model.to(device)

    train_ds = tokenize_split(tr_pruned, train_df["label"].to_numpy(np.int64), tokenizer)
    val_ds = tokenize_split(va_pruned, val_df["label"].to_numpy(np.int64), tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, pin_memory=use_amp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    opt_steps_per_epoch = (len(train_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM
    total_steps = opt_steps_per_epoch * EPOCHS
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
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, (input_ids, attn_mask, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"), start=1):
            input_ids = input_ids.to(device, dtype=torch.long, non_blocking=True)
            attn_mask = attn_mask.to(device, dtype=torch.long, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                loss = criterion(logits, labels) / GRAD_ACCUM

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * GRAD_ACCUM

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale_before:
                    scheduler.step()

        avg_loss = round(running_loss / len(train_loader), 5)
        val_m = eval_loader(model, val_loader, device, use_amp)
        ep_sec = round(time.perf_counter() - ep_t0, 1)
        history.append({"epoch": epoch, "train_loss": avg_loss, "epoch_seconds": ep_sec, "val": val_m})
        print(
            f"Epoch {epoch}/{EPOCHS} ({ep_sec}s) | loss={avg_loss:.5f} | "
            f"val_acc={val_m['accuracy']:.4f} | val_f1={val_m['f1']:.4f} | val_pr_auc={val_m['pr_auc']:.4f}"
        )

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            print(f"  -> Saved new best checkpoint to {SAVE_DIR} (val_f1={best_f1:.4f})")

    total_sec = round(time.perf_counter() - t_start, 1)
    payload = {
        "model_id": MODEL_ID,
        "device": dev_name,
        "fp16": use_amp,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "epochs": EPOCHS,
        "lr": LR,
        "median_pruned_chars": med_pruned,
        "form_retention_rate": form_retention,
        "total_train_seconds": total_sec,
        "best_val_f1": best_f1,
        "history": history,
    }
    LOG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCodeBERT fine-tuning complete in {total_sec}s. Log saved to {LOG_PATH}")

    del model
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

