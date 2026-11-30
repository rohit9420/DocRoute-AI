import json
import os
from dotenv import load_dotenv

# Must run before Hugging Face imports so HF_HOME points to project hf_cache
load_dotenv(override=True)

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType

from src.text_utils import encode_head_tail

torch.manual_seed(42)

LABEL2ID = {"invoices": 0, "orders": 1, "contracts": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
TARGET_NAMES = ["invoices", "orders", "contracts"]

MODEL_NAME = "distilbert-base-uncased"
DATASET_PATH = "data/train_dataset.csv"
ACTIVE_LEARNING_PATH = "data/active_learning_queue.csv"
SAVE_DIR = "models/lora_classifier"

EPOCHS = 4
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.05

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DocDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer):
        # Pre-encode once so epochs run much faster on CPU
        self.encodings = [encode_head_tail(t, tokenizer) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings[idx]["input_ids"],
            "attention_mask": self.encodings[idx]["attention_mask"],
            "labels": self.labels[idx],
        }


def make_collate_fn(pad_token_id: int):
    """Dynamically pad each batch to its longest sequence (faster than fixed padding)."""
    def collate_fn(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate_fn


def load_training_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH).dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

    # Automatically merge validated active-learning rows once Sprint 2 collects them
    if os.path.exists(ACTIVE_LEARNING_PATH):
        al_df = pd.read_csv(ACTIVE_LEARNING_PATH).dropna(subset=["text", "category"])
        if not al_df.empty:
            al_df = al_df[al_df["category"].isin(LABEL2ID)].copy()
            al_df["label"] = al_df["category"].map(LABEL2ID)
            df = pd.concat([df[["text", "label"]], al_df[["text", "label"]]], ignore_index=True)
            df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
            print(f"Merged {len(al_df)} active-learning rows -> {len(df)} total samples.")

    return df


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(loader), 1)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, macro_f1, all_labels, all_preds


def run_sanity_check(model, tokenizer):
    print("\n--- Unseen Edge-Case Sanity Check ---")
    samples = [
        # Hard negative: Tax invoice referencing a Purchase Order
        "TAX INVOICE #INV-9921. Reference PO Number: PO-2026-4410. Vendor: Sahyadri Cloud Systems. Subtotal INR 50,000, GST 18% INR 9,000. Net Payable: INR 59,000.",
        # Unseen Indian pharmacy bill format
        "Bill Of Supply. City Medical & Pharmacy, Nashik. Memo No. CM/8821. Qty 10 strips MRP 145.00. GSTIN 27ABCDE1234F1Z5. GROSS 1450.00 NET: 1450.00.",
        # Hard negative: PO mentioning GST and billing instructions
        "PURCHASE ORDER #PO/2026/7741. Please supply 20 HP Laptops to Pune warehouse by 15-Dec-2026. Estimated Value excl. GST INR 12,00,000. Submit invoice post delivery.",
        # Hard negative: Contract mentioning Purchase Orders & Monthly Invoices
        "MASTER SERVICES AGREEMENT between FinCore Pvt Ltd and Nova AI Labs. Term: 24 months. All work under Purchase Orders shall be invoiced monthly. Governed by laws of India.",
    ]

    model.eval()
    with torch.no_grad():
        for text in samples:
            enc = encode_head_tail(text, tokenizer)
            inputs = {
                "input_ids": torch.tensor([enc["input_ids"]], dtype=torch.long, device=device),
                "attention_mask": torch.tensor([enc["attention_mask"]], dtype=torch.long, device=device),
            }
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            conf, pred_id = torch.max(probs, dim=-1)
            label = ID2LABEL[pred_id.item()]
            print(f"[{label.upper():9s} | conf={conf.item():.4f}] {text[:82]}...")


def train():
    print(f"Device: {device}")
    df = load_training_dataframe()

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df["text"].tolist(),
        df["label"].tolist(),
        test_size=0.2,
        stratify=df["label"].tolist(),
        random_state=42,
    )
    print(f"Split -> Train: {len(train_texts)} | Validation: {len(val_texts)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    print("Encoding documents with Head+Tail slicing (160 head + 94 tail tokens)...")
    train_ds = DocDataset(train_texts, train_labels, tokenizer)
    val_ds = DocDataset(val_texts, val_labels, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_lin", "v_lin"],
    )
    model = get_peft_model(base_model, lora_config).to(device)
    model.print_trainable_parameters()

    # Label smoothing prevents overconfident softmax scores on unfamiliar layouts
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_val_f1 = -1.0
    best_report = ""
    best_cm = []
    best_metrics = {}

    os.makedirs(SAVE_DIR, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
        for batch in progress:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)
        val_loss, val_acc, val_f1, y_true, y_pred = evaluate(model, val_loader, criterion)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val Macro F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_report = classification_report(y_true, y_pred, target_names=TARGET_NAMES, digits=4)
            best_cm = confusion_matrix(y_true, y_pred).tolist()
            best_metrics = {
                "best_epoch": epoch,
                "train_samples": len(train_texts),
                "val_samples": len(val_texts),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "confusion_matrix": best_cm,
                "labels": TARGET_NAMES,
            }
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)

    with open(os.path.join(SAVE_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"\n=== Best Checkpoint Saved to {SAVE_DIR} (Epoch {best_metrics['best_epoch']}) ===")
    print(f"Validation Accuracy: {best_metrics['val_accuracy']:.4f} | Macro F1: {best_metrics['val_macro_f1']:.4f}\n")
    print("Classification Report:\n" + best_report)
    print("Confusion Matrix (rows=true, cols=pred for [invoices, orders, contracts]):")
    for row_label, row_vals in zip(TARGET_NAMES, best_cm):
        print(f"  {row_label:10s}: {row_vals}")

    run_sanity_check(model, tokenizer)


if __name__ == "__main__":
    train()