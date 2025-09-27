#CPU‑friendly finetuning for text classification (postal_code as label). Saves a `artifacts/` folder with tokenizer, label map, and model.

# nlp/train_distilbert_postcode.py
import os
import json
import argparse
import pandas as pd
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
TrainingArguments, Trainer)
import numpy as np
from sklearn.model_selection import train_test_split


MODEL_ID = "dccuchile/distilbert-base-spanish-uncased"
ARTI_DIR = "artifacts"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synth_train.csv")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()


    os.makedirs(ARTI_DIR, exist_ok=True)


    df = pd.read_csv(args.data)
    labels = sorted(df["label"].astype(str).unique())
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}


    with open(os.path.join(ARTI_DIR, "label2id.json"), "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ARTI_DIR, "id2label.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)


    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42, stratify=df["label"])
    tok = AutoTokenizer.from_pretrained(MODEL_ID)


    def tokenize(batch):
        return tok(batch["text"], truncation=True, padding="max_length", max_length=96)


    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df)


    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)


    train_ds = train_ds.map(lambda x: {"labels": [label2id[str(l)] for l in x["label"]]}, batched=True)
    val_ds = val_ds.map(lambda x: {"labels": [label2id[str(l)] for l in x["label"]]}, batched=True)


    cols = ["input_ids", "attention_mask", "labels"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in cols])


    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(labels), id2label=id2label, label2id=label2id
    )


    args_tr = TrainingArguments(
        output_dir=os.path.join(ARTI_DIR, "runs"),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=False,
        logging_steps=50,
        report_to=[],
    )


    def compute_metrics(eval_pred):
        logits, labels_np = eval_pred
        preds = np.argmax(logits, axis=1)
        acc = (preds == labels_np).mean().item()
        return {"accuracy": acc}


    tr = Trainer(
        model=model,
        args=args_tr,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tok,
        compute_metrics=compute_metrics,
    )


    tr.train()
    model.save_pretrained(ARTI_DIR)
    tok.save_pretrained(ARTI_DIR)
    print(f"Saved model + tokenizer + label maps to {ARTI_DIR}")




if __name__ == "__main__":
    main()