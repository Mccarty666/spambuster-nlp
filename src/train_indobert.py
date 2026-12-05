import json
import os
import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from src.preprocessing import load_and_prepare_data

MODEL_NAME = "indobenchmark/indobert-base-p1"
SAVE_DIR = "models/indobert_spam"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def train_indobert(csv_path="data/combined_sms_spam_ham.csv", output_dir="outputs"):
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    df = load_and_prepare_data(csv_path)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch):
        return tokenizer(
            batch["clean_text"],
            padding="max_length",
            truncation=True,
            max_length=128,
        )

    train_ds = Dataset.from_pandas(train_df[["clean_text", "label"]]).map(tokenize_fn, batched=True)
    test_ds = Dataset.from_pandas(test_df[["clean_text", "label"]]).map(tokenize_fn, batched=True)

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir="models/checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=4,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    pred_output = trainer.predict(test_ds)
    preds = np.argmax(pred_output.predictions, axis=-1)
    y_true = test_df["label"].to_numpy()

    acc = accuracy_score(y_true, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary")
    cm = confusion_matrix(y_true, preds).tolist()

    metrics = {
        "model": "IndoBERT (Fine-Tuned)",
        "accuracy": round(float(acc * 100), 2),
        "precision": round(float(prec * 100), 2),
        "recall": round(float(rec * 100), 2),
        "f1_score": round(float(f1 * 100), 2),
        "test_samples": int(len(y_true)),
        "confusion_matrix": cm,
        "device_used": "CUDA" if torch.cuda.is_available() else "CPU",
    }

    trainer.save_model(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)

    with open(os.path.join(output_dir, "indobert_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train_indobert()