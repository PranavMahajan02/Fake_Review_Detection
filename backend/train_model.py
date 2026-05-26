import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


print("Loading dataset...")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("dataset/final_dataset.csv")

print("Dataset distribution:")
print(df['label'].value_counts())

print("\nSample data:")
print(df.head())

# Remove nulls just in case
df.dropna(inplace=True)

# =========================
# SAMPLE (for performance)
# =========================
df = df.sample(n=min(80000, len(df)), random_state=42).reset_index(drop=True)

# =========================
# CONVERT TO HF DATASET
# =========================
dataset = Dataset.from_pandas(df)

# Train-test split
dataset = dataset.train_test_split(test_size=0.2, seed=42)

print("Dataset loaded!")

# =========================
# TOKENIZER
# =========================
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding=False   # handled dynamically later
    )

# Tokenize
dataset = dataset.map(tokenize, batched=True)

# Remove unused columns
dataset = dataset.remove_columns(["text"])
dataset = dataset.rename_column("label", "labels")

# Set format for PyTorch
dataset.set_format("torch")

# Dynamic padding
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

print("Loading model...")

# =========================
# MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# =========================
# METRICS
# =========================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )

    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

# =========================
# TRAINING CONFIG
# =========================
training_args = TrainingArguments(

    output_dir="backend/model",

    eval_strategy="epoch",   # ✅ FIXED

    save_strategy="epoch",

    logging_dir="backend/logs",
    logging_steps=50,

    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    num_train_epochs=3,

    weight_decay=0.01,

    fp16=torch.cuda.is_available(),

    load_best_model_at_end=True,

    save_total_limit=2,

    report_to="none"
)

# =========================
# TRAINER
# =========================
trainer = Trainer(

    model=model,
    args=training_args,

    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],

    data_collator=data_collator,

    compute_metrics=compute_metrics
)

print("Starting training...")

trainer.train()

print("Saving model...")

model.save_pretrained("backend/fake_review_model")
tokenizer.save_pretrained("backend/fake_review_model")

print("Model training completed and saved!")

# =========================
# FINAL EVALUATION
# =========================
eval_results = trainer.evaluate()
print("\nEvaluation Results:", eval_results)