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

# Load cleaned dataset
df = pd.read_csv("dataset/processed_reviews.csv")

# Sample dataset (adjust size if needed)
df = df.sample(n=min(20000, len(df)), random_state=42)

# Convert pandas dataframe to HuggingFace dataset
dataset = Dataset.from_pandas(df)

# Train-test split
dataset = dataset.train_test_split(test_size=0.2, seed=42)

print("Dataset loaded!")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["text"], truncation=True)

# Tokenize dataset
dataset = dataset.map(tokenize, batched=True)

# Remove unused columns
dataset = dataset.remove_columns(["text"])
dataset = dataset.rename_column("label", "labels")
dataset.set_format("torch")

# Dynamic padding (faster)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

print("Loading model...")

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# Metrics for evaluation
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


# Training configuration
training_args = TrainingArguments(

    output_dir="backend/model",

    eval_strategy="epoch",
    save_strategy="epoch",

    logging_dir="backend/logs",
    logging_steps=50,

    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    num_train_epochs=3,

    weight_decay=0.01,

    fp16=torch.cuda.is_available(),   # Enables GPU mixed precision

    load_best_model_at_end=True,

    report_to="none"
)

# Trainer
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