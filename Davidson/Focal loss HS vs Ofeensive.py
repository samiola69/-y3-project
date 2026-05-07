import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_curve, auc

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import Dataset, DatasetDict
from datasets.utils.logging import set_verbosity_error as ds_set_verbosity_error
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
ds_set_verbosity_error()
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

DATA_FILE = r"C:\Users\samio\Desktop\Year 3 project\Davidson\labeled_data.csv"

TEXT_COL = "tweet"
LABEL_COL = "class"

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 5   # focal loss often benefits from a few more epochs
LR = 1e-5    # lower learning rate for more stable training

def load_davidson_hate_vs_offensive(data_path):
    df = pd.read_csv(data_path)

    # clean missing
    df = df.dropna(subset=[TEXT_COL, LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    # keep only
    # 0 = hate speech
    # 1 = offensive language
    # remove class 2 = neither
    df = df[df[LABEL_COL].isin([0, 1])].copy()

    # map target
    # davidson: 0 = hate speech, 1 = offensive language
    # We map to: 0 = OFFENSIVE, 1 = HATE
    df["target"] = np.where(df[LABEL_COL] == 0, 1, 0)

    df = df[[TEXT_COL, "target"]].reset_index(drop=True)

    # print ratios
    n_off = (df["target"] == 0).sum()
    n_hate = (df["target"] == 1).sum()
    print(f"[Full Data] OFFENSIVE={n_off}  HATE={n_hate}  ratio={(n_off / max(n_hate,1)):.2f}:1")

    # split into train / temp
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["target"],
        random_state=42
    )

    # split temp into validation / test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["target"],
        random_state=42
    )

    # print split ratios
    tr0 = (train_df["target"] == 0).sum()
    tr1 = (train_df["target"] == 1).sum()
    va0 = (val_df["target"] == 0).sum()
    va1 = (val_df["target"] == 1).sum()
    te0 = (test_df["target"] == 0).sum()
    te1 = (test_df["target"] == 1).sum()

    print(f"[Train] OFFENSIVE={tr0}  HATE={tr1}  ratio={(tr0 / max(tr1,1)):.2f}:1")
    print(f"[Val  ] OFFENSIVE={va0}  HATE={va1}  ratio={(va0 / max(va1,1)):.2f}:1")
    print(f"[Test ] OFFENSIVE={te0}  HATE={te1}  ratio={(te0 / max(te1,1)):.2f}:1")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )

# FOCAL LOSS
class AggressiveFocalLoss(nn.Module):
    def __init__(self, gamma=3.0, alpha_weight=8.0):
        super().__init__()
        self.gamma = gamma
        # target 0 = OFFENSIVE, target 1 = HATE
        # give extra weight to minority class HATE
        self.register_buffer("alpha", torch.tensor([1.0, alpha_weight], dtype=torch.float))

    def forward(self, logits, targets):
        weights = self.alpha.to(logits.device)
        ce_loss = F.cross_entropy(logits, targets, weight=weights, reduction="none")
        pt = torch.exp(-ce_loss)

        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

#CUSTOM TRAINER
class FocalTrainer(Trainer):
    def __init__(self, focal_loss_module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focal = focal_loss_module

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = self._focal(logits, labels)
        return (loss, outputs) if return_outputs else loss

#  PREPARATION & PLOTTING
def make_hf_datasets(train_df, val_df, test_df, tokenizer):
    def tok_fn(batch):
        return tokenizer(
            batch[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    ds = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    ds = ds.map(tok_fn, batched=True)
    ds = ds.rename_column("target", "labels")
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds

def plot_roc_curve(y_true, y_probs):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve: Focal Loss (Offensive vs Hate)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.show()

# MAIN EXECUTION
def train_and_report():
    train_df, val_df, test_df = load_davidson_hate_vs_offensive(DATA_FILE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = make_hf_datasets(train_df, val_df, test_df, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, problem_type="single_label_classification"
    )

    training_args = TrainingArguments(
        output_dir="./davidson_focal_hate_vs_offensive",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
    )

    focal_module = AggressiveFocalLoss(gamma=3.0, alpha_weight=8.0)

    trainer = FocalTrainer(
        focal_loss_module=focal_module,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
    )


    trainer.train()

    print("Evaluating ")
    preds = trainer.predict(ds["test"])
    y_true = preds.label_ids
    logits = torch.from_numpy(preds.predictions)
    y_probs = F.softmax(logits, dim=-1)[:, 1].numpy()
    y_pred = np.argmax(preds.predictions, axis=-1)

    print("\nClassification Report ")
    print(classification_report(y_true, y_pred, target_names=["OFFENSIVE", "HATE"], digits=4))

    plot_roc_curve(y_true, y_probs)

if __name__ == "__main__":
    train_and_report()